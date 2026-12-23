"""QSA sparse prefill attention over the paged BFP8 KV cache.

Selection semantics = decode / upstream: query p attends to its top-512 complete 4-token groups (group < (p + 1) // 4)
plus the 0..3 tokens of its own incomplete group.
"""
from __future__ import annotations

import struct
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).resolve().parent
_TB, _T16 = 1088, 2048
SK, STAGE_ROWS, STAGE_RING = 4, 2, 4      # K chunk (tile rows); KV tile rows per DRAM batch, batches in flight
UNION_PAGES, STATE_TILES, MAX_GROUPS = 32, 80, 131072
_static = {}


def supported(device, q, k_cache, v_cache, page_table) -> bool:
    g = device.compute_with_storage_grid_size()
    qs, ks = tuple(q.shape), tuple(k_cache.shape)
    return (
        device.get_num_devices() == 1 and device.dram_grid_size().x == 8 and (g.x, g.y) == (11, 10)
        and len(qs) == 4 and qs[:2] == (1, 16) and qs[3] == 256 and qs[2] % 32 == 0 and 32 <= qs[2] <= 2048
        and q.dtype == ttnn.bfloat16 and q.layout == ttnn.TILE_LAYOUT
        and ks[1:] == (2, 64, 256) and tuple(v_cache.shape) == ks
        and k_cache.dtype == ttnn.bfloat8_b and v_cache.dtype == ttnn.bfloat8_b
        and all(t.memory_config() == ttnn.DRAM_MEMORY_CONFIG for t in (q, k_cache, v_cache, page_table))
    )


MIN_START = 4096           # tokens before the first sparse chunk: 1,024 complete groups for the candidate topk
L1_NEED = 990_000          # bytes per core: circular buffers of the largest program at 128K context (988,160), rounded up
COUNTS = {}                # per layer and chunk: "sparse", or the reason for running dense


def note(why):
    COUNTS[why or "sparse"] = COUNTS.get(why or "sparse", 0) + 1


def why_dense(q, k_cache, v_cache, page_table, pos0: int):
    """None if this chunk runs sparse, else the reason. Depends only on static configuration and pos0: free memory must
    never decide, or a resumed prompt could take another path than a cold one (see memory_ok)."""
    T = int(q.shape[2])
    if not supported(q.device(), q, k_cache, v_cache, page_table):
        return "unsupported shape, dtype, memory or grid"
    if pos0 < MIN_START or pos0 % 64:
        return "too few complete groups before the chunk"
    if pos0 + T > int(page_table.shape[-1]) * 64 or (pos0 + T) // 4 > MAX_GROUPS:
        return "chunk ends beyond the page table or the group limit"
    return None


def l1_need(max_tokens: int) -> int:
    return L1_NEED + max(0, max_tokens // 64 - 2048) * 8      # two copies of the page table row


def memory_ok(device, max_tokens: int):
    """Startup check, after the persistent buffers exist: (fits, L1 bytes free per core, DRAM bytes free per bank)."""
    free = [ttnn.device.get_memory_view(device, t).largest_contiguous_bytes_free_per_bank for t in (ttnn.BufferType.L1, ttnn.BufferType.DRAM)]
    cols = ((max_tokens // 4 + 511) // 512) * 512
    need_dram = 2048 * cols * 6 // 8 + (16 << 20)       # FP32 + BF16 scores, plus candidates, unions and states
    # Decided before the decode traces are captured: 64 KB of L1 per core and 64 MB of DRAM stay free for their buffers.
    return free[0] >= l1_need(max_tokens) + (64 << 10) and free[1] >= need_dram + (8 << 20), free[0], free[1]


def _acc(*ts):
    out = []
    for t in ts:
        out += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    return out


def sparse_prefill_sdpa(q, k_cache, v_cache, page_table, groups, pos0: int, pt_row: int = 0, T_valid: int | None = None):
    """q [1,16,T,256] BF16; groups: one [..,T,512] uint32 row-major tensor or 4 tensors holding queries p%4 = 0..3.
    Rows >= T_valid (padding) attend only to their own incomplete group.
    The result depends only on the inputs and pos0, not on addresses, block ids or free memory.
    Returns [1,16,T,256] BF16 TILE in DRAM."""
    dev = q.device()
    if not supported(dev, q, k_cache, v_cache, page_table):
        raise ValueError("sparse_prefill_sdpa: unsupported shape, dtype, memory or grid")
    T = int(q.shape[2])
    if pos0 % 64 or (pos0 + T) // 4 > MAX_GROUPS or pos0 + T > int(page_table.shape[-1]) * 64:
        raise ValueError(f"sparse_prefill_sdpa: bad range pos0={pos0} T={T}")
    if len(groups) not in (1, 4):
        raise ValueError("sparse_prefill_sdpa: groups must hold 1 or 4 tensors")
    DRAM = ttnn.DRAM_MEMORY_CONFIG
    grid = dev.compute_with_storage_grid_size()
    n, B = grid.x * grid.y, T // 32
    max_pages = int(page_table.shape[-1])
    active = min(max_pages, ((pos0 + T + 63) // 64 + 15) // 16 * 16)
    out = ttnn.empty([1, 16, T, 256], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)
    union = ttnn.empty([B * UNION_PAGES, 1024], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DRAM)
    state = ttnn.empty([1, 1, (n + 1) * 32, STATE_TILES * 32], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)

    key = (id(dev), SK, STAGE_ROWS, STAGE_RING, max_pages, tuple(_acc(q, k_cache, page_table, groups[0])))
    st = _static.get(key)
    if st is None:
        cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
        cs = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
        phys = [dev.worker_core_from_logical_core(c) for c in cores]
        xy = [int(p.x) | (int(p.y) << 16) for p in phys]
        bf16, bfp8, u32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.uint32
        pt_bytes = (max_pages * 4 + 63) // 64 * 64
        raw = 4096 + 16384 + 2 * pt_bytes
        spec = [  # (ids, format, page, pages)
            ((0,), bf16, _T16, 72), ((1,), bfp8, _TB, 2 * SK * 9), ((2,), bfp8, _TB, 2 * SK * 8),
            ((3,), bf16, _T16, 1), ((4,), bf16, _T16, 1), ((5,), bf16, _T16, 1),
            ((6,), bf16, _T16, 8 * SK),      # scores: exactly one K chunk (the streaming step never advances its write pointer)
            ((7,), bf16, _T16, 64), ((8,), bf16, _T16, 64),
            ((9,), bf16, _T16, 8), ((10,), bf16, _T16, 8), ((11,), bf16, _T16, 8), ((12,), bf16, _T16, 8),
            ((13,), bf16, _T16, 8), ((14,), bf16, _T16, 16), ((15,), u32, 16, 160),
            ((16,), bfp8, _TB, STAGE_ROWS * STAGE_RING * 8), ((17,), bfp8, _TB, STAGE_ROWS * STAGE_RING * 8),
            ((18,), u32, raw, 1), ((19,), bf16, _T16, 16), ((20,), bf16, _T16, 8), ((21,), bf16, _T16, 8),
        ]
        cbs = [
            ttnn.CBDescriptor(total_size=pg * cnt, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(i, f, pg) for i in ids])
            for ids, f, pg, cnt in spec
        ]
        scale = struct.unpack("<I", struct.pack("<f", 256 ** -0.5))[0]
        st = _static[key] = (cores, cs, xy, cbs, scale)
    cores, cs, xy, cbs, scale = st
    ct_k = [SK, STAGE_ROWS, STAGE_RING, 1, 15, 18, 16, 8, 7, max_pages, n] + _acc(k_cache, page_table, groups[0], union)
    ct_v = [SK, STAGE_ROWS, STAGE_RING, 2, 0, 18, 17, 14, 20, 21, 19, 3, 4, max_pages, n] + _acc(v_cache, page_table, union, q, out, state)
    ct_c = [SK, scale, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 19]
    ga = [g.buffer_address() for g in groups]
    ga += [ga[0]] * (4 - len(ga))
    head = [page_table.buffer_address(), union.buffer_address(), B, pos0, pt_row, active]
    cr_k = [k_cache.buffer_address()] + head + [len(groups)] + ga + xy + [T if T_valid is None else int(T_valid)]
    cr_v = [v_cache.buffer_address()] + head + [q.buffer_address(), out.buffer_address(), state.buffer_address()]
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qsa_sparse_prefill_k_kernel.cpp"), source_type=src, core_ranges=cs,
            compile_time_args=ct_k, common_runtime_args=cr_k, runtime_args=[(c, [i]) for i, c in enumerate(cores)],
            config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qsa_sparse_prefill_v_kernel.cpp"), source_type=src, core_ranges=cs,
            compile_time_args=ct_v, common_runtime_args=cr_v, runtime_args=[(c, [i, xy[(i + 1) % n]]) for i, c in enumerate(cores)],
            config=ttnn.WriterConfigDescriptor()),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qsa_sparse_prefill_compute.cpp"), source_type=src, core_ranges=cs,
            compile_time_args=ct_c, defines=[("EXP_APPROX_MODE", "0")], runtime_args=[],
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False, math_approx_mode=False)),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cs, initial_value=0) for i in range(3)]
    ttnn.generic_op([q, k_cache, v_cache, page_table, *groups, union, state, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
    ttnn.deallocate(union)
    ttnn.deallocate(state)
    return out


BAND = 16      # key tiles (32 groups each) per scorer unit


def select_groups(iq, idx_k_cache, page_table, pos0: int, pt_row: int = 0, return_stats: bool = False):
    """iq [1,4,T,128] BF16 TILE (normed, rotated indexer queries); idx_k_cache: Qwen4QSAIndexer.paged_idx_k_cache.
    Returns the exact top-512 complete groups of every query (FP32 score descending, lower id wins ties), uint32 row-major,
    one row per query, ids in no particular order. The caller must have written the index keys of this chunk."""
    dev, T = iq.device(), int(iq.shape[2])
    G = (pos0 + T) // 4
    if tuple(iq.shape) != (1, 4, T, 128) or T % 32 or pos0 % 64 or iq.dtype != ttnn.bfloat16 or iq.layout != ttnn.TILE_LAYOUT:
        raise ValueError("select_groups: unsupported query tensor")
    if pos0 + T > int(page_table.shape[-1]) * 64:
        raise ValueError("select_groups: chunk ends beyond the page table")
    if pos0 < MIN_START:
        raise ValueError("select_groups: needs 1024 complete groups before the chunk")
    DRAM = ttnn.DRAM_MEMORY_CONFIG
    grid = dev.compute_with_storage_grid_size()
    n, B = grid.x * grid.y, T // 32
    bands = (G + BAND * 32 - 1) // (BAND * 32)
    max_pages = int(page_table.shape[-1])
    blocks = (pos0 + T + 63) // 64
    active = min(max_pages, (blocks + 15) // 16 * 16)
    sc = ttnn.empty([1, 1, T, bands * BAND * 32], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DRAM)
    fp = ttnn.empty([1, 1, T, bands * BAND * 32], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM)
    cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
    cs = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    pt_bytes = (max_pages * 4 + 63) // 64 * 64
    cbs = [ttnn.CBDescriptor(total_size=pg * cnt, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(i, f, pg)]) for i, f, pg, cnt in (
        (0, ttnn.bfloat16, _T16, 32), (1, ttnn.bfloat16, _T16, BAND * 4), (2, ttnn.float32, 4096, 2 * BAND), (3, ttnn.bfloat16, _T16, BAND), (4, ttnn.uint32, pt_bytes, 1))]
    U = bands * B
    sc_acc = _acc(sc)
    if len(sc_acc) != 2 or sc_acc[1] != bands * BAND * 64:
        raise RuntimeError(f"select_groups: unexpected accessor arguments {sc_acc}")
    sc_acc[1] = 0      # page size: run-time argument
    rt = [(c, [U * i // n, U * (i + 1) // n - U * i // n]) for i, c in enumerate(cores)]
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    def kd(name, ct, crt, cfg, rt=rt):
        return ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / name), source_type=src, core_ranges=cs, compile_time_args=ct,
                                     common_runtime_args=crt, runtime_args=rt, config=cfg)
    ttnn.generic_op([iq, idx_k_cache, page_table, sc, fp], ttnn.ProgramDescriptor(kernels=[
        kd("qsa_sparse_prefill_score_reader.cpp", [BAND, B] + _acc(iq, idx_k_cache, page_table),
           [iq.buffer_address(), idx_k_cache.buffer_address(), page_table.buffer_address(), pt_row, active, blocks], ttnn.ReaderConfigDescriptor()),
        kd("qsa_sparse_prefill_score_writer.cpp", [BAND, B] + sc_acc + _acc(fp), [sc.buffer_address(), pos0, fp.buffer_address(), bands * BAND, bands * BAND * 64], ttnn.WriterConfigDescriptor()),
        kd("qsa_sparse_prefill_score_compute.cpp", [BAND, B], [], ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
    ], semaphores=[], cbs=cbs))
    cand = ttnn.experimental.topk_large_indices(sc, k=1024, valid_length=G)
    ttnn.deallocate(sc)
    out = ttnn.empty([1, 1, T, 512], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DRAM)
    stats = ttnn.empty([2 * n, 16], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DRAM)
    ecb = 4096 + 2048 + 4096 + 8192 + 64
    crt = [cand.buffer_address(), fp.buffer_address(), out.buffer_address(), stats.buffer_address(), bands * BAND, pos0]
    rts = [[(c, [T * w // (2 * n), T * (w + 1) // (2 * n) - T * w // (2 * n), w]) for i, c in enumerate(cores) for w in (2 * i + k,)] for k in (0, 1)]
    ttnn.generic_op([cand, fp, stats, out], ttnn.ProgramDescriptor(kernels=[
        kd("qsa_sparse_prefill_exact_kernel.cpp", [k] + _acc(cand, fp, out, stats), crt, cfg, rts[k])
        for k, cfg in enumerate((ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()))
    ], semaphores=[], cbs=[ttnn.CBDescriptor(total_size=ecb, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(k, ttnn.uint32, ecb)]) for k in (0, 1)]))
    ttnn.deallocate(cand)
    ttnn.deallocate(fp)
    if return_stats:
        return out, stats
    ttnn.deallocate(stats)
    return out
