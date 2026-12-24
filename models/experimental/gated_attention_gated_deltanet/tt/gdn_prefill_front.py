# SPDX-License-Identifier: Apache-2.0
"""Prefill-only GDN frontend programs (Blackhole 11x10, batch 1), each behind its own flag (default 0).

QWEN4_GDN_MM_CFG=1      explicit program configs for the qkv, gate and output projections
QWEN4_GDN_FIR_DIRECT=1  causal convolution straight from the projection output and the live L1 history
QWEN4_GDN_FAST_RULE=1   decay/beta, chunk preparation and chunk scan, reading and writing the live L1 state
QWEN4_GDN_L1=1          short-lived activations in interleaved L1 (needs the three flags above)
QWEN4_GDN_STATE_FP32=1  NOT EXACT: the fused rule's state update in full FLOAT32 (needs QWEN4_GDN_FAST_RULE)
"""
from functools import lru_cache
import os
from pathlib import Path

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import PerCoreRuntimeArgsDescriptor, UnifiedKernelDescriptor

_DIR = Path(__file__).resolve().parent
_GRID = (11, 10)
_TILE = 2048
_MM_CB_BYTES = 780 * 1024  # matmul CB budget per core, beside the resident recurrent state


def enabled(name):
    return os.environ.get(name, "0").strip() == "1"


def on_grid(device):
    grid = device.compute_with_storage_grid_size()
    return device.get_num_devices() == 1 and ttnn.device.is_blackhole(device) and (grid.x, grid.y) == _GRID


# Fastest measured configs of the 2,048-token projections, (m, k, n) tiles -> rows, k block, subblock, out block.
_MM_MEASURED = {
    (64, 64, 256): (10, 8, (1, 4), (7, 8)),
    (64, 64, 128): (10, 16, (1, 4), (7, 4)),
    (64, 128, 64): (8, 16, (2, 2), (4, 6)),
}


@lru_cache(maxsize=None)
def _matmul_config(m, k, n):
    """2D multicast config for DRAM BF16 [m, k] @ BFP8 [k, n] tiles. The automatic config uses in0_block_w=1 when the
    grid width does not divide k: one spill and reload of the partials for every k tile."""
    best = None
    measured = _MM_MEASURED.get((m, k, n))
    if measured is not None:
        rows, block, (sub_h, sub_w), (out_h, out_w) = measured
        best = (0, rows, -(-m // rows), -(-n // _GRID[0]), sub_h, sub_w, out_h, out_w, block)
    for rows in (10, 8) if best is None else ():
        rows = min(rows, m)
        per_m, per_n = -(-m // rows), -(-n // _GRID[0])
        for sub_h, sub_w in ((1, 4), (2, 2), (1, 3), (1, 2), (1, 1)):
            for out_h in (h for h in range(sub_h, per_m + 1, sub_h) if per_m % h == 0):
                for out_w in (w for w in range(sub_w, per_n + 1, sub_w) if per_n % w == 0):
                    for block in (16, 8, 4):
                        size = 2 * block * (out_h * _TILE + out_w * 1088) + out_h * out_w * 6144
                        if k % block or size > _MM_CB_BYTES:
                            continue
                        passes = (per_m // out_h) * (per_n // out_w)
                        # Math per core, spill/reload per k block, input re-reads per output block.
                        cost = per_m * per_n * (k * (1 + 0.25 / (sub_h * sub_w)) + 14.0 * k / block) + passes * k * 60.0
                        key = (cost, size)
                        if best is None or key < best[0]:
                            best = (key, rows, per_m, per_n, sub_h, sub_w, out_h, out_w, block)
    _, rows, per_m, per_n, sub_h, sub_w, out_h, out_w, block = best
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(_GRID[0], rows), in0_block_w=block, out_subblock_h=sub_h, out_subblock_w=sub_w,
        out_block_h=out_h, out_block_w=out_w, per_core_M=per_m, per_core_N=per_n, transpose_mcast=False,
        fused_activation=None, fuse_batch=False,
    )


def projection_config(x, weight, compute_config):
    """Program config for one prefill projection, or None (automatic config) outside the case where K blocking cannot
    change bits: FLOAT32 partials that are reloaded into a 32-bit DEST and no packer accumulation."""
    if (
        x.dtype != ttnn.bfloat16 or weight.dtype != ttnn.bfloat8_b or x.is_sharded()
        or weight.memory_config() != ttnn.DRAM_MEMORY_CONFIG or compute_config is None
        or not compute_config.fp32_dest_acc_en or compute_config.packer_l1_acc or not on_grid(x.device())
        or x.layout != ttnn.TILE_LAYOUT or int(x.shape[-2]) % 32 or int(x.shape[-1]) % 128 or int(weight.shape[-1]) < 1024
    ):
        return None
    return _matmul_config(int(x.shape[-2]) // 32, int(x.shape[-1]) // 32, int(weight.shape[-1]) // 32)


# Per core at 2,048 tokens: the qkv projection's 8,192 BF16 columns beside its own matmul buffers, the largest step.
_L1_NEED = -(-64 * 256 // 110) * _TILE + 2 * 8 * (7 * _TILE + 8 * 1088) + 7 * 8 * 6144
# Left free when L1 is first chosen: a server allocates more L1 after its warm-up (35 KB measured with one sequence), and
# a later change of placement would build new programs while serving.
_L1_RESERVE = 64 * 1024
_PLACEMENT = {}  # token count -> True for L1


def activation_memory(device, tokens):
    """Interleaved L1 when enabled and it fits next to what is resident, else DRAM; chosen once per token count."""
    if not all(enabled(f) for f in ("QWEN4_GDN_L1", "QWEN4_GDN_MM_CFG", "QWEN4_GDN_FIR_DIRECT", "QWEN4_GDN_FAST_RULE")):
        return ttnn.DRAM_MEMORY_CONFIG
    if not on_grid(device):
        return ttnn.DRAM_MEMORY_CONFIG
    free = l1_free(device)
    if tokens not in _PLACEMENT:
        _PLACEMENT[tokens] = free >= _L1_NEED + _L1_RESERVE
    elif _PLACEMENT[tokens] and free < _L1_NEED:
        _PLACEMENT[tokens] = False
    return ttnn.L1_MEMORY_CONFIG if _PLACEMENT[tokens] else ttnn.DRAM_MEMORY_CONFIG


def l1_free(device):
    return ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank


def _core_set():
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(_GRID[0] - 1, _GRID[1] - 1))})


def _split(items, unit=1):
    """[begin, end) of `items` per core, in whole units."""
    count, units = _GRID[0] * _GRID[1], items // unit
    return [(ttnn.CoreCoord(i % _GRID[0], i // _GRID[0]), [i * units // count * unit, (i + 1) * units // count * unit])
            for i in range(count)]


def _cb(index, tiles, cores, dtype=ttnn.bfloat16):
    size = 4096 if dtype == ttnn.float32 else _TILE
    return ttnn.CBDescriptor(total_size=tiles * size, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(index, dtype, size, ttnn.TileDescriptor(ttnn.Tile((32, 32))))])


def _compute(fidelity, fp32, to_dest=()):
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=fp32, dst_full_sync_en=False)
    config.unpack_to_dest_mode.extend(
        ttnn.UnpackToDestMode.UnpackToDestFp32 if i in to_dest else ttnn.UnpackToDestMode.Default for i in range(64))
    return config


_KERNELS = {}


def _kernels(source, key, reader, writer, build):
    """Reader, writer and compute descriptors of one program shape. `build` gives everything that depends only on
    (source, key); the per-call addresses are common runtime args and are replaced on the kept descriptors."""
    kept = _KERNELS.get((source, key))
    if kept is None:
        cores, named, args, compute, defines = build()
        kept = _KERNELS[source, key] = UnifiedKernelDescriptor(
            kernel_source=str(_DIR / source), core_ranges=cores, defines=defines,
            ncrisc_named_compile_time_args=named, brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named, trisc_compute_config=compute,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=args, brisc_args=args, trisc_args=args),
        ).get_kernel_descriptors().kernels
    kept[0].common_runtime_args = reader
    kept[1].common_runtime_args = writer
    return kept


def _empty(shape, dtype, device):
    return ttnn.empty(shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def fir_direct_supported(qkv, taps, bias, history, tokens):
    if bias is not None or history is None or taps is None or len(taps) != 4 or not 32 <= tokens <= 2048 or tokens % 32:
        return False
    if not on_grid(qkv.device()) or qkv.dtype != ttnn.bfloat16 or qkv.layout != ttnn.TILE_LAYOUT:
        return False
    if tuple(qkv.shape)[:2] != (1, tokens) or int(qkv.shape[2]) != 8192:
        return False
    if qkv.is_sharded() or any(t.memory_config() != ttnn.DRAM_MEMORY_CONFIG for t in taps):
        return False
    if any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or tuple(t.shape) != (1, 1, 8192) for t in taps):
        return False
    if tuple(history.shape) != (1, 3, 8192) or history.dtype != ttnn.bfloat16 or history.layout != ttnn.ROW_MAJOR_LAYOUT:
        return False
    mc = history.memory_config()
    return (history.is_sharded() and mc.buffer_type == ttnn.BufferType.L1 and tuple(mc.shard_spec.shape) == (3, 8192)
            and mc.shard_spec.grid.num_cores() == 1)


def fir_direct(qkv, taps, history, tokens, valid_len):
    """(q, k, v) = split(silu(causal_conv(history | qkv))); replaces `history` in place by the last three valid tokens."""
    device = qkv.device()
    q, k, v = (_empty((1, tokens, width), ttnn.bfloat16, device) for width in (2048, 2048, 4096))
    owner = device.worker_core_from_logical_core(
        ttnn.corerange_to_cores(history.memory_config().shard_spec.grid, row_wise=True)[0])
    cores = _core_set()
    rows = tokens // 32
    dram = int(qkv.memory_config().buffer_type == ttnn.BufferType.DRAM)
    kernels = _kernels(
        "gdn_prefill_fir_kernel.cpp", (rows, dram),
        [int(qkv.buffer_address()), *(int(t.buffer_address()) for t in taps), int(history.buffer_address()), owner.x,
         owner.y, int(valid_len), int(qkv.padded_shape[-1]) // 32],
        [int(t.buffer_address()) for t in (q, k, v)],
        lambda: (cores, [("rows", rows), ("input_dram", dram)], _split(256 * rows), _compute(ttnn.MathFidelity.HiFi4, False), []))
    program = ttnn.ProgramDescriptor(
        kernels=kernels, semaphores=[],
        cbs=[_cb(0, 8, cores), _cb(1, 4, cores), _cb(6, 2, cores), _cb(16, 4, cores)])
    ttnn.generic_op([qkv, *taps, history, q, k, v], program)
    return q, k, v


# ---------------------------------------------------------------------------------------------------------------------
# QWEN4_GDN_FAST_RULE=1: the decay/beta scalars and the chunk rule as two programs of our own, bit-identical to the stock
# op chain (sigmoid / softplus chain, chunk_gated_delta_rule, state layout conversions). The rule prepares chunks on 78
# cores and streams them into the L1 of the 32 cores that scan one value head each.
# ---------------------------------------------------------------------------------------------------------------------
_BATCH = 2    # heads per preparation batch
_DEPTH = 6    # chunks in the L1 ring of a scan core; a multiple of _BATCH, at most 8
_SCAN = [(x, y) for x in (2, 5, 8) for y in range(10)] + [(10, 4), (10, 5)]  # value head -> core
_PREP = [(x, y) for y in range(10) for x in range(11) if (x, y) not in _SCAN]


def state_fp32():
    return enabled("QWEN4_GDN_STATE_FP32")


def _rule_cbs():
    f32, full = ttnn.float32, state_fp32()
    ranges = lambda cores: ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])
    prep, scan = ranges(_PREP), ranges(_SCAN)
    # The hand-off ring comes first and covers every core: producers address it by their own copy's address.
    cbs = [_cb(i, n * _DEPTH, _core_set(), f32) for i, n in ((25, 4), (26, 4), (27, 4), (28, 1), (29, 4), (30, 1), (31, 1))]
    b = _BATCH
    cbs += [_cb(i, 4 * b, prep) for i in (0, 1, 2)] + [_cb(i, b, prep, f32) for i in (3, 4)]
    cbs += [_cb(i, 1, prep, f32) for i in (5, 6, 7, 8, 9)] + [_cb(16, b, prep, f32), _cb(32, 3, prep)]
    cbs += [_cb(i, 4 * b, prep, f32) for i in (13, 14, 15)] + [_cb(10, 8 * b, prep, f32)]
    cbs += [_cb(i, 2 * b, prep, f32) for i in (11, 12)] + [_cb(i, b, prep, f32) for i in (17, 18, 19, 20, 21, 22, 23, 24)]
    cbs += [_cb(0, 16, scan), _cb(11, 16, scan), _cb(16, 8, scan, f32)]
    cbs += [_cb(i, 4, scan, f32) for i in (3, 4, 5, 6, 7)] + [_cb(i, 16, scan, f32) for i in ((8,) if full else (1, 8, 9))]
    # The second index of a state buffer is its full-precision view.
    for index, view in ((2, 10), (1, 12)) if full else ((2, 10),):
        state = _cb(index, 16, scan, f32)
        state.format_descriptors = [*state.format_descriptors, *_cb(view, 16, scan, f32).format_descriptors]
        cbs.append(state)
    return prep, scan, cbs


def rule_supported(*args):
    """Decided before the convolution touches the live history: a refusal leaves both states to the stock path."""
    refusal = _rule_refusal(*args)
    if refusal and state_fp32():
        # The stock rule computes a different, drifting state: one prompt must never mix the two.
        raise RuntimeError(f"QWEN4_GDN_STATE_FP32=1 needs the fused prefill rule, which cannot run: {refusal}")
    return not refusal


def _rule_refusal(device, state, ab_weight, scale, bias, heads, tokens, valid_len):
    """Why the fused rule cannot run, or None."""
    if not enabled("QWEN4_GDN_FAST_RULE"):
        return "QWEN4_GDN_FAST_RULE is not 1"
    if not on_grid(device) or heads != (16, 128, 32, 128):
        return f"grid or head layout {heads}"
    if os.environ.get("QWEN_GDN_FP32_G", "1") != "1" or os.environ.get("QWEN4_GDN_PREFILL_PHASED", "1") == "0":
        return "QWEN_GDN_FP32_G or QWEN4_GDN_PREFILL_PHASED is off"
    if not 64 <= tokens <= 2048 or tokens % 64 or not isinstance(valid_len, int) or not 1 <= valid_len <= tokens:
        return f"{tokens} tokens, {valid_len} valid"
    if scale is None or bias is None or any(
            t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or int(t.shape[-1]) != 32 for t in (scale, bias)):
        return "decay scale or bias tensor"
    if state is None or tuple(state.shape) != (1, 32, 128, 128) or state.dtype != ttnn.bfloat16:
        return "recurrent state shape or dtype"
    mc = state.memory_config()
    if (state.layout != ttnn.ROW_MAJOR_LAYOUT or mc.buffer_type != ttnn.BufferType.L1
            or mc.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED or int(mc.shard_spec.shape[1]) != 128
            or mc.shard_spec.orientation != ttnn.ShardOrientation.ROW_MAJOR or int(mc.shard_spec.shape[0]) < 32):
        return "recurrent state layout"
    if ab_weight is None:
        raise RuntimeError("QWEN4_GDN_FAST_RULE=1 must be set when the weights are loaded: the [a | b] projection is missing")
    prep, scan, cbs = _rule_cbs()
    need = max(sum(cb.total_size for cb in cbs if cb.core_ranges != other) for other in (prep, scan))
    free = l1_free(device)
    if free < need:
        print(f"[GDN] fused prefill rule skipped: {free} B of L1 free per core, {need} B needed", flush=True)
        return f"{free} B of L1 free per core, {need} B needed"
    return None


def scalars(ab, bias, scale, tokens):
    """(g FLOAT32, beta BF16), both [1, T, 32] token-major, from the raw [a | b] projection."""
    device, rows = ab.device(), tokens // 32
    g, beta = _empty((1, tokens, 32), ttnn.float32, device), _empty((1, tokens, 32), ttnn.bfloat16, device)
    kernels, cbs = [], []
    # Decay on grid rows 0..5 (66 cores, at most one tile each), beta on rows 6..9.
    for decay, y0, y1, out, dtype in ((1, 0, 5, g, ttnn.float32), (0, 6, 9, beta, ttnn.bfloat16)):
        count = _GRID[0] * (y1 - y0 + 1)
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, y0), ttnn.CoreCoord(_GRID[0] - 1, y1))})
        # INP_FLOAT32 selects the FLOAT32 polynomial of softplus, as ttnn.softplus does for a FLOAT32 input.
        defines = [("DECAY", str(decay))] + ([("INP_FLOAT32", "1")] if decay else [])
        kernels += _kernels(
            "gdn_prefill_scalars_kernel.cpp", (rows, decay),
            [int(t.buffer_address()) for t in (ab, bias, scale)], [int(out.buffer_address())],
            lambda: (cores, [], [(ttnn.CoreCoord(i % _GRID[0], y0 + i // _GRID[0]),
                                  [i * rows // count, (i + 1) * rows // count]) for i in range(count)],
                     _compute(ttnn.MathFidelity.HiFi4, bool(decay)), defines))
        cbs += [_cb(0, 1, cores), _cb(1, 1, cores), _cb(2, 1, cores), _cb(16, 1, cores, dtype)]
    ttnn.generic_op([ab, bias, scale, g, beta], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
    return g, beta


def chunk_rule(q, k, v, g, beta, state, tokens, valid_len):
    """Returns o [32, T, 128] FLOAT32 head-major; the live L1 state is advanced in place."""
    device, chunks = q.device(), tokens // 32
    o = _empty((32, tokens, 128), ttnn.float32, device)
    prep, scan, cbs = _rule_cbs()
    full = state_fp32()
    defines, to_dest = [("STATE_FP32", str(int(full)))], (8, 10, 12) if full else (10,)
    shard = state.memory_config().shard_spec
    shard_rows = int(shard.shape[0])
    named = [("batch", _BATCH), ("chunks", chunks), ("depth", _DEPTH), ("producers", len(_PREP)),
             ("eps", 0x358637BD), ("scale", 0x3DB504F3)]  # 1e-6, 1 / sqrt(128)
    pack = lambda c: c.x | c.y << 16
    where = lambda cores: [pack(device.worker_core_from_logical_core(ttnn.CoreCoord(*c))) for c in cores]

    def scan_build():
        owners = [pack(device.worker_core_from_logical_core(c))
                  for c in ttnn.corerange_to_cores(shard.grid, row_wise=True)]
        args = [(ttnn.CoreCoord(*c), [head, head * 128 % shard_rows, *owners[
            head * 128 // shard_rows:(head * 128 + 127) // shard_rows + 1]]) for head, c in enumerate(_SCAN)]
        return scan, named, args, _compute(ttnn.MathFidelity.HiFi4, True, to_dest), defines

    kernels = _kernels(
        "gdn_prefill_prep_kernel.cpp", (chunks, full), [*(int(t.buffer_address()) for t in (q, k, v, g, beta)), int(valid_len)],
        where(_SCAN), lambda: (prep, named, [(ttnn.CoreCoord(*c), [i]) for i, c in enumerate(_PREP)],
                               _compute(ttnn.MathFidelity.HiFi4, True), defines))
    live = [shard_rows, int(state.buffer_address())]
    kernels = [*kernels, *_kernels("gdn_prefill_scan_kernel.cpp", (chunks, shard_rows, str(shard.grid), full),
                                   [*live, *where(_PREP)], [*live, int(o.buffer_address())], scan_build)]
    semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=_core_set(), initial_value=0) for i in (0, 1)]
    ttnn.generic_op([q, k, v, g, beta, state, o], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=semaphores))
    return o


def rule(q, k, v, ab, bias, scale, state, tokens, valid_len):
    g, beta = scalars(ab, bias, scale, tokens)
    o = chunk_rule(q, k, v, g, beta, state, tokens, valid_len)
    ttnn.deallocate(g)
    ttnn.deallocate(beta)
    return o
