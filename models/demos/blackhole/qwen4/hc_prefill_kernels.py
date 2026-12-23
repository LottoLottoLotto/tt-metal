# SPDX-License-Identifier: Apache-2.0
"""110-core DRAM-streaming fused prefill Hyper-Connection kernels."""
from __future__ import annotations

import struct
from pathlib import Path
import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (
    PerCoreRuntimeArgsDescriptor,
    UnifiedKernelDescriptor,
)

_DIR = Path(__file__).resolve().parent


def _full_grid_work(device, total_items: int):
    grid = device.compute_with_storage_grid_size()
    n_cores = min(total_items, grid.x * grid.y)
    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(n_cores)]
    cs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    ranges = []
    for i, c in enumerate(cores):
        b = (i * total_items) // n_cores
        e = ((i + 1) * total_items) // n_cores
        ranges.append((c, [b, e]))
    return cs, ranges


def _bf16_cb(idx: int, num_tiles: int, cs, dtype=ttnn.bfloat16) -> ttnn.CBDescriptor:
    tile = ttnn.TileDescriptor(ttnn.Tile((32, 32)))
    tile_bytes = 1088 if dtype == ttnn.bfloat8_b else 2048
    return ttnn.CBDescriptor(
        total_size=num_tiles * tile_bytes,
        core_ranges=cs,
        format_descriptors=[ttnn.CBFormatDescriptor(idx, dtype, tile_bytes, tile)],
    )


def hc_prefill_pack4(hn4: ttnn.Tensor) -> ttnn.Tensor:
    """[1, 4, T, 2048] DRAM BF16 TILE -> [1, 1, T, 8192] DRAM BF16 TILE (bit-identical, 1 launch)."""
    device = hn4.device()
    rows = int(hn4.shape[-2])
    rows_tiles = rows // 32
    items = rows_tiles * 64
    out = ttnn.empty([1, 1, rows, 8192], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cs, ranges = _full_grid_work(device, items)
    kernel = UnifiedKernelDescriptor(
        kernel_source=str(_DIR / "hc_prefill_pack4_kernel.cpp"),
        core_ranges=cs,
        ncrisc_common_runtime_args=[int(hn4.buffer_address()), items],
        brisc_common_runtime_args=[int(out.buffer_address())],
        trisc_compute_config=ttnn.ComputeConfigDescriptor(),
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=ranges, brisc_args=ranges, trisc_args=ranges,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=kernel.get_kernel_descriptors().kernels,
        cbs=[_bf16_cb(0, 8, cs)],
        semaphores=[],
    )
    ttnn.generic_op([hn4, out], prog)
    return out


def hc_prefill_mix_reduce(w4: ttnn.Tensor, hn4: ttnn.Tensor) -> ttnn.Tensor:
    """Fused 0.25 * sum_{s=0..3} (w4[s] * hn4[s]) on 110 cores in FP32 DEST -> [1, 1, T, 2048] DRAM BF16."""
    device = w4.device()
    rows = int(w4.shape[-2])
    rows_tiles = rows // 32
    items = rows_tiles * 64
    out = ttnn.empty([1, 1, rows, 2048], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cs, ranges = _full_grid_work(device, items)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False,
    )
    kernel = UnifiedKernelDescriptor(
        kernel_source=str(_DIR / "hc_prefill_mix_reduce_kernel.cpp"),
        core_ranges=cs,
        ncrisc_common_runtime_args=[int(w4.buffer_address()), int(hn4.buffer_address()), items],
        brisc_common_runtime_args=[int(out.buffer_address()), 0, items],
        trisc_common_runtime_args=[0, 0, items],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=ranges, brisc_args=ranges, trisc_args=ranges,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=kernel.get_kernel_descriptors().kernels,
        cbs=[_bf16_cb(0, 8, cs), _bf16_cb(1, 8, cs), _bf16_cb(16, 2, cs)],
        semaphores=[],
    )
    ttnn.generic_op([w4, hn4, out], prog)
    return out


def hc_prefill_combine(hyper_x: ttnn.Tensor, block_out: ttnn.Tensor, inj_raw: ttnn.Tensor) -> ttnn.Tensor:
    """Fused hyper_x + 2*sigmoid(inj_raw) * block_out on 110 cores -> [1, 4, T, 2048] DRAM BF16."""
    device = hyper_x.device()
    rows = int(hyper_x.shape[-2])
    rows_tiles = rows // 32
    items = rows_tiles * 64
    out = ttnn.empty([1, 4, rows, 2048], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cs, ranges = _full_grid_work(device, items)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False, math_approx_mode=False,
    )
    kernel = UnifiedKernelDescriptor(
        kernel_source=str(_DIR / "hc_prefill_combine_kernel.cpp"),
        core_ranges=cs,
        ncrisc_common_runtime_args=[int(hyper_x.buffer_address()), int(block_out.buffer_address()), int(inj_raw.buffer_address()), items],
        brisc_common_runtime_args=[int(out.buffer_address()), 0, 0, items],
        trisc_common_runtime_args=[0, 0, 0, items],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=ranges, brisc_args=ranges, trisc_args=ranges,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=kernel.get_kernel_descriptors().kernels,
        cbs=[_bf16_cb(0, 8, cs), _bf16_cb(1, 2, cs), _bf16_cb(2, 8, cs), _bf16_cb(3, 1, cs), _bf16_cb(16, 8, cs)],
        semaphores=[],
    )
    ttnn.generic_op([hyper_x, block_out, inj_raw, out], prog)
    return out


def hc_prefill_scale_pack4(n0: ttnn.Tensor, norm_w: ttnn.Tensor) -> ttnn.Tensor:
    """Fused (n0 * norm_w) + pack4 [1, 4, T, 2048] -> [1, 1, T, 8192] DRAM BF16 TILE on 110 cores."""
    device = n0.device()
    rows = int(n0.shape[-2])
    rows_tiles = rows // 32
    items = rows_tiles * 64
    out = ttnn.empty([1, 1, rows, 8192], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cs, ranges = _full_grid_work(device, items)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False, math_approx_mode=False,
    )
    kernel = UnifiedKernelDescriptor(
        kernel_source=str(_DIR / "hc_prefill_scale_pack4_kernel.cpp"),
        core_ranges=cs,
        ncrisc_common_runtime_args=[int(n0.buffer_address()), int(norm_w.buffer_address()), items],
        brisc_common_runtime_args=[int(out.buffer_address()), 0, items],
        trisc_common_runtime_args=[0, 0, items],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=ranges, brisc_args=ranges, trisc_args=ranges,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=kernel.get_kernel_descriptors().kernels,
        cbs=[_bf16_cb(0, 8, cs), _bf16_cb(1, 8, cs), _bf16_cb(16, 8, cs)],
        semaphores=[],
    )
    ttnn.generic_op([n0, norm_w, out], prog)
    return out


def hc_prefill_mix_reduce_w8(w8: ttnn.Tensor, hn8: ttnn.Tensor) -> ttnn.Tensor:
    """Fused 0.25 * sum_{s=0..3} (w8[s] * hn8[s]) from [1, 1, T, 8192] -> [1, 1, T, 2048] DRAM BF16."""
    device = w8.device()
    rows = int(w8.shape[-2])
    rows_tiles = rows // 32
    items = rows_tiles * 64
    w_dtype, h_dtype = w8.dtype, hn8.dtype
    w_tb = 1088 if w_dtype == ttnn.bfloat8_b else 2048
    h_tb = 1088 if h_dtype == ttnn.bfloat8_b else 2048
    out = ttnn.empty([1, 1, rows, 2048], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cs, ranges = _full_grid_work(device, items)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False,
    )
    kernel = UnifiedKernelDescriptor(
        kernel_source=str(_DIR / "hc_prefill_mix_reduce_w8_kernel.cpp"),
        core_ranges=cs,
        defines=[("HC_W_TILE_BYTES", str(w_tb)), ("HC_H_TILE_BYTES", str(h_tb))],
        ncrisc_common_runtime_args=[int(w8.buffer_address()), int(hn8.buffer_address())],
        brisc_common_runtime_args=[int(out.buffer_address())],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=ranges, brisc_args=ranges, trisc_args=ranges,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=kernel.get_kernel_descriptors().kernels,
        cbs=[_bf16_cb(0, 8, cs, w_dtype), _bf16_cb(1, 8, cs, h_dtype), _bf16_cb(16, 2, cs)],
        semaphores=[],
    )
    ttnn.generic_op([w8, hn8, out], prog)
    return out


# Upper bound of the circular buffers of hc_prefill_stream on one core (with combine, BFP8 weights).
_STREAM_L1_BYTES = 920 * 1024
_WEIGHT_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}
_STREAM_COLS = 8  # workers sit in an 8-wide rectangle, one 32-token tile row per core


def _dram_tile(t: ttnn.Tensor, shape: tuple, dtype=ttnn.bfloat16) -> bool:
    return (
        tuple(t.shape) == shape
        and tuple(t.padded_shape) == shape
        and t.dtype == dtype
        and t.layout == ttnn.TILE_LAYOUT
        and t.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    )


def hc_prefill_stream_supports(
    hyper_x: ttnn.Tensor, norm_w: ttnn.Tensor, w_down: ttnn.Tensor, w_up: ttnn.Tensor,
    block_out: ttnn.Tensor | None = None, inj_raw: ttnn.Tensor | None = None,
) -> bool:
    """True when hc_prefill_stream can run these tensors; callers keep the separate ops otherwise."""
    if len(hyper_x.shape) != 4:
        return False
    rows = int(hyper_x.shape[-2])
    n = rows // 32
    if rows % 32 or not 2 <= n <= 64 or (n > _STREAM_COLS and n % _STREAM_COLS):
        return False
    if not _dram_tile(hyper_x, (1, 4, rows, 2048)):
        return False
    if (
        tuple(norm_w.shape) != (1, 4, 1, 2048)
        or norm_w.dtype != ttnn.bfloat16
        or norm_w.layout != ttnn.TILE_LAYOUT
        or norm_w.memory_config() != ttnn.DRAM_MEMORY_CONFIG
    ):
        return False
    for w, shapes in ((w_down, ((8192, 288), (8192, 256))), (w_up, ((256, 8192),))):
        if (
            tuple(w.shape)[-2:] not in shapes
            or w.dtype not in (ttnn.bfloat8_b, ttnn.bfloat4_b)
            or w.layout != ttnn.TILE_LAYOUT
            or w.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            return False
    if (block_out is None) != (inj_raw is None):
        return False
    if block_out is not None and not (_dram_tile(block_out, (1, 1, rows, 2048)) and _dram_tile(inj_raw, (1, 1, rows, 32))):
        return False
    device = hyper_x.device()
    if not ttnn.device.is_blackhole(device):
        return False
    if isinstance(device, ttnn.MeshDevice) and device.get_num_devices() != 1:
        return False
    grid = device.compute_with_storage_grid_size()
    if grid.x < _STREAM_COLS + 1 or grid.y < 8:
        return False
    return ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank >= _STREAM_L1_BYTES


def hc_prefill_stream(
    hyper_x: ttnn.Tensor,
    norm_w: ttnn.Tensor,
    w_down: ttnn.Tensor,
    w_up: ttnn.Tensor,
    eps: float,
    block_out: ttnn.Tensor | None = None,
    inj_raw: ttnn.Tensor | None = None,
) -> tuple[ttnn.Tensor | None, ttnn.Tensor, ttnn.Tensor | None]:
    """One program for [combine(hyper_x, block_out, inj_raw) +] mix of the next hyper-connection.

    Returns (hyper_out [1,4,T,2048] or None without block_out, mixed [1,1,T,2048], inj [1,1,T,32] or None when
    w_down has no injection columns), bit-identical to the separate ttnn ops.
    """
    if not hc_prefill_stream_supports(hyper_x, norm_w, w_down, w_up, block_out, inj_raw):
        raise ValueError("unsupported hc_prefill_stream shape/dtype/grid; use the separate ops")
    device = hyper_x.device()
    rows = int(hyper_x.shape[-2])
    n = rows // 32
    combine = block_out is not None
    down_w = int(w_down.shape[-1]) // 32

    def _empty(shape):
        return ttnn.empty(
            shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    hyper_out = _empty([1, 4, rows, 2048]) if combine else None
    mixed = _empty([1, 1, rows, 2048])
    inj_out = _empty([1, 1, rows, 32]) if down_w == 9 else None

    cols = min(n, _STREAM_COLS)
    grid_rows = (n + cols - 1) // cols
    workers = [ttnn.CoreCoord(i % cols, i // cols) for i in range(n)]
    senders = [ttnn.CoreCoord(_STREAM_COLS, y) for y in range(3)]
    cs = ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cols - 1, grid_rows - 1)),
            ttnn.CoreRange(senders[0], senders[-1]),
        }
    )
    args = [(c, [0, i]) for i, c in enumerate(workers)] + [(c, [i + 1, 0]) for i, c in enumerate(senders)]
    p0 = device.worker_core_from_logical_core(workers[0])
    p1 = device.worker_core_from_logical_core(workers[-1])
    sender_xy = [int(v) for c in senders for p in (device.worker_core_from_logical_core(c),) for v in (p.x, p.y)]

    tile = ttnn.TileDescriptor(ttnn.Tile((32, 32)))
    wd_b, wu_b = _WEIGHT_TILE_BYTES[w_down.dtype], _WEIGHT_TILE_BYTES[w_up.dtype]
    bf16, fp32 = ttnn.bfloat16, ttnn.float32

    def _cb(total, *formats):
        return ttnn.CBDescriptor(
            total_size=total,
            core_ranges=cs,
            format_descriptors=[ttnn.CBFormatDescriptor(i, dt, b, tile) for i, dt, b in formats],
        )

    wd_chunk = 4 * down_w
    cbs = [
        # residual as read / x / x * inv_rms / hn are updated in place in one row buffer
        _cb(256 * 2048, (0, bf16, 2048), (4, bf16, 2048), (5, bf16, 2048), (6, bf16, 2048)),
        _cb(2 * 8 * 2048, (13, bf16, 2048)),
        _cb(2 * wd_chunk * wd_b, (14, w_down.dtype, wd_b)),
        _cb(2 * 32 * wu_b, (15, w_up.dtype, wu_b)),
        _cb(4 * 4096, (10, fp32, 4096)),
        _cb(2048, (11, bf16, 2048)),
        _cb(2048, (12, bf16, 2048)),
        _cb(8 * 2048, (16, bf16, 2048)),
        _cb(2 * 2048, (17, bf16, 2048)),
        _cb(8 * 2048, (19, bf16, 2048)),
        _cb(4 * 2048, (21, bf16, 2048)),
    ]
    cbs += [
        _cb(8 * 4096, (7, bf16, 2048), (8, fp32, 4096), (20, bf16, 2048)),  # never live together
        _cb(4 * 4096, (9, fp32, 4096)),
        _cb(8 * 2048, (18, bf16, 2048)),
        _cb(12 * 4096, (22, fp32, 4096), (23, fp32, 4096)),  # never live together
    ]
    if combine:
        cbs += [
            _cb(16 * 2048, (1, bf16, 2048)),
            _cb(4 * 2048, (2, bf16, 2048)),
            _cb(4 * 2048, (3, bf16, 2048)),
        ]
    if sum(cb.total_size for cb in cbs) > _STREAM_L1_BYTES:
        raise ValueError("hc_prefill_stream circular buffers exceed the checked L1 bound")

    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False, dst_full_sync_en=False
    )
    unpack = [ttnn.UnpackToDestMode.Default] * 64
    unpack[22] = ttnn.UnpackToDestMode.UnpackToDestFp32
    unpack[23] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute.unpack_to_dest_mode.extend(unpack)
    defines = [
        ("HC_COMBINE", str(int(combine))),
        ("HC_DOWN_W", str(down_w)),
        ("HC_WD_BYTES", str(wd_b)),
        ("HC_WU_BYTES", str(wu_b)),
    ]
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]

    def _addr(t):
        return int(t.buffer_address()) if t is not None else 0

    kernel = UnifiedKernelDescriptor(
        kernel_source=str(_DIR / "hc_prefill_stream_kernel.cpp"),
        core_ranges=cs,
        defines=defines,
        ncrisc_common_runtime_args=[_addr(hyper_x), _addr(block_out), _addr(inj_raw), n * 64]
        + sender_xy
        + [_addr(norm_w), _addr(w_down), _addr(w_up), eps_bits],
        brisc_common_runtime_args=[_addr(hyper_out), _addr(mixed), _addr(inj_out), n * 64, n]
        + [int(p0.x), int(p0.y), int(p1.x), int(p1.y)],
        trisc_common_runtime_args=[eps_bits],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=args, brisc_args=args, trisc_args=args,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=kernel.get_kernel_descriptors().kernels,
        cbs=cbs,
        semaphores=[
            ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=cs, initial_value=0)
            for i in range(6)
        ],
    )
    io = [hyper_x, norm_w, w_down, w_up] + ([block_out, inj_raw] if combine else [])
    io += [t for t in (inj_out, hyper_out, mixed) if t is not None]
    ttnn.generic_op(io, prog)
    return hyper_out, mixed, inj_out
