# SPDX-License-Identifier: Apache-2.0
"""110-core DRAM-streaming fused prefill Hyper-Connection kernels."""
from __future__ import annotations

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
