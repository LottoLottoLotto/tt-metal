# SPDX-License-Identifier: Apache-2.0
"""110-core DRAM-streaming tile-direct GDN prefill head-to-token + gate kernel."""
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


def _tile_cb(idx: int, num_tiles: int, cs, dtype=ttnn.bfloat16) -> ttnn.CBDescriptor:
    tile = ttnn.TileDescriptor(ttnn.Tile((32, 32)))
    tile_bytes = 4096 if dtype == ttnn.float32 else 2048
    return ttnn.CBDescriptor(
        total_size=num_tiles * tile_bytes,
        core_ranges=cs,
        format_descriptors=[ttnn.CBFormatDescriptor(idx, dtype, tile_bytes, tile)],
    )


def gdn_prefill_head_gate(normalized: ttnn.Tensor, gate: ttnn.Tensor, use_silu: bool = False) -> ttnn.Tensor:
    """Fused permute([1,32,T,128]->[1,1,T,4096]) * act(gate) on 110 cores, TILE layout; inputs in DRAM or L1, output in DRAM."""
    memory = gate.memory_config()
    if normalized.memory_config() != memory:
        raise ValueError("head_gate reads both inputs from the same interleaved memory")
    device = normalized.device()
    rows = int(normalized.shape[-2])
    rows_tiles = rows // 32
    head_stride = rows_tiles * 4
    total_items = rows_tiles * 128
    is_fp32 = normalized.dtype == ttnn.float32
    out_shape = [1, rows, 4096] if len(gate.shape) == 3 else [1, 1, rows, 4096]
    out = ttnn.empty(out_shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cs, ranges = _full_grid_work(device, total_items)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=is_fp32, math_approx_mode=False,
    )
    defines = [
        ("GDN_GATE_USE_SILU", "1" if use_silu else "0"),
        ("GDN_NORM_FP32", "1" if is_fp32 else "0"),
        ("GDN_IN_DRAM", "true" if memory.buffer_type == ttnn.BufferType.DRAM else "false"),
    ]
    kernel = UnifiedKernelDescriptor(
        kernel_source=str(_DIR / "gdn_prefill_head_gate_kernel.cpp"),
        core_ranges=cs,
        defines=defines,
        ncrisc_common_runtime_args=[int(normalized.buffer_address()), int(gate.buffer_address()), head_stride],
        brisc_common_runtime_args=[int(out.buffer_address())],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=ranges, brisc_args=ranges, trisc_args=ranges,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=kernel.get_kernel_descriptors().kernels,
        cbs=[_tile_cb(0, 4, cs, normalized.dtype), _tile_cb(1, 4, cs, ttnn.bfloat16), _tile_cb(16, 4, cs, ttnn.bfloat16)],
        semaphores=[],
    )
    ttnn.generic_op([normalized, gate, out], prog)
    return out
