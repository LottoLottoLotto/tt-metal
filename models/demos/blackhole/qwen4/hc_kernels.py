# SPDX-License-Identifier: Apache-2.0
"""Fused 64-core L1 TT-Metal kernels for Qwen4 Hyper-Connections (M=1..16, Metal-traceable)."""

from __future__ import annotations

from pathlib import Path
import struct
import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (
    PerCoreRuntimeArgsDescriptor,
    UnifiedKernelDescriptor,
)

_DIR = Path(__file__).resolve().parent
_PACK_KERNEL = str(_DIR / "hc_pack_kernel.cpp")
_MIX_KERNEL = str(_DIR / "hc_mix_reduce_kernel.cpp")
_COMBINE_KERNEL = str(_DIR / "hc_combine_kernel.cpp")
_SILU_LOW_KERNEL = str(_DIR / "hc_silu_low_kernel.cpp")
_SUMK_SILU_KERNEL = str(_DIR / "hc_sumk_silu_kernel.cpp")
_SCALE_PACK_KERNEL = str(_DIR / "hc_scale_pack_kernel.cpp")
_RMSNORM_PACK_KERNEL = str(_DIR / "hc_rmsnorm_pack_kernel.cpp")
_DOWN_SILU_KERNEL = str(_DIR / "hc_down_silu_kernel.cpp")
_UP_MIX_KERNEL = str(_DIR / "hc_up_mix_kernel.cpp")
_COMBINE_RMSNORM_KERNEL = str(_DIR / "hc_combine_rmsnorm_kernel.cpp")
_PLE_RING_COMMIT_KERNEL = str(_DIR / "ple_ring_commit_kernel.cpp")
_PLE_CONV_ADD_KERNEL = str(_DIR / "ple_conv_add_kernel.cpp")
_PLE_CONV_ADD_BATCHED_KERNEL = str(_DIR / "ple_conv_add_batched_kernel.cpp")
_V2_SELECT_ROW_KERNEL = str(_DIR / "v2_select_row_kernel.cpp")
_PLE_GATE_KERNEL = str(_DIR / "ple_gate_kernel.cpp")

_GRID_X = 11
_TILE_BYTES = 2048
_COLS = 64

_CORE_LIST = [ttnn.CoreCoord(x, y) for y in range(8) for x in range(8)]
_CORES = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
_COL_OFFSETS = [(c, [i]) for i, c in enumerate(_CORE_LIST)]

_SILU_CORE_LIST = [ttnn.CoreCoord(x, 0) for x in range(8)]
_SILU_CORES = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
_SILU_OFFSETS = [(c, [i]) for i, c in enumerate(_SILU_CORE_LIST)]

_SUMK_CORE_LIST = [ttnn.CoreCoord(x, 0) for x in range(9)]
_SUMK_CORES = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(8, 0))})
_SUMK_OFFSETS = [(c, [i]) for i, c in enumerate(_SUMK_CORE_LIST)]
_TILE_DESC = ttnn.TileDescriptor(ttnn.Tile((32, 32)))


def _cb(index: int, num_tiles: int, cores=_CORES):
    return ttnn.CBDescriptor(
        total_size=num_tiles * _TILE_BYTES,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(index, ttnn.bfloat16, _TILE_BYTES, _TILE_DESC)],
    )


def _is_dram(t: ttnn.Tensor) -> str:
    return "1" if t.memory_config().buffer_type == ttnn.BufferType.DRAM else "0"


_RMSNORM_ARGS_CACHE: dict[int, tuple] = {}


def _get_rmsnorm_per_core_args(device):
    key = id(device)
    if key in _RMSNORM_ARGS_CACHE:
        return _RMSNORM_ARGS_CACHE[key]
    ncrisc_args = []
    brisc_args = []
    trisc_args = []
    for s in range(4):
        red_phys = device.worker_core_from_logical_core(ttnn.CoreCoord(0, 2 * s))
        end_phys = device.worker_core_from_logical_core(ttnn.CoreCoord(7, 2 * s + 1))
        m_sx, m_sy = int(red_phys.x), int(red_phys.y)
        m_ex, m_ey = int(end_phys.x), int(end_phys.y)
        for local_id in range(16):
            lx = local_id % 8
            ly = 2 * s + (local_id // 8)
            c = ttnn.CoreCoord(lx, ly)
            ncrisc_args.append((c, [s, local_id, m_sx, m_sy]))
            brisc_args.append((c, [s, local_id, m_sx, m_sy, m_ex, m_ey]))
            trisc_args.append((c, [local_id]))
    val = (ncrisc_args, brisc_args, trisc_args)
    _RMSNORM_ARGS_CACHE[key] = val
    return val


def hc_rmsnorm_pack(
    hyper_x: ttnn.Tensor,
    norm_w: ttnn.Tensor,
    eps: float = 1e-6,
    split_k: int = 32,
) -> ttnn.Tensor:
    """Fused 64-core (4 streams x 16 cores) L1 RMSNorm + norm_w scale + split-K pack."""
    rows = int(hyper_x.shape[2])
    device = hyper_x.device()
    out = ttnn.empty(
        [1, split_k, rows, 8192 // split_k],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    ncrisc_args, brisc_args, trisc_args = _get_rmsnorm_per_core_args(device)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    desc = UnifiedKernelDescriptor(
        kernel_source=_RMSNORM_PACK_KERNEL,
        core_ranges=_CORES,
        defines=[("HC_X_IS_DRAM", _is_dram(hyper_x))],
        ncrisc_common_runtime_args=[int(hyper_x.buffer_address()), int(norm_w.buffer_address()), rows],
        brisc_common_runtime_args=[int(out.buffer_address())],
        trisc_common_runtime_args=[eps_bits],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=ncrisc_args,
            brisc_args=brisc_args,
            trisc_args=trisc_args,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[
            _cb(0, 4),   # kX
            _cb(1, 4),   # kW
            _cb(2, 1),   # kScaler
            _cb(3, 1),   # kX2
            _cb(4, 1),   # kPart
            _cb(5, 16),  # kGather
            _cb(6, 1),   # kInvRmsSrc
            _cb(7, 1),   # kInvRms
            _cb(8, 4),   # kTmp
            _cb(16, 4),  # kOut
        ],
        semaphores=[
            ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=_CORES, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_type=ttnn.CoreType.WORKER, core_ranges=_CORES, initial_value=0),
            ttnn.SemaphoreDescriptor(id=2, core_type=ttnn.CoreType.WORKER, core_ranges=_CORES, initial_value=1),
        ],
    )
    ttnn.generic_op([hyper_x, norm_w, out], prog)
    return out


_DOWN_CORES = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(8, 7))})
_DOWN_CORES_8 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
_DOWN_ARGS_CACHE: dict[tuple[int, int], tuple] = {}


def _get_down_per_core_args(device, n_cols: int = 9):
    key = (id(device), n_cols)
    if key in _DOWN_ARGS_CACHE:
        return _DOWN_ARGS_CACHE[key]
    ncrisc_args = []
    brisc_args = []
    trisc_args = []
    for col in range(n_cols):
        red_phys = device.worker_core_from_logical_core(ttnn.CoreCoord(col, 0))
        rx, ry = int(red_phys.x), int(red_phys.y)
        for kc in range(8):
            c = ttnn.CoreCoord(col, kc)
            ncrisc_args.append((c, [col, kc, rx, ry]))
            brisc_args.append((c, [col, kc]))
            trisc_args.append((c, [col, kc]))
    val = (ncrisc_args, brisc_args, trisc_args)
    _DOWN_ARGS_CACHE[key] = val
    return val


def hc_down_silu(
    hn: ttnn.Tensor,
    w_down_inj: ttnn.Tensor,
    use_combine: bool = True,
) -> tuple[ttnn.Tensor, ttnn.Tensor | None]:
    """Fused 72-core (9x8) or 64-core (8x8) Split-K w_down_inj + Reduce + SiLU/2*Sigmoid -> (low_act, inj_raw)."""
    rows = int(hn.shape[2])
    device = hn.device()
    n_cols = int(w_down_inj.shape[-1]) // 32
    cores = _DOWN_CORES if n_cols == 9 else _DOWN_CORES_8
    low_act = ttnn.empty(
        [1, 1, rows, 256], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    inj_raw = ttnn.empty(
        [1, 1, rows, 32], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    w_dtype = w_down_inj.dtype
    if w_dtype == ttnn.bfloat8_b:
        w_tile_bytes = 1088
    elif w_dtype == ttnn.bfloat4_b:
        w_tile_bytes = 576
    else:
        w_tile_bytes = 2048
    ncrisc_args, brisc_args, trisc_args = _get_down_per_core_args(device, n_cols)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=True,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    desc = UnifiedKernelDescriptor(
        kernel_source=_DOWN_SILU_KERNEL,
        core_ranges=cores,
        defines=[("HC_A_IS_DRAM", _is_dram(hn)), ("HC_W_TILE_BYTES", str(w_tile_bytes)), ("HC_N_COLS", str(n_cols))],
        ncrisc_common_runtime_args=[int(hn.buffer_address()), int(w_down_inj.buffer_address())],
        brisc_common_runtime_args=[int(low_act.buffer_address()), int(inj_raw.buffer_address()), int(hn.buffer_address())],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=ncrisc_args,
            brisc_args=brisc_args,
            trisc_args=trisc_args,
        ),
    )
    cb_b = ttnn.CBDescriptor(
        total_size=16 * w_tile_bytes,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(1, w_dtype, w_tile_bytes, _TILE_DESC)],
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[
            _cb(0, 16, cores),
            cb_b,
            _cb(2, 1, cores),
            _cb(3, 8, cores),
            _cb(16, 1, cores),
        ],
        semaphores=[
            ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=cores, initial_value=0),
        ],
    )
    ttnn.generic_op([hn, w_down_inj, low_act, inj_raw], prog)
    if not use_combine:
        ttnn.deallocate(inj_raw)
        return low_act, None
    return low_act, inj_raw




def hc_up_mix(
    low_act: ttnn.Tensor,
    w_up: ttnn.Tensor,
    hn: ttnn.Tensor,
) -> ttnn.Tensor:
    """Fused 64-core Dual-NoC w_up [256,8192] + Sigmoid + 0.25*sum(w8*hn) -> [1,1,M,2048] L1."""
    rows = int(hn.shape[2])
    device = hn.device()
    out = ttnn.empty(
        [1, 1, rows, 2048], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    w_dtype = w_up.dtype
    if w_dtype == ttnn.bfloat8_b:
        w_tile_bytes = 1088
    elif w_dtype == ttnn.bfloat4_b:
        w_tile_bytes = 576
    else:
        w_tile_bytes = 2048
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=True,
        fp32_dest_acc_en=False,
        dst_full_sync_en=False,
    )
    p0 = device.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
    p1 = device.worker_core_from_logical_core(ttnn.CoreCoord(7, 7))
    desc = UnifiedKernelDescriptor(
        kernel_source=_UP_MIX_KERNEL,
        core_ranges=_CORES,
        defines=[
            ("HC_LOW_IS_DRAM", _is_dram(low_act)),
            ("HC_HN_IS_DRAM", _is_dram(hn)),
            ("HC_W_TILE_BYTES", str(w_tile_bytes)),
        ],
        ncrisc_common_runtime_args=[int(w_up.buffer_address())],
        brisc_common_runtime_args=[
            int(low_act.buffer_address()), int(hn.buffer_address()), int(out.buffer_address()), int(w_up.buffer_address()),
            int(p0.x), int(p0.y), int(p1.x), int(p1.y),
        ],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=_COL_OFFSETS,
            brisc_args=_COL_OFFSETS,
        ),
    )
    cb_w0 = ttnn.CBDescriptor(
        total_size=16 * w_tile_bytes,
        core_ranges=_CORES,
        format_descriptors=[ttnn.CBFormatDescriptor(1, w_dtype, w_tile_bytes, _TILE_DESC)],
    )
    cb_w1 = ttnn.CBDescriptor(
        total_size=16 * w_tile_bytes,
        core_ranges=_CORES,
        format_descriptors=[ttnn.CBFormatDescriptor(4, w_dtype, w_tile_bytes, _TILE_DESC)],
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[
            _cb(0, 8),   # kLow
            cb_w0,       # kW0 (s=0,1)
            _cb(2, 4),   # kHn
            _cb(3, 4),   # kW8
            cb_w1,       # kW1 (s=2,3)
            _cb(16, 1),  # kOut
        ],
        semaphores=[
            ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=_CORES, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_type=ttnn.CoreType.WORKER, core_ranges=_CORES, initial_value=1),
        ],
    )
    ttnn.generic_op([low_act, w_up, hn, out], prog)
    return out


def hc_scale_pack(n0: ttnn.Tensor, norm_w: ttnn.Tensor, split_k: int = 32) -> ttnn.Tensor:
    """Fused 64-core L1 norm-weight multiply + split-K pack: [1,4,M,2048] -> [1,split_k,M,8192//split_k]."""
    rows = int(n0.shape[2])
    out = ttnn.empty(
        [1, split_k, rows, 8192 // split_k],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=n0.device(),
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        dst_full_sync_en=False,
    )
    desc = UnifiedKernelDescriptor(
        kernel_source=_SCALE_PACK_KERNEL,
        core_ranges=_CORES,
        defines=[("HC_N0_IS_DRAM", _is_dram(n0))],
        ncrisc_common_runtime_args=[int(n0.buffer_address()), int(norm_w.buffer_address()), rows],
        brisc_common_runtime_args=[int(out.buffer_address())],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=_COL_OFFSETS,
            brisc_args=_COL_OFFSETS,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[_cb(0, 4), _cb(1, 4), _cb(16, 4)],
        semaphores=[],
    )
    ttnn.generic_op([n0, norm_w, out], prog)
    return out


def hc_pack_4to_splitk(hn4: ttnn.Tensor, split_k: int = 64) -> ttnn.Tensor:
    """Pack [1, 4, M, 2048] BF16 TILE -> [1, split_k, M, 8192//split_k] BF16 L1 TILE (identical tile order!)."""
    rows = int(hn4.shape[2])
    out = ttnn.empty(
        [1, split_k, rows, 8192 // split_k],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=hn4.device(),
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    desc = UnifiedKernelDescriptor(
        kernel_source=_PACK_KERNEL,
        core_ranges=_CORES,
        defines=[("HC_IN_IS_DRAM", _is_dram(hn4))],
        ncrisc_common_runtime_args=[int(hn4.buffer_address())],
        brisc_common_runtime_args=[int(out.buffer_address())],
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=_COL_OFFSETS,
            brisc_args=_COL_OFFSETS,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[_cb(0, 4)],
        semaphores=[],
    )
    ttnn.generic_op([hn4, out], prog)
    return out


def hc_sumk_silu(di_k: ttnn.Tensor, use_combine: bool = True) -> tuple[ttnn.Tensor, ttnn.Tensor | None]:
    """9-core L1 reduction over split_k partials + SiLU on cols 0..7 -> (low_act [1,1,M,256], inj_raw [1,1,M,32])."""
    split_k = int(di_k.shape[1])
    rows = int(di_k.shape[2])
    low_act = ttnn.empty(
        [1, 1, rows, 256],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=di_k.device(),
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    inj_raw = ttnn.empty(
        [1, 1, rows, 32],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=di_k.device(),
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    desc = UnifiedKernelDescriptor(
        kernel_source=_SUMK_SILU_KERNEL,
        core_ranges=_SUMK_CORES,
        defines=[("HC_IN_IS_DRAM", _is_dram(di_k)), ("HC_SPLIT_K", str(split_k))],
        ncrisc_common_runtime_args=[int(di_k.buffer_address())],
        brisc_common_runtime_args=[int(low_act.buffer_address()), int(inj_raw.buffer_address())],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=_SUMK_OFFSETS,
            trisc_args=_SUMK_OFFSETS,
            brisc_args=_SUMK_OFFSETS,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[_cb(0, 8, _SUMK_CORES), _cb(16, 1, _SUMK_CORES)],
        semaphores=[],
    )
    ttnn.generic_op([di_k, low_act, inj_raw], prog)
    if not use_combine:
        ttnn.deallocate(inj_raw)
        return low_act, None
    return low_act, inj_raw




def hc_pack_4to1(hn4: ttnn.Tensor) -> ttnn.Tensor:
    """Pack [1, 4, M, 2048] BF16 TILE -> [1, 1, M, 8192] BF16 L1 TILE (1 <= M <= 32)."""
    rows = int(hn4.shape[2])
    out = ttnn.empty(
        [1, 1, rows, 8192],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=hn4.device(),
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    desc = UnifiedKernelDescriptor(
        kernel_source=_PACK_KERNEL,
        core_ranges=_CORES,
        defines=[("HC_IN_IS_DRAM", _is_dram(hn4))],
        ncrisc_common_runtime_args=[int(hn4.buffer_address())],
        brisc_common_runtime_args=[int(out.buffer_address())],
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=_COL_OFFSETS,
            brisc_args=_COL_OFFSETS,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[_cb(0, 4)],
        semaphores=[],
    )
    ttnn.generic_op([hn4, out], prog)
    return out


def hc_mix_reduce(w8: ttnn.Tensor, hn4: ttnn.Tensor) -> ttnn.Tensor:
    """Fused 0.25 * sum_{s=0..3} (w8[s] * hn4[s]) -> [1, 1, M, 2048] BF16 L1 TILE (1 <= M <= 32)."""
    rows = int(hn4.shape[2])
    out = ttnn.empty(
        [1, 1, rows, 2048],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=hn4.device(),
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    desc = UnifiedKernelDescriptor(
        kernel_source=_MIX_KERNEL,
        core_ranges=_CORES,
        defines=[("HC_W_IS_DRAM", _is_dram(w8)), ("HC_H_IS_DRAM", _is_dram(hn4))],
        ncrisc_common_runtime_args=[int(w8.buffer_address()), int(hn4.buffer_address())],
        brisc_common_runtime_args=[int(out.buffer_address())],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=_COL_OFFSETS,
            brisc_args=_COL_OFFSETS,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[_cb(0, 4), _cb(1, 4), _cb(16, 1)],
        semaphores=[],
    )
    ttnn.generic_op([w8, hn4, out], prog)
    return out


def hc_silu_low(di: ttnn.Tensor) -> ttnn.Tensor:
    """Fused slice(0:256) + SiLU on [1, 1, M, 288] (or 256) -> [1, 1, M, 256] BF16 L1 TILE (8 cores)."""
    rows = int(di.shape[2])
    out = ttnn.empty(
        [1, 1, rows, 256],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=di.device(),
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        dst_full_sync_en=False,
    )
    desc = UnifiedKernelDescriptor(
        kernel_source=_SILU_LOW_KERNEL,
        core_ranges=_SILU_CORES,
        defines=[("HC_IN_IS_DRAM", _is_dram(di))],
        ncrisc_common_runtime_args=[int(di.buffer_address())],
        brisc_common_runtime_args=[int(out.buffer_address())],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=_SILU_OFFSETS,
            brisc_args=_SILU_OFFSETS,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[_cb(0, 1, _SILU_CORES), _cb(16, 1, _SILU_CORES)],
        semaphores=[],
    )
    ttnn.generic_op([di, out], prog)
    return out


def hc_combine(
    hyper_x: ttnn.Tensor,
    block_out: ttnn.Tensor,
    inj_raw: ttnn.Tensor,
    inj_tile_idx: int = 0,
    preactivated: bool = False,
) -> ttnn.Tensor:
    """Fused hyper_x + (2*sigmoid(inj_raw[tile=inj_tile_idx])) * block_out -> [1, 4, M, 2048] BF16 L1 TILE."""
    rows = int(hyper_x.shape[2])
    out = ttnn.empty(
        [1, 4, rows, 2048],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=hyper_x.device(),
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        dst_full_sync_en=False,
    )
    desc = UnifiedKernelDescriptor(
        kernel_source=_COMBINE_KERNEL,
        core_ranges=_CORES,
        defines=[
            ("HC_HYPER_IS_DRAM", _is_dram(hyper_x)),
            ("HC_BLOCK_IS_DRAM", _is_dram(block_out)),
            ("HC_INJ_IS_DRAM", _is_dram(inj_raw)),
            ("HC_INJ_PREACTIVATED", "1" if preactivated else "0"),
        ],
        ncrisc_common_runtime_args=[
            int(hyper_x.buffer_address()),
            int(block_out.buffer_address()),
            int(inj_raw.buffer_address()),
            rows,
            int(inj_tile_idx),
        ],
        brisc_common_runtime_args=[int(out.buffer_address())],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=_COL_OFFSETS,
            brisc_args=_COL_OFFSETS,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[_cb(0, 4), _cb(1, 1), _cb(2, 4), _cb(3, 1), _cb(16, 4)],
        semaphores=[],
    )
    ttnn.generic_op([hyper_x, block_out, inj_raw, out], prog)
    return out


def hc_combine_rmsnorm(
    hyper_x: ttnn.Tensor,
    block_out: ttnn.Tensor,
    inj_raw: ttnn.Tensor,
    next_norm_w: ttnn.Tensor,
    eps: float = 1e-6,
    split_k: int = 32,
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """Fused 64-core hc_combine + next hc_rmsnorm_pack -> (hyper_out [1,4,M,2048], hn_next [1,32,M,256])."""
    rows = int(hyper_x.shape[2])
    device = hyper_x.device()
    hyper_out = ttnn.empty(
        [1, 4, rows, 2048], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    hn_next = ttnn.empty(
        [1, split_k, rows, 8192 // split_k], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    ncrisc_args, brisc_args, trisc_args = _get_rmsnorm_per_core_args(device)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    w_is_rm = "1" if next_norm_w.layout == ttnn.ROW_MAJOR_LAYOUT else "0"
    desc = UnifiedKernelDescriptor(
        kernel_source=_COMBINE_RMSNORM_KERNEL,
        core_ranges=_CORES,
        defines=[
            ("HC_HYPER_IS_DRAM", _is_dram(hyper_x)),
            ("HC_BLOCK_IS_DRAM", _is_dram(block_out)),
            ("HC_INJ_IS_DRAM", _is_dram(inj_raw)),
            ("HC_W_IS_RM", w_is_rm),
        ],
        ncrisc_common_runtime_args=[
            int(hyper_x.buffer_address()),
            int(block_out.buffer_address()),
            int(inj_raw.buffer_address()),
            int(next_norm_w.buffer_address()),
            rows,
        ],
        brisc_common_runtime_args=[int(hyper_out.buffer_address()), int(hn_next.buffer_address())],
        trisc_common_runtime_args=[eps_bits],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=ncrisc_args,
            brisc_args=brisc_args,
            trisc_args=trisc_args,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[
            _cb(0, 4),   # kHyper
            _cb(1, 4),   # kBlock
            _cb(2, 1),   # kScale
            _cb(3, 1),   # kInj
            _cb(4, 4),   # kW
            _cb(5, 1),   # kScaler
            _cb(6, 4),   # kTmp
            _cb(7, 4),   # kX
            _cb(8, 1),   # kX2
            _cb(9, 1),   # kPart
            _cb(10, 16), # kGather
            _cb(11, 1),  # kInvRmsSrc
            _cb(12, 1),  # kInvRms
            _cb(16, 4),  # kHyperOut
            _cb(17, 4),  # kHnOut
        ],
        semaphores=[
            ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=_CORES, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_type=ttnn.CoreType.WORKER, core_ranges=_CORES, initial_value=0),
            ttnn.SemaphoreDescriptor(id=2, core_type=ttnn.CoreType.WORKER, core_ranges=_CORES, initial_value=1),
        ],
    )
    ttnn.generic_op([hyper_x, block_out, inj_raw, next_norm_w, hyper_out, hn_next], prog)
    return hyper_out, hn_next


def ple_ring_commit(
    ring: list[ttnn.Tensor],
    x0: ttnn.Tensor,
    x1: ttnn.Tensor,
    accepted: ttnn.Tensor,
) -> None:
    """64-core Dual-NoC in-place PLE conv ring shift (replaces 9x where + 9x copy = 18 ops, 0.152 ms -> ~0.02 ms)."""
    assert len(ring) == 9
    common_args = [int(r.buffer_address()) for r in ring] + [
        int(x0.buffer_address()),
        int(x1.buffer_address()),
        int(accepted.buffer_address()),
    ]
    desc = UnifiedKernelDescriptor(
        kernel_source=_PLE_RING_COMMIT_KERNEL,
        core_ranges=_CORES,
        defines=[
            ("PLE_X_IS_DRAM", _is_dram(x0)),
            ("PLE_ACC_IS_DRAM", _is_dram(accepted)),
        ],
        ncrisc_common_runtime_args=common_args,
        brisc_common_runtime_args=common_args,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=_COL_OFFSETS,
            brisc_args=_COL_OFFSETS,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[_cb(0, 2), _cb(1, 2), _cb(2, 1), _cb(3, 1)],
        semaphores=[],
    )
    ttnn.generic_op(list(ring) + [x0, x1, accepted], prog)


def ple_conv_add(
    gvn: ttnn.Tensor,
    gv: ttnn.Tensor,
    hs: ttnn.Tensor,
    taps: list[ttnn.Tensor],
    ring: list[ttnn.Tensor],
) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
    """Fused 64-core PLE 4-tap dilated conv + SiLU + residual add + x0/x1 split (replaces 19 TTNN ops!)."""
    device = gvn.device()
    L1 = ttnn.L1_MEMORY_CONFIG
    out = ttnn.empty([1, 4, 2, 2048], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=L1)
    x0 = ttnn.empty([1, 4, 1, 2048], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=L1)
    x1 = ttnn.empty([1, 4, 1, 2048], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=L1)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    ring_used = [ring[0], ring[1], ring[3], ring[4], ring[6], ring[7]]
    desc = UnifiedKernelDescriptor(
        kernel_source=_PLE_CONV_ADD_KERNEL,
        core_ranges=_CORES,
        defines=[
            ("PLE_GVN_IS_DRAM", _is_dram(gvn)),
            ("PLE_GV_IS_DRAM", _is_dram(gv)),
            ("PLE_HS_IS_DRAM", _is_dram(hs)),
        ],
        ncrisc_common_runtime_args=[
            int(gvn.buffer_address()),
            int(gv.buffer_address()),
            int(hs.buffer_address()),
        ] + [int(t.buffer_address()) for t in taps[:4]] + [int(r.buffer_address()) for r in ring_used],
        brisc_common_runtime_args=[int(out.buffer_address()), int(x0.buffer_address()), int(x1.buffer_address())],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=_COL_OFFSETS,
            brisc_args=_COL_OFFSETS,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[
            _cb(0, 2), _cb(1, 2), _cb(2, 2), _cb(3, 2),
            _cb(4, 2), _cb(5, 2), _cb(6, 2), _cb(7, 2),
            _cb(8, 2), _cb(9, 2), _cb(10, 3),
            _cb(11, 4), _cb(12, 4), _cb(16, 4),
        ],
        semaphores=[],
    )
    ttnn.generic_op([gvn, gv, hs] + list(taps[:4]) + ring_used + [out, x0, x1], prog)
    return out, x0, x1


def ple_conv_add_batched(
    gvn: ttnn.Tensor,
    gv: ttnn.Tensor,
    hs: ttnn.Tensor,
    taps: list[ttnn.Tensor],
    r0_b: ttnn.Tensor,
    r1_b: ttnn.Tensor,
    r2_b: ttnn.Tensor,
) -> ttnn.Tensor:
    """Batched 64-core PLE 4-tap dilated conv + SiLU + residual add for rows B <= 16 (bit-identical to ple_conv_add)."""
    device = gvn.device()
    batch_rows = int(gvn.shape[2])
    L1 = ttnn.L1_MEMORY_CONFIG
    out = ttnn.empty([1, 4, batch_rows, 2048], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=L1)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    desc = UnifiedKernelDescriptor(
        kernel_source=_PLE_CONV_ADD_BATCHED_KERNEL,
        core_ranges=_CORES,
        defines=[
            ("PLE_GVN_IS_DRAM", _is_dram(gvn)),
            ("PLE_GV_IS_DRAM", _is_dram(gv)),
            ("PLE_HS_IS_DRAM", _is_dram(hs)),
            ("PLE_R_IS_DRAM", _is_dram(r0_b)),
        ],
        ncrisc_common_runtime_args=[
            int(gvn.buffer_address()),
            int(gv.buffer_address()),
            int(hs.buffer_address()),
        ] + [int(t.buffer_address()) for t in taps[:4]] + [
            int(r0_b.buffer_address()),
            int(r1_b.buffer_address()),
            int(r2_b.buffer_address()),
            batch_rows,
        ],
        brisc_common_runtime_args=[int(out.buffer_address())],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=_COL_OFFSETS,
            brisc_args=_COL_OFFSETS,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[
            _cb(0, 2), _cb(1, 2), _cb(2, 2), _cb(3, 2),
            _cb(4, 2), _cb(5, 2), _cb(6, 2), _cb(7, 2),
            _cb(8, 2), _cb(9, 2),
            _cb(16, 4),
        ],
        semaphores=[],
    )
    ttnn.generic_op([gvn, gv, hs] + list(taps[:4]) + [r0_b, r1_b, r2_b, out], prog)
    return out


def v2_select_row(
    hx: ttnn.Tensor,
    accepted: ttnn.Tensor,
    targets_i32: ttnn.Tensor,
    pos2_i32: ttnn.Tensor,
) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
    """64-core Dual-NoC DMA selector replacing 10 glue ops -> (sel_hyper, next_tok_u32, mtp_pos_u32, mtp_pos_1d)."""
    device = hx.device()
    L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
    sel_hyper = ttnn.empty([1, 4, 1, 2048], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=L1)
    next_tok_u32 = ttnn.empty([1, 1], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM)
    mtp_pos_u32 = ttnn.empty([1, 1], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM)
    mtp_pos_1d = ttnn.empty([1], dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM)
    common_args = [
        int(hx.buffer_address()),
        int(accepted.buffer_address()),
        int(targets_i32.buffer_address()),
        int(pos2_i32.buffer_address()),
        int(sel_hyper.buffer_address()),
        int(next_tok_u32.buffer_address()),
        int(mtp_pos_u32.buffer_address()),
        int(mtp_pos_1d.buffer_address()),
    ]
    desc = UnifiedKernelDescriptor(
        kernel_source=_V2_SELECT_ROW_KERNEL,
        core_ranges=_CORES,
        defines=[
            ("V2_HX_IS_DRAM", _is_dram(hx)),
            ("V2_ACC_IS_DRAM", _is_dram(accepted)),
            ("V2_TGT_IS_DRAM", _is_dram(targets_i32)),
            ("V2_POS_IS_DRAM", _is_dram(pos2_i32)),
            ("V2_OUT_S_IS_DRAM", "1"),
        ],
        ncrisc_common_runtime_args=common_args,
        brisc_common_runtime_args=common_args,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=_COL_OFFSETS,
            brisc_args=_COL_OFFSETS,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[_cb(0, 2), _cb(1, 2), _cb(2, 1), _cb(3, 1)],
        semaphores=[],
    )
    ttnn.generic_op([hx, accepted, targets_i32, pos2_i32, sel_hyper, next_tok_u32, mtp_pos_u32, mtp_pos_1d], prog)
    return sel_hyper, next_tok_u32, mtp_pos_u32, mtp_pos_1d


def ple_gate(
    key_normed: ttnn.Tensor,
    query_normed: ttnn.Tensor,
    value: ttnn.Tensor,
) -> ttnn.Tensor:
    """Fused 64-core PLE dot-product gate + value multiply (replaces 10 TTNN ops in Mega-Trace!)."""
    rows = int(key_normed.shape[2])
    device = key_normed.device()
    out = ttnn.empty(
        [1, 4, rows, 2048], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    ncrisc_args, brisc_args, trisc_args = _get_rmsnorm_per_core_args(device)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    desc = UnifiedKernelDescriptor(
        kernel_source=_PLE_GATE_KERNEL,
        core_ranges=_CORES,
        defines=[
            ("PLE_K_IS_DRAM", _is_dram(key_normed)),
            ("PLE_Q_IS_DRAM", _is_dram(query_normed)),
            ("PLE_V_IS_DRAM", _is_dram(value)),
            ("PLE_V_BCAST", "1" if int(value.shape[1]) == 1 else "0"),
        ],
        ncrisc_common_runtime_args=[
            int(key_normed.buffer_address()),
            int(query_normed.buffer_address()),
            int(value.buffer_address()),
        ],
        brisc_common_runtime_args=[int(out.buffer_address()), rows],
        trisc_compute_config=compute,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=ncrisc_args,
            brisc_args=brisc_args,
            trisc_args=trisc_args,
        ),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=desc.get_kernel_descriptors().kernels,
        cbs=[
            _cb(0, 4),   # kK
            _cb(1, 4),   # kQ
            _cb(2, 4),   # kV
            _cb(3, 1),   # kScaler
            _cb(4, 4),   # kProd
            _cb(5, 1),   # kPart
            _cb(6, 16),  # kGather
            _cb(7, 1),   # kDot
            _cb(8, 1),   # kSig
            _cb(16, 4),  # kOut
        ],
        semaphores=[
            ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=_CORES, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_type=ttnn.CoreType.WORKER, core_ranges=_CORES, initial_value=0),
            ttnn.SemaphoreDescriptor(id=2, core_type=ttnn.CoreType.WORKER, core_ranges=_CORES, initial_value=1),
        ],
    )
    ttnn.generic_op([key_normed, query_normed, value, out], prog)
    return out
