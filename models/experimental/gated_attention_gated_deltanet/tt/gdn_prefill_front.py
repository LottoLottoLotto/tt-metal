# SPDX-License-Identifier: Apache-2.0
"""Prefill-only GDN frontend programs (Blackhole 11x10, batch 1), each behind its own flag (default 0).

QWEN4_GDN_MM_CFG=1      explicit program configs for the qkv, gate and output projections
QWEN4_GDN_FIR_DIRECT=1  causal convolution straight from the projection output and the live L1 history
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
        x.dtype != ttnn.bfloat16 or weight.dtype != ttnn.bfloat8_b or x.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        or weight.memory_config() != ttnn.DRAM_MEMORY_CONFIG or compute_config is None
        or not compute_config.fp32_dest_acc_en or compute_config.packer_l1_acc or not on_grid(x.device())
        or x.layout != ttnn.TILE_LAYOUT or int(x.shape[-2]) % 32 or int(x.shape[-1]) % 128 or int(weight.shape[-1]) < 1024
    ):
        return None
    return _matmul_config(int(x.shape[-2]) // 32, int(x.shape[-1]) // 32, int(weight.shape[-1]) // 32)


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
    if any(t.memory_config() != ttnn.DRAM_MEMORY_CONFIG for t in (qkv, *taps)):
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
    kernels = _kernels(
        "gdn_prefill_fir_kernel.cpp", rows,
        [int(qkv.buffer_address()), *(int(t.buffer_address()) for t in taps), int(history.buffer_address()), owner.x,
         owner.y, int(valid_len), int(qkv.padded_shape[-1]) // 32],
        [int(t.buffer_address()) for t in (q, k, v)],
        lambda: (cores, [("rows", rows)], _split(256 * rows), _compute(ttnn.MathFidelity.HiFi4, False, (0, 1)), []))
    program = ttnn.ProgramDescriptor(
        kernels=kernels, semaphores=[],
        cbs=[_cb(0, 2, cores), _cb(1, 1, cores), _cb(2, 6, cores), _cb(3, 3, cores), _cb(6, 2, cores), _cb(16, 4, cores)])
    ttnn.generic_op([qkv, *taps, history, q, k, v], program)
    return q, k, v
