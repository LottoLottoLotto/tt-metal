# SPDX-License-Identifier: Apache-2.0
"""Prefill-only GDN frontend paths (Blackhole 11x10, batch 1), each behind its own flag (default 0).

QWEN4_GDN_MM_CFG=1      explicit program configs for the qkv, gate and output projections
"""
from functools import lru_cache
import os

import ttnn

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
