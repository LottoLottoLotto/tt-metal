# SPDX-License-Identifier: Apache-2.0
"""Prefill head split as one tile copy (QWEN4_FA_SPLIT_HEADS=1, default 0).

The stock path reshapes the projections to [1,T,H,*], normalizes and transposes. T and the head width are whole
tiles, so [1,H,T,256] holds the same tiles in another order, and RMSNorm works on each 256-wide row alone.
"""
import ttnn
from models.experimental.gated_attention_gated_deltanet.tt import gdn_prefill_front as front

_HEAD_DIM = 256
_CB_TILES = 32  # four work units of 8 tiles


def supported(x, q_weight, k_weight, v_weight, heads, kv_heads, head_dim):
    """Decided from the projection inputs: x [1,T,C] tile BF16 in DRAM, T whole tiles, separate q+gate, k, v weights."""
    if not front.enabled("QWEN4_FA_SPLIT_HEADS") or head_dim != _HEAD_DIM:
        return False
    if len(x.shape) != 3 or int(x.shape[0]) != 1 or int(x.shape[1]) < 32 or int(x.shape[1]) % 32:
        return False
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or x.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
        return False
    if not front.on_grid(x.device()):
        return False
    widths = (2 * heads * head_dim, kv_heads * head_dim, kv_heads * head_dim)
    return all(w is not None and int(w.shape[-1]) == n for w, n in zip((q_weight, k_weight, v_weight), widths))


def split_heads(qg, k, v, heads, kv_heads):
    """Return DRAM tile BF16 q [1,H,T,256], gate [1,T,H*256], k and v [1,Hkv,T,256]. Inputs stay with the caller."""
    device, tokens = qg.device(), int(qg.shape[1])
    for t, width in ((qg, 2 * heads * _HEAD_DIM), (k, kv_heads * _HEAD_DIM), (v, kv_heads * _HEAD_DIM)):
        if tuple(t.padded_shape) != (1, tokens, width) or t.dtype != ttnn.bfloat16 or (
                t.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
            raise ValueError(f"split_heads: unsupported projection {tuple(t.padded_shape)} {t.dtype}")
    rows = tokens // 32
    outputs = [front._empty(shape, ttnn.bfloat16, device) for shape in (
        (1, heads, tokens, _HEAD_DIM), (1, tokens, heads * _HEAD_DIM),
        (1, kv_heads, tokens, _HEAD_DIM), (1, kv_heads, tokens, _HEAD_DIM))]
    cores = front._core_set()
    kernels = front._kernels(
        "prefill_split_heads_kernel.cpp", (heads, kv_heads, rows),
        [int(t.buffer_address()) for t in (qg, k, v)], [int(t.buffer_address()) for t in outputs],
        lambda: (cores, [("heads", heads), ("kv_heads", kv_heads), ("rows", rows)],
                 front._split(rows * 2 * (heads + kv_heads)), front._compute(ttnn.MathFidelity.HiFi4, False), []))
    program = ttnn.ProgramDescriptor(kernels=kernels, cbs=[front._cb(0, _CB_TILES, cores)], semaphores=[])
    ttnn.generic_op([qg, k, v, *outputs], program)
    return outputs
