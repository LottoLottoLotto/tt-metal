# SPDX-License-Identifier: Apache-2.0
"""Single-device concurrent decode; batch rows are independent requests, not MTP tokens.

The shared paged cache uses device positions (-1 skips a row) and one page-table
row per request. Both projections and SDPA run once for the complete batch.
BF16 layout kernels keep head preparation in DRAM and mask inactive outputs,
which native SDPA deliberately leaves unwritten. Existing B1/MTP paths do not
call this module; concurrent serving must call it even for its B1 bucket.
"""
from pathlib import Path

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (
    PerCoreRuntimeArgsDescriptor,
    UnifiedKernelDescriptor,
)
from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_decode

_KERNEL = str(Path(__file__).with_name("batched_layout_kernel.cpp").resolve())
_DRAM = ttnn.DRAM_MEMORY_CONFIG


def _layout_program(tensors, batch, heads, kv_heads, split):
    device = tensors[0].device()
    grid = device.compute_with_storage_grid_size()
    total = batch * 32 if split else ((batch + 31) // 32) * heads * 8
    workers = min(total, grid.x * grid.y)
    core_list = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(workers)]
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(core, core) for core in core_list})
    base, extra = divmod(total, workers)
    tasks = [(core, [i * base + min(i, extra), base + int(i < extra)])
             for i, core in enumerate(core_list)]
    tile = ttnn.TileDescriptor(ttnn.Tile((32, 32)))
    # Assembled tile, 32 aligned row-pair staging slots, and optional positions.
    cb_sizes = [(0, 1), (1, 2)]
    if not split:
        cb_sizes.append((2, 1))
    cbs = [ttnn.CBDescriptor(
        total_size=count * 2048,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(index, ttnn.bfloat16, 2048, tile)],
    ) for index, count in cb_sizes]
    addresses = [int(t.buffer_address()) for t in tensors]
    addresses += [0] * (5 - len(addresses))
    kernel = UnifiedKernelDescriptor(
        kernel_source=_KERNEL,
        core_ranges=cores,
        defines=[("BATCH_SPLIT", "1" if split else "0")],
        brisc_common_runtime_args=addresses + [batch, heads, kv_heads],
        trisc_compute_config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            dst_full_sync_en=False,
        ),
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
            ncrisc_args=tasks, brisc_args=tasks, trisc_args=tasks,
        ),
    )
    return ttnn.ProgramDescriptor(kernels=kernel.get_kernel_descriptors().kernels, cbs=cbs, semaphores=[])


def _split_heads(qkv, batch, heads, kv_heads):
    outputs = [ttnn.empty(
        (1, batch, count, 256), dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT, device=qkv.device(), memory_config=_DRAM,
    ) for count in (heads, kv_heads, kv_heads, heads)]
    tensors = [qkv, *outputs]
    ttnn.generic_op(tensors, _layout_program(tensors, batch, heads, kv_heads, True))
    return outputs


def _concat_active_heads(gated, positions, batch, heads):
    output = ttnn.empty(
        (1, 1, batch, heads * 256), dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT, device=gated.device(), memory_config=_DRAM,
    )
    tensors = [gated, output, positions]
    ttnn.generic_op(tensors, _layout_program(tensors, batch, heads, 0, False))
    return output


def _validate(attention, x, cos, sin, positions, page_table):
    config = attention.config
    shape = tuple(int(v) for v in x.shape)
    batch = shape[-2]
    if len(shape) != 4 or shape[:2] != (1, 1) or shape[-1] != 2048:
        raise ValueError("batched attention requires residual [1,1,B,2048]")
    if attention.device.get_num_devices() != 1:
        raise ValueError("batched attention requires a single device")
    grid = attention.device.compute_with_storage_grid_size()
    if not 1 <= batch <= grid.x * grid.y:
        raise ValueError("batched attention requires one cache-update core per batch row")
    if config.head_dim != 256 or not 1 <= config.num_kv_heads <= config.num_heads <= 32:
        raise ValueError("batched attention requires head_dim=256 and at most 32 heads")
    if not attention.use_paged_attention:
        raise ValueError("attach paged KV caches before batched attention")
    if attention.weights.qkv_fused is None:
        raise ValueError("batched attention requires QWEN36_FUSED_QKV=1 before loading weights")
    for name, tensor in (("x", x), ("cos", cos), ("sin", sin)):
        if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"batched attention {name} must be tiled BF16")
        if tensor.tile != ttnn.Tile((32, 32)):
            raise ValueError(f"batched attention {name} requires standard 32x32 tiles")
    if tuple(cos.shape) != (1, 1, batch, 64) or tuple(sin.shape) != (1, 1, batch, 64):
        raise ValueError("batched attention cos/sin must be [1,1,B,64]")
    for name, tensor in (("positions", positions), ("page_table", page_table)):
        if tensor is None or tensor.dtype != ttnn.int32 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError(f"batched attention {name} must be row-major int32")
        if tensor.memory_config() != _DRAM:
            raise ValueError(f"batched attention {name} must be interleaved DRAM")
    if tuple(positions.shape) != (batch,) or len(page_table.shape) != 2 or page_table.shape[0] != batch:
        raise ValueError("batched attention requires positions [B] and page_table [B,width]")
    return batch


def _apply_partial_rope_exact(x, cos, sin, n_heads, batch, rope_dim=64):
    """Exact BF16 partial RoPE matching rope_to_sdpa (independent BF16 pack boundaries on neg/mul/add)."""
    hd = int(x.shape[-1])
    half = rope_dim // 2
    cos_b = ttnn.transpose(ttnn.reshape(cos, (1, 1, batch, rope_dim)), 1, 2)  # [1, B, 1, 64]
    sin_b = ttnn.transpose(ttnn.reshape(sin, (1, 1, batch, rope_dim)), 1, 2)  # [1, B, 1, 64]
    x_rope = ttnn.slice(x, (0, 0, 0, 0), (1, batch, n_heads, rope_dim), memory_config=_DRAM)
    x_lo = ttnn.slice(x_rope, (0, 0, 0, 0), (1, batch, n_heads, half), memory_config=_DRAM)
    x_hi = ttnn.slice(x_rope, (0, 0, 0, half), (1, batch, n_heads, rope_dim), memory_config=_DRAM)
    neg_hi = ttnn.neg(x_hi, memory_config=_DRAM)
    ttnn.deallocate(x_hi)
    rot_x = ttnn.concat([neg_hi, x_lo], dim=-1, memory_config=_DRAM)
    ttnn.deallocate(neg_hi)
    ttnn.deallocate(x_lo)
    p_cos = ttnn.multiply(x_rope, cos_b, memory_config=_DRAM)
    p_sin = ttnn.multiply(rot_x, sin_b, memory_config=_DRAM)
    ttnn.deallocate(x_rope)
    ttnn.deallocate(rot_x)
    ttnn.deallocate(cos_b)
    ttnn.deallocate(sin_b)
    roped = ttnn.add(p_cos, p_sin, memory_config=_DRAM)
    ttnn.deallocate(p_cos)
    ttnn.deallocate(p_sin)
    x_pass = ttnn.slice(x, (0, 0, 0, rope_dim), (1, batch, n_heads, hd), memory_config=_DRAM)
    result = ttnn.concat([roped, x_pass], dim=-1, memory_config=_DRAM)
    ttnn.deallocate(roped)
    ttnn.deallocate(x_pass)
    return result


def _batched_sdpa(q, sdpa_k, sdpa_v, sdpa_pos, sdpa_pt):
    """[1, B, H, 256] output of B independent rows; rows at position -1 are undefined. q is kept."""
    batch, heads = int(q.shape[1]), int(q.shape[2])
    sdpa_cfg = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(8, 8),
        q_chunk_size=32, k_chunk_size=64, exp_approx_mode=False,
    )
    if batch <= 2:
        output = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q, sdpa_k, sdpa_v,
            cur_pos_tensor=sdpa_pos, page_table_tensor=sdpa_pt,
            is_causal=True, scale=256 ** -0.5, memory_config=_DRAM,
            program_config=sdpa_cfg,
        )
    else:
        # Split B>2 into B=2 chunks so every (row, kv_head) gets the exact same split-K
        # worker count and reduction tree as single-user r4 (bit-identical max_abs=0.0 at all depths).
        parts = []
        for start in range(0, batch, 2):
            end = min(start + 2, batch)
            q_sub = ttnn.slice(q, (0, start, 0, 0), (1, end, heads, 256), memory_config=_DRAM)
            pos_sub = ttnn.slice(sdpa_pos, (start,), (end,), memory_config=_DRAM)
            pt_sub = ttnn.slice(sdpa_pt, (start, 0), (end, int(sdpa_pt.shape[1])), memory_config=_DRAM)
            out_sub = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q_sub, sdpa_k, sdpa_v,
                cur_pos_tensor=pos_sub, page_table_tensor=pt_sub,
                is_causal=True, scale=256 ** -0.5, memory_config=_DRAM,
                program_config=sdpa_cfg,
            )
            ttnn.deallocate(q_sub); ttnn.deallocate(pos_sub); ttnn.deallocate(pt_sub)
            parts.append(out_sub)
        output = ttnn.concat(parts, dim=1, memory_config=_DRAM)
        for p_t in parts:
            ttnn.deallocate(p_t)
    return output


def batched_decode_forward(attention, x, cos, sin, position_tensor, page_table, verify_b2: bool = False, qsa_sparse_hook=None):
    """Return BF16 DRAM [1,1,B,2048]; inactive rows are exactly zero.

    No input ownership is transferred. The external paged K/V buffers alone
    are mutated; -1 positions leave their pages untouched. Distinct live rows
    must not share a writable physical page (the serving allocator owns that
    invariant). All position/page-table reads occur on device and are traceable.
    qsa_sparse_hook(k_cache, v_cache) returns the (k, v, positions, page_table) of
    the sparse rows and, if the batch also has dense rows, their positions.
    """
    batch = _validate(attention, x, cos, sin, position_tensor, page_table)
    config, weights = attention.config, attention.weights
    heads, kv_heads = config.num_heads, config.num_kv_heads
    programs = attention.batched_program_configs.get(batch)
    if programs is None:
        from models.demos.blackhole.qwen36.tt.tp_common import create_matmul_1d_decode_progcfg
        grid_w = min(11, attention.device.compute_with_storage_grid_size().x)
        programs = {
            name: create_matmul_1d_decode_progcfg(
                batch, int(weight.shape[-2]), int(weight.shape[-1]), num_cores=cores, grid_w=grid_w,
            )
            for name, weight, cores in (("qkv", weights.qkv_fused, 64), ("o", weights.o_proj, 33))
        }
        attention.batched_program_configs[batch] = programs
    qkv = ttnn.linear(
        x, weights.qkv_fused, program_config=programs["qkv"],
        compute_kernel_config=attention.compute_kernel_config_decode,
        memory_config=_DRAM, dtype=ttnn.bfloat16,
    )
    q, k, v, gate = _split_heads(qkv, batch, heads, kv_heads)
    ttnn.deallocate(qkv)
    q_norm = ttnn.rms_norm(q, weight=weights.q_norm, epsilon=config.norm_eps, memory_config=_DRAM)
    k_norm = ttnn.rms_norm(k, weight=weights.k_norm, epsilon=config.norm_eps, memory_config=_DRAM)
    ttnn.deallocate(q)
    ttnn.deallocate(k)
    q = _apply_partial_rope_exact(q_norm, cos, sin, heads, batch, 64)
    k = _apply_partial_rope_exact(k_norm, cos, sin, kv_heads, batch, 64)
    ttnn.deallocate(q_norm)
    ttnn.deallocate(k_norm)
    grid = attention.device.compute_with_storage_grid_size()
    if verify_b2 and batch == 4:
        # Rows are [seq0_cur, seq0_dft, seq1_cur, seq1_dft]. Update cur rows [0,2] first,
        # then draft rows [1,3], so two rows of the same sequence never race on the same 32-token KV tile.
        shard_grid2 = ttnn.num_cores_to_corerangeset(2, grid, row_wise=True)
        shard_mc2 = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
            ttnn.ShardSpec(shard_grid2, [32, 256], ttnn.ShardOrientation.ROW_MAJOR),
        )
        W = int(page_table.shape[1])
        pos_c = ttnn.concat([ttnn.slice(position_tensor, (0,), (1,), memory_config=_DRAM), ttnn.slice(position_tensor, (2,), (3,), memory_config=_DRAM)], dim=0, memory_config=_DRAM)
        pos_d = ttnn.concat([ttnn.slice(position_tensor, (1,), (2,), memory_config=_DRAM), ttnn.slice(position_tensor, (3,), (4,), memory_config=_DRAM)], dim=0, memory_config=_DRAM)
        pt_2 = ttnn.concat([ttnn.slice(page_table, (0, 0), (1, W), memory_config=_DRAM), ttnn.slice(page_table, (2, 0), (3, W), memory_config=_DRAM)], dim=0, memory_config=_DRAM)
        for states, cache in ((k, attention.paged_kv_cache_key), (v, attention.paged_kv_cache_value)):
            s_c = ttnn.concat([ttnn.slice(states, (0, 0, 0, 0), (1, 1, kv_heads, 256), memory_config=_DRAM), ttnn.slice(states, (0, 2, 0, 0), (1, 3, kv_heads, 256), memory_config=_DRAM)], dim=1, memory_config=_DRAM)
            s_d = ttnn.concat([ttnn.slice(states, (0, 1, 0, 0), (1, 2, kv_heads, 256), memory_config=_DRAM), ttnn.slice(states, (0, 3, 0, 0), (1, 4, kv_heads, 256), memory_config=_DRAM)], dim=1, memory_config=_DRAM)
            ttnn.deallocate(states)
            sh_c = ttnn.to_memory_config(s_c, shard_mc2); ttnn.deallocate(s_c)
            ttnn.experimental.paged_update_cache(cache, sh_c, update_idxs_tensor=pos_c, page_table=pt_2)
            ttnn.deallocate(sh_c)
            sh_d = ttnn.to_memory_config(s_d, shard_mc2); ttnn.deallocate(s_d)
            ttnn.experimental.paged_update_cache(cache, sh_d, update_idxs_tensor=pos_d, page_table=pt_2)
            ttnn.deallocate(sh_d)
        ttnn.deallocate(pos_c); ttnn.deallocate(pos_d); ttnn.deallocate(pt_2)
    else:
        shard_grid = ttnn.num_cores_to_corerangeset(batch, grid, row_wise=True)
        shard_spec = ttnn.ShardSpec(shard_grid, [32, 256], ttnn.ShardOrientation.ROW_MAJOR)
        shard_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
        for states, cache in ((k, attention.paged_kv_cache_key), (v, attention.paged_kv_cache_value)):
            sharded = ttnn.to_memory_config(states, shard_mc)
            ttnn.deallocate(states)
            ttnn.experimental.paged_update_cache(
                cache, sharded, update_idxs_tensor=position_tensor, page_table=page_table,
            )
            ttnn.deallocate(sharded)
    if qsa_sparse_hook is None:
        output = _batched_sdpa(q, attention.paged_kv_cache_key, attention.paged_kv_cache_value, position_tensor, page_table)
    else:
        sparse, dense_positions = qsa_sparse_hook(attention.paged_kv_cache_key, attention.paged_kv_cache_value)
        output = _batched_sdpa(q, *sparse)
        if dense_positions is not None:
            from models.demos.blackhole.qwen4.qsa_indexer import merge_sparse_rows
            sparse_out = output
            output = _batched_sdpa(q, attention.paged_kv_cache_key, attention.paged_kv_cache_value, dense_positions, page_table)
            merge_sparse_rows(sparse_out, output, dense_positions)
            ttnn.deallocate(sparse_out)
    ttnn.deallocate(q)
    sigmoid_gate = ttnn.sigmoid(gate, memory_config=_DRAM)
    ttnn.deallocate(gate)
    gated = ttnn.multiply(output, sigmoid_gate, memory_config=_DRAM)
    ttnn.deallocate(output)
    ttnn.deallocate(sigmoid_gate)
    flat = _concat_active_heads(gated, position_tensor, batch, heads)
    ttnn.deallocate(gated)
    result = ttnn.linear(
        flat, weights.o_proj, program_config=programs["o"],
        compute_kernel_config=attention.compute_kernel_config_decode,
        memory_config=_DRAM, dtype=ttnn.bfloat16,
    )
    ttnn.deallocate(flat)
    return result
