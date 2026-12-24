"""Qwen4-35B-A3B Multi-Token Prediction (MTP-1) speculative drafter on Blackhole P150.

Exact tensor layout verified against Qwen/Qwen4-35B-A3B checkpoint:
  - mtp.pre_fc_norm_embedding.weight  [2048]       (zero-centered RMSNorm)
  - mtp.pre_fc_norm_hidden.weight     [8192]       (zero-centered 4x2048 group RMSNorm on Layer-39 4-stream state!)
  - mtp.fc_embedding.weight           [2048, 2048] (projects normed next-token embedding)
  - mtp.fc_hidden.weight              [2048, 2048] (projects each of the 4 normed hidden streams)
  - mtp.layers.0.{attn_hyper_connection, self_attn, mlp_hyper_connection, mlp}
  - mtp.hyper_connection_mixer.{hc_norm, input_mix_weight_down, input_mix_weight_up}

Shares `tok_embeddings` (mtp_use_dedicated_embeddings=false) and `lm_head` with the target model.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

from safetensors import safe_open
import torch
import ttnn

from models.common.modules.moe.tt_moe_local import decode_program_config
from models.demos.blackhole.qwen4.hyper_connection import Qwen4HyperConnection, _get_fp32_rmsnorm_cfg, group_rms_norm_4
from models.demos.blackhole.qwen4.layer import Qwen4DecoderLayer


class MTPStateDictView(dict):
    """Dict of stripped `mtp.*` tensors that also exposes NativeExpertGroups for mtp.layers.0.mlp.experts."""

    def __init__(self, data: Dict[str, torch.Tensor], native_experts_dir: Path | None = None):
        super().__init__(data)
        self.native_experts_dir = Path(native_experts_dir) if native_experts_dir is not None else None
        self._native_meta = {}
        if self.native_experts_dir is not None:
            mp = self.native_experts_dir / "experts_meta.json"
            if mp.exists():
                self._native_meta = json.loads(mp.read_text())

    def has_native_tensor(self, key: str) -> bool:
        full = f"mtp.{key}"
        return self.native_experts_dir is not None and full in self._native_meta and (self.native_experts_dir / full).is_dir()

    def native_tensor(self, key: str, device):
        from models.demos.blackhole.qwen36.tt.native_moe_checkpoint import NativeExpertGroups

        full = f"mtp.{key}"
        entry = self._native_meta[full]
        return NativeExpertGroups(self.native_experts_dir / full, entry["source_shape"], group_size=entry.get("group_size", 16))


def load_qwen4_mtp_state_dict(
    checkpoint_dir: str | Path,
    native_experts_dir: str | Path | None = None,
) -> MTPStateDictView:
    """Load `mtp.*` tensors (skipping huge BF16 experts if pre-quantized BFP4 native experts exist)."""
    checkpoint_dir = Path(checkpoint_dir)
    native_dir = Path(native_experts_dir) if native_experts_dir is not None else None
    native_meta = {}
    if native_dir is not None and (native_dir / "experts_meta.json").exists():
        native_meta = json.loads((native_dir / "experts_meta.json").read_text())

    with (checkpoint_dir / "model.safetensors.index.json").open() as f:
        wm = json.load(f)["weight_map"]
    by_file: Dict[str, list[str]] = {}
    for k, fname in wm.items():
        if k.startswith("mtp."):
            if k in native_meta and native_dir is not None and (native_dir / k).is_dir():
                continue
            by_file.setdefault(fname, []).append(k)
    out: Dict[str, torch.Tensor] = {}
    for fname, keys in by_file.items():
        with safe_open(str(checkpoint_dir / fname), framework="pt", device="cpu") as sf:
            for k in keys:
                out[k[len("mtp.") :]] = sf.get_tensor(k)
    return MTPStateDictView(out, native_experts_dir=native_dir)


class _MTPArgsProxy:
    """Thin proxy over Qwen4ModelArgs forcing layer 0 to be full_attention with no PLE."""

    def __init__(self, args):
        self._args = args

    def __getattr__(self, name):
        return getattr(self._args, name)

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        return True

    def has_ple(self, layer_idx: int) -> bool:
        return False


class Qwen4MTPDrafter:
    """Single-layer Full-Attention + MoE MTP-1 drafter for Qwen4-35B-A3B on P150."""

    def __init__(
        self,
        device,
        args,
        mtp_state_dict: Dict[str, torch.Tensor],
        tensor_cache_path=None,
        use_paged_attention: bool = True,
        kv_block_size: int = 64,
        kv_dtype: ttnn.DataType | None = None,
        defer_kv_alloc: bool = False,
    ):
        if kv_dtype is None:
            kv_dtype = ttnn.bfloat4_b if os.environ.get("QWEN4_KV_DTYPE", "bfp8").lower() == "bfp4" else ttnn.bfloat8_b
        self.device = device
        self.args = args
        self.compute_config = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.compute_decode = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=True,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        grid = device.compute_with_storage_grid_size()
        self.pc_fc = decode_program_config(args.dim, args.dim, (int(grid.x), int(grid.y)), 8)

        # Zero-centered pre-FC RMSNorm weights (add 1.0)
        self.norm_emb_w = ttnn.from_torch(
            (mtp_state_dict["pre_fc_norm_embedding.weight"].float() + 1.0).to(torch.bfloat16).reshape(1, 1, 1, args.dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        nh_w = mtp_state_dict["pre_fc_norm_hidden.weight"].float() + 1.0
        self.is_4stream_hidden = int(nh_w.numel()) == args.hc_hidden_size
        nh_shape = (1, args.hc_count, 1, args.dim) if self.is_4stream_hidden else (1, 1, 1, args.dim)
        self.norm_hid_w = ttnn.from_torch(
            nh_w.to(torch.bfloat16).reshape(*nh_shape).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        fc_e = mtp_state_dict["fc_embedding.weight"]  # [2048, 2048]
        fc_h = mtp_state_dict["fc_hidden.weight"]  # [2048, 2048]
        self.w_fc_emb = ttnn.from_torch(
            fc_e.T.contiguous().to(torch.bfloat16),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.w_fc_hid = ttnn.from_torch(
            fc_h.T.contiguous().to(torch.bfloat16),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # Single Full-Attention + MoE + HC decoder layer
        mtp_cache = (Path(tensor_cache_path) / "mtp") if tensor_cache_path is not None else None
        self.layer = Qwen4DecoderLayer(
            device,
            _MTPArgsProxy(args),
            mtp_state_dict,
            layer_idx=0,
            tensor_cache_path=mtp_cache,
        )

        # Final HC mixer (8192 -> 2048)
        self.final_mixer = Qwen4HyperConnection(
            device,
            mtp_state_dict,
            prefix="hyper_connection_mixer",
            hidden_size=args.dim,
            hc_count=args.hc_count,
            hc_lowrank=args.hc_lowrank,
            eps=args.norm_eps,
            use_combine=False,
            cache_dir=mtp_cache,
        )

        self.use_paged_attention = use_paged_attention
        self.kv_block_size = kv_block_size
        self.kv_dtype = kv_dtype
        self.k_cache = None
        self.v_cache = None
        self._num_kv_blocks = 0
        if use_paged_attention and not defer_kv_alloc:
            num_blocks = (args.max_seq_len + kv_block_size - 1) // kv_block_size
            self.allocate_kv_caches([num_blocks, args.n_kv_heads, kv_block_size, args.head_dim])

    def allocate_kv_caches(self, kv_cache_shape):
        """Allocate MTP paged KV caches sized from vLLM's kv_cache_shape (includes reserved block 0)."""
        if not self.use_paged_attention:
            return
        num_blocks = int(kv_cache_shape[0])
        if self.k_cache is not None and self._num_kv_blocks == num_blocks:
            return
        kv_shape = [num_blocks, self.args.n_kv_heads, self.kv_block_size, self.args.head_dim]
        self.k_cache = ttnn.zeros(kv_shape, dtype=self.kv_dtype, layout=ttnn.TILE_LAYOUT, device=self.device)
        self.v_cache = ttnn.zeros(kv_shape, dtype=self.kv_dtype, layout=ttnn.TILE_LAYOUT, device=self.device)
        self.layer.attention.set_paged_kv_cache(self.k_cache, self.v_cache)
        _qsa_lazy = (
            os.environ.get("QWEN4_QSA_DECODE") == "1"
            and int(os.environ.get("QWEN4_QSA_THRESHOLD", "2052")) > 2052
            and os.environ.get("QWEN4_QSA_LAZY", "1") == "1"
        )
        if (not _qsa_lazy) and getattr(self.layer, "qsa_indexer", None) is not None:
            self.layer.qsa_indexer.allocate_cache(num_blocks)
        self._num_kv_blocks = num_blocks
        # Pre-allocated static zero block + page table for zero-allocation in-place MTP KV block zeroing (Option 1).
        self._zero_kv_block = ttnn.zeros(
            [1, self.args.n_kv_heads, self.kv_block_size, self.args.head_dim],
            dtype=self.kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._zero_kv_pt = ttnn.from_torch(
            torch.zeros((1, 8), dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def zero_kv_blocks(self, block_ids) -> int:
        """Zero specific physical KV blocks in MTP's paged K/V caches in-place (no device allocations)."""
        if not self.use_paged_attention or self.k_cache is None or not block_ids:
            return 0
        count = 0
        for bid in block_ids:
            b = int(bid)
            if b <= 0 or b >= self._num_kv_blocks:
                continue
            pt_h = torch.zeros((1, 8), dtype=torch.int32)
            pt_h[0, 0] = b
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pt_h, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
                self._zero_kv_pt,
            )
            ttnn.experimental.paged_fill_cache(self.k_cache, self._zero_kv_block, self._zero_kv_pt, batch_idx=0)
            ttnn.experimental.paged_fill_cache(self.v_cache, self._zero_kv_block, self._zero_kv_pt, batch_idx=0)
            count += 1
        return count

    def reset(self):
        self.layer.reset_state()

    def forward_hidden(
        self,
        next_token_emb: ttnn.Tensor,
        prev_hidden: ttnn.Tensor,
        cos: ttnn.Tensor,
        sin: ttnn.Tensor,
        mode: str = "decode",
        valid_len: int = 1,
        position_tensor=None,
        page_table=None,
        chunk_page_table=None,
        chunk_start_idx=None,
        chunk_start_idx_tensor=None,
        return_hyper: bool = False,
        qsa_prefill_ctx=None,
        qsa_prefill_sparse=False,
        qsa_decode_ctx=None,
        hc_decode=None,
    ):
        """next_token_emb: [1, 1, rows, 2048], prev_hidden: [1, 4, rows, 2048] (or [1, 1, rows, 2048])."""
        mc = ttnn.L1_MEMORY_CONFIG if mode == "decode" else ttnn.DRAM_MEMORY_CONFIG
        rn_cfg = _get_fp32_rmsnorm_cfg(self.device)
        ne = ttnn.rms_norm(next_token_emb, weight=self.norm_emb_w, epsilon=self.args.norm_eps, compute_kernel_config=rn_cfg, memory_config=mc)
        if mode == "decode":
            pe = ttnn.matmul(ne, self.w_fc_emb, program_config=self.pc_fc, compute_kernel_config=self.compute_decode, memory_config=mc)
        else:
            pe = ttnn.linear(ne, self.w_fc_emb, compute_kernel_config=self.compute_config, memory_config=mc)
        ttnn.deallocate(ne)

        if self.is_4stream_hidden:
            nh = group_rms_norm_4(prev_hidden, self.norm_hid_w, eps=self.args.norm_eps, memory_config=mc)
            if mode == "decode" and int(nh.shape[-2]) == 1:
                nh_2d = ttnn.reshape(nh, [1, 1, self.args.hc_count, self.args.dim])
                ph_2d = ttnn.matmul(nh_2d, self.w_fc_hid, program_config=self.pc_fc, compute_kernel_config=self.compute_decode, memory_config=mc)
                ttnn.deallocate(nh)
                ph = ttnn.reshape(ph_2d, [1, self.args.hc_count, 1, self.args.dim])
            else:
                ph = ttnn.linear(nh, self.w_fc_hid, compute_kernel_config=self.compute_config, memory_config=mc)
                ttnn.deallocate(nh)
            # pe is [1, 1, rows, 2048], ph is [1, 4, rows, 2048] -> broadcast add -> [1, 4, rows, 2048]
            hyper_x = ttnn.add(ph, pe, memory_config=mc)
            ttnn.deallocate(ph)
            ttnn.deallocate(pe)
        else:
            nh = ttnn.rms_norm(prev_hidden, weight=self.norm_hid_w, epsilon=self.args.norm_eps, compute_kernel_config=rn_cfg, memory_config=mc)
            ph = ttnn.linear(nh, self.w_fc_hid, compute_kernel_config=self.compute_config, memory_config=mc)
            ttnn.deallocate(nh)
            fused = ttnn.add(pe, ph, memory_config=mc)
            ttnn.deallocate(pe)
            ttnn.deallocate(ph)
            hyper_x = ttnn.concat([fused] * self.args.hc_count, dim=1, memory_config=mc)
            ttnn.deallocate(fused)

        if mode == "decode" and hc_decode is not None:
            if return_hyper:
                raise ValueError("QWEN4_HC_DECODE_FUSED=1 does not support chained drafts yet")
            stream = hc_decode.load(hyper_x)
            ttnn.deallocate(hyper_x)
            _, (draft_h, _) = self.layer.decode_one_fused(
                stream, cos, sin, position_tensor, page_table, next_attn_hc=self.final_mixer, qsa_decode_ctx=qsa_decode_ctx,
            )
            return draft_h

        hyper_out = self.layer.forward(
            hyper_x,
            cos=cos,
            sin=sin,
            mode=mode,
            valid_len=valid_len,
            position_tensor=position_tensor,
            page_table=page_table,
            chunk_page_table=chunk_page_table,
            chunk_start_idx=chunk_start_idx,
            chunk_start_idx_tensor=chunk_start_idx_tensor,
            qsa_prefill_ctx=qsa_prefill_ctx,
            qsa_prefill_sparse=qsa_prefill_sparse,
            qsa_decode_ctx=qsa_decode_ctx,
        )
        draft_h, _ = self.final_mixer.mix(hyper_out)
        if return_hyper:
            return draft_h, hyper_out
        ttnn.deallocate(hyper_out)
        return draft_h

    def forward_hidden_batched(
        self,
        next_token_emb: ttnn.Tensor,
        prev_hidden: ttnn.Tensor,
        cos: ttnn.Tensor,
        sin: ttnn.Tensor,
        position_tensor: ttnn.Tensor,
        page_table: ttnn.Tensor,
        batch: int = 2,
        qsa_decode_ctx=None,
        hc_decode=None,
    ) -> ttnn.Tensor:
        """Batched MTP draft pass for B=2 independent sequences (shares 1 weight read, bit-identical to B=1)."""
        mc = ttnn.L1_MEMORY_CONFIG
        rn_cfg = _get_fp32_rmsnorm_cfg(self.device)
        ne = ttnn.rms_norm(next_token_emb, weight=self.norm_emb_w, epsilon=self.args.norm_eps, compute_kernel_config=rn_cfg, memory_config=mc)
        pe = ttnn.matmul(ne, self.w_fc_emb, program_config=self.pc_fc, compute_kernel_config=self.compute_decode, memory_config=mc)
        ttnn.deallocate(ne)

        if self.is_4stream_hidden:
            nh = group_rms_norm_4(prev_hidden, self.norm_hid_w, eps=self.args.norm_eps, memory_config=mc)
            nh_2d = ttnn.reshape(nh, [1, 1, self.args.hc_count * batch, self.args.dim])
            ph_2d = ttnn.matmul(nh_2d, self.w_fc_hid, program_config=self.pc_fc, compute_kernel_config=self.compute_decode, memory_config=mc)
            ttnn.deallocate(nh)
            ph = ttnn.reshape(ph_2d, [1, self.args.hc_count, batch, self.args.dim])
            hyper_x = ttnn.add(ph, pe, memory_config=mc)
            ttnn.deallocate(ph); ttnn.deallocate(pe)
        else:
            nh = ttnn.rms_norm(prev_hidden, weight=self.norm_hid_w, epsilon=self.args.norm_eps, compute_kernel_config=rn_cfg, memory_config=mc)
            ph = ttnn.matmul(nh, self.w_fc_hid, program_config=self.pc_fc, compute_kernel_config=self.compute_decode, memory_config=mc)
            ttnn.deallocate(nh)
            fused = ttnn.add(pe, ph, memory_config=mc)
            ttnn.deallocate(pe); ttnn.deallocate(ph)
            hyper_x = ttnn.concat([fused] * self.args.hc_count, dim=1, memory_config=mc)
            ttnn.deallocate(fused)

        if hc_decode is not None:
            stream = hc_decode.load(hyper_x)
            ttnn.deallocate(hyper_x)
            _, (draft_h, _) = self.layer.decode_batched(
                stream, cos, sin, position_tensor, page_table, batch, next_attn_hc=self.final_mixer,
                qsa_decode_ctx=qsa_decode_ctx,
            )
            return draft_h

        # Match solo forward_hidden (which uses layer.forward mode='decode': unfused attn_hc.combine + mlp_hc.mix)
        from models.demos.blackhole.qwen36.tt.attention.batched import batched_decode_forward as attn_batched_forward
        attn_in_4d, attn_inj = self.layer.attn_hc.mix(hyper_x)
        qsa_hook = None
        if getattr(self.layer, "qsa_indexer", None) is not None and qsa_decode_ctx is not None:
            cos_dev, sin_dev, pt_qsa, pos_qsa, rpos_qsa, shared, M_qsa, use_sparse, max_vis_g, slot_ids, pt_groups = qsa_decode_ctx
            self.layer.qsa_indexer.decode_step_update(attn_in_4d, cos_dev, sin_dev, pt_qsa, pos_qsa, rpos_qsa, shared, M=M_qsa, slot_ids=slot_ids, compute_q=use_sparse)
            if use_sparse:
                def _qsa_hook(kc, vc, _idx=self.layer.qsa_indexer, _pt=pt_qsa, _pos=pos_qsa, _sh=shared, _m=M_qsa, _mvg=max_vis_g, _ptg=pt_groups):
                    _idx.scan_select_and_gather(kc, vc, _pt, _pos, _sh, M=_m, max_visible_groups=_mvg, pt_groups=_ptg)
                    return _sh.scratch_k, _sh.scratch_v, ttnn.reshape(_sh.scratch_pos[_m], [_m]), _sh.scratch_page_tables[_m]
                qsa_hook = _qsa_hook
        attn_out_4d = attn_batched_forward(
            self.layer.attention, attn_in_4d, cos, sin, position_tensor, page_table,
            qsa_sparse_hook=qsa_hook,
        )
        ttnn.deallocate(attn_in_4d)
        hyper_mid = self.layer.attn_hc.combine(hyper_x, attn_out_4d, attn_inj)
        ttnn.deallocate(hyper_x); ttnn.deallocate(attn_out_4d); ttnn.deallocate(attn_inj)
        mlp_in, mlp_inj = self.layer.mlp_hc.mix(hyper_mid)
        mlp_out = self.layer.feed_forward._forward_routed(mlp_in, batch)
        ttnn.deallocate(mlp_in)
        hyper_out = self.layer.mlp_hc.combine(hyper_mid, mlp_out, mlp_inj)
        ttnn.deallocate(hyper_mid); ttnn.deallocate(mlp_out); ttnn.deallocate(mlp_inj)
        draft_h, _ = self.final_mixer.mix(hyper_out)
        ttnn.deallocate(hyper_out)
        return draft_h
