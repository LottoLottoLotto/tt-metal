"""Qwen4-35B-A3B DecoderLayer on single Blackhole P150.

Composes:
  - Optional PLE layer (layer_idx == 1 only)
  - attn_hyper_connection (Qwen4HyperConnection: 8192 -> 2048 mix, 2048 -> 8192 inject)
  - Attention: Qwen36GatedDeltaNet (output_gate_type='sigmoid') OR Qwen36GatedAttention
  - mlp_hyper_connection (Qwen4HyperConnection: 8192 -> 2048 mix, 2048 -> 8192 inject)
  - MoE: Qwen36MoE (256 experts top-8 + shared expert, BFP4 experts)
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import ttnn

from models.demos.blackhole.qwen36.tt.attention import AttentionConfig, Qwen36GatedAttention
from models.demos.blackhole.qwen36.tt.attention.batched import batched_decode_forward as attn_batched_forward
from models.demos.blackhole.qwen36.tt.gdn import GDNConfig, Qwen36GatedDeltaNet
from models.demos.blackhole.qwen36.tt.gdn.batched_decode import (
    forward_batched as gdn_forward_batched,
    forward_batched_verify_b2 as gdn_forward_batched_verify_b2,
)
from models.demos.blackhole.qwen36.tt.moe import Qwen36MoE
from models.demos.blackhole.qwen4.hc_decode_fused import free, HCStream
from models.demos.blackhole.qwen4.hyper_connection import Qwen4HyperConnection
from models.demos.blackhole.qwen4.ple import Qwen4PLELayer
from models.demos.blackhole.qwen4.qsa_indexer import Qwen4QSAIndexer
from models.demos.blackhole.qwen4.weight_mapping import SubStateView


def _sub(state_dict, prefix: str):
    if hasattr(state_dict, "has_native_tensor"):
        return SubStateView(state_dict, prefix)
    p = prefix + "."
    return {k[len(p) :]: v for k, v in state_dict.items() if k.startswith(p)}


class Qwen4DecoderLayer:
    """Single Qwen4-35B-A3B transformer layer with 4-stream Hyper-Connections."""

    def __init__(
        self,
        device,
        args,
        state_dict,
        layer_idx: int,
        tensor_cache_path=None,
        hc_weight_dtype: ttnn.DataType = ttnn.bfloat8_b,
        native_shared_dir=None,
    ):
        self.device = device
        self.args = args
        self.layer_idx = layer_idx
        self.is_full_attention = args.is_full_attention_layer(layer_idx)
        prefix = f"layers.{layer_idx}"

        # Optional PLE (layer_idx == 1)
        self.ple = None
        if args.has_ple(layer_idx):
            self.ple = Qwen4PLELayer(
                device,
                state_dict,
                prefix=f"{prefix}.ple",
                hidden_size=args.dim,
                hc_count=args.hc_count,
                ple_embed_dim=args.ple_embed_dim,
                conv_kernel_size=args.ple_conv_kernel_size,
                conv_dilation=args.ngram_size,
                eps=args.norm_eps,
            )

        # Hyper-Connections
        hc_sub = f"{prefix}_bfp4" if hc_weight_dtype == ttnn.bfloat4_b else prefix
        hc_cache = (tensor_cache_path / hc_sub) if tensor_cache_path is not None else None
        self.attn_hc = Qwen4HyperConnection(
            device,
            state_dict,
            prefix=f"{prefix}.attn_hyper_connection",
            hidden_size=args.dim,
            hc_count=args.hc_count,
            hc_lowrank=args.hc_lowrank,
            eps=args.norm_eps,
            use_combine=True,
            weight_dtype=hc_weight_dtype,
            cache_dir=hc_cache,
        )
        self.mlp_hc = Qwen4HyperConnection(
            device,
            state_dict,
            prefix=f"{prefix}.mlp_hyper_connection",
            hidden_size=args.dim,
            hc_count=args.hc_count,
            hc_lowrank=args.hc_lowrank,
            eps=args.norm_eps,
            use_combine=True,
            weight_dtype=hc_weight_dtype,
            cache_dir=hc_cache,
        )

        # Attention (Full Gated Attention or Gated DeltaNet with sigmoid output gate)
        layer_cache = (tensor_cache_path / prefix) if tensor_cache_path is not None else None
        if self.is_full_attention:
            attn_state = _sub(state_dict, f"{prefix}.self_attn")
            self.attention = Qwen36GatedAttention(
                device,
                AttentionConfig.from_args(args),
                attn_state,
                layer_cache,
            )
            self.qsa_indexer = (
                Qwen4QSAIndexer(device, attn_state, max_slots=5)
                if os.environ.get("QWEN4_QSA_DECODE") == "1"
                else None
            )
        else:
            self.qsa_indexer = None
            gdn_state = _sub(state_dict, f"{prefix}.linear_attn")
            gdn_cache = layer_cache
            _gdn_sel = os.environ.get("QWEN4_GDN_GPTQ_LAYERS", "").strip()
            if _gdn_sel:
                _gdn_dir_env = os.environ.get("QWEN4_GDN_GPTQ_DIR", "").strip()
                if not _gdn_dir_env:
                    raise ValueError("QWEN4_GDN_GPTQ_LAYERS is set but QWEN4_GDN_GPTQ_DIR is not set")
                _target_gdn = None if _gdn_sel == "all" else {int(x) for x in _gdn_sel.split(",") if x.strip()}
                if _target_gdn is None or layer_idx in _target_gdn:
                    _gdn_dir = Path(_gdn_dir_env)
                    _gptq = torch.load(_gdn_dir / f"layer_{layer_idx:02d}.pt", map_location="cpu", weights_only=True)
                    gdn_state = dict(gdn_state)
                    gdn_state["in_proj_qkv.weight"] = _gptq["in_proj_qkv"]
                    gdn_state["in_proj_z.weight"] = _gptq["in_proj_z"]
                    if tensor_cache_path is not None:
                        gdn_cache = tensor_cache_path.parent / "tensor_cache_gdn_gptq_bfp4" / prefix
            self.attention = Qwen36GatedDeltaNet(
                device,
                GDNConfig.from_args(args),
                gdn_state,
                gdn_cache,
                pack_decode_mega=True,
            )

        # MoE (256 experts top-8 + shared expert)
        mlp_state = _sub(state_dict, f"{prefix}.mlp")
        _sh_layer_dir = (Path(native_shared_dir) / prefix) if native_shared_dir is not None else None
        self.feed_forward = Qwen36MoE(
            device,
            mlp_state,
            args,
            layer_cache,
            native_shared_layer_dir=_sh_layer_dir,
            stream_cache_tag="shgptq131k" if _sh_layer_dir is not None else "",
        )

    def reset_state(self):
        if self.ple is not None:
            self.ple.reset_state()
        if self.is_full_attention:
            if hasattr(self.attention, "reset_cache"):
                self.attention.reset_cache()
            else:
                self.attention.past_key = None
                self.attention.past_value = None
        else:
            self.attention.reset_state()

    def forward(
        self,
        hyper_x: ttnn.Tensor,
        cos=None,
        sin=None,
        mode: str = "decode",
        valid_len: int | None = None,
        ple_embeddings_cpu=None,
        chunk_size: int = 128,
        position_tensor=None,
        page_table=None,
        chunk_page_table=None,
        chunk_start_idx=None,
        chunk_start_idx_tensor=None,
        skip_ple: bool = False,
        qsa_prefill_ctx=None,
        qsa_decode_ctx=None,
        qsa_prefill_sparse=False,
        premixed: tuple[ttnn.Tensor, ttnn.Tensor] | None = None,
        next_attn_hc: Qwen4HyperConnection | None = None,
    ) -> ttnn.Tensor | tuple[ttnn.Tensor, tuple[ttnn.Tensor, ttnn.Tensor] | None]:
        """hyper_x: [1, 4, rows, 2048] BF16 TILE -> returns [1, 4, rows, 2048] BF16 TILE.

        Prefill with QWEN4_HC_STREAM=1: `premixed` is this layer's attention mix computed by the previous layer, and
        with `next_attn_hc` the result is (hyper_out, next layer's premixed or None).
        """
        rows = int(hyper_x.shape[-2])

        # 1. Optional PLE injection (layer 1 only)
        if not skip_ple and self.ple is not None and ple_embeddings_cpu is not None:
            stream = hyper_x if isinstance(hyper_x, HCStream) else None
            if stream is not None:
                hyper_x = stream.tiles()
            hyper_next = self.ple.forward(
                hyper_x,
                ple_embeddings_cpu,
                mode=mode,
                valid_len=valid_len if valid_len is not None else rows,
            )
            ttnn.deallocate(hyper_x)
            hyper_x = hyper_next
            if stream is not None:
                hyper_x = stream.shared.load(hyper_next)
                ttnn.deallocate(hyper_next)

        # 2. Attention Hyper-Connection mix -> [1, 1, rows, 2048]
        # Note: ttnn.reshape between [1, 1, rows, D] and [1, rows, D] aliases the same
        # device buffer, so never deallocate the source tensor before the reshaped alias is consumed.
        attn_in_4d, attn_inj = premixed if premixed is not None else self.attn_hc.mix(hyper_x)
        attn_in_3d = ttnn.reshape(attn_in_4d, [1, rows, self.args.dim])

        # 3. Attention (GDN or Full Attention)
        if self.is_full_attention:
            qsa_hook = None
            prefill_hook = None
            if self.qsa_indexer is not None and qsa_prefill_ctx is not None:
                self.qsa_indexer.prefill_write(attn_in_4d, *qsa_prefill_ctx)
                if qsa_prefill_sparse:
                    def prefill_hook(q, kc, vc, _x=attn_in_4d, _ctx=qsa_prefill_ctx):
                        return self.qsa_indexer.sparse_prefill_attention(q, kc, vc, _x, cos, sin, _ctx[2], _ctx[3], _ctx[4])
            elif self.qsa_indexer is not None and qsa_decode_ctx is not None:
                cos_dev, sin_dev, pt_qsa, pos_qsa, rpos_qsa, shared, M_qsa, use_sparse, max_vis_g, slot_ids = qsa_decode_ctx
                self.qsa_indexer.decode_step_update(attn_in_4d, cos_dev, sin_dev, pt_qsa, pos_qsa, rpos_qsa, shared, M=M_qsa, slot_ids=slot_ids, compute_q=use_sparse)
                if use_sparse:
                    def _qsa_hook(kc, vc, _idx=self.qsa_indexer, _pt=pt_qsa, _pos=pos_qsa, _sh=shared, _m=M_qsa, _mvg=max_vis_g):
                        _idx.scan_select_and_gather(kc, vc, _pt, _pos, _sh, M=_m, max_visible_groups=_mvg)
                        return _sh.scratch_k, _sh.scratch_v, _sh.scratch_pos[_m], _sh.scratch_page_tables[_m]
                    qsa_hook = _qsa_hook
            attn_out_3d = self.attention.forward(
                attn_in_3d,
                cos,
                sin,
                position_tensor=position_tensor,
                page_table=page_table,
                chunk_page_table=chunk_page_table,
                chunk_start_idx=chunk_start_idx,
                chunk_start_idx_tensor=chunk_start_idx_tensor,
                qsa_sparse_hook=qsa_hook,
                prefill_sdpa_hook=prefill_hook,
            )
        else:
            deltanet_mode = "chunk" if mode == "prefill" else "recurrent"
            attn_out_3d = self.attention.forward(
                attn_in_3d,
                mode=deltanet_mode,
                chunk_size=chunk_size,
                valid_len=valid_len,
            )
        ttnn.deallocate(attn_in_3d)
        attn_out_4d = ttnn.reshape(attn_out_3d, [1, 1, rows, self.args.dim])

        # 4. Attention Hyper-Connection combine -> [1, 1, rows, 8192]
        # 5. MLP Hyper-Connection mix -> [1, 1, rows, 2048]
        streamed = self.mlp_hc.stream_mix(hyper_x, attn_out_4d, attn_inj) if mode == "prefill" else None
        if streamed is not None:
            hyper_mid, mlp_in, mlp_inj = streamed
        else:
            hyper_mid = self.attn_hc.combine(hyper_x, attn_out_4d, attn_inj)
        free(hyper_x)
        ttnn.deallocate(attn_out_4d)
        free(attn_inj)
        if streamed is None:
            mlp_in, mlp_inj = self.mlp_hc.mix(hyper_mid)

        # 6. MoE forward -> [1, 1, rows, 2048]
        mlp_out = self.feed_forward.forward(mlp_in, mode=mode)
        ttnn.deallocate(mlp_in)

        # 7. MLP Hyper-Connection combine -> [1, 4, rows, 2048], fused with the next layer's attention mix when given
        next_premixed = None
        streamed = next_attn_hc.stream_mix(hyper_mid, mlp_out, mlp_inj) if next_attn_hc is not None else None
        if streamed is not None:
            hyper_out, next_premixed = streamed[0], (streamed[1], streamed[2])
        else:
            hyper_out = self.mlp_hc.combine(hyper_mid, mlp_out, mlp_inj)
        free(hyper_mid)
        ttnn.deallocate(mlp_out)
        free(mlp_inj)
        if next_attn_hc is not None:
            return hyper_out, next_premixed
        return hyper_out

    def decode_one_fused(
        self,
        hyper_x: ttnn.Tensor,
        cos,
        sin,
        position_tensor,
        page_table,
        hn_in: ttnn.Tensor | None = None,
        next_attn_hc=None,
        qsa_decode_ctx=None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor | None]:
        """Fused M=1 decode pass using combine_and_rmsnorm + mix_from_hn (matches verify_two fusion)."""
        if hn_in is not None:
            attn_in_4d, attn_inj = self.attn_hc.mix_from_hn(hn_in)
        else:
            attn_in_4d, attn_inj = self.attn_hc.mix(hyper_x)
        attn_in_3d = ttnn.reshape(attn_in_4d, [1, 1, self.args.dim])
        if self.is_full_attention:
            qsa_hook = None
            if self.qsa_indexer is not None and qsa_decode_ctx is not None:
                cos_dev, sin_dev, pt_qsa, pos_qsa, rpos_qsa, shared, M_qsa, use_sparse, max_vis_g, slot_ids = qsa_decode_ctx
                self.qsa_indexer.decode_step_update(attn_in_4d, cos_dev, sin_dev, pt_qsa, pos_qsa, rpos_qsa, shared, M=M_qsa, slot_ids=slot_ids, compute_q=use_sparse)
                if use_sparse:
                    def _qsa_hook(kc, vc, _idx=self.qsa_indexer, _pt=pt_qsa, _pos=pos_qsa, _sh=shared, _m=M_qsa, _mvg=max_vis_g):
                        _idx.scan_select_and_gather(kc, vc, _pt, _pos, _sh, M=_m, max_visible_groups=_mvg)
                        return _sh.scratch_k, _sh.scratch_v, _sh.scratch_pos[_m], _sh.scratch_page_tables[_m]
                    qsa_hook = _qsa_hook
            attn_out_3d = self.attention.forward(
                attn_in_3d, cos, sin, position_tensor=position_tensor, page_table=page_table,
                qsa_sparse_hook=qsa_hook,
            )
        else:
            attn_out_3d = self.attention.forward(attn_in_3d, mode="recurrent", valid_len=1)
        ttnn.deallocate(attn_in_3d)
        attn_out_4d = ttnn.reshape(attn_out_3d, [1, 1, 1, self.args.dim])

        hyper_mid, hn_mlp = self.attn_hc.combine_and_rmsnorm(hyper_x, attn_out_4d, attn_inj, self.mlp_hc)
        free(hyper_x)
        ttnn.deallocate(attn_out_4d)
        free(attn_inj)

        mlp_in, mlp_inj = self.mlp_hc.mix_from_hn(hn_mlp)
        mlp_out = self.feed_forward.forward(mlp_in, mode="decode")
        ttnn.deallocate(mlp_in)

        if next_attn_hc is not None:
            hyper_out, hn_next = self.mlp_hc.combine_and_rmsnorm(hyper_mid, mlp_out, mlp_inj, next_attn_hc)
        else:
            hyper_out = self.mlp_hc.combine(hyper_mid, mlp_out, mlp_inj)
            hn_next = None
        free(hyper_mid)
        ttnn.deallocate(mlp_out)
        free(mlp_inj)
        return hyper_out, hn_next

    def decode_batched(
        self,
        hyper_x: ttnn.Tensor,
        cos: ttnn.Tensor,
        sin: ttnn.Tensor,
        position_tensor: ttnn.Tensor,
        page_table: ttnn.Tensor,
        batch: int,
        hn_in: ttnn.Tensor | None = None,
        next_attn_hc=None,
        qsa_decode_ctx=None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor | None]:
        """Fused batched decode pass for B in {1, 2, 4, 8} independent requests (bit-identical to decode_one_fused)."""
        if hn_in is not None:
            attn_in_4d, attn_inj = self.attn_hc.mix_from_hn(hn_in)
        else:
            attn_in_4d, attn_inj = self.attn_hc.mix(hyper_x)
        if self.is_full_attention:
            qsa_hook = None
            if self.qsa_indexer is not None and qsa_decode_ctx is not None:
                cos_dev, sin_dev, pt_qsa, pos_qsa, rpos_qsa, shared, M_qsa, use_sparse, max_vis_g, slot_ids, pt_groups = qsa_decode_ctx
                self.qsa_indexer.decode_step_update(attn_in_4d, cos_dev, sin_dev, pt_qsa, pos_qsa, rpos_qsa, shared, M=M_qsa, slot_ids=slot_ids, compute_q=use_sparse)
                if use_sparse:
                    def _qsa_hook(kc, vc, _idx=self.qsa_indexer, _pt=pt_qsa, _pos=pos_qsa, _sh=shared, _m=M_qsa, _mvg=max_vis_g, _ptg=pt_groups):
                        _idx.scan_select_and_gather(kc, vc, _pt, _pos, _sh, M=_m, max_visible_groups=_mvg, pt_groups=_ptg)
                        return _sh.scratch_k, _sh.scratch_v, ttnn.reshape(_sh.scratch_pos[_m], [_m]), _sh.scratch_page_tables[_m]
                    qsa_hook = _qsa_hook
            attn_out_4d = attn_batched_forward(
                self.attention, attn_in_4d, cos, sin, position_tensor, page_table,
                qsa_sparse_hook=qsa_hook,
            )
        else:
            attn_out_4d = gdn_forward_batched(self.attention, attn_in_4d, position_tensor)
        ttnn.deallocate(attn_in_4d)

        hyper_mid, hn_mlp = self.attn_hc.combine_and_rmsnorm(hyper_x, attn_out_4d, attn_inj, self.mlp_hc)
        free(hyper_x)
        ttnn.deallocate(attn_out_4d)
        free(attn_inj)

        mlp_in, mlp_inj = self.mlp_hc.mix_from_hn(hn_mlp)
        mlp_out = self.feed_forward._forward_routed(mlp_in, batch)
        ttnn.deallocate(mlp_in)

        if next_attn_hc is not None:
            hyper_out, hn_next = self.mlp_hc.combine_and_rmsnorm(hyper_mid, mlp_out, mlp_inj, next_attn_hc)
        else:
            hyper_out = self.mlp_hc.combine(hyper_mid, mlp_out, mlp_inj)
            hn_next = None
        free(hyper_mid)
        ttnn.deallocate(mlp_out)
        free(mlp_inj)
        return hyper_out, hn_next

    def decode_batched_verify_b2(
        self,
        hyper_x: ttnn.Tensor,
        cos: ttnn.Tensor,
        sin: ttnn.Tensor,
        pos4: ttnn.Tensor,
        page_table: ttnn.Tensor,
        shadow_rec=None,
        shadow_conv=None,
        hn_in: ttnn.Tensor | None = None,
        next_attn_hc=None,
        qsa_decode_ctx=None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor | None]:
        """Fused B=2 x MTP-1 verify pass (4 rows: [seq0_cur, seq0_dft, seq1_cur, seq1_dft])."""
        if hn_in is not None:
            attn_in_4d, attn_inj = self.attn_hc.mix_from_hn(hn_in)
        else:
            attn_in_4d, attn_inj = self.attn_hc.mix(hyper_x)
        if self.is_full_attention:
            qsa_hook = None
            if self.qsa_indexer is not None and qsa_decode_ctx is not None:
                cos_dev, sin_dev, pt_qsa, pos_qsa, rpos_qsa, shared, M_qsa, use_sparse, max_vis_g, slot_ids, pt_groups = qsa_decode_ctx
                self.qsa_indexer.decode_step_update(attn_in_4d, cos_dev, sin_dev, pt_qsa, pos_qsa, rpos_qsa, shared, M=M_qsa, slot_ids=slot_ids, compute_q=use_sparse)
                if use_sparse:
                    def _qsa_hook(kc, vc, _idx=self.qsa_indexer, _pt=pt_qsa, _pos=pos_qsa, _sh=shared, _m=M_qsa, _mvg=max_vis_g, _ptg=pt_groups):
                        _idx.scan_select_and_gather(kc, vc, _pt, _pos, _sh, M=_m, max_visible_groups=_mvg, pt_groups=_ptg)
                        return _sh.scratch_k, _sh.scratch_v, ttnn.reshape(_sh.scratch_pos[_m], [_m]), _sh.scratch_page_tables[_m]
                    qsa_hook = _qsa_hook
            attn_out_4d = attn_batched_forward(
                self.attention, attn_in_4d, cos, sin, pos4, page_table, verify_b2=True,
                qsa_sparse_hook=qsa_hook,
            )
        else:
            attn_out_4d = gdn_forward_batched_verify_b2(
                self.attention, attn_in_4d, pos4, shadow_rec, shadow_conv,
            )
        ttnn.deallocate(attn_in_4d)

        hyper_mid, hn_mlp = self.attn_hc.combine_and_rmsnorm(hyper_x, attn_out_4d, attn_inj, self.mlp_hc)
        free(hyper_x)
        ttnn.deallocate(attn_out_4d)
        free(attn_inj)

        mlp_in, mlp_inj = self.mlp_hc.mix_from_hn(hn_mlp)
        mlp_out = self.feed_forward._forward_routed(mlp_in, 4)
        ttnn.deallocate(mlp_in)

        if next_attn_hc is not None:
            hyper_out, hn_next = self.mlp_hc.combine_and_rmsnorm(hyper_mid, mlp_out, mlp_inj, next_attn_hc)
        else:
            hyper_out = self.mlp_hc.combine(hyper_mid, mlp_out, mlp_inj)
            hn_next = None
        free(hyper_mid)
        ttnn.deallocate(mlp_out)
        free(mlp_inj)
        return hyper_out, hn_next

    def verify_two(
        self,
        hyper_x: ttnn.Tensor,
        cos,
        sin,
        position_tensor,
        page_table,
        hn_in: ttnn.Tensor | None = None,
        next_attn_hc=None,
        qsa_decode_ctx=None,
    ):
        """Transactional M=2 speculative verification pass (rows=2, [1, 4, 2, 2048])."""
        if hn_in is not None:
            attn_in_4d, attn_inj = self.attn_hc.mix_from_hn(hn_in)
        else:
            attn_in_4d, attn_inj = self.attn_hc.mix(hyper_x)
        attn_in_3d = ttnn.reshape(attn_in_4d, [1, 2, self.args.dim])
        if self.is_full_attention:
            qsa_hook = None
            if self.qsa_indexer is not None and qsa_decode_ctx is not None:
                cos_dev, sin_dev, pt_qsa, pos_qsa, rpos_qsa, shared, M_qsa, use_sparse, max_vis_g, slot_ids = qsa_decode_ctx
                self.qsa_indexer.decode_step_update(attn_in_4d, cos_dev, sin_dev, pt_qsa, pos_qsa, rpos_qsa, shared, M=M_qsa, slot_ids=slot_ids, compute_q=use_sparse)
                if use_sparse:
                    def _qsa_hook(kc, vc, _idx=self.qsa_indexer, _pt=pt_qsa, _pos=pos_qsa, _sh=shared, _m=M_qsa, _mvg=max_vis_g):
                        _idx.scan_select_and_gather(kc, vc, _pt, _pos, _sh, M=_m, max_visible_groups=_mvg)
                        return _sh.scratch_k, _sh.scratch_v, _sh.scratch_pos[_m], _sh.scratch_page_tables[_m]
                    qsa_hook = _qsa_hook
            attn_out_3d, candidates = self.attention.verify_two(
                attn_in_3d,
                cos,
                sin,
                position_tensor,
                page_table,
                shadow_fill_page_table=None,
                shadow_source_page=0,
                shadow_same_page=False,
                qsa_sparse_hook=qsa_hook,
            )
        else:
            attn_out_3d, rec_cands, conv_cands = self.attention.verify_two(attn_in_3d)
            candidates = (rec_cands, conv_cands)
        ttnn.deallocate(attn_in_3d)
        attn_out_4d = ttnn.reshape(attn_out_3d, [1, 1, 2, self.args.dim])

        # Fused attn_hc.combine + mlp_hc.rmsnorm_pack!
        hyper_mid, hn_mlp = self.attn_hc.combine_and_rmsnorm(hyper_x, attn_out_4d, attn_inj, self.mlp_hc)
        free(hyper_x)
        ttnn.deallocate(attn_out_4d)
        free(attn_inj)

        mlp_in, mlp_inj = self.mlp_hc.mix_from_hn(hn_mlp)
        mlp_out = self.feed_forward.forward(mlp_in, mode="decode")
        ttnn.deallocate(mlp_in)

        if next_attn_hc is not None:
            hyper_out, hn_next = self.mlp_hc.combine_and_rmsnorm(hyper_mid, mlp_out, mlp_inj, next_attn_hc)
        else:
            hyper_out = self.mlp_hc.combine(hyper_mid, mlp_out, mlp_inj)
            hn_next = None
        free(hyper_mid)
        ttnn.deallocate(mlp_out)
        free(mlp_inj)
        if next_attn_hc is not None or hn_in is not None:
            return hyper_out, candidates, hn_next
        return hyper_out, candidates

    def verify_many(
        self,
        hyper_x: ttnn.Tensor,
        cos,
        sin,
        position_tensor,
        page_table,
    ):
        """Transactional M-row (2 <= M <= 16) speculative verification pass ([1, 4, M, 2048])."""
        rows = int(hyper_x.shape[-2])
        attn_in_4d, attn_inj = self.attn_hc.mix(hyper_x)
        attn_in_3d = ttnn.reshape(attn_in_4d, [1, rows, self.args.dim])
        if self.is_full_attention:
            attn_out_3d, candidates = self.attention.verify_many(
                attn_in_3d, cos, sin, position_tensor, page_table,
            )
        else:
            attn_out_3d, rec_cands, conv_cands = self.attention.verify_many(attn_in_3d)
            candidates = (rec_cands, conv_cands)
        ttnn.deallocate(attn_in_3d)
        attn_out_4d = ttnn.reshape(attn_out_3d, [1, 1, rows, self.args.dim])

        hyper_mid = self.attn_hc.combine(hyper_x, attn_out_4d, attn_inj)
        free(hyper_x)
        ttnn.deallocate(attn_out_4d)
        free(attn_inj)

        mlp_in, mlp_inj = self.mlp_hc.mix(hyper_mid)
        mlp_out = self.feed_forward.forward(mlp_in, mode="decode")
        ttnn.deallocate(mlp_in)

        hyper_out = self.mlp_hc.combine(hyper_mid, mlp_out, mlp_inj)
        free(hyper_mid)
        ttnn.deallocate(mlp_out)
        free(mlp_inj)
        return hyper_out

