"""Qwen4-35B-A3B full model on single Blackhole P150."""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch
import ttnn

from models.demos.blackhole.qwen36.tt.gdn import GDNConfig
from models.demos.blackhole.qwen36.tt.rope import Qwen36RoPESetup
from models.demos.blackhole.qwen4.config import Qwen4ModelArgs
from models.demos.blackhole.qwen4.hc_kernels import v2_select_row
from models.demos.blackhole.qwen4 import hc_decode_fused
from models.demos.blackhole.qwen4.hyper_connection import Qwen4HyperConnection, hc_stream_enabled
from models.demos.blackhole.qwen4.layer import Qwen4DecoderLayer
from models.demos.blackhole.qwen4.lm_head import Qwen4FastLMHead
from models.demos.blackhole.qwen4.ple import HostNGramTable
from models.demos.blackhole.qwen4.qsa_indexer import MAX_GROUPS, Qwen4QSASharedScratch
from models.demos.blackhole.qwen4.row_window import row_window
from models.demos.blackhole.qwen4.weight_mapping import LazyQwen4MoeStateDict


QSA_DEPTH_BUCKETS = (2048, 8192, 16384, 32768, 65536, 131072)  # visible groups per compiled sparse decode step


class Qwen4Transformer:
    """Single-P150 Qwen4-35B-A3B model supporting prefill + autoregressive decode."""

    def __init__(
        self,
        device,
        args: Qwen4ModelArgs,
        state_dict=None,
        ple_table: HostNGramTable | None = None,
        native_experts_dir: str | Path | None = None,
        native_shared_dir: str | Path | None = None,
        tensor_cache_path: str | Path | None = None,
        lm_head_mode: str = "bfp4:ram",
        lm_head_chunks: int = 8,
        hc_dtype: str = "bfp8",
        use_paged_attention: bool = True,
        kv_block_size: int = 64,
        kv_dtype: ttnn.DataType | None = None,
        defer_kv_alloc: bool = False,
    ):
        if kv_dtype is None:
            kv_dtype = ttnn.bfloat4_b if os.environ.get("QWEN4_KV_DTYPE", "bfp8").lower() == "bfp4" else ttnn.bfloat8_b
        # Default to audited Qwen4-35B-A3B Blackhole P150 precision policy:
        # 131K GPTQ BFP4 routed+shared MoE experts + all non-MoE layers in BFP8 + bfp4:ram LM head
        # (KL=0.0949 on 42,129-pos assistant-masked eval-subset.jsonl; drops BFP4 GDN inputs).
        if "QWEN36_EVAL_PRECISION" not in os.environ:
            import json as _json
            _layers = {}
            for _i in range(args.n_layers):
                if args.is_full_attention_layer(_i):
                    _layers[str(_i)] = {"attention": "bfp8"}
                else:
                    _layers[str(_i)] = {"gdn": "bfp8", "gdn_output": "bfp8", "attention": "bfp8"}
            os.environ["QWEN36_EVAL_PRECISION"] = _json.dumps({"layers": _layers, "lm_head": "bfp4"})

        self.device = device
        self.args = args
        self.cache_path = Path(tensor_cache_path) if tensor_cache_path is not None else None
        if state_dict is None:
            state_dict = LazyQwen4MoeStateDict(args.checkpoint_dir, native_experts_dir=native_experts_dir)
        self.ple_table = ple_table

        t0 = time.time()
        # Token embeddings kept on CPU (vocab 248320 * 2048 * 2B = 1.0 GB; saves 1 GB P150 DRAM
        # and lookup is <5 us on host CPU).
        self.embed_weight_cpu = state_dict["tok_embeddings.weight"].to(torch.bfloat16).contiguous()

        # RoPE setup (identical to Qwen3.6: head_dim=64, theta=1e7)
        self.rope = Qwen36RoPESetup(device, args)

        hc_tt_dtype = ttnn.bfloat4_b if hc_dtype == "bfp4" else ttnn.bfloat8_b
        # Resolve calibrated GPTQ-BFP4 shared experts (if explicitly passed or present alongside checkpoint)
        if native_shared_dir is None:
            _env_sh = os.environ.get("QWEN4_NATIVE_SHARED")
            if _env_sh:
                native_shared_dir = _env_sh
            elif (Path(args.checkpoint_dir).parent / "shared_bfp4_gptq_131k").is_dir():
                native_shared_dir = Path(args.checkpoint_dir).parent / "shared_bfp4_gptq_131k"
        self.native_shared_dir = Path(native_shared_dir) if native_shared_dir is not None else None
        if self.native_shared_dir is not None:
            print(
                f"[WeightMapping] Native GPTQ-BFP4 shared experts enabled: {self.native_shared_dir} "
                f"({args.n_layers * 2} entries, stream_cache_tag='shgptq131k')",
                flush=True,
            )
        # Decoder layers
        self.layers: list[Qwen4DecoderLayer] = []
        for idx in range(args.n_layers):
            layer = Qwen4DecoderLayer(
                device,
                args,
                state_dict,
                idx,
                tensor_cache_path=self.cache_path,
                hc_weight_dtype=hc_tt_dtype,
                native_shared_dir=self.native_shared_dir,
            )
            self.layers.append(layer)
            if (idx + 1) % 8 == 0 or idx + 1 == args.n_layers:
                print(
                    f"[Qwen4] Loaded {idx + 1}/{args.n_layers} layers in {time.time() - t0:.1f}s",
                    flush=True,
                )

        # Allocate compact L1 persistent state pool when fused native GDN is enabled
        self._native_gdn_states = []
        self._native_gdn_conv_pool = None
        if os.environ.get("QWEN_GDN_RECURRENT_FUSED") == "1":
            self._bind_native_gdn_l1_states()

        # Route GDN chunk prefill through C++ phased ttnn.transformer.chunk_gated_delta_rule (+20% prefill,
        # 42K gate KL 0.0565 vs 0.0563, dPPL +1.24% vs +1.58%). Set QWEN4_GDN_PREFILL_PHASED=0 to disable.
        self._gdn_prefill_const_tiles = None
        if os.environ.get("QWEN4_GDN_PREFILL_PHASED", "1") != "0":
            import models.experimental.gated_attention_gated_deltanet.tt.ttnn_gated_deltanet as _tgd
            from models.demos.blackhole.qwen36.tt.gdn.fused_chunk import (
                build_fused_const_tiles,
                chunk_gated_delta_rule_fused_adapter,
            )
            _const_tiles = build_fused_const_tiles(device)
            self._gdn_prefill_const_tiles = _const_tiles
            def _phased_adapter(*a, **kw):
                kw["const_tiles"] = _const_tiles
                o, s = chunk_gated_delta_rule_fused_adapter(*a, **kw)
                if s is not None and s.dtype != ttnn.bfloat16:
                    s_bf16 = ttnn.typecast(s, ttnn.bfloat16)
                    ttnn.deallocate(s)
                    s = s_bf16
                return o, s
            _tgd.chunk_gated_delta_rule_seq_adapter = _phased_adapter
            print("[VERIFY_OP] GDN prefill routed to C++ phased ttnn.transformer.chunk_gated_delta_rule (chunk_size=32, flat_qkv=True)", flush=True)

        # Final Hyper-Connection mixer (8192 -> 2048, use_combine=False; replaces final RMSNorm)
        final_hc_cache = (self.cache_path / "final_bfp4") if (self.cache_path is not None and hc_dtype == "bfp4") else self.cache_path
        self.final_mixer = Qwen4HyperConnection(
            device,
            state_dict,
            prefix="hyper_connection_mixer",
            hidden_size=args.dim,
            hc_count=args.hc_count,
            hc_lowrank=args.hc_lowrank,
            eps=args.norm_eps,
            use_combine=False,
            weight_dtype=hc_tt_dtype,
            cache_dir=final_hc_cache,
        )

        self._hc_decode = None
        if hc_decode_fused.enabled():
            if not hc_stream_enabled():
                raise ValueError("QWEN4_HC_DECODE_FUSED=1 needs QWEN4_HC_STREAM=1: the other prefill path has no weights then")
            self._hc_decode = hc_decode_fused.HCDecode(device)

        # LM head: 110-core chunked BFP8 or BFP4+Host-RAM-BF16 (`bfp4:ram`)
        self.lm_head = Qwen4FastLMHead(
            device,
            state_dict["output.weight"],
            mode=lm_head_mode,
            num_chunks=lm_head_chunks,
            rescore_k=64,
            tensor_cache_path=self.cache_path,
        )

        # Paged KV cache for all Full-Attention layers (required for fast decode & Metal Trace)
        self.use_paged_attention = use_paged_attention
        self.kv_block_size = kv_block_size
        self.kv_dtype = kv_dtype
        self._paged_kv_caches = []
        self._page_table = None
        _qsa_on = os.environ.get("QWEN4_QSA_DECODE") == "1"
        self._qsa_threshold = int(os.environ.get("QWEN4_QSA_THRESHOLD", "2052"))
        # With the switch at or above the context length no decode step may run sparse or touch the index.
        self._qsa_decode_reachable = _qsa_on and self._qsa_threshold < int(args.max_seq_len)
        # Batched decode with sparse and dense rows. A request decodes sparse if its prompt reached the switch with a complete
        # index; that is fixed at its last prefill chunk and kept for the whole answer, whoever shares the batch.
        self._multi_sparse = os.environ.get("QWEN4_MULTI_SPARSE", "0") == "1"
        if self._multi_sparse and not (self._qsa_decode_reachable and self._qsa_threshold > 2052 and os.environ.get("QWEN4_QSA_LAZY", "1") == "1"):
            raise ValueError("QWEN4_MULTI_SPARSE=1 needs QWEN4_QSA_DECODE=1, QWEN4_QSA_LAZY=1 and a QWEN4_QSA_THRESHOLD above 2052 and below the context")
        self._slot_index_upto: dict[int, int] = {}  # sparse requests only: slot -> tokens covered by index keys
        # Prompt chunks that end beyond this many tokens use sparse attention (0 = off). Needs the index from token 0.
        self._sparse_prefill_threshold = int(os.environ.get("QWEN4_SPARSE_PREFILL_THRESHOLD", "0"))
        if self._sparse_prefill_threshold > 0 and not _qsa_on:
            self._sparse_prefill_off("QWEN4_QSA_DECODE is not 1, so there is no index")
        elif self._sparse_prefill_threshold >= int(args.max_seq_len):
            self._sparse_prefill_off(f"the threshold is not below the context length {int(args.max_seq_len)}")
        self._qsa_enabled = self._qsa_decode_reachable or self._sparse_prefill_threshold > 0
        if self._qsa_enabled:
            # A scan writes the scores of a whole depth size; beyond the score buffer they would land in other device buffers.
            need = max(self._sparse_depth_key(int(args.max_seq_len) - 1)[1], int(args.max_seq_len) // 4)
            if MAX_GROUPS < need:
                raise ValueError(f"QWEN4_QSA_MAX_GROUPS={MAX_GROUPS} is too small for a context of {int(args.max_seq_len)} tokens: set at least {need}")
        self._qsa_lazy = (
            self._qsa_enabled
            and self._qsa_threshold > 2052
            and os.environ.get("QWEN4_QSA_LAZY", "1") == "1"
        )
        self._sparse_prefill_fits = None
        self._sparse_prefill_defer = False   # serving: decide at the end of warm-up, not in its first prefill
        self._first_mm_pos = 0               # position of the first image or video token of the prompt in prefill()
        self._qsa_index_upto = 0             # tokens covered by index keys that PREFILL wrote; -1 = no index from token 0
        self._qsa_write_index = False        # this prefill writes index keys (decode only does so when _qsa_active())
        self._qsa_index_active = (self._qsa_enabled and not self._qsa_lazy)
        self._qsa_scratch = None
        self._cos_dev = None
        self._sin_dev = None
        self._trace_qsa_key = None
        self._v2_trace_qsa_key = None
        self._v2s_trace_qsa_key = None
        if use_paged_attention and not defer_kv_alloc:
            self._allocate_paged_kv_caches()

        # Metal trace state (captured lazily on first traced decode step)
        self._trace_captured = False
        self._trace_a_id = None
        self._trace_b_id = None
        self._dec_hyper_in = None
        self._dec_after_l0 = None
        self._dec_after_ple = None
        self._dec_cos = None
        self._dec_sin = None
        self._dec_pos = None
        self._dec_h_last = None
        self._dec_logit_chunks = None

        # MTP-1 verify_two trace state
        self._v2_trace_captured = False
        self._v2_trace_a_id = None
        self._v2_trace_b_id = None
        self._v2_hyper_in = None
        self._v2_after_l0 = None
        self._v2_after_ple = None
        self._v2_cos = None
        self._v2_sin = None
        self._v2_pos = None
        self._v2_draft_tok = None
        self._v2_targets = None
        self._v2_accepted = None
        self._v2_last_hyper = None
        self._v2_l0_cands = None
        self._fused_commit_all = None

        # Sampled MTP-1 (J2/J3) two-trace state (Trace S1: verify+logits, Trace S2: commit+draft)
        self._v2s_trace_captured = False
        self._v2s_warmed = False
        self._v2s_trace_s1_id = None
        self._v2s_trace_s2_id = None
        self._v2s_s1_out = None
        self._v2s_acc_i32 = None
        self._v2s_next_tok_u32 = None
        self._v2s_mtp_pos_u32 = None
        self._v2s_mtp_pos_i32 = None
        self._v2s_draft_logits = None
        self._last_prefill_draft_logits = None

        # On-device Gumbel-max MTP-1 (Stage 2) single mega-trace state
        self._v2g_trace_captured = False
        self._v2g_warmed = False
        self._v2g_trace_qsa_key = None
        self._v2g_trace_id = None
        self._v2g_params_tgt = None
        self._v2g_params_dft = None
        self._v2g_pos_dummy = None
        self._v2g_pen_table = None
        self._v2g_out4 = None
        self._v2g_pen_state = None
        self._pen_upd = None

        # Concurrent batched decode state (Option B)
        self._batched_capacity = 0
        self._slot_rope_deltas: dict[int, int] = {}
        self._slot_req_rope: dict[int, tuple] = {}  # rope.request_table() of a slot between its prefill chunks
        self._dec_rope_pos1 = None
        self._v2_rope_pos2 = None
        self._batched_gdn_states = []  # list of (layer, bat_rec [cap,32,128,128], bat_conv [cap,3,8192])
        self._batched_traces = {}      # bucket -> trace_id
        self._batched_bufs = {}        # bucket -> dict of persistent device IO buffers

        self.seq_pos = 0
        print(
            f"[Qwen4] Model ready ({lm_head_mode} LM head, paged_kv={use_paged_attention}) in {time.time() - t0:.1f}s",
            flush=True,
        )

    def _allocate_paged_kv_caches(self, num_blocks: int | None = None):
        """Allocate paged KV caches [num_blocks, n_kv_heads, block_size, head_dim] for all full-attention layers."""
        seq_blocks = (self.args.max_seq_len + self.kv_block_size - 1) // self.kv_block_size
        pt_width = ((seq_blocks + 15) // 16) * 16
        if num_blocks is None:
            num_blocks = pt_width + 1
        num_blocks = max(int(num_blocks), pt_width + 1)
        kv_shape = [num_blocks, self.args.n_kv_heads, self.kv_block_size, self.args.head_dim]
        self._paged_kv_caches = []
        for layer in self.layers:
            if layer.is_full_attention:
                k_cache = ttnn.zeros(kv_shape, dtype=self.kv_dtype, layout=ttnn.TILE_LAYOUT, device=self.device)
                v_cache = ttnn.zeros(kv_shape, dtype=self.kv_dtype, layout=ttnn.TILE_LAYOUT, device=self.device)
                layer.attention.set_paged_kv_cache(k_cache, v_cache)
                if self._qsa_enabled and (not self._qsa_lazy) and getattr(layer, "qsa_indexer", None) is not None:
                    layer.qsa_indexer.allocate_cache(num_blocks)
                self._paged_kv_caches.append((k_cache, v_cache))
        if self._qsa_enabled and (not self._qsa_lazy) and self._qsa_scratch is None:
            self._qsa_scratch = Qwen4QSASharedScratch(self.device, max_rows=4)
        pt = torch.arange(pt_width, dtype=torch.int32).reshape(1, pt_width).contiguous()
        self._num_kv_blocks = num_blocks
        self._page_table_width = pt_width
        self._page_table_cpu = pt.clone()
        self._page_table = ttnn.from_torch(
            pt,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._chunk_page_table = ttnn.from_torch(
            pt,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._chunk_start_idx_tt = ttnn.from_torch(
            torch.zeros((1,), dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def allocate_qsa_buffers(self, mtp=None) -> None:
        """Allocate ALL QSA device tensors (weights, rings, paged index caches, shared scratch) in DRAM
        (deferred after KV/MTP/warmup and strictly before any trace capture).

        Temporarily plugs free DRAM holes below the highest existing KV/embedding buffer so
        FreeListOpt's best-fit policy places all QSA tensors in high DRAM and leaves the
        mid-DRAM free holes (used by prefill temporaries such as hyper_x) identical to r8.0.1.
        All plug buffers are freed immediately before returning (and strictly before trace capture).
        """
        if not self._qsa_enabled:
            return
        num_blocks = int(getattr(self, "_num_kv_blocks", 0))
        if num_blocks <= 0:
            return
        mtp_ref = mtp if mtp is not None else getattr(self, "_mtp_ref", None)
        needs_alloc = (self._qsa_scratch is None)
        if not needs_alloc:
            for layer in self.layers:
                idx = getattr(layer, "qsa_indexer", None)
                if idx is not None and (idx.paged_idx_k_cache is None or idx.w_k_tt is None):
                    needs_alloc = True
                    break
        if not needs_alloc and mtp_ref is not None and getattr(mtp_ref.layer, "qsa_indexer", None) is not None:
            if mtp_ref.layer.qsa_indexer.paged_idx_k_cache is None or mtp_ref.layer.qsa_indexer.w_k_tt is None:
                needs_alloc = True
        if not needs_alloc:
            return

        # Compute cutoff above existing KV caches / embedding so QSA tensors land in high DRAM.
        anchors = []
        for kc, vc in getattr(self, "_paged_kv_caches", ()):
            if kc is not None and hasattr(kc, "buffer_address"):
                anchors.append(int(kc.buffer_address()))
            if vc is not None and hasattr(vc, "buffer_address"):
                anchors.append(int(vc.buffer_address()))
        for t in (
            getattr(self, "_embed_dev", None),
            getattr(self, "_sin_dev", None),
            getattr(mtp_ref, "v_cache", None) if mtp_ref is not None else None,
        ):
            if t is not None and hasattr(t, "buffer_address"):
                anchors.append(int(t.buffer_address()))
        cutoff = (max(anchors) + 1_000_000) if anchors else 0

        plugs = []
        try:
            if cutoff > 0:
                for per_bank_tiles in (2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
                    for _ in range(300):
                        t = ttnn.empty(
                            [32, per_bank_tiles * 8 * 32],
                            dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,
                            device=self.device,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )
                        if int(t.buffer_address()) >= cutoff:
                            ttnn.deallocate(t)
                            break
                        plugs.append(t)
                for _rm_shape in ([4, 5, 128], [1, 32]):
                    for _ in range(600):
                        t = ttnn.empty(
                            _rm_shape,
                            dtype=ttnn.bfloat16,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=self.device,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )
                        if int(t.buffer_address()) >= cutoff:
                            ttnn.deallocate(t)
                            break
                        plugs.append(t)

            for layer in self.layers:
                idx = getattr(layer, "qsa_indexer", None)
                if idx is not None:
                    idx.materialize_device_tensors()
                    if idx.paged_idx_k_cache is None:
                        idx.allocate_cache(num_blocks)
            if mtp_ref is not None and getattr(mtp_ref.layer, "qsa_indexer", None) is not None:
                mtp_ref.layer.qsa_indexer.materialize_device_tensors()
                if mtp_ref.layer.qsa_indexer.paged_idx_k_cache is None:
                    mtp_nb = int(getattr(mtp_ref, "_num_kv_blocks", num_blocks)) or num_blocks
                    mtp_ref.layer.qsa_indexer.allocate_cache(mtp_nb)
            if self._qsa_scratch is None:
                self._qsa_scratch = Qwen4QSASharedScratch(self.device, max_rows=4)
        finally:
            for p in plugs:
                ttnn.deallocate(p)
            plugs.clear()

        # Verify every QSA device tensor > 4 KB landed above cutoff (no silent hole-plug cap overflow).
        if cutoff > 0:
            violations = []
            def _check_qsa_tensor(name, t):
                if t is None or not hasattr(t, "buffer_address"):
                    return
                nbytes = int(t.volume()) * (1 if t.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint8) else (2 if t.dtype in (ttnn.bfloat16, ttnn.uint16) else 4))
                if nbytes > 4096:
                    addr = int(t.buffer_address())
                    if addr < cutoff:
                        violations.append(f"{name}({nbytes}B)@{addr}<{cutoff}")
            for i, layer in enumerate(self.layers):
                idx = getattr(layer, "qsa_indexer", None)
                if idx is not None:
                    for attr in ("w_qk_tt", "w_k_tt", "q_norm_w", "k_norm_w", "k_norm_w_tile", "raw_k_ring", "paged_idx_k_cache"):
                        _check_qsa_tensor(f"L{i}.{attr}", getattr(idx, attr, None))
            if mtp_ref is not None and getattr(mtp_ref.layer, "qsa_indexer", None) is not None:
                midx = mtp_ref.layer.qsa_indexer
                for attr in ("w_qk_tt", "w_k_tt", "q_norm_w", "k_norm_w", "k_norm_w_tile", "raw_k_ring", "paged_idx_k_cache"):
                    _check_qsa_tensor(f"MTP.{attr}", getattr(midx, attr, None))
            if self._qsa_scratch is not None:
                for attr in ("wsum_tt", "q_idx_tile", "scores_dram", "topk_groups", "scratch_k", "scratch_v", "pf_wavg_tt", "pf_scaler_tt", "pf_eps_tt", "pf_lut32k_tt"):
                    _check_qsa_tensor(f"scratch.{attr}", getattr(self._qsa_scratch, attr, None))
            if violations:
                raise RuntimeError(
                    f"QSA hole-plug assertion failed: {len(violations)} QSA tensor(s) >4KB allocated below cutoff {cutoff}: "
                    + ", ".join(violations[:10])
                )

    def allocate_kv_caches(self, kv_cache_shape):
        """Allocate paged KV caches sized from vLLM's kv_cache_shape (includes reserved block 0)."""
        num_blocks = int(kv_cache_shape[0])
        if self._paged_kv_caches and self._num_kv_blocks == num_blocks:
            return self._paged_kv_caches
        self._allocate_paged_kv_caches(num_blocks=num_blocks)
        return self._paged_kv_caches

    def _check_blocks(self, page_table: torch.Tensor) -> None:
        """A block outside the pool would silently write over other device buffers."""
        lo, hi = int(page_table.min()), int(page_table.max())
        if lo < 0 or hi >= self._num_kv_blocks:
            raise ValueError(f"page table blocks {lo}..{hi} are outside the KV pool of {self._num_kv_blocks} blocks")

    def set_page_table_row(self, page_table_row: torch.Tensor) -> None:
        """Update live paged-KV page tables from vLLM scheduler's block indices."""
        row = torch.as_tensor(page_table_row, dtype=torch.int32, device="cpu").reshape(-1)
        self._check_blocks(row)
        w = self._page_table_width
        if row.numel() < w:
            row = torch.cat([row, torch.zeros(w - row.numel(), dtype=torch.int32)], dim=0)
        elif row.numel() > w:
            row = row[:w]
        row1 = row.unsqueeze(0).contiguous()
        self._page_table_cpu = row1.clone()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(row1, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._page_table,
        )
        if getattr(self, "_v2_page_table", None) is not None:
            row2 = row1.repeat(2, 1).contiguous()
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(row2, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
                self._v2_page_table,
            )

    def _bind_native_gdn_l1_states(self):
        """Allocate L1-sharded recurrent & conv state pool matching Qwen3.6's native GDN contract."""
        cfg = GDNConfig.from_args(self.args)
        gdn_layers = [l for l in self.layers if not l.is_full_attention]
        if not gdn_layers:
            return
        grid = self.device.compute_with_storage_grid_size()
        grid_x, grid_y = int(grid.x), int(grid.y)
        core_count = grid_x * grid_y
        all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})

        rec_rows = cfg.num_v_heads * cfg.head_k_dim
        rec_shard_rows = (rec_rows + core_count - 1) // core_count
        rec_mc = ttnn.create_sharded_memory_config(
            shape=(rec_shard_rows, cfg.head_v_dim),
            core_grid=all_cores,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        rec_states = [
            ttnn.from_torch(
                torch.zeros(1, cfg.num_v_heads, cfg.head_k_dim, cfg.head_v_dim, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
                memory_config=rec_mc,
            )
            for _ in gdn_layers
        ]

        conv_width = cfg.q_dim + cfg.k_dim + cfg.v_dim
        conv_rows_per_layer = cfg.conv_kernel_size - 1
        conv_rows = len(gdn_layers) * conv_rows_per_layer
        frontend_fused = os.environ.get("QWEN_GDN_FRONTEND_FUSED") == "1"
        conv_shard_rows = conv_rows_per_layer if frontend_fused else 1
        conv_core_count = conv_rows // conv_shard_rows
        conv_cores = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(i // grid_y, i % grid_y),
                    ttnn.CoreCoord(i // grid_y, i % grid_y),
                )
                for i in range(conv_core_count)
            }
        )
        conv_mc = ttnn.create_sharded_memory_config(
            shape=(conv_shard_rows, conv_width),
            core_grid=conv_cores,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self._native_gdn_conv_pool = ttnn.from_torch(
            torch.zeros(1, conv_rows, conv_width, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=conv_mc,
        )
        self._native_gdn_states = []
        for idx, (layer, rec) in enumerate(zip(gdn_layers, rec_states)):
            conv = ttnn.narrow(self._native_gdn_conv_pool, 1, idx * conv_rows_per_layer, conv_rows_per_layer)
            layer.attention.set_external_state(rec, conv)
            self._native_gdn_states.append((layer, rec, conv))

    def release_traces(self) -> None:
        """Release any active Metal decode traces so eager long prefill never collides with trace buffers."""
        ttnn.synchronize_device(self.device)
        if getattr(self, "_v2_trace_captured", False):
            if getattr(self, "_v2_trace_ab_id", None) is not None:
                ttnn.release_trace(self.device, self._v2_trace_ab_id)
                self._v2_trace_ab_id = None
            self._v2_trace_captured = False
        if getattr(self, "_trace_captured", False):
            for attr in ("_trace_a_id", "_trace_b_id"):
                tid = getattr(self, attr, None)
                if tid is not None:
                    ttnn.release_trace(self.device, tid)
                    setattr(self, attr, None)
            if getattr(self, "_dec_h_last", None) is not None:
                ttnn.deallocate(self._dec_h_last)
                self._dec_h_last = None
            if getattr(self, "_dec_logit_chunks", None) is not None:
                for _c in self._dec_logit_chunks:
                    ttnn.deallocate(_c)
                self._dec_logit_chunks = None
            self._trace_captured = False
        if getattr(self, "_v3_trace_captured", False):
            if getattr(self, "_v3_trace_id", None) is not None:
                ttnn.release_trace(self.device, self._v3_trace_id)
                self._v3_trace_id = None
            self._v3_trace_captured = False
        if getattr(self, "_v2s_trace_captured", False) or getattr(self, "_v2s_s1_out", None) is not None:
            for attr in ("_v2s_trace_s1_id", "_v2s_trace_s2_id"):
                tid = getattr(self, attr, None)
                if tid is not None:
                    ttnn.release_trace(self.device, tid)
                    setattr(self, attr, None)
            if getattr(self, "_v2s_s1_out", None) is not None:
                hx_d, ple_x0_d, ple_x1_d, cands, logits2_d = self._v2s_s1_out
                for _t in (hx_d, ple_x0_d, ple_x1_d, logits2_d):
                    if _t is not None:
                        try:
                            ttnn.deallocate(_t)
                        except Exception:
                            pass
                for layer, cand in cands:
                    if not layer.is_full_attention:
                        (s1, s2), _ = cand
                        for _t in (s1, s2):
                            try:
                                ttnn.deallocate(_t)
                            except Exception:
                                pass
                self._v2s_s1_out = None
            self._v2s_trace_captured = False
        if getattr(self, "_v2g_trace_captured", False):
            if getattr(self, "_v2g_trace_id", None) is not None:
                ttnn.release_trace(self.device, self._v2g_trace_id)
                self._v2g_trace_id = None
            self._v2g_trace_captured = False
        self._v2g_pen_state = None
        if getattr(self, "_batched_traces", None):
            for _b, tid in list(self._batched_traces.items()):
                if tid is not None:
                    ttnn.release_trace(self.device, tid)
            self._batched_traces.clear()
            for _bufs in getattr(self, "_batched_bufs", {}).values():
                if _bufs.get("logits_rm") is not None:
                    for _c in _bufs["logits_rm"]:
                        ttnn.deallocate(_c)
                    _bufs["logits_rm"] = None
        if getattr(self, "_b2_mtp_bufs", None) is not None:
            _b2b = self._b2_mtp_bufs
            for _k in ("v_trace_id", "d_trace_id"):
                _tid = _b2b.get(_k)
                if _tid is not None:
                    ttnn.release_trace(self.device, _tid)
                    _b2b[_k] = None
            for _tid in _b2b.get("rb_traces", {}).values():
                ttnn.release_trace(self.device, _tid)
            _b2b["rb_traces"] = {}
            if _b2b.get("v_chunks") is not None:
                for _c in _b2b["v_chunks"]:
                    ttnn.deallocate(_c)
                _b2b["v_chunks"] = None
            if _b2b.get("d_logits_rm") is not None:
                ttnn.deallocate(_b2b["d_logits_rm"])
                _b2b["d_logits_rm"] = None

    def reset(self):
        self.seq_pos = 0
        self._v2g_pen_state = None
        if self.ple_table is not None:
            self.ple_table.reset(slot=0)
        for layer in self.layers:
            if not layer.is_full_attention and self._native_gdn_states:
                if layer.ple is not None:
                    layer.ple.reset_state()
                dn = layer.attention
                if getattr(dn, "split_conv_state", None) is not None:
                    for buf in dn.split_conv_state:
                        ttnn.deallocate(buf)
                    dn.split_conv_state = None
                continue
            layer.reset_state()
        if self._native_gdn_states:
            # Zero L1 recurrent and conv buffers in-place (preserving device addresses!)
            z_conv = ttnn.from_torch(
                torch.zeros(tuple(int(d) for d in self._native_gdn_conv_pool.shape), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            ttnn.copy_host_to_device_tensor(z_conv, self._native_gdn_conv_pool)
            rec0 = self._native_gdn_states[0][1]
            z_rec = ttnn.from_torch(
                torch.zeros(tuple(int(d) for d in rec0.shape), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            for layer, rec, conv in self._native_gdn_states:
                ttnn.copy_host_to_device_tensor(z_rec, rec)
                layer.attention.set_external_state(rec, conv)
        self._qsa_index_upto = 0
        if self._qsa_enabled:
            self._qsa_index_active = (not self._qsa_lazy)
            z_ring = torch.zeros((4, 128), dtype=torch.bfloat16)
            for layer in self.layers:
                if getattr(layer, "qsa_indexer", None) is not None:
                    layer.qsa_indexer.restore_ring(z_ring, slot=0)

    def capture_resume_state(self) -> tuple[dict, int]:
        """Capture all non-KV model state (30 GDN rec + conv, Layer-1 PLE ring + n-gram ctx) to CPU."""
        ttnn.synchronize_device(self.device)
        gdn_rec = []
        nbytes = 0
        if self._native_gdn_states:
            conv_cpu = ttnn.to_torch(self._native_gdn_conv_pool).to(torch.bfloat16).contiguous()
            nbytes += int(conv_cpu.numel() * conv_cpu.element_size())
            for _layer, rec, _conv in self._native_gdn_states:
                r_cpu = ttnn.to_torch(rec).to(torch.bfloat16).contiguous()
                nbytes += int(r_cpu.numel() * r_cpu.element_size())
                gdn_rec.append(r_cpu)
        else:
            conv_cpu = None
        ple_snap = None
        for layer in self.layers:
            if layer.ple is not None:
                ple_snap = layer.ple.snapshot_state()
                for t in ple_snap["conv_ring"]:
                    nbytes += int(t.numel() * t.element_size())
                nbytes += int(ple_snap["conv_hist_9"].numel() * ple_snap["conv_hist_9"].element_size())
                nbytes += int(ple_snap["conv_hist_cpu"].numel() * ple_snap["conv_hist_cpu"].element_size())
                break
        ple_ctx = self.ple_table.get_context(slot=0) if self.ple_table is not None else None
        if ple_ctx is not None:
            nbytes += int(ple_ctx.numel() * ple_ctx.element_size())
        qsa_rings = None
        if self._qsa_enabled and self._qsa_index_complete(self.seq_pos):
            qsa_rings = []
            for layer in self.layers:
                if getattr(layer, "qsa_indexer", None) is not None:
                    rc = layer.qsa_indexer.capture_ring(slot=0)
                    nbytes += int(rc.numel() * rc.element_size())
                    qsa_rings.append(rc)
        return {
            "gdn_rec": gdn_rec,
            "gdn_conv": conv_cpu,
            "ple_snap": ple_snap,
            "ple_ctx": ple_ctx,
            "rope_delta": self.rope.delta_at(self.seq_pos),
            "qsa_rings": qsa_rings,
        }, nbytes

    def restore_resume_state(self, payload: dict, start_pos: int, skip_gdn_layer: int | None = None) -> None:
        """Restore non-KV model state in-place (preserving device addresses for Metal traces)."""
        self.seq_pos = int(start_pos)
        self._v2g_pen_state = None
        self.rope.set_request_table(None)
        self.rope.rope_delta = int(payload.get("rope_delta", 0))
        if self.ple_table is not None and payload.get("ple_ctx") is not None:
            self.ple_table.set_context(payload["ple_ctx"], slot=0)
        for layer in self.layers:
            if layer.ple is not None and payload.get("ple_snap") is not None:
                layer.ple.restore_state(payload["ple_snap"])
            if not layer.is_full_attention and self._native_gdn_states:
                dn = layer.attention
                if getattr(dn, "split_conv_state", None) is not None:
                    for buf in dn.split_conv_state:
                        ttnn.deallocate(buf)
                    dn.split_conv_state = None
        if self._native_gdn_states:
            conv_host = ttnn.from_torch(
                payload["gdn_conv"].contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            ttnn.copy_host_to_device_tensor(conv_host, self._native_gdn_conv_pool)
            for idx, (layer, rec, conv) in enumerate(self._native_gdn_states):
                if skip_gdn_layer is not None and idx == skip_gdn_layer:
                    # Planted-bug hook: leave this layer zeroed to verify exactness harness catches missing state
                    z_rec = ttnn.from_torch(
                        torch.zeros(tuple(int(d) for d in rec.shape), dtype=torch.bfloat16),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                    )
                    ttnn.copy_host_to_device_tensor(z_rec, rec)
                else:
                    r_host = ttnn.from_torch(
                        payload["gdn_rec"][idx].contiguous(),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                    )
                    ttnn.copy_host_to_device_tensor(r_host, rec)
                layer.attention.set_external_state(rec, conv)
        if self._qsa_enabled:
            self._qsa_index_active = (not self._qsa_lazy) or (payload.get("qsa_rings") is not None)
            self._qsa_index_upto = int(start_pos) if self._qsa_index_active else -1
            if payload.get("qsa_rings") is not None:
                r_idx = 0
                for layer in self.layers:
                    if getattr(layer, "qsa_indexer", None) is not None:
                        layer.qsa_indexer.restore_ring(payload["qsa_rings"][r_idx], slot=0)
                        r_idx += 1

    def _ensure_cos_sin_dev(self):
        if self._cos_dev is None:
            DRAM = ttnn.DRAM_MEMORY_CONFIG
            self._cos_dev = ttnn.from_torch(
                self.rope.cos_cpu.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            )
            self._sin_dev = ttnn.from_torch(
                self.rope.sin_cpu.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            )

    def _qsa_active(self) -> bool:
        return bool(self._qsa_enabled and (self._qsa_index_active or not self._qsa_lazy))

    def _sparse_prefill_off(self, reason: str) -> None:
        """The flag is set but sparse prefill does not run: always say so. The server smoke looks for the marker."""
        from loguru import logger

        logger.warning(f"[Qwen4] SPARSE_PREFILL_OFF: {reason}; all prompts run dense")
        self._sparse_prefill_threshold = 0

    def decide_sparse_prefill(self) -> None:
        """Check once per process whether sparse prefill fits, so that every prompt, cold or resumed, takes the same path.
        Serving calls this in warm-up, when all persistent buffers exist and before the traces are captured (memory_ok keeps
        room for those); scripts get it on the first prefill."""
        if self._sparse_prefill_threshold <= 0:
            return
        self._sparse_prefill_defer = False
        if self._qsa_scratch is None:
            self._sparse_prefill_fits = False
            self._sparse_prefill_off("the index buffers are not allocated")
            return
        from models.demos.blackhole.qwen4.qsa_sparse_prefill import memory_ok
        self._sparse_prefill_fits, l1, dram = memory_ok(self.device, int(self.args.max_seq_len))
        room = f"free L1 {l1} B/core, DRAM {dram} B/bank"
        if self._sparse_prefill_fits:
            print(f"[Qwen4] sparse prefill on: {room}", flush=True)
        else:
            self._sparse_prefill_off(f"not enough memory ({room})")

    def warm_sparse_prefill(self, mtp=None) -> bool:
        """Build the programs of every sparse prefill bucket (full and padded), main layers and MTP, so that no request does.
        Runs one chunk of dummy tokens per case at the first position that may be sparse, on whatever keys the blocks hold."""
        if not self._sparse_prefill_fits:
            return False
        from models.demos.blackhole.qwen4.qsa_sparse_prefill import MIN_START

        threshold, self._sparse_prefill_threshold = self._sparse_prefill_threshold, MIN_START
        try:
            for bucket in (128, 256, 512, 1024, 1280, 1536, 1792, 2048):
                for tokens in (bucket, bucket - 1):
                    if MIN_START + tokens > self.args.max_seq_len:
                        continue
                    self.reset()
                    if mtp is not None:
                        mtp.reset()
                    self.seq_pos = self._qsa_index_upto = MIN_START
                    self.prefill(torch.ones((1, MIN_START + tokens), dtype=torch.long), mtp=mtp, start_pos=MIN_START)
            ttnn.synchronize_device(self.device)
        finally:
            self._sparse_prefill_threshold = threshold
            self.reset()
        return True

    def _chunk_is_sparse(self, pos0: int, pos1: int) -> bool:
        """The one rule for sparse chunks; also keys the compiled prefill buckets. Chunks from the first image or video token
        on stay dense: their index keys are right, but sparse prefill was only validated on text. Deciding by that
        position, not per request, keeps a prompt that resumes from its text part equal to a cold run."""
        from models.demos.blackhole.qwen4.qsa_sparse_prefill import MIN_START
        return bool(
            self._qsa_write_index
            and self._sparse_prefill_fits
            and 0 < self._sparse_prefill_threshold < pos1
            and pos0 >= MIN_START
            and pos1 <= self._first_mm_pos
        )

    def qsa_index_flags(self) -> tuple:
        """Index state of the live sequence, kept per slot when chunks of several requests interleave."""
        return self._qsa_index_active, self._qsa_write_index, self._qsa_index_upto

    def set_qsa_index_flags(self, flags: tuple) -> None:
        self._qsa_index_active, self._qsa_write_index, self._qsa_index_upto = flags

    def _qsa_index_complete(self, pos: int) -> bool:
        """True if index keys exist for all complete groups before pos. Decode below the switch writes none, so after
        such a decode only the part that prefill wrote counts."""
        return self._qsa_active() or bool(self._qsa_enabled and self._qsa_write_index and self._qsa_index_upto >= pos)

    def _qsa_depth_bucket(self, pos: int) -> tuple[bool, int]:
        if not self._qsa_decode_reachable or not self._qsa_active() or pos < self._qsa_threshold:
            return False, 0
        return self._sparse_depth_key(pos)

    @staticmethod
    def _sparse_depth_key(pos: int) -> tuple[bool, int]:
        vis_g = (pos + 1) // 4
        for b in QSA_DEPTH_BUCKETS:
            if vis_g <= b:
                return True, b
        return True, 131072

    def _qsa_trace_key(self, pos: int):
        if not self._qsa_enabled:
            return None
        if not self._qsa_active():
            return ("off", 0)
        return self._qsa_depth_bucket(pos)

    def _release_before_new_sparse_size(self, qsa_key) -> None:
        """Call before the first, untraced cycle of a depth size. Start-up only runs the size at the switch; a deeper one can
        build programs, and their buffers must not land in memory that a live trace writes on its next replay."""
        if not isinstance(qsa_key, tuple) or qsa_key[0] is not True:
            return
        b2 = getattr(self, "_b2_mtp_bufs", None)
        if (
            any(getattr(self, f"_{n}_captured", False) for n in ("trace", "v2_trace", "v2s_trace", "v2g_trace", "v3_trace"))
            or self._batched_traces
            or (b2 is not None and b2.get("v_trace_id") is not None)
        ):
            self.release_traces()

    # QWEN4_MULTI_SPARSE: which slots decode sparse. A slot has an entry in _slot_index_upto only if its request is sparse.
    def set_slot_index(self, slot: int, tokens: int | None) -> None:
        """Fix the choice of a slot's request after its last prefill chunk of `tokens`; None while its prefill is running."""
        if tokens is None or not (self._multi_sparse and self._qsa_index_active):
            self._slot_index_upto.pop(slot, None)
            return
        if self._qsa_index_upto != tokens:
            raise RuntimeError(f"slot {slot}: the sparse index covers {self._qsa_index_upto} of {tokens} prompt tokens")
        self._slot_index_upto[slot] = int(tokens)

    def _sparse_slots(self, positions) -> list[bool]:
        """Per slot 0, 1, ...: does it decode sparse at this position? Raises if its index has a hole before it."""
        out = []
        for slot, pos in enumerate(positions):
            upto = self._slot_index_upto.get(slot) if self._multi_sparse and int(pos) >= 0 else None
            if upto is not None and int(pos) > upto:
                raise RuntimeError(f"slot {slot}: sparse decode at {int(pos)}, but the index only covers {upto} tokens")
            out.append(upto is not None)
        return out

    def begin_solo_step(self) -> None:
        """Before a single-user step of slot 0 in a multi-client model: take over the choice made for its request."""
        if self._multi_sparse:
            self._qsa_index_active = self._sparse_slots([self.seq_pos])[0]

    def end_solo_step(self) -> None:
        if 0 in self._slot_index_upto:
            self._slot_index_upto[0] = self.seq_pos

    def _batched_qsa_key(self, positions, sparse: list[bool]) -> tuple[bool, int]:
        if not self._multi_sparse:
            return self._qsa_depth_bucket(max((int(p) for p in positions if int(p) >= 0), default=0)) if self._qsa_enabled else (False, 0)
        return self._sparse_depth_key(max(int(p) for p, s in zip(positions, sparse) if s)) if any(sparse) else (False, 0)

    def _batched_qsa_ctx(self, qsa_key, page_table, positions, rope_positions, rows: int, slot_ids, pt_groups, split):
        """Context of Qwen4QSAIndexer.batched_decode_hook, None = plain dense attention without index work."""
        use_sparse, max_groups = qsa_key
        dense_positions = None
        if self._multi_sparse:
            if not use_sparse:
                return None
            dense_positions, positions = split
        elif not self._qsa_decode_reachable:
            return None
        return (self._cos_dev, self._sin_dev, page_table, positions, rope_positions, self._qsa_scratch, rows, use_sparse, max_groups,
                slot_ids, pt_groups, dense_positions)

    def _split_buffers(self, rows: int):
        """Positions of the dense and of the sparse rows of a batch, -1 for the others."""
        if not self._multi_sparse:
            return None
        return tuple(ttnn.from_torch(torch.full((rows,), -1, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                     device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG) for _ in range(2))

    @staticmethod
    def _stage_split(split, positions, sparse: list[bool]) -> None:
        for buffer, wanted in zip(split, (False, True)):
            row = torch.tensor([int(p) if s is wanted else -1 for p, s in zip(positions, sparse)], dtype=torch.int32)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(row, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), buffer)

    def warm_multi_sparse(self, mtp=None) -> bool:
        """Build the programs of every batched step with sparse rows before trace capture. All rows are idle."""
        if not self._multi_sparse or not self._batched_gdn_states:
            return False
        first, last = (self._sparse_depth_key(p)[1] for p in (self._qsa_threshold, self.args.max_seq_len - 1))
        keys = [(True, b) for b in QSA_DEPTH_BUCKETS if first <= b <= last]
        self._bind_batched_gdn_states(True)
        try:
            for key in keys:
                for bucket in (2, 4):
                    if bucket <= self._batched_capacity:
                        for t in self._run_batched_body(bucket, self._ensure_batched_bucket_bufs(bucket), key):
                            ttnn.deallocate(t)
                if mtp is not None:
                    bufs = self._ensure_b2_mtp_bufs()
                    for t in (*self._run_b2_mtp_verify_body(bufs, key), self._run_b2_mtp_draft_body(bufs, mtp, key)):
                        ttnn.deallocate(t)
        finally:
            self._bind_batched_gdn_states(False)
        for slot in (0, 1):
            self.reset_slot(slot)
        return True

    def _compute_logits_cpu(self, h_last: ttnn.Tensor) -> torch.Tensor:
        """h_last: [1, 1, 1, 2048] BF16 TILE -> [vocab_size] FP32 CPU tensor."""
        return self.lm_head.forward_logits_cpu(h_last)

    def prefill(
        self,
        input_ids: torch.Tensor,
        ple_embeddings_cpu: torch.Tensor | None = None,
        diag_norms: list[float] | None = None,
        mtp=None,
        chunk_size: int = 2048,
        start_pos: int = 0,
        snapshot_cb=None,
        is_final: bool = True,
        next_tok_for_mtp: int | None = None,
        vision_embeds_by_span: dict[tuple[int, int], torch.Tensor] | None = None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        full_ids_for_rope: torch.Tensor | None = None,
        keep_staged_rope: bool = False,
        force_qsa_index: bool = False,
    ) -> torch.Tensor:
        """Prefill prompt token IDs [1, T] or [T] -> returns last-token logits [vocab_size] FP32.

        Automatically chunks prompts longer than `chunk_size` (default 2048, multiple of
        kv_block_size=64) to bound GDN L1 + MoE routing memory and reuse compiled 2K kernels.
        When `start_pos > 0`, assumes model state has been restored to `start_pos` (a multiple
        of `chunk_size`) and prefills only `input_ids[:, start_pos:T]` with identical chunking.
        """
        if mtp is not None:
            self._mtp_ref = mtp
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        T = int(input_ids.shape[1])
        start_pos = int(start_pos)
        if start_pos < 0 or start_pos >= T:
            raise ValueError(f"Invalid start_pos={start_pos} for T={T}")
        if start_pos > 0 and (start_pos % chunk_size != 0):
            raise ValueError(f"start_pos={start_pos} must be a multiple of chunk_size={chunk_size}")
        if self._sparse_prefill_fits is None and not self._sparse_prefill_defer:
            self.decide_sparse_prefill()
        sparse_on = bool(self._sparse_prefill_threshold > 0 and self._sparse_prefill_fits)
        # With sparse prefill every prompt writes its index from token 0, so that a chat that starts short and is resumed
        # beyond the threshold takes the same path as a cold run. Decode keeps its own rule (_qsa_index_active).
        have_index = start_pos == 0 or self._qsa_active() or (sparse_on and self._qsa_index_upto >= start_pos)
        if force_qsa_index and self._qsa_enabled:
            self._qsa_index_active = True
        elif self._qsa_lazy:
            self._qsa_index_active = bool(have_index and self._qsa_decode_reachable and (T >= self._qsa_threshold))
        self._qsa_write_index = bool(self._qsa_enabled and (self._qsa_active() or (sparse_on and have_index)))
        self._qsa_index_upto = start_pos if self._qsa_write_index else -1
        if self._qsa_write_index:
            # Hard error instead of lazy allocation: persistent QSA buffers must be allocated
            # during startup warmup strictly BEFORE any decode trace capture.
            if self._qsa_scratch is None or any(
                getattr(l, "qsa_indexer", None) is not None
                and (l.qsa_indexer.paged_idx_k_cache is None or l.qsa_indexer.w_k_tt is None)
                for l in self.layers
            ):
                raise RuntimeError(
                    "QSA buffers not allocated before capture: call model.allocate_qsa_buffers() during startup warmup"
                )
        tail_T = T - start_pos

        # Release active decode traces before long eager prefill (>256 tokens), whenever
        # batched traces are active, or when compiling a previously unseen prefill bucket.
        _seen_buckets = getattr(self, "_compiled_prefill_buckets", None)
        if _seen_buckets is None:
            _seen_buckets = self._compiled_prefill_buckets = set()
        _tail_rem = tail_T % chunk_size or chunk_size
        if self.use_paged_attention:
            _b_list = (128, 256, 512, 1024, 1280, 1536, 1792, 2048) if start_pos > 0 else (64, 128, 256, 512, 1024, 1280, 1536, 1792, 2048)
            _bucket_key = 2048
            for _b in _b_list:
                if _tail_rem <= _b:
                    _bucket_key = _b
                    break
            if _tail_rem > _bucket_key:
                _bucket_key = ((_tail_rem + self.kv_block_size - 1) // self.kv_block_size) * self.kv_block_size
        else:
            _bucket_key = ((_tail_rem + 31) // 32) * 32
        # A sparse tail chunk compiles other programs than a dense one of the same size.
        if self._qsa_write_index:
            mm = (input_ids[0] == int(getattr(self.args, "image_token_id", 248056))) | (input_ids[0] == int(getattr(self.args, "video_token_id", 248057)))
            self._first_mm_pos = int(mm.nonzero()[0]) if bool(mm.any()) else T
        _bucket_entry = (_bucket_key, bool(self._qsa_write_index)) + (("sparse",) if self._chunk_is_sparse(T - _tail_rem, T) else ())
        _unseen_bucket = _bucket_entry not in _seen_buckets
        _has_b2_mtp = getattr(self, "_b2_mtp_bufs", None) is not None and self._b2_mtp_bufs.get("v_trace_id") is not None
        self._v2g_pen_state = None
        if (tail_T > 256 or _unseen_bucket or bool(getattr(self, "_batched_traces", None)) or _has_b2_mtp) and (
            getattr(self, "_v2_trace_captured", False)
            or getattr(self, "_trace_captured", False)
            or getattr(self, "_v3_trace_captured", False)
            or getattr(self, "_v2s_trace_captured", False)
            or getattr(self, "_v2g_trace_captured", False)
            or bool(getattr(self, "_batched_traces", None))
            or _has_b2_mtp
        ):
            self.release_traces()
        _seen_buckets.add(_bucket_entry)

        # Stage per-request 3D M-RoPE table on sequence start (text-only clears table & rope_delta=0).
        if start_pos == 0 and not keep_staged_rope:
            if image_grid_thw is not None or video_grid_thw is not None:
                rope_ids = full_ids_for_rope if full_ids_for_rope is not None else input_ids
                self.rope.build_request_rope(
                    rope_ids, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw
                )
            else:
                self.rope.build_request_rope(input_ids, image_grid_thw=None, video_grid_thw=None)

        # Precompute exact pad positions for non-contiguous spans (videos interleave <t.x seconds>
        # and <|vision_start|>/<|vision_end|> tokens with <|video_pad|>).
        span_pad_positions: dict[tuple[int, int], torch.Tensor] | None = None
        if vision_embeds_by_span:
            ids_for_span = (
                full_ids_for_rope[0] if full_ids_for_rope is not None else input_ids[0]
            ).to(dtype=torch.long, device="cpu")
            vid_tok_id = int(getattr(self.args, "video_token_id", 248057))
            for (off, ilen), v_emb in vision_embeds_by_span.items():
                if v_emb.shape[0] != ilen:
                    if span_pad_positions is None:
                        span_pad_positions = {}
                    span_slice = ids_for_span[off : off + ilen]
                    rel_pos = torch.nonzero(span_slice == vid_tok_id, as_tuple=False).reshape(-1)
                    if rel_pos.numel() != v_emb.shape[0]:
                        raise RuntimeError(
                            f"Video pad count mismatch in span ({off}, {ilen}): "
                            f"found {rel_pos.numel()} video_pad tokens (id={vid_tok_id}) vs "
                            f"{v_emb.shape[0]} vision embeddings"
                        )
                    span_pad_positions[(off, ilen)] = rel_pos + off

        def _vision_embed_at(abs_pos: int) -> torch.Tensor | None:
            if not vision_embeds_by_span:
                return None
            for (off, ilen), v_emb in vision_embeds_by_span.items():
                if off <= abs_pos < off + ilen:
                    if v_emb.shape[0] == ilen:
                        return v_emb[abs_pos - off]
                    pad_pos = span_pad_positions[(off, ilen)]
                    idx = int(torch.searchsorted(pad_pos, abs_pos).item())
                    if idx < pad_pos.numel() and int(pad_pos[idx].item()) == abs_pos:
                        return v_emb[idx]
                    return None
            return None

        if (start_pos == 0 and T <= chunk_size) or not self.use_paged_attention:
            if ple_embeddings_cpu is None and self.ple_table is not None:
                ple_embeddings_cpu = self.ple_table.lookup(input_ids[:, start_pos:T], slot=0, update_cache=True)
            next_emb = _vision_embed_at(T) if (not is_final) else None
            lg = self._prefill_single_chunk(
                input_ids[:, start_pos:T],
                ple_embeddings_cpu=ple_embeddings_cpu,
                diag_norms=diag_norms,
                mtp=mtp,
                is_last=is_final,
                next_tok_for_mtp=next_tok_for_mtp,
                vision_embeds_by_span=vision_embeds_by_span,
                span_pad_positions=span_pad_positions,
                next_embed_for_mtp=next_emb,
            )
            return lg if lg is not None else torch.zeros(self.args.vocab_size, dtype=torch.float32)

        logits = None
        for s0 in range(start_pos, T, chunk_size):
            s1 = min(s0 + chunk_size, T)
            is_last = is_final and (s1 == T)
            sub_ids = input_ids[:, s0:s1]
            if ple_embeddings_cpu is not None:
                p0, p1 = s0 - start_pos, s1 - start_pos
                sub_ple = ple_embeddings_cpu[:, p0:p1, :] if ple_embeddings_cpu.ndim == 3 else ple_embeddings_cpu[p0:p1]
            elif self.ple_table is not None:
                # Per-chunk PLE lookup keeps self.ple_table._context[0] exact at every chunk boundary s1!
                sub_ple = self.ple_table.lookup(sub_ids, slot=0, update_cache=True)
            else:
                sub_ple = None
            next_tok = int(input_ids[0, s1].item()) if (s1 < T) else next_tok_for_mtp
            next_emb = _vision_embed_at(s1) if (not is_last) else None
            logits = self._prefill_single_chunk(
                sub_ids,
                ple_embeddings_cpu=sub_ple,
                diag_norms=diag_norms if is_last else None,
                mtp=mtp,
                is_last=is_last,
                next_tok_for_mtp=next_tok,
                vision_embeds_by_span=vision_embeds_by_span,
                span_pad_positions=span_pad_positions,
                next_embed_for_mtp=next_emb,
            )
            if not is_last and snapshot_cb is not None and (s1 % chunk_size == 0):
                snapshot_cb(s1)
        return logits if logits is not None else torch.zeros(self.args.vocab_size, dtype=torch.float32)

    def _prefill_single_chunk(
        self,
        input_ids: torch.Tensor,
        ple_embeddings_cpu: torch.Tensor | None = None,
        diag_norms: list[float] | None = None,
        mtp=None,
        is_last: bool = True,
        next_tok_for_mtp: int | None = None,
        vision_embeds_by_span: dict[tuple[int, int], torch.Tensor] | None = None,
        span_pad_positions: dict[tuple[int, int], torch.Tensor] | None = None,
        next_embed_for_mtp: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        T = int(input_ids.shape[1])

        # Embed on CPU and broadcast to 4-stream [1, 4, pad_T, 2048]
        emb = self.embed_weight_cpu[input_ids[0].long()]  # [T, 2048]
        if vision_embeds_by_span:
            emb = emb.clone()
            c_start = self.seq_pos
            c_end = c_start + T
            for (off, ilen), v_emb in vision_embeds_by_span.items():
                ov_s = max(off, c_start)
                ov_e = min(off + ilen, c_end)
                if ov_s < ov_e:
                    if v_emb.shape[0] == ilen:
                        emb[ov_s - c_start : ov_e - c_start] = v_emb[ov_s - off : ov_e - off].to(dtype=emb.dtype)
                    else:
                        pad_pos = span_pad_positions[(off, ilen)]
                        lo = int(torch.searchsorted(pad_pos, c_start, side="left").item())
                        hi = int(torch.searchsorted(pad_pos, c_end, side="left").item())
                        if lo < hi:
                            emb[pad_pos[lo:hi] - c_start] = v_emb[lo:hi].to(dtype=emb.dtype)
        if self.use_paged_attention:
            # Fixed prefill buckets (multiples of kv_block_size=64; warmed up before Trace-AB
            # capture -> zero post-trace DRAM cache allocations and zero serving-time JIT).
            # Flexible runtime chunk_start_idx_tensor uses q/k_chunk=128, so chunk_start > 0
            # requires pad_T >= 128.
            buckets = (128, 256, 512, 1024, 1280, 1536, 1792, 2048) if self.seq_pos > 0 else (64, 128, 256, 512, 1024, 1280, 1536, 1792, 2048)
            pad_T = 2048
            for _b in buckets:
                if T <= _b:
                    pad_T = _b
                    break
            if T > pad_T:
                pad_T = ((T + self.kv_block_size - 1) // self.kv_block_size) * self.kv_block_size
        else:
            pad_T = ((T + 31) // 32) * 32
        if pad_T > T:
            emb = torch.cat([emb, torch.zeros((pad_T - T, self.args.dim), dtype=emb.dtype)], dim=0)
        hyper_cpu = emb.unsqueeze(0).unsqueeze(0).expand(1, self.args.hc_count, pad_T, self.args.dim).contiguous()
        hyper_x = ttnn.from_torch(
            hyper_cpu,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # RoPE cos/sin for positions [seq_pos .. seq_pos + pad_T) (M-RoPE when staged or rope_delta != 0)
        if getattr(self.rope, "_req_cos", None) is not None:
            cos_slice, sin_slice = self.rope.prefill_cos_sin_torch(self.seq_pos, pad_T)
        elif int(getattr(self.rope, "rope_delta", 0)) != 0:
            rdelta = int(self.rope.rope_delta)
            max_rope = int(self.rope.cos_cpu.shape[0])
            r0 = max(0, self.seq_pos + rdelta)
            r1 = min(r0 + pad_T, max_rope)
            cos_slice = self.rope.cos_cpu[r0:r1]
            sin_slice = self.rope.sin_cpu[r0:r1]
        else:
            max_rope = int(self.rope.cos_cpu.shape[0])
            end_pos = min(self.seq_pos + pad_T, max_rope)
            cos_slice = self.rope.cos_cpu[self.seq_pos : end_pos]
            sin_slice = self.rope.sin_cpu[self.seq_pos : end_pos]
        if cos_slice.shape[0] < pad_T:
            pad_r = pad_T - cos_slice.shape[0]
            cos_slice = torch.cat([cos_slice, torch.ones((pad_r, cos_slice.shape[1]), dtype=cos_slice.dtype)], dim=0)
            sin_slice = torch.cat([sin_slice, torch.zeros((pad_r, sin_slice.shape[1]), dtype=sin_slice.dtype)], dim=0)
        cos_t = cos_slice.unsqueeze(0).to(torch.bfloat16).contiguous()
        sin_t = sin_slice.unsqueeze(0).to(torch.bfloat16).contiguous()
        cos_tt = ttnn.from_torch(cos_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        sin_tt = ttnn.from_torch(sin_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)

        if self.use_paged_attention:
            chunk_start = self.seq_pos
            blk_off = chunk_start // self.kv_block_size
            n_valid_blocks = (T + self.kv_block_size - 1) // self.kv_block_size
            shifted = torch.zeros_like(self._page_table_cpu)
            rem = min(n_valid_blocks, max(0, self._page_table_width - blk_off))
            if rem > 0:
                shifted[:, :rem] = self._page_table_cpu[:, blk_off : blk_off + rem]
            if os.environ.get("QWEN4_ASSERT_BLOCK_OWNERSHIP", "0") == "1":
                assert int(shifted[:, n_valid_blocks:].abs().sum().item()) == 0, (
                    f"QWEN4_ASSERT_BLOCK_OWNERSHIP failed: non-zero padding blocks in chunk_pt "
                    f"(T={T}, pad_T={pad_T}, n_valid_blocks={n_valid_blocks})"
                )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(shifted.contiguous(), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
                self._chunk_page_table,
            )
            chunk_pt = self._chunk_page_table
            # Use runtime chunk_start_idx_tensor for pad_T >= 128 so ONE compiled SDPA program
            # serves all chunk_start values (0, 2048, 4096, ...) with zero recompiles AND avoids
            # the scalar-offset double-add bug (99285ecac8).
            if pad_T >= 128:
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(torch.tensor([chunk_start], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
                    self._chunk_start_idx_tt,
                )
                chunk_start_tt = self._chunk_start_idx_tt
                chunk_start_arg = None
            else:
                chunk_start_tt = None
                chunk_start_arg = chunk_start
        else:
            chunk_pt = None
            chunk_start_arg = None
            chunk_start_tt = None

        qsa_pctx = None
        if self._qsa_write_index and self.use_paged_attention:
            self._ensure_cos_sin_dev()
            # Index keys use the same RoPE rows as this chunk's attention; K/V and index addresses keep cache positions.
            qsa_cos, qsa_sin, rope_row0 = self._cos_dev, self._sin_dev, int(self.seq_pos)
            if getattr(self.rope, "_req_cos", None) is not None:
                qsa_cos, qsa_sin = (
                    ttnn.from_torch(t[0], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    for t in (cos_t, sin_t)
                )
                rope_row0 = 0
            elif int(getattr(self.rope, "rope_delta", 0)) != 0:
                rope_row0 = max(0, self.seq_pos + int(self.rope.rope_delta))
            qsa_pctx = (qsa_cos, qsa_sin, self._page_table, int(self.seq_pos), int(T), 0, self._qsa_scratch, rope_row0)

        qsa_sparse = qsa_pctx is not None and self._chunk_is_sparse(self.seq_pos, self.seq_pos + T)

        premixed = None
        fuse_layers = hc_stream_enabled()
        for idx, layer in enumerate(self.layers):
            # The PLE layer changes the residual before its attention mix, so nothing is fused across that boundary.
            nxt = self.layers[idx + 1] if fuse_layers and idx + 1 < len(self.layers) else None
            next_attn_hc = nxt.attn_hc if nxt is not None and nxt.ple is None else None
            out = layer.forward(
                hyper_x,
                cos=cos_tt,
                sin=sin_tt,
                mode="prefill",
                valid_len=T,
                ple_embeddings_cpu=ple_embeddings_cpu if layer.ple is not None else None,
                page_table=self._page_table if self.use_paged_attention else None,
                chunk_page_table=chunk_pt,
                chunk_start_idx=chunk_start_arg,
                chunk_start_idx_tensor=chunk_start_tt,
                qsa_prefill_ctx=qsa_pctx,
                premixed=premixed,
                next_attn_hc=next_attn_hc,
                qsa_prefill_sparse=qsa_sparse,
            )
            hyper_x, premixed = out if next_attn_hc is not None else (out, None)
            if diag_norms is not None:
                last_v = ttnn.to_torch(hyper_x)[0, :, T - 1, :].float()
                diag_norms.append(float(last_v.norm()))

        logits = None
        if is_last:
            # Slice the last valid token [T - 1] across all 4 streams -> [1, 4, 1, 2048]
            last_hyper = row_window(hyper_x, T - 1, 1, ttnn.DRAM_MEMORY_CONFIG)
            h_last, _ = self.final_mixer.mix(last_hyper)
            ttnn.deallocate(last_hyper)

            logits = self._compute_logits_cpu(h_last)
            ttnn.deallocate(h_last)

        self._last_prefill_draft = None
        if mtp is not None:
            next_tok = int(logits.argmax()) if is_last else (int(next_tok_for_mtp) if next_tok_for_mtp is not None else 0)
            if vision_embeds_by_span or next_embed_for_mtp is not None:
                if (not is_last) and next_embed_for_mtp is not None:
                    last_emb = next_embed_for_mtp.to(dtype=emb.dtype).reshape(1, self.args.dim)
                else:
                    last_emb = self.embed_weight_cpu[next_tok : next_tok + 1]
                mtp_emb = torch.cat([emb[1:T], last_emb], dim=0)
            else:
                mtp_ids = torch.cat([input_ids[0, 1:].to(torch.long), torch.tensor([next_tok], dtype=torch.long)], dim=0)
                mtp_emb = self.embed_weight_cpu[mtp_ids]  # [T, 2048]
            if pad_T > T:
                mtp_emb = torch.cat([mtp_emb, torch.zeros((pad_T - T, self.args.dim), dtype=mtp_emb.dtype)], dim=0)
            mtp_emb_tt = ttnn.from_torch(
                mtp_emb.reshape(1, 1, pad_T, self.args.dim).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            mtp_h = mtp.forward_hidden(
                mtp_emb_tt,
                hyper_x,
                cos=cos_tt,
                sin=sin_tt,
                mode="prefill",
                valid_len=T,
                page_table=self._page_table if self.use_paged_attention else None,
                chunk_page_table=chunk_pt,
                chunk_start_idx=chunk_start_arg,
                chunk_start_idx_tensor=chunk_start_tt,
                qsa_prefill_ctx=qsa_pctx,
                qsa_prefill_sparse=qsa_sparse,
            )
            ttnn.deallocate(mtp_emb_tt)
            if is_last:
                last_mtp_h = row_window(mtp_h, T - 1, 1, ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(mtp_h)
                draft_logits_tt = self.lm_head.forward_draft_logits_device(last_mtp_h, num_chunks=3)
                draft_logits_cpu = ttnn.to_torch(draft_logits_tt)[0, 0, 0, :].contiguous()
                ttnn.deallocate(draft_logits_tt)
                self._last_prefill_draft_logits = draft_logits_cpu
                self._last_prefill_draft = int(draft_logits_cpu.argmax().item())
                ttnn.deallocate(last_mtp_h)
            else:
                ttnn.deallocate(mtp_h)

        ttnn.deallocate(hyper_x)
        ttnn.deallocate(cos_tt)
        ttnn.deallocate(sin_tt)

        # Trim non-paged FullAttention KV caches to valid_len T if padded
        if not self.use_paged_attention and pad_T > T:
            for layer in self.layers:
                if layer.is_full_attention and getattr(layer.attention, "past_key", None) is not None:
                    k = layer.attention.past_key
                    v = layer.attention.past_value
                    if int(k.shape[2]) == self.seq_pos + pad_T:
                        k_trim = ttnn.slice(k, [0, 0, 0, 0], [int(k.shape[0]), int(k.shape[1]), self.seq_pos + T, int(k.shape[3])])
                        v_trim = ttnn.slice(v, [0, 0, 0, 0], [int(v.shape[0]), int(v.shape[1]), self.seq_pos + T, int(v.shape[3])])
                        ttnn.deallocate(k)
                        ttnn.deallocate(v)
                        layer.attention.past_key = k_trim
                        layer.attention.past_value = v_trim

        self.seq_pos += T
        if self._qsa_write_index:
            self._qsa_index_upto = self.seq_pos
        return logits

    # Hyper-connection streams of a decode step: a [1, 4, rows, 2048] tensor, or with QWEN4_HC_DECODE_FUSED=1 an HCStream.
    def _streams_from_embedding(self, emb):
        if self._hc_decode is not None:
            return self._hc_decode.load(emb)
        return ttnn.concat([emb] * self.args.hc_count, dim=1, memory_config=ttnn.L1_MEMORY_CONFIG)

    def _streams_from_tiles(self, hx):
        if self._hc_decode is None:
            return hx
        stream = self._hc_decode.load(hx)
        ttnn.deallocate(hx)
        return stream

    @staticmethod
    def _stream_tiles(hx):
        return hx.tiles() if isinstance(hx, hc_decode_fused.HCStream) else hx

    def _after_last_layer(self):
        """The site fused with the last combine: the final mixer for a stream; tensors run it on its own."""
        return self.final_mixer if self._hc_decode is not None else None

    def _final_mix(self, hx, hn):
        return hn[0] if self._hc_decode is not None else self.final_mixer.mix(hx)[0]

    def _init_trace_buffers(self):
        if getattr(self, "_embed_dev", None) is None:
            self._init_v2_buffers()
        L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
        self._dec_tok1 = ttnn.from_torch(
            torch.zeros(1, 1, dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._dec_pos1 = ttnn.from_torch(
            torch.zeros(1, 1, dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._dec_rope_pos1 = ttnn.from_torch(
            torch.zeros(1, 1, dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._dec_ple_emb1 = ttnn.from_torch(
            torch.zeros(1, 1, 1, self.args.dim, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._dec_zero_i32 = ttnn.from_torch(
            torch.zeros(1, 1, dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._dec_tok_out = ttnn.from_torch(
            torch.zeros(1, 1, 1, dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._dec_hyper_in = True  # sentinel: unified M=1 trace buffers initialized
        ttnn.synchronize_device(self.device)

    def _stage_decode_inputs(self, token_id: int, ple_embeddings_cpu: torch.Tensor | None = None):
        tok_h = ttnn.from_torch(
            torch.tensor([[int(token_id)]], dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        ttnn.copy_host_to_device_tensor(tok_h, self._dec_tok1)
        pos_h = ttnn.from_torch(
            torch.tensor([[int(self.seq_pos)]], dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        ttnn.copy_host_to_device_tensor(pos_h, self._dec_pos1)
        rpos_h = ttnn.from_torch(
            torch.tensor([[max(0, int(self.seq_pos) + int(getattr(self.rope, "rope_delta", 0)))]], dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        ttnn.copy_host_to_device_tensor(rpos_h, self._dec_rope_pos1)
        if ple_embeddings_cpu is not None:
            pe_h = ttnn.from_torch(
                ple_embeddings_cpu.reshape(1, 1, 1, self.args.dim).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            )
            ttnn.copy_host_to_device_tensor(pe_h, self._dec_ple_emb1)

    def _run_unified_m1_body(self, on_device_argmax: bool = False):
        print(
            f"[VERIFY_OP] _run_unified_m1_body executed (on_device_argmax={on_device_argmax}, "
            f"on_device_ple=True, fused_hc=True)",
            flush=True,
        )
        L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
        emb_3d = ttnn.embedding(self._dec_tok1, self._embed_dev, layout=ttnn.TILE_LAYOUT, memory_config=L1)
        emb_4d = ttnn.reshape(emb_3d, [1, 1, 1, self.args.dim])
        hx = self._streams_from_embedding(emb_4d)
        ttnn.deallocate(emb_4d)

        pos_u32 = ttnn.typecast(self._dec_rope_pos1, ttnn.uint32)
        cos1 = ttnn.embedding(pos_u32, self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
        sin1 = ttnn.embedding(pos_u32, self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
        ttnn.deallocate(pos_u32)
        pos_1d = ttnn.reshape(self._dec_pos1, [1])

        # Layer 0 (no next_attn_hc fusion across L0->L1 because PLE runs between L0 and L1)
        hx, _ = self.layers[0].decode_one_fused(
            hx, cos1, sin1, pos_1d, self._page_table, hn_in=None, next_attn_hc=None,
        )
        # On-device PLE + ring shift (zero host sync!)
        if self.layers[1].ple is not None:
            hx = self._stream_tiles(hx)
            hx_ple = self.layers[1].ple.forward_traced_v1_ondevice(hx, self._dec_ple_emb1, self._dec_zero_i32)
            ttnn.deallocate(hx)
            hx = self._streams_from_tiles(hx_ple)

        # Layers 1..39 with fused combine_and_rmsnorm -> mix_from_hn across layer boundaries
        qsa_dctx = None
        if self._qsa_active():
            use_sp, max_vg = self._qsa_depth_bucket(self.seq_pos)
            qsa_dctx = (self._cos_dev, self._sin_dev, self._page_table, self._dec_pos1, self._dec_rope_pos1, self._qsa_scratch, 1, use_sp, max_vg, None)
        hn_next = None
        n_layers = len(self.layers)
        for idx in range(1, n_layers):
            next_hc = self.layers[idx + 1].attn_hc if idx + 1 < n_layers else self._after_last_layer()
            hx, hn_next = self.layers[idx].decode_one_fused(
                hx, cos1, sin1, pos_1d, self._page_table, hn_in=hn_next, next_attn_hc=next_hc,
                qsa_decode_ctx=qsa_dctx,
            )
        ttnn.deallocate(cos1); ttnn.deallocate(sin1)

        h_last = self._final_mix(hx, hn_next)
        hc_decode_fused.free(hx)
        if on_device_argmax:
            tok_dev = self.lm_head.forward_argmax_device(h_last)
            ttnn.deallocate(h_last)
            ttnn.copy(tok_dev, self._dec_tok_out)
            ttnn.deallocate(tok_dev)
            return None, None
        chunks = self.lm_head.forward_chunks_device(h_last)
        # Convert 1-row logits to ROW_MAJOR inside trace so PCIe transfers 0.5 MB instead of 15.9 MB!
        rm_chunks = []
        for ch in chunks:
            rm_ch = ttnn.to_layout(ch, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(ch)
            rm_chunks.append(rm_ch)
        h_last_rm = ttnn.to_layout(h_last, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        ttnn.deallocate(h_last)
        return h_last_rm, rm_chunks

    def decode_step(
        self,
        token_id: int,
        ple_embeddings_cpu: torch.Tensor | None = None,
        use_trace: bool = False,
        return_token_only: bool = False,
        return_topk: int = 0,
    ):
        """Decode one token -> returns logits [vocab_size] FP32 (or int token_id if return_token_only,
        or compact top-K payload dict if return_topk > 0)."""
        tok_t = torch.tensor([[token_id]], dtype=torch.long)
        if ple_embeddings_cpu is None and self.ple_table is not None:
            ple_embeddings_cpu = self.ple_table.lookup(tok_t, slot=0, update_cache=True)

        if use_trace and self.use_paged_attention and len(self.layers) >= 2:
            if self._dec_hyper_in is None:
                self._init_trace_buffers()
            self._stage_decode_inputs(token_id, ple_embeddings_cpu)

            warmed = getattr(self, "_trace_warmed_modes", None)
            if warmed is None:
                warmed = set()
                self._trace_warmed_modes = warmed

            qsa_key = self._qsa_trace_key(self.seq_pos)
            warm_key = (return_token_only, qsa_key)
            if warm_key not in warmed:
                # First call for this mode: run unified body eagerly once to populate
                # the program cache before trace capture (executes real token, no extra state mutation).
                self._release_before_new_sparse_size(qsa_key)
                h_last_w, chunks_w = self._run_unified_m1_body(on_device_argmax=return_token_only)
                ttnn.synchronize_device(self.device)
                warmed.add(warm_key)
                if return_token_only:
                    tok_out = int(ttnn.to_torch(self._dec_tok_out).reshape(-1)[0].item())
                    self.seq_pos += 1
                    return tok_out
                if return_topk > 0:
                    payload = self.lm_head.rescore_topk_from_device_chunks(
                        chunks_w, h_last_w, top_k=return_topk, rescore=True, deallocate_chunks=True
                    )
                    ttnn.deallocate(h_last_w)
                    self.seq_pos += 1
                    return payload
                logits = self.lm_head.rescore_from_device_chunks(
                    chunks_w, h_last_w, rescore=True, deallocate_chunks=True
                )
                ttnn.deallocate(h_last_w)
                self.seq_pos += 1
                return logits

            if not self._trace_captured or self._trace_on_device_argmax != return_token_only or self._trace_qsa_key != qsa_key:
                if getattr(self, "_batched_traces", None):
                    self.release_traces()
                if self._trace_captured and self._trace_b_id is not None:
                    ttnn.release_trace(self.device, self._trace_b_id)
                    self._trace_b_id = None
                    self._trace_captured = False
                self._trace_on_device_argmax = return_token_only
                self._trace_qsa_key = qsa_key
                self._trace_b_id = ttnn.begin_trace_capture(self.device, cq_id=0)
                self._dec_h_last, self._dec_logit_chunks = self._run_unified_m1_body(on_device_argmax=return_token_only)
                ttnn.end_trace_capture(self.device, self._trace_b_id, cq_id=0)
                ttnn.execute_trace(self.device, self._trace_b_id, cq_id=0, blocking=False)
                self._trace_captured = True
                print(
                    f"[VERIFY_OP] Plain M=1 unified trace captured (on-device PLE + fused HC combine_and_rmsnorm, return_token_only={return_token_only})",
                    flush=True,
                )
            else:
                ttnn.execute_trace(self.device, self._trace_b_id, cq_id=0, blocking=False)

            if self._trace_on_device_argmax:
                tok_out = int(ttnn.to_torch(self._dec_tok_out).reshape(-1)[0].item())
                self.seq_pos += 1
                return tok_out

            if return_topk > 0:
                payload = self.lm_head.rescore_topk_from_device_chunks(
                    self._dec_logit_chunks, self._dec_h_last, top_k=return_topk, rescore=True, deallocate_chunks=False
                )
                self.seq_pos += 1
                return payload

            logits = self.lm_head.rescore_from_device_chunks(
                self._dec_logit_chunks, self._dec_h_last, rescore=True, deallocate_chunks=False
            )
            self.seq_pos += 1
            return logits

        # Eager decode path
        emb = self.embed_weight_cpu[token_id : token_id + 1]  # [1, 2048]
        hyper_cpu = emb.unsqueeze(0).unsqueeze(0).expand(1, self.args.hc_count, 1, self.args.dim).contiguous()
        hyper_x = ttnn.from_torch(
            hyper_cpu,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        hyper_x = self._streams_from_tiles(hyper_x)

        rpos_e = max(0, int(self.seq_pos) + int(getattr(self.rope, "rope_delta", 0)))
        cos_t = self.rope.cos_cpu[rpos_e : rpos_e + 1].unsqueeze(0).to(torch.bfloat16).contiguous()
        sin_t = self.rope.sin_cpu[rpos_e : rpos_e + 1].unsqueeze(0).to(torch.bfloat16).contiguous()
        cos_tt = ttnn.from_torch(cos_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        sin_tt = ttnn.from_torch(sin_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        pos_tt = (
            ttnn.from_torch(torch.tensor([self.seq_pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
            if self.use_paged_attention
            else None
        )

        for layer in self.layers:
            hyper_x = layer.forward(
                hyper_x,
                cos=cos_tt,
                sin=sin_tt,
                mode="decode",
                valid_len=1,
                ple_embeddings_cpu=ple_embeddings_cpu if layer.ple is not None else None,
                position_tensor=pos_tt,
                page_table=self._page_table if self.use_paged_attention else None,
            )

        ttnn.deallocate(cos_tt)
        ttnn.deallocate(sin_tt)
        if pos_tt is not None:
            ttnn.deallocate(pos_tt)

        h_last, _ = self.final_mixer.mix(hyper_x)
        hc_decode_fused.free(hyper_x)

        logits = self._compute_logits_cpu(h_last)
        ttnn.deallocate(h_last)

        self.seq_pos += 1
        return logits

    def _init_v2_buffers(self):
        L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
        # Device-resident embedding & RoPE tables for 100% single-trace verify_two + MTP-1 cycle!
        self._embed_dev = ttnn.from_torch(
            self.embed_weight_cpu,
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._ensure_cos_sin_dev()
        self._v2_tokens = ttnn.from_torch(
            torch.zeros((1, 2), dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._v2_pos2 = ttnn.from_torch(
            torch.zeros((1, 2), dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._v2_rope_pos2 = ttnn.from_torch(
            torch.zeros((1, 2), dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._v2_out4 = ttnn.from_torch(
            torch.zeros((1, 4), dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._v2_ple_emb = ttnn.from_torch(
            torch.zeros(1, 1, 2, self.args.ple_embed_dim, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=L1,
        )
        self._v2_ple_hist = ttnn.from_torch(
            torch.zeros(1, self.args.hc_count, 2, self.args.dim, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._v2_ple_conv_x = ttnn.from_torch(
            torch.zeros(1, self.args.hc_count, 2, self.args.dim, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM,
        )
        num_blocks = int(getattr(self, "_page_table_width", max(1, (self.args.max_seq_len + self.kv_block_size - 1) // self.kv_block_size)))
        pt2 = torch.arange(num_blocks, dtype=torch.int32).unsqueeze(0).repeat(2, 1).contiguous()
        self._v2_page_table = ttnn.from_torch(
            pt2, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._v2_hyper_in = self._v2_tokens  # sentinel for init check
        ttnn.synchronize_device(self.device)

    def _stage_v2_inputs(self, cur_tok: int, draft_tok: int, ple_emb2: torch.Tensor | None):
        pos = self.seq_pos
        rdelta = int(getattr(self.rope, "rope_delta", 0))
        rpos = max(0, pos + rdelta)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.tensor([[cur_tok, draft_tok]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v2_tokens,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.tensor([[pos, pos + 1]], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v2_pos2,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.tensor([[rpos, rpos + 1]], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v2_rope_pos2,
        )
        if self.layers[1].ple is not None and ple_emb2 is not None:
            pe = ple_emb2.reshape(1, 1, 2, self.args.ple_embed_dim).to(torch.bfloat16).contiguous()
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pe, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                self._v2_ple_emb,
            )

    def _commit_gdn_v2(self, accepted_i32, layer_cand_pairs, skip_dealloc_first: bool = False):
        from models.demos.blackhole.qwen36.tt.gdn.fused_commit_all import FusedCommitAll

        entries = []
        for layer, cand in layer_cand_pairs:
            if layer.is_full_attention:
                continue
            (s1, s2), (c1, c2) = cand
            entries.append((s1, s2, c1, c2, layer.attention.recurrent_state, layer.attention.fused_conv_state))
        if not entries:
            return
        if self._fused_commit_all is None:
            self._fused_commit_all = FusedCommitAll()
        self._fused_commit_all(accepted_i32, entries)
        start_idx = 1 if skip_dealloc_first else 0
        for s1, s2, *_ in entries[start_idx:]:
            ttnn.deallocate(s1)
            ttnn.deallocate(s2)

    def verify_two_step(
        self,
        cur_tok: int,
        draft_tok: int,
        mtp,
        use_trace: bool = True,
    ) -> tuple[int, int, int, int]:
        """Run M=2 speculative verification + transactional GDN/PLE commit + MTP-1 next draft.

        Returns (t0, t1, accepted, next_draft).
        """
        if self._v2_hyper_in is None:
            self._init_v2_buffers()

        # Look up PLE embeddings for [cur_tok, draft_tok] WITHOUT mutating HostNGramTable context yet
        ple_emb2 = None
        if self.ple_table is not None:
            ple_emb2 = self.ple_table.lookup(torch.tensor([[cur_tok, draft_tok]], dtype=torch.long), slot=0, update_cache=False)

        self._stage_v2_inputs(cur_tok, draft_tok, ple_emb2)

        def _run_mega_cycle():
            L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
            # 1. On-device embedding & RoPE lookup (zero CPU tilization!)
            emb2_3d = ttnn.embedding(self._v2_tokens, self._embed_dev, layout=ttnn.TILE_LAYOUT, memory_config=L1)
            emb2 = ttnn.reshape(emb2_3d, [1, 1, 2, self.args.dim])
            hx = self._streams_from_embedding(emb2)
            ttnn.deallocate(emb2)
            pos2_u32 = ttnn.typecast(self._v2_rope_pos2, ttnn.uint32)
            cos2 = ttnn.embedding(pos2_u32, self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            sin2 = ttnn.embedding(pos2_u32, self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(pos2_u32)
            pos2_1d = ttnn.reshape(self._v2_pos2, [2])

            # 2. Target L0 -> 100% on-device PLE -> L1..L39 (with 78x fused hc_combine_rmsnorm!)
            hx, c0 = self.layers[0].verify_two(hx, cos2, sin2, pos2_1d, self._v2_page_table)
            ple_x0, ple_x1 = None, None
            if self.layers[1].ple is not None and ple_emb2 is not None:
                hx = self._stream_tiles(hx)
                hx_ple, ple_x0, ple_x1 = self.layers[1].ple.forward_traced_v2_ondevice(hx, self._v2_ple_emb)
                ttnn.deallocate(hx)
                hx = self._streams_from_tiles(hx_ple)
            cands = [(self.layers[0], c0)]
            qsa_dctx_v2 = None
            if self._qsa_active():
                use_sp, max_vg = self._qsa_depth_bucket(self.seq_pos)
                qsa_dctx_v2 = (self._cos_dev, self._sin_dev, self._v2_page_table, self._v2_pos2, self._v2_rope_pos2, self._qsa_scratch, 2, use_sp, max_vg, None)
            hn_cur = None
            n_layers = len(self.layers)
            for idx in range(1, n_layers):
                nxt_hc = self.layers[idx + 1].attn_hc if (idx + 1) < n_layers else self._after_last_layer()
                hx, ci, hn_cur = self.layers[idx].verify_two(
                    hx, cos2, sin2, pos2_1d, self._v2_page_table, hn_in=hn_cur, next_attn_hc=nxt_hc,
                    qsa_decode_ctx=qsa_dctx_v2,
                )
                cands.append((self.layers[idx], ci))
            ttnn.deallocate(cos2); ttnn.deallocate(sin2)

            # 3. Final mixer (exact FP32-acc matmul for zero KL delta!) + full 248K LM head + TileArgmax + FusedCommitAll
            h_last = self._final_mix(hx, hn_cur)
            hx = self._stream_tiles(hx)
            targets_u32 = self.lm_head.forward_argmax_device(h_last)  # [1, 1, 2] uint32
            ttnn.deallocate(h_last)
            targets_i32 = ttnn.reshape(ttnn.typecast(targets_u32, ttnn.int32), [1, 2])
            ttnn.deallocate(targets_u32)
            t0_1 = ttnn.slice(targets_i32, [0, 0], [1, 1])
            draft_u32_1 = ttnn.slice(self._v2_tokens, [0, 1], [1, 2])
            draft_1 = ttnn.typecast(draft_u32_1, ttnn.int32)
            ttnn.deallocate(draft_u32_1)
            accepted = ttnn.eq(t0_1, draft_1)  # [1, 1] int32 0/1
            ttnn.deallocate(draft_1); ttnn.deallocate(t0_1)
            self._commit_gdn_v2(accepted, cands, skip_dealloc_first=False)

            # 4. On-device PLE ring commit (1-op DMA!) + 1-op v2_select_row (replaces 10 glue ops!) + MTP-1 draft
            if ple_x0 is not None:
                self.layers[1].ple.commit_ring_v2_ondevice(accepted, ple_x0, ple_x1)
                ttnn.deallocate(ple_x0); ttnn.deallocate(ple_x1)
            sel_hyper, next_tok_u32, mtp_pos_u32, mtp_pos_1d = v2_select_row(
                hx, accepted, targets_i32, self._v2_pos2
            )
            _unused_hx, mtp_rpos_u32, _unused_p1, _unused_p2 = v2_select_row(
                hx, accepted, self._v2_rope_pos2, self._v2_pos2
            )
            ttnn.deallocate(_unused_hx); ttnn.deallocate(_unused_p1); ttnn.deallocate(_unused_p2)
            ttnn.deallocate(mtp_pos_u32); ttnn.deallocate(hx)

            mtp_emb_3d = ttnn.embedding(next_tok_u32, self._embed_dev, layout=ttnn.TILE_LAYOUT, memory_config=L1)
            mtp_emb = ttnn.reshape(mtp_emb_3d, [1, 1, 1, self.args.dim])
            ttnn.deallocate(next_tok_u32)
            mtp_cos = ttnn.embedding(mtp_rpos_u32, self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            mtp_sin = ttnn.embedding(mtp_rpos_u32, self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)

            qsa_dctx_mtp = None
            if self._qsa_active():
                use_sp_m, max_vg_m = self._qsa_depth_bucket(self.seq_pos)
                mtp_pos_2d = ttnn.reshape(mtp_pos_1d, [1, 1])
                qsa_dctx_mtp = (self._cos_dev, self._sin_dev, self._page_table, mtp_pos_2d, mtp_rpos_u32, self._qsa_scratch, 1, use_sp_m, max_vg_m, None)
            draft_h = mtp.forward_hidden(
                mtp_emb, sel_hyper, mtp_cos, mtp_sin,
                mode="decode", valid_len=1, position_tensor=mtp_pos_1d, page_table=self._page_table,
                qsa_decode_ctx=qsa_dctx_mtp, hc_decode=self._hc_decode,
            )
            ttnn.deallocate(mtp_emb); ttnn.deallocate(sel_hyper); ttnn.deallocate(mtp_pos_1d)
            ttnn.deallocate(mtp_cos); ttnn.deallocate(mtp_sin); ttnn.deallocate(mtp_rpos_u32)

            # Fast 93K-vocab draft LM head (3 chunks instead of 8 -> 2.7x faster!)
            draft_u32 = self.lm_head.forward_argmax_draft_device(draft_h, num_chunks=3)
            ttnn.deallocate(draft_h)
            draft_i32 = ttnn.reshape(ttnn.typecast(draft_u32, ttnn.int32), [1, 1])
            ttnn.deallocate(draft_u32)

            out4 = ttnn.concat([targets_i32, accepted, draft_i32], dim=1)  # [1, 4] int32
            ttnn.copy(out4, self._v2_out4)
            ttnn.deallocate(out4); ttnn.deallocate(targets_i32); ttnn.deallocate(accepted); ttnn.deallocate(draft_i32)

        _prof = os.environ.get("QWEN4_PROFILE_V2") == "1"
        v2_qsa_key = self._qsa_trace_key(self.seq_pos)
        v2_warmed = getattr(self, "_v2_warmed_keys", None)
        if v2_warmed is None:
            v2_warmed = set()
            self._v2_warmed_keys = v2_warmed
        if use_trace and v2_qsa_key not in v2_warmed:
            self._release_before_new_sparse_size(v2_qsa_key)
            _run_mega_cycle()
            ttnn.synchronize_device(self.device)
            v2_warmed.add(v2_qsa_key)
        elif use_trace and (not self._v2_trace_captured or self._v2_trace_qsa_key != v2_qsa_key):
            if self._v2_trace_captured and self._v2_trace_ab_id is not None:
                ttnn.release_trace(self.device, self._v2_trace_ab_id)
                self._v2_trace_ab_id = None
                self._v2_trace_captured = False
            self._v2_trace_qsa_key = v2_qsa_key
            self._v2_trace_ab_id = ttnn.begin_trace_capture(self.device, cq_id=0)
            _run_mega_cycle()
            ttnn.end_trace_capture(self.device, self._v2_trace_ab_id, cq_id=0)
            ttnn.execute_trace(self.device, self._v2_trace_ab_id, cq_id=0, blocking=False)
            self._v2_trace_captured = True
        elif use_trace:
            if _prof:
                _t0 = time.perf_counter()
            ttnn.execute_trace(self.device, self._v2_trace_ab_id, cq_id=0, blocking=False)
        else:
            _run_mega_cycle()

        out4_list = ttnn.to_torch(self._v2_out4).reshape(-1).tolist()
        t0, t1, accepted, next_draft = int(out4_list[0]), int(out4_list[1]), int(out4_list[2]), int(out4_list[3])
        if _prof and use_trace and self._v2_trace_captured and "_t0" in locals():
            print(f"  [prof pos={self.seq_pos} acc={accepted}] mega_trace={(time.perf_counter()-_t0)*1e3:.2f}ms", flush=True)

        # Commit HostNGramTable context for 1 (rejected) or 2 (accepted) tokens (PLE conv ring committed on device!)
        if self.ple_table is not None:
            committed_in = [cur_tok, draft_tok] if accepted else [cur_tok]
            self.ple_table.compute_ngram_ids(torch.tensor([committed_in], dtype=torch.long), slot=0, update_cache=True)

        self.seq_pos += 2 if accepted else 1
        return t0, t1, accepted, next_draft

    def _init_v2s_buffers(self):
        if self._v2_hyper_in is None:
            self._init_v2_buffers()
        DRAM = ttnn.DRAM_MEMORY_CONFIG
        self._v2s_acc_i32 = ttnn.from_torch(
            torch.zeros(1, 1, dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._v2s_next_tok_u32 = ttnn.from_torch(
            torch.zeros(1, 1, dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._v2s_mtp_pos_u32 = ttnn.from_torch(
            torch.zeros(1, 1, dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._v2s_mtp_pos_i32 = ttnn.from_torch(
            torch.zeros(1, dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        draft_v = int(getattr(self.lm_head, "draft_vocab_size", 65536))
        self._v2s_draft_logits = ttnn.from_torch(
            torch.zeros(1, 1, 1, draft_v, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )

    def _commit_gdn_v2_keep_cands(self, accepted_i32, layer_cand_pairs):
        from models.demos.blackhole.qwen36.tt.gdn.fused_commit_all import FusedCommitAll

        entries = []
        for layer, cand in layer_cand_pairs:
            if layer.is_full_attention:
                continue
            (s1, s2), (c1, c2) = cand
            entries.append((s1, s2, c1, c2, layer.attention.recurrent_state, layer.attention.fused_conv_state))
        if not entries:
            return
        if self._fused_commit_all is None:
            self._fused_commit_all = FusedCommitAll()
        self._fused_commit_all(accepted_i32, entries)

    def _init_v2g_buffers(self):
        from .tile_gumbel import PEN_TABLE_COLS, PEN_TABLE_ROWS, PenTableUpdate

        DRAM = ttnn.DRAM_MEMORY_CONFIG
        self._v2g_params_tgt = ttnn.empty(
            [1, 16], dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM
        )
        self._v2g_params_dft = ttnn.empty(
            [1, 16], dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM
        )
        self._v2g_pos_dummy = ttnn.from_torch(
            torch.zeros(1, dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._v2g_pen_table = ttnn.from_torch(
            torch.zeros((PEN_TABLE_ROWS, PEN_TABLE_COLS), dtype=torch.uint16),
            dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._v2g_out4 = ttnn.from_torch(
            torch.zeros(1, 4, dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._pen_upd = PenTableUpdate()
        self._v2g_pen_state = None

    def verify_two_step_gumbel_ondevice(
        self,
        cur_tok: int,
        draft_tok: int,
        mtp,
        spec,
        *,
        prompt_set: set[int] | None = None,
        output_counts: dict[int, int] | None = None,
        req_id: str | None = None,
        use_trace: bool = True,
    ) -> tuple[list[int], int, int, torch.Tensor, torch.Tensor]:
        """Stage 2 single mega-trace sampled MTP-1 using on-device BRISC exact integer Gumbel-max.

        Bit-identical to Stage 1 host `verify_two_step_sampled` (`QWEN4_ONDEVICE_GUMBEL=0`),
        with zero mid-cycle host sync and only a 16-byte `[t0, t1, accepted, next_draft]` readback.
        """
        from .tile_gumbel import build_pen_table_host, pack_gumbel_params

        if self._v2g_params_tgt is None:
            self._init_v2g_buffers()

        pos = int(self.seq_pos)

        # Sync on-device penalty table ONLY on request start / resume / fallback return
        if spec.has_penalties:
            pen_key = (req_id, pos) if req_id is not None else (id(prompt_set), id(output_counts), pos)
            if self._v2g_pen_state != pen_key:
                pen_h = build_pen_table_host(prompt_set, output_counts)
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(pen_h, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT),
                    self._v2g_pen_table,
                )

        ple_emb2 = None
        if self.ple_table is not None:
            ple_emb2 = self.ple_table.lookup(
                torch.tensor([[cur_tok, draft_tok]], dtype=torch.long), slot=0, update_cache=False
            )
        self._stage_v2_inputs(cur_tok, draft_tok, ple_emb2)

        prm_tgt = pack_gumbel_params(spec, pos, use_pos_dev=False, draft_tok=int(draft_tok))
        prm_dft = pack_gumbel_params(spec, 0, use_pos_dev=True)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(prm_tgt, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v2g_params_tgt,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(prm_dft, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v2g_params_dft,
        )

        def _run_gumbel_mega_cycle():
            L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
            emb2_3d = ttnn.embedding(self._v2_tokens, self._embed_dev, layout=ttnn.TILE_LAYOUT, memory_config=L1)
            emb2 = ttnn.reshape(emb2_3d, [1, 1, 2, self.args.dim])
            hx = self._streams_from_embedding(emb2)
            ttnn.deallocate(emb2)
            pos2_u32 = ttnn.typecast(self._v2_rope_pos2, ttnn.uint32)
            cos2 = ttnn.embedding(pos2_u32, self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            sin2 = ttnn.embedding(pos2_u32, self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(pos2_u32)
            pos2_1d = ttnn.reshape(self._v2_pos2, [2])

            hx, c0 = self.layers[0].verify_two(hx, cos2, sin2, pos2_1d, self._v2_page_table)
            ple_x0, ple_x1 = None, None
            if self.layers[1].ple is not None and ple_emb2 is not None:
                hx = self._stream_tiles(hx)
                hx_ple, ple_x0, ple_x1 = self.layers[1].ple.forward_traced_v2_ondevice(hx, self._v2_ple_emb)
                ttnn.deallocate(hx)
                hx = self._streams_from_tiles(hx_ple)
            cands = [(self.layers[0], c0)]
            qsa_dctx_v2 = None
            if self._qsa_active():
                use_sp, max_vg = self._qsa_depth_bucket(self.seq_pos)
                qsa_dctx_v2 = (self._cos_dev, self._sin_dev, self._v2_page_table, self._v2_pos2, self._v2_rope_pos2, self._qsa_scratch, 2, use_sp, max_vg, None)
            hn_cur = None
            n_layers = len(self.layers)
            for idx in range(1, n_layers):
                nxt_hc = self.layers[idx + 1].attn_hc if (idx + 1) < n_layers else self._after_last_layer()
                hx, ci, hn_cur = self.layers[idx].verify_two(
                    hx, cos2, sin2, pos2_1d, self._v2_page_table, hn_in=hn_cur, next_attn_hc=nxt_hc,
                    qsa_decode_ctx=qsa_dctx_v2,
                )
                cands.append((self.layers[idx], ci))
            ttnn.deallocate(cos2)
            ttnn.deallocate(sin2)

            # Final mixer + 248K LM head + on-device exact integer Gumbel-max sampler
            h_last = self._final_mix(hx, hn_cur)
            hx = self._stream_tiles(hx)
            targets_u32 = self.lm_head.forward_gumbel_device(
                h_last, self._v2g_params_tgt, self._v2g_pos_dummy, self._v2g_pen_table
            )
            ttnn.deallocate(h_last)
            targets_i32 = ttnn.reshape(ttnn.typecast(targets_u32, ttnn.int32), [1, 2])
            ttnn.deallocate(targets_u32)

            t0_1 = ttnn.slice(targets_i32, [0, 0], [1, 1])
            draft_u32_1 = ttnn.slice(self._v2_tokens, [0, 1], [1, 2])
            draft_1 = ttnn.typecast(draft_u32_1, ttnn.int32)
            ttnn.deallocate(draft_u32_1)
            accepted = ttnn.eq(t0_1, draft_1)  # [1, 1] int32 0/1
            ttnn.deallocate(draft_1)
            ttnn.deallocate(t0_1)

            self._commit_gdn_v2(accepted, cands, skip_dealloc_first=False)
            if ple_x0 is not None:
                self.layers[1].ple.commit_ring_v2_ondevice(accepted, ple_x0, ple_x1)
                ttnn.deallocate(ple_x0)
                ttnn.deallocate(ple_x1)

            # Update on-device penalty table with committed t0 (and t1 if accepted) before MTP draft!
            self._pen_upd(self._v2g_pen_table, targets_i32, accepted, self._v2g_params_tgt)

            sel_hyper, next_tok_u32, mtp_pos_u32, mtp_pos_1d = v2_select_row(
                hx, accepted, targets_i32, self._v2_pos2
            )
            _unused_hx, mtp_rpos_u32, _unused_p1, _unused_p2 = v2_select_row(
                hx, accepted, self._v2_rope_pos2, self._v2_pos2
            )
            ttnn.deallocate(_unused_hx)
            ttnn.deallocate(_unused_p1)
            ttnn.deallocate(_unused_p2)
            ttnn.deallocate(mtp_pos_u32)
            ttnn.deallocate(hx)

            mtp_emb_3d = ttnn.embedding(next_tok_u32, self._embed_dev, layout=ttnn.TILE_LAYOUT, memory_config=L1)
            mtp_emb = ttnn.reshape(mtp_emb_3d, [1, 1, 1, self.args.dim])
            ttnn.deallocate(next_tok_u32)
            mtp_cos = ttnn.embedding(mtp_rpos_u32, self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            mtp_sin = ttnn.embedding(mtp_rpos_u32, self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)

            qsa_dctx_mtpg = None
            if self._qsa_active():
                use_sp_mg, max_vg_mg = self._qsa_depth_bucket(self.seq_pos)
                mtp_pos_2dg = ttnn.reshape(mtp_pos_1d, [1, 1])
                qsa_dctx_mtpg = (self._cos_dev, self._sin_dev, self._page_table, mtp_pos_2dg, mtp_rpos_u32, self._qsa_scratch, 1, use_sp_mg, max_vg_mg, None)
            draft_h = mtp.forward_hidden(
                mtp_emb, sel_hyper, mtp_cos, mtp_sin,
                mode="decode", valid_len=1, position_tensor=mtp_pos_1d, page_table=self._page_table,
                qsa_decode_ctx=qsa_dctx_mtpg, hc_decode=self._hc_decode,
            )
            ttnn.deallocate(mtp_emb)
            ttnn.deallocate(sel_hyper)
            ttnn.deallocate(mtp_cos)
            ttnn.deallocate(mtp_sin)
            ttnn.deallocate(mtp_rpos_u32)

            # On-device MTP draft Gumbel-max (reads mtp_pos_1d + 1 and updated pen_table!)
            draft_u32 = self.lm_head.forward_gumbel_draft_device(
                draft_h, self._v2g_params_dft, mtp_pos_1d, self._v2g_pen_table, num_chunks=3
            )
            ttnn.deallocate(draft_h)
            ttnn.deallocate(mtp_pos_1d)
            draft_i32 = ttnn.reshape(ttnn.typecast(draft_u32, ttnn.int32), [1, 1])
            ttnn.deallocate(draft_u32)

            out4 = ttnn.concat([targets_i32, accepted, draft_i32], dim=1)  # [1, 4] int32
            ttnn.copy(out4, self._v2g_out4)
            ttnn.deallocate(out4)
            ttnn.deallocate(targets_i32)
            ttnn.deallocate(accepted)
            ttnn.deallocate(draft_i32)

        v2g_qsa_key = self._qsa_trace_key(self.seq_pos)
        v2g_warmed = getattr(self, "_v2g_warmed_keys", None)
        if v2g_warmed is None:
            v2g_warmed = set()
            self._v2g_warmed_keys = v2g_warmed
        if use_trace and v2g_qsa_key not in v2g_warmed:
            self._release_before_new_sparse_size(v2g_qsa_key)
            _run_gumbel_mega_cycle()
            ttnn.synchronize_device(self.device)
            v2g_warmed.add(v2g_qsa_key)
            self._v2g_warmed = True
        elif use_trace and (not self._v2g_trace_captured or self._v2g_trace_qsa_key != v2g_qsa_key):
            if self._v2g_trace_captured and self._v2g_trace_id is not None:
                ttnn.release_trace(self.device, self._v2g_trace_id)
                self._v2g_trace_id = None
                self._v2g_trace_captured = False
            self._v2g_trace_qsa_key = v2g_qsa_key
            self._v2g_trace_id = ttnn.begin_trace_capture(self.device, cq_id=0)
            _run_gumbel_mega_cycle()
            ttnn.end_trace_capture(self.device, self._v2g_trace_id, cq_id=0)
            ttnn.execute_trace(self.device, self._v2g_trace_id, cq_id=0, blocking=False)
            self._v2g_trace_captured = True
        elif use_trace:
            ttnn.execute_trace(self.device, self._v2g_trace_id, cq_id=0, blocking=False)
        else:
            _run_gumbel_mega_cycle()
            v2g_warmed.add(v2g_qsa_key)
            self._v2g_warmed = True

        out4_list = ttnn.to_torch(self._v2g_out4).reshape(-1).tolist()
        t0, t1, accepted, next_draft = int(out4_list[0]), int(out4_list[1]), int(out4_list[2]), int(out4_list[3])
        emitted = [t0, t1] if accepted else [t0]

        if self.ple_table is not None:
            committed_in = [cur_tok, draft_tok] if accepted else [cur_tok]
            self.ple_table.compute_ngram_ids(
                torch.tensor([committed_in], dtype=torch.long), slot=0, update_cache=True
            )

        next_pos = pos + (2 if accepted else 1)
        self.seq_pos = next_pos
        if spec.has_penalties:
            self._v2g_pen_state = (req_id, next_pos) if req_id is not None else (id(prompt_set), id(output_counts), next_pos)

        next_q_ids = torch.tensor([next_draft], dtype=torch.int64)
        next_q_probs = torch.ones(1, dtype=torch.float32)
        return emitted, accepted, next_draft, next_q_ids, next_q_probs

    def verify_two_step_sampled(
        self,
        cur_tok: int,
        draft_tok: int,
        mtp,
        spec,
        q_ids: torch.Tensor,
        q_probs: torch.Tensor,
        *,
        prompt_set: set[int] | None = None,
        output_counts: dict[int, int] | None = None,
        req_id: str | None = None,
        use_trace: bool = True,
    ) -> tuple[list[int], int, int, torch.Tensor, torch.Tensor]:
        """Exact lossless sampled MTP-1 (J2/J3): Trace S1 (M=2 target + logits) -> Host Leviathan
        accept/reject/bonus -> Trace S2 (GDN/PLE commit + MTP-1 draft logits) -> Host draft sample.

        When `QWEN4_GUMBEL_SAMPLING=1` and `QWEN4_ONDEVICE_GUMBEL=1` (and `top_k <= 60`),
        dispatches to `verify_two_step_gumbel_ondevice` (single mega-trace, bit-identical to host).
        """
        from .sampled_mtp import (
            P_ACCEPT,
            P_DRAFT,
            P_RESIDUAL,
            P_SAMPLE,
            build_processed_dist_from_raw,
            gumbel_enabled,
            philox_uniform,
            sample_from_dist,
            sample_gumbel_exact_from_raw,
            speculative_accept_reject,
        )
        from .tile_gumbel import can_run_ondevice_gumbel

        if gumbel_enabled() and can_run_ondevice_gumbel(spec):
            return self.verify_two_step_gumbel_ondevice(
                cur_tok, draft_tok, mtp, spec,
                prompt_set=prompt_set, output_counts=output_counts, req_id=req_id, use_trace=use_trace,
            )
        self._v2g_pen_state = None

        if self._v2s_acc_i32 is None:
            self._init_v2s_buffers()

        ple_emb2 = None
        if self.ple_table is not None:
            ple_emb2 = self.ple_table.lookup(
                torch.tensor([[cur_tok, draft_tok]], dtype=torch.long), slot=0, update_cache=False
            )
        self._stage_v2_inputs(cur_tok, draft_tok, ple_emb2)

        def _run_s1():
            L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
            emb2_3d = ttnn.embedding(self._v2_tokens, self._embed_dev, layout=ttnn.TILE_LAYOUT, memory_config=L1)
            emb2 = ttnn.reshape(emb2_3d, [1, 1, 2, self.args.dim])
            hx = self._streams_from_embedding(emb2)
            ttnn.deallocate(emb2)
            pos2_u32 = ttnn.typecast(self._v2_rope_pos2, ttnn.uint32)
            cos2 = ttnn.embedding(pos2_u32, self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            sin2 = ttnn.embedding(pos2_u32, self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(pos2_u32)
            pos2_1d = ttnn.reshape(self._v2_pos2, [2])

            hx, c0 = self.layers[0].verify_two(hx, cos2, sin2, pos2_1d, self._v2_page_table)
            ple_x0, ple_x1 = None, None
            if self.layers[1].ple is not None and ple_emb2 is not None:
                hx = self._stream_tiles(hx)
                hx_ple, ple_x0, ple_x1 = self.layers[1].ple.forward_traced_v2_ondevice(hx, self._v2_ple_emb)
                ttnn.deallocate(hx)
                hx = self._streams_from_tiles(hx_ple)
            cands = [(self.layers[0], c0)]
            qsa_dctx_v2s = None
            if self._qsa_active():
                use_sp, max_vg = self._qsa_depth_bucket(self.seq_pos)
                qsa_dctx_v2s = (self._cos_dev, self._sin_dev, self._v2_page_table, self._v2_pos2, self._v2_rope_pos2, self._qsa_scratch, 2, use_sp, max_vg, None)
            hn_cur = None
            n_layers = len(self.layers)
            for idx in range(1, n_layers):
                nxt_hc = self.layers[idx + 1].attn_hc if (idx + 1) < n_layers else self._after_last_layer()
                hx, ci, hn_cur = self.layers[idx].verify_two(
                    hx, cos2, sin2, pos2_1d, self._v2_page_table, hn_in=hn_cur, next_attn_hc=nxt_hc,
                    qsa_decode_ctx=qsa_dctx_v2s,
                )
                cands.append((self.layers[idx], ci))
            ttnn.deallocate(cos2)
            ttnn.deallocate(sin2)

            h_last = self._final_mix(hx, hn_cur)
            hx = self._stream_tiles(hx)
            chunks = self.lm_head.forward_chunks_device(h_last)
            ttnn.deallocate(h_last)
            if len(chunks) == 1:
                logits2 = chunks[0]
            else:
                logits2 = ttnn.concat(chunks, dim=-1, memory_config=DRAM)
                for ch in chunks:
                    ttnn.deallocate(ch)
            # Move handoff tensors to DRAM so L1 is completely free for Trace S2
            hx_d = ttnn.to_memory_config(hx, DRAM)
            ttnn.deallocate(hx)
            ple_x0_d = ttnn.to_memory_config(ple_x0, DRAM) if ple_x0 is not None else None
            ple_x1_d = ttnn.to_memory_config(ple_x1, DRAM) if ple_x1 is not None else None
            if ple_x0 is not None:
                ttnn.deallocate(ple_x0)
            if ple_x1 is not None:
                ttnn.deallocate(ple_x1)
            logits2_rm = ttnn.to_layout(logits2, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(logits2)
            return hx_d, ple_x0_d, ple_x1_d, cands, logits2_rm

        def _run_s2(hx_d, ple_x0_d, ple_x1_d, cands):
            L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
            self._commit_gdn_v2_keep_cands(self._v2s_acc_i32, cands)
            if ple_x0_d is not None:
                self.layers[1].ple.commit_ring_v2_ondevice(self._v2s_acc_i32, ple_x0_d, ple_x1_d)
            row0 = ttnn.slice(hx_d, [0, 0, 0, 0], [1, self.args.hc_count, 1, self.args.dim], memory_config=L1)
            row1 = ttnn.slice(hx_d, [0, 0, 1, 0], [1, self.args.hc_count, 2, self.args.dim], memory_config=L1)
            acc_bf16 = ttnn.to_layout(
                ttnn.typecast(ttnn.reshape(self._v2s_acc_i32, [1, 1, 1, 1]), ttnn.bfloat16), ttnn.TILE_LAYOUT
            )
            sel_hyper = ttnn.where(acc_bf16, row1, row0, memory_config=L1)
            ttnn.deallocate(row0)
            ttnn.deallocate(row1)
            ttnn.deallocate(acc_bf16)

            mtp_emb_3d = ttnn.embedding(self._v2s_next_tok_u32, self._embed_dev, layout=ttnn.TILE_LAYOUT, memory_config=L1)
            mtp_emb = ttnn.reshape(mtp_emb_3d, [1, 1, 1, self.args.dim])
            mtp_cos = ttnn.embedding(self._v2s_mtp_pos_u32, self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            mtp_sin = ttnn.embedding(self._v2s_mtp_pos_u32, self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)

            qsa_dctx_mtps = None
            if self._qsa_active():
                use_sp_ms, max_vg_ms = self._qsa_depth_bucket(self.seq_pos)
                mtp_pos_2ds = ttnn.reshape(self._v2s_mtp_pos_i32, [1, 1])
                qsa_dctx_mtps = (self._cos_dev, self._sin_dev, self._page_table, mtp_pos_2ds, self._v2s_mtp_pos_u32, self._qsa_scratch, 1, use_sp_ms, max_vg_ms, None)
            draft_h = mtp.forward_hidden(
                mtp_emb, sel_hyper, mtp_cos, mtp_sin,
                mode="decode", valid_len=1, position_tensor=self._v2s_mtp_pos_i32, page_table=self._page_table,
                qsa_decode_ctx=qsa_dctx_mtps, hc_decode=self._hc_decode,
            )
            ttnn.deallocate(mtp_emb)
            ttnn.deallocate(sel_hyper)
            ttnn.deallocate(mtp_cos)
            ttnn.deallocate(mtp_sin)

            draft_logits = self.lm_head.forward_draft_logits_device(draft_h, num_chunks=3)
            ttnn.deallocate(draft_h)
            draft_logits_rm = ttnn.to_layout(draft_logits, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(draft_logits)
            ttnn.copy(draft_logits_rm, self._v2s_draft_logits)
            ttnn.deallocate(draft_logits_rm)

        # Execute Trace S1 (eager warmup on first unseen QSA depth bucket so JIT never runs inside trace capture)
        v2s_qsa_key = self._qsa_trace_key(self.seq_pos)
        v2s_warmed = getattr(self, "_v2s_warmed_keys", None)
        if v2s_warmed is None:
            v2s_warmed = set()
            self._v2s_warmed_keys = v2s_warmed
        v2s_eager_warm = bool(use_trace and v2s_qsa_key not in v2s_warmed)
        if v2s_eager_warm:
            self._release_before_new_sparse_size(v2s_qsa_key)
        if use_trace and self._v2s_trace_captured and self._v2s_trace_qsa_key != v2s_qsa_key:
            if self._v2s_trace_s1_id is not None:
                ttnn.release_trace(self.device, self._v2s_trace_s1_id)
                self._v2s_trace_s1_id = None
            if self._v2s_trace_s2_id is not None:
                ttnn.release_trace(self.device, self._v2s_trace_s2_id)
                self._v2s_trace_s2_id = None
            self._v2s_trace_captured = False
        _s2_use_trace = use_trace and not v2s_eager_warm
        if _s2_use_trace and not self._v2s_trace_captured:
            self._v2s_trace_qsa_key = v2s_qsa_key
            self._v2s_trace_s1_id = ttnn.begin_trace_capture(self.device, cq_id=0)
            self._v2s_s1_out = _run_s1()
            ttnn.end_trace_capture(self.device, self._v2s_trace_s1_id, cq_id=0)
            ttnn.execute_trace(self.device, self._v2s_trace_s1_id, cq_id=0, blocking=False)
        elif _s2_use_trace:
            ttnn.execute_trace(self.device, self._v2s_trace_s1_id, cq_id=0, blocking=False)
        else:
            self._v2s_s1_out = _run_s1()

        hx_d, ple_x0_d, ple_x1_d, cands, logits2_d = self._v2s_s1_out
        logits2_cpu = ttnn.to_torch(logits2_d)[0, 0, :, : self.args.vocab_size]  # [2, V] BF16

        # Host exact speculative sampling (Gumbel-max coupling or legacy Leviathan)
        pos = int(self.seq_pos)
        _use_gumbel = gumbel_enabled()
        if _use_gumbel:
            t0, _ = sample_gumbel_exact_from_raw(
                logits2_cpu[0], spec, pos, prompt_set=prompt_set, output_counts=output_counts, k_cand=64
            )
            acc_bool = (int(draft_tok) == int(t0))
        else:
            p0_ids, p0_probs, _ = build_processed_dist_from_raw(
                logits2_cpu[0], spec, prompt_set=prompt_set, output_counts=output_counts, k_cand=256
            )
            u_acc = philox_uniform(spec.seed, pos, P_ACCEPT)
            u_res = philox_uniform(spec.seed, pos, P_RESIDUAL)
            acc_bool, t0 = speculative_accept_reject(
                int(draft_tok), p0_ids, p0_probs, q_ids, q_probs, u_acc, u_res
            )

        out_counts_next = dict(output_counts) if (output_counts and spec.has_penalties) else ({} if spec.has_penalties else None)
        if out_counts_next is not None:
            out_counts_next[t0] = out_counts_next.get(t0, 0) + 1

        if acc_bool:
            if _use_gumbel:
                t1, _ = sample_gumbel_exact_from_raw(
                    logits2_cpu[1], spec, pos + 1, prompt_set=prompt_set, output_counts=out_counts_next, k_cand=64
                )
            else:
                p1_ids, p1_probs, _ = build_processed_dist_from_raw(
                    logits2_cpu[1], spec, prompt_set=prompt_set, output_counts=out_counts_next, k_cand=256
                )
                u_bonus = philox_uniform(spec.seed, pos + 1, P_SAMPLE)
                t1 = sample_from_dist(p1_ids, p1_probs, u_bonus)
            emitted = [t0, t1]
            accepted = 1
            next_tok = t1
            mtp_pos = pos + 1
            if out_counts_next is not None:
                out_counts_next[t1] = out_counts_next.get(t1, 0) + 1
        else:
            emitted = [t0]
            accepted = 0
            next_tok = t0
            mtp_pos = pos

        # Stage 3 tiny scalars for Trace S2
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.tensor([[accepted]], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v2s_acc_i32,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.tensor([[next_tok]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v2s_next_tok_u32,
        )
        mtp_rpos = max(0, mtp_pos + int(getattr(self.rope, "rope_delta", 0)))
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.tensor([[mtp_rpos]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v2s_mtp_pos_u32,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.tensor([mtp_pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v2s_mtp_pos_i32,
        )

        # Execute Trace S2 (or capture on first traced call)
        if _s2_use_trace and not self._v2s_trace_captured:
            self._v2s_trace_s2_id = ttnn.begin_trace_capture(self.device, cq_id=0)
            _run_s2(hx_d, ple_x0_d, ple_x1_d, cands)
            ttnn.end_trace_capture(self.device, self._v2s_trace_s2_id, cq_id=0)
            ttnn.execute_trace(self.device, self._v2s_trace_s2_id, cq_id=0, blocking=False)
            self._v2s_trace_captured = True
        elif _s2_use_trace:
            ttnn.execute_trace(self.device, self._v2s_trace_s2_id, cq_id=0, blocking=False)
        else:
            _run_s2(hx_d, ple_x0_d, ple_x1_d, cands)
            ttnn.synchronize_device(self.device)
            v2s_warmed.add(v2s_qsa_key)
            self._v2s_warmed = True
            # Clean up eager temporaries
            ttnn.deallocate(hx_d)
            if ple_x0_d is not None:
                ttnn.deallocate(ple_x0_d)
            if ple_x1_d is not None:
                ttnn.deallocate(ple_x1_d)
            ttnn.deallocate(logits2_d)
            for layer, cand in cands:
                if not layer.is_full_attention:
                    (s1, s2), _ = cand
                    ttnn.deallocate(s1)
                    ttnn.deallocate(s2)

        draft_logits_cpu = ttnn.to_torch(self._v2s_draft_logits)[0, 0, 0, :].contiguous()
        next_pos = pos + (2 if accepted else 1)
        if _use_gumbel:
            next_draft, _ = sample_gumbel_exact_from_raw(
                draft_logits_cpu, spec, next_pos, prompt_set=prompt_set, output_counts=out_counts_next, k_cand=64
            )
            next_q_ids = torch.tensor([next_draft], dtype=torch.int64)
            next_q_probs = torch.ones(1, dtype=torch.float32)
        else:
            next_q_ids, next_q_probs, _ = build_processed_dist_from_raw(
                draft_logits_cpu, spec, prompt_set=prompt_set, output_counts=out_counts_next, k_cand=256
            )
            u_draft = philox_uniform(spec.seed, next_pos, P_DRAFT)
            next_draft = sample_from_dist(next_q_ids, next_q_probs, u_draft)

        if self.ple_table is not None:
            committed_in = [cur_tok, draft_tok] if accepted else [cur_tok]
            self.ple_table.compute_ngram_ids(
                torch.tensor([committed_in], dtype=torch.long), slot=0, update_cache=True
            )
        self.seq_pos = next_pos
        return emitted, accepted, next_draft, next_q_ids, next_q_probs

    def _init_v3_buffers(self):
        L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
        if getattr(self, "_embed_dev", None) is None:
            self._embed_dev = ttnn.from_torch(
                self.embed_weight_cpu, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            )
            self._cos_dev = ttnn.from_torch(
                self.rope.cos_cpu.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            )
            self._sin_dev = ttnn.from_torch(
                self.rope.sin_cpu.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            )
        self._v3_tokens = ttnn.from_torch(torch.zeros((1, 3), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM)
        self._v3_pos3 = ttnn.from_torch(torch.zeros((1, 3), dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM)
        self._v3_out6 = ttnn.from_torch(torch.zeros((1, 6), dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM)
        self._v3_ple_emb = ttnn.from_torch(torch.zeros(1, 1, 3, self.args.ple_embed_dim, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=L1)
        self._v3_ple_hist = ttnn.from_torch(torch.zeros(1, self.args.hc_count, 3, self.args.dim, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=L1)
        self._v3_ple_conv_x = ttnn.from_torch(torch.zeros(1, self.args.hc_count, 3, self.args.dim, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM)
        num_blocks = int(getattr(self, "_page_table_width", max(1, (self.args.max_seq_len + self.kv_block_size - 1) // self.kv_block_size)))
        pt3 = torch.arange(num_blocks, dtype=torch.int32).unsqueeze(0).repeat(3, 1).contiguous()
        self._v3_page_table = ttnn.from_torch(pt3, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM)
        self._v3_trace_captured = False
        self._v3_trace_id = None
        ttnn.synchronize_device(self.device)

    def verify_three_step(
        self,
        cur_tok: int,
        draft1: int,
        draft2: int,
        mtp,
        use_trace: bool = True,
    ) -> tuple[int, int, int, int, int, int]:
        """Single Mega-Trace M=3 (depth-2) speculative verify + commit + chained 2-token MTP draft.

        Returns (t0, t1, t2, accepted_count, next_draft1, next_draft2).
        """
        if self._hc_decode is not None:
            raise ValueError("QWEN4_HC_DECODE_FUSED=1 does not support chained drafts yet")
        if getattr(self, "_v3_tokens", None) is None:
            self._init_v3_buffers()

        ple_emb3 = None
        if self.ple_table is not None:
            ple_emb3 = self.ple_table.lookup(torch.tensor([[cur_tok, draft1, draft2]], dtype=torch.long), slot=0, update_cache=False)

        pos = self.seq_pos
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.tensor([[cur_tok, draft1, draft2]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v3_tokens,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.tensor([[pos, pos + 1, pos + 2]], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v3_pos3,
        )
        if self.layers[1].ple is not None and ple_emb3 is not None:
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(ple_emb3.reshape(1, 1, 3, self.args.ple_embed_dim).to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                self._v3_ple_emb,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(self.layers[1].ple.compute_v3_conv_hist_sum_cpu(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
                self._v3_ple_hist,
            )

        def _run_mega_v3():
            L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
            emb3 = ttnn.reshape(ttnn.embedding(self._v3_tokens, self._embed_dev, layout=ttnn.TILE_LAYOUT, memory_config=L1), [1, 1, 3, self.args.dim])
            hx = ttnn.concat([emb3] * self.args.hc_count, dim=1, memory_config=L1)
            ttnn.deallocate(emb3)
            pos3_u32 = ttnn.typecast(self._v3_pos3, ttnn.uint32)
            cos3 = ttnn.embedding(pos3_u32, self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            sin3 = ttnn.embedding(pos3_u32, self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(pos3_u32)
            pos3_1d = ttnn.reshape(self._v3_pos3, [3])

            hx, c0 = self.layers[0].verify_many(hx, cos3, sin3, pos3_1d, self._v3_page_table)
            if self.layers[1].ple is not None and ple_emb3 is not None:
                hx_ple = self.layers[1].ple.forward_traced_v2(hx, self._v3_ple_emb, self._v3_ple_hist, self._v3_ple_conv_x)
                ttnn.deallocate(hx)
                hx = hx_ple
            cands = [(self.layers[0], c0)]
            for idx in range(1, len(self.layers)):
                hx, ci = self.layers[idx].verify_many(hx, cos3, sin3, pos3_1d, self._v3_page_table)
                cands.append((self.layers[idx], ci))
            ttnn.deallocate(cos3); ttnn.deallocate(sin3)

            h_last, _ = self.final_mixer.mix(hx)
            targets_u32 = self.lm_head.forward_argmax_device(h_last)  # [1, 1, 3] uint32
            ttnn.deallocate(h_last)
            targets_i32 = ttnn.reshape(ttnn.typecast(targets_u32, ttnn.int32), [1, 3])
            ttnn.deallocate(targets_u32)

            t0_1 = ttnn.slice(targets_i32, [0, 0], [1, 1])
            t1_1 = ttnn.slice(targets_i32, [0, 1], [1, 2])
            t2_1 = ttnn.slice(targets_i32, [0, 2], [1, 3])
            p1 = ttnn.typecast(ttnn.slice(self._v3_tokens, [0, 1], [1, 2]), ttnn.int32)
            p2 = ttnn.typecast(ttnn.slice(self._v3_tokens, [0, 2], [1, 3]), ttnn.int32)
            f0 = ttnn.eq(t0_1, p1)
            f1_raw = ttnn.eq(t1_1, p2)
            f1 = ttnn.multiply(f0, f1_raw)
            ttnn.deallocate(p1); ttnn.deallocate(p2); ttnn.deallocate(f1_raw)
            acc_cnt = ttnn.add(f0, f1)  # [1, 1] int32 in {0, 1, 2}

            # Commit all 30 GDN layers and all 10 Full-Attention layers
            for layer, cand in cands:
                if layer.is_full_attention:
                    layer.attention.commit_verify_many(cand, acc_cnt, pos3_1d, self._v3_page_table)
                else:
                    rec_c, conv_c = cand
                    layer.attention.commit_verify_many(acc_cnt, rec_c, conv_c)

            # Select committed hidden row (0, 1, or 2) and next_tok (t0, t1, or t2)
            row0 = ttnn.slice(hx, [0, 0, 0, 0], [1, self.args.hc_count, 1, self.args.dim], memory_config=L1)
            row1 = ttnn.slice(hx, [0, 0, 1, 0], [1, self.args.hc_count, 2, self.args.dim], memory_config=L1)
            row2 = ttnn.slice(hx, [0, 0, 2, 0], [1, self.args.hc_count, 3, self.args.dim], memory_config=L1)
            ttnn.deallocate(hx)
            ft0 = ttnn.to_layout(ttnn.typecast(ttnn.reshape(f0, [1, 1, 1, 1]), ttnn.bfloat16), ttnn.TILE_LAYOUT)
            ft1 = ttnn.to_layout(ttnn.typecast(ttnn.reshape(f1, [1, 1, 1, 1]), ttnn.bfloat16), ttnn.TILE_LAYOUT)
            sel01 = ttnn.where(ft0, row1, row0, memory_config=L1)
            sel_hyper = ttnn.where(ft1, row2, sel01, memory_config=L1)
            ttnn.deallocate(row0); ttnn.deallocate(row1); ttnn.deallocate(row2); ttnn.deallocate(sel01)
            ttnn.deallocate(ft0); ttnn.deallocate(ft1)

            nt01 = ttnn.add(t0_1, ttnn.multiply(f0, ttnn.subtract(t1_1, t0_1)))
            next_tok = ttnn.add(nt01, ttnn.multiply(f1, ttnn.subtract(t2_1, nt01)))
            ttnn.deallocate(nt01); ttnn.deallocate(t0_1); ttnn.deallocate(t1_1); ttnn.deallocate(t2_1)
            ttnn.deallocate(f0); ttnn.deallocate(f1)

            pos0_1 = ttnn.slice(self._v3_pos3, [0, 0], [1, 1])
            mpos1_2d = ttnn.add(pos0_1, acc_cnt)
            ttnn.deallocate(pos0_1)
            mpos2_2d = ttnn.add(mpos1_2d, 1)

            # Chained MTP-1 Draft #1
            e1 = ttnn.reshape(ttnn.embedding(ttnn.typecast(next_tok, ttnn.uint32), self._embed_dev, layout=ttnn.TILE_LAYOUT, memory_config=L1), [1, 1, 1, self.args.dim])
            ttnn.deallocate(next_tok)
            mp1_u32 = ttnn.typecast(mpos1_2d, ttnn.uint32)
            mc1 = ttnn.embedding(mp1_u32, self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            ms1 = ttnn.embedding(mp1_u32, self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(mp1_u32)
            dh1, h1_4 = mtp.forward_hidden(
                e1, sel_hyper, mc1, ms1, mode="decode", valid_len=1,
                position_tensor=ttnn.reshape(mpos1_2d, [1]), page_table=self._page_table, return_hyper=True,
            )
            ttnn.deallocate(e1); ttnn.deallocate(sel_hyper); ttnn.deallocate(mc1); ttnn.deallocate(ms1); ttnn.deallocate(mpos1_2d)
            d1_u32 = self.lm_head.forward_argmax_draft_device(dh1)
            ttnn.deallocate(dh1)
            d1_i32 = ttnn.reshape(ttnn.typecast(d1_u32, ttnn.int32), [1, 1])
            ttnn.deallocate(d1_u32)

            # Chained MTP-1 Draft #2
            e2 = ttnn.reshape(ttnn.embedding(ttnn.typecast(d1_i32, ttnn.uint32), self._embed_dev, layout=ttnn.TILE_LAYOUT, memory_config=L1), [1, 1, 1, self.args.dim])
            mp2_u32 = ttnn.typecast(mpos2_2d, ttnn.uint32)
            mc2 = ttnn.embedding(mp2_u32, self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            ms2 = ttnn.embedding(mp2_u32, self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(mp2_u32)
            dh2 = mtp.forward_hidden(
                e2, h1_4, mc2, ms2, mode="decode", valid_len=1,
                position_tensor=ttnn.reshape(mpos2_2d, [1]), page_table=self._page_table, return_hyper=False,
            )
            ttnn.deallocate(e2); ttnn.deallocate(h1_4); ttnn.deallocate(mc2); ttnn.deallocate(ms2); ttnn.deallocate(mpos2_2d)
            d2_u32 = self.lm_head.forward_argmax_draft_device(dh2)
            ttnn.deallocate(dh2)
            d2_i32 = ttnn.reshape(ttnn.typecast(d2_u32, ttnn.int32), [1, 1])
            ttnn.deallocate(d2_u32)

            out6 = ttnn.concat([targets_i32, acc_cnt, d1_i32, d2_i32], dim=1)
            ttnn.copy(out6, self._v3_out6)
            ttnn.deallocate(out6); ttnn.deallocate(targets_i32); ttnn.deallocate(acc_cnt); ttnn.deallocate(d1_i32); ttnn.deallocate(d2_i32)

        if use_trace and not self._v3_trace_captured:
            self._v3_trace_id = ttnn.begin_trace_capture(self.device, cq_id=0)
            _run_mega_v3()
            ttnn.end_trace_capture(self.device, self._v3_trace_id, cq_id=0)
            ttnn.execute_trace(self.device, self._v3_trace_id, cq_id=0, blocking=False)
            self._v3_trace_captured = True
        elif use_trace:
            ttnn.execute_trace(self.device, self._v3_trace_id, cq_id=0, blocking=False)
        else:
            _run_mega_v3()

        o6 = ttnn.to_torch(self._v3_out6).reshape(-1).tolist()
        t0, t1, t2, acc_cnt, nd1, nd2 = (int(x) for x in o6)

        if self.layers[1].ple is not None:
            self.layers[1].ple.commit_verify_many_cpu(ttnn.to_torch(self._v3_ple_conv_x), acc_cnt)
        if self.ple_table is not None:
            committed_in = [cur_tok, draft1, draft2][: acc_cnt + 1]
            self.ple_table.compute_ngram_ids(torch.tensor([committed_in], dtype=torch.long), slot=0, update_cache=True)

        self.seq_pos += acc_cnt + 1
        return t0, t1, t2, acc_cnt, nd1, nd2

    # ------------------------------------------------------------------
    # Option B: Concurrent Batched Decode (bit-identical to single-user r4)
    # ------------------------------------------------------------------

    def init_batched_slots(self, capacity: int = 4) -> None:
        """Allocate per-slot compact BF16 ROW_MAJOR DRAM GDN state bank + PLE slot rings."""
        if self._batched_capacity == capacity and self._batched_gdn_states:
            return
        self._batched_capacity = int(capacity)
        self._batched_gdn_states = []
        cfg = GDNConfig.from_args(self.args)
        conv_width = cfg.q_dim + cfg.k_dim + cfg.v_dim
        conv_rows = cfg.conv_kernel_size - 1
        z_rec = torch.zeros(capacity, cfg.num_v_heads, cfg.head_k_dim, cfg.head_v_dim, dtype=torch.bfloat16)
        z_conv = torch.zeros(capacity, conv_rows, conv_width, dtype=torch.bfloat16)
        for layer in self.layers:
            if not layer.is_full_attention:
                bat_rec = ttnn.from_torch(
                    z_rec, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                bat_conv = ttnn.from_torch(
                    z_conv, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                self._batched_gdn_states.append((layer, bat_rec, bat_conv))
        if self.layers[1].ple is not None:
            self.layers[1].ple.init_slot_rings(capacity)
        # Single-slot staging DRAM buffers for zero-host-hop L1 <-> DRAM slot transfers
        self._stage_rec_dram = ttnn.from_torch(
            torch.zeros(1, cfg.num_v_heads, cfg.head_k_dim, cfg.head_v_dim, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._stage_conv_dram = ttnn.from_torch(
            torch.zeros(1, conv_rows, conv_width, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.synchronize_device(self.device)
        print(f"[Qwen4] Initialized batched slot bank: capacity={capacity} ({len(self._batched_gdn_states)} GDN layers)", flush=True)

    def reset_slot(self, slot: int) -> None:
        """Zero a single slot's GDN DRAM state, PLE ring, and PLE n-gram context without touching other slots."""
        from models.demos.blackhole.qwen36.tt.batch_state import copy_state_rows
        cfg = GDNConfig.from_args(self.args)
        z_r = ttnn.from_torch(
            torch.zeros(1, cfg.num_v_heads, cfg.head_k_dim, cfg.head_v_dim, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        z_c = ttnn.from_torch(
            torch.zeros(1, cfg.conv_kernel_size - 1, cfg.q_dim + cfg.k_dim + cfg.v_dim, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        ttnn.copy_host_to_device_tensor(z_r, self._stage_rec_dram)
        ttnn.copy_host_to_device_tensor(z_c, self._stage_conv_dram)
        for _layer, bat_rec, bat_conv in self._batched_gdn_states:
            copy_state_rows(self._stage_rec_dram, bat_rec, [0], [slot])
            copy_state_rows(self._stage_conv_dram, bat_conv, [0], [slot])
        if self.layers[1].ple is not None:
            self.layers[1].ple.reset_slot_ring(slot)
        if self.ple_table is not None:
            self.ple_table.reset(slot=slot + 1)
        if self._qsa_enabled:
            z_ring = torch.zeros((4, 128), dtype=torch.bfloat16)
            for layer in self.layers:
                if getattr(layer, "qsa_indexer", None) is not None:
                    layer.qsa_indexer.restore_ring(z_ring, slot=slot + 1)
            mtp_ref = getattr(self, "_mtp_ref", None)
            if mtp_ref is not None and getattr(mtp_ref.layer, "qsa_indexer", None) is not None:
                mtp_ref.layer.qsa_indexer.restore_ring(z_ring, slot=slot + 1)

    def save_active_to_slot(self, slot: int) -> None:
        """Copy active single-user L1 GDN + PLE state into batched DRAM slot `slot` (other slots untouched)."""
        from models.demos.blackhole.qwen36.tt.batch_state import copy_state_rows
        for (layer, bat_rec, bat_conv), (_l2, l1_rec, l1_conv) in zip(self._batched_gdn_states, self._native_gdn_states):
            rec_dram = ttnn.to_memory_config(l1_rec, ttnn.DRAM_MEMORY_CONFIG)
            copy_state_rows(rec_dram, bat_rec, [0], [slot])
            ttnn.deallocate(rec_dram)
            conv_dram = ttnn.to_memory_config(l1_conv, ttnn.DRAM_MEMORY_CONFIG)
            copy_state_rows(conv_dram, bat_conv, [0], [slot])
            ttnn.deallocate(conv_dram)
        if self.layers[1].ple is not None:
            self.layers[1].ple.save_slot_from_active(slot)
        if self.ple_table is not None:
            self.ple_table.set_context(self.ple_table.get_context(slot=0), slot=slot + 1)
        if self._qsa_enabled:
            for layer in self.layers:
                if getattr(layer, "qsa_indexer", None) is not None:
                    layer.qsa_indexer.copy_ring_slot(0, slot + 1)
            mtp_ref = getattr(self, "_mtp_ref", None)
            if mtp_ref is not None and getattr(mtp_ref.layer, "qsa_indexer", None) is not None:
                mtp_ref.layer.qsa_indexer.copy_ring_slot(0, slot + 1)

    def load_slot_to_active(self, slot: int) -> None:
        """Copy batched DRAM slot `slot` into active single-user L1 GDN + PLE state (in-place)."""
        self.rope.rope_delta = self._slot_rope_deltas.get(slot, 0)
        self.rope.set_request_table(self._slot_req_rope.get(slot))
        from models.demos.blackhole.qwen36.tt.batch_state import copy_state_rows
        conv_rows_cpu = []
        for (layer, bat_rec, bat_conv), (_l2, l1_rec, l1_conv) in zip(self._batched_gdn_states, self._native_gdn_states):
            copy_state_rows(bat_rec, self._stage_rec_dram, [slot], [0])
            r_host = ttnn.from_torch(
                ttnn.to_torch(self._stage_rec_dram).to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            ttnn.copy_host_to_device_tensor(r_host, l1_rec)
            copy_state_rows(bat_conv, self._stage_conv_dram, [slot], [0])
            conv_rows_cpu.append(ttnn.to_torch(self._stage_conv_dram).to(torch.bfloat16))
            layer.attention.set_external_state(l1_rec, l1_conv)
        if conv_rows_cpu and getattr(self, "_native_gdn_conv_pool", None) is not None:
            conv_pool_cpu = torch.cat(conv_rows_cpu, dim=1).contiguous()
            conv_host = ttnn.from_torch(conv_pool_cpu, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            ttnn.copy_host_to_device_tensor(conv_host, self._native_gdn_conv_pool)
        if self.layers[1].ple is not None:
            self.layers[1].ple.load_slot_to_active(slot)
        if self.ple_table is not None:
            self.ple_table.set_context(self.ple_table.get_context(slot=slot + 1), slot=0)
        if self._qsa_enabled:
            for layer in self.layers:
                if getattr(layer, "qsa_indexer", None) is not None:
                    layer.qsa_indexer.copy_ring_slot(slot + 1, 0)
            mtp_ref = getattr(self, "_mtp_ref", None)
            if mtp_ref is not None and getattr(mtp_ref.layer, "qsa_indexer", None) is not None:
                mtp_ref.layer.qsa_indexer.copy_ring_slot(slot + 1, 0)

    def remap_batched_slots(self, remap) -> None:
        """Apply vLLM's destination-to-source slot permutation across GDN, PLE ring, and HostNGramTable."""
        remap_host = remap if isinstance(remap, torch.Tensor) else torch.as_tensor(remap)
        cap = int(remap_host.numel())
        indices = [
            int(src) if 0 <= int(src) < cap else dst
            for dst, src in enumerate(remap_host.reshape(-1).tolist())
        ]
        if indices == list(range(cap)):
            return
        if not self._batched_gdn_states:
            return
        from models.demos.blackhole.qwen36.tt.batch_state import copy_state_rows
        if not hasattr(self, "_remap_scratch_rec") or int(self._remap_scratch_rec.shape[0]) < cap:
            cfg = self._batched_gdn_states[0][0].attention.cfg
            self._remap_scratch_rec = ttnn.from_torch(
                torch.zeros(cap, cfg.num_v_heads, cfg.head_k_dim, cfg.head_v_dim, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self._remap_scratch_conv = ttnn.from_torch(
                torch.zeros(cap, cfg.conv_kernel_size - 1, cfg.q_dim + cfg.k_dim + cfg.v_dim, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        dsts = list(range(cap))
        for _layer, bat_rec, bat_conv in self._batched_gdn_states:
            copy_state_rows(bat_rec, self._remap_scratch_rec, indices, dsts)
            copy_state_rows(self._remap_scratch_rec, bat_rec, dsts, dsts)
            copy_state_rows(bat_conv, self._remap_scratch_conv, indices, dsts)
            copy_state_rows(self._remap_scratch_conv, bat_conv, dsts, dsts)
        if self.layers[1].ple is not None and hasattr(self.layers[1].ple, "_slot_rings"):
            old_rings = {s: self.layers[1].ple._slot_rings[s].clone() for s in range(cap)}
            for dst, src in enumerate(indices):
                self.layers[1].ple._slot_rings[dst].copy_(old_rings[src])
        if self.ple_table is not None:
            old_ctxs = {s: self.ple_table.get_context(slot=s + 1) for s in range(cap)}
            for dst, src in enumerate(indices):
                self.ple_table.set_context(old_ctxs[src], slot=dst + 1)
        if self._qsa_enabled:
            for layer in self.layers:
                if getattr(layer, "qsa_indexer", None) is not None:
                    layer.qsa_indexer.remap_batched_rings(indices)
            mtp_ref = getattr(self, "_mtp_ref", None)
            if mtp_ref is not None and getattr(mtp_ref.layer, "qsa_indexer", None) is not None:
                mtp_ref.layer.qsa_indexer.remap_batched_rings(indices)

    def _bind_batched_gdn_states(self, use_batched: bool) -> None:
        """Switch GDN layers between batched DRAM slot bank and active single-user L1 states."""
        if use_batched:
            for layer, bat_rec, bat_conv in self._batched_gdn_states:
                layer.attention.recurrent_state = bat_rec
                layer.attention.fused_conv_state = bat_conv
        else:
            for layer, l1_rec, l1_conv in self._native_gdn_states:
                layer.attention.recurrent_state = l1_rec
                layer.attention.fused_conv_state = l1_conv

    def _ensure_batched_bucket_bufs(self, bucket: int) -> dict:
        if bucket in self._batched_bufs:
            return self._batched_bufs[bucket]
        DRAM = ttnn.DRAM_MEMORY_CONFIG
        L1 = ttnn.L1_MEMORY_CONFIG
        if getattr(self, "_embed_dev", None) is None:
            self._embed_dev = ttnn.from_torch(
                self.embed_weight_cpu, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            )
            self._cos_dev = ttnn.from_torch(
                self.rope.cos_cpu.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            )
            self._sin_dev = ttnn.from_torch(
                self.rope.sin_cpu.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            )
        pt_width = self._page_table_width
        bufs = {
            "tok": ttnn.from_torch(
                torch.zeros(1, bucket, dtype=torch.int32),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            ),
            "pos_i32": ttnn.from_torch(
                torch.full((bucket,), -1, dtype=torch.int32),
                dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            ),
            "pos_u32": ttnn.from_torch(
                torch.zeros(1, bucket, dtype=torch.int32),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            ),
            "page_table": ttnn.from_torch(
                torch.zeros(bucket, pt_width, dtype=torch.int32),
                dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            ),
            "ple_emb": ttnn.from_torch(
                torch.zeros(1, 1, bucket, self.args.dim, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM,
            ),
            "ple_r0": ttnn.from_torch(
                torch.zeros(1, self.args.hc_count, bucket, self.args.dim, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM,
            ),
            "ple_r1": ttnn.from_torch(
                torch.zeros(1, self.args.hc_count, bucket, self.args.dim, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM,
            ),
            "ple_r2": ttnn.from_torch(
                torch.zeros(1, self.args.hc_count, bucket, self.args.dim, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM,
            ),
            "ple_gvn_out": ttnn.from_torch(
                torch.zeros(1, self.args.hc_count, bucket, self.args.dim, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM,
            ),
            "split": self._split_buffers(bucket),
            "logits_rm": None,
        }
        self._batched_bufs[bucket] = bufs
        return bufs

    def _run_batched_body(self, bucket: int, bufs: dict, qsa_key=(False, 0)):
        L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
        emb_3d = ttnn.embedding(bufs["tok"], self._embed_dev, layout=ttnn.TILE_LAYOUT, memory_config=L1)
        emb_4d = ttnn.reshape(emb_3d, [1, 1, bucket, self.args.dim])
        hx = self._streams_from_embedding(emb_4d)
        ttnn.deallocate(emb_4d)

        cos_b = ttnn.reshape(
            ttnn.embedding(bufs["pos_u32"], self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM),
            [1, 1, bucket, 64],
        )
        sin_b = ttnn.reshape(
            ttnn.embedding(bufs["pos_u32"], self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM),
            [1, 1, bucket, 64],
        )
        pos_i32 = bufs["pos_i32"]
        pt_b = bufs["page_table"]

        # Layer 0 (no next_attn_hc fusion across L0->L1 because PLE runs between L0 and L1)
        hx, _ = self.layers[0].decode_batched(
            hx, cos_b, sin_b, pos_i32, pt_b, batch=bucket, hn_in=None, next_attn_hc=None,
        )
        if self.layers[1].ple is not None:
            hx = self._stream_tiles(hx)
            hx_ple = self.layers[1].ple.forward_traced_batched(
                hx, bufs["ple_emb"], bufs["ple_r0"], bufs["ple_r1"], bufs["ple_r2"], bufs["ple_gvn_out"],
            )
            ttnn.deallocate(hx)
            hx = self._streams_from_tiles(hx_ple)

        qsa_dctx = self._batched_qsa_ctx(
            qsa_key, pt_b, pos_i32, bufs["pos_u32"], bucket,
            self._qsa_scratch and self._qsa_scratch.batched_slot_ids[bucket], [(r, 1 << r) for r in range(bucket)], bufs["split"],
        )
        hn_next = None
        n_layers = len(self.layers)
        for idx in range(1, n_layers):
            next_hc = self.layers[idx + 1].attn_hc if idx + 1 < n_layers else self._after_last_layer()
            hx, hn_next = self.layers[idx].decode_batched(
                hx, cos_b, sin_b, pos_i32, pt_b, batch=bucket, hn_in=hn_next, next_attn_hc=next_hc,
                qsa_decode_ctx=qsa_dctx,
            )
        ttnn.deallocate(cos_b); ttnn.deallocate(sin_b)

        h_last = self._final_mix(hx, hn_next)
        hc_decode_fused.free(hx)
        chunks = self.lm_head.forward_chunks_device(h_last)
        ttnn.deallocate(h_last)
        rm_chunks = []
        for ch in chunks:
            rm_ch = ttnn.to_layout(ch, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(ch)
            rm_chunks.append(rm_ch)
        return rm_chunks

    def decode_batched(
        self,
        token_ids: list[int],
        positions: list[int],
        page_table_rows: torch.Tensor,
        use_trace: bool = True,
        bucket: int | None = None,
        return_topk: int = 0,
    ):
        """Advance `bucket` slots in one device pass (bit-identical to single-user r4 on every active slot).

        `token_ids`, `positions`, and `page_table_rows` are indexed by slot `0 .. bucket - 1`.
        Inactive slots have `positions[s] == -1` and leave KV / GDN / PLE state byte-for-byte untouched.
        Returns CPU FP32 logits `[bucket, vocab_size]`.
        """
        if bucket is None:
            bucket = len(positions)
        if bucket not in (1, 2, 4, 8):
            raise ValueError(f"Unsupported batched decode bucket={bucket}")
        if not self._batched_gdn_states or bucket > self._batched_capacity:
            self.init_batched_slots(max(bucket, 4))
        bufs = self._ensure_batched_bucket_bufs(bucket)
        self._check_blocks(page_table_rows[:bucket])
        sparse = self._sparse_slots(positions)
        qsa_key = self._batched_qsa_key(positions, sparse)
        self._bind_batched_gdn_states(True)
        trace_key = (bucket, qsa_key) if self._qsa_enabled else bucket
        try:
            # Capture trace on a no-op all-(-1) pass so capture never mutates any live slot state!
            if use_trace and trace_key not in self._batched_traces:
                if (
                    getattr(self, "_trace_captured", False)
                    or getattr(self, "_v2_trace_captured", False)
                    or getattr(self, "_v2s_trace_captured", False)
                    or getattr(self, "_v2g_trace_captured", False)
                    or getattr(self, "_v3_trace_captured", False)
                    or bool(self._batched_traces)
                    or (getattr(self, "_b2_mtp_bufs", None) is not None and self._b2_mtp_bufs.get("v_trace_id") is not None)
                ):
                    self.release_traces()
                noop_pos = ttnn.from_torch(torch.full((bucket,), -1, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
                ttnn.copy_host_to_device_tensor(noop_pos, bufs["pos_i32"])
                if qsa_key[0] and self._multi_sparse:
                    self._stage_split(bufs["split"], [-1] * bucket, [False] * bucket)
                # Eager warmup (builds program descriptors outside trace)
                warm_chunks = self._run_batched_body(bucket, bufs, qsa_key)
                ttnn.synchronize_device(self.device)
                for c in warm_chunks:
                    ttnn.deallocate(c)
                if bufs["logits_rm"] is not None:
                    for c in bufs["logits_rm"]:
                        ttnn.deallocate(c)
                    bufs["logits_rm"] = None
                tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                try:
                    bufs["logits_rm"] = self._run_batched_body(bucket, bufs, qsa_key)
                finally:
                    ttnn.end_trace_capture(self.device, tid, cq_id=0)
                self._batched_traces[trace_key] = tid

            active_mask = [int(p) >= 0 for p in positions]
            slots = list(range(bucket))

            _prof = os.environ.get("QWEN4_PROFILE_STEP", "0") == "1"
            if _prof:
                _t0 = time.perf_counter()

            # Stage token IDs, positions, page table, PLE embeddings & PLE ring rows
            tok_t = torch.tensor([[int(t) if a else 0 for t, a in zip(token_ids, active_mask)]], dtype=torch.int32)
            pos_i32_t = torch.tensor([int(p) for p in positions], dtype=torch.int32)
            pos_u32_t = torch.tensor(
                [[max(0, int(p) + self._slot_rope_deltas.get(s, 0)) if p >= 0 else 0 for s, p in enumerate(positions)]],
                dtype=torch.int32,
            )
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(tok_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), bufs["tok"])
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(pos_i32_t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), bufs["pos_i32"])
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(pos_u32_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), bufs["pos_u32"])
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(page_table_rows[:bucket, :self._page_table_width].to(torch.int32).contiguous(), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
                bufs["page_table"],
            )
            if qsa_key[0] and self._multi_sparse:
                self._stage_split(bufs["split"], positions, sparse)

            if self.ple_table is not None:
                ple_rows = []
                for s, (tok, act) in enumerate(zip(token_ids, active_mask)):
                    if act:
                        pe = self.ple_table.lookup(torch.tensor([[int(tok)]], dtype=torch.long), slot=s + 1, update_cache=True)
                        ple_rows.append(pe.reshape(1, self.args.dim).to(torch.bfloat16))
                    else:
                        ple_rows.append(torch.zeros(1, self.args.dim, dtype=torch.bfloat16))
                ple_emb_t = torch.cat(ple_rows, dim=0).reshape(1, 1, bucket, self.args.dim).contiguous()
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(ple_emb_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), bufs["ple_emb"])

            if self.layers[1].ple is not None:
                r0_t, r1_t, r2_t = self.layers[1].ple.build_batched_ring_inputs(slots, active_mask, bucket)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(r0_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), bufs["ple_r0"])
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(r1_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), bufs["ple_r1"])
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(r2_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), bufs["ple_r2"])

            if _prof:
                _t1 = time.perf_counter()

            if use_trace:
                ttnn.execute_trace(self.device, self._batched_traces[trace_key], cq_id=0, blocking=False)
                out_chunks = bufs["logits_rm"]
            else:
                out_chunks = self._run_batched_body(bucket, bufs, qsa_key)

            if _prof:
                ttnn.synchronize_device(self.device)
                _t2 = time.perf_counter()

            # Read back logits + PLE gvn_out
            logit_parts = [ttnn.to_torch(ch).reshape(bucket, -1) for ch in out_chunks]
            for s, is_sparse in enumerate(sparse):
                if is_sparse:
                    self._slot_index_upto[s] = int(positions[s]) + 1
            if not use_trace:
                for ch in out_chunks:
                    ttnn.deallocate(ch)
            if _prof:
                _t3 = time.perf_counter()
            if self.layers[1].ple is not None:
                gvn_cpu = ttnn.to_torch(bufs["ple_gvn_out"]).reshape(1, self.args.hc_count, bucket, self.args.dim)
                self.layers[1].ple.commit_batched_rings(gvn_cpu, slots, active_mask)
            if _prof:
                _t4 = time.perf_counter()
            if return_topk > 0:
                raw_bf16 = logit_parts[0][:, :self.args.vocab_size] if len(logit_parts) == 1 else torch.cat(logit_parts, dim=-1)[:, :self.args.vocab_size]
                K = min(int(return_topk), int(self.args.vocab_size))
                top_vals_bf16, top_ids = torch.topk(raw_bf16, K, dim=-1)
                top_vals_f32 = top_vals_bf16.float()
                tail_uppers = top_vals_f32[:, -1].tolist()
                if _prof:
                    _t5 = time.perf_counter()
                    st = getattr(self, "_prof_batched", None)
                    if st is None:
                        st = self._prof_batched = {2: [], 4: []}
                    st.setdefault(bucket, []).append((
                        (_t1 - _t0) * 1000, (_t2 - _t1) * 1000, (_t3 - _t2) * 1000,
                        (_t4 - _t3) * 1000, (_t5 - _t4) * 1000, (_t5 - _t0) * 1000,
                    ))
                    if len(st[bucket]) % 64 == 0:
                        import statistics
                        rows = st[bucket][-64:]
                        meds = [round(statistics.median(r[i] for r in rows), 3) for i in range(6)]
                        print(f"[PROF_BATCHED B={bucket} n={len(st[bucket])}] stage_h2d={meds[0]}ms dev_trace={meds[1]}ms rd_logits={meds[2]}ms ple_rd_commit={meds[3]}ms topk={meds[4]}ms total={meds[5]}ms", flush=True)
                return {
                    "batched": True,
                    "batch": bucket,
                    "top_ids": top_ids,            # [bucket, K] int64
                    "top_vals": top_vals_f32,      # [bucket, K] float32
                    "tail_uppers": tail_uppers,    # list[float] len bucket
                    "vocab_size": int(self.args.vocab_size),
                    "materialize": lambda _r=raw_bf16: _r.float(),
                }
            logits_cpu = torch.cat(logit_parts, dim=-1)[:, :self.args.vocab_size].float()
            return logits_cpu
        finally:
            self._bind_batched_gdn_states(False)

    # ------------------------------------------------------------------
    # Clean B=2 x MTP-1: FusedBatchedGdnVerify2Step + B=2 MTP draft
    # ------------------------------------------------------------------
    def _ensure_b2_mtp_bufs(self) -> dict:
        if hasattr(self, "_b2_mtp_bufs") and self._b2_mtp_bufs is not None:
            return self._b2_mtp_bufs
        DRAM = ttnn.DRAM_MEMORY_CONFIG
        if getattr(self, "_embed_dev", None) is None:
            self._embed_dev = ttnn.from_torch(
                self.embed_weight_cpu, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            )
            self._cos_dev = ttnn.from_torch(
                self.rope.cos_cpu.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            )
            self._sin_dev = ttnn.from_torch(
                self.rope.sin_cpu.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            )
        W = self._page_table_width
        cfg = self._batched_gdn_states[0][0].attention.cfg
        shadows = []
        for _layer, _, _ in self._batched_gdn_states:
            s_rec = ttnn.from_torch(
                torch.zeros(2, cfg.num_v_heads, cfg.head_k_dim, cfg.head_v_dim, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            )
            s_conv = ttnn.from_torch(
                torch.zeros(2, cfg.conv_kernel_size - 1, cfg.q_dim + cfg.k_dim + cfg.v_dim, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
            )
            shadows.append((s_rec, s_conv))
        self._b2_mtp_bufs = {
            "shadows": shadows,
            "tok4": ttnn.from_torch(torch.zeros(1, 4, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM),
            "pos4": ttnn.from_torch(torch.full((4,), -1, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM),
            "pos4_u32": ttnn.from_torch(torch.zeros(1, 4, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM),
            "pt4": ttnn.from_torch(torch.zeros(4, W, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM),
            "ple_emb4": ttnn.from_torch(torch.zeros(1, 1, 4, self.args.dim, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM),
            "ple_r0": ttnn.from_torch(torch.zeros(1, self.args.hc_count, 4, self.args.dim, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM),
            "ple_r1": ttnn.from_torch(torch.zeros(1, self.args.hc_count, 4, self.args.dim, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM),
            "ple_r2": ttnn.from_torch(torch.zeros(1, self.args.hc_count, 4, self.args.dim, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM),
            "ple_gvn4": ttnn.from_torch(torch.zeros(1, self.args.hc_count, 4, self.args.dim, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM),
            "hx4_out": ttnn.from_torch(torch.zeros(1, self.args.hc_count, 4, self.args.dim, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM),
            "d_tok2": ttnn.from_torch(torch.zeros(1, 2, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM),
            "d_pos2": ttnn.from_torch(torch.full((2,), -1, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM),
            "d_pos2_u32": ttnn.from_torch(torch.zeros(1, 2, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM),
            "d_pt2": ttnn.from_torch(torch.zeros(2, W, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM),
            "d_hx2": ttnn.from_torch(torch.zeros(1, self.args.hc_count, 2, self.args.dim, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM),
            "v_split": self._split_buffers(4),
            "d_split": self._split_buffers(2),
            "v_trace_id": None,
            "v_chunks": None,
            "d_trace_id": None,
            "d_logits_rm": None,
            "rb_traces": {},
        }
        return self._b2_mtp_bufs

    def _run_b2_mtp_verify_body(self, bufs: dict, qsa_key=(False, 0)):
        L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
        emb4 = ttnn.reshape(ttnn.embedding(bufs["tok4"], self._embed_dev, layout=ttnn.TILE_LAYOUT, memory_config=L1), [1, 1, 4, self.args.dim])
        hx = self._streams_from_embedding(emb4)
        ttnn.deallocate(emb4)
        cos4 = ttnn.reshape(ttnn.embedding(bufs["pos4_u32"], self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM), [1, 1, 4, 64])
        sin4 = ttnn.reshape(ttnn.embedding(bufs["pos4_u32"], self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM), [1, 1, 4, 64])
        gdn_i = 0
        s0_rec, s0_conv = bufs["shadows"][gdn_i]; gdn_i += 1
        hx, _ = self.layers[0].decode_batched_verify_b2(
            hx, cos4, sin4, bufs["pos4"], bufs["pt4"],
            shadow_rec=s0_rec, shadow_conv=s0_conv, hn_in=None, next_attn_hc=None,
        )
        if self.layers[1].ple is not None:
            hx = self._stream_tiles(hx)
            hx_ple = self.layers[1].ple.forward_traced_batched(
                hx, bufs["ple_emb4"], bufs["ple_r0"], bufs["ple_r1"], bufs["ple_r2"], bufs["ple_gvn4"],
            )
            ttnn.deallocate(hx)
            hx = self._streams_from_tiles(hx_ple)
        qsa_dctx = self._batched_qsa_ctx(
            qsa_key, bufs["pt4"], bufs["pos4"], bufs["pos4_u32"], 4,
            self._qsa_scratch and self._qsa_scratch.b2_mtp_slot_ids, [(0, 0b0011), (2, 0b1100)], bufs["v_split"],
        )
        hn_next = None
        n_layers = len(self.layers)
        for idx in range(1, n_layers):
            next_hc = self.layers[idx + 1].attn_hc if idx + 1 < n_layers else self._after_last_layer()
            if self.layers[idx].is_full_attention:
                sr = sc = None
            else:
                sr, sc = bufs["shadows"][gdn_i]; gdn_i += 1
            hx, hn_next = self.layers[idx].decode_batched_verify_b2(
                hx, cos4, sin4, bufs["pos4"], bufs["pt4"],
                shadow_rec=sr, shadow_conv=sc, hn_in=hn_next, next_attn_hc=next_hc,
                qsa_decode_ctx=qsa_dctx,
            )
        ttnn.deallocate(cos4); ttnn.deallocate(sin4)
        hx = self._stream_tiles(hx)
        ttnn.copy(hx, bufs["hx4_out"])
        h_last = self._final_mix(hx, hn_next)
        ttnn.deallocate(hx)
        chunks = self.lm_head.forward_chunks_device(h_last)
        ttnn.deallocate(h_last)
        rm_chunks = []
        for ch in chunks:
            rm_ch = ttnn.to_layout(ch, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(ch)
            rm_chunks.append(rm_ch)
        return rm_chunks

    def _run_b2_mtp_draft_body(self, bufs: dict, mtp, qsa_key=(False, 0)):
        L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
        emb2 = ttnn.reshape(ttnn.embedding(bufs["d_tok2"], self._embed_dev, layout=ttnn.TILE_LAYOUT, memory_config=L1), [1, 1, 2, self.args.dim])
        cos2 = ttnn.reshape(ttnn.embedding(bufs["d_pos2_u32"], self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM), [1, 1, 2, 64])
        sin2 = ttnn.reshape(ttnn.embedding(bufs["d_pos2_u32"], self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM), [1, 1, 2, 64])
        qsa_dctx_m = None
        if getattr(mtp.layer, "qsa_indexer", None) is not None:
            qsa_dctx_m = self._batched_qsa_ctx(
                qsa_key, bufs["d_pt2"], bufs["d_pos2"], bufs["d_pos2_u32"], 2,
                self._qsa_scratch and self._qsa_scratch.batched_slot_ids[2], [(0, 0b0001), (1, 0b0010)], bufs["d_split"],
            )
        draft_h = mtp.forward_hidden_batched(emb2, bufs["d_hx2"], cos2, sin2, bufs["d_pos2"], bufs["d_pt2"], batch=2, qsa_decode_ctx=qsa_dctx_m, hc_decode=self._hc_decode)
        ttnn.deallocate(emb2); ttnn.deallocate(cos2); ttnn.deallocate(sin2)
        draft_logits = self.lm_head.forward_draft_logits_device(draft_h, num_chunks=3)
        ttnn.deallocate(draft_h)
        rm = ttnn.to_layout(draft_logits, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        ttnn.deallocate(draft_logits)
        return rm

    def warm_b2_mtp(self, mtp) -> None:
        """Build the dense programs of ``verify_batched_b2_mtp1`` before trace capture; warm_multi_sparse builds the ones
        with sparse rows. The staging buffers start at position -1 (no KV write), and slots 0 and 1 are zeroed again
        afterwards."""
        from models.demos.blackhole.qwen36.tt.batch_state import copy_state_rows

        bufs = self._ensure_b2_mtp_bufs()
        qsa_key = self._qsa_depth_bucket(1) if self._qsa_enabled else (False, 0)
        self._bind_batched_gdn_states(True)
        try:
            for tensor in (*self._run_b2_mtp_verify_body(bufs, qsa_key), self._run_b2_mtp_draft_body(bufs, mtp, qsa_key)):
                ttnn.deallocate(tensor)
            for rows in ([0], [0, 1]):
                for (_layer, rec, conv), (shadow_rec, shadow_conv) in zip(self._batched_gdn_states, bufs["shadows"]):
                    copy_state_rows(rec, shadow_rec, rows, rows)
                    copy_state_rows(conv, shadow_conv, rows, rows)
                    copy_state_rows(shadow_rec, rec, rows, rows)
                    copy_state_rows(shadow_conv, conv, rows, rows)
        finally:
            self._bind_batched_gdn_states(False)
        for slot in (0, 1):
            self.reset_slot(slot)

    def verify_batched_b2_mtp1(
        self,
        cur_toks: list[int],
        draft_toks: list[int],
        positions: list[int],
        page_table_rows: torch.Tensor,
        mtp,
        specs=None,
        q_dists=None,
        prompt_sets=None,
        output_counts_list=None,
        use_trace: bool = True,
        return_logits: bool = False,
        return_draft_logits: bool = False,
        swap_rollback_bug: bool = False,
        final_only_gens=None,
    ):
        """Fused B=2 x MTP-1 verify + per-slot selective rollback + B=2 MTP draft pass.

        Bit-identical (max_abs=0.0) to solo r4 verify_two_step / verify_two_step_sampled.
        Returns (emitted_list, accepted_list, next_drafts, next_q_dists, extra_dict).
        """
        from models.demos.blackhole.qwen36.tt.batch_state import copy_state_rows

        if not self._batched_gdn_states or self._batched_capacity < 2:
            self.init_batched_slots(max(4, self._batched_capacity))
        bufs = self._ensure_b2_mtp_bufs()
        self._check_blocks(page_table_rows[:2])
        sparse = self._sparse_slots(positions[:2])
        qsa_key = self._batched_qsa_key([int(p) + 1 for p in positions[:2]], sparse)
        self._bind_batched_gdn_states(True)
        try:
            if use_trace and (bufs["v_trace_id"] is None or (self._qsa_enabled and bufs.get("qsa_key") != qsa_key)):
                if (
                    getattr(self, "_trace_captured", False)
                    or getattr(self, "_v2_trace_captured", False)
                    or getattr(self, "_v2s_trace_captured", False)
                    or getattr(self, "_v2g_trace_captured", False)
                    or getattr(self, "_v3_trace_captured", False)
                    or bool(getattr(self, "_batched_traces", None))
                    or bufs["v_trace_id"] is not None
                ):
                    self.release_traces()
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((4,), -1, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), bufs["pos4"])
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((2,), -1, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), bufs["d_pos2"])
                if qsa_key[0] and self._multi_sparse:
                    self._stage_split(bufs["v_split"], [-1] * 4, [False] * 4)
                    self._stage_split(bufs["d_split"], [-1] * 2, [False] * 2)
                wc = self._run_b2_mtp_verify_body(bufs, qsa_key)
                wd = self._run_b2_mtp_draft_body(bufs, mtp, qsa_key)
                ttnn.synchronize_device(self.device)
                for c in wc:
                    ttnn.deallocate(c)
                ttnn.deallocate(wd)
                vid = ttnn.begin_trace_capture(self.device, cq_id=0)
                try:
                    bufs["v_chunks"] = self._run_b2_mtp_verify_body(bufs, qsa_key)
                finally:
                    ttnn.end_trace_capture(self.device, vid, cq_id=0)
                bufs["v_trace_id"] = vid
                did = ttnn.begin_trace_capture(self.device, cq_id=0)
                try:
                    bufs["d_logits_rm"] = self._run_b2_mtp_draft_body(bufs, mtp, qsa_key)
                finally:
                    ttnn.end_trace_capture(self.device, did, cq_id=0)
                bufs["d_trace_id"] = did
                bufs["qsa_key"] = qsa_key
                bufs["rb_traces"] = {}
                # Copy live slot [0,1] into shadows first so rb_traces warmup is a 100% identity no-op!
                for (_layer, bat_rec, bat_conv), (s_rec, s_conv) in zip(self._batched_gdn_states, bufs["shadows"]):
                    copy_state_rows(bat_rec, s_rec, [0, 1], [0, 1])
                    copy_state_rows(bat_conv, s_conv, [0, 1], [0, 1])
                for mask_key, rslots in ((1, [0]), (2, [1]), (3, [0, 1])):
                    for (_layer, bat_rec, bat_conv), (s_rec, s_conv) in zip(self._batched_gdn_states, bufs["shadows"]):
                        copy_state_rows(s_rec, bat_rec, rslots, rslots)
                        copy_state_rows(s_conv, bat_conv, rslots, rslots)
                    ttnn.synchronize_device(self.device)
                    rid = ttnn.begin_trace_capture(self.device, cq_id=0)
                    try:
                        for (_layer, bat_rec, bat_conv), (s_rec, s_conv) in zip(self._batched_gdn_states, bufs["shadows"]):
                            copy_state_rows(s_rec, bat_rec, rslots, rslots)
                            copy_state_rows(s_conv, bat_conv, rslots, rslots)
                    finally:
                        ttnn.end_trace_capture(self.device, rid, cq_id=0)
                    bufs["rb_traces"][mask_key] = rid

            _prof = os.environ.get("QWEN4_PROFILE_STEP", "0") == "1"
            if _prof:
                _t0 = time.perf_counter()

            p0, p1 = int(positions[0]), int(positions[1])
            c0, c1 = int(cur_toks[0]), int(cur_toks[1])
            d0, d1 = int(draft_toks[0]), int(draft_toks[1])
            W = self._page_table_width
            pt0 = page_table_rows[0, :W].to(torch.int32)
            pt1 = page_table_rows[1, :W].to(torch.int32)
            pt4_t = torch.stack([pt0, pt0, pt1, pt1], dim=0).contiguous()
            pt2_t = torch.stack([pt0, pt1], dim=0).contiguous()

            rd0 = self._slot_rope_deltas.get(0, 0)
            rd1 = self._slot_rope_deltas.get(1, 0)
            rp0, rp1 = max(0, p0 + rd0), max(0, p1 + rd1)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([[c0, d0, c1, d1]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), bufs["tok4"])
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([p0, p0 + 1, p1, p1 + 1], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), bufs["pos4"])
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([[rp0, rp0 + 1, rp1, rp1 + 1]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), bufs["pos4_u32"])
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(pt4_t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), bufs["pt4"])
            if qsa_key[0] and self._multi_sparse:
                self._stage_split(bufs["v_split"], [p0, p0 + 1, p1, p1 + 1], [sparse[0], sparse[0], sparse[1], sparse[1]])

            if self.ple_table is not None:
                pe0 = self.ple_table.lookup(torch.tensor([[c0, d0]], dtype=torch.long), slot=1, update_cache=False).reshape(2, self.args.dim).to(torch.bfloat16)
                pe1 = self.ple_table.lookup(torch.tensor([[c1, d1]], dtype=torch.long), slot=2, update_cache=False).reshape(2, self.args.dim).to(torch.bfloat16)
                pe4 = torch.cat([pe0, pe1], dim=0).reshape(1, 1, 4, self.args.dim).contiguous()
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(pe4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), bufs["ple_emb4"])

            if self.layers[1].ple is not None:
                ring0 = self.layers[1].ple._slot_rings[0]
                ring1 = self.layers[1].ple._slot_rings[1]
                r0_t = torch.stack([ring0[0], ring0[1], ring1[0], ring1[1]], dim=1).unsqueeze(0).contiguous()
                r1_t = torch.stack([ring0[3], ring0[4], ring1[3], ring1[4]], dim=1).unsqueeze(0).contiguous()
                r2_t = torch.stack([ring0[6], ring0[7], ring1[6], ring1[7]], dim=1).unsqueeze(0).contiguous()
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(r0_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), bufs["ple_r0"])
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(r1_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), bufs["ple_r1"])
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(r2_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), bufs["ple_r2"])

            if _prof:
                _t1 = time.perf_counter()

            if use_trace:
                ttnn.execute_trace(self.device, bufs["v_trace_id"], cq_id=0, blocking=False)
                out_chunks = bufs["v_chunks"]
            else:
                out_chunks = self._run_b2_mtp_verify_body(bufs, qsa_key)

            if _prof:
                ttnn.synchronize_device(self.device)
                _t2 = time.perf_counter()

            logit_parts = [ttnn.to_torch(ch).reshape(4, -1) for ch in out_chunks]
            if not use_trace:
                for ch in out_chunks:
                    ttnn.deallocate(ch)
            logits4_bf16 = logit_parts[0][:, :self.args.vocab_size] if len(logit_parts) == 1 else torch.cat(logit_parts, dim=-1)[:, :self.args.vocab_size]
            hx4_cpu = ttnn.to_torch(bufs["hx4_out"]).to(torch.bfloat16).reshape(1, self.args.hc_count, 4, self.args.dim)
            gvn4_cpu = ttnn.to_torch(bufs["ple_gvn4"]).to(torch.bfloat16).reshape(1, self.args.hc_count, 4, self.args.dim) if self.layers[1].ple is not None else None

            if _prof:
                _t3 = time.perf_counter()

            emitted_list, accepted_list, next_toks, mtp_pos_list, next_pos_list, out_counts_next_list = [], [], [], [], [], []
            for s, (c_tok, d_tok, pos_s) in enumerate(((c0, d0, p0), (c1, d1, p1))):
                lg_cur = logits4_bf16[2 * s]
                lg_dft = logits4_bf16[2 * s + 1]
                if final_only_gens is not None and final_only_gens[s] is not None and specs is not None and specs[s] is not None:
                    # Slot s has remaining == 1 (final token)
                    from models.demos.blackhole.qwen4.sampled_mtp import (
                        build_processed_dist_from_raw, gumbel_enabled, sample_from_dist, sample_gumbel_exact_from_raw,
                    )
                    spec_s = specs[s]
                    p_set = prompt_sets[s] if prompt_sets is not None else None
                    o_cnt = output_counts_list[s] if output_counts_list is not None else None
                    if gumbel_enabled():
                        t0, _ = sample_gumbel_exact_from_raw(
                            lg_cur, spec_s, pos_s, prompt_set=p_set, output_counts=o_cnt, k_cand=64
                        )
                    else:
                        p0_ids, p0_probs, _ = build_processed_dist_from_raw(
                            lg_cur, spec_s, prompt_set=p_set, output_counts=o_cnt, k_cand=256
                        )
                        gen_s = final_only_gens[s]
                        gen_s = gen_s if isinstance(gen_s, torch.Generator) else None
                        u_f = float(torch.rand(1, generator=gen_s).item())
                        t0 = int(sample_from_dist(p0_ids, p0_probs, u_f))
                    em = [t0]
                    acc = 0
                    emitted_list.append(em)
                    accepted_list.append(acc)
                    next_toks.append(t0)
                    mtp_pos_list.append(pos_s)
                    next_pos_list.append(pos_s + 1)
                    out_counts_next_list.append(None)
                elif specs is not None and specs[s] is not None:
                    from models.demos.blackhole.qwen4.sampled_mtp import (
                        P_ACCEPT, P_RESIDUAL, P_SAMPLE,
                        build_processed_dist_from_raw, gumbel_enabled, philox_uniform,
                        sample_from_dist, sample_gumbel_exact_from_raw, speculative_accept_reject,
                    )
                    spec_s = specs[s]
                    p_set = prompt_sets[s] if prompt_sets is not None else None
                    o_cnt = output_counts_list[s] if output_counts_list is not None else None
                    _use_gumbel_s = gumbel_enabled()
                    if _use_gumbel_s:
                        t0, _ = sample_gumbel_exact_from_raw(
                            lg_cur, spec_s, pos_s, prompt_set=p_set, output_counts=o_cnt, k_cand=64
                        )
                        acc_bool = (int(d_tok) == int(t0))
                    else:
                        q_ids, q_probs = q_dists[s]
                        p0_ids, p0_probs, _ = build_processed_dist_from_raw(
                            lg_cur, spec_s, prompt_set=p_set, output_counts=o_cnt, k_cand=256
                        )
                        u_acc = philox_uniform(spec_s.seed, pos_s, P_ACCEPT)
                        u_res = philox_uniform(spec_s.seed, pos_s, P_RESIDUAL)
                        acc_bool, t0 = speculative_accept_reject(
                            int(d_tok), p0_ids, p0_probs, q_ids, q_probs, u_acc, u_res
                        )
                    oc_next = dict(o_cnt) if (o_cnt and spec_s.has_penalties) else ({} if spec_s.has_penalties else None)
                    if oc_next is not None:
                        oc_next[t0] = oc_next.get(t0, 0) + 1
                    if acc_bool:
                        if _use_gumbel_s:
                            t1, _ = sample_gumbel_exact_from_raw(
                                lg_dft, spec_s, pos_s + 1, prompt_set=p_set, output_counts=oc_next, k_cand=64
                            )
                        else:
                            p1_ids, p1_probs, _ = build_processed_dist_from_raw(
                                lg_dft, spec_s, prompt_set=p_set, output_counts=oc_next, k_cand=256
                            )
                            u_bonus = philox_uniform(spec_s.seed, pos_s + 1, P_SAMPLE)
                            t1 = sample_from_dist(p1_ids, p1_probs, u_bonus)
                        em = [t0, t1]
                        acc = 1
                        if oc_next is not None:
                            oc_next[t1] = oc_next.get(t1, 0) + 1
                    else:
                        em = [t0]
                        acc = 0
                    emitted_list.append(em)
                    accepted_list.append(acc)
                    next_toks.append(int(em[-1]))
                    mtp_pos_list.append(pos_s + acc)
                    next_pos_list.append(pos_s + len(em))
                    out_counts_next_list.append(oc_next)
                else:
                    t0 = int(lg_cur.argmax().item())
                    if final_only_gens is not None and final_only_gens[s] is not None:
                        acc = 0
                        em = [t0]
                    else:
                        t1 = int(lg_dft.argmax().item())
                        acc = int(t0 == d_tok)
                        em = [t0, t1] if acc else [t0]
                    emitted_list.append(em)
                    accepted_list.append(acc)
                    next_toks.append(em[-1])
                    mtp_pos_list.append(pos_s + acc)
                    next_pos_list.append(pos_s + len(em))
                    out_counts_next_list.append(None)

            if _prof:
                _t4 = time.perf_counter()

            # Selective GDN rollback ONLY for rejected slot(s) (traced when use_trace=True)
            rej_slots = [s for s in (0, 1) if accepted_list[s] == 0]
            if swap_rollback_bug:
                # Planted-bug hook: swap the two clients' shadow rollback state
                for (_layer, bat_rec, bat_conv), (s_rec, s_conv) in zip(self._batched_gdn_states, bufs["shadows"]):
                    copy_state_rows(s_rec, bat_rec, [1, 0], [0, 1])
                    copy_state_rows(s_conv, bat_conv, [1, 0], [0, 1])
            elif rej_slots:
                mask_key = (1 if 0 in rej_slots else 0) | (2 if 1 in rej_slots else 0)
                if use_trace and mask_key in bufs.get("rb_traces", {}):
                    ttnn.execute_trace(self.device, bufs["rb_traces"][mask_key], cq_id=0, blocking=False)
                else:
                    for (_layer, bat_rec, bat_conv), (s_rec, s_conv) in zip(self._batched_gdn_states, bufs["shadows"]):
                        copy_state_rows(s_rec, bat_rec, rej_slots, rej_slots)
                        copy_state_rows(s_conv, bat_conv, rej_slots, rej_slots)

            if _prof:
                ttnn.synchronize_device(self.device)
                _t5 = time.perf_counter()

            for s, (c_tok, d_tok) in enumerate(((c0, d0), (c1, d1))):
                acc = accepted_list[s]
                if sparse[s]:
                    self._slot_index_upto[s] = (p0, p1)[s] + 1 + int(bool(acc))
                if self.layers[1].ple is not None and gvn4_cpu is not None:
                    ring_s = self.layers[1].ple._slot_rings[s]
                    if acc:
                        ring_s[:-2] = ring_s[2:].clone()
                        ring_s[-2] = gvn4_cpu[0, :, 2 * s, :]
                        ring_s[-1] = gvn4_cpu[0, :, 2 * s + 1, :]
                    else:
                        ring_s[:-1] = ring_s[1:].clone()
                        ring_s[-1] = gvn4_cpu[0, :, 2 * s, :]
                if self.ple_table is not None:
                    toks_commit = [c_tok, d_tok] if acc else [c_tok]
                    self.ple_table.compute_ngram_ids(torch.tensor([toks_commit], dtype=torch.long), slot=s + 1, update_cache=True)

            # Batched B=2 MTP draft pass
            sel_hx2 = torch.stack([hx4_cpu[0, :, 0 + accepted_list[0], :], hx4_cpu[0, :, 2 + accepted_list[1], :]], dim=1).unsqueeze(0).contiguous()
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([next_toks], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), bufs["d_tok2"])
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor(mtp_pos_list, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), bufs["d_pos2"])
            mtp_rpos_list = [max(0, mtp_pos_list[0] + rd0), max(0, mtp_pos_list[1] + rd1)]
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([mtp_rpos_list], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), bufs["d_pos2_u32"])
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(pt2_t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), bufs["d_pt2"])
            if qsa_key[0] and self._multi_sparse:
                self._stage_split(bufs["d_split"], mtp_pos_list, sparse)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(sel_hx2, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), bufs["d_hx2"])

            if use_trace:
                ttnn.execute_trace(self.device, bufs["d_trace_id"], cq_id=0, blocking=False)
                d_rm = bufs["d_logits_rm"]
            else:
                d_rm = self._run_b2_mtp_draft_body(bufs, mtp, qsa_key)
            d_logits2 = ttnn.to_torch(d_rm).reshape(2, -1).contiguous()
            if not use_trace:
                ttnn.deallocate(d_rm)

            if _prof:
                _t6 = time.perf_counter()

            next_drafts, next_q_dists = [], []
            for s in (0, 1):
                if specs is not None and specs[s] is not None:
                    from models.demos.blackhole.qwen4.sampled_mtp import (
                        P_DRAFT, build_processed_dist_from_raw, gumbel_enabled,
                        philox_uniform, sample_from_dist, sample_gumbel_exact_from_raw,
                    )
                    p_set = prompt_sets[s] if prompt_sets is not None else None
                    if gumbel_enabled():
                        nd, _ = sample_gumbel_exact_from_raw(
                            d_logits2[s], specs[s], next_pos_list[s],
                            prompt_set=p_set, output_counts=out_counts_next_list[s], k_cand=64,
                        )
                        next_drafts.append(int(nd))
                        next_q_dists.append((torch.tensor([nd], dtype=torch.int64), torch.ones(1, dtype=torch.float32)))
                    else:
                        q_ids, q_probs, _ = build_processed_dist_from_raw(
                            d_logits2[s], specs[s], prompt_set=p_set, output_counts=out_counts_next_list[s], k_cand=256
                        )
                        u_d = philox_uniform(specs[s].seed, next_pos_list[s], P_DRAFT)
                        next_drafts.append(int(sample_from_dist(q_ids, q_probs, u_d)))
                        next_q_dists.append((q_ids, q_probs))
                else:
                    next_drafts.append(int(d_logits2[s].argmax().item()))
                    next_q_dists.append(None)

            if _prof:
                _t7 = time.perf_counter()
                st = getattr(self, "_prof_b2_mtp", None)
                if st is None:
                    st = self._prof_b2_mtp = []
                st.append((
                    (_t1 - _t0) * 1000, (_t2 - _t1) * 1000, (_t3 - _t2) * 1000,
                    (_t4 - _t3) * 1000, (_t5 - _t4) * 1000, (_t6 - _t5) * 1000,
                    (_t7 - _t6) * 1000, (_t7 - _t0) * 1000,
                ))
                if len(st) % 32 == 0:
                    import statistics
                    rows = st[-32:]
                    meds = [round(statistics.median(r[i] for r in rows), 3) for i in range(8)]
                    print(
                        f"[PROF_B2_MTP n={len(st)}] stage={meds[0]}ms v_dev={meds[1]}ms rd={meds[2]}ms "
                        f"acc_samp={meds[3]}ms rb={meds[4]}ms draft={meds[5]}ms d_samp={meds[6]}ms total={meds[7]}ms",
                        flush=True,
                    )

            extra = {}
            if return_logits:
                extra["logits4"] = logits4_bf16.float()
            if return_draft_logits:
                extra["d_logits2"] = d_logits2.float()
            return emitted_list, accepted_list, next_drafts, next_q_dists, extra
        finally:
            self._bind_batched_gdn_states(False)
