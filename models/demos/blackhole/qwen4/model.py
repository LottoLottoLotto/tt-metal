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
from models.demos.blackhole.qwen4.hyper_connection import Qwen4HyperConnection
from models.demos.blackhole.qwen4.layer import Qwen4DecoderLayer
from models.demos.blackhole.qwen4.lm_head import Qwen4FastLMHead
from models.demos.blackhole.qwen4.ple import HostNGramTable
from models.demos.blackhole.qwen4.weight_mapping import LazyQwen4MoeStateDict


class Qwen4Transformer:
    """Single-P150 Qwen4-35B-A3B model supporting prefill + autoregressive decode."""

    def __init__(
        self,
        device,
        args: Qwen4ModelArgs,
        state_dict=None,
        ple_table: HostNGramTable | None = None,
        native_experts_dir: str | Path | None = None,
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
        # Decoder layers
        self.layers: list[Qwen4DecoderLayer] = []
        for idx in range(args.n_layers):
            layer = Qwen4DecoderLayer(
                device, args, state_dict, idx, tensor_cache_path=self.cache_path, hc_weight_dtype=hc_tt_dtype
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
        self._v2s_trace_s1_id = None
        self._v2s_trace_s2_id = None
        self._v2s_s1_out = None
        self._v2s_acc_i32 = None
        self._v2s_next_tok_u32 = None
        self._v2s_mtp_pos_u32 = None
        self._v2s_mtp_pos_i32 = None
        self._v2s_draft_logits = None
        self._last_prefill_draft_logits = None

        self.seq_pos = 0
        print(
            f"[Qwen4] Model ready ({lm_head_mode} LM head, paged_kv={use_paged_attention}) in {time.time() - t0:.1f}s",
            flush=True,
        )

    def _allocate_paged_kv_caches(self, num_blocks: int | None = None):
        """Allocate paged KV caches [num_blocks, n_kv_heads, block_size, head_dim] for all full-attention layers."""
        seq_blocks = (self.args.max_seq_len + self.kv_block_size - 1) // self.kv_block_size
        pt_width = ((seq_blocks + 7) // 8) * 8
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
                self._paged_kv_caches.append((k_cache, v_cache))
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

    def allocate_kv_caches(self, kv_cache_shape):
        """Allocate paged KV caches sized from vLLM's kv_cache_shape (includes reserved block 0)."""
        num_blocks = int(kv_cache_shape[0])
        if self._paged_kv_caches and self._num_kv_blocks == num_blocks:
            return self._paged_kv_caches
        self._allocate_paged_kv_caches(num_blocks=num_blocks)
        return self._paged_kv_caches

    def set_page_table_row(self, page_table_row: torch.Tensor) -> None:
        """Update live paged-KV page tables from vLLM scheduler's block indices."""
        row = torch.as_tensor(page_table_row, dtype=torch.int32, device="cpu").reshape(-1)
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
            self._trace_captured = False
        if getattr(self, "_v3_trace_captured", False):
            if getattr(self, "_v3_trace_id", None) is not None:
                ttnn.release_trace(self.device, self._v3_trace_id)
                self._v3_trace_id = None
            self._v3_trace_captured = False
        if getattr(self, "_v2s_trace_captured", False):
            for attr in ("_v2s_trace_s1_id", "_v2s_trace_s2_id"):
                tid = getattr(self, attr, None)
                if tid is not None:
                    ttnn.release_trace(self.device, tid)
                    setattr(self, attr, None)
            self._v2s_trace_captured = False

    def reset(self):
        self.seq_pos = 0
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
        return {
            "gdn_rec": gdn_rec,
            "gdn_conv": conv_cpu,
            "ple_snap": ple_snap,
            "ple_ctx": ple_ctx,
        }, nbytes

    def restore_resume_state(self, payload: dict, start_pos: int, skip_gdn_layer: int | None = None) -> None:
        """Restore non-KV model state in-place (preserving device addresses for Metal traces)."""
        self.seq_pos = int(start_pos)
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
    ) -> torch.Tensor:
        """Prefill prompt token IDs [1, T] or [T] -> returns last-token logits [vocab_size] FP32.

        Automatically chunks prompts longer than `chunk_size` (default 2048, multiple of
        kv_block_size=64) to bound GDN L1 + MoE routing memory and reuse compiled 2K kernels.
        When `start_pos > 0`, assumes model state has been restored to `start_pos` (a multiple
        of `chunk_size`) and prefills only `input_ids[:, start_pos:T]` with identical chunking.
        """
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        T = int(input_ids.shape[1])
        start_pos = int(start_pos)
        if start_pos < 0 or start_pos >= T:
            raise ValueError(f"Invalid start_pos={start_pos} for T={T}")
        if start_pos > 0 and (start_pos % chunk_size != 0):
            raise ValueError(f"start_pos={start_pos} must be a multiple of chunk_size={chunk_size}")
        tail_T = T - start_pos

        # Release active decode traces before long eager prefill so TT-Metal's allocator
        # never overlaps prefill buffers with live trace buffers (recapture takes ~15 ms).
        if tail_T > 256 and (
            getattr(self, "_v2_trace_captured", False)
            or getattr(self, "_trace_captured", False)
            or getattr(self, "_v3_trace_captured", False)
            or getattr(self, "_v2s_trace_captured", False)
        ):
            self.release_traces()

        if (start_pos == 0 and T <= chunk_size) or not self.use_paged_attention:
            if ple_embeddings_cpu is None and self.ple_table is not None:
                ple_embeddings_cpu = self.ple_table.lookup(input_ids[:, start_pos:T], slot=0, update_cache=True)
            return self._prefill_single_chunk(
                input_ids[:, start_pos:T],
                ple_embeddings_cpu=ple_embeddings_cpu,
                diag_norms=diag_norms,
                mtp=mtp,
                is_last=True,
                next_tok_for_mtp=None,
            )

        logits = None
        for s0 in range(start_pos, T, chunk_size):
            s1 = min(s0 + chunk_size, T)
            is_last = (s1 == T)
            sub_ids = input_ids[:, s0:s1]
            if ple_embeddings_cpu is not None:
                p0, p1 = s0 - start_pos, s1 - start_pos
                sub_ple = ple_embeddings_cpu[:, p0:p1, :] if ple_embeddings_cpu.ndim == 3 else ple_embeddings_cpu[p0:p1]
            elif self.ple_table is not None:
                # Per-chunk PLE lookup keeps self.ple_table._context[0] exact at every chunk boundary s1!
                sub_ple = self.ple_table.lookup(sub_ids, slot=0, update_cache=True)
            else:
                sub_ple = None
            next_tok = int(input_ids[0, s1].item()) if not is_last else None
            logits = self._prefill_single_chunk(
                sub_ids,
                ple_embeddings_cpu=sub_ple,
                diag_norms=diag_norms if is_last else None,
                mtp=mtp,
                is_last=is_last,
                next_tok_for_mtp=next_tok,
            )
            if not is_last and snapshot_cb is not None and (s1 % chunk_size == 0):
                snapshot_cb(s1)
        return logits

    def _prefill_single_chunk(
        self,
        input_ids: torch.Tensor,
        ple_embeddings_cpu: torch.Tensor | None = None,
        diag_norms: list[float] | None = None,
        mtp=None,
        is_last: bool = True,
        next_tok_for_mtp: int | None = None,
    ) -> torch.Tensor | None:
        T = int(input_ids.shape[1])

        # Embed on CPU and broadcast to 4-stream [1, 4, pad_T, 2048]
        emb = self.embed_weight_cpu[input_ids[0].long()]  # [T, 2048]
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

        # RoPE cos/sin for positions [seq_pos .. seq_pos + pad_T) (safely zero-pad past max_seq_len)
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
            if chunk_start == 0:
                chunk_pt = self._page_table
            else:
                blk_off = chunk_start // self.kv_block_size
                shifted = torch.zeros_like(self._page_table_cpu)
                rem = self._page_table_width - blk_off
                if rem > 0:
                    shifted[:, :rem] = self._page_table_cpu[:, blk_off:]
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

        for layer in self.layers:
            hyper_x = layer.forward(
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
            )
            if diag_norms is not None:
                last_v = ttnn.to_torch(hyper_x)[0, :, T - 1, :].float()
                diag_norms.append(float(last_v.norm()))

        logits = None
        if is_last:
            # Slice the last valid token [T - 1] across all 4 streams -> [1, 4, 1, 2048]
            last_hyper = ttnn.slice(
                hyper_x,
                [0, 0, T - 1, 0],
                [1, self.args.hc_count, T, self.args.dim],
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

            if getattr(self, "_last_prefill_hyper", None) is not None:
                ttnn.deallocate(self._last_prefill_hyper)
            self._last_prefill_hyper = ttnn.clone(last_hyper, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            h_last, _ = self.final_mixer.mix(last_hyper)
            ttnn.deallocate(last_hyper)

            logits = self._compute_logits_cpu(h_last)
            ttnn.deallocate(h_last)

        self._last_prefill_draft = None
        if mtp is not None:
            next_tok = int(logits.argmax()) if is_last else int(next_tok_for_mtp)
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
            )
            ttnn.deallocate(mtp_emb_tt)
            if is_last:
                last_mtp_h = ttnn.slice(
                    mtp_h,
                    [0, 0, T - 1, 0],
                    [1, 1, T, self.args.dim],
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )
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
        return logits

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
        self._dec_ple_emb1 = ttnn.from_torch(
            torch.zeros(1, 1, 1, self.args.dim, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=L1,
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
        hx = ttnn.concat([emb_4d] * self.args.hc_count, dim=1, memory_config=L1)
        ttnn.deallocate(emb_4d)

        pos_u32 = ttnn.typecast(self._dec_pos1, ttnn.uint32)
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
            hx_ple = self.layers[1].ple.forward_traced_v1_ondevice(hx, self._dec_ple_emb1, self._dec_zero_i32)
            ttnn.deallocate(hx)
            hx = hx_ple

        # Layers 1..39 with fused combine_and_rmsnorm -> mix_from_hn across layer boundaries
        hn_next = None
        n_layers = len(self.layers)
        for idx in range(1, n_layers):
            next_hc = self.layers[idx + 1].attn_hc if idx + 1 < n_layers else None
            hx, hn_next = self.layers[idx].decode_one_fused(
                hx, cos1, sin1, pos_1d, self._page_table, hn_in=hn_next, next_attn_hc=next_hc,
            )
        ttnn.deallocate(cos1); ttnn.deallocate(sin1)

        h_last, _ = self.final_mixer.mix(hx)
        ttnn.deallocate(hx)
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

            if return_token_only not in warmed:
                # First call for this mode: run unified body eagerly once to populate
                # the program cache before trace capture (executes real token, no extra state mutation).
                h_last_w, chunks_w = self._run_unified_m1_body(on_device_argmax=return_token_only)
                ttnn.synchronize_device(self.device)
                warmed.add(return_token_only)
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

            if not self._trace_captured or self._trace_on_device_argmax != return_token_only:
                if self._trace_captured and self._trace_b_id is not None:
                    ttnn.release_trace(self.device, self._trace_b_id)
                    self._trace_b_id = None
                    self._trace_captured = False
                self._trace_on_device_argmax = return_token_only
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

        cos_t = self.rope.cos_cpu[self.seq_pos : self.seq_pos + 1].unsqueeze(0).to(torch.bfloat16).contiguous()
        sin_t = self.rope.sin_cpu[self.seq_pos : self.seq_pos + 1].unsqueeze(0).to(torch.bfloat16).contiguous()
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
        ttnn.deallocate(hyper_x)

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
        self._cos_dev = ttnn.from_torch(
            self.rope.cos_cpu.to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._sin_dev = ttnn.from_torch(
            self.rope.sin_cpu.to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._v2_tokens = ttnn.from_torch(
            torch.zeros((1, 2), dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._v2_pos2 = ttnn.from_torch(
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
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=L1,
        )
        self._v2_ple_conv_x = ttnn.from_torch(
            torch.zeros(1, self.args.hc_count, 2, self.args.dim, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM,
        )
        num_blocks = max(1, (self.args.max_seq_len + self.kv_block_size - 1) // self.kv_block_size)
        pt2 = torch.arange(num_blocks, dtype=torch.int32).unsqueeze(0).repeat(2, 1).contiguous()
        self._v2_page_table = ttnn.from_torch(
            pt2, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._v2_hyper_in = self._v2_tokens  # sentinel for init check
        ttnn.synchronize_device(self.device)

    def _stage_v2_inputs(self, cur_tok: int, draft_tok: int, ple_emb2: torch.Tensor | None):
        pos = self.seq_pos
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.tensor([[cur_tok, draft_tok]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v2_tokens,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.tensor([[pos, pos + 1]], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v2_pos2,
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
            hx = ttnn.concat([emb2] * self.args.hc_count, dim=1, memory_config=L1)
            ttnn.deallocate(emb2)
            pos2_u32 = ttnn.typecast(self._v2_pos2, ttnn.uint32)
            cos2 = ttnn.embedding(pos2_u32, self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            sin2 = ttnn.embedding(pos2_u32, self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(pos2_u32)
            pos2_1d = ttnn.reshape(self._v2_pos2, [2])

            # 2. Target L0 -> 100% on-device PLE -> L1..L39 (with 78x fused hc_combine_rmsnorm!)
            hx, c0 = self.layers[0].verify_two(hx, cos2, sin2, pos2_1d, self._v2_page_table)
            ple_x0, ple_x1 = None, None
            if self.layers[1].ple is not None and ple_emb2 is not None:
                hx_ple, ple_x0, ple_x1 = self.layers[1].ple.forward_traced_v2_ondevice(hx, self._v2_ple_emb)
                ttnn.deallocate(hx)
                hx = hx_ple
            cands = [(self.layers[0], c0)]
            hn_cur = None
            n_layers = len(self.layers)
            for idx in range(1, n_layers):
                nxt_hc = self.layers[idx + 1].attn_hc if (idx + 1) < n_layers else None
                hx, ci, hn_cur = self.layers[idx].verify_two(
                    hx, cos2, sin2, pos2_1d, self._v2_page_table, hn_in=hn_cur, next_attn_hc=nxt_hc
                )
                cands.append((self.layers[idx], ci))
            ttnn.deallocate(cos2); ttnn.deallocate(sin2)

            # 3. Final mixer (exact FP32-acc matmul for zero KL delta!) + full 248K LM head + TileArgmax + FusedCommitAll
            h_last, _ = self.final_mixer.mix(hx)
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
            ttnn.deallocate(hx)

            mtp_emb_3d = ttnn.embedding(next_tok_u32, self._embed_dev, layout=ttnn.TILE_LAYOUT, memory_config=L1)
            mtp_emb = ttnn.reshape(mtp_emb_3d, [1, 1, 1, self.args.dim])
            ttnn.deallocate(next_tok_u32)
            mtp_cos = ttnn.embedding(mtp_pos_u32, self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            mtp_sin = ttnn.embedding(mtp_pos_u32, self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(mtp_pos_u32)

            draft_h = mtp.forward_hidden(
                mtp_emb, sel_hyper, mtp_cos, mtp_sin,
                mode="decode", valid_len=1, position_tensor=mtp_pos_1d, page_table=self._page_table,
            )
            ttnn.deallocate(mtp_emb); ttnn.deallocate(sel_hyper); ttnn.deallocate(mtp_pos_1d)
            ttnn.deallocate(mtp_cos); ttnn.deallocate(mtp_sin)

            # Fast 93K-vocab draft LM head (3 chunks instead of 8 -> 2.7x faster!)
            draft_u32 = self.lm_head.forward_argmax_draft_device(draft_h, num_chunks=3)
            ttnn.deallocate(draft_h)
            draft_i32 = ttnn.reshape(ttnn.typecast(draft_u32, ttnn.int32), [1, 1])
            ttnn.deallocate(draft_u32)

            out4 = ttnn.concat([targets_i32, accepted, draft_i32], dim=1)  # [1, 4] int32
            ttnn.copy(out4, self._v2_out4)
            ttnn.deallocate(out4); ttnn.deallocate(targets_i32); ttnn.deallocate(accepted); ttnn.deallocate(draft_i32)

        _prof = os.environ.get("QWEN4_PROFILE_V2") == "1"
        if use_trace and not self._v2_trace_captured:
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
        use_trace: bool = True,
    ) -> tuple[list[int], int, int, torch.Tensor, torch.Tensor]:
        """Exact lossless sampled MTP-1 (J2/J3): Trace S1 (M=2 target + logits) -> Host Leviathan
        accept/reject/bonus -> Trace S2 (GDN/PLE commit + MTP-1 draft logits) -> Host draft sample.

        Returns (emitted_tokens, accepted_0_or_1, next_draft, next_q_ids, next_q_probs).
        """
        from .sampled_mtp import (
            P_ACCEPT,
            P_DRAFT,
            P_RESIDUAL,
            P_SAMPLE,
            build_processed_dist_from_raw,
            philox_uniform,
            sample_from_dist,
            speculative_accept_reject,
        )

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
            hx = ttnn.concat([emb2] * self.args.hc_count, dim=1, memory_config=L1)
            ttnn.deallocate(emb2)
            pos2_u32 = ttnn.typecast(self._v2_pos2, ttnn.uint32)
            cos2 = ttnn.embedding(pos2_u32, self._cos_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            sin2 = ttnn.embedding(pos2_u32, self._sin_dev, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
            ttnn.deallocate(pos2_u32)
            pos2_1d = ttnn.reshape(self._v2_pos2, [2])

            hx, c0 = self.layers[0].verify_two(hx, cos2, sin2, pos2_1d, self._v2_page_table)
            ple_x0, ple_x1 = None, None
            if self.layers[1].ple is not None and ple_emb2 is not None:
                hx_ple, ple_x0, ple_x1 = self.layers[1].ple.forward_traced_v2_ondevice(hx, self._v2_ple_emb)
                ttnn.deallocate(hx)
                hx = hx_ple
            cands = [(self.layers[0], c0)]
            hn_cur = None
            n_layers = len(self.layers)
            for idx in range(1, n_layers):
                nxt_hc = self.layers[idx + 1].attn_hc if (idx + 1) < n_layers else None
                hx, ci, hn_cur = self.layers[idx].verify_two(
                    hx, cos2, sin2, pos2_1d, self._v2_page_table, hn_in=hn_cur, next_attn_hc=nxt_hc
                )
                cands.append((self.layers[idx], ci))
            ttnn.deallocate(cos2)
            ttnn.deallocate(sin2)

            h_last, _ = self.final_mixer.mix(hx)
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

            draft_h = mtp.forward_hidden(
                mtp_emb, sel_hyper, mtp_cos, mtp_sin,
                mode="decode", valid_len=1, position_tensor=self._v2s_mtp_pos_i32, page_table=self._page_table,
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

        # Execute Trace S1 (or capture on first traced call)
        if use_trace and not self._v2s_trace_captured:
            self._v2s_trace_s1_id = ttnn.begin_trace_capture(self.device, cq_id=0)
            self._v2s_s1_out = _run_s1()
            ttnn.end_trace_capture(self.device, self._v2s_trace_s1_id, cq_id=0)
            ttnn.execute_trace(self.device, self._v2s_trace_s1_id, cq_id=0, blocking=False)
        elif use_trace:
            ttnn.execute_trace(self.device, self._v2s_trace_s1_id, cq_id=0, blocking=False)
        else:
            self._v2s_s1_out = _run_s1()

        hx_d, ple_x0_d, ple_x1_d, cands, logits2_d = self._v2s_s1_out
        logits2_cpu = ttnn.to_torch(logits2_d)[0, 0, :, : self.args.vocab_size]  # [2, V] BF16

        # Host exact Leviathan speculative sampling
        pos = int(self.seq_pos)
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
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.tensor([[mtp_pos]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v2s_mtp_pos_u32,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.tensor([mtp_pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
            self._v2s_mtp_pos_i32,
        )

        # Execute Trace S2 (or capture on first traced call)
        if use_trace and not self._v2s_trace_captured:
            self._v2s_trace_s2_id = ttnn.begin_trace_capture(self.device, cq_id=0)
            _run_s2(hx_d, ple_x0_d, ple_x1_d, cands)
            ttnn.end_trace_capture(self.device, self._v2s_trace_s2_id, cq_id=0)
            ttnn.execute_trace(self.device, self._v2s_trace_s2_id, cq_id=0, blocking=False)
            self._v2s_trace_captured = True
        elif use_trace:
            ttnn.execute_trace(self.device, self._v2s_trace_s2_id, cq_id=0, blocking=False)
        else:
            _run_s2(hx_d, ple_x0_d, ple_x1_d, cands)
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
        next_q_ids, next_q_probs, _ = build_processed_dist_from_raw(
            draft_logits_cpu, spec, prompt_set=prompt_set, output_counts=out_counts_next, k_cand=256
        )
        next_pos = pos + (2 if accepted else 1)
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
        num_blocks = max(1, (self.args.max_seq_len + self.kv_block_size - 1) // self.kv_block_size)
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
