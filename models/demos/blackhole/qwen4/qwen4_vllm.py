"""vLLM-compatible wrapper (`Qwen4ForCausalLM`) for Qwen/Qwen4-35B-A3B on a single Blackhole P150.

Supports:
  - Mixed BFP4/BFP8 precision (Clip-Search BFP4 routed experts + BFP8 dense/HC/PLE + `bfp4:ram` LM head)
  - Lossless BF16 Host-RAM PLE N-gram table (40.96 GB in Host RAM, 0 B P150 DRAM)
  - Fused native L1 sigmoid GDN + 4 fused C++ Hyper-Connection kernels
  - Unified single-trace `Trace AB` + pre-captured `Trace C` MTP-1 speculative decoding (85+ tok/s)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Optional

from loguru import logger
import torch
import ttnn

from models.demos.blackhole.qwen4.config import Qwen4ModelArgs
from models.demos.blackhole.qwen4.model import Qwen4Transformer
from models.demos.blackhole.qwen4.mtp import Qwen4MTPDrafter, load_qwen4_mtp_state_dict
from models.demos.blackhole.qwen4.ple import HostNGramTable

_BLOCK_SIZE = 64


class Qwen4ForCausalLM:
    """vLLM TT-plugin model wrapper for Qwen/Qwen4-35B-A3B on Blackhole P150."""

    model_capabilities = {
        "supports_prefix_caching": True,
        "exact_prefix_resume": True,
        "supports_async_decode": False,
        "supports_sample_on_device": False,
        "supports_greedy_only_sample_on_device": True,
        "supports_sampled_speculation": True,
    }

    @classmethod
    def get_max_tokens_all_users(
        cls,
        model_name: str,
        num_devices: int,
        tt_data_parallel: int,
        max_model_len: int,
        max_num_seqs: int,
    ) -> int:
        # Enlarged BFP8 paged-KV pool for multi-session prefix reuse (default 8,192 blocks = 524,288 tokens = 4x 131K).
        default_blocks = 8192 if int(max_model_len) >= 131072 else max(4 * ((int(max_model_len) + _BLOCK_SIZE - 1) // _BLOCK_SIZE), 2048)
        kv_blocks = int(os.environ.get("QWEN4_KV_NUM_BLOCKS", str(min(default_blocks, 8192))))
        min_blocks = (int(max_model_len) + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        kv_blocks = max(kv_blocks, min_blocks)
        return kv_blocks * _BLOCK_SIZE

    def __init__(
        self,
        model: Optional[Qwen4Transformer] = None,
        args: Optional[Qwen4ModelArgs] = None,
        mesh_device=None,
        mtp: Optional[Qwen4MTPDrafter] = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ):
        self.model = [model] if model is not None else []
        self.model_args = [args] if args is not None else []
        self.mesh_device = mesh_device
        self.mtp = mtp
        self._mtp_compiled = False
        self._mtp_traces_captured = False
        self._fast_topk_enabled = os.environ.get("QWEN4_FAST_TOPK_SAMPLER", "1") == "1"
        self._fast_topk_k = int(os.environ.get("QWEN4_TOPK_SAMPLER_K", "256"))
        self._last_topk_payload = None
        self._topk_sentinel = torch.zeros((1, 1, 1), dtype=torch.float32)
        self._last_draft_dist = None
        self._pending_zero_mtp_blocks: set[int] = set()
        self._active_req_mtp_blocks: set[int] = set()
        if mtp is not None:
            from vllm_tt_plugin.prefix_resume import REGISTRY

            REGISTRY.register_block_callback(self._queue_zero_mtp_blocks)

    def _queue_zero_mtp_blocks(self, block_ids: list[int]) -> None:
        for b in block_ids:
            if b > 0:
                self._pending_zero_mtp_blocks.add(int(b))

    def _drain_zero_mtp_blocks(self) -> int:
        if self.mtp is None or not self._pending_zero_mtp_blocks:
            return 0
        ids = sorted(self._pending_zero_mtp_blocks)
        self._pending_zero_mtp_blocks.clear()
        return self.mtp.zero_kv_blocks(ids)

    # vLLM ModelRegistry text-generation protocol stubs (execution goes through TTModelRunner).
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TTModelRunner uses prefill_forward/decode_forward")

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TTModelRunner uses prefill_forward/decode_forward")

    def compute_logits(self, hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
        raise NotImplementedError("TTModelRunner uses prefill_forward/decode_forward")

    @classmethod
    def get_kv_cache_spec(cls, vllm_config):
        from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        cache_config.block_size = _BLOCK_SIZE
        dtype = model_config.dtype if cache_config.cache_dtype == "auto" else STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]
        return {
            "qwen4_kv": FullAttentionSpec(
                block_size=_BLOCK_SIZE,
                num_kv_heads=model_config.get_num_kv_heads(vllm_config.parallel_config),
                head_size=model_config.get_head_size(),
                dtype=dtype,
                sliding_window=None,
            )
        }

    @classmethod
    def initialize_vllm_model(
        cls,
        hf_config,
        mesh_device,
        max_batch_size: int = 1,
        max_seq_len: int = 8192,
        tt_data_parallel: int = 1,
        optimizations=None,
        **kwargs,
    ):
        if int(max_batch_size) != 1:
            raise ValueError(
                f"Qwen4ForCausalLM only supports max_num_seqs=1 (single-sequence runtime), got max_batch_size={max_batch_size}"
            )
        os.environ.setdefault("QWEN_GDN_OUTPUT_GATE_SIGMOID", "1")
        os.environ.setdefault("QWEN36_MOE_ROUTING", "parallel")
        # Default to Host-RAM loading of the 20.8 GB INT8 n-gram table (QWEN4_PLE_MMAP=0).
        # Opt-in QWEN4_PLE_MMAP=1 for NVMe-mmap loading.
        os.environ.setdefault("QWEN4_PLE_MMAP", "0")

        logger.info("[Qwen4 vLLM] Precision profile='default' (all-non-MoE BFP8 + 131K GPTQ BFP4 routed experts + BFP4 shared/MTP experts)")

        raw_ckpt = (
            os.environ.get("MODEL_WEIGHTS_DIR")
            or os.environ.get("HF_MODEL")
            or getattr(hf_config, "_name_or_path", None)
        )
        if not raw_ckpt:
            raise ValueError("Qwen4ForCausalLM requires MODEL_WEIGHTS_DIR, HF_MODEL, or hf_config._name_or_path to be set")
        ckpt_dir = Path(raw_ckpt)
        native_experts = os.environ.get("QWEN4_NATIVE_EXPERTS")
        if native_experts is None:
            for cand in ("experts_bfp4_gptq_131k", "experts_bfp4_gptq"):
                if (ckpt_dir.parent / cand).is_dir():
                    native_experts = str(ckpt_dir.parent / cand)
                    break
        tensor_cache = os.environ.get("QWEN4_TENSOR_CACHE")
        if tensor_cache is None and (ckpt_dir.parent / "tensor_cache").is_dir():
            tensor_cache = str(ckpt_dir.parent / "tensor_cache")

        lm_head_mode = os.environ.get("QWEN4_LM_HEAD_MODE", "bfp8")
        hc_dtype = os.environ.get("QWEN4_HC_DTYPE", "bfp8")

        args = Qwen4ModelArgs(ckpt_dir, max_seq_len=max_seq_len)
        ple_table = HostNGramTable(ckpt_dir, eos_token_id=args.eos_token_id)

        model = Qwen4Transformer(
            mesh_device,
            args,
            ple_table=ple_table,
            native_experts_dir=native_experts,
            tensor_cache_path=tensor_cache,
            lm_head_mode=lm_head_mode,
            hc_dtype=hc_dtype,
            use_paged_attention=True,
            kv_block_size=_BLOCK_SIZE,
            defer_kv_alloc=True,
        )

        mtp = None
        if os.environ.get("QWEN4_MTP", "1") == "1" and max_batch_size == 1:
            mtp_sd = load_qwen4_mtp_state_dict(ckpt_dir, native_experts_dir=native_experts)
            mtp = Qwen4MTPDrafter(
                mesh_device,
                args,
                mtp_sd,
                tensor_cache_path=tensor_cache,
                use_paged_attention=True,
                kv_block_size=_BLOCK_SIZE,
                defer_kv_alloc=True,
            )
            logger.info("[Qwen4 vLLM] MTP-1 speculative drafter enabled")

        from vllm_tt_plugin.prefix_resume import REGISTRY

        max_snaps = int(os.environ.get("QWEN4_PREFIX_MAX_SNAPSHOTS", "32"))
        REGISTRY.configure(
            align=2048,
            block_size=_BLOCK_SIZE,
            max_snapshots=max_snaps,
            fork_hints=True,
            lookahead_tokens=(1 if mtp is not None else 0),
        )
        return cls(model, args, mesh_device, mtp=mtp)

    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        caches = self.model[0].allocate_kv_caches(kv_cache_shape)
        if self.mtp is not None:
            self.mtp.allocate_kv_caches(kv_cache_shape)
        logger.info(
            f"[VERIFY_OP] Qwen4ForCausalLM.allocate_kv_cache allocated {int(kv_cache_shape[0])} blocks "
            f"(shape={tuple(int(x) for x in kv_cache_shape)}, mtp={self.mtp is not None})"
        )
        return caches

    def delete_kv_cache(self):
        pass

    def mtp_available(self) -> bool:
        return self.mtp is not None

    def mtp_warmup(self, page_table_width: int = 128, capture: bool = True):
        if self.mtp is None:
            return
        if not capture and self._mtp_compiled:
            return
        if capture and self._mtp_traces_captured:
            return
        model = self.model[0]
        # Phase 1 (compile): warm all fixed prefill buckets + eager MTP paths once.
        if not self._mtp_compiled:
            for _b in (128, 256, 512, 1024, 1280, 1536, 1792, 2048):
                if model.args.max_seq_len >= _b:
                    model.reset()
                    self.mtp.reset()
                    model.prefill(torch.ones((1, _b), dtype=torch.long), mtp=self.mtp)
                    ttnn.synchronize_device(model.device)
            model.reset()
            self.mtp.reset()
            dummy_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            logits = model.prefill(dummy_ids, mtp=self.mtp)
            tok0 = int(logits.argmax())
            draft0 = int(model._last_prefill_draft)
            model.verify_two_step(tok0, draft0, self.mtp, use_trace=False)
            if self.sampled_mtp_available():
                from models.demos.blackhole.qwen4.sampled_mtp import SamplingSpec

                w_spec = SamplingSpec(temperature=0.7, top_k=20, top_p=0.95, seed=0)
                q_ids_w = torch.tensor([draft0], dtype=torch.int64)
                q_probs_w = torch.ones(1, dtype=torch.float32)
                model.reset()
                self.mtp.reset()
                _ = model.prefill(dummy_ids, mtp=self.mtp)
                model.verify_two_step_sampled(
                    tok0, draft0, self.mtp, w_spec, q_ids_w, q_probs_w, use_trace=False
                )
            model.reset()
            self.mtp.reset()
            self._mtp_compiled = True
            logger.info("[Qwen4 vLLM] MTP-1 Phase-1 eager + prefill buckets compiled")

        # Phase 2 (capture): capture unified Trace AB (greedy MTP-1) and Trace S1/S2 (sampled MTP-1).
        if capture and not self._mtp_traces_captured:
            model.reset()
            self.mtp.reset()
            dummy_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            logits = model.prefill(dummy_ids, mtp=self.mtp)
            tok0 = int(logits.argmax())
            draft0 = int(model._last_prefill_draft)
            model.verify_two_step(tok0, draft0, self.mtp, use_trace=True)
            if self.sampled_mtp_available():
                from models.demos.blackhole.qwen4.sampled_mtp import SamplingSpec

                w_spec = SamplingSpec(temperature=0.7, top_k=20, top_p=0.95, seed=0)
                q_ids_w = torch.tensor([draft0], dtype=torch.int64)
                q_probs_w = torch.ones(1, dtype=torch.float32)
                model.reset()
                self.mtp.reset()
                _ = model.prefill(dummy_ids, mtp=self.mtp)
                model.verify_two_step_sampled(
                    tok0, draft0, self.mtp, w_spec, q_ids_w, q_probs_w, use_trace=True
                )
            model.reset()
            self.mtp.reset()
            self._mtp_traces_captured = True
            logger.info(
                f"[VERIFY_OP] MTP-1 Phase-2 traces captured "
                f"(v2_ab={model._v2_trace_captured}, v2s_s1s2={model._v2s_trace_captured})"
            )

    def sampled_mtp_available(self) -> bool:
        return self.mtp_available() and os.environ.get("QWEN4_SAMPLED_MTP", "1") == "1"

    @staticmethod
    def _request_to_spec(request):
        from models.demos.blackhole.qwen4.sampled_mtp import SamplingSpec

        rs = request.spec
        return SamplingSpec(
            temperature=float(rs.temperature),
            top_k=int(rs.top_k),
            top_p=float(rs.top_p) if float(rs.top_p) > 0.0 else 1.0,
            min_p=float(rs.min_p),
            repetition_penalty=float(rs.repetition),
            presence_penalty=float(rs.presence),
            frequency_penalty=float(rs.frequency),
            seed=int(rs.seed),
        )

    def warmup_model_prefill(self, kv_cache=None, enable_trace: bool = False, *args, **kwargs):
        pass

    def warmup_model_decode(self, *args, **kwargs):
        enable_trace = kwargs.get("enable_trace", True)
        model = self.model[0]
        # Phase 1: ALL eager warmups and persistent buffer allocations MUST complete
        # BEFORE any begin_trace_capture(), otherwise persistent L1/DRAM buffers (e.g.
        # GDN M=1 native_frontend/fused_output inboxes and _dec_* staging buffers) are
        # placed in free memory that active MTP traces overwrite on execution.
        if self.mtp_available():
            self.mtp.zero_kv_blocks([1])
            self.mtp_warmup(capture=False)
        if enable_trace:
            model.reset()
            _ = model.prefill(torch.tensor([[1, 2, 3, 4]], dtype=torch.long), mtp=None)
            # Step 1 warms unified M=1 body eagerly and allocates all M=1 persistent buffers.
            _ = model.decode_step(1, use_trace=True, return_token_only=False)
            # Phase 2: Capture traces (all persistent buffers already allocated).
            _ = model.decode_step(2, use_trace=True, return_token_only=False)
            model.reset()
            logger.info("[Qwen4 vLLM] Plain M=1 unified trace warmed up (return_token_only=False)")
            if self.mtp_available():
                self.mtp_warmup(capture=True)

    def prefill_forward(self, tokens, page_table, kv_cache, prompt_lens, **kwargs):
        from vllm_tt_plugin.prefix_resume import REGISTRY

        model = self.model[0]
        # Per-request sampler/speculation state must NEVER be carried over across requests
        self._last_topk_payload = None
        self._last_draft_dist = None

        seq_len = int(prompt_lens[0]) if prompt_lens is not None else int(tokens.shape[1])
        input_ids = tokens[:1, :seq_len].to(torch.long).cpu()
        full_ids_1d = input_ids[0].numpy()

        start_pos_arg = kwargs.get("start_pos")
        start_pos = int(torch.as_tensor(start_pos_arg).reshape(-1)[0].item()) if start_pos_arg is not None else 0
        req_ids = kwargs.get("prefill_request_ids")
        req_id = req_ids[0] if req_ids else None

        if page_table is not None:
            model.set_page_table_row(page_table[0])
        if self.mtp is not None:
            if REGISTRY.enabled:
                self._drain_zero_mtp_blocks()
            elif page_table is not None:
                # When --no-enable-prefix-caching is passed, zero this request's KV blocks in MTP
                # (including the partial tail block where the first decode step will write).
                pt_ids = [int(b) for b in page_table[0].to(torch.int64).cpu().tolist() if int(b) > 0]
                n_used = (seq_len + _BLOCK_SIZE - 1) // _BLOCK_SIZE
                self._active_req_mtp_blocks = set(pt_ids[:n_used])
                self.mtp.zero_kv_blocks(pt_ids[:n_used])

        if start_pos > 0 and REGISTRY.active:
            snap = REGISTRY.take(full_ids_1d, start_pos, request_id=req_id)
            model.restore_resume_state(snap, start_pos=start_pos)
        else:
            start_pos = 0
            model.reset()
            if self.mtp is not None:
                self.mtp.reset()

        snapshot_cb = None
        if REGISTRY.active and page_table is not None and seq_len > 2048:
            pt_list = page_table[0].to(torch.int64).cpu().tolist()
            last_full = ((seq_len - 1) // 2048) * 2048

            def _snapshot_cb(s1: int) -> None:
                need_last = (s1 == last_full) and (not REGISTRY.has(full_ids_1d, s1))
                need_fork = REGISTRY.wanted(full_ids_1d, s1)
                if need_last or need_fork:
                    payload, nbytes = model.capture_resume_state()
                    REGISTRY.put(full_ids_1d, s1, pt_list, payload, nbytes)

            snapshot_cb = _snapshot_cb

        logits = model.prefill(input_ids, mtp=self.mtp, start_pos=start_pos, snapshot_cb=snapshot_cb)  # [vocab_size] FP32
        out = logits.reshape(1, 1, -1)
        rope_deltas = torch.zeros(1, dtype=torch.long)
        return out, rope_deltas

    def mtp_first_drafts(self, first_token: int, first_position: int, request=None):
        model = self.model[0]
        if request is not None and getattr(model, "_last_prefill_draft_logits", None) is not None:
            from collections import Counter
            from models.demos.blackhole.qwen4.sampled_mtp import (
                P_DRAFT,
                build_processed_dist_from_raw,
                philox_uniform,
                sample_from_dist,
            )

            spec = self._request_to_spec(request)
            prompt_set = set(request.prompt) if (request.prompt is not None and spec.repetition_penalty != 1.0) else None
            output_counts = Counter(request.outputs) if (request.outputs and spec.has_penalties) else None
            q_ids, q_probs, _ = build_processed_dist_from_raw(
                model._last_prefill_draft_logits, spec, prompt_set=prompt_set, output_counts=output_counts, k_cand=256
            )
            u_d = philox_uniform(spec.seed, int(first_position), P_DRAFT)
            d0 = sample_from_dist(q_ids, q_probs, u_d)
            self._last_draft_dist = (q_ids, q_probs)
            return [int(d0)]
        self._last_draft_dist = None
        if getattr(model, "_last_prefill_draft", None) is not None:
            return [int(model._last_prefill_draft)]
        return [int(first_token)]

    def mtp_step(self, committed_token: int, drafts, position: int, page_table_row, request=None):
        from vllm_tt_plugin.prefix_resume import REGISTRY

        model = self.model[0]
        lm_mode = getattr(getattr(model, "lm_head", None), "mode", "unknown")
        if page_table_row is not None:
            model.set_page_table_row(page_table_row)
        if self.mtp is not None:
            if REGISTRY.enabled:
                self._drain_zero_mtp_blocks()
            elif page_table_row is not None:
                pt_list = (
                    [int(b) for b in page_table_row]
                    if isinstance(page_table_row, (list, tuple))
                    else page_table_row.to(torch.int64).cpu().tolist()
                )
                to_zero = []
                for p_slot in (int(position), int(position) + 1):
                    b_idx = p_slot // _BLOCK_SIZE
                    if 0 <= b_idx < len(pt_list):
                        bid = int(pt_list[b_idx])
                        if bid > 0 and bid not in self._active_req_mtp_blocks:
                            self._active_req_mtp_blocks.add(bid)
                            to_zero.append(bid)
                if to_zero:
                    self.mtp.zero_kv_blocks(to_zero)
        model.seq_pos = int(position)
        if request is not None:
            from collections import Counter

            spec = self._request_to_spec(request)
            if not getattr(self, "_verify_op_mtp_sampled_logged", False):
                self._verify_op_mtp_sampled_logged = True
                logger.info(
                    f"[VERIFY_OP] Qwen4ForCausalLM.mtp_step SAMPLED active "
                    f"(lm_head_mode={lm_mode}, T={spec.temperature}, top_k={spec.top_k}, "
                    f"top_p={spec.top_p}, rep={spec.repetition_penalty}, pres={spec.presence_penalty}, freq={spec.frequency_penalty})"
                )
            prompt_set = set(request.prompt) if (request.prompt is not None and spec.repetition_penalty != 1.0) else None
            output_counts = Counter(request.outputs) if (request.outputs and spec.has_penalties) else None
            if self._last_draft_dist is not None:
                q_ids, q_probs = self._last_draft_dist
            else:
                q_ids = torch.tensor([int(drafts[0])], dtype=torch.int64)
                q_probs = torch.ones(1, dtype=torch.float32)
            emitted, accepted, next_draft, next_q_ids, next_q_probs = model.verify_two_step_sampled(
                int(committed_token),
                int(drafts[0]),
                self.mtp,
                spec,
                q_ids,
                q_probs,
                prompt_set=prompt_set,
                output_counts=output_counts,
                use_trace=True,
            )
            self._last_draft_dist = (next_q_ids, next_q_probs)
            return emitted, [int(next_draft)]

        if not getattr(self, "_verify_op_mtp_logged", False):
            self._verify_op_mtp_logged = True
            logger.info(
                f"[VERIFY_OP] Qwen4ForCausalLM.mtp_step active "
                f"(lm_head_mode={lm_mode}, position={int(position)}, draft={int(drafts[0])}, request=False)"
            )
        t0, t1, accepted, next_draft = model.verify_two_step(
            int(committed_token), int(drafts[0]), self.mtp, use_trace=True
        )
        emitted = [t0, t1] if accepted else [t0]
        return emitted, [next_draft]

    def decode_forward(self, tokens, start_pos, page_table, kv_cache, **kwargs):
        model = self.model[0]
        if page_table is not None:
            model.set_page_table_row(page_table[0])
        if start_pos is not None:
            model.seq_pos = int(torch.as_tensor(start_pos).reshape(-1)[0].item())
        tok = int(torch.as_tensor(tokens).reshape(-1)[0].item())
        use_tr = bool(kwargs.get("enable_trace", True))
        if not getattr(self, "_verify_op_decode_logged", False):
            self._verify_op_decode_logged = True
            logger.info(
                f"[VERIFY_OP] Qwen4ForCausalLM.decode_forward active "
                f"(lm_head_mode={getattr(model, 'lm_head_mode', 'unknown')}, "
                f"fast_topk={self._fast_topk_enabled and use_tr}, use_trace={use_tr})"
            )
        if self._fast_topk_enabled and use_tr:
            self._last_topk_payload = model.decode_step(
                tok, use_trace=True, return_token_only=False, return_topk=self._fast_topk_k
            )
            return [self._topk_sentinel]
        self._last_topk_payload = None
        logits = model.decode_step(tok, use_trace=use_tr, return_token_only=False)
        return [logits.reshape(1, 1, -1)]

    def process_decode_output_host(self, tt_out, is_tokens: bool = False):
        return tt_out[0], None

    def materialize_last_full_logits(self) -> torch.Tensor:
        """Fallback: materialize full [1, vocab_size] FP32 logits when fast top-K cannot apply."""
        payload = self._last_topk_payload
        self._last_topk_payload = None
        if payload is None:
            raise RuntimeError("No pending top-K payload to materialize")
        return payload["materialize"]().unsqueeze(0)

    @staticmethod
    def _has_active_logitsprocs(logitsprocs) -> bool:
        if logitsprocs is None:
            return False
        for lst_name in ("non_argmax_invariant", "argmax_invariant"):
            for proc in getattr(logitsprocs, lst_name, None) or ():
                cls_name = type(proc).__name__
                if cls_name == "MinPLogitsProcessor":
                    if getattr(proc, "min_p_count", 0) > 0:
                        return True
                elif cls_name == "LogitBiasLogitsProcessor":
                    if getattr(proc, "biases", None):
                        return True
                elif cls_name == "MinTokensLogitsProcessor":
                    if getattr(proc, "min_toks", None):
                        return True
                else:
                    return True
        return False

    def try_fast_sample_topk(
        self,
        *,
        temperature: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        no_penalties: bool,
        grammar_bitmask,
        max_num_logprobs,
        allowed_token_ids_mask,
        bad_words_token_ids,
        logitsprocs,
        generators: dict,
        presence_penalty: torch.Tensor | None = None,
        frequency_penalty: torch.Tensor | None = None,
        repetition_penalty: torch.Tensor | None = None,
        prompt_tokens: torch.Tensor | None = None,
        output_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Fast exact host sampler over top-K candidates (~0.05 ms vs ~13.5 ms full 248K).

        Supports monotone penalties (repetition >= 1, presence >= 0, frequency >= 0) with a
        rigorous tail upper-bound certificate; returns None to trigger exact full-248K fallback
        whenever the certificate cannot prove exactness or grammar/logprobs/processors are active.
        """
        payload = self._last_topk_payload
        if payload is None:
            return None
        if (
            grammar_bitmask is not None
            or max_num_logprobs is not None
            or allowed_token_ids_mask is not None
            or bool(bad_words_token_ids)
            or self._has_active_logitsprocs(logitsprocs)
        ):
            return None

        top_ids = payload["top_ids"]    # [K] int64
        top_vals = payload["top_vals"]  # [K] float32
        K = int(top_vals.shape[0])
        V = int(payload["vocab_size"])
        tail_upper = float(payload["tail_upper"])

        rep = float(repetition_penalty[0].item()) if repetition_penalty is not None else 1.0
        pres = float(presence_penalty[0].item()) if presence_penalty is not None else 0.0
        freq = float(frequency_penalty[0].item()) if frequency_penalty is not None else 0.0
        has_pen = (not no_penalties) and (rep != 1.0 or pres != 0.0 or freq != 0.0)
        if has_pen:
            if rep < 1.0 or pres < 0.0 or freq < 0.0:
                return None  # non-monotone penalty: fall back to exact full 248K
            from collections import Counter
            from models.demos.blackhole.qwen4.sampled_mtp import SamplingSpec, apply_penalties_to_subset

            p_set = None
            if rep != 1.0 and prompt_tokens is not None:
                p_set = {int(t) for t in prompt_tokens[0].tolist() if 0 <= int(t) < V}
            o_cnts = None
            if output_tokens is not None:
                o_cnts = Counter(int(t) for t in output_tokens[0].tolist() if 0 <= int(t) < V)
            pen_spec = SamplingSpec(repetition_penalty=rep, presence_penalty=pres, frequency_penalty=freq)
            top_vals = apply_penalties_to_subset(top_vals, top_ids, pen_spec, p_set, o_cnts)

        temp = float(temperature[0].item())
        # Stable descending sort by (val desc, id asc) so BF16 ties match full-vocab sort deterministically
        id_order = torch.argsort(top_ids, stable=True)
        top_ids = top_ids[id_order]
        top_vals = top_vals[id_order]
        vals_s, order = torch.sort(top_vals, descending=True, stable=True)
        ids_s = top_ids[order]

        if temp <= 0.0:
            if has_pen and float(vals_s[0].item()) <= tail_upper:
                return None
            self._last_topk_payload = None
            return torch.tensor([int(ids_s[0].item())], dtype=torch.int64)

        tk = int(top_k[0].item())
        tp = float(top_p[0].item())

        if 0 < tk < K:
            if float(vals_s[tk - 1].item()) <= tail_upper:
                return None
            kth = vals_s[tk - 1]
            if vals_s[tk] < kth:
                vals_s = vals_s[:tk]
                ids_s = ids_s[:tk]
            else:
                keep_tk = vals_s >= kth
                vals_s = vals_s[keep_tk]
                ids_s = ids_s[keep_tk]
        elif tp < 1.0:
            # Exact containment check: prove top_p mass is strictly inside top-K using tail upper bound
            v0 = float(vals_s[0].item())
            exp_k = torch.exp((vals_s - v0) / temp)
            s_k = float(exp_k.sum().item())
            tail_diff = (tail_upper - v0) / temp
            if tail_diff > 40.0:
                return None
            z_tail_ub = (V - K) * math.exp(tail_diff)
            z_ub = s_k + z_tail_ub
            if s_k / z_ub < tp:
                return None
            cum_k = torch.cumsum(exp_k, dim=-1)
            keep_ub = ((cum_k - exp_k) / s_k) < tp
            keep_lb = ((cum_k - exp_k) / z_ub) < tp
            keep_ub[0] = True
            keep_lb[0] = True
            if not bool(torch.equal(keep_ub, keep_lb)):
                return None
        else:
            # Full-vocab temperature sampling (top_k <= 0 and top_p >= 1.0): fall back to full 248K
            return None

        # Exact top_p nucleus filtering on sorted descending candidates
        scaled = (vals_s - vals_s[0]) / temp
        probs = torch.softmax(scaled, dim=-1)
        if tp < 1.0:
            cum = torch.cumsum(probs, dim=-1)
            keep = (cum - probs) < tp
            keep[0] = True
            probs = probs * keep.to(probs.dtype)
            probs = probs / probs.sum().clamp(min=1e-12)

        gen = generators.get(0, None) if generators else None
        u = float(torch.rand(1, generator=gen).item())
        cdf = torch.cumsum(probs, dim=-1)
        idx = int(torch.searchsorted(cdf, u).item())
        if idx >= int(ids_s.shape[0]):
            idx = int(ids_s.shape[0]) - 1
        self._last_topk_payload = None
        if not getattr(self, "_fast_topk_logged", False):
            self._fast_topk_logged = True
            logger.info(
                f"[VERIFY_OP] Fast top-K host sampler active (K={K}, T={temp}, top_k={tk}, top_p={tp}, "
                f"rep={rep}, pres={pres}, freq={freq})"
            )
        return torch.tensor([int(ids_s[idx].item())], dtype=torch.int64)
