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
        "supports_prefix_caching": False,
        "supports_async_decode": False,
        "supports_sample_on_device": False,
        "supports_greedy_only_sample_on_device": False,
        "supports_sampled_speculation": True,
    }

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
        self._mtp_warmed = False
        self._fast_topk_enabled = os.environ.get("QWEN4_FAST_TOPK_SAMPLER", "1") == "1"
        self._fast_topk_k = int(os.environ.get("QWEN4_TOPK_SAMPLER_K", "256"))
        self._last_topk_payload = None
        self._topk_sentinel = torch.zeros((1, 1, 1), dtype=torch.float32)
        self._last_draft_dist = None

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
        os.environ.setdefault("QWEN_GDN_OUTPUT_GATE_SIGMOID", "1")
        os.environ.setdefault("QWEN36_MOE_ROUTING", "parallel")
        # Default to Host-RAM loading of the 20.8 GB INT8 n-gram table (QWEN4_PLE_MMAP=0).
        # Opt-in QWEN4_PLE_MMAP=1 for hosts short on RAM (~+5.2 ms/step / -33 tok/s slowdown).
        os.environ.setdefault("QWEN4_PLE_MMAP", "0")

        # Precision profile:
        #   - "default"  (all-non-MoE BFP8 + 131K GPTQ BFP4 experts):             0.0565 KL, 14.27 ms/step
        #   - "balanced" (opt-in upper12 GDN L24..L38 131K GPTQ BFP4):            0.0585 KL, 13.87 ms/step (-0.40 ms/step)
        #   - "speed"    (opt-in all-30 GDN 131K GPTQ BFP4):                      0.0649 KL, 13.36 ms/step (-0.79 ms/step)
        precision_profile = os.environ.get("QWEN4_PRECISION_PROFILE", "default").strip().lower()
        if precision_profile == "balanced":
            gdn_gptq_dir = os.environ.get("QWEN4_GDN_GPTQ_DIR", str(Path("/var/tmp/qwen4-35b-a3b/gdn_bfp4_gptq_131k")))
            upper12 = "24,25,26,28,29,30,32,33,34,36,37,38"
            os.environ.setdefault("QWEN4_GDN_GPTQ_DIR", gdn_gptq_dir)
            os.environ.setdefault("QWEN4_GDN_GPTQ_LAYERS", upper12)
            _u12 = {int(x) for x in upper12.split(",")}
            _prec_layers = {
                str(i): (
                    {"attention": "bfp8"}
                    if (i % 4 == 3)
                    else ({"gdn": "bfp4", "gdn_output": "bfp8", "attention": "bfp8"} if i in _u12 else {"gdn": "bfp8", "gdn_output": "bfp8", "attention": "bfp8"})
                )
                for i in range(40)
            }
            os.environ["QWEN36_EVAL_PRECISION"] = json.dumps({"layers": _prec_layers, "lm_head": "bfp4"})
            logger.info(
                f"[Qwen4 vLLM] Precision profile='balanced' (opt-in upper12 GDN L24..L38 131K GPTQ BFP4: "
                f"0.0585 KL, -0.40 ms/step; dir={gdn_gptq_dir})"
            )
        elif precision_profile == "speed":
            gdn_gptq_dir = os.environ.get("QWEN4_GDN_GPTQ_DIR", str(Path("/var/tmp/qwen4-35b-a3b/gdn_bfp4_gptq_131k")))
            os.environ.setdefault("QWEN4_GDN_GPTQ_DIR", gdn_gptq_dir)
            os.environ.setdefault("QWEN4_GDN_GPTQ_LAYERS", "all")
            _prec_layers = {
                str(i): (
                    {"attention": "bfp8"}
                    if (i % 4 == 3)
                    else {"gdn": "bfp4", "gdn_output": "bfp8", "attention": "bfp8"}
                )
                for i in range(40)
            }
            os.environ["QWEN36_EVAL_PRECISION"] = json.dumps({"layers": _prec_layers, "lm_head": "bfp4"})
            logger.info(
                f"[Qwen4 vLLM] Precision profile='speed' (opt-in all-30 GDN 131K GPTQ BFP4: "
                f"0.0649 KL, 13.36 ms/step; dir={gdn_gptq_dir})"
            )
        else:
            logger.info("[Qwen4 vLLM] Precision profile='default' (all-non-MoE BFP8 + 131K GPTQ BFP4 experts: 0.0565 KL, 14.27 ms/step)")

        ckpt_dir = Path(
            os.environ.get("MODEL_WEIGHTS_DIR")
            or os.environ.get("HF_MODEL")
            or getattr(hf_config, "_name_or_path", "/var/tmp/qwen4-35b-a3b/hf")
        )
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
            )
            logger.info("[Qwen4 vLLM] MTP-1 speculative drafter enabled")

        return cls(model, args, mesh_device, mtp=mtp)

    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        return self.model[0]._paged_kv_caches

    def delete_kv_cache(self):
        pass

    def mtp_available(self) -> bool:
        return self.mtp is not None

    def mtp_warmup(self, page_table_width: int = 128, capture: bool = True):
        if self.mtp is None or self._mtp_warmed:
            return
        model = self.model[0]
        # Warm up all fixed prefill buckets BEFORE capturing Trace-AB/Trace-C.
        # Because pad_T >= 128 uses runtime chunk_start_idx_tensor, warming each bucket
        # once at chunk_start=0 covers every multi-chunk offset with zero serving-time JIT.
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
        # Step 0 eager warmup, step 1 unified Trace AB + Trace C capture (greedy MTP-1)
        t0, t1, acc, d1 = model.verify_two_step(tok0, draft0, self.mtp, use_trace=False)
        cur = t1 if acc else t0
        if capture:
            model.verify_two_step(cur, d1, self.mtp, use_trace=True)
        # Warm sampled MTP-1 two-trace cycle (Trace S1 + Trace S2)
        if self.sampled_mtp_available():
            from models.demos.blackhole.qwen4.sampled_mtp import SamplingSpec

            w_spec = SamplingSpec(temperature=0.7, top_k=20, top_p=0.95, seed=0)
            q_ids_w = torch.tensor([draft0], dtype=torch.int64)
            q_probs_w = torch.ones(1, dtype=torch.float32)
            model.reset()
            self.mtp.reset()
            _ = model.prefill(dummy_ids, mtp=self.mtp)
            em, _, nd, nqi, nqp = model.verify_two_step_sampled(
                tok0, draft0, self.mtp, w_spec, q_ids_w, q_probs_w, use_trace=False
            )
            if capture:
                model.verify_two_step_sampled(
                    em[-1], nd, self.mtp, w_spec, nqi, nqp, use_trace=True
                )
            logger.info("[Qwen4 vLLM] Sampled MTP-1 Trace-S1 + Trace-S2 warmed up")
        model.reset()
        self.mtp.reset()
        self._mtp_warmed = True
        logger.info("[Qwen4 vLLM] MTP-1 unified Trace-AB + Trace-C warmed up (incl. 2K prefill)")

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
        if self.mtp_available():
            self.mtp_warmup(capture=enable_trace)
        if enable_trace:
            model = self.model[0]
            model.reset()
            _ = model.prefill(torch.tensor([[1, 2, 3, 4]], dtype=torch.long), mtp=None)
            # Step 1 warms unified M=1 body eagerly; step 2 captures trace (return_token_only=False for sampled decode)
            _ = model.decode_step(1, use_trace=True, return_token_only=False)
            _ = model.decode_step(2, use_trace=True, return_token_only=False)
            model.reset()
            logger.info("[Qwen4 vLLM] Plain M=1 unified trace warmed up (return_token_only=False)")

    def prefill_forward(self, tokens, page_table, kv_cache, prompt_lens, **kwargs):
        model = self.model[0]
        model.reset()
        if self.mtp is not None:
            self.mtp.reset()
        if page_table is not None:
            model.set_page_table_row(page_table[0])
        seq_len = int(prompt_lens[0]) if prompt_lens is not None else int(tokens.shape[1])
        input_ids = tokens[:1, :seq_len].to(torch.long).cpu()
        logits = model.prefill(input_ids, mtp=self.mtp)  # [vocab_size] FP32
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
            u_d = philox_uniform(spec.seed, int(first_position) + 1, P_DRAFT)
            d0 = sample_from_dist(q_ids, q_probs, u_d)
            self._last_draft_dist = (q_ids, q_probs)
            return [int(d0)]
        self._last_draft_dist = None
        if getattr(model, "_last_prefill_draft", None) is not None:
            return [int(model._last_prefill_draft)]
        return [int(first_token)]

    def mtp_step(self, committed_token: int, drafts, position: int, page_table_row, request=None):
        model = self.model[0]
        lm_mode = getattr(getattr(model, "lm_head", None), "mode", "unknown")
        if page_table_row is not None:
            model.set_page_table_row(page_table_row)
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
        use_tr = bool(kwargs.get("enable_trace", True)) and model._trace_captured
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
            if has_pen:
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
