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
import time
from pathlib import Path
from typing import Mapping, Optional

from loguru import logger
import torch
import ttnn
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ProcessingInfo,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from models.demos.blackhole.qwen4.config import Qwen4ModelArgs
from models.demos.blackhole.qwen4.model import Qwen4Transformer
from models.demos.blackhole.qwen4.mtp import Qwen4MTPDrafter, load_qwen4_mtp_state_dict
from models.demos.blackhole.qwen4.ple import HostNGramTable
from models.demos.blackhole.qwen4.video_io import (
    DECODE_CACHE,
    get_video_limits,
    install_video_safety_hooks,
    max_video_pixels_for_context,
    validate_video_pixel_budget,
)
from models.demos.blackhole.qwen4.vision import Qwen4VisionEncoder

_BLOCK_SIZE = 64


def _resolve_video_budget(kwargs: Mapping[str, object], max_model_len: int) -> tuple[int, int]:
    """Extract (min_pixels, max_pixels) for video without letting image min_pixels/max_pixels bleed in."""
    size = kwargs.get("size")
    v_lo = kwargs.get("video_min_pixels")
    v_hi = kwargs.get("video_max_pixels")
    if isinstance(size, Mapping):
        if v_lo is None and "shortest_edge" in size:
            v_lo = size["shortest_edge"]
        if v_hi is None and "longest_edge" in size:
            v_hi = size["longest_edge"]
    return validate_video_pixel_budget(v_lo, v_hi, max_model_len=max_model_len)


class TT_Qwen4ProcessingInfo(Qwen3_5ProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config()

    def get_supported_mm_limits(self) -> Mapping[str, Optional[int]]:
        vis_on = os.environ.get("QWEN4_VISION", "0") == "1"
        vid_on = os.environ.get("QWEN4_VIDEO", "0") == "1"
        if not vis_on and not vid_on:
            return {"image": 0, "video": 0}
        max_imgs = int(os.environ.get("QWEN4_VISION_MAX_IMAGES", "8")) if (vis_on or vid_on) else 0
        max_vids = int(os.environ.get("QWEN4_VIDEO_MAX_VIDEOS", "4")) if vid_on else 0
        return {"image": max_imgs, "video": max_vids}

    def get_hf_processor(self, **kwargs: object):
        # Under `tt-model serve`, vLLM receives the weights snapshot root as `model_config.model`
        # while `preprocessor_config.json` and `video_preprocessor_config.json` live under
        # `--hf-config-path` (`.../hf`). Prefer `hf_config_path` when set so `get_hf_processor`,
        # `get_image_processor`, and `get_video_processor` all resolve from `.../hf`.
        hf_cfg_path = getattr(self.ctx.model_config, "hf_config_path", None)
        if hf_cfg_path and hf_cfg_path != self.ctx.model_config.model:
            from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
            from vllm.tokenizers.mistral import MistralTokenizer
            from vllm.transformers_utils.processor import (
                _merge_mm_kwargs,
                cached_get_processor_without_dynamic_kwargs,
            )

            tokenizer = self.ctx.tokenizer
            if isinstance(tokenizer, MistralTokenizer):
                tokenizer = tokenizer.transformers_tokenizer
            use_fast = kwargs.pop("use_fast", True)
            return cached_get_processor_without_dynamic_kwargs(
                hf_cfg_path,
                revision=self.ctx.model_config.revision,
                trust_remote_code=self.ctx.model_config.trust_remote_code,
                processor_cls=Qwen3VLProcessor,
                tokenizer=tokenizer,
                **_merge_mm_kwargs(
                    self.ctx.model_config,
                    Qwen3VLProcessor,
                    use_fast=use_fast,
                    **kwargs,
                ),
            )
        return super().get_hf_processor(**kwargs)

    def get_image_processor(self, **kwargs):
        kwargs = {k: v for k, v in kwargs.items() if k not in ("video_min_pixels", "video_max_pixels")}
        if "min_pixels" not in kwargs and "size" not in kwargs:
            min_p = int(os.environ.get("QWEN4_VISION_MIN_PIXELS", "65536"))
            max_p = int(os.environ.get("QWEN4_VISION_MAX_PIXELS", "1048576"))
            kwargs["min_pixels"] = min_p
            kwargs["max_pixels"] = max_p
        return super().get_image_processor(**kwargs)

    def get_max_video_tokens(self, seq_len: int, mm_counts: Mapping[str, int]) -> int:
        # Allow per-request / profile video_max_pixels up to the context-linked cap without
        # tripping vLLM's 12,288-token default encoder cache ceiling (0 extra device DRAM).
        if os.environ.get("QWEN4_VIDEO", "0") != "1":
            return super().get_max_video_tokens(seq_len, mm_counts)
        max_len = int(self.ctx.model_config.max_model_len)
        return max(12288, min(seq_len, max_video_pixels_for_context(max_len) // 2048))


class TT_Qwen4MultiModalProcessor(Qwen3VLMultiModalProcessor):
    """Qwen4 multimodal processor matching upstream processing_qwen4.py token-for-token.

    Key differences from stock vLLM Qwen3VLMultiModalProcessor:
      1. Video PromptReplacement targets ``<|video_pad|>`` (NOT ``<|vision_start|><|video_pad|><|vision_end|>``),
         preserving the outer ``<|vision_start|>``/``<|vision_end|>`` emitted by ``encoding_qwen4.py``
         so expanded ``input_ids`` are 100% token-identical to upstream ``Qwen4VLProcessor``.
      2. Cleanly isolates video pixel budget (``video_min_pixels`` / ``video_max_pixels`` /
         ``QWEN4_VIDEO_*``, defaulting to upstream 4,096 / 25,165,824) from image ``min_pixels`` /
         ``max_pixels`` and enforces the context-linked hard pixel cap (HTTP 400 on overflow).
      3. Computes per-pair midpoint timestamps with exact upstream odd-frame padding and missing-fps=24.
    """

    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ):
        from transformers.feature_extraction_utils import BatchFeature
        from transformers.video_utils import VideoMetadata

        mm_data = dict(mm_data)
        max_model_len = int(self.info.ctx.model_config.max_model_len)
        base_mm_kwargs = {
            k: v for k, v in mm_kwargs.items() if k not in ("video_min_pixels", "video_max_pixels")
        }
        processor = self.info.get_hf_processor(**base_mm_kwargs)

        if videos := mm_data.pop("videos", []):
            vid_lo, vid_hi = _resolve_video_budget(mm_kwargs, max_model_len=max_model_len)
            video_grid_thw_lst = []
            pixel_values_videos_lst = []

            for item in videos:
                video_array, metadata = item
                video_mm_kwargs = {
                    k: v
                    for k, v in base_mm_kwargs.items()
                    if k not in ("min_pixels", "max_pixels", "size")
                }
                video_mm_kwargs["size"] = {"shortest_edge": vid_lo, "longest_edge": vid_hi}
                if "do_sample_frames" not in video_mm_kwargs:
                    video_mm_kwargs["do_sample_frames"] = metadata.get("do_sample_frames", False)

                meta_clean = {
                    k: metadata[k]
                    for k in metadata
                    if k not in ("do_sample_frames", "video_sha256")
                }
                if meta_clean.get("fps") is None:
                    meta_clean["fps"] = 24.0
                vmeta = VideoMetadata(**meta_clean)

                video_mm_data = {
                    "videos": [[video_array]],
                    "video_metadata": [[vmeta]],
                }
                video_outputs = super(Qwen3VLMultiModalProcessor, self)._call_hf_processor(
                    prompt="<|vision_start|><|video_pad|><|vision_end|>",
                    mm_data=video_mm_data,
                    mm_kwargs=video_mm_kwargs,
                    tok_kwargs=tok_kwargs,
                )
                input_ids = video_outputs.pop("input_ids")
                video_placeholder = processor.tokenizer.batch_decode(input_ids)[0]
                prompt = prompt.replace(
                    "<|vision_start|><|video_pad|><|vision_end|>",
                    video_placeholder,
                    1,
                )
                video_grid_thw_lst.append(video_outputs["video_grid_thw"])
                pixel_values_videos_lst.append(video_outputs["pixel_values_videos"])

            video_outputs = dict(
                pixel_values_videos=torch.cat(pixel_values_videos_lst),
                video_grid_thw=torch.cat(video_grid_thw_lst),
            )
        else:
            video_outputs = dict()

        processed_outputs = super(Qwen3VLMultiModalProcessor, self)._call_hf_processor(
            prompt=prompt,
            mm_data=mm_data,
            mm_kwargs=base_mm_kwargs,
            tok_kwargs=tok_kwargs,
        )
        return BatchFeature(dict(processed_outputs, **video_outputs))

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        from vllm.multimodal.processing import PromptReplacement, PromptUpdateDetails

        base_kwargs = {
            k: v
            for k, v in hf_processor_mm_kwargs.items()
            if k not in ("video_min_pixels", "video_max_pixels")
        }
        hf_processor = self.info.get_hf_processor(**base_kwargs)
        image_processor = self.info.get_image_processor(**base_kwargs)
        tokenizer = self.info.get_tokenizer()
        hf_config = self.info.get_hf_config()

        video_token_id = int(hf_config.video_token_id)
        vision_start_token_id = int(hf_config.vision_start_token_id)
        vision_end_token_id = int(hf_config.vision_end_token_id)
        merge_length = int(image_processor.merge_size) ** 2
        temporal_patch_size = int(getattr(hf_processor.video_processor, "temporal_patch_size", 2))

        def get_image_replacement_qwen4(item_idx: int):
            out_item = out_mm_kwargs["image"][item_idx]
            grid_thw = out_item["image_grid_thw"].data
            num_tokens = int(grid_thw.prod()) // merge_length
            return [hf_processor.image_token_id] * num_tokens

        def get_video_replacement_qwen4(item_idx: int):
            out_item = out_mm_kwargs["video"][item_idx]
            grid_thw = out_item["video_grid_thw"].data
            _, metadata = mm_items["video"][item_idx]

            num_pairs = int(grid_thw[0])
            frame_seqlen = int(grid_thw[1:].prod()) // merge_length

            raw_indices = metadata.get("frames_indices") if isinstance(metadata, Mapping) else None
            if raw_indices is None:
                indices = list(range(num_pairs * temporal_patch_size))
            else:
                indices = list(raw_indices.tolist() if hasattr(raw_indices, "tolist") else raw_indices)
            if len(indices) % temporal_patch_size != 0:
                indices.extend(
                    indices[-1] for _ in range(temporal_patch_size - len(indices) % temporal_patch_size)
                )
            v_fps = metadata.get("fps") if isinstance(metadata, Mapping) else None
            if v_fps is None or float(v_fps) <= 0.0:
                v_fps = 24.0
            ts = [float(idx) / float(v_fps) for idx in indices]
            timestamps = [
                (ts[i] + ts[i + temporal_patch_size - 1]) / 2.0
                for i in range(0, len(ts), temporal_patch_size)
            ]
            assert len(timestamps) == num_pairs, (
                f"timestamps length ({len(timestamps)}) != grid_thw[0] ({num_pairs})"
            )

            placeholder: list[int] = []
            for curr_time in timestamps:
                ts_toks = tokenizer.encode(f"<{curr_time:.1f} seconds>", add_special_tokens=False)
                placeholder.extend(ts_toks)
                placeholder.append(vision_start_token_id)
                placeholder.extend([video_token_id] * frame_seqlen)
                placeholder.append(vision_end_token_id)
            return PromptUpdateDetails.select_token_id(placeholder, video_token_id)

        return [
            PromptReplacement(
                modality="image",
                target=hf_processor.image_token,
                replacement=get_image_replacement_qwen4,
            ),
            PromptReplacement(
                modality="video",
                target=hf_processor.video_token,
                replacement=get_video_replacement_qwen4,
            ),
        ]


@MULTIMODAL_REGISTRY.register_processor(
    TT_Qwen4MultiModalProcessor, info=TT_Qwen4ProcessingInfo, dummy_inputs=Qwen3VLDummyInputsBuilder
)
class Qwen4ForCausalLM(SupportsMultiModal):
    """vLLM TT-plugin model wrapper for Qwen/Qwen4-35B-A3B on Blackhole P150."""

    model_capabilities = {
        "supports_prefix_caching": True,
        "exact_prefix_resume": True,
        "supports_chunked_prefill_single_device_batched": True,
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
        # Enlarged BFP8 paged-KV pool for multi-session prefix reuse (default 8,192 blocks = 524,288 tokens;
        # for max_model_len > 131072, reserve +1 for vLLM's null block 0 and round up to a 64-block multiple).
        min_blocks = ((int(max_model_len) + _BLOCK_SIZE - 1) // _BLOCK_SIZE) + 1
        if int(max_model_len) > 131072:
            default_blocks = max(8192, ((min_blocks + 63) // 64) * 64)
            kv_blocks = int(os.environ.get("QWEN4_KV_NUM_BLOCKS", str(default_blocks)))
        else:
            default_blocks = 8192 if int(max_model_len) >= 131072 else max(4 * ((int(max_model_len) + _BLOCK_SIZE - 1) // _BLOCK_SIZE), 2048)
            kv_blocks = int(os.environ.get("QWEN4_KV_NUM_BLOCKS", str(min(default_blocks, 8192))))
        kv_blocks = max(kv_blocks, min_blocks)
        return kv_blocks * _BLOCK_SIZE

    def __init__(
        self,
        model: Optional[Qwen4Transformer] = None,
        args: Optional[Qwen4ModelArgs] = None,
        mesh_device=None,
        mtp: Optional[Qwen4MTPDrafter] = None,
        vision_encoder: Optional[Qwen4VisionEncoder] = None,
        *,
        max_batch_size: int = 1,
        vllm_config=None,
        prefix: str = "",
    ):
        self.model = [model] if model is not None else []
        self.model_args = [args] if args is not None else []
        self.mesh_device = mesh_device
        self.mtp = mtp
        self.vision_encoder = vision_encoder
        if vision_encoder is not None and model is not None:
            vision_encoder.before_device_encode = model.release_traces
        self.max_batch_size = int(max_batch_size)
        self._active_l1_slot: int | None = None
        self._active_l1_dirty: bool = False
        self._slot_prefill_pos: dict[int, tuple] = {}  # slot -> (position, request id, digest of the tokens before it)
        self._slot_index_flags: dict[int, tuple] = {}     # model.qsa_index_flags() of a slot between its prefill chunks
        self._last_prefill_drafts: dict[int, tuple[int | None, torch.Tensor | None]] = {}
        self._per_req_draft_dist: dict[str, tuple[torch.Tensor, torch.Tensor] | None] = {}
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
        if not (1 <= int(max_batch_size) <= 4):
            raise ValueError(
                f"Qwen4ForCausalLM supports max_num_seqs in 1..4, got max_batch_size={max_batch_size}"
            )
        os.environ.setdefault("QWEN_GDN_OUTPUT_GATE_SIGMOID", "1")
        os.environ.setdefault("QWEN36_MOE_ROUTING", "parallel")
        # Default to Host-RAM loading of the 20.8 GB INT8 n-gram table (QWEN4_PLE_MMAP=0).
        # Opt-in QWEN4_PLE_MMAP=1 for NVMe-mmap loading.
        os.environ.setdefault("QWEN4_PLE_MMAP", "0")

        logger.info("[Qwen4 vLLM] Precision profile='default' (all-non-MoE BFP8 + 131K GPTQ BFP4 routed & shared experts + BFP4 MTP experts)")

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
        if (native_experts is None or not Path(native_experts).is_dir()) and os.environ.get(
            "QWEN4_ALLOW_EXPERT_FALLBACK", "0"
        ) != "1":
            raise FileNotFoundError(
                f"Pre-quantized GPTQ BFP4 routed experts directory not found "
                f"(checked QWEN4_NATIVE_EXPERTS={os.environ.get('QWEN4_NATIVE_EXPERTS')!r} and "
                f"{ckpt_dir.parent}/experts_bfp4_gptq_131k). "
                "Set QWEN4_ALLOW_EXPERT_FALLBACK=1 only for development/reference runs."
            )
        native_shared = os.environ.get("QWEN4_NATIVE_SHARED")
        if native_shared is None:
            _cand_shared = ckpt_dir.parent / "shared_bfp4_gptq_131k"
            if _cand_shared.is_dir():
                native_shared = str(_cand_shared)
        if os.environ.get("QWEN4_ALLOW_RTN_SHARED", "0") != "1":
            if native_shared is None or not Path(native_shared).is_dir():
                raise FileNotFoundError(
                    f"Pre-quantized GPTQ BFP4 shared experts directory not found "
                    f"(checked QWEN4_NATIVE_SHARED={os.environ.get('QWEN4_NATIVE_SHARED')!r} and "
                    f"{ckpt_dir.parent}/shared_bfp4_gptq_131k). "
                    "Set QWEN4_ALLOW_RTN_SHARED=1 only for development/reference runs."
                )
            _missing_shared = []
            for _li in range(40):
                for _fn in (
                    "shared_gate_up_slot_dtype_BFLOAT4_B_layout_TILE.tensorbin",
                    "shared_down_slot_dtype_BFLOAT4_B_layout_TILE.tensorbin",
                ):
                    if not (Path(native_shared) / f"layers.{_li}" / _fn).is_file():
                        _missing_shared.append(f"layers.{_li}/{_fn}")
            if _missing_shared:
                raise FileNotFoundError(
                    f"Pre-quantized GPTQ BFP4 shared experts incomplete in {native_shared}: "
                    f"{len(_missing_shared)} missing files (first: {_missing_shared[0]}). "
                    "Set QWEN4_ALLOW_RTN_SHARED=1 only for development/reference runs."
                )
        else:
            if native_shared is not None and not Path(native_shared).is_dir():
                native_shared = None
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
            native_shared_dir=native_shared,
            tensor_cache_path=tensor_cache,
            lm_head_mode=lm_head_mode,
            hc_dtype=hc_dtype,
            use_paged_attention=True,
            kv_block_size=_BLOCK_SIZE,
            defer_kv_alloc=True,
        )

        if int(max_batch_size) > 1:
            model.init_batched_slots(capacity=int(max_batch_size))
            logger.info(f"[Qwen4 vLLM] Batched DRAM state bank initialized (capacity={int(max_batch_size)})")

        mtp = None
        if os.environ.get("QWEN4_MTP", "1") == "1":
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
            logger.info(f"[Qwen4 vLLM] MTP-1 speculative drafter enabled (max_batch_size={int(max_batch_size)})")

        vision_encoder = None
        tower_mode = ""
        mm_min_p = int(os.environ.get("QWEN4_VISION_MIN_PIXELS", "65536"))
        vid_on = os.environ.get("QWEN4_VIDEO", "0") == "1"
        vis_on = os.environ.get("QWEN4_VISION", "0") == "1" or vid_on
        vlim = get_video_limits()
        vid_min_p = vlim.default_min_pixels
        vid_max_p = vlim.default_max_pixels
        if vid_on:
            install_video_safety_hooks()
            vid_min_p, vid_max_p = validate_video_pixel_budget(
                vid_min_p, vid_max_p, max_model_len=int(max_seq_len)
            )
        if vis_on:
            tower_mode = os.environ.get("QWEN4_VISION_MODE", "cpu_bf16")
            default_max_p = "4194304" if tower_mode.startswith("tt_") else "1048576"
            mm_max_p = int(os.environ.get("QWEN4_VISION_MAX_PIXELS", default_max_p))
            max_cache = int(os.environ.get("QWEN4_VISION_CACHE_ENTRIES", "32"))
            max_cache_bytes = int(os.environ.get("QWEN4_VISION_CACHE_BYTES", str(384 * 1024 * 1024)))
            vision_encoder = Qwen4VisionEncoder(
                ckpt_dir,
                tower_mode=tower_mode,
                max_cache_entries=max_cache,
                max_cache_bytes=max_cache_bytes,
                min_pixels=mm_min_p,
                max_pixels=mm_max_p,
                video_min_pixels=vid_min_p,
                video_max_pixels=vid_max_p,
                device=mesh_device,
            )
            logger.info(
                f"[Qwen4 vLLM] Vision encoder enabled (mode={tower_mode}, video={vid_on}, "
                f"load={vision_encoder.load_time_s:.2f}s, cache={max_cache}, "
                f"img_pixels=[{mm_min_p}, {mm_max_p}], vid_pixels=[{vid_min_p}, {vid_max_p}])"
            )
        else:
            mm_max_p = int(os.environ.get("QWEN4_VISION_MAX_PIXELS", "1048576"))

        from vllm_tt_plugin.prefix_resume import REGISTRY

        max_snaps = int(os.environ.get("QWEN4_PREFIX_MAX_SNAPSHOTS", "32"))
        REGISTRY.configure(
            align=2048,
            block_size=_BLOCK_SIZE,
            max_snapshots=max_snaps,
            fork_hints=True,
            lookahead_tokens=(1 if mtp is not None else 0),
            tower_mode=tower_mode,
            mm_min_pixels=mm_min_p if vision_encoder is not None else 0,
            mm_max_pixels=mm_max_p if vision_encoder is not None else 0,
            video_min_pixels=vid_min_p if vid_on else 0,
            video_max_pixels=vid_max_p if vid_on else 0,
        )
        return cls(
            model, args, mesh_device, mtp=mtp, vision_encoder=vision_encoder,
            max_batch_size=int(max_batch_size),
        )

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
            if model._qsa_enabled:  # sparse decode or sparse prefill can occur
                # Allocate QSA DRAM buffers AFTER KV, MTP, and prefill/dense warmups so DRAM placement matches r8.0.1,
                # and strictly BEFORE any trace capture (Phase 2).
                model.allocate_qsa_buffers(mtp=self.mtp)
                # Warm every fixed prefill bucket with index active before capture so a <=256-token
                # follow-up above the switch never compiles prefill_write while a decode trace is live.
                for _b in (64, 128, 256, 512, 1024, 1280, 1536, 1792, 2048):
                    if model.args.max_seq_len >= _b:
                        model.reset()
                        self.mtp.reset()
                        model.prefill(torch.ones((1, _b), dtype=torch.long), mtp=self.mtp, force_qsa_index=True)
                        ttnn.synchronize_device(model.device)
                model.reset()
                self.mtp.reset()
                if model._qsa_decode_reachable:
                    # Eagerly warm the sparse decode bucket at startup so crossing the threshold
                    # only pays a ~0.12s trace capture, never a ~4s JIT compile.
                    model._qsa_index_active = True
                    model.seq_pos = int(model._qsa_threshold)
                    _sp_key = model._qsa_trace_key(model.seq_pos)
                    model.verify_two_step(tok0, draft0, self.mtp, use_trace=False)
                    v2w = getattr(model, "_v2_warmed_keys", None)
                    if v2w is None:
                        v2w = model._v2_warmed_keys = set()
                    v2w.add(_sp_key)
                    if self.sampled_mtp_available():
                        from models.demos.blackhole.qwen4.sampled_mtp import SamplingSpec
                        q_ids_w = torch.tensor([draft0], dtype=torch.int64)
                        q_probs_w = torch.ones(1, dtype=torch.float32)
                        # Requests without top_k (or above 60) use the host sampler. Each sampler marks the size it compiled itself.
                        for top_k in (20, 0):
                            w_spec = SamplingSpec(temperature=0.7, top_k=top_k, top_p=0.95, seed=0)
                            model.seq_pos = int(model._qsa_threshold)
                            model.verify_two_step_sampled(tok0, draft0, self.mtp, w_spec, q_ids_w, q_probs_w, use_trace=False)
                    # Requests MTP does not serve (logprobs, logit_bias, structured output, ...) use the plain step.
                    self._warm_plain_sparse_decode()
                model.reset()
                self.mtp.reset()
            if self.sampled_mtp_available():
                from models.demos.blackhole.qwen4.sampled_mtp import SamplingSpec

                # The host sampler at the dense size. Last in this phase, so that no buffer above moves.
                w_spec = SamplingSpec(temperature=0.7, top_k=0, top_p=0.95, seed=0)
                q_ids_w = torch.tensor([draft0], dtype=torch.int64)
                q_probs_w = torch.ones(1, dtype=torch.float32)
                _ = model.prefill(dummy_ids, mtp=self.mtp)
                model.verify_two_step_sampled(tok0, draft0, self.mtp, w_spec, q_ids_w, q_probs_w, use_trace=False)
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

    def _warm_plain_sparse_decode(self) -> None:
        """Run the trace body of the plain decode step once at the sparse switch, without capturing it, so that a later
        capture finds its programs. use_trace=False takes another path that builds none of them. A second call would
        capture, so a mode that already ran is left alone (vLLM runs the warm-up twice). The caller resets the model."""
        model = self.model[0]
        model._qsa_index_active = True
        model.seq_pos = int(model._qsa_threshold)
        if (False, model._qsa_trace_key(model.seq_pos)) not in (getattr(model, "_trace_warmed_modes", None) or ()):
            model.decode_step(1, use_trace=True, return_token_only=False)

    def _warm_requests_before_capture(self) -> None:
        """Run every prefill bucket once more now that all persistent buffers exist, so no request builds a program.

        ttnn picks some matmul layouts by the L1 that is free, which the first pass had more of, and prompts shorter
        than their bucket run masking ops a full bucket skips. A program built later costs time in a request, and with
        decode traces live it allocates memory the traces do not know of."""
        model = self.model[0]
        limit = model.args.max_seq_len
        if self.max_batch_size > 1 and self.mtp is not None:
            model.warm_b2_mtp(self.mtp)  # first: it allocates buffers that stay
        if model.warm_multi_sparse(self.mtp):
            logger.info("[Qwen4 vLLM] Batched steps with sparse rows warmed before trace capture")
        for qsa in (False, True) if model._qsa_scratch is not None else (False,):
            for bucket in (64, 128, 256, 512, 1024, 1280, 1536, 1792, 2048):
                for tokens in (bucket, bucket - 1, 2048 + bucket - 1):  # full, padded, padded second chunk
                    if tokens <= limit:
                        model.reset()
                        if self.mtp is not None:
                            self.mtp.reset()
                        model.prefill(torch.ones((1, tokens), dtype=torch.long), mtp=self.mtp, force_qsa_index=qsa)
        model.reset()
        # The sparse decision is taken here, with room left for the traces, and never changes afterwards.
        model.decide_sparse_prefill()
        t0 = time.time()
        if model.warm_sparse_prefill(self.mtp):
            logger.info(f"[Qwen4 vLLM] Sparse prefill buckets warmed before trace capture in {time.time() - t0:.1f}s")
        if self.mtp is not None:
            self.mtp.reset()
        if self.max_batch_size > 1:  # slot switches, with zero states
            model.save_active_to_slot(0)
            model.load_slot_to_active(0)
            for _ in range(2):  # reversed twice: back in place
                model.remap_batched_slots(torch.arange(self.max_batch_size - 1, -1, -1))
            model.reset()
        ttnn.synchronize_device(model.device)
        logger.info("[Qwen4 vLLM] Prefill buckets warmed again with all persistent buffers in place")

    def warmup_model_decode(self, *args, **kwargs):
        enable_trace = kwargs.get("enable_trace", True)
        model = self.model[0]
        model._sparse_prefill_defer = True
        # Phase 1: ALL eager warmups and persistent buffer allocations MUST complete
        # BEFORE any begin_trace_capture(), otherwise persistent L1/DRAM buffers (e.g.
        # GDN M=1 native_frontend/fused_output inboxes and _dec_* staging buffers) are
        # placed in free memory that active MTP traces overwrite on execution.
        if self.mtp_available():
            self.mtp.zero_kv_blocks([1])
            self.mtp_warmup(capture=False)
        else:
            # Warm all fixed prefill buckets before any decode trace capture so persistent
            # program-cache buffers (e.g. tiled reshape mapping tables) are never allocated
            # while a decode trace is live.
            for _b in (64, 128, 256, 512, 1024, 1280, 1536, 1792, 2048):
                if model.args.max_seq_len >= _b:
                    model.reset()
                    model.prefill(torch.ones((1, _b), dtype=torch.long), mtp=None)
                    ttnn.synchronize_device(model.device)
            model.reset()
            if model._qsa_enabled:  # sparse decode or sparse prefill can occur
                # Warm one eager dense decode step before allocating QSA buffers so _embed_dev
                # and decode-side persistent tensors are placed identically to r8.0.1.
                model.prefill(torch.ones((1, 4), dtype=torch.long), mtp=None)
                _ = model.decode_step(1, use_trace=False, return_token_only=False)
                ttnn.synchronize_device(model.device)
                model.reset()
                model.allocate_qsa_buffers(mtp=None)
                for _b in (64, 128, 256, 512, 1024, 1280, 1536, 1792, 2048):
                    if model.args.max_seq_len >= _b:
                        model.reset()
                        model.prefill(torch.ones((1, _b), dtype=torch.long), mtp=None, force_qsa_index=True)
                        ttnn.synchronize_device(model.device)
                model.reset()
                if model._qsa_decode_reachable:
                    self._warm_plain_sparse_decode()
                model.reset()
            logger.info("[Qwen4 vLLM] Plain prefill buckets warmed up before decode trace capture")
        if self.max_batch_size > 1:
            # Eagerly compile batched decode kernels for B=2 (and B=4 if capacity>=4) using no-op (-1) positions.
            W = model._page_table_width
            for _b in (2, 4):
                if _b <= self.max_batch_size:
                    _pt = torch.zeros(_b, W, dtype=torch.int32)
                    _ = model.decode_batched([0] * _b, [-1] * _b, _pt, use_trace=False, bucket=_b)
            logger.info(f"[Qwen4 vLLM] Batched decode kernels compiled (max_batch_size={self.max_batch_size})")
        if enable_trace:
            four_tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            model.reset()
            _ = model.prefill(four_tokens, mtp=None)
            # Step 1 warms unified M=1 body eagerly and allocates all M=1 persistent buffers.
            _ = model.decode_step(1, use_trace=True, return_token_only=False)
            self._warm_requests_before_capture()
            _ = model.prefill(four_tokens, mtp=None)
            # Phase 2: Capture traces (all persistent buffers already allocated).
            _ = model.decode_step(2, use_trace=True, return_token_only=False)
            model.reset()
            logger.info("[Qwen4 vLLM] Plain M=1 unified trace warmed up (return_token_only=False)")
            if self.mtp_available():
                self.mtp_warmup(capture=True)
        if model._sparse_prefill_fits is None:  # no trace capture, so not decided yet
            model.decide_sparse_prefill()
        if model._sparse_prefill_fits:
            from models.demos.blackhole.qwen4.qsa_sparse_prefill import l1_need

            l1 = int(ttnn.get_memory_view(model.device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank)
            need = l1_need(int(model.args.max_seq_len))
            (logger.info if l1 >= need else logger.warning)(
                f"[Qwen4 vLLM] {'Sparse prefill L1 after trace capture' if l1 >= need else 'SPARSE_PREFILL_L1_SHORT'}: free {l1}, need {need} B/core"
            )
        try:
            mv = ttnn.get_memory_view(model.device, ttnn.BufferType.DRAM)
            nb = int(mv.num_banks)
            alloc_gib = nb * mv.total_bytes_allocated_per_bank / (1024**3)
            free_gib = nb * mv.total_bytes_free_per_bank / (1024**3)
            largest_gib = nb * mv.largest_contiguous_bytes_free_per_bank / (1024**3)
            logger.info(
                f"[DRAM_HEADROOM] banks={nb} alloc={alloc_gib:.2f}GiB free={free_gib:.2f}GiB largest_free_block={largest_gib:.2f}GiB"
            )
        except Exception as exc:
            logger.warning(f"[DRAM_HEADROOM] query failed: {exc}")

    def prefill_forward(self, tokens, page_table, kv_cache, prompt_lens, **kwargs):
        from vllm_tt_plugin.prefix_resume import REGISTRY

        model = self.model[0]
        # Per-request sampler/speculation state must NEVER be carried over across requests
        self._last_topk_payload = None
        self._last_draft_dist = None

        if self.max_batch_size > 1:
            return self._prefill_forward_batched(tokens, page_table, kv_cache, prompt_lens, **kwargs)

        seq_len = int(prompt_lens[0]) if prompt_lens is not None else int(tokens.shape[1])
        input_ids = tokens[:1, :seq_len].to(torch.long).cpu()
        full_ids_1d = input_ids[0].numpy()

        start_pos_arg = kwargs.get("start_pos")
        start_pos = int(torch.as_tensor(start_pos_arg).reshape(-1)[0].item()) if start_pos_arg is not None else 0
        req_ids = kwargs.get("prefill_request_ids")
        req_id = req_ids[0] if req_ids else None
        mm_keys_list = kwargs.get("mm_keys")
        mm0 = tuple(mm_keys_list[0]) if (mm_keys_list and mm_keys_list[0]) else ()

        if page_table is not None:
            pt_row0 = page_table[0].clone()
            n_used0 = (seq_len + _BLOCK_SIZE - 1) // _BLOCK_SIZE
            if n_used0 < pt_row0.numel():
                pt_row0[n_used0:] = 0
            model.set_page_table_row(pt_row0)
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
            snap = REGISTRY.take(full_ids_1d, start_pos, request_id=req_id, mm=mm0)
            model.restore_resume_state(snap, start_pos=start_pos)
        else:
            start_pos = 0
            model.reset()
            if self.mtp is not None:
                self.mtp.reset()

        vision_embeds_by_span = None
        all_img_grid = None
        all_vid_grid = None
        pv_list = kwargs.get("pixel_values")
        grid_list = kwargs.get("image_grid_thw")
        mod_list = kwargs.get("mm_modalities")
        if self.vision_encoder is not None and pv_list and pv_list[0] is not None and grid_list and grid_list[0] is not None:
            mm_meta0 = [tuple(m) for m in mm0] if mm0 else None
            mods0 = mod_list[0] if (mod_list and mod_list[0] is not None) else None
            vision_embeds_by_span, all_img_grid, all_vid_grid = self.vision_encoder.encode_request_mm(
                pv_list[0], grid_list[0], modalities_list=mods0, mm_items_meta=mm_meta0, skip_before=start_pos,
            )
            logger.info(
                f"[QWEN4_VISION] prefill seq_len={seq_len} start={start_pos} "
                f"encoded_spans={len(vision_embeds_by_span)} stats={self.vision_encoder.stats} "
                f"decode_stats={DECODE_CACHE.stats}"
            )

        snapshot_cb = None
        if REGISTRY.active and page_table is not None and seq_len > 2048:
            pt_list = page_table[0].to(torch.int64).cpu().tolist()
            last_full = ((seq_len - 1) // 2048) * 2048

            def _snapshot_cb(s1: int) -> None:
                need_last = (s1 == last_full) and (not REGISTRY.has(full_ids_1d, s1, mm=mm0))
                need_fork = REGISTRY.wanted(full_ids_1d, s1, mm=mm0)
                if need_last or need_fork:
                    payload, nbytes = model.capture_resume_state()
                    REGISTRY.put(full_ids_1d, s1, pt_list, payload, nbytes, mm=mm0)

            snapshot_cb = _snapshot_cb

        has_any_grid = (all_img_grid is not None) or (all_vid_grid is not None)
        if start_pos > 0 and has_any_grid and vision_embeds_by_span:
            model.rope.build_request_rope(
                input_ids, image_grid_thw=all_img_grid, video_grid_thw=all_vid_grid
            )
        logits = model.prefill(
            input_ids, mtp=self.mtp, start_pos=start_pos, snapshot_cb=snapshot_cb,
            vision_embeds_by_span=vision_embeds_by_span,
            image_grid_thw=(all_img_grid if start_pos == 0 else None),
            video_grid_thw=(all_vid_grid if start_pos == 0 else None),
            keep_staged_rope=(start_pos > 0 and has_any_grid and bool(vision_embeds_by_span)),
        )  # [vocab_size] FP32
        out = logits.reshape(1, 1, -1)
        rope_deltas = torch.zeros(1, dtype=torch.long)
        return out, rope_deltas

    def _prefill_forward_batched(self, tokens, page_table, kv_cache, prompt_lens, **kwargs):
        from vllm_tt_plugin.prefix_resume import REGISTRY, token_key

        model = self.model[0]

        N = int(tokens.shape[0])
        plens = [int(prompt_lens[u]) for u in range(N)] if prompt_lens is not None else [int(tokens.shape[1])] * N
        start_pos_arg = kwargs.get("start_pos")
        if start_pos_arg is not None:
            sp_flat = torch.as_tensor(start_pos_arg).reshape(-1).tolist()
            starts = [int(sp_flat[u]) for u in range(N)]
        else:
            starts = [0] * N
        empty_slots = kwargs.get("empty_slots")
        slots = [int(s) for s in empty_slots] if empty_slots is not None else list(range(N))
        req_ids = kwargs.get("prefill_request_ids")
        final_rows = kwargs.get("prefill_final_rows")
        next_tokens = kwargs.get("prefill_next_tokens")
        full_toks_mm = kwargs.get("prefill_full_token_ids")
        mm_keys_list = kwargs.get("mm_keys")
        pv_list = kwargs.get("pixel_values")
        grid_list = kwargs.get("image_grid_thw")
        mod_list = kwargs.get("mm_modalities")

        pt_cpu = page_table if isinstance(page_table, torch.Tensor) else ttnn.to_torch(page_table)
        if self.mtp is not None and REGISTRY.enabled:
            self._drain_zero_mtp_blocks()

        out_logits = []
        for u in range(N):
            slot = slots[u]
            spos = starts[u]
            plen = plens[u]
            is_final = True if final_rows is None else bool(final_rows[u])
            req_id = req_ids[u] if (req_ids is not None and u < len(req_ids)) else None
            input_ids = tokens[u : u + 1, :plen].to(torch.long).cpu()
            full_ids_1d = input_ids[0].numpy()

            pt_row_u = pt_cpu[u].clone()
            n_used_u = (plen + _BLOCK_SIZE - 1) // _BLOCK_SIZE
            if n_used_u < pt_row_u.numel():
                pt_row_u[n_used_u:] = 0
            model.set_page_table_row(pt_row_u)
            # Lazy flush: only save active L1 state to DRAM if switching away from a DIFFERENT live slot
            if self._active_l1_dirty and self._active_l1_slot is not None and self._active_l1_slot != slot:
                model.save_active_to_slot(self._active_l1_slot)
                self._active_l1_dirty = False
            if self.mtp is not None and not REGISTRY.enabled:
                pt_ids = [int(b) for b in pt_cpu[u].to(torch.int64).cpu().tolist() if int(b) > 0]
                n_used = (plen + _BLOCK_SIZE - 1) // _BLOCK_SIZE
                self.mtp.zero_kv_blocks(pt_ids[:n_used])

            mm_u = tuple(mm_keys_list[u]) if (mm_keys_list and u < len(mm_keys_list) and mm_keys_list[u]) else ()
            is_chunk_cont = False
            if spos == 0:
                model.reset()
                if self.mtp is not None:
                    self.mtp.reset()
                self._slot_prefill_pos.pop(slot, None)
            elif slot in self._slot_prefill_pos and self._slot_prefill_pos[slot] == (spos, req_id, token_key(full_ids_1d, spos, mm=mm_u)):
                # Chunked prefill continuation: only reload from DRAM if another slot overwrote L1.
                # The position alone is not enough: an aborted request leaves its entry behind, and the slot's next
                # request can resume from its own snapshot at the same position.
                is_chunk_cont = True
                if self._active_l1_slot != slot:
                    model.load_slot_to_active(slot)
                model.seq_pos = spos
                model.rope.rope_delta = model._slot_rope_deltas.get(slot, 0)
                model.rope.set_request_table(model._slot_req_rope.get(slot))
                model.set_qsa_index_flags(self._slot_index_flags[slot])
            elif REGISTRY.active:
                snap = REGISTRY.take(full_ids_1d, spos, request_id=req_id, mm=mm_u)
                model.restore_resume_state(snap, start_pos=spos)
                self._slot_prefill_pos.pop(slot, None)
            else:
                spos = 0
                model.reset()
                if self.mtp is not None:
                    self.mtp.reset()
                self._slot_prefill_pos.pop(slot, None)

            vision_embeds_u = None
            all_img_grid_u = None
            all_vid_grid_u = None
            full_ids_rope_u = None
            if (
                self.vision_encoder is not None
                and pv_list and u < len(pv_list) and pv_list[u] is not None
                and grid_list and u < len(grid_list) and grid_list[u] is not None
            ):
                mm_meta_u = [tuple(m) for m in mm_u] if mm_u else None
                mods_u = mod_list[u] if (mod_list and u < len(mod_list) and mod_list[u] is not None) else None
                vision_embeds_u, all_img_grid_u, all_vid_grid_u = self.vision_encoder.encode_request_mm(
                    pv_list[u], grid_list[u], modalities_list=mods_u, mm_items_meta=mm_meta_u, skip_before=spos,
                )
                if full_toks_mm and u < len(full_toks_mm) and full_toks_mm[u] is not None:
                    full_ids_rope_u = torch.tensor([full_toks_mm[u]], dtype=torch.long)

            snapshot_cb = None
            if REGISTRY.active and plen > 2048:
                pt_list = pt_cpu[u].to(torch.int64).cpu().tolist()
                last_full = ((plen - 1) // 2048) * 2048

                def _snapshot_cb(s1: int, _ids=full_ids_1d, _pt=pt_list, _lf=last_full, _mm=mm_u) -> None:
                    need_last = (s1 == _lf) and (not REGISTRY.has(_ids, s1, mm=_mm))
                    need_fork = REGISTRY.wanted(_ids, s1, mm=_mm)
                    if need_last or need_fork:
                        payload, nbytes = model.capture_resume_state()
                        REGISTRY.put(_ids, s1, _pt, payload, nbytes, mm=_mm)

                snapshot_cb = _snapshot_cb

            # Capture snapshot at chunk boundary only if final chunk's last_full or fork-hinted (matches r4)
            if REGISTRY.active and spos > 0 and (spos % 2048 == 0) and plen > spos and is_chunk_cont:
                last_full_u = ((plen - 1) // 2048) * 2048
                need_last_u = is_final and (spos == last_full_u) and (not REGISTRY.has(full_ids_1d, spos, mm=mm_u))
                need_fork_u = REGISTRY.wanted(full_ids_1d, spos, mm=mm_u)
                if need_last_u or need_fork_u:
                    pt_list = pt_cpu[u].to(torch.int64).cpu().tolist()
                    payload, nbytes = model.capture_resume_state()
                    REGISTRY.put(full_ids_1d, spos, pt_list, payload, nbytes, mm=mm_u)

            has_any_grid_u = (all_img_grid_u is not None) or (all_vid_grid_u is not None)
            if spos > 0 and not is_chunk_cont and has_any_grid_u and vision_embeds_u:
                rope_ids_u = full_ids_rope_u if full_ids_rope_u is not None else input_ids
                model.rope.build_request_rope(
                    rope_ids_u, image_grid_thw=all_img_grid_u, video_grid_thw=all_vid_grid_u
                )
            next_tok_u = next_tokens[u] if (next_tokens is not None and u < len(next_tokens)) else None
            lg_u = model.prefill(
                input_ids, mtp=self.mtp, start_pos=spos, snapshot_cb=snapshot_cb,
                is_final=is_final, next_tok_for_mtp=next_tok_u,
                vision_embeds_by_span=vision_embeds_u,
                image_grid_thw=(all_img_grid_u if spos == 0 else None),
                video_grid_thw=(all_vid_grid_u if spos == 0 else None),
                full_ids_for_rope=full_ids_rope_u,
                keep_staged_rope=(is_chunk_cont or (spos > 0 and has_any_grid_u and bool(vision_embeds_u))),
            )
            model._slot_rope_deltas[slot] = int(getattr(model.rope, "rope_delta", 0))
            if is_final:
                model._slot_req_rope.pop(slot, None)
            else:
                model._slot_req_rope[slot] = model.rope.request_table()
            model.set_slot_index(slot, plen if is_final else None)
            # Keep live state in active L1 lazily; flush to DRAM only when switching slots or entering B>=2
            self._active_l1_slot = slot
            self._active_l1_dirty = True
            if is_final:
                self._slot_prefill_pos.pop(slot, None)
                if self.mtp is not None:
                    self._last_prefill_drafts[slot] = (
                        getattr(model, "_last_prefill_draft", None),
                        getattr(model, "_last_prefill_draft_logits", None),
                    )
            else:
                self._slot_prefill_pos[slot] = (plen, req_id, token_key(full_ids_1d, plen, mm=mm_u))
                self._slot_index_flags[slot] = model.qsa_index_flags()
            out_logits.append(lg_u.reshape(1, -1))

        out = torch.stack(out_logits, dim=0)  # [N, 1, vocab_size]
        rope_deltas = torch.zeros(N, dtype=torch.long)
        return out, rope_deltas

    def _apply_slot_remap(self, slot_remap) -> None:
        if slot_remap is None or self.max_batch_size <= 1:
            return
        model = self.model[0]
        if self._active_l1_dirty and self._active_l1_slot is not None:
            model.save_active_to_slot(self._active_l1_slot)
            self._active_l1_dirty = False
        model.remap_batched_slots(slot_remap)
        remap_list = (slot_remap.reshape(-1).tolist() if isinstance(slot_remap, torch.Tensor) else list(slot_remap))
        old_pp = dict(self._slot_prefill_pos)
        self._slot_prefill_pos = {
            dst: old_pp[int(src)]
            for dst, src in enumerate(remap_list)
            if int(src) in old_pp
        }
        old_if = dict(self._slot_index_flags)
        self._slot_index_flags = {dst: old_if[int(src)] for dst, src in enumerate(remap_list) if int(src) in old_if}
        old_pd = dict(self._last_prefill_drafts)
        self._last_prefill_drafts = {
            dst: old_pd[int(src)]
            for dst, src in enumerate(remap_list)
            if int(src) in old_pd
        }
        old_rd = dict(model._slot_rope_deltas)
        model._slot_rope_deltas = {
            dst: old_rd[int(src)]
            for dst, src in enumerate(remap_list)
            if int(src) in old_rd
        }
        old_iu = dict(model._slot_index_upto)
        model._slot_index_upto = {dst: old_iu[int(src)] for dst, src in enumerate(remap_list) if int(src) in old_iu}
        old_rr = dict(model._slot_req_rope)
        model._slot_req_rope = {
            dst: old_rr[int(src)]
            for dst, src in enumerate(remap_list)
            if int(src) in old_rr
        }
        self._active_l1_slot = None

    def clear_req_draft_state(self, req_ids) -> None:
        """The plugin calls this with every finished, aborted or preempted request before the next prefill."""
        for rid in req_ids:
            self._per_req_draft_dist.pop(rid, None)
        self._slot_prefill_pos = {s: e for s, e in self._slot_prefill_pos.items() if e[1] not in req_ids}
        self._slot_index_flags = {s: f for s, f in self._slot_index_flags.items() if s in self._slot_prefill_pos}

    def mtp_first_drafts(
        self,
        first_token: int,
        first_position: int,
        request=None,
        *,
        req_id: str | None = None,
        slot: int | None = None,
        from_prefill: bool = True,
    ):
        model = self.model[0]
        if not from_prefill:
            tok = int(first_token)
            if request is not None:
                qd = (torch.tensor([tok], dtype=torch.int64), torch.ones(1, dtype=torch.float32))
                if req_id is not None:
                    self._per_req_draft_dist[req_id] = qd
                if slot in (None, 0):
                    self._last_draft_dist = qd
            else:
                if req_id is not None:
                    self._per_req_draft_dist[req_id] = None
                if slot in (None, 0):
                    self._last_draft_dist = None
            return [tok]

        if slot is not None and slot in self._last_prefill_drafts:
            prefill_draft, prefill_draft_logits = self._last_prefill_drafts.pop(slot)
        else:
            prefill_draft = getattr(model, "_last_prefill_draft", None)
            prefill_draft_logits = getattr(model, "_last_prefill_draft_logits", None)

        if request is not None and prefill_draft_logits is not None:
            from collections import Counter
            from models.demos.blackhole.qwen4.sampled_mtp import (
                P_DRAFT,
                build_processed_dist_from_raw,
                gumbel_enabled,
                philox_uniform,
                sample_from_dist,
                sample_gumbel_exact_from_raw,
            )

            spec = self._request_to_spec(request)
            prompt_set = set(request.prompt) if (request.prompt is not None and spec.repetition_penalty != 1.0) else None
            output_counts = Counter(request.outputs) if (request.outputs and spec.has_penalties) else None
            if gumbel_enabled():
                d0, _ = sample_gumbel_exact_from_raw(
                    prefill_draft_logits, spec, int(first_position),
                    prompt_set=prompt_set, output_counts=output_counts, k_cand=64,
                )
                qd = (torch.tensor([d0], dtype=torch.int64), torch.ones(1, dtype=torch.float32))
            else:
                q_ids, q_probs, _ = build_processed_dist_from_raw(
                    prefill_draft_logits, spec, prompt_set=prompt_set, output_counts=output_counts, k_cand=256
                )
                u_d = philox_uniform(spec.seed, int(first_position), P_DRAFT)
                d0 = sample_from_dist(q_ids, q_probs, u_d)
                qd = (q_ids, q_probs)
            if req_id is not None:
                self._per_req_draft_dist[req_id] = qd
            if self.max_batch_size == 1 or slot in (None, 0):
                self._last_draft_dist = qd
            return [int(d0)]
        if req_id is not None:
            self._per_req_draft_dist[req_id] = None
        if self.max_batch_size == 1 or slot in (None, 0):
            self._last_draft_dist = None
        if prefill_draft is not None:
            return [int(prefill_draft)]
        return [int(first_token)]

    def mtp_step(
        self,
        committed_token: int,
        drafts,
        position: int,
        page_table_row,
        request=None,
        *,
        req_id: str | None = None,
        slot_remap=None,
    ):
        from vllm_tt_plugin.prefix_resume import REGISTRY

        model = self.model[0]
        if self.max_batch_size > 1:
            if slot_remap is not None:
                self._apply_slot_remap(slot_remap)
            if self._active_l1_slot != 0:
                if self._active_l1_dirty and self._active_l1_slot is not None:
                    model.save_active_to_slot(self._active_l1_slot)
                    self._active_l1_dirty = False
                model.load_slot_to_active(0)
                self._active_l1_slot = 0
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
        if self.max_batch_size > 1:
            model.begin_solo_step()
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
            from models.demos.blackhole.qwen4.sampled_mtp import gumbel_enabled
            from models.demos.blackhole.qwen4.tile_gumbel import can_run_ondevice_gumbel
            _pen_already_ondev = (
                req_id is not None
                and gumbel_enabled()
                and can_run_ondevice_gumbel(spec)
                and getattr(model, "_v2g_pen_state", None) == (req_id, int(model.seq_pos))
            )
            prompt_set = None if _pen_already_ondev else (set(request.prompt) if (request.prompt is not None and spec.repetition_penalty != 1.0) else None)
            output_counts = None if _pen_already_ondev else (Counter(request.outputs) if (request.outputs and spec.has_penalties) else None)
            qd = self._per_req_draft_dist.get(req_id) if req_id is not None else self._last_draft_dist
            if qd is None:
                qd = self._last_draft_dist
            if qd is not None:
                q_ids, q_probs = qd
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
                req_id=req_id,
                use_trace=True,
            )
            next_qd = (next_q_ids, next_q_probs)
            if req_id is not None:
                self._per_req_draft_dist[req_id] = next_qd
            self._last_draft_dist = next_qd
            if self.max_batch_size > 1:
                model.end_solo_step()
                self._active_l1_dirty = True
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
        if self.max_batch_size > 1:
            model.end_solo_step()
            self._active_l1_dirty = True
        emitted = [t0, t1] if accepted else [t0]
        return emitted, [next_draft]

    def mtp_step_b2(
        self,
        committed_tokens,
        drafts_list,
        positions,
        page_table_rows,
        req_ids,
        requests=None,
        *,
        slot_remap=None,
        final_only_gens=None,
    ):
        from collections import Counter
        from vllm_tt_plugin.prefix_resume import REGISTRY

        model = self.model[0]
        if slot_remap is not None:
            self._apply_slot_remap(slot_remap)
        if self._active_l1_dirty and self._active_l1_slot is not None:
            model.save_active_to_slot(self._active_l1_slot)
            self._active_l1_dirty = False
        self._active_l1_slot = None
        self._last_topk_payload = None

        if self.mtp is not None:
            if REGISTRY.enabled:
                self._drain_zero_mtp_blocks()
            else:
                to_zero = []
                for s in range(2):
                    pt_row = page_table_rows[s]
                    if pt_row is None:
                        continue
                    pt_list = (
                        [int(b) for b in pt_row]
                        if isinstance(pt_row, (list, tuple))
                        else pt_row.to(torch.int64).cpu().tolist()
                    )
                    pos_s = int(positions[s])
                    for p_slot in (pos_s, pos_s + 1):
                        b_idx = p_slot // _BLOCK_SIZE
                        if 0 <= b_idx < len(pt_list):
                            bid = int(pt_list[b_idx])
                            if bid > 0 and bid not in self._active_req_mtp_blocks:
                                self._active_req_mtp_blocks.add(bid)
                                to_zero.append(bid)
                if to_zero:
                    self.mtp.zero_kv_blocks(to_zero)

        W = model._page_table_width
        pt2 = torch.zeros((2, W), dtype=torch.int32)
        for s in range(2):
            row = page_table_rows[s]
            if isinstance(row, torch.Tensor):
                row_t = row.reshape(-1).to(torch.int32)
                n = min(W, int(row_t.numel()))
                pt2[s, :n] = row_t[:n]
            else:
                n = min(W, len(row))
                if n > 0:
                    pt2[s, :n] = torch.tensor(row[:n], dtype=torch.int32)

        specs = [None, None]
        q_dists = [None, None]
        prompt_sets = [None, None]
        output_counts_list = [None, None]
        any_sampled = False
        for s in range(2):
            req_s = requests[s] if (requests is not None and s < len(requests)) else None
            if req_s is not None:
                any_sampled = True
                spec_s = self._request_to_spec(req_s)
                specs[s] = spec_s
                prompt_sets[s] = (
                    set(req_s.prompt)
                    if (req_s.prompt is not None and spec_s.repetition_penalty != 1.0)
                    else None
                )
                output_counts_list[s] = (
                    Counter(req_s.outputs)
                    if (req_s.outputs and spec_s.has_penalties)
                    else None
                )
                qd = self._per_req_draft_dist.get(req_ids[s])
                if qd is None:
                    qd = (
                        torch.tensor([int(drafts_list[s][0])], dtype=torch.int64),
                        torch.ones(1, dtype=torch.float32),
                    )
                q_dists[s] = qd

        if not getattr(self, "_verify_op_mtp_b2_logged", False):
            self._verify_op_mtp_b2_logged = True
            logger.info(
                f"[VERIFY_OP] Qwen4ForCausalLM.mtp_step_b2 active "
                f"(sampled={any_sampled}, positions={[int(positions[0]), int(positions[1])]})"
            )

        emitted_list, accepted_list, next_drafts, next_q_dists, _ = model.verify_batched_b2_mtp1(
            [int(committed_tokens[0]), int(committed_tokens[1])],
            [int(drafts_list[0][0]), int(drafts_list[1][0])],
            [int(positions[0]), int(positions[1])],
            pt2,
            self.mtp,
            specs=(specs if any_sampled else None),
            q_dists=(q_dists if any_sampled else None),
            prompt_sets=(prompt_sets if any_sampled else None),
            output_counts_list=(output_counts_list if any_sampled else None),
            use_trace=True,
            final_only_gens=final_only_gens,
        )
        for s in range(2):
            self._per_req_draft_dist[req_ids[s]] = next_q_dists[s]
        if next_q_dists[0] is not None:
            self._last_draft_dist = next_q_dists[0]
        return emitted_list, [[int(next_drafts[0])], [int(next_drafts[1])]]

    def decode_forward(self, tokens, start_pos, page_table, kv_cache, **kwargs):
        model = self.model[0]
        use_tr = bool(kwargs.get("enable_trace", True))
        if self.max_batch_size > 1:
            slot_remap = kwargs.get("slot_remap")
            if slot_remap is not None:
                self._apply_slot_remap(slot_remap)

            pos_list = [int(p) for p in torch.as_tensor(start_pos).reshape(-1).tolist()]
            tok_list = [int(t) for t in torch.as_tensor(tokens).reshape(-1).tolist()]
            active_indices = [i for i, p in enumerate(pos_list) if p >= 0]

            if len(active_indices) == 1 and active_indices[0] == 0:
                if self._active_l1_slot != 0:
                    if self._active_l1_dirty and self._active_l1_slot is not None:
                        model.save_active_to_slot(self._active_l1_slot)
                        self._active_l1_dirty = False
                    model.load_slot_to_active(0)
                    self._active_l1_slot = 0
                if page_table is not None:
                    model.set_page_table_row(page_table[0])
                model.seq_pos = pos_list[0]
                model.begin_solo_step()
                tok = tok_list[0]
                if self._fast_topk_enabled and use_tr:
                    self._last_topk_payload = model.decode_step(
                        tok, use_trace=True, return_token_only=False, return_topk=self._fast_topk_k
                    )
                    model.end_solo_step()
                    self._active_l1_dirty = True
                    return [self._topk_sentinel]
                self._last_topk_payload = None
                logits = model.decode_step(tok, use_trace=use_tr, return_token_only=False)
                model.end_solo_step()
                self._active_l1_dirty = True
                return [logits.reshape(1, 1, -1)]

            # Batched decode (B >= 2 or active slot > 0)
            if self._active_l1_dirty and self._active_l1_slot is not None:
                model.save_active_to_slot(self._active_l1_slot)
                self._active_l1_dirty = False
            self._active_l1_slot = None
            self._last_topk_payload = None
            max_idx = max(active_indices) if active_indices else 0
            bucket = 2 if max_idx < 2 else 4
            if not getattr(self, "_verify_op_batched_decode_logged", False):
                self._verify_op_batched_decode_logged = True
                logger.info(
                    f"[VERIFY_OP] Qwen4ForCausalLM.decode_forward BATCHED active "
                    f"(bucket={bucket}, active={len(active_indices)}, use_trace={use_tr})"
                )
            while len(tok_list) < bucket:
                tok_list.append(0)
            while len(pos_list) < bucket:
                pos_list.append(-1)
            pt_cpu = page_table if isinstance(page_table, torch.Tensor) else ttnn.to_torch(page_table)
            W = model._page_table_width
            pt_b = torch.zeros(bucket, W, dtype=torch.int32)
            rows_copy = min(bucket, int(pt_cpu.shape[0]))
            cols_copy = min(W, int(pt_cpu.shape[1]))
            pt_b[:rows_copy, :cols_copy] = pt_cpu[:rows_copy, :cols_copy].to(torch.int32)
            if self._fast_topk_enabled and use_tr:
                payload = model.decode_batched(
                    tok_list[:bucket], pos_list[:bucket], pt_b, use_trace=True, bucket=bucket,
                    return_topk=self._fast_topk_k,
                )
                payload["num_active"] = len(active_indices)
                self._last_topk_payload = payload
                return [torch.zeros((bucket, 1, 1), dtype=torch.float32)]
            logits_b = model.decode_batched(
                tok_list[:bucket], pos_list[:bucket], pt_b, use_trace=use_tr, bucket=bucket
            )  # [bucket, vocab_size] FP32
            return [logits_b.unsqueeze(1)]

        if page_table is not None:
            model.set_page_table_row(page_table[0])
        if start_pos is not None:
            model.seq_pos = int(torch.as_tensor(start_pos).reshape(-1)[0].item())
        tok = int(torch.as_tensor(tokens).reshape(-1)[0].item())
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
        """Fallback: materialize full [B, vocab_size] FP32 logits when fast top-K cannot apply."""
        payload = self._last_topk_payload
        self._last_topk_payload = None
        if payload is None:
            raise RuntimeError("No pending top-K payload to materialize")
        if payload.get("batched", False):
            n_act = int(payload.get("num_active", payload["batch"]))
            return payload["materialize"]()[:n_act]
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
        seeds: list[int] | None = None,
        positions: list[int] | None = None,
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

        from models.demos.blackhole.qwen4.sampled_mtp import (
            SamplingSpec,
            gumbel_enabled,
            sample_gumbel_exact_from_topk,
        )
        if gumbel_enabled() and seeds is not None and positions is not None:
            from collections import Counter

            is_bat = bool(payload.get("batched", False))
            sz = int(temperature.shape[0])
            V = int(payload["vocab_size"])
            out_toks = []
            for r in range(sz):
                top_ids = payload["top_ids"][r] if is_bat else payload["top_ids"]
                top_vals = payload["top_vals"][r] if is_bat else payload["top_vals"]
                tail_upper = float(payload["tail_uppers"][r]) if is_bat else float(payload["tail_upper"])
                rep = float(repetition_penalty[r].item()) if (not no_penalties and repetition_penalty is not None) else 1.0
                pres = float(presence_penalty[r].item()) if (not no_penalties and presence_penalty is not None) else 0.0
                freq = float(frequency_penalty[r].item()) if (not no_penalties and frequency_penalty is not None) else 0.0
                temp = float(temperature[r].item())
                tk = int(top_k[r].item())
                tp = float(top_p[r].item())
                row_spec = SamplingSpec(
                    temperature=temp,
                    top_k=tk,
                    top_p=tp,
                    min_p=0.0,
                    repetition_penalty=rep,
                    presence_penalty=pres,
                    frequency_penalty=freq,
                    seed=int(seeds[r]),
                )
                p_set = None
                if row_spec.repetition_penalty != 1.0 and prompt_tokens is not None:
                    p_set = {int(t) for t in prompt_tokens[r].tolist() if 0 <= int(t) < V}
                o_cnts = None
                if row_spec.has_penalties and output_tokens is not None:
                    o_cnts = Counter(int(t) for t in output_tokens[r].tolist() if 0 <= int(t) < V)
                tok = sample_gumbel_exact_from_topk(
                    top_ids, top_vals, tail_upper, V, row_spec, int(positions[r]),
                    prompt_set=p_set, output_counts=o_cnts,
                )
                if tok is None:
                    return None
                out_toks.append(int(tok))
            self._last_topk_payload = None
            return torch.tensor(out_toks, dtype=torch.int64)

        if payload.get("batched", False):
            sz = int(temperature.shape[0])
            V = int(payload["vocab_size"])
            out_toks = []
            for r in range(sz):
                top_ids = payload["top_ids"][r]
                top_vals = payload["top_vals"][r]
                K = int(top_vals.shape[0])
                tail_upper = float(payload["tail_uppers"][r])
                rep = float(repetition_penalty[r].item()) if repetition_penalty is not None else 1.0
                pres = float(presence_penalty[r].item()) if presence_penalty is not None else 0.0
                freq = float(frequency_penalty[r].item()) if frequency_penalty is not None else 0.0
                has_pen = (not no_penalties) and (rep != 1.0 or pres != 0.0 or freq != 0.0)
                if has_pen:
                    if rep < 1.0 or pres < 0.0 or freq < 0.0:
                        return None
                    from collections import Counter
                    from models.demos.blackhole.qwen4.sampled_mtp import SamplingSpec, apply_penalties_to_subset

                    p_set = None
                    if rep != 1.0 and prompt_tokens is not None:
                        p_set = {int(t) for t in prompt_tokens[r].tolist() if 0 <= int(t) < V}
                    o_cnts = None
                    if output_tokens is not None:
                        o_cnts = Counter(int(t) for t in output_tokens[r].tolist() if 0 <= int(t) < V)
                    pen_spec = SamplingSpec(repetition_penalty=rep, presence_penalty=pres, frequency_penalty=freq)
                    top_vals = apply_penalties_to_subset(top_vals, top_ids, pen_spec, p_set, o_cnts)

                temp = float(temperature[r].item())
                id_order = torch.argsort(top_ids, stable=True)
                top_ids = top_ids[id_order]
                top_vals = top_vals[id_order]
                vals_s, order = torch.sort(top_vals, descending=True, stable=True)
                ids_s = top_ids[order]

                if temp <= 0.0:
                    if has_pen and float(vals_s[0].item()) <= tail_upper:
                        return None
                    out_toks.append(int(ids_s[0].item()))
                    continue

                tk = int(top_k[r].item())
                tp = float(top_p[r].item())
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
                    return None

                scaled = (vals_s - vals_s[0]) / temp
                probs = torch.softmax(scaled, dim=-1)
                if tp < 1.0:
                    cum = torch.cumsum(probs, dim=-1)
                    keep = (cum - probs) < tp
                    keep[0] = True
                    probs = probs * keep.to(probs.dtype)
                    probs = probs / probs.sum().clamp(min=1e-12)

                gen = generators.get(r, None) if generators else None
                u = float(torch.rand(1, generator=gen).item())
                cdf = torch.cumsum(probs, dim=-1)
                idx = int(torch.searchsorted(cdf, u).item())
                if idx >= int(ids_s.shape[0]):
                    idx = int(ids_s.shape[0]) - 1
                out_toks.append(int(ids_s[idx].item()))

            self._last_topk_payload = None
            return torch.tensor(out_toks, dtype=torch.int64)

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
