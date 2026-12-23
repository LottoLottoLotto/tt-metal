# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 Vision Tower (V1: exact host-CPU BF16) + bounded LRU embedding cache.

Bit-identical to upstream Transformers 5.27.0 ``Qwen4MoeVisionModel`` (446.57M params,
851.8 MiB BF16, 27 ViT layers, 2D axial RoPE, bilinear align_corners=True pos_embed
interpolation, 2x2 PatchMerger -> out_hidden_size=2048).

Provides ``Qwen4VisionEncoder`` with:
  - ``tower_mode`` tag (``"cpu_bf16"`` in V1; ``"tt_bfp8"`` in V2) included in all cache/snapshot keys
  - Bounded host LRU embedding cache keyed by ``(content_hash, grid_thw, min_pixels, max_pixels, tower_mode)``
  - Prefix-hit skip: images whose token span ends at or before ``start_pos`` are never re-encoded
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    q_f, k_f = q.float(), k.float()
    cos_f, sin_f = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q_f * cos_f) + (_rotate_half(q_f) * sin_f)
    k_embed = (k_f * cos_f) + (_rotate_half(k_f) * sin_f)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


def _interp_axis_taps_weights(index: torch.Tensor, size: torch.Tensor, side: int) -> tuple[torch.Tensor, torch.Tensor]:
    index = index.to(torch.float32)
    src = index * (side - 1) / torch.clamp(size - 1, min=1)
    floor = torch.floor(src)
    offsets = torch.arange(0, 2, device=index.device)
    taps = (floor.long()[:, None] + offsets).clamp(0, side - 1)
    distance = (src[:, None] - floor[:, None] - offsets).abs()
    weights = (1 - distance).clamp(min=0)
    return taps, weights


def _vision_interp_indices_weights(
    grid_thw: torch.Tensor, num_grid_per_side: int, spatial_merge_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    side = num_grid_per_side
    merge = spatial_merge_size
    device = grid_thw.device
    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(int(counts.sum().item()), device=device) - starts) % (heights * widths)
    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col
    h_taps, h_weights = _interp_axis_taps_weights(row, heights, side)
    w_taps, w_weights = _interp_axis_taps_weights(col, widths, side)
    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, 4)
    return indices, weights


def _vision_position_ids(grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    device = grid_thw.device
    pos_list = []
    for t, h, w in grid_thw.tolist():
        hpos, wpos = torch.meshgrid(
            torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
        )
        bshape = (h // spatial_merge_size, spatial_merge_size, w // spatial_merge_size, spatial_merge_size)
        hpos = hpos.reshape(bshape).transpose(1, 2).flatten()
        wpos = wpos.reshape(bshape).transpose(1, 2).flatten()
        pos_list.append(torch.stack([hpos, wpos], dim=-1).repeat(t, 1))
    return torch.cat(pos_list, dim=0)


class _VisionPatchEmbed(nn.Module):
    def __init__(self, in_channels: int, hidden_size: int, temporal_patch_size: int, patch_size: int):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = hidden_size
        self.temporal_patch_size = temporal_patch_size
        self.patch_size = patch_size
        k = (temporal_patch_size, patch_size, patch_size)
        self.proj = nn.Conv3d(in_channels, hidden_size, kernel_size=k, stride=k, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(-1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size)
        return self.proj(x.to(dtype=self.proj.weight.dtype)).view(-1, self.embed_dim)


class _VisionAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scaling = self.head_dim**-0.5
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[0]
        q, k, v = self.qkv(x).reshape(seq_len, 3, self.num_heads, self.head_dim).permute(1, 0, 2, 3).unbind(0)
        q, k = _apply_rotary_pos_emb_vision(q, k, cos, sin)
        q = q.transpose(0, 1).unsqueeze(0)  # [1, H, S, D]
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        if len(lengths) == 1:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=self.scaling)
        else:
            qs = torch.split(q, lengths, dim=2)
            ks = torch.split(k, lengths, dim=2)
            vs = torch.split(v, lengths, dim=2)
            out = torch.cat(
                [F.scaled_dot_product_attention(qi, ki, vi, is_causal=False, scale=self.scaling) for qi, ki, vi in zip(qs, ks, vs)],
                dim=2,
            )
        out = out.squeeze(0).transpose(0, 1).reshape(seq_len, -1).contiguous()
        return self.proj(out)


class _VisionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.linear_fc1 = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(intermediate_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(F.gelu(self.linear_fc1(x), approximate="tanh"))


class _VisionBlock(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.attn = _VisionAttention(hidden_size, num_heads)
        self.mlp = _VisionMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cu_seqlens, cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class _VisionPatchMerger(nn.Module):
    def __init__(self, hidden_size: int, spatial_merge_size: int, out_hidden_size: int):
        super().__init__()
        self.merged_dim = hidden_size * (spatial_merge_size**2)
        self.norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.merged_dim, self.merged_dim, bias=True)
        self.linear_fc2 = nn.Linear(self.merged_dim, out_hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x).view(-1, self.merged_dim)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class Qwen4VisionTower(nn.Module):
    """Exact pure-PyTorch Qwen4 vision tower matching Transformers 5.27.0 ``Qwen4MoeVisionModel``."""

    def __init__(self, vision_cfg: dict[str, Any]):
        super().__init__()
        self.hidden_size = int(vision_cfg["hidden_size"])
        self.intermediate_size = int(vision_cfg["intermediate_size"])
        self.depth = int(vision_cfg["depth"])
        self.num_heads = int(vision_cfg["num_heads"])
        self.in_channels = int(vision_cfg.get("in_channels", 3))
        self.patch_size = int(vision_cfg["patch_size"])
        self.temporal_patch_size = int(vision_cfg["temporal_patch_size"])
        self.spatial_merge_size = int(vision_cfg["spatial_merge_size"])
        self.num_position_embeddings = int(vision_cfg["num_position_embeddings"])
        self.out_hidden_size = int(vision_cfg["out_hidden_size"])
        self.num_grid_per_side = int(round(math.sqrt(self.num_position_embeddings)))

        self.patch_embed = _VisionPatchEmbed(
            self.in_channels, self.hidden_size, self.temporal_patch_size, self.patch_size
        )
        self.pos_embed = nn.Embedding(self.num_position_embeddings, self.hidden_size)
        self.blocks = nn.ModuleList(
            [_VisionBlock(self.hidden_size, self.intermediate_size, self.num_heads) for _ in range(self.depth)]
        )
        self.merger = _VisionPatchMerger(self.hidden_size, self.spatial_merge_size, self.out_hidden_size)

        # Axial 2D RoPE inverse frequencies (head_dim // 2, theta=10000.0)
        head_dim = self.hidden_size // self.num_heads
        spatial_dim = head_dim // 2
        rope_theta = float((vision_cfg.get("rope_parameters") or {}).get("rope_theta", 10000.0))
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
        # Keep inv_freq strictly FP32 (plain attribute, never truncated by .to(dtype=torch.bfloat16)!)
        self._inv_freq_fp32 = inv_freq

    def fast_pos_embed_interpolate(self, grid_thw: torch.Tensor) -> torch.Tensor:
        """Exact bilinear align_corners=True positional embedding interpolation (used by DropInVisionTransformer)."""
        grid_thw = grid_thw.to(dtype=torch.long, device=self.pos_embed.weight.device).reshape(-1, 3)
        interp_idx, interp_w = _vision_interp_indices_weights(
            grid_thw, self.num_grid_per_side, self.spatial_merge_size
        )
        return (self.pos_embed(interp_idx) * interp_w[:, :, None]).sum(1).to(self.pos_embed.weight.dtype)

    @property
    def dtype(self) -> torch.dtype:
        return self.pos_embed.weight.dtype

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        grid_thw = grid_thw.to(dtype=torch.long, device=pixel_values.device).reshape(-1, 3)
        interp_idx, interp_w = _vision_interp_indices_weights(
            grid_thw, self.num_grid_per_side, self.spatial_merge_size
        )
        pos_ids = _vision_position_ids(grid_thw, self.spatial_merge_size)
        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0, dtype=torch.int32
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        x = self.patch_embed(pixel_values)
        pos_embeds = (self.pos_embed(interp_idx) * interp_w[:, :, None]).sum(1)
        x = x + pos_embeds.to(x.dtype)

        freqs = pos_ids[..., None].float() * self._inv_freq_fp32.to(device=x.device, dtype=torch.float32)
        cos = freqs.cos().flatten(1)
        sin = freqs.sin().flatten(1)
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)

        for blk in self.blocks:
            x = blk(x, cu_seqlens, cos, sin)
        return self.merger(x)

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: str | Path, dtype: torch.dtype = torch.bfloat16) -> "Qwen4VisionTower":
        ckpt = Path(checkpoint_dir)
        cfg = json.loads((ckpt / "config.json").read_text())
        tower = cls(cfg["vision_config"]).to(dtype=dtype).eval()
        sd = {}
        vis_weights = os.environ.get("QWEN4_VISION_WEIGHTS", "").strip()
        if vis_weights:
            vp = Path(vis_weights)
            files = [vp] if vp.is_file() else sorted(vp.glob("*.safetensors"))
            for fp in files:
                with safe_open(str(fp), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        nk = k[len("model.visual.") :] if k.startswith("model.visual.") else k
                        sd[nk] = f.get_tensor(k).to(dtype=dtype)
        else:
            idx = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
            by_shard: dict[str, list[str]] = {}
            for k, sh in idx.items():
                if k.startswith("model.visual."):
                    by_shard.setdefault(sh, []).append(k)
            for sh, keys in by_shard.items():
                with safe_open(str(ckpt / sh), framework="pt", device="cpu") as f:
                    for k in keys:
                        sd[k[len("model.visual.") :]] = f.get_tensor(k).to(dtype=dtype)
        missing, unexpected = tower.load_state_dict(sd, strict=False)
        missing = [k for k in missing if k != "inv_freq"]
        if missing or unexpected:
            raise RuntimeError(f"Vision weight load mismatch: missing={missing}, unexpected={unexpected}")
        return tower


def _build_tt_vision_tower(checkpoint_dir: str | Path, mesh_device, cpu_tower: Qwen4VisionTower, precision: str = "bf16"):
    """Build P150 lean-L1 DropInVisionTransformer on the shared mesh_device."""
    import ttnn
    from types import SimpleNamespace

    os.environ["QWEN36_VISION_L1_LEAN"] = "1"
    os.environ["QWEN36_VISION_HIFI"] = "1"
    os.environ["QWEN36_VISION_PRECISION"] = precision

    import importlib
    from models.demos.blackhole.qwen36.tt.vision import lean
    importlib.reload(lean)
    from models.demos.blackhole.qwen36.tt.vision.model import DropInVisionTransformer
    from models.demos.blackhole.qwen36.tt.vision.vision_model_config import VisionModelArgs

    ckpt = Path(checkpoint_dir)
    raw_cfg = json.loads((ckpt / "config.json").read_text())

    class _DictNamespace(SimpleNamespace):
        def to_dict(self):
            return raw_cfg

    class _Qwen4VisionModelArgs(VisionModelArgs):
        def _set_hf_params(self, ckpt_dir):
            self.hf_config = _DictNamespace(
                **{k: v for k, v in raw_cfg.items() if k not in ("text_config", "vision_config")},
                text_config=SimpleNamespace(**raw_cfg["text_config"]),
                vision_config=SimpleNamespace(**raw_cfg["vision_config"]),
            )
            merged_text = dict(raw_cfg["text_config"])
            merged_text.update({k: v for k, v in raw_cfg.items() if k not in ("text_config", "vision_config")})
            merged_text.setdefault("intermediate_size", merged_text.get("moe_intermediate_size", 512))
            self._set_params_from_dict(merged_text)
            merged_vis = dict(raw_cfg["vision_config"])
            merged_vis.update({k: v for k, v in raw_cfg.items() if k not in ("text_config", "vision_config")})
            self._set_vision_params({"vision_config": merged_vis})
            self.is_multimodal = True

        def create_tokenizer(self):
            return None

        def weight_cache_path(self, dtype):
            # Do not pollute shared text tensor-cache; in-memory load takes ~2s.
            return None

    prev_hf = os.environ.get("HF_MODEL")
    os.environ["HF_MODEL"] = str(ckpt)
    try:
        vargs = _Qwen4VisionModelArgs(
            mesh_device,
            max_batch_size=1,
            max_seq_len=16384,
            dummy_weights=False,
        )
    finally:
        if prev_hf is None:
            os.environ.pop("HF_MODEL", None)
        else:
            os.environ["HF_MODEL"] = prev_hf

    dtype = lean.WEIGHT_DTYPE or ttnn.bfloat8_b
    tt_tower = DropInVisionTransformer(
        reference_model=cpu_tower,
        model_args=vargs,
        dtype=dtype,
        debug=False,
    )
    # Free the 27 CPU ViT blocks + CPU merger (~815 MiB host RAM); only patch_embed + pos_embed remain on host.
    cpu_tower.blocks = nn.ModuleList()
    cpu_tower.merger = None
    return tt_tower


class Qwen4VisionEncoder:
    """Vision encoder supporting host-CPU BF16 (V1: ``cpu_bf16``) and P150 lean-L1 BFP8 (V2: ``tt_bfp8``)."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        tower_mode: str = "cpu_bf16",
        max_cache_entries: int = 32,
        max_cache_bytes: int = 384 * 1024 * 1024,
        min_pixels: int = 65536,
        max_pixels: int = 1048576,
        video_min_pixels: int = 4096,
        video_max_pixels: int = 25165824,
        device=None,
    ):
        self.tower_mode = tower_mode
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)
        self.video_min_pixels = int(video_min_pixels)
        self.video_max_pixels = int(video_max_pixels)
        self.max_cache_entries = max(0, int(max_cache_entries))
        self.max_cache_bytes = max(0, int(max_cache_bytes))
        self._cur_cache_bytes = 0
        t0 = time.time()
        self.tower = Qwen4VisionTower.from_checkpoint(checkpoint_dir, dtype=torch.bfloat16)
        self.spatial_merge_size = self.tower.spatial_merge_size
        self._tt_tower = None
        self.before_device_encode = None  # set by the server: releases the decode traces
        if tower_mode in ("tt_bf16", "tt_bfp8"):
            if device is None:
                raise ValueError(f"tower_mode={tower_mode!r} requires mesh_device via device=...")
            prec = "bf16" if tower_mode == "tt_bf16" else "bfp8"
            self._tt_tower = _build_tt_vision_tower(checkpoint_dir, device, self.tower, precision=prec)
            if os.environ.get("QWEN4_VISION_WARMUP", "1") == "1":
                self.warmup_time_s = self.warmup_buckets()
            else:
                self.warmup_time_s = 0.0
        elif tower_mode != "cpu_bf16":
            raise ValueError(f"Unsupported tower_mode={tower_mode!r}; expected 'cpu_bf16', 'tt_bf16', or 'tt_bfp8'")
        else:
            self.warmup_time_s = 0.0
        self.load_time_s = time.time() - t0
        self._lock = threading.Lock()
        self._lru: OrderedDict[tuple, torch.Tensor] = OrderedDict()
        self.stats = {"encodes": 0, "cache_hits": 0, "prefix_skips": 0, "total_encode_ms": 0.0}

    def warmup_buckets(self) -> float:
        """Precompile all vision sequence-length buckets up to ``max_pixels`` at startup."""
        if self._tt_tower is None:
            return 0.0
        t0 = time.perf_counter()
        max_patches = max(256, self.max_pixels // (self.tower.patch_size * self.tower.patch_size))
        buckets = [b for b in self._tt_tower._VISION_SEQ_BUCKETS if b <= max_patches]
        if not buckets or buckets[-1] < max_patches:
            next_b = self._tt_tower._bucket_seq_len(max_patches)
            if next_b not in buckets:
                buckets.append(next_b)
        patch_dim = self.tower.in_channels * self.tower.temporal_patch_size * self.tower.patch_size * self.tower.patch_size
        # Warm both exact-bucket (pad_marks=None) and padded (pad_marks!=None, b-4 patches) paths
        for b in buckets:
            for n_p in (b, max(16, b - 16)):
                h = 16
                w = max(2, (n_p // h) & ~1)
                n_actual = h * w
                pv = torch.zeros((n_actual, patch_dim), dtype=torch.bfloat16)
                g = torch.tensor([[1, h, w]], dtype=torch.long)
                _ = self._tt_tower.encode(pv, g)
        return time.perf_counter() - t0

    def encode_request_images(
        self,
        pixel_values_list: list[torch.Tensor | None],
        grid_thw_list: list[torch.Tensor | None],
        mm_items_meta: list[tuple[int, int, str]] | None = None,
        *,
        skip_before: int = 0,
    ) -> tuple[dict[tuple[int, int], torch.Tensor], torch.Tensor | None]:
        """Encode all images of one request that are NOT covered by ``skip_before``.

        Returns:
          - ``embeds_by_span``: mapping ``(offset, length) -> BF16 [length, 2048]`` for each image
            whose span extends past ``skip_before`` (skipped images are omitted so the tower never
            runs for them).
          - ``all_grid_thw``: ``[N_imgs, 3]`` int64 tensor for M-RoPE ``build_request_rope`` (or None).
        """
        grids_all: list[torch.Tensor] = []
        embeds_by_span: dict[tuple[int, int], torch.Tensor] = {}
        merge_sq = self.spatial_merge_size**2

        for idx, (pv, g) in enumerate(zip(pixel_values_list, grid_thw_list)):
            if g is None:
                continue
            g_1 = g.reshape(-1, 3).to(dtype=torch.long, device="cpu")
            grids_all.append(g_1)
            gt, gh, gw = int(g_1[0, 0].item()), int(g_1[0, 1].item()), int(g_1[0, 2].item())
            n_toks = (gt * gh * gw) // merge_sq
            if mm_items_meta is not None and idx < len(mm_items_meta):
                off, length, ident = mm_items_meta[idx]
            else:
                off, length, ident = -1, n_toks, ""

            # 1. Prefix-hit skip: image lies strictly inside the resumed prefix [0, skip_before).
            if off >= 0 and (off + length) <= skip_before:
                self.stats["prefix_skips"] += 1
                continue

            cache_key = (ident, gt, gh, gw, self.min_pixels, self.max_pixels, self.tower_mode) if ident else None
            emb = None
            if cache_key is not None and self.max_cache_entries > 0:
                with self._lock:
                    hit = self._lru.get(cache_key)
                    if hit is not None:
                        self._lru.move_to_end(cache_key)
                        emb = hit
                        self.stats["cache_hits"] += 1

            if emb is None:
                if pv is None:
                    raise RuntimeError(f"Missing pixel_values for uncached image idx={idx} (off={off}, skip_before={skip_before})")
                ts = time.perf_counter()
                if self._tt_tower is not None:
                    emb = self._encode_on_device(pv, g_1)
                else:
                    emb = self.tower(pv.to(dtype=torch.bfloat16, device="cpu"), g_1).contiguous()
                dt_ms = (time.perf_counter() - ts) * 1000.0
                self.stats["encodes"] += 1
                self.stats["total_encode_ms"] += dt_ms
                if cache_key is not None and self.max_cache_entries > 0:
                    with self._lock:
                        self._lru[cache_key] = emb
                        self._lru.move_to_end(cache_key)
                        while len(self._lru) > self.max_cache_entries:
                            self._lru.popitem(last=False)

            embeds_by_span[(off, length)] = emb

        all_grid = torch.cat(grids_all, dim=0) if grids_all else None
        return embeds_by_span, all_grid

    def _encode_on_device(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        # A new image size builds programs, and those must not meet live decode traces.
        if self.before_device_encode is not None:
            self.before_device_encode()
        return self._tt_tower.encode(pixel_values.to(dtype=torch.bfloat16, device="cpu"), grid_thw).contiguous()

    def encode_request_mm(
        self,
        pixel_values_list: list[torch.Tensor | None],
        grid_thw_list: list[torch.Tensor | None],
        modalities_list: list[str] | None = None,
        mm_items_meta: list[tuple] | None = None,
        *,
        skip_before: int = 0,
    ) -> tuple[dict[tuple[int, int], torch.Tensor], torch.Tensor | None, torch.Tensor | None]:
        """Encode all image and video items of one request NOT covered by ``skip_before``.

        Returns ``(embeds_by_span, all_image_grid_thw, all_video_grid_thw)``.
        Each entry in ``embeds_by_span`` maps ``(offset, length) -> BF16 [N_pad_toks, 2048]``.
        For images ``N_pad_toks == length``; for videos ``N_pad_toks < length`` because
        per-frame-pair ``<t.x seconds><|vision_start|>...<|vision_end|>`` tokens are interleaved.
        """
        img_grids: list[torch.Tensor] = []
        vid_grids: list[torch.Tensor] = []
        embeds_by_span: dict[tuple[int, int], torch.Tensor] = {}
        merge_sq = self.spatial_merge_size**2

        for idx, (pv, g) in enumerate(zip(pixel_values_list, grid_thw_list)):
            mod = modalities_list[idx] if (modalities_list is not None and idx < len(modalities_list)) else "image"
            if g is None:
                continue
            g_1 = g.reshape(-1, 3).to(dtype=torch.long, device="cpu")
            if mod == "video":
                vid_grids.append(g_1)
            else:
                img_grids.append(g_1)
            gt, gh, gw = int(g_1[0, 0].item()), int(g_1[0, 1].item()), int(g_1[0, 2].item())
            n_toks = (gt * gh * gw) // merge_sq
            if mm_items_meta is not None and idx < len(mm_items_meta):
                m_entry = mm_items_meta[idx]
                off, length, ident = int(m_entry[0]), int(m_entry[1]), str(m_entry[2])
                extra_key = tuple(m_entry[3:]) if len(m_entry) > 3 else ()
            else:
                off, length, ident, extra_key = -1, n_toks, "", ()

            # 1. Prefix-hit skip: item lies strictly inside the resumed prefix [0, skip_before).
            if off >= 0 and (off + length) <= skip_before:
                self.stats["prefix_skips"] += 1
                continue

            if mod == "video":
                eff_lo, eff_hi = self.video_min_pixels, self.video_max_pixels
            else:
                eff_lo, eff_hi = self.min_pixels, self.max_pixels
            cache_key = (
                (mod, ident, gt, gh, gw, eff_lo, eff_hi, extra_key, self.tower_mode)
                if ident
                else None
            )
            emb = None
            if cache_key is not None and self.max_cache_entries > 0:
                with self._lock:
                    hit = self._lru.get(cache_key)
                    if hit is not None:
                        self._lru.move_to_end(cache_key)
                        emb = hit
                        self.stats["cache_hits"] += 1

            if emb is None:
                if pv is None:
                    raise RuntimeError(
                        f"Missing pixel_values for uncached {mod} idx={idx} (off={off}, skip_before={skip_before})"
                    )
                ts = time.perf_counter()
                if self._tt_tower is not None:
                    emb = self._encode_on_device(pv, g_1)
                else:
                    emb = self.tower(pv.to(dtype=torch.bfloat16, device="cpu"), g_1).contiguous()
                dt_ms = (time.perf_counter() - ts) * 1000.0
                self.stats["encodes"] += 1
                self.stats["total_encode_ms"] += dt_ms
                if cache_key is not None and self.max_cache_entries > 0:
                    eb = int(emb.numel() * emb.element_size())
                    if self.max_cache_bytes <= 0 or eb <= self.max_cache_bytes:
                        with self._lock:
                            old = self._lru.pop(cache_key, None)
                            if old is not None:
                                self._cur_cache_bytes -= int(old.numel() * old.element_size())
                            self._lru[cache_key] = emb
                            self._cur_cache_bytes += eb
                            self._lru.move_to_end(cache_key)
                            while (
                                len(self._lru) > self.max_cache_entries
                                or (self.max_cache_bytes > 0 and self._cur_cache_bytes > self.max_cache_bytes)
                            ) and self._lru:
                                _, ev = self._lru.popitem(last=False)
                                self._cur_cache_bytes -= int(ev.numel() * ev.element_size())

            embeds_by_span[(off, length)] = emb

        all_img_grid = torch.cat(img_grids, dim=0) if img_grids else None
        all_vid_grid = torch.cat(vid_grids, dim=0) if vid_grids else None
        return embeds_by_span, all_img_grid, all_vid_grid
