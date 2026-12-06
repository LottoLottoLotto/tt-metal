"""Lazy sharded weight mapping for Qwen/Qwen4-35B-A3B.

Reads one tensor at a time from the HuggingFace sharded safetensors checkpoint,
skipping:
  - vision encoder (`visual.*`)
  - MTP weights (`mtp.*`, loaded separately by MTP loader)
  - 41 GB PLE n-gram embedding shards (`ple_embedding.*`, mmap'd directly by HostNGramTable)

Matches Qwen3.6's internal key conventions for GDN, FullAttention, and MoE so all
existing Blackhole P150 Qwen3.6 modules reuse directly without modification.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Dict

import torch
import ttnn

LINEAR_Q_DIM = 2048
LINEAR_K_DIM = 2048


class LazyQwen4MoeStateDict(Mapping):
    """Read one remapped tensor at a time from a Qwen4-35B-A3B HF checkpoint.

    Optionally accepts `native_experts_dir` containing pre-quantized BFP4 tiled
    routed expert tensors (`layers.{i}.mlp.experts.{gate_up_proj,down_proj}.tensorbin`)
    so Qwen36MoE can load them directly to P150 DRAM.
    """

    def __init__(self, checkpoint: str | Path, native_experts_dir: str | Path | None = None):
        from safetensors import safe_open

        self.checkpoint = Path(checkpoint)
        self.native_experts_dir = Path(native_experts_dir) if native_experts_dir is not None else None
        self._native_meta: dict = {}
        if self.native_experts_dir is not None:
            meta_p = self.native_experts_dir / "experts_meta.json"
            if not meta_p.exists():
                meta_p = self.native_experts_dir / "meta.json"
            if not meta_p.exists():
                raise FileNotFoundError(
                    f"native_experts_dir={self.native_experts_dir} missing experts_meta.json / meta.json"
                )
            self._native_meta = json.loads(meta_p.read_text())
            print(f"[WeightMapping] Native experts enabled: {self.native_experts_dir} ({len(self._native_meta)} entries)", flush=True)
        self._safe_open = safe_open
        with (self.checkpoint / "model.safetensors.index.json").open() as stream:
            index = json.load(stream)["weight_map"]
        self._entries: Dict[str, tuple[str, str, str | None]] = {}
        for source_name, shard_name in index.items():
            if (
                "visual" in source_name
                or source_name.startswith("mtp.")
                or ".ple_embedding." in source_name
            ):
                continue
            for name, selector in self._remapped_names(source_name):
                if name in self._entries:
                    raise ValueError(f"Duplicate remapped checkpoint key: {name}")
                self._entries[name] = (source_name, shard_name, selector)

    @staticmethod
    def _remapped_names(source_name: str):
        name = source_name
        for prefix in ("model.language_model.", "model."):
            if name.startswith(prefix):
                name = name[len(prefix) :]
                break
        if name == "embed_tokens.weight":
            return (("tok_embeddings.weight", None),)
        if source_name == "lm_head.weight":
            return (("output.weight", None),)
        if name.endswith(".linear_attn.in_proj_qkv.weight"):
            return ((name.replace(".linear_attn.in_proj_qkv.weight", ".linear_attn.qkv_proj.weight"), None),)
        if name.endswith(".linear_attn.conv1d.weight"):
            base = name.removesuffix("conv1d.weight")
            return (
                (base + "q_conv.weight", "q"),
                (base + "k_conv.weight", "k"),
                (base + "v_conv.weight", "v"),
            )
        return ((name, None),)

    def has_native_tensor(self, name: str) -> bool:
        if self.native_experts_dir is None:
            return False
        if name in self._native_meta and (self.native_experts_dir / name).is_dir():
            return True
        return (self.native_experts_dir / f"{name}.tensorbin").exists()

    def native_tensor(self, name: str, device):
        if self.native_experts_dir is None:
            raise KeyError(f"No native tensor for {name}")
        if name in self._native_meta and (self.native_experts_dir / name).is_dir():
            from models.demos.blackhole.qwen36.tt.native_moe_checkpoint import NativeExpertGroups

            entry = self._native_meta[name]
            return NativeExpertGroups(
                self.native_experts_dir / name,
                entry["source_shape"],
                group_size=entry.get("group_size", 16),
            )
        p = self.native_experts_dir / f"{name}.tensorbin"
        if p.exists():
            return ttnn.load_tensor(str(p), device=device)
        raise KeyError(f"No native tensor for {name}")

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)

    def __getitem__(self, name: str) -> torch.Tensor:
        source_name, shard_name, selector = self._entries[name]
        with self._safe_open(str(self.checkpoint / shard_name), framework="pt", device="cpu") as shard:
            tensor = shard.get_tensor(source_name)
        if selector is None:
            return tensor
        q_end = LINEAR_Q_DIM
        k_end = q_end + LINEAR_K_DIM
        if selector == "q":
            return tensor[:q_end]
        if selector == "k":
            return tensor[q_end:k_end]
        return tensor[k_end:]


class SubStateView(Mapping):
    """Prefix-filtered view over LazyQwen4MoeStateDict that preserves native_tensor hooks."""

    def __init__(self, parent: LazyQwen4MoeStateDict, prefix: str):
        self._parent = parent
        self._prefix = prefix if prefix.endswith(".") else prefix + "."
        self._keys = [k[len(self._prefix) :] for k in parent if k.startswith(self._prefix)]

    def has_native_tensor(self, key: str) -> bool:
        return self._parent.has_native_tensor(self._prefix + key)

    def native_tensor(self, key: str, device) -> ttnn.Tensor:
        return self._parent.native_tensor(self._prefix + key, device)

    def __iter__(self):
        return iter(self._keys)

    def __len__(self):
        return len(self._keys)

    def __getitem__(self, key: str) -> torch.Tensor:
        return self._parent[self._prefix + key]
