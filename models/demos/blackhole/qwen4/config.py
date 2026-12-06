"""Model configuration for Qwen/Qwen4-35B-A3B on single Blackhole P150."""

from __future__ import annotations

import json
from pathlib import Path


class Qwen4ModelArgs:
    """Configuration object compatible with Qwen3.6's GDN, FullAttn, MoE, and RoPE modules
    plus Qwen4-specific Hyper-Connections, PLE, and QSA Indexer parameters."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        max_seq_len: int = 8192,
        max_batch_size: int = 1,
        n_layers_override: int | None = None,
        num_experts_override: int | None = None,
        vocab_size_override: int | None = None,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        cfg_path = self.checkpoint_dir / "config.json"
        if cfg_path.exists():
            raw = json.loads(cfg_path.read_text())
            tc = raw.get("text_config", raw)
        else:
            raw = {}
            tc = {}

        # Core transformer dims (identical to Qwen3.6-35B-A3B)
        self.dim = int(tc.get("hidden_size", 2048))
        self.n_layers = int(n_layers_override if n_layers_override is not None else tc.get("num_hidden_layers", 40))
        self.vocab_size = int(vocab_size_override if vocab_size_override is not None else tc.get("vocab_size", 248320))
        self.norm_eps = float(tc.get("rms_norm_eps", 1e-6))
        self.max_seq_len = int(max_seq_len)
        self.max_batch_size = int(max_batch_size)
        self.num_devices = 1

        # Layer types: every 4th layer (3, 7, 11, ..., 39) is full_attention
        layer_types = tc.get("layer_types")
        if layer_types and len(layer_types) >= self.n_layers:
            self.layer_types = list(layer_types[: self.n_layers])
        else:
            interval = int(tc.get("full_attention_interval", 4))
            self.layer_types = [
                "full_attention" if (i + 1) % interval == 0 else "linear_attention"
                for i in range(self.n_layers)
            ]

        # Full attention
        self.n_heads = int(tc.get("num_attention_heads", 16))
        self.n_kv_heads = int(tc.get("num_key_value_heads", 2))
        self.head_dim = int(tc.get("head_dim", 256))
        rope_p = tc.get("rope_parameters", {})
        self.partial_rotary_factor = float(rope_p.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
        self.rope_head_dim = int(self.head_dim * self.partial_rotary_factor)  # 64
        self.rope_theta = float(rope_p.get("rope_theta", 10_000_000.0))
        self.mrope_section = list(rope_p.get("mrope_section", [11, 11, 10]))
        self.rope_attention_scaling = 1.0
        self.spatial_merge_size = int(raw.get("vision_config", {}).get("spatial_merge_size", 2))
        self.image_token_id = int(raw.get("image_token_id", 248056))
        self.video_token_id = int(raw.get("video_token_id", 248057))

        # GDN (linear attention)
        self.linear_num_key_heads = int(tc.get("linear_num_key_heads", 16))
        self.linear_key_head_dim = int(tc.get("linear_key_head_dim", 128))
        self.linear_num_value_heads = int(tc.get("linear_num_value_heads", 32))
        self.linear_value_head_dim = int(tc.get("linear_value_head_dim", 128))
        self.linear_conv_kernel_dim = int(tc.get("linear_conv_kernel_dim", 4))
        self.linear_q_dim = self.linear_num_key_heads * self.linear_key_head_dim  # 2048
        self.linear_k_dim = self.linear_num_key_heads * self.linear_key_head_dim  # 2048
        self.linear_v_dim = self.linear_num_value_heads * self.linear_value_head_dim  # 4096
        # CRITICAL Qwen4 difference vs Qwen3.6: sigmoid output gate in GDN RMSNormGated!
        self.output_gate_type = str(tc.get("output_gate_type", "sigmoid"))
        self.mamba_ssm_dtype = str(tc.get("mamba_ssm_dtype", "float32"))

        # MoE
        self.is_moe = True
        self.num_experts = int(num_experts_override if num_experts_override is not None else tc.get("num_experts", 256))
        self.num_experts_per_tok = int(tc.get("num_experts_per_tok", 8))
        self.moe_intermediate_size = int(tc.get("moe_intermediate_size", 512))
        self.shared_expert_intermediate_size = int(tc.get("shared_expert_intermediate_size", 512))

        # Qwen4 Hyper-Connections
        self.hc_count = int(tc.get("hc_count", 4))
        self.hc_lowrank = int(tc.get("hc_lowrank", 256))
        self.hc_hidden_size = self.hc_count * self.dim  # 8192

        # Qwen4 PLE (1-indexed layer IDs in config -> [2] means layer_idx == 1)
        self.ple_layer_ids = list(tc.get("ple_layer_ids", [2]))
        self.ple_embed_dim = int(tc.get("ple_embed_dim", 2048))
        self.ple_conv_kernel_size = int(tc.get("ple_conv_kernel_size", 4))
        self.ngram_size = int(tc.get("ngram_size", 3))
        self.heads_per_ngram = int(tc.get("heads_per_ngram", 8))
        self.split_ngram_parts = int(tc.get("split_ngram_parts", 128))
        eos = tc.get("eos_token_id", 248044)
        self.eos_token_id = int(eos[0] if isinstance(eos, list) else eos)

        # Qwen4 QSA Sparse Indexer
        self.indexer_n_heads = int(tc.get("indexer_n_heads", 4))
        self.indexer_kv_heads = int(tc.get("indexer_kv_heads", 1))
        self.indexer_head_dim = int(tc.get("indexer_head_dim", 128))
        self.indexer_compress_ratio = int(tc.get("indexer_compress_ratio", 4))
        self.indexer_budget = int(tc.get("indexer_budget", 2048))

        # Compatibility flags expected by Qwen36GatedAttention / Qwen36GatedDeltaNet / Qwen36MoE
        self.use_paged_attention = False

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "full_attention"

    def has_ple(self, layer_idx: int) -> bool:
        return (layer_idx + 1) in self.ple_layer_ids
