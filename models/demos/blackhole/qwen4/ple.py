"""Qwen4 Per-Layer N-gram Embedding (PLE) — Host RAM table + unified [1, 4, rows, 2048] P150 device layer."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import time

import numpy as np
import torch
import ttnn

from models.common.modules.moe.tt_moe_local import decode_program_config
from models.demos.blackhole.qwen4.hc_kernels import hc_rmsnorm_pack, ple_conv_add, ple_conv_add_batched, ple_gate, ple_ring_commit
from models.demos.blackhole.qwen4.hyper_connection import group_rms_norm_4


class HostNGramTable:
    """Host-RAM / mmap N-gram embedding lookup matching Qwen4MoeTextNGramEmbedding exactly."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        eos_token_id: int = 248044,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        num_shards: int = 128,
        layer_idx: int = 1,
    ):
        from safetensors import safe_open

        self.checkpoint_dir = Path(checkpoint_dir)
        self.eos_token_id = eos_token_id
        self.ngram_size = ngram_size
        self.context_len = ngram_size - 1
        self.heads_per_ngram = heads_per_ngram
        self.ngram_heads = (ngram_size - 1) * heads_per_ngram
        self.num_shards = num_shards

        prefix = f"model.language_model.layers.{layer_idx}.ple.ple_embedding"
        with (self.checkpoint_dir / "model.safetensors.index.json").open() as f:
            wm = json.load(f)["weight_map"]

        def _load(name: str) -> torch.Tensor:
            shard_file = wm[name]
            with safe_open(str(self.checkpoint_dir / shard_file), framework="pt", device="cpu") as sf:
                return sf.get_tensor(name)

        self.layer_multipliers = _load(f"{prefix}.layer_multipliers").long()
        self.head_vocab_sizes = _load(f"{prefix}.ngram_heads_vocab_sizes").long()
        self.head_offsets = _load(f"{prefix}.ngram_heads_offsets").long()

        self._file_mmaps: dict[str, tuple[np.memmap, int, dict]] = {}
        self._shard_mmaps: list[tuple[np.memmap, int, int]] = []  # (mm_u16, base_u16_offset, head_dim)
        self._shard_row_starts = []
        self._q_mm = None
        self._s_mm = None

        int8_dir = self.checkpoint_dir.parent / "ple_int8"
        if (int8_dir / "ple_int8_meta.json").exists():
            imeta = json.loads((int8_dir / "ple_int8_meta.json").read_text())
            self.total_rows = int(imeta["total_rows"])
            self.head_dim = int(imeta["head_dim"])
            if os.environ.get("QWEN4_PLE_MMAP", "0") == "1":
                self._q_mm = np.memmap(int8_dir / "ple_int8.bin", mode="r", dtype=np.int8, shape=(self.total_rows, self.head_dim))
                self._s_mm = np.memmap(int8_dir / "ple_scales.bin", mode="r", dtype=np.float16, shape=(self.total_rows,))
                print(
                    f"[HostNGramTable] WARNING: QWEN4_PLE_MMAP=1 active — using NVMe mmap ({int8_dir}). "
                    "Expect ~+5.2 ms/step (~-33 tok/s) decode slowdown from NVMe page faults; "
                    "leave QWEN4_PLE_MMAP=0 (default) on hosts with >=64 GB RAM.",
                    flush=True,
                )
            else:
                t0 = time.perf_counter()
                self._q_mm = np.fromfile(int8_dir / "ple_int8.bin", dtype=np.int8).reshape(self.total_rows, self.head_dim)
                self._s_mm = np.fromfile(int8_dir / "ple_scales.bin", dtype=np.float16).reshape(self.total_rows)
                print(f"[HostNGramTable] Loaded 20.8 GB INT8 PLE table into Host RAM in {time.perf_counter() - t0:.2f}s", flush=True)
            self._context: dict[int, torch.Tensor] = {}
            return

        if os.environ.get("QWEN4_ALLOW_BF16_PLE_FALLBACK", "0") != "1":
            raise FileNotFoundError(
                f"INT8 PLE table not found at {int8_dir / 'ple_int8_meta.json'}. "
                "The shipped Qwen4-35B-A3B release requires ple_int8/ alongside hf/ in the weights snapshot "
                "to match published numerics. Set QWEN4_ALLOW_BF16_PLE_FALLBACK=1 only for development/reference runs."
            )

        row_cursor = 0
        for s in range(num_shards):
            key = f"{prefix}.ngram_embedding.shard_{s}.weight"
            fname = wm[key]
            if fname not in self._file_mmaps:
                fpath = str(self.checkpoint_dir / fname)
                with open(fpath, "rb") as f:
                    hlen = struct.unpack("<Q", f.read(8))[0]
                    hdr = json.loads(f.read(hlen))
                mm = np.memmap(fpath, mode="r", dtype=np.uint16)
                self._file_mmaps[fname] = (mm, 8 + hlen, hdr)
            mm, data_off, hdr = self._file_mmaps[fname]
            info = hdr[key]
            n_rows, h_dim = int(info["shape"][0]), int(info["shape"][1])
            s0 = int(info["data_offsets"][0])
            self._shard_mmaps.append((mm, (data_off + s0) // 2, h_dim))
            self._shard_row_starts.append(row_cursor)
            row_cursor += n_rows
        self._shard_row_starts_np = np.array(self._shard_row_starts, dtype=np.int64)
        self.head_dim = self._shard_mmaps[0][2]
        self.total_rows = row_cursor
        self._context: dict[int, torch.Tensor] = {}

    def warm_page_cache(self) -> None:
        """Hint Linux kernel to prefetch PLE mmap shards into Host RAM (eliminates decode NVMe page faults)."""
        import mmap

        for mm, _, _ in self._file_mmaps.values():
            try:
                mm._mmap.madvise(mmap.MADV_WILLNEED)
            except Exception:
                pass

    def reset(self, slot: int = 0) -> None:
        self._context.pop(slot, None)

    def get_context(self, slot: int = 0) -> torch.Tensor:
        ctx = self._context.get(slot)
        if ctx is None:
            return torch.full((1, self.context_len), self.eos_token_id, dtype=torch.long)
        return ctx.clone()

    def set_context(self, ctx: torch.Tensor, slot: int = 0) -> None:
        self._context[slot] = ctx.long().cpu().clone()

    def _shift_right_ignore_eos(self, token_ids: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat([eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1)
        segment_start = previous_eos + 1
        position_in_segment = positions.unsqueeze(0) - segment_start
        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
        shifted = token_ids.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def compute_ngram_ids(self, input_ids: torch.Tensor, slot: int = 0, update_cache: bool = True) -> torch.Tensor:
        input_ids = input_ids.long().cpu()
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        prev = self._context.get(slot)
        if prev is None:
            prev = input_ids.new_full((1, self.context_len), self.eos_token_id)

        token_history = torch.cat([prev, input_ids], dim=-1)
        if update_cache:
            self._context[slot] = token_history[:, -self.context_len :].clone()

        shifted_tokens = [self._shift_right_ignore_eos(token_history, s) for s in range(self.ngram_size)]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed = shifted_tokens[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted_tokens[pos] * self.layer_multipliers[pos])
            h_sizes = self.head_vocab_sizes[start_idx:end_idx]
            h_offs = self.head_offsets[start_idx:end_idx]
            ids = torch.remainder(mixed.unsqueeze(-1), h_sizes.view(1, 1, -1))
            blocks.append(ids + h_offs.view(1, 1, -1))

        return torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]

    def lookup(self, input_ids: torch.Tensor, slot: int = 0, update_cache: bool = True) -> torch.Tensor:
        ngram_ids = self.compute_ngram_ids(input_ids, slot=slot, update_cache=update_cache)
        flat_ids = ngram_ids.reshape(-1).numpy()
        T = ngram_ids.shape[1]
        if self._q_mm is not None:
            q = torch.from_numpy(self._q_mm[flat_ids]).to(torch.float32)
            sc = torch.from_numpy(self._s_mm[flat_ids]).to(torch.float32).unsqueeze(-1)
            return (q * sc).to(torch.bfloat16).reshape(1, T, self.ngram_heads * self.head_dim)
        shard_idxs = np.searchsorted(self._shard_row_starts_np, flat_ids, side="right") - 1
        local_rows = flat_ids - self._shard_row_starts_np[shard_idxs]

        out_np = np.empty((flat_ids.shape[0], self.head_dim), dtype=np.uint16)
        for i in range(flat_ids.shape[0]):
            mm, base, hd = self._shard_mmaps[int(shard_idxs[i])]
            off = base + int(local_rows[i]) * hd
            out_np[i] = mm[off : off + hd]
        return torch.from_numpy(out_np).view(torch.bfloat16).reshape(1, T, self.ngram_heads * self.head_dim)


class Qwen4PLELayer:
    """Device-side Qwen4MoeTextPLELayer operating directly on [1, 4, rows, 2048]."""

    def __init__(
        self,
        device,
        state_dict: dict[str, torch.Tensor],
        prefix: str = "layers.1.ple",
        hidden_size: int = 2048,
        hc_count: int = 4,
        ple_embed_dim: int = 2048,
        conv_kernel_size: int = 4,
        conv_dilation: int = 3,
        eps: float = 1e-6,
        weight_dtype: ttnn.DataType = ttnn.bfloat8_b,
    ):
        self.device = device
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.hc_hidden_size = hc_count * hidden_size
        self.ple_embed_dim = ple_embed_dim
        self.conv_kernel_size = conv_kernel_size
        self.conv_dilation = conv_dilation
        self.state_len = (conv_kernel_size - 1) * conv_dilation  # 9
        self.eps = eps
        self.inv_sqrt_d = 1.0 / math.sqrt(float(hidden_size))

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

        # key_proj: [8192, 2048] -> [1, 4, 2048, 2048] for prefill + [2048, 8192] 110-core decode!
        wk_raw = state_dict[f"{prefix}.key_proj.weight"]
        wk = (
            wk_raw
            .reshape(hc_count, hidden_size, ple_embed_dim)
            .permute(0, 2, 1)
            .unsqueeze(0)
            .contiguous()
            .to(torch.bfloat16)
        )
        self.w_key = ttnn.from_torch(wk, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.w_key_2d = ttnn.from_torch(
            wk_raw.T.contiguous().to(torch.bfloat16),
            dtype=weight_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.w_value = ttnn.from_torch(
            state_dict[f"{prefix}.value_proj.weight"].T.contiguous().to(torch.bfloat16),
            dtype=weight_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        grid = device.compute_with_storage_grid_size()
        grid_xy = (int(grid.x), int(grid.y))
        self.pc_key = decode_program_config(self.hc_hidden_size, ple_embed_dim, grid_xy, 8)
        self.pc_value = decode_program_config(hidden_size, ple_embed_dim, grid_xy, 8)

        self.norm_key_w = self._load_norm_4(state_dict[f"{prefix}.norm_key.weight"])
        self.norm_query_w = self._load_norm_4(state_dict[f"{prefix}.norm_query.weight"])
        self.norm_conv_w = self._load_norm_4(state_dict[f"{prefix}.norm_conv.weight"])

        # Dilated depthwise conv1d weight: [8192, 1, 4] -> 4 taps of [1, 4, 1, 2048] (BF16 for decode, FP32 for exact prefill)
        conv_w = state_dict[f"{prefix}.conv1d.weight"].squeeze(1).to(torch.bfloat16)  # [8192, 4]
        self.conv_taps: list[ttnn.Tensor] = []
        self.conv_taps_fp32: list[ttnn.Tensor] = []
        for k in range(conv_kernel_size):
            tk = conv_w[:, k].contiguous().reshape(1, hc_count, 1, hidden_size)
            self.conv_taps.append(
                ttnn.from_torch(tk, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            )
            self.conv_taps_fp32.append(
                ttnn.from_torch(tk.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            )
        self._conv_w_cpu = conv_w.float()
        self._conv_w_4 = conv_w.float().reshape(hc_count, hidden_size, conv_kernel_size)  # [4, 2048, 4]
        # Unified fixed-address persistent DRAM ring buffer [9 x [1, 4, 1, 2048]] shared by eager & traced PLE conv
        self._conv_ring: list[ttnn.Tensor] = [
            ttnn.from_torch(
                torch.zeros(1, hc_count, 1, hidden_size, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for _ in range(self.state_len)
        ]
        # Contiguous 9-row device history [1, 4, 9, 2048] ROW_MAJOR for zero-CPU-roundtrip prefill conv
        self._conv_hist_9 = ttnn.from_torch(
            torch.zeros(1, hc_count, self.state_len, hidden_size, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._conv_hist_cpu = torch.zeros((self.state_len, hc_count, hidden_size), dtype=torch.float32)

    def _load_norm_4(self, w: torch.Tensor) -> ttnn.Tensor:
        wp1 = (w.float() + 1.0).to(torch.bfloat16).reshape(1, self.hc_count, 1, self.hidden_size).contiguous()
        return ttnn.from_torch(wp1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def reset_state(self) -> None:
        z_host = ttnn.from_torch(
            torch.zeros(1, self.hc_count, 1, self.hidden_size, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        )
        for r in self._conv_ring:
            ttnn.copy_host_to_device_tensor(z_host, r)
        z9_host = ttnn.from_torch(
            torch.zeros(1, self.hc_count, self.state_len, self.hidden_size, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        ttnn.copy_host_to_device_tensor(z9_host, self._conv_hist_9)
        self._conv_hist_cpu.zero_()

    def snapshot_state(self) -> dict:
        """Capture PLE conv ring + prefill conv history to CPU for exact prefix resume (~0.56 MiB)."""
        ring_cpu = [ttnn.to_torch(r).to(torch.bfloat16).contiguous() for r in self._conv_ring]
        hist9_cpu = ttnn.to_torch(self._conv_hist_9).to(torch.bfloat16).contiguous()
        return {
            "conv_ring": ring_cpu,
            "conv_hist_9": hist9_cpu,
            "conv_hist_cpu": self._conv_hist_cpu.clone(),
        }

    def restore_state(self, snap: dict) -> None:
        """Restore PLE conv ring + prefill conv history in-place (preserving device addresses)."""
        for t_cpu, r_dev in zip(snap["conv_ring"], self._conv_ring):
            t_host = ttnn.from_torch(t_cpu.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            ttnn.copy_host_to_device_tensor(t_host, r_dev)
        h9_host = ttnn.from_torch(snap["conv_hist_9"].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(h9_host, self._conv_hist_9)
        self._conv_hist_cpu.copy_(snap["conv_hist_cpu"])

    def init_slot_rings(self, capacity: int) -> None:
        """Allocate per-slot CPU PLE conv rings ([9, 4, 2048] BF16) for concurrent batched decode."""
        self._slot_rings = {
            s: torch.zeros(self.state_len, self.hc_count, self.hidden_size, dtype=torch.bfloat16)
            for s in range(capacity)
        }

    def reset_slot_ring(self, slot: int) -> None:
        if hasattr(self, "_slot_rings") and slot in self._slot_rings:
            self._slot_rings[slot].zero_()

    def save_slot_from_active(self, slot: int) -> None:
        """Copy active device _conv_ring into CPU slot `slot` (exact BF16)."""
        if not hasattr(self, "_slot_rings"):
            return
        ring_cpu = torch.stack(
            [ttnn.to_torch(r).to(torch.bfloat16).reshape(self.hc_count, self.hidden_size) for r in self._conv_ring],
            dim=0,
        ).contiguous()
        self._slot_rings[slot].copy_(ring_cpu)

    def load_slot_to_active(self, slot: int) -> None:
        """Restore CPU slot `slot` into active device _conv_ring + _conv_hist_9 + _conv_hist_cpu."""
        if not hasattr(self, "_slot_rings") or slot not in self._slot_rings:
            return
        ring_s = self._slot_rings[slot]  # [9, 4, 2048] BF16
        for i, r_dev in enumerate(self._conv_ring):
            t_host = ttnn.from_torch(
                ring_s[i].reshape(1, self.hc_count, 1, self.hidden_size).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            )
            ttnn.copy_host_to_device_tensor(t_host, r_dev)
        h9 = ring_s.permute(1, 0, 2).unsqueeze(0).contiguous()  # [1, 4, 9, 2048]
        h9_host = ttnn.from_torch(h9, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(h9_host, self._conv_hist_9)
        self._conv_hist_cpu.copy_(ring_s.float())

    def build_batched_ring_inputs(self, slots: list[int], active_mask: list[bool], batch: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build [1, 4, batch, 2048] BF16 tensors (r0, r3, r6) for batched PLE conv+add."""
        r0 = torch.zeros(1, self.hc_count, batch, self.hidden_size, dtype=torch.bfloat16)
        r1 = torch.zeros(1, self.hc_count, batch, self.hidden_size, dtype=torch.bfloat16)
        r2 = torch.zeros(1, self.hc_count, batch, self.hidden_size, dtype=torch.bfloat16)
        for b, (s, act) in enumerate(zip(slots, active_mask)):
            if act:
                ring_s = self._slot_rings[s]
                r0[0, :, b, :] = ring_s[0]
                r1[0, :, b, :] = ring_s[3]
                r2[0, :, b, :] = ring_s[6]
        return r0.contiguous(), r1.contiguous(), r2.contiguous()

    def commit_batched_rings(self, gvn_cpu: torch.Tensor, slots: list[int], active_mask: list[bool]) -> None:
        """Advance each active slot's PLE ring by 1 row from gvn_cpu [1, 4, B, 2048]; inactive slots untouched."""
        gvn_bf16 = gvn_cpu.to(torch.bfloat16)
        for b, (s, act) in enumerate(zip(slots, active_mask)):
            if act:
                ring_s = self._slot_rings[s]
                ring_s[:-1] = ring_s[1:].clone()
                ring_s[-1] = gvn_bf16[0, :, b, :]

    def forward_traced_batched(
        self,
        hidden_states: ttnn.Tensor,
        emb_tt: ttnn.Tensor,
        r0_b: ttnn.Tensor,
        r1_b: ttnn.Tensor,
        r2_b: ttnn.Tensor,
        gvn_out_buf: ttnn.Tensor,
    ) -> ttnn.Tensor:
        """Metal-traceable batched PLE pass for B <= 16 rows (bit-identical to forward_traced_v1/v2_ondevice)."""
        mc = ttnn.L1_MEMORY_CONFIG
        key_2d = ttnn.matmul(
            emb_tt, self.w_key_2d, program_config=self.pc_key, compute_kernel_config=self.compute_decode, memory_config=mc
        )
        value = ttnn.matmul(
            emb_tt, self.w_value, program_config=self.pc_value, compute_kernel_config=self.compute_decode, memory_config=mc
        )
        key_normed = hc_rmsnorm_pack(key_2d, self.norm_key_w, eps=self.eps, split_k=4)
        ttnn.deallocate(key_2d)
        query_normed = hc_rmsnorm_pack(hidden_states, self.norm_query_w, eps=self.eps, split_k=4)

        gated_val = ple_gate(key_normed, query_normed, value)
        ttnn.deallocate(key_normed); ttnn.deallocate(query_normed); ttnn.deallocate(value)

        gated_val_normed = hc_rmsnorm_pack(gated_val, self.norm_conv_w, eps=self.eps, split_k=4)
        ttnn.copy(gated_val_normed, gvn_out_buf)
        out = ple_conv_add_batched(gated_val_normed, gated_val, hidden_states, self.conv_taps, r0_b, r1_b, r2_b)
        ttnn.deallocate(gated_val_normed)
        ttnn.deallocate(gated_val)
        return out

    def forward_traced_v2_ondevice(
        self,
        hidden_states: ttnn.Tensor,
        emb_tt: ttnn.Tensor,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """100% on-device Metal-traceable PLE pass for M=2 verify_two (reads self._conv_ring, zero host conv sync!).
        Returns (out [1,4,2,2048], x0 [1,4,1,2048], x1 [1,4,1,2048]) for on-device ring commit."""
        mc = ttnn.L1_MEMORY_CONFIG
        key_2d = ttnn.matmul(
            emb_tt, self.w_key_2d, program_config=self.pc_key, compute_kernel_config=self.compute_decode, memory_config=mc
        )
        value = ttnn.matmul(
            emb_tt, self.w_value, program_config=self.pc_value, compute_kernel_config=self.compute_decode, memory_config=mc
        )

        # key_2d [1, 1, 2, 8192] has identical 256-tile L1 layout to [1, 4, 2, 2048] (zero slice/concat!)
        key_normed = hc_rmsnorm_pack(key_2d, self.norm_key_w, eps=self.eps, split_k=4)
        ttnn.deallocate(key_2d)
        query_normed = hc_rmsnorm_pack(hidden_states, self.norm_query_w, eps=self.eps, split_k=4)

        gated_val = ple_gate(key_normed, query_normed, value)
        ttnn.deallocate(key_normed); ttnn.deallocate(query_normed); ttnn.deallocate(value)

        gated_val_normed = hc_rmsnorm_pack(gated_val, self.norm_conv_w, eps=self.eps, split_k=4)
        out, x0, x1 = ple_conv_add(gated_val_normed, gated_val, hidden_states, self.conv_taps, self._conv_ring)
        ttnn.deallocate(gated_val_normed)
        ttnn.deallocate(gated_val)
        return out, x0, x1

    def forward_traced_v1_ondevice(
        self,
        hidden_states: ttnn.Tensor,
        emb_tt: ttnn.Tensor,
        zero_i32: ttnn.Tensor,
    ) -> ttnn.Tensor:
        """100% on-device Metal-traceable PLE pass + ring shift for plain M=1 decode (zero host sync!)."""
        mc = ttnn.L1_MEMORY_CONFIG
        key_2d = ttnn.matmul(
            emb_tt, self.w_key_2d, program_config=self.pc_key, compute_kernel_config=self.compute_decode, memory_config=mc
        )
        value = ttnn.matmul(
            emb_tt, self.w_value, program_config=self.pc_value, compute_kernel_config=self.compute_decode, memory_config=mc
        )
        key_normed = hc_rmsnorm_pack(key_2d, self.norm_key_w, eps=self.eps, split_k=4)
        ttnn.deallocate(key_2d)
        query_normed = hc_rmsnorm_pack(hidden_states, self.norm_query_w, eps=self.eps, split_k=4)

        gated_val = ple_gate(key_normed, query_normed, value)
        ttnn.deallocate(key_normed); ttnn.deallocate(query_normed); ttnn.deallocate(value)

        gated_val_normed = hc_rmsnorm_pack(gated_val, self.norm_conv_w, eps=self.eps, split_k=4)
        out2, x0, x1 = ple_conv_add(gated_val_normed, gated_val, hidden_states, self.conv_taps, self._conv_ring)
        ttnn.deallocate(gated_val_normed)
        ttnn.deallocate(gated_val)
        self.commit_ring_v2_ondevice(zero_i32, x0, x1)
        ttnn.deallocate(x0); ttnn.deallocate(x1)
        out1 = ttnn.slice(out2, [0, 0, 0, 0], [1, self.hc_count, 1, self.hidden_size], memory_config=mc)
        ttnn.deallocate(out2)
        return out1

    def commit_ring_v2_ondevice(self, accepted: ttnn.Tensor, x0: ttnn.Tensor, x1: ttnn.Tensor) -> None:
        """Transactional 64-core Dual-NoC in-place shift of self._conv_ring by 1 (rejected) or 2 (accepted)."""
        if self.state_len == 9:
            ple_ring_commit(self._conv_ring, x0, x1, accepted)
            return
        mc = ttnn.DRAM_MEMORY_CONFIG
        new_vals = []
        for i in range(self.state_len - 2):
            new_vals.append(ttnn.where(accepted, self._conv_ring[i + 2], self._conv_ring[i + 1], memory_config=mc))
        new_vals.append(ttnn.where(accepted, x0, self._conv_ring[self.state_len - 1], memory_config=mc))
        new_vals.append(ttnn.where(accepted, x1, x0, memory_config=mc))
        for i, nv in enumerate(new_vals):
            ttnn.copy(nv, self._conv_ring[i])
            ttnn.deallocate(nv)

    def compute_v2_conv_hist_sum_cpu(self) -> torch.Tensor:
        """Precompute 3-tap conv history sum for M=2 verify_two -> [1, 4, 2, 2048] BF16 (15 us on CPU)."""
        w = self._conv_w_4  # [4, 2048, 4]
        h = self._conv_hist_cpu  # [9, 4, 2048]
        r0 = h[0] * w[:, :, 0] + h[3] * w[:, :, 1] + h[6] * w[:, :, 2]  # [4, 2048]
        r1 = h[1] * w[:, :, 0] + h[4] * w[:, :, 1] + h[7] * w[:, :, 2]  # [4, 2048]
        return torch.stack([r0, r1], dim=1).unsqueeze(0).to(torch.bfloat16).contiguous()  # [1, 4, 2, 2048]

    def compute_v3_conv_hist_sum_cpu(self) -> torch.Tensor:
        """Precompute 3-tap conv history sum for M=3 verify_three -> [1, 4, 3, 2048] BF16 (exact since dilation=3!)."""
        w = self._conv_w_4  # [4, 2048, 4]
        h = self._conv_hist_cpu  # [9, 4, 2048]
        r0 = h[0] * w[:, :, 0] + h[3] * w[:, :, 1] + h[6] * w[:, :, 2]
        r1 = h[1] * w[:, :, 0] + h[4] * w[:, :, 1] + h[7] * w[:, :, 2]
        r2 = h[2] * w[:, :, 0] + h[5] * w[:, :, 1] + h[8] * w[:, :, 2]
        return torch.stack([r0, r1, r2], dim=1).unsqueeze(0).to(torch.bfloat16).contiguous()  # [1, 4, 3, 2048]

    def commit_verify_many_cpu(self, conv_x_m: torch.Tensor, accepted_count: int) -> None:
        """Advance CPU conv ring buffer by (1 + accepted_count) rows from [1, 4, M, 2048]."""
        n = int(accepted_count) + 1
        x_f = conv_x_m[0].float()  # [4, M, 2048]
        self._conv_hist_cpu[:-n] = self._conv_hist_cpu[n:].clone()
        for i in range(n):
            self._conv_hist_cpu[-n + i] = x_f[:, i, :]

    def commit_verify_two_cpu(self, conv_x_2: torch.Tensor, accepted: int) -> None:
        """Advance CPU conv ring buffer by 1 (rejected) or 2 (accepted) rows from [1, 4, 2, 2048]."""
        x_f = conv_x_2[0].float()  # [4, 2, 2048]
        if accepted:
            self._conv_hist_cpu[:-2] = self._conv_hist_cpu[2:].clone()
            self._conv_hist_cpu[-2] = x_f[:, 0, :]
            self._conv_hist_cpu[-1] = x_f[:, 1, :]
        else:
            self._conv_hist_cpu[:-1] = self._conv_hist_cpu[1:].clone()
            self._conv_hist_cpu[-1] = x_f[:, 0, :]

    def forward_traced_v2(
        self,
        hidden_states: ttnn.Tensor,
        emb_tt: ttnn.Tensor,
        conv_hist_sum_tt: ttnn.Tensor,
        conv_x_out_buf: ttnn.Tensor,
    ) -> ttnn.Tensor:
        """100% device-side Metal-traceable PLE pass for M=2 verify_two (zero host sync!)."""
        mc = ttnn.L1_MEMORY_CONFIG
        key_2d = ttnn.matmul(
            emb_tt, self.w_key_2d, program_config=self.pc_key, compute_kernel_config=self.compute_decode, memory_config=mc
        )
        value = ttnn.matmul(
            emb_tt, self.w_value, program_config=self.pc_value, compute_kernel_config=self.compute_decode, memory_config=mc
        )

        # key_2d [1, 1, 2, 8192] has identical 256-tile L1 layout to [1, 4, 2, 2048] (zero slice/concat!)
        key_normed = hc_rmsnorm_pack(key_2d, self.norm_key_w, eps=self.eps, split_k=4)
        ttnn.deallocate(key_2d)
        query_normed = hc_rmsnorm_pack(hidden_states, self.norm_query_w, eps=self.eps, split_k=4)

        gated_val = ple_gate(key_normed, query_normed, value)
        ttnn.deallocate(key_normed); ttnn.deallocate(query_normed); ttnn.deallocate(value)

        gated_val_normed = hc_rmsnorm_pack(gated_val, self.norm_conv_w, eps=self.eps, split_k=4)
        ttnn.copy(gated_val_normed, conv_x_out_buf)
        cur_tap = ttnn.multiply(gated_val_normed, self.conv_taps[3], memory_config=mc)
        ttnn.deallocate(gated_val_normed)
        conv_pre = ttnn.add(cur_tap, conv_hist_sum_tt, memory_config=mc)
        ttnn.deallocate(cur_tap)
        conv_out = ttnn.silu(conv_pre, memory_config=mc)
        ttnn.deallocate(conv_pre)

        ple_delta = ttnn.add(gated_val, conv_out, memory_config=mc)
        ttnn.deallocate(gated_val); ttnn.deallocate(conv_out)
        out = ttnn.add(hidden_states, ple_delta, memory_config=mc)
        ttnn.deallocate(ple_delta)
        return out

    def _run_dilated_conv_verify_two(self, x: ttnn.Tensor, mc: ttnn.MemoryConfig) -> ttnn.Tensor:
        """2-token speculative dilated conv1d (kernel=4, dilation=3, state_len=9).
        Does NOT mutate _conv_ring until commit_verify_two(accepted) is called!
        Row 0 uses ring[0,3,6] + x[0]; Row 1 uses ring[1,4,7] + x[1] (dilation=3 means row 1 doesn't depend on row 0!)."""
        x0 = ttnn.slice(x, [0, 0, 0, 0], [1, self.hc_count, 1, self.hidden_size], memory_config=mc)
        x1 = ttnn.slice(x, [0, 0, 1, 0], [1, self.hc_count, 2, self.hidden_size], memory_config=mc)

        def _conv_row(row_x, idxs):
            acc = ttnn.multiply(row_x, self.conv_taps[3], memory_config=mc)
            for k, hi in zip((2, 1, 0), idxs):
                h = self._conv_ring[hi]
                term = ttnn.multiply(h, self.conv_taps[k], memory_config=mc)
                new_acc = ttnn.add(acc, term, memory_config=mc)
                ttnn.deallocate(acc); ttnn.deallocate(term)
                acc = new_acc
            out_r = ttnn.silu(acc, memory_config=mc)
            ttnn.deallocate(acc)
            return out_r

        o0 = _conv_row(x0, (6, 3, 0))
        o1 = _conv_row(x1, (7, 4, 1))
        out = ttnn.concat([o0, o1], dim=2, memory_config=mc)
        ttnn.deallocate(o0); ttnn.deallocate(o1)

        # Save pending candidates (DRAM) for transactional commit
        self._pending_v2 = (
            ttnn.clone(x0, memory_config=ttnn.DRAM_MEMORY_CONFIG),
            ttnn.clone(x1, memory_config=ttnn.DRAM_MEMORY_CONFIG),
        )
        ttnn.deallocate(x0); ttnn.deallocate(x1)
        return out

    def commit_verify_two(self, accepted: int) -> None:
        """Advance unified _conv_ring in-place by 1 (rejected) or 2 (accepted) rows and free pending candidates."""
        x0, x1 = self._pending_v2
        self._pending_v2 = None
        for i in range(self.state_len - 1):
            ttnn.copy(self._conv_ring[i + 1], self._conv_ring[i])
        ttnn.copy(x0, self._conv_ring[-1])
        ttnn.deallocate(x0)
        if accepted:
            for i in range(self.state_len - 1):
                ttnn.copy(self._conv_ring[i + 1], self._conv_ring[i])
            ttnn.copy(x1, self._conv_ring[-1])
        ttnn.deallocate(x1)

    def _run_dilated_conv_decode(self, x: ttnn.Tensor, mc: ttnn.MemoryConfig) -> ttnn.Tensor:
        acc = ttnn.multiply(x, self.conv_taps[3], memory_config=mc)
        for k, hist_idx in ((2, 6), (1, 3), (0, 0)):
            h = self._conv_ring[hist_idx]
            term = ttnn.multiply(h, self.conv_taps[k], memory_config=mc)
            new_acc = ttnn.add(acc, term, memory_config=mc)
            ttnn.deallocate(acc)
            ttnn.deallocate(term)
            acc = new_acc
        out = ttnn.silu(acc, memory_config=mc)
        ttnn.deallocate(acc)

        for i in range(self.state_len - 1):
            ttnn.copy(self._conv_ring[i + 1], self._conv_ring[i])
        ttnn.copy(x, self._conv_ring[-1])
        return out

    def _run_dilated_conv_prefill(self, x: ttnn.Tensor, valid_len: int, mc: ttnn.MemoryConfig) -> ttnn.Tensor:
        """On-device 4-tap dilated depthwise conv1d (dilation=3) + SiLU for prefill.
        Runs over the full fixed bucket `rows` (zero variable-length slice/pad JIT compiles)
        and saves only the 9-row history tail at `valid_len`."""
        rows = int(x.shape[-2])
        x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, memory_config=mc)
        full_rm = ttnn.concat([self._conv_hist_9, x_rm], dim=2, memory_config=mc)  # [1, 4, 9 + rows, 2048]
        ttnn.deallocate(x_rm)

        # 4-tap dilated conv on device in FP32 over fixed bucket `rows` (zero JIT per valid_len)
        acc = None
        for k in range(self.conv_kernel_size):
            off = k * self.conv_dilation
            tap_rm = ttnn.slice(full_rm, [0, 0, off, 0], [1, self.hc_count, off + rows, self.hidden_size], memory_config=mc)
            tap_tile = ttnn.to_layout(tap_rm, ttnn.TILE_LAYOUT, dtype=ttnn.float32, memory_config=mc)
            ttnn.deallocate(tap_rm)
            term = ttnn.multiply(tap_tile, self.conv_taps_fp32[k], memory_config=mc)
            ttnn.deallocate(tap_tile)
            if acc is None:
                acc = term
            else:
                new_acc = ttnn.add(acc, term, memory_config=mc)
                ttnn.deallocate(acc)
                ttnn.deallocate(term)
                acc = new_acc
        out_fp32 = ttnn.silu(acc, memory_config=mc)
        ttnn.deallocate(acc)
        out = ttnn.typecast(out_fp32, ttnn.bfloat16, memory_config=mc)
        ttnn.deallocate(out_fp32)

        # Update 9-row device history at exact valid_len + sync tiny 9-row tail (147 KB) to decode ring
        new_hist_9 = ttnn.slice(
            full_rm, [0, 0, valid_len, 0], [1, self.hc_count, valid_len + self.state_len, self.hidden_size],
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(full_rm)
        ttnn.deallocate(self._conv_hist_9)
        self._conv_hist_9 = new_hist_9

        tail_cpu = ttnn.to_torch(self._conv_hist_9)[0, :, : self.state_len, :].permute(1, 0, 2).contiguous()  # [9, 4, 2048]
        self._conv_hist_cpu.copy_(tail_cpu.float())
        for i in range(self.state_len):
            row = tail_cpu[i].reshape(1, self.hc_count, 1, self.hidden_size).contiguous()
            row_host = ttnn.from_torch(row, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            ttnn.copy_host_to_device_tensor(row_host, self._conv_ring[i])
        return out

    def forward(
        self,
        hidden_states: ttnn.Tensor,
        ple_embeddings_cpu: torch.Tensor,
        mode: str = "decode",
        valid_len: int | None = None,
        memory_config: ttnn.MemoryConfig | None = None,
    ) -> ttnn.Tensor:
        """hidden_states: [1, 4, rows, 2048] -> returns hidden_states + ple_delta [1, 4, rows, 2048]."""
        rows = int(hidden_states.shape[-2])
        if valid_len is None:
            valid_len = rows
        mc = memory_config if memory_config is not None else (
            ttnn.L1_MEMORY_CONFIG if rows <= 32 else ttnn.DRAM_MEMORY_CONFIG
        )

        emb_2d = ple_embeddings_cpu.reshape(-1, self.ple_embed_dim).to(torch.bfloat16)
        if emb_2d.shape[0] < rows:
            pad = torch.zeros((rows - emb_2d.shape[0], self.ple_embed_dim), dtype=torch.bfloat16)
            emb_2d = torch.cat([emb_2d, pad], dim=0)
        emb = ttnn.from_torch(
            emb_2d.reshape(1, 1, rows, self.ple_embed_dim).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=mc,
        )

        # Route prefill key_proj through 2D ttnn.linear (Mcast2D factory) instead of 4D batched
        # ttnn.matmul(emb, self.w_key), which hits MatmulMultiCoreReuseProgramFactory (bug 1c1ca93cb0).
        key_2d = ttnn.linear(emb, self.w_key_2d, compute_kernel_config=self.compute_config, memory_config=mc)  # [1,1,rows,8192]
        key_slices = [
            ttnn.slice(
                key_2d,
                [0, 0, 0, s * self.hidden_size],
                [1, 1, rows, (s + 1) * self.hidden_size],
                memory_config=mc,
            )
            for s in range(self.hc_count)
        ]
        ttnn.deallocate(key_2d)
        key_raw = ttnn.concat(key_slices, dim=1, memory_config=mc)  # [1,4,rows,2048]
        for ks in key_slices:
            ttnn.deallocate(ks)
        if not getattr(self, "_logged_wkey_factory", False):
            print("[VERIFY_OP] PLE prefill key_proj: 2D ttnn.linear (w_key_2d, Mcast2D; avoids Reuse factory 1c1ca93cb0)", flush=True)
            self._logged_wkey_factory = True
        value = ttnn.linear(emb, self.w_value, compute_kernel_config=self.compute_config, memory_config=mc)  # [1,1,rows,2048]
        ttnn.deallocate(emb)

        key_normed = group_rms_norm_4(key_raw, self.norm_key_w, eps=self.eps, memory_config=mc)
        ttnn.deallocate(key_raw)
        query_normed = group_rms_norm_4(hidden_states, self.norm_query_w, eps=self.eps, memory_config=mc)

        prod = ttnn.multiply(key_normed, query_normed, memory_config=mc)
        ttnn.deallocate(key_normed)
        ttnn.deallocate(query_normed)
        dot = ttnn.sum(prod, dim=-1, keepdim=True)  # [1, 4, rows, 1]
        ttnn.deallocate(prod)
        dot_scaled = ttnn.multiply(dot, self.inv_sqrt_d, memory_config=mc)
        ttnn.deallocate(dot)

        abs_g = ttnn.abs(dot_scaled, memory_config=mc)
        clamped = ttnn.maximum(abs_g, 1e-6, memory_config=mc)
        ttnn.deallocate(abs_g)
        sqrt_g = ttnn.sqrt(clamped, memory_config=mc)
        ttnn.deallocate(clamped)
        sign_g = ttnn.sign(dot_scaled, memory_config=mc)
        ttnn.deallocate(dot_scaled)
        gate = ttnn.multiply(sqrt_g, sign_g, memory_config=mc)
        ttnn.deallocate(sqrt_g)
        ttnn.deallocate(sign_g)
        sig = ttnn.sigmoid(gate, memory_config=mc)
        ttnn.deallocate(gate)

        gated_val = ttnn.multiply(value, sig, memory_config=mc)  # [1, 4, rows, 2048]
        ttnn.deallocate(value)
        ttnn.deallocate(sig)

        gated_val_normed = group_rms_norm_4(gated_val, self.norm_conv_w, eps=self.eps, memory_config=mc)
        if mode == "verify_two" and rows == 2:
            conv_out = self._run_dilated_conv_verify_two(gated_val_normed, mc)
        elif mode == "decode" and valid_len == 1 and rows == 1:
            conv_out = self._run_dilated_conv_decode(gated_val_normed, mc)
        else:
            conv_out = self._run_dilated_conv_prefill(gated_val_normed, valid_len=valid_len, mc=mc)
        ttnn.deallocate(gated_val_normed)

        ple_delta = ttnn.add(gated_val, conv_out, memory_config=mc)
        ttnn.deallocate(gated_val)
        ttnn.deallocate(conv_out)
        out = ttnn.add(hidden_states, ple_delta, memory_config=mc)
        ttnn.deallocate(ple_delta)
        return out
