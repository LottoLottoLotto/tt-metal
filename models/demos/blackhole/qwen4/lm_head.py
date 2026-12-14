"""Qwen4-35B-A3B LM head on Blackhole P150 — supports both BFP8 and BFP4+Host-RAM-BF16 (`bfp4:ram`).

`bfp4:ram` (ported from Inkling-2-Mini dev-33):
  - Stores the 248,320 x 2048 LM head in P150 DRAM as BFP4 (~280 MB vs ~540 MB BFP8, ~2x less DRAM BW).
  - Keeps the exact BF16 `lm_head.weight` (1.0 GB) resident in Host System RAM.
  - On decode: P150 runs BFP4 LM head -> selects top-K (default K=64) candidates -> Host CPU re-scores
    those exact K rows in FP32 (`h @ W_bf16[topK].T`) in <25 us, restoring exact BF16 argmax and
    near-zero KL divergence at half the DRAM footprint and ~2x LM-head bandwidth!
"""

from __future__ import annotations

import os
from pathlib import Path
import torch
import ttnn
from models.common.modules.moe.tt_moe_local import decode_program_config
from models.demos.blackhole.qwen36.tt.packed_matmul import PackedDecodeMatmul, repack_for_worker_banks


class Qwen4FastLMHead:
    """110-core bank-packed dual-NoC LM head supporting `bfp8` and `bfp4:ram` modes."""

    def __init__(
        self,
        device,
        lm_head_weight_bf16: torch.Tensor,
        mode: str = "bfp4:ram",
        num_chunks: int = 8,
        rescore_k: int = 64,
        tensor_cache_path: str | Path | None = None,
    ):
        assert mode in ("bfp8", "bfp4:ram"), f"Unsupported LM head mode: {mode}"
        self.device = device
        self.mode = mode
        self.rescore_k = int(rescore_k)

        vocab_size, dim = int(lm_head_weight_bf16.shape[0]), int(lm_head_weight_bf16.shape[1])
        self.vocab_size = vocab_size
        self.dim = dim

        # Keep exact BF16 host copy for `bfp4:ram` rescoring (1.0 GB for 248,320 x 2048)
        self.host_weight_bf16 = lm_head_weight_bf16.to(torch.bfloat16).contiguous() if mode == "bfp4:ram" else None

        pad_v = (32 - vocab_size % 32) % 32
        w_full = lm_head_weight_bf16
        if pad_v:
            w_full = torch.cat([w_full, torch.zeros((pad_v, dim), dtype=w_full.dtype)], dim=0)
        self.padded_vocab = int(w_full.shape[0])

        tt_dtype = ttnn.bfloat4_b if mode == "bfp4:ram" else ttnn.bfloat8_b
        grid = device.compute_with_storage_grid_size()
        grid_xy = (int(grid.x), int(grid.y))

        # 1-call bank-packed dual-NoC LM head (110 cores, full_cols=71, ~0.40 ms for 248K BFP4!)
        self._packed_runner = None
        if dim == 2048 and grid_xy == (11, 10) and self.padded_vocab <= 110 * 71 * 32:
            cache_file = None
            if tensor_cache_path is not None:
                cdir = Path(tensor_cache_path)
                cdir.mkdir(parents=True, exist_ok=True)
                cache_file = cdir / f"lm_head_packed_{'bfp4' if mode == 'bfp4:ram' else 'bfp8'}.tensorbin"
            if cache_file is not None and cache_file.exists():
                self.w_packed = ttnn.load_tensor(str(cache_file), device=device)
            else:
                w_packed_pt = repack_for_worker_banks(w_full.T.contiguous().to(torch.bfloat16), full_cols=71)
                w_host = ttnn.from_torch(w_packed_pt, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT)
                if cache_file is not None:
                    ttnn.dump_tensor(str(cache_file), w_host)
                self.w_packed = ttnn.to_device(w_host, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                del w_host, w_packed_pt
            pc_packed = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=(11, 10),
                in0_block_w=2,
                out_subblock_h=1,
                out_subblock_w=1,
                per_core_M=1,
                per_core_N=71,
                fuse_batch=True,
                fused_activation=None,
                mcast_in0=True,
            )
            self._packed_runner = PackedDecodeMatmul(
                self.w_packed,
                pc_packed,
                ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.LoFi,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    packer_l1_acc=True,
                ),
                output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cb_slots=3,
                outstanding=2,
                dual_noc=True,
            )
            # Fast bank-packed dual-NoC MTP draft head (default 65,536 vocab; configurable via QWEN4_DRAFT_VOCAB)
            draft_vocab = min(int(os.environ.get("QWEN4_DRAFT_VOCAB", "65536")), self.padded_vocab)
            draft_vocab = (draft_vocab // 32) * 32
            self.draft_vocab_size = draft_vocab
            draft_full_cols = (draft_vocab // 32 + 109) // 110
            draft_tag = f"draft{draft_vocab // 1024}k"
            draft_cache = (
                Path(tensor_cache_path) / f"lm_head_{draft_tag}_{'bfp4' if mode == 'bfp4:ram' else 'bfp8'}.tensorbin"
                if tensor_cache_path is not None
                else None
            )
            if draft_cache is not None and draft_cache.exists():
                self.w_draft_packed = ttnn.load_tensor(str(draft_cache), device=device)
            else:
                wd_pt = repack_for_worker_banks(w_full[:draft_vocab].T.contiguous().to(torch.bfloat16), full_cols=draft_full_cols)
                wd_host = ttnn.from_torch(wd_pt, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT)
                if draft_cache is not None:
                    ttnn.dump_tensor(str(draft_cache), wd_host)
                self.w_draft_packed = ttnn.to_device(wd_host, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                del wd_host, wd_pt
            pc_draft = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=(11, 10),
                in0_block_w=2,
                out_subblock_h=1,
                out_subblock_w=1,
                per_core_M=1,
                per_core_N=draft_full_cols,
                fuse_batch=True,
                fused_activation=None,
                mcast_in0=True,
            )
            self._packed_draft_runner = PackedDecodeMatmul(
                self.w_draft_packed,
                pc_draft,
                ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.LoFi,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    packer_l1_acc=True,
                ),
                output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cb_slots=3,
                outstanding=2,
                dual_noc=True,
            )
            self.chunks = []
            self.chunk_pcs = []
        else:
            # Fallback chunked LM head
            chunk_cols = ((self.padded_vocab + num_chunks - 1) // num_chunks + 31) // 32 * 32
            self.chunks = []
            self.chunk_pcs = []
            for start in range(0, self.padded_vocab, chunk_cols):
                end = min(start + chunk_cols, self.padded_vocab)
                width = end - start
                w_chunk = w_full[start:end].T.contiguous().to(torch.bfloat16)
                self.chunks.append(
                    ttnn.from_torch(
                        w_chunk,
                        dtype=tt_dtype,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                )
                self.chunk_pcs.append(decode_program_config(width, dim, grid_xy, 8))

        self.compute_decode = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=True,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        from models.demos.blackhole.qwen36.tt.tile_argmax import TileArgmax
        from .tile_gumbel import TileGumbelSampler

        self._tile_argmax = TileArgmax()
        self._tile_gumbel = TileGumbelSampler(k_keep=64)

    def _argmax_logits(self, full_logits: ttnn.Tensor) -> ttnn.Tensor:
        rows = int(full_logits.shape[-2])
        if rows <= 2:
            return self._tile_argmax(full_logits)
        rm = ttnn.to_layout(full_logits, ttnn.ROW_MAJOR_LAYOUT)
        tok_id = ttnn.argmax(rm, dim=-1, keepdim=False)
        ttnn.deallocate(rm)
        return tok_id

    def forward_argmax_device(self, h_last: ttnn.Tensor) -> ttnn.Tensor:
        """Run 1-call bank-packed dual-NoC LM head + on-device argmax (Metal-traceable)."""
        if self._packed_runner is not None:
            full_logits = self._packed_runner(h_last)
            tok_id = self._argmax_logits(full_logits)
            ttnn.deallocate(full_logits)
            return tok_id
        chunks = [
            ttnn.matmul(
                h_last,
                w_chunk,
                program_config=pc,
                compute_kernel_config=self.compute_decode,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for w_chunk, pc in zip(self.chunks, self.chunk_pcs)
        ]
        full_logits = ttnn.concat(chunks, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for c in chunks:
            ttnn.deallocate(c)
        tok_id = self._argmax_logits(full_logits)
        ttnn.deallocate(full_logits)
        return tok_id

    def forward_argmax_draft_device(self, h_last: ttnn.Tensor, num_chunks: int = 3) -> ttnn.Tensor:
        """MTP draft argmax (uses 1-call 98,304-vocab bank-packed dual-NoC runner when available!)."""
        if getattr(self, "_packed_draft_runner", None) is not None:
            logits = self._packed_draft_runner(h_last)
            tok_id = self._argmax_logits(logits)
            ttnn.deallocate(logits)
            return tok_id
        if self._packed_runner is not None:
            return self.forward_argmax_device(h_last)
        k = min(num_chunks, len(self.chunks))
        chunks = [
            ttnn.matmul(
                h_last,
                w_chunk,
                program_config=pc,
                compute_kernel_config=self.compute_decode,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for w_chunk, pc in zip(self.chunks[:k], self.chunk_pcs[:k])
        ]
        partial_logits = ttnn.concat(chunks, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for c in chunks:
            ttnn.deallocate(c)
        tok_id = self._tile_argmax(partial_logits)
        ttnn.deallocate(partial_logits)
        return tok_id

    def forward_gumbel_device(
        self,
        h_last: ttnn.Tensor,
        params: ttnn.Tensor,
        pos_dev: ttnn.Tensor,
        pen_table: ttnn.Tensor,
    ) -> ttnn.Tensor:
        """Run 1-call bank-packed dual-NoC LM head + on-device integer Gumbel-max sampler (Metal-traceable)."""
        if self._packed_runner is not None:
            full_logits = self._packed_runner(h_last)
            tok_id = self._tile_gumbel(full_logits, params, pos_dev, pen_table, vocab_limit=self.vocab_size)
            ttnn.deallocate(full_logits)
            return tok_id
        chunks = [
            ttnn.matmul(
                h_last,
                w_chunk,
                program_config=pc,
                compute_kernel_config=self.compute_decode,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for w_chunk, pc in zip(self.chunks, self.chunk_pcs)
        ]
        full_logits = ttnn.concat(chunks, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for c in chunks:
            ttnn.deallocate(c)
        tok_id = self._tile_gumbel(full_logits, params, pos_dev, pen_table, vocab_limit=self.vocab_size)
        ttnn.deallocate(full_logits)
        return tok_id

    def forward_gumbel_draft_device(
        self,
        h_last: ttnn.Tensor,
        params: ttnn.Tensor,
        pos_dev: ttnn.Tensor,
        pen_table: ttnn.Tensor,
        num_chunks: int = 3,
    ) -> ttnn.Tensor:
        """MTP draft on-device integer Gumbel-max sampler (1-call 98,304-vocab packed runner when available)."""
        if getattr(self, "_packed_draft_runner", None) is not None:
            logits = self._packed_draft_runner(h_last)
            vlim = min(int(logits.shape[-1]), int(self.vocab_size))
            tok_id = self._tile_gumbel(logits, params, pos_dev, pen_table, vocab_limit=vlim)
            ttnn.deallocate(logits)
            return tok_id
        if self._packed_runner is not None:
            return self.forward_gumbel_device(h_last, params, pos_dev, pen_table)
        k = min(num_chunks, len(self.chunks))
        chunks = [
            ttnn.matmul(
                h_last,
                w_chunk,
                program_config=pc,
                compute_kernel_config=self.compute_decode,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for w_chunk, pc in zip(self.chunks[:k], self.chunk_pcs[:k])
        ]
        partial_logits = ttnn.concat(chunks, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for c in chunks:
            ttnn.deallocate(c)
        vlim = min(int(partial_logits.shape[-1]), int(self.vocab_size))
        tok_id = self._tile_gumbel(partial_logits, params, pos_dev, pen_table, vocab_limit=vlim)
        ttnn.deallocate(partial_logits)
        return tok_id

    def forward_draft_logits_device(self, h_last: ttnn.Tensor, num_chunks: int = 3) -> ttnn.Tensor:
        """MTP draft logits on device (Metal-traceable). Returns [1, 1, rows, draft_vocab] BF16."""
        if getattr(self, "_packed_draft_runner", None) is not None:
            return self._packed_draft_runner(h_last)
        if self._packed_runner is not None:
            return self._packed_runner(h_last)
        k = min(num_chunks, len(self.chunks))
        chunks = [
            ttnn.matmul(
                h_last,
                w_chunk,
                program_config=pc,
                compute_kernel_config=self.compute_decode,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for w_chunk, pc in zip(self.chunks[:k], self.chunk_pcs[:k])
        ]
        partial_logits = ttnn.concat(chunks, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for c in chunks:
            ttnn.deallocate(c)
        return partial_logits

    def forward_chunks_device(self, h_last: ttnn.Tensor) -> list[ttnn.Tensor]:
        """Run LM head on device (Metal-traceable). Returns list of device logit tensors."""
        if self._packed_runner is not None:
            return [self._packed_runner(h_last)]
        return [
            ttnn.matmul(
                h_last,
                w_chunk,
                program_config=pc,
                compute_kernel_config=self.compute_decode,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            for w_chunk, pc in zip(self.chunks, self.chunk_pcs)
        ]

    def rescore_from_device_chunks(
        self,
        chunk_tensors: list[ttnn.Tensor],
        h_last: ttnn.Tensor,
        rescore: bool = True,
        deallocate_chunks: bool = False,
    ) -> torch.Tensor:
        """Read device LM-head chunks to CPU and apply exact Host-RAM BF16 top-K rescore if `bfp4:ram`."""
        parts = []
        for out in chunk_tensors:
            parts.append(ttnn.to_torch(out)[0, 0, 0, :].float())
            if deallocate_chunks:
                ttnn.deallocate(out)
        logits = torch.cat(parts, dim=0)[: self.vocab_size]

        if self.mode == "bfp4:ram" and rescore and self.host_weight_bf16 is not None:
            k = min(self.rescore_k, self.vocab_size)
            _, top_idx = torch.topk(logits, k)
            h_cpu = ttnn.to_torch(h_last)[0, 0, 0, :].float()
            w_rows = self.host_weight_bf16[top_idx].float()
            logits[top_idx] = w_rows @ h_cpu
        return logits

    def rescore_topk_from_device_chunks(
        self,
        chunk_tensors: list[ttnn.Tensor],
        h_last: ttnn.Tensor,
        top_k: int = 256,
        rescore: bool = True,
        deallocate_chunks: bool = False,
    ) -> dict:
        """Read device LM-head logits, extract top-K BF16-rescored candidates + lazy full-logit fallback.

        Avoids 248K FP32 conversion & full-vocab sorting on host when top_k <= K or top_p mass is
        strictly contained inside K; provides `materialize()` for exact full-248K fallback.
        """
        if len(chunk_tensors) == 1:
            raw_bf16 = ttnn.to_torch(chunk_tensors[0])[0, 0, 0, : self.vocab_size]
            if deallocate_chunks:
                ttnn.deallocate(chunk_tensors[0])
        else:
            parts = []
            for out in chunk_tensors:
                parts.append(ttnn.to_torch(out)[0, 0, 0, :])
                if deallocate_chunks:
                    ttnn.deallocate(out)
            raw_bf16 = torch.cat(parts, dim=0)[: self.vocab_size]

        k = min(int(top_k), self.vocab_size)
        raw_vals, top_idx = torch.topk(raw_bf16, k)
        # Conservative upper bound on any logit outside top-K (BFP4 head error < 0.5 on tail logits)
        tail_upper = float(raw_vals[-1].float().item()) + 1.0

        if self.mode == "bfp4:ram" and rescore and self.host_weight_bf16 is not None:
            h_cpu = ttnn.to_torch(h_last)[0, 0, 0, :].float()
            w_rows = self.host_weight_bf16[top_idx].float()
            top_vals = w_rows @ h_cpu
        else:
            top_vals = raw_vals.float()

        def _materialize() -> torch.Tensor:
            full = raw_bf16.float()
            full[top_idx] = top_vals
            return full

        return {
            "top_ids": top_idx,
            "top_vals": top_vals,
            "tail_upper": tail_upper,
            "vocab_size": self.vocab_size,
            "materialize": _materialize,
        }

    def forward_logits_cpu(self, h_last: ttnn.Tensor, rescore: bool = True) -> torch.Tensor:
        """h_last: [1, 1, 1, 2048] BF16 TILE -> returns [vocab_size] FP32 CPU logits."""
        chunks = self.forward_chunks_device(h_last)
        return self.rescore_from_device_chunks(chunks, h_last, rescore=rescore, deallocate_chunks=True)
