"""Qwen4-35B-A3B Path B Qwen Sparse Attention (QSA) Indexer & Sparse Decode over BFP8 KV Cache.

Exact upstream Qwen4MoeTextQSAIndexer + vLLM indexer_kv_dtype=fp8 (E4M3fn, no scales):
  - Indexer Q/K projection: hidden_states [T, 2048] @ index_qk_proj [2048, 640] -> Q [4, 128] + K_raw [128]
  - Q: q_layernorm (zero-centered 1+w, eps=1e-6) -> RoPE(pos, 64 dims) -> exact E4M3fn
  - K: 4-token mean (FP32->BF16) -> k_layernorm (1+w, eps=1e-6) -> RoPE(4g, 64 dims) -> exact E4M3fn
  - Paged indexer cache: [num_blocks * 4, 512] BF16 face-pair layout holding exact E4M3fn values
    (zero CPU unpack on Blackhole; 32 MiB/layer * 11 layers = 352 MiB for 8,192 blocks).
  - Decode sparse path (when pos >= sparse_threshold, default 2052):
      1. 1-core decode_step kernel: Q norm/RoPE/E4M3fn + raw_k_ring update + group-complete cache write
      2. 110-core FPU-sum indexer scan (~45-96 us/layer) -> FP32 scores
      3. 32-core tree-reduced deterministic radix top-512 select ((score desc, group_id asc) -> ascending IDs)
      4. 110-core bit-exact BFP8 sparse KV gather (BRISC=K, NCRISC=V, zero unpacking) -> scratch_kv [M*33, 2, 64, 256]
      5. Stock paged_scaled_dot_product_attention_decode over <= 2,051 tokens!
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import torch
import ttnn

KERNEL_DIR = Path(__file__).resolve().parent
MAX_GROUPS = int(os.environ.get("QWEN4_QSA_MAX_GROUPS", "131072"))  # up to 524,288 tokens / 4
PAGE_FLOATS = 1024  # 32 pages per row for scores_dram
SCRATCH_BLOCKS_PER_ROW = 33  # 33 * 64 = 2,112 slots (2,048 selected + up to 3 tail)


def merge_sparse_rows(sparse_out: ttnn.Tensor, dense_out: ttnn.Tensor, dense_positions: ttnn.Tensor) -> None:
    """Overwrite the rows of dense_out [1, B, 16, 256] whose dense position is -1 with those of sparse_out, bit for bit."""
    batch, tiles = int(dense_out.shape[1]), int(dense_out.shape[3]) // 32
    tile_bytes = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}[dense_out.dtype]
    if (sparse_out.dtype != dense_out.dtype or tuple(sparse_out.shape) != tuple(dense_out.shape) or int(dense_out.shape[2]) > 32
            or any(t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG for t in (sparse_out, dense_out))):
        raise ValueError(f"merge_sparse_rows: {sparse_out.shape} {sparse_out.dtype} into {dense_out.shape} {dense_out.dtype}")
    cores = [ttnn.CoreCoord(r, 0) for r in range(batch)]
    cset = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    tensors = [sparse_out, dense_out, dense_positions]
    ct = [0, tiles, tile_bytes]
    for t in tensors:
        ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    addresses = [t.buffer_address() for t in tensors]
    size = tiles * tile_bytes
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(
        kernels=[ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qsa_merge_rows_kernel.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cset, compile_time_args=ct, runtime_args=[(c, [*addresses, r]) for r, c in enumerate(cores)],
            config=ttnn.ReaderConfigDescriptor(),
        )],
        semaphores=[],
        cbs=[ttnn.CBDescriptor(total_size=size, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, size)])],
    ))


class Qwen4QSASharedScratch:
    """Shared device scratch buffers reused sequentially across all 11 sparse attention layers."""

    def __init__(self, device, max_rows: int = 4):
        self.device = device
        self.max_rows = max_rows
        DRAM = ttnn.DRAM_MEMORY_CONFIG

        # W_sum [1, 1, 32, 32] FP32 TILE for hardware FPU 4-head sum (exact 1.0f; constant 1/sqrt(128) is order-preserving!)
        w = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
        for r in range(8):
            w[0, 0, r, r * 4 : r * 4 + 4] = 1.0
        self.wsum_tt = ttnn.from_torch(w, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM)

        # Shared buffers per M in {1, 2, 4}: we allocate for max_rows=4 and slice/view or allocate per M
        self.q_idx_tile = ttnn.from_torch(
            torch.zeros((1, 1, 32, 128), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM,
        )
        self.scores_dram = ttnn.from_torch(
            torch.zeros((max_rows * (MAX_GROUPS // PAGE_FLOATS), PAGE_FLOATS), dtype=torch.float32),
            dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM,
        )
        self.topk_groups = ttnn.from_torch(
            torch.zeros((max_rows, 512), dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM,
        )
        self.scratch_k = ttnn.from_torch(
            torch.zeros((max_rows * SCRATCH_BLOCKS_PER_ROW, 2, 64, 256), dtype=torch.bfloat16),
            dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM,
        )
        self.scratch_v = ttnn.from_torch(
            torch.zeros((max_rows * SCRATCH_BLOCKS_PER_ROW, 2, 64, 256), dtype=torch.bfloat16),
            dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM,
        )
        # Pre-built identity scratch page tables for M = 1, 2, 3, 4 (row r -> blocks [r*33 .. r*33+32])
        self.scratch_page_tables = {}
        self.scratch_pos = {}
        self.default_slot_ids = {}
        self.batched_slot_ids = {}
        for m in (1, 2, 3, 4):
            pt = torch.arange(m * SCRATCH_BLOCKS_PER_ROW, dtype=torch.int32).reshape(m, SCRATCH_BLOCKS_PER_ROW)
            self.scratch_page_tables[m] = ttnn.from_torch(
                pt, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM,
            )
            self.scratch_pos[m] = ttnn.from_torch(
                torch.full((1, m), 2047, dtype=torch.int32),
                dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM,
            )
            self.default_slot_ids[m] = ttnn.from_torch(
                torch.zeros((1, m), dtype=torch.int32),
                dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM,
            )
            self.batched_slot_ids[m] = ttnn.from_torch(
                torch.arange(1, m + 1, dtype=torch.int32).reshape(1, m),
                dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM,
            )
        self.b2_mtp_slot_ids = ttnn.from_torch(
            torch.tensor([[1, 1, 2, 2]], dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM,
        )
        # Constant tiles for 64-core TRISC-FPU prefill_write (~80 KB total in DRAM)
        wavg = torch.zeros((1, 1, 32, 32), dtype=torch.bfloat16)
        for g in range(8):
            wavg[0, 0, g, g * 4 : g * 4 + 4] = 0.25
        self.pf_wavg_tt = ttnn.from_torch(wavg, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM)
        self.pf_scaler_tt = ttnn.from_torch(
            torch.full((1, 1, 32, 32), 1.0 / 128.0, dtype=torch.float32),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM,
        )
        self.pf_eps_tt = ttnn.from_torch(
            torch.full((1, 1, 32, 32), 1e-6, dtype=torch.float32),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM,
        )
        u16 = torch.arange(32768, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
        e4 = u16.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.bfloat16)
        e4_u16 = e4.view(torch.uint16).to(torch.int32)
        e4_u16[0x7F81:] = 0
        self.pf_lut32k_tt = ttnn.from_torch(
            e4_u16.to(torch.uint16).view(torch.bfloat16).reshape(32, 1024).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM,
        )


class Qwen4QSAIndexer:
    """Per-layer QSA indexer weights, paged FP8-exact indexer key cache, and 4-token raw key ring."""

    def __init__(self, device, attn_state_dict, max_slots: int = 5):
        self.device = device
        self.max_slots = max_slots
        self._pf_fpu_cache = {}
        self.ckc_hifi4 = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.paged_idx_k_cache = None
        self.q_norm_w_tile = None          # only with QWEN4_SPARSE_PREFILL_THRESHOLD > 0
        self._keys_chunk = None            # (start, tokens) of the last prefill_write
        self.num_blocks = 0
        self._device_materialized = False

        # Keep CPU copies so lazy-QSA profiles can defer ALL device DRAM allocations
        # until model.allocate_qsa_buffers() (after KV/MTP/warmup, preserving exact r8.0.1 DRAM layout).
        self._w_qk_cpu = attn_state_dict["indexer.index_qk_proj.weight"].detach().cpu().contiguous()
        self._w_qn_cpu = attn_state_dict["indexer.q_layernorm.weight"].detach().cpu().contiguous()
        self._w_kn_cpu = attn_state_dict["indexer.k_layernorm.weight"].detach().cpu().contiguous()

        self.w_qk_tt = None
        self.w_k_tt = None
        self.q_norm_w = None
        self.k_norm_w = None
        self.k_norm_w_tile = None
        self.raw_k_ring = None

        _defer = (
            os.environ.get("QWEN4_QSA_DECODE") == "1"
            and int(os.environ.get("QWEN4_QSA_THRESHOLD", "2052")) > 2052
            and os.environ.get("QWEN4_QSA_LAZY", "1") == "1"
        )
        if not _defer:
            self.materialize_device_tensors()

    def materialize_device_tensors(self):
        if self._device_materialized:
            return
        DRAM = ttnn.DRAM_MEMORY_CONFIG
        w_qk = self._w_qk_cpu
        w_qn = self._w_qn_cpu
        w_kn = self._w_kn_cpu
        self.w_qk_tt = ttnn.from_torch(
            w_qk.T.contiguous().unsqueeze(0).unsqueeze(0).to(torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self.w_k_tt = ttnn.from_torch(
            w_qk[512:, :].T.contiguous().unsqueeze(0).unsqueeze(0).to(torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self.q_norm_w = ttnn.from_torch(
            (1.0 + w_qn.float()).to(torch.bfloat16).reshape(1, 128).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self.k_norm_w = ttnn.from_torch(
            (1.0 + w_kn.float()).to(torch.bfloat16).reshape(1, 128).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self.k_norm_w_tile = ttnn.from_torch(
            (1.0 + w_kn.float()).to(torch.bfloat16).reshape(1, 1, 1, 128).expand(1, 1, 32, 128).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM,
        )
        if int(os.environ.get("QWEN4_SPARSE_PREFILL_THRESHOLD", "0")) > 0:
            self.q_norm_w_tile = ttnn.from_torch(
                (1.0 + w_qn.float()).to(torch.bfloat16).reshape(128).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=DRAM,
            )
        self.raw_k_ring = ttnn.from_torch(
            torch.zeros((self.max_slots * 4, 128), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device, memory_config=DRAM,
        )
        self._w_qk_cpu = None
        self._w_qn_cpu = None
        self._w_kn_cpu = None
        self._device_materialized = True

    def allocate_cache(self, num_blocks: int):
        if self.paged_idx_k_cache is not None and self.num_blocks == num_blocks:
            return self.paged_idx_k_cache
        if self.paged_idx_k_cache is not None:
            ttnn.deallocate(self.paged_idx_k_cache)
        self.num_blocks = int(num_blocks)
        self.paged_idx_k_cache = ttnn.from_torch(
            torch.zeros((self.num_blocks * 4, 512), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return self.paged_idx_k_cache

    def capture_ring(self, slot: int = 0) -> torch.Tensor:
        full = ttnn.to_torch(self.raw_k_ring)
        return full[slot * 4 : slot * 4 + 4].clone().contiguous()

    def restore_ring(self, ring_cpu: torch.Tensor, slot: int = 0):
        if not self._device_materialized or self.raw_k_ring is None:
            return
        full = ttnn.to_torch(self.raw_k_ring)
        full[slot * 4 : slot * 4 + 4] = ring_cpu.to(torch.bfloat16)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(full, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            self.raw_k_ring,
        )

    def copy_ring_slot(self, src_slot: int, dst_slot: int):
        if not self._device_materialized or self.raw_k_ring is None:
            return
        full = ttnn.to_torch(self.raw_k_ring)
        full[dst_slot * 4 : dst_slot * 4 + 4] = full[src_slot * 4 : src_slot * 4 + 4].clone()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(full, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            self.raw_k_ring,
        )

    def remap_batched_rings(self, indices: list[int]):
        if not self._device_materialized or self.raw_k_ring is None:
            return
        full = ttnn.to_torch(self.raw_k_ring)
        orig = full.clone()
        for dst, src in enumerate(indices):
            full[(dst + 1) * 4 : (dst + 1) * 4 + 4] = orig[(src + 1) * 4 : (src + 1) * 4 + 4]
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(full, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            self.raw_k_ring,
        )

    def prefill_write(
        self,
        normed_x: ttnn.Tensor,
        cos_dev: ttnn.Tensor,
        sin_dev: ttnn.Tensor,
        page_table: ttnn.Tensor,
        chunk_start_pos: int,
        T_actual: int,
        slot_id: int = 0,
        shared: Qwen4QSASharedScratch | None = None,
        rope_row0: int | None = None,
    ):
        """Project indexer K for a prefill chunk and write exact FP8-E4M3fn-quantized groups to paged_idx_k_cache.
        rope_row0: row of cos_dev/sin_dev for the chunk's first token; None = chunk_start_pos (plain text)."""
        rope_row0 = chunk_start_pos if rope_row0 is None else int(rope_row0)
        assert self.paged_idx_k_cache is not None, "paged_idx_k_cache not allocated"
        assert chunk_start_pos % 4 == 0, f"chunk_start_pos={chunk_start_pos} must be 4-aligned"
        self._keys_chunk = (int(chunk_start_pos), int(T_actual))
        k_tile = ttnn.matmul(
            normed_x, self.w_k_tt,
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.ckc_hifi4,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        n_groups = T_actual // 4
        max_pages = int(page_table.shape[-1])
        grid = self.device.compute_with_storage_grid_size()

        # Exact 220-worker dual-RISC soft-float kernel is default (512.0/512 top-512 vs CPU ref);
        # TRISC-FPU path failed the top-512 overlap check (506.3/498 at 126K) so keep disabled by default.
        if shared is not None and n_groups >= 8 and rope_row0 == chunk_start_pos and os.environ.get("QWEN4_QSA_PF_FPU", "0") == "1":
            n_tr = (n_groups + 7) // 8
            used = max(1, min(grid.x * grid.y, n_tr))
            ckey = (used, max_pages)
            cached = self._pf_fpu_cache.get(ckey)
            if cached is None:
                if used == 64 and grid.x >= 8 and grid.y >= 8:
                    used_coords = [ttnn.CoreCoord(x, y) for y in range(8) for x in range(8)]
                    cset = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
                else:
                    all_c = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
                    used_coords = all_c[:used]
                    cset = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in used_coords])
                cbs = [
                    ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.bfloat16, 2048)]),
                    ttnn.CBDescriptor(total_size=1 * 2048, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.bfloat16, 2048)]),
                    ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.bfloat16, 2048)]),
                    ttnn.CBDescriptor(total_size=1 * 4096, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(3, ttnn.float32, 4096)]),
                    ttnn.CBDescriptor(total_size=1 * 4096, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(4, ttnn.float32, 4096)]),
                    ttnn.CBDescriptor(total_size=2 * 2048, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.bfloat16, 2048)]),
                    ttnn.CBDescriptor(total_size=2 * 2048, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(6, ttnn.bfloat16, 2048)]),
                    ttnn.CBDescriptor(total_size=10752,    core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(7, ttnn.uint32, 10752)]),
                    ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(8, ttnn.bfloat16, 2048)]),
                    ttnn.CBDescriptor(total_size=1 * 4096, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(9, ttnn.float32, 4096)]),
                    ttnn.CBDescriptor(total_size=1 * 4096, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(10, ttnn.float32, 4096)]),
                    ttnn.CBDescriptor(total_size=4 * 4096, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(11, ttnn.float32, 4096)]),
                    ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(12, ttnn.bfloat16, 2048)]),
                    ttnn.CBDescriptor(total_size=2 * 2048, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(13, ttnn.bfloat16, 2048)]),
                    ttnn.CBDescriptor(total_size=65536 + 2048 + max_pages * 4 + 256, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(14, ttnn.uint32, 65536 + 2048 + max_pages * 4 + 256)]),
                ]
                ct_r = [0, 1, 2, 3, 4, 5, 6, 7]
                for t in (k_tile, shared.pf_wavg_tt, self.k_norm_w_tile, shared.pf_scaler_tt, shared.pf_eps_tt, cos_dev, sin_dev, self.raw_k_ring):
                    ct_r += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
                ct_c = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
                ct_w = [12, 14, max_pages]
                for t in (page_table, self.paged_idx_k_cache, shared.pf_lut32k_tt):
                    ct_w += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
                cached = (used_coords, cset, cbs, ct_r, ct_c, ct_w)
                self._pf_fpu_cache[ckey] = cached
            used_coords, cset, cbs, ct_r, ct_c, ct_w = cached

            k_a, wa_a, ga_a = k_tile.buffer_address(), shared.pf_wavg_tt.buffer_address(), self.k_norm_w_tile.buffer_address()
            sc_a, ep_a, co_a, si_a, ri_a = shared.pf_scaler_tt.buffer_address(), shared.pf_eps_tt.buffer_address(), cos_dev.buffer_address(), sin_dev.buffer_address(), self.raw_k_ring.buffer_address()
            pt_a, ca_a, lu_a = page_table.buffer_address(), self.paged_idx_k_cache.buffer_address(), shared.pf_lut32k_tt.buffer_address()
            rt_r, rt_c, rt_w = [], [], []
            base, rem, cur = n_tr // used, n_tr % used, 0
            for i in range(used):
                cnt = base + (1 if i < rem else 0)
                c = used_coords[i]
                rt_r.append((c, [k_a, wa_a, ga_a, sc_a, ep_a, co_a, si_a, ri_a, cur, cur + cnt, n_groups, chunk_start_pos, T_actual, slot_id, i]))
                rt_c.append((c, [cnt]))
                rt_w.append((c, [pt_a, ca_a, lu_a, cur, cur + cnt, n_groups, chunk_start_pos, T_actual, i]))
                cur += cnt
            ttnn.generic_op(
                [k_tile, shared.pf_wavg_tt, self.k_norm_w_tile, shared.pf_scaler_tt, shared.pf_eps_tt, cos_dev, sin_dev, self.raw_k_ring, page_table, self.paged_idx_k_cache, shared.pf_lut32k_tt],
                ttnn.ProgramDescriptor(
                    kernels=[
                        ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_indexer_prefill_write_fpu_reader.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset, compile_time_args=ct_r, runtime_args=rt_r, config=ttnn.ReaderConfigDescriptor()),
                        ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_indexer_prefill_write_fpu_compute.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset, compile_time_args=ct_c, runtime_args=rt_c, config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
                        ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_indexer_prefill_write_fpu_writer.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset, compile_time_args=ct_w, runtime_args=rt_w, config=ttnn.WriterConfigDescriptor()),
                    ],
                    semaphores=[], cbs=cbs,
                ),
            )
            ttnn.deallocate(k_tile)
            return

        coords = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
        # Always the full grid: the core set is part of the program, and a program per tail length could be compiled beside
        # a live decode trace. Workers without groups return at once.
        used = len(coords)
        num_workers = used * 2
        cset = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords[:used]])

        in_bytes = 256 + 8192 + 512 + 512 + 512 + 256 + 1024 + max_pages * 4 + 256
        cb0 = ttnn.CBDescriptor(total_size=in_bytes, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, in_bytes)])
        cb1 = ttnn.CBDescriptor(total_size=in_bytes, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.uint32, in_bytes)])
        acc_ct = []
        for t in (k_tile, self.k_norm_w, cos_dev, sin_dev, page_table, self.paged_idx_k_cache, self.raw_k_ring):
            acc_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_br = [0, max_pages] + acc_ct
        ct_nc = [1, max_pages] + acc_ct

        rt_br, rt_nc = [], []
        base = n_groups // num_workers
        rem = n_groups % num_workers
        cur = 0
        addrs = [
            k_tile.buffer_address(), self.k_norm_w.buffer_address(),
            cos_dev.buffer_address(), sin_dev.buffer_address(),
            page_table.buffer_address(), self.paged_idx_k_cache.buffer_address(),
            self.raw_k_ring.buffer_address(),
        ]
        for i in range(used):
            w_br = i * 2
            cnt_br = base + (1 if w_br < rem else 0)
            rt_br.append((coords[i], addrs + [cur, cur + cnt_br, n_groups, chunk_start_pos, T_actual, slot_id, w_br, rope_row0]))
            cur += cnt_br

            w_nc = i * 2 + 1
            cnt_nc = base + (1 if w_nc < rem else 0)
            rt_nc.append((coords[i], addrs + [cur, cur + cnt_nc, n_groups, chunk_start_pos, T_actual, slot_id, w_nc, rope_row0]))
            cur += cnt_nc

        k_br = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qsa_indexer_prefill_write_fp_kernel.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cset, compile_time_args=ct_br, runtime_args=rt_br,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_nc = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qsa_indexer_prefill_write_fp_kernel.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cset, compile_time_args=ct_nc, runtime_args=rt_nc,
            config=ttnn.WriterConfigDescriptor(),
        )
        ttnn.generic_op(
            [k_tile, self.k_norm_w, cos_dev, sin_dev, page_table, self.paged_idx_k_cache, self.raw_k_ring],
            ttnn.ProgramDescriptor(kernels=[k_br, k_nc], semaphores=[], cbs=[cb0, cb1]),
        )
        ttnn.deallocate(k_tile)

    def prefill_index_queries(self, normed_x, cos, sin):
        """Indexer queries of a prefill chunk: [1, 4, T, 128] BF16 (projection, RMS norm, RoPE on the first 64 dims)."""
        T = int(normed_x.shape[-2])
        qk = ttnn.matmul(normed_x, self.w_qk_tt, dtype=ttnn.bfloat16, compute_kernel_config=self.ckc_hifi4, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        q = ttnn.reshape(ttnn.slice(qk, [0, 0, 0, 0], [1, 1, T, 512]), [1, T, 4, 128])
        ttnn.deallocate(qk)
        q = ttnn.transpose(ttnn.rms_norm(q, weight=self.q_norm_w_tile, epsilon=1e-6), 1, 2)
        cos, sin = (ttnn.unsqueeze(t, 1) if len(t.shape) < 4 else t for t in (cos, sin))
        x0, x1, rest = q[..., :32], q[..., 32:64], q[..., 64:]
        rot = ttnn.add(ttnn.multiply(q[..., :64], cos), ttnn.multiply(ttnn.concat([ttnn.neg(x1), x0], dim=-1), sin))
        return ttnn.concat([rot, rest], dim=-1)

    def sparse_prefill_attention(self, q, k_cache, v_cache, normed_x, cos, sin, page_table, pos0: int, T_valid: int):
        """Exact top-512 selection + sparse attention for one prefill chunk; None if this chunk runs dense."""
        from models.demos.blackhole.qwen4 import qsa_sparse_prefill as sp

        if self._keys_chunk != (int(pos0), int(T_valid)):
            raise RuntimeError(f"sparse prefill: index keys of chunk ({pos0}, {T_valid}) were not written (last: {self._keys_chunk})")
        why = sp.why_dense(q, k_cache, v_cache, page_table, pos0) if self.q_norm_w_tile is not None else "indexer query norm not allocated"
        sp.note(why)
        if why is not None:
            return None
        iq = self.prefill_index_queries(normed_x, cos, sin)
        groups = sp.select_groups(iq, self.paged_idx_k_cache, page_table, pos0)
        ttnn.deallocate(iq)
        out = sp.sparse_prefill_sdpa(q, k_cache, v_cache, page_table, [groups], pos0, T_valid=T_valid)
        ttnn.deallocate(groups)
        return out

    def decode_step_update(
        self,
        normed_x: ttnn.Tensor,
        cos_dev: ttnn.Tensor,
        sin_dev: ttnn.Tensor,
        page_table: ttnn.Tensor,
        pos_tensor: ttnn.Tensor,
        rope_pos_tensor: ttnn.Tensor,
        shared: Qwen4QSASharedScratch,
        M: int = 1,
        slot_ids: ttnn.Tensor | None = None,
        compute_q: bool = True,
    ):
        """Compute Q_idx (when compute_q=True), update raw_k_ring, and write completed 4-tok group.
        pos_tensor: cache positions (addresses, ring, visibility); rope_pos_tensor: the same rows + the request's M-RoPE delta.
        When compute_q=False (bypass mode < threshold): uses 5x smaller w_k_tt + 1 core (~20 us/layer!)."""
        if compute_q:
            qk = ttnn.matmul(
                normed_x, self.w_qk_tt,
                dtype=ttnn.bfloat16,
                compute_kernel_config=self.ckc_hifi4,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                core_grid=ttnn.CoreGrid(y=4, x=5),
            )
            k_tile_base = 16
            roles = list(range(M * 4 + 1))
        else:
            qk = ttnn.matmul(
                normed_x, self.w_k_tt,
                dtype=ttnn.bfloat16,
                compute_kernel_config=self.ckc_hifi4,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                core_grid=ttnn.CoreGrid(y=1, x=4),
            )
            k_tile_base = 0
            roles = [M * 4]

        slots_tt = slot_ids if slot_ids is not None else shared.default_slot_ids[M]
        spos_tt = shared.scratch_pos[M]
        max_pages = int(page_table.shape[-1])
        grid = self.device.compute_with_storage_grid_size()
        coords = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)][: len(roles)]
        cset = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        work_bytes = 256 + 64 * 4 + 128 * 2 + 512 + 256 + 1024 + max_pages * 4 + 512
        cb0 = ttnn.CBDescriptor(total_size=work_bytes, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, work_bytes)])
        cb1 = ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.bfloat16, 2048)])
        tensors = [
            qk, self.q_norm_w, self.k_norm_w, cos_dev, sin_dev,
            page_table, pos_tensor, slots_tt, shared.q_idx_tile,
            self.raw_k_ring, self.paged_idx_k_cache, spos_tt, rope_pos_tensor,
        ]
        ct = [0, 1, M, max_pages, k_tile_base]
        for t in tensors:
            ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        addrs = [t.buffer_address() for t in tensors]
        rt = [(coords[i], addrs + [roles[i]]) for i in range(len(roles))]
        kdesc = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qsa_indexer_decode_step_kernel.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cset, compile_time_args=ct, runtime_args=rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=[kdesc], semaphores=[], cbs=[cb0, cb1]))
        ttnn.deallocate(qk)

    def batched_decode_hook(self, normed_x, ctx):
        """Index step of one batched decode layer. Returns the attention hook of batched_decode_forward, None = dense.

        ctx is built by Qwen4Transformer._batched_qsa_ctx. Its last entry is None when all rows attend the same way;
        otherwise it holds the positions of the dense rows (-1 for the sparse ones), and `positions` those of the sparse."""
        if ctx is None:
            return None
        cos, sin, page_table, positions, rope_positions, shared, rows, use_sparse, max_groups, slot_ids, pt_groups, dense_positions = ctx
        self.decode_step_update(normed_x, cos, sin, page_table, positions, rope_positions, shared, M=rows, slot_ids=slot_ids, compute_q=use_sparse)
        if not use_sparse:
            return None

        def hook(k_cache, v_cache):
            self.scan_select_and_gather(
                k_cache, v_cache, page_table, positions, shared, M=rows, max_visible_groups=max_groups, pt_groups=pt_groups,
                guard_rows=dense_positions is not None,
            )
            sparse = shared.scratch_k, shared.scratch_v, ttnn.reshape(shared.scratch_pos[rows], [rows]), shared.scratch_page_tables[rows]
            return sparse, dense_positions

        return hook

    def scan_select_and_gather(
        self,
        k_cache: ttnn.Tensor,
        v_cache: ttnn.Tensor,
        page_table: ttnn.Tensor,
        pos_tensor: ttnn.Tensor,
        shared: Qwen4QSASharedScratch,
        M: int,
        max_visible_groups: int,
        pt_groups: list[tuple[int, int]] | None = None,
        guard_rows: bool = False,
    ):
        """Run 110c FPU-sum indexer scan -> parallel deterministic radix top-512 -> 110c bit-exact BFP8 KV gather.
        pt_groups: list of (pt_row, row_mask) pairs; default [(0, (1<<M)-1)] for shared page_table (solo M=1/2).
        guard_rows: rows may be idle (position -1) or much shorter than others; see QSA_GUARD_ROWS in the scan reader."""
        max_pages = int(page_table.shape[-1])
        n_chunks_total = max(1, (max_visible_groups + 31) // 32)
        grid = self.device.compute_with_storage_grid_size()
        coords = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]

        if pt_groups is None:
            pt_groups = [(0, (1 << M) - 1)]

        # 1. 110-core FPU-sum indexer scan (once per distinct client page_table row)
        used = min(len(coords), n_chunks_total)
        cset = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords[:used]])
        meta_bytes = max_pages * 4 + 512
        cbs = [
            ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.bfloat16, 2048)]),
            ttnn.CBDescriptor(total_size=8 * 2048, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.bfloat16, 2048)]),
            ttnn.CBDescriptor(total_size=1 * 4096, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.float32, 4096)]),
            ttnn.CBDescriptor(total_size=1 * 4096, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(3, ttnn.float32, 4096)]),
            ttnn.CBDescriptor(total_size=2 * 4096, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(4, ttnn.float32, 4096)]),
            ttnn.CBDescriptor(total_size=meta_bytes, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.uint32, meta_bytes)]),
        ]
        ct_r = [0, 1, 2, 5, max_pages, M]
        for t in (shared.q_idx_tile, shared.wsum_tt, self.paged_idx_k_cache, page_table, pos_tensor):
            ct_r += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_c = [0, 1, 2, 3, 4]
        ct_w = [4, M, MAX_GROUPS, PAGE_FLOATS] + list(ttnn.TensorAccessorArgs(shared.scores_dram).get_compile_time_args())
        for pt_row_idx, row_mask in pt_groups:
            rt_r, rt_c, rt_w = [], [], []
            base, rem, cur = n_chunks_total // used, n_chunks_total % used, 0
            for i in range(used):
                cnt = base + (1 if i < rem else 0)
                rt_r.append((coords[i], [
                    shared.q_idx_tile.buffer_address(), shared.wsum_tt.buffer_address(),
                    self.paged_idx_k_cache.buffer_address(), page_table.buffer_address(),
                    pos_tensor.buffer_address(), cur, cur + cnt, pt_row_idx,
                    *((row_mask, self.num_blocks) if guard_rows else ()),
                ]))
                rt_c.append((coords[i], [cnt]))
                rt_w.append((coords[i], [shared.scores_dram.buffer_address(), cur, cur + cnt, row_mask]))
                cur += cnt
            ttnn.generic_op(
                [shared.q_idx_tile, shared.wsum_tt, self.paged_idx_k_cache, page_table, pos_tensor, shared.scores_dram],
                ttnn.ProgramDescriptor(
                    kernels=[
                        ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_indexer_scan_fast_reader.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset, compile_time_args=ct_r, runtime_args=rt_r, defines=[("QSA_GUARD_ROWS", "1")] if guard_rows else [], config=ttnn.ReaderConfigDescriptor()),
                        ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_indexer_scan_fast_compute.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset, compile_time_args=ct_c, runtime_args=rt_c, config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
                        ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_indexer_scan_fast_writer.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset, compile_time_args=ct_w, runtime_args=rt_w, config=ttnn.WriterConfigDescriptor()),
                    ],
                    semaphores=[], cbs=cbs,
                ),
            )

        # 2. Parallel deterministic radix top-512 select:
        #    1-op L1-direct dual-RISC tree-reduced no-guess parallel radix (32c x 2R for M<=3 up to 262K; 24c x 2R for M=4 up to 196K).
        #    Falls back to 32c_2r / 16c above that.
        use_noguess_1op = (M <= 3 and max_visible_groups <= 65536) or (M == 4 and max_visible_groups <= 49152)
        if use_noguess_1op and os.environ.get("QWEN4_QSA_TOPK_FAST", "1") == "1":
            cores_per_row = 32 if M <= 3 else 24
            ranges, rt_b, rt_n = [], [], []
            for r in range(M):
                row_coords = coords[r * cores_per_row : (r + 1) * cores_per_row]
                for c in row_coords:
                    ranges.append(ttnn.CoreRange(c, c))
                phys = [self.device.worker_core_from_logical_core(c) for c in row_coords]
                rp = phys[0]
                for ci, c in enumerate(row_coords):
                    lp = phys[(ci // 4) * 4]
                    args_b = [
                        shared.scores_dram.buffer_address(), shared.topk_groups.buffer_address(),
                        pos_tensor.buffer_address(),
                        r, ci, rp.x, rp.y, lp.x, lp.y,
                    ]
                    if ci == 0:
                        args_b += [int(phys[k].x) | (int(phys[k].y) << 16) for k in range(1, cores_per_row)]
                    rt_b.append((c, args_b))
                    rt_n.append((c, [shared.scores_dram.buffer_address(), r, ci, rp.x, rp.y]))
            cset_r = ttnn.CoreRangeSet(ranges)
            cbs_r = [
                ttnn.CBDescriptor(total_size=8192, core_ranges=cset_r, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, 8192)]),
                ttnn.CBDescriptor(total_size=278528, core_ranges=cset_r, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.uint32, 278528)]),
                ttnn.CBDescriptor(total_size=12288, core_ranges=cset_r, format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.uint32, 12288)]),
            ]
            sems_r = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cset_r, initial_value=0) for i in range(5)]
            ct_b = [0, 1, 2, MAX_GROUPS, PAGE_FLOATS, cores_per_row, 0, 1, 2, 3, 4]
            for t in (shared.scores_dram, shared.topk_groups, pos_tensor):
                ct_b += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            ct_n = [0, 1, 2, MAX_GROUPS, PAGE_FLOATS, cores_per_row, 1, 3, 4] + list(ttnn.TensorAccessorArgs(shared.scores_dram).get_compile_time_args())
            ttnn.generic_op(
                [shared.scores_dram, shared.topk_groups, pos_tensor],
                ttnn.ProgramDescriptor(
                    kernels=[
                        ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_radix_topk512_noguess_brisc.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset_r, compile_time_args=ct_b, runtime_args=rt_b, config=ttnn.ReaderConfigDescriptor()),
                        ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_radix_topk512_noguess_ncrisc.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset_r, compile_time_args=ct_n, runtime_args=rt_n, config=ttnn.WriterConfigDescriptor()),
                    ],
                    semaphores=sems_r, cbs=cbs_r,
                ),
            )
        elif M <= 3 and max_visible_groups > 8192:
            ranges, rt = [], []
            for r in range(M):
                y0, y1 = r * 3, r * 3 + 2
                # 32 cores in a 3-row block (11x3 = 33 >= 32 -> use cols 0..7 x rows 0..3? No, grid is 11x10 -> 3*3=9 <= 10!)
                row_coords = [ttnn.CoreCoord(w % 11, y0 + w // 11) for w in range(32)]
                for c in row_coords:
                    ranges.append(ttnn.CoreRange(c, c))
                phys = [self.device.worker_core_from_logical_core(c) for c in row_coords]
                coord_phys = phys[0]
                for wid, c in enumerate(row_coords):
                    args = [
                        shared.scores_dram.buffer_address(), shared.topk_groups.buffer_address(),
                        pos_tensor.buffer_address(), r, wid, coord_phys.x, coord_phys.y,
                    ]
                    if wid == 0:
                        args += [int(phys[w].x) | (int(phys[w].y) << 16) for w in range(1, 32)]
                    rt.append((c, args))
            cset_r = ttnn.CoreRangeSet(ranges)
            cb0_bytes_32 = (MAX_GROUPS // 32) * 8
            cb0_r = ttnn.CBDescriptor(total_size=cb0_bytes_32, core_ranges=cset_r, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.float32, cb0_bytes_32)])
            cb1_r = ttnn.CBDescriptor(total_size=24576, core_ranges=cset_r, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.uint32, 24576)])
            sems_r = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cset_r, initial_value=0) for i in (0, 1, 2, 3)]
            ct_rad_b = [0, 1, MAX_GROUPS, PAGE_FLOATS, 0, 1, 2, 3]
            for t in (shared.scores_dram, shared.topk_groups, pos_tensor):
                ct_rad_b += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            ct_rad_n = [0, 1, 2, 3, MAX_GROUPS]
            ttnn.generic_op(
                [shared.scores_dram, shared.topk_groups, pos_tensor],
                ttnn.ProgramDescriptor(
                    kernels=[
                        ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_radix_topk512_32c_2r_brisc.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset_r, compile_time_args=ct_rad_b, runtime_args=rt, config=ttnn.ReaderConfigDescriptor()),
                        ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_radix_topk512_32c_2r_ncrisc.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset_r, compile_time_args=ct_rad_n, runtime_args=[], config=ttnn.WriterConfigDescriptor()),
                    ],
                    semaphores=sems_r, cbs=[cb0_r, cb1_r],
                ),
            )
        else:
            ranges, rt = [], []
            for r in range(M):
                y0, y1 = r * 2, r * 2 + 1
                ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, y0), ttnn.CoreCoord(7, y1)))
                phys = [self.device.worker_core_from_logical_core(ttnn.CoreCoord(w % 8, y0 + w // 8)) for w in range(16)]
                coord_phys = phys[0]
                for wid in range(16):
                    c = ttnn.CoreCoord(wid % 8, y0 + wid // 8)
                    args = [
                        shared.scores_dram.buffer_address(), shared.topk_groups.buffer_address(),
                        pos_tensor.buffer_address(), r, wid, coord_phys.x, coord_phys.y,
                    ]
                    if wid == 0:
                        args += [int(phys[w].x) | (int(phys[w].y) << 16) for w in range(1, 16)]
                    rt.append((c, args))
            cset_r = ttnn.CoreRangeSet(ranges)
            cb0_bytes_16 = (MAX_GROUPS // 16) * 8
            cb0_r = ttnn.CBDescriptor(total_size=cb0_bytes_16, core_ranges=cset_r, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.float32, cb0_bytes_16)])
            cb1_r = ttnn.CBDescriptor(total_size=16384, core_ranges=cset_r, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.uint32, 16384)])
            sems_r = [
                ttnn.SemaphoreDescriptor(id=0, core_ranges=cset_r, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=cset_r, initial_value=0),
            ]
            ct_rad = [0, 1, MAX_GROUPS, PAGE_FLOATS, 0, 1]
            for t in (shared.scores_dram, shared.topk_groups, pos_tensor):
                ct_rad += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            ttnn.generic_op(
                [shared.scores_dram, shared.topk_groups, pos_tensor],
                ttnn.ProgramDescriptor(
                    kernels=[ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_radix_topk512_16c.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset_r, compile_time_args=ct_rad, runtime_args=rt, config=ttnn.ReaderConfigDescriptor())],
                    semaphores=sems_r, cbs=[cb0_r, cb1_r],
                ),
            )

        # 3. 110-core bit-exact pipelined-dedup BFP8 sparse KV gather (BRISC=K, NCRISC=V)
        total_units = M * 2 * 65
        used_g = min(len(coords), total_units)
        cset_g = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords[:used_g]])
        g_meta_bytes = 2048 + max_pages * 4 + 256
        cbs_g = [
            ttnn.CBDescriptor(total_size=64 * 1088, core_ranges=cset_g, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.bfloat8_b, 1088)]),
            ttnn.CBDescriptor(total_size=8 * 1088, core_ranges=cset_g, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.bfloat8_b, 1088)]),
            ttnn.CBDescriptor(total_size=g_meta_bytes, core_ranges=cset_g, format_descriptors=[ttnn.CBFormatDescriptor(2, ttnn.uint32, g_meta_bytes)]),
            ttnn.CBDescriptor(total_size=64 * 1088, core_ranges=cset_g, format_descriptors=[ttnn.CBFormatDescriptor(3, ttnn.bfloat8_b, 1088)]),
            ttnn.CBDescriptor(total_size=8 * 1088, core_ranges=cset_g, format_descriptors=[ttnn.CBFormatDescriptor(4, ttnn.bfloat8_b, 1088)]),
            ttnn.CBDescriptor(total_size=g_meta_bytes, core_ranges=cset_g, format_descriptors=[ttnn.CBFormatDescriptor(5, ttnn.uint32, g_meta_bytes)]),
        ]
        ct_gk = [0, 1, 2, M, max_pages, 0]
        for t in (k_cache, shared.scratch_k, page_table, shared.topk_groups, pos_tensor):
            ct_gk += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_gv = [3, 4, 5, M, max_pages, 1]
        for t in (v_cache, shared.scratch_v, page_table, shared.topk_groups, pos_tensor):
            ct_gv += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rt_gk, rt_gv = [], []
        base_u, rem_u, cur_u = total_units // used_g, total_units % used_g, 0
        for i in range(used_g):
            cnt = base_u + (1 if i < rem_u else 0)
            rt_gk.append((coords[i], [k_cache.buffer_address(), shared.scratch_k.buffer_address(), page_table.buffer_address(), shared.topk_groups.buffer_address(), pos_tensor.buffer_address(), cur_u, cur_u + cnt]))
            rt_gv.append((coords[i], [v_cache.buffer_address(), shared.scratch_v.buffer_address(), page_table.buffer_address(), shared.topk_groups.buffer_address(), pos_tensor.buffer_address(), cur_u, cur_u + cnt]))
            cur_u += cnt
        ttnn.generic_op(
            [k_cache, v_cache, shared.scratch_k, shared.scratch_v, page_table, shared.topk_groups, pos_tensor],
            ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_bfp8_gather_kernel.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset_g, compile_time_args=ct_gk, runtime_args=rt_gk, config=ttnn.ReaderConfigDescriptor()),
                    ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_bfp8_gather_kernel.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset_g, compile_time_args=ct_gv, runtime_args=rt_gv, config=ttnn.WriterConfigDescriptor()),
                ],
                semaphores=[], cbs=cbs_g,
            ),
        )
