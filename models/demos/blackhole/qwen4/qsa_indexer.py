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


class Qwen4QSAIndexer:
    """Per-layer QSA indexer weights, paged FP8-exact indexer key cache, and 4-token raw key ring."""

    def __init__(self, device, attn_state_dict, max_slots: int = 5):
        self.device = device
        self.max_slots = max_slots
        DRAM = ttnn.DRAM_MEMORY_CONFIG

        w_qk = attn_state_dict["indexer.index_qk_proj.weight"]  # [640, 2048] BF16
        w_qn = attn_state_dict["indexer.q_layernorm.weight"]    # [128] BF16
        w_kn = attn_state_dict["indexer.k_layernorm.weight"]    # [128] BF16

        self.w_qk_tt = ttnn.from_torch(
            w_qk.T.contiguous().unsqueeze(0).unsqueeze(0).to(torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM,
        )
        # Prefill only needs the K slice (cols 512..639 -> [2048, 128], 5x fewer FLOPs & no slice op!)
        self.w_k_tt = ttnn.from_torch(
            w_qk[512:, :].T.contiguous().unsqueeze(0).unsqueeze(0).to(torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM,
        )
        self.q_norm_w = ttnn.from_torch(
            (1.0 + w_qn.float()).to(torch.bfloat16).reshape(1, 128).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM,
        )
        self.k_norm_w = ttnn.from_torch(
            (1.0 + w_kn.float()).to(torch.bfloat16).reshape(1, 128).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM,
        )
        # Per-slot 4-token raw key ring [max_slots * 4, 128] BF16 RM in DRAM (4 KB/layer)
        self.raw_k_ring = ttnn.from_torch(
            torch.zeros((max_slots * 4, 128), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM,
        )
        self.ckc_hifi4 = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.paged_idx_k_cache = None
        self.num_blocks = 0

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
        full = ttnn.to_torch(self.raw_k_ring)
        full[slot * 4 : slot * 4 + 4] = ring_cpu.to(torch.bfloat16)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(full, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            self.raw_k_ring,
        )

    def copy_ring_slot(self, src_slot: int, dst_slot: int):
        full = ttnn.to_torch(self.raw_k_ring)
        full[dst_slot * 4 : dst_slot * 4 + 4] = full[src_slot * 4 : src_slot * 4 + 4].clone()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(full, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            self.raw_k_ring,
        )

    def remap_batched_rings(self, indices: list[int]):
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
    ):
        """Project indexer K for a prefill chunk and write exact FP8-E4M3fn-quantized groups to paged_idx_k_cache."""
        assert self.paged_idx_k_cache is not None, "paged_idx_k_cache not allocated"
        assert chunk_start_pos % 4 == 0, f"chunk_start_pos={chunk_start_pos} must be 4-aligned"
        k_tile = ttnn.matmul(
            normed_x, self.w_k_tt,
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.ckc_hifi4,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        n_groups = T_actual // 4
        n_blocks = (n_groups + 15) // 16
        max_pages = int(page_table.shape[-1])

        grid = self.device.compute_with_storage_grid_size()
        coords = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
        used = max(1, min(len(coords), max(1, n_blocks)))
        cset = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords[:used]])

        in_bytes = 256 + 8192 + 128 + 128 + 512 + 256 + max_pages * 4 + 256
        cb0 = ttnn.CBDescriptor(total_size=in_bytes, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, in_bytes)])
        cb1 = ttnn.CBDescriptor(total_size=4096, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.bfloat16, 1024)])
        ct = [0, 1, max_pages]
        for t in (k_tile, self.k_norm_w, cos_dev, sin_dev, page_table, self.paged_idx_k_cache, self.raw_k_ring):
            ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        rt = []
        base = n_blocks // used
        rem = n_blocks % used
        cur = 0
        for i in range(used):
            cnt = base + (1 if i < rem else 0)
            rt.append((coords[i], [
                k_tile.buffer_address(), self.k_norm_w.buffer_address(),
                cos_dev.buffer_address(), sin_dev.buffer_address(),
                page_table.buffer_address(), self.paged_idx_k_cache.buffer_address(),
                self.raw_k_ring.buffer_address(),
                cur, cur + cnt, n_groups, chunk_start_pos, T_actual, slot_id, i,
            ]))
            cur += cnt

        kdesc = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qsa_indexer_prefill_write_fp_kernel.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cset, compile_time_args=ct, runtime_args=rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        ttnn.generic_op(
            [k_tile, self.k_norm_w, cos_dev, sin_dev, page_table, self.paged_idx_k_cache, self.raw_k_ring],
            ttnn.ProgramDescriptor(kernels=[kdesc], semaphores=[], cbs=[cb0, cb1]),
        )
        ttnn.deallocate(k_tile)

    def decode_step_update(
        self,
        normed_x: ttnn.Tensor,
        cos_dev: ttnn.Tensor,
        sin_dev: ttnn.Tensor,
        page_table: ttnn.Tensor,
        pos_tensor: ttnn.Tensor,
        shared: Qwen4QSASharedScratch,
        M: int = 1,
        slot_ids: ttnn.Tensor | None = None,
        compute_q: bool = True,
    ):
        """Compute Q_idx (when compute_q=True), update raw_k_ring, and write completed 4-tok group.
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
        work_bytes = 256 + 64 * 3 + 128 * 2 + 512 + 256 + 1024 + max_pages * 4 + 512
        cb0 = ttnn.CBDescriptor(total_size=work_bytes, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, work_bytes)])
        cb1 = ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=cset, format_descriptors=[ttnn.CBFormatDescriptor(1, ttnn.bfloat16, 2048)])
        tensors = [
            qk, self.q_norm_w, self.k_norm_w, cos_dev, sin_dev,
            page_table, pos_tensor, slots_tt, shared.q_idx_tile,
            self.raw_k_ring, self.paged_idx_k_cache, spos_tt,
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
    ):
        """Run 110c FPU-sum indexer scan -> parallel deterministic radix top-512 -> 110c bit-exact BFP8 KV gather.
        pt_groups: list of (pt_row, row_mask) pairs; default [(0, (1<<M)-1)] for shared page_table (solo M=1/2)."""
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
                ]))
                rt_c.append((coords[i], [cnt]))
                rt_w.append((coords[i], [shared.scores_dram.buffer_address(), cur, cur + cnt, row_mask]))
                cur += cnt
            ttnn.generic_op(
                [shared.q_idx_tile, shared.wsum_tt, self.paged_idx_k_cache, page_table, pos_tensor, shared.scores_dram],
                ttnn.ProgramDescriptor(
                    kernels=[
                        ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_indexer_scan_fast_reader.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset, compile_time_args=ct_r, runtime_args=rt_r, config=ttnn.ReaderConfigDescriptor()),
                        ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_indexer_scan_fast_compute.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset, compile_time_args=ct_c, runtime_args=rt_c, config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
                        ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "qsa_indexer_scan_fast_writer.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cset, compile_time_args=ct_w, runtime_args=rt_w, config=ttnn.WriterConfigDescriptor()),
                    ],
                    semaphores=[], cbs=cbs,
                ),
            )

        # 2. Parallel deterministic radix top-512 select:
        #    <= 32K (max_visible_groups <= 8192) or M == 4: 16c 1-level flat packed-uint16 (115 us @ 8K, 176 us @ 32K)
        #    >  32K and M <= 3: 32c x 2-RISC (64 threads/row) 1-level flat packed-uint16 (235 us @ 64K, 268 us @ 131K)
        if M <= 3 and max_visible_groups > 8192:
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
