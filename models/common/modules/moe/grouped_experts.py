# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full-tile, expert-grouped prefill using the resident decode weight banks.

Each metadata entry selects one expert and 32 packed token rows. Gate/up and down
stream that expert's bank-shuffled BFP4 columns once for all 32 rows. The routed
SwiGLU stays FP32 in DEST until the weighted intermediate is packed to BF16;
down preserves FP32 assignment outputs for the subsequent expert reduction.
Only the device-side actual group count is processed, not the capacity padding.
Each DRAM bank feeds several row-neighbour workers that take the groups round-robin:
one full-tile worker per bank is compute-bound, several keep up with the weight stream.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import ttnn

from models.common.modules.moe.batched_experts import _bank_workers
from models.common.modules.moe.selected_experts import _row_ranges
from models.common.modules.moe.streaming_experts import (
    _bank_args,
    _bank_cores,
    _brisc_accessors,
    _cb,
    _read_page,
    _scratch_cb,
)
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (
    PerCoreRuntimeArgsDescriptor,
    UnifiedKernelDescriptor,
)

_KERNEL = Path(__file__).resolve().parent / "kernels" / "streaming" / "grouped_experts_kernel.cpp"
_BATCH_KERNEL = Path(__file__).resolve().parent / "kernels" / "streaming" / "grouped_expert_batches.cpp"
_SPLITS = 4  # workers per DRAM bank sharing the groups
_EXPERT_BATCH_SIZES = (1, 2, 4)


def qwen4_expert_batch() -> int:
    """QWEN4_EXPERT_BATCH: max token groups sharing one weight read per core; 0 (default) is off."""
    raw = os.environ.get("QWEN4_EXPERT_BATCH", "0").strip() or "0"
    if raw not in ("0", *map(str, _EXPERT_BATCH_SIZES)):
        raise ValueError(f"QWEN4_EXPERT_BATCH={raw!r}: expected 0 or one of {_EXPERT_BATCH_SIZES}")
    return int(raw)


def qwen4_expert_rows() -> bool:
    """QWEN4_EXPERT_ROWS: batched experts untilize FP32 output in L1 to row-major blocks (skips combine untilize)."""
    rows = os.environ.get("QWEN4_EXPERT_ROWS", "0").strip() == "1"
    if rows and not qwen4_expert_batch():
        raise ValueError("QWEN4_EXPERT_ROWS=1 requires QWEN4_EXPERT_BATCH > 0")
    return rows


class GroupedExperts:
    """Project packed groups with the existing bank-shuffled gate/up and down tensors."""

    def __init__(self, device, gate_up, down, hidden, intermediate, stored_experts):
        self.device = device
        self.gate_up = gate_up
        self.down = down
        self.hidden = hidden
        self.intermediate = intermediate
        self.cores = _bank_cores(device)
        self.banks = device.dram_grid_size().x
        if len(self.cores) != self.banks:
            raise ValueError("grouped experts require one worker per DRAM bank")
        if hidden % (32 * self.banks) or intermediate % (32 * self.banks):
            raise ValueError("hidden and intermediate dimensions must split into whole tiles per bank")
        for tensor, k, n in ((gate_up, hidden, 2 * intermediate), (down, intermediate, hidden)):
            if tuple(tensor.shape)[-2:] != (stored_experts * k, n):
                raise ValueError(f"resident weight shape must end in [{stored_experts * k}, {n}]")
            config = tensor.memory_config()
            if (tensor.dtype != ttnn.bfloat4_b or tensor.layout != ttnn.TILE_LAYOUT
                    or config.memory_layout != ttnn.TensorMemoryLayout.WIDTH_SHARDED
                    or config.buffer_type != ttnn.BufferType.DRAM):
                raise ValueError("grouped experts require resident WIDTH_SHARDED DRAM BFP4 weights")
        self.splits = _SPLITS
        self._programs = [None, None]
        self._signatures = [None, None]
        self.stored_experts = stored_experts
        self._batched = None
        bs = qwen4_expert_batch()
        if bs > 0:
            self._batched = GroupedExpertBatches(
                device, gate_up, down,
                hidden=hidden, intermediate=intermediate,
                stored_experts=stored_experts, max_batch=bs,
                rows=qwen4_expert_rows(),
            )

    @staticmethod
    def _check_tiles(tensor, shape, name):
        config = tensor.memory_config()
        if (tuple(tensor.shape) != shape or tensor.dtype != ttnn.bfloat16
                or tensor.layout != ttnn.TILE_LAYOUT
                or config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                or config.buffer_type != ttnn.BufferType.DRAM):
            raise ValueError(f"{name} must be interleaved DRAM BF16 tiles {shape}")

    def _build(self, x, route_weights, experts, out, resident, fused):
        kt = x.shape[-1] // 32
        nt = out.shape[-1] // 32
        per_bank_out = nt // self.banks
        # Three 16-tile weight blocks pipeline NCRISC reads against full-tile math.
        # At H=2048, all CBs together use <170 KiB on each bank worker.
        subblock_k = min(16, kt)
        if kt % subblock_k:
            raise ValueError("projection K must divide into 16-tile streaming blocks")
        weight_tile = resident.get_tile()
        weight_bytes = weight_tile.get_tile_size(resident.dtype)
        block_bytes = subblock_k * weight_bytes
        page = _read_page(block_bytes, weight_bytes)
        tile = ttnn.TileDescriptor(ttnn.Tile([32, 32]))
        output_bytes = out.get_tile().get_tile_size(out.dtype)
        _, vcs = _bank_args(self.cores)
        # (core, bank, part, vc); a bank's workers use distinct request VCs.
        workers = [
            (row[p], bank, p, (vc + p) & 0x3)
            for bank, (row, (_, vc)) in enumerate(zip(_bank_workers(self.device, self.cores, self.splits), vcs))
            for p in range(self.splits)
        ]
        cs = _row_ranges([core for core, *_ in workers])
        cbs = [
            _cb(cs, 0, ttnn.bfloat16, 2048, kt, tile),
            _cb(cs, 1, resident.dtype, weight_bytes, 3 * subblock_k, ttnn.TileDescriptor(weight_tile)),
            _scratch_cb(cs, 2, 64),  # first metadata cache line, including runtime group count
            _scratch_cb(cs, 3, 64),  # current expert's metadata cache line
            _cb(cs, 4, out.dtype, output_bytes, 2, tile),
        ]
        if fused:
            cbs.append(_cb(cs, 5, ttnn.bfloat16, 2048, 1, tile))
        common = [
            ("num_tiles_k", kt),
            ("out_tiles", nt),
            ("per_bank_out", per_bank_out),
            ("subblock_k", subblock_k),
            ("fused_swiglu", int(fused)),
            ("splits", self.splits),
        ]
        # Both specializations share the accessor signature: C++ checks the
        # non-template if-constexpr branch even when down does not read routing.
        inputs = (x, experts, out, route_weights)
        runtime = [tensor.buffer_address() for tensor in inputs]
        kernel = UnifiedKernelDescriptor(
            kernel_source=str(_KERNEL),
            core_ranges=cs,
            ncrisc_named_compile_time_args=common + [
                ("weight_addr", resident.buffer_address()),
                ("weight_page_bytes", page),
                ("weight_pages", block_bytes // page),
                ("weight_block_bytes", block_bytes),
            ],
            brisc_compile_time_args=_brisc_accessors(inputs),
            brisc_named_compile_time_args=common + [("metadata_bytes", experts.shape[-1] * 4)],
            trisc_named_compile_time_args=common,
            trisc_compute_config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
            ),
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=[(core, [bank, vc, part]) for core, bank, part, vc in workers],
                brisc_args=[(core, runtime + [bank, part]) for core, bank, part, _ in workers],
                trisc_args=[(core, [part]) for core, _, part, _ in workers],
            ),
        )
        return ttnn.ProgramDescriptor(kernels=kernel.get_kernel_descriptors().kernels, cbs=cbs, semaphores=[])

    def __call__(self, packed_x, packed_weights, experts):
        # The batch kernel's metadata buffer holds MAX_GROUPS groups; larger calls keep the original path.
        if self._batched is not None and packed_x.shape[-2] // 32 <= self._batched.MAX_GROUPS:
            return self._batched(packed_x, packed_weights, experts)
        rows = packed_x.shape[-2]
        if rows == 0 or rows % 32:
            raise ValueError("packed token capacity must be a positive multiple of 32")
        self._check_tiles(packed_x, (1, 1, rows, self.hidden), "packed_x")
        self._check_tiles(packed_weights, (1, 1, rows, 32), "packed_weights")
        metadata_width = ((rows // 32 + 1 + 31) // 32) * 32
        config = experts.memory_config()
        if (tuple(experts.shape) != (1, 1, 1, metadata_width) or experts.dtype != ttnn.uint32
                or experts.layout != ttnn.ROW_MAJOR_LAYOUT
                or config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                or config.buffer_type != ttnn.BufferType.DRAM):
            raise ValueError("experts must be the interleaved DRAM UINT32 grouped-routing metadata row")
        activated = ttnn.empty(
            [1, 1, rows, self.intermediate], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        out = ttnn.empty(
            [1, 1, rows, self.hidden], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for stage, x, result, resident in (
            (0, packed_x, activated, self.gate_up),
            (1, activated, out, self.down),
        ):
            tensors = [x, experts, result, resident, packed_weights]
            signature = tuple((int(t.buffer_address()), tuple(t.shape)) for t in tensors)
            if self._programs[stage] is None or signature != self._signatures[stage]:
                self._programs[stage] = self._build(x, packed_weights, experts, result, resident, stage == 0)
                self._signatures[stage] = signature
            ttnn.generic_op(tensors, self._programs[stage])
        ttnn.deallocate(activated)
        return out


class GroupedExpertBatches:
    """Fused gate_up + weighted SwiGLU (L1) + down for batches of up to `max_batch` groups per core (1 launch).

    Bit-identical to GroupedExperts (LoFi + FP32 DEST + pack-thread SwiGLU), eliminating intermediate DRAM
    traffic and 8x redundant input reads while balancing batches largest-first across all cores.
    """

    MAX_GROUPS = 2047
    META_BYTES = 8192
    L1_BUDGET = 1_200_000
    BLOCK_COLUMNS = 4

    def __init__(
        self,
        device,
        gate_up,
        down,
        hidden: int,
        intermediate: int,
        stored_experts: int,
        max_batch: int = 4,
        rows: bool = False,
    ):
        if max_batch not in _EXPERT_BATCH_SIZES:
            raise ValueError(f"max_batch={max_batch}: expected one of {_EXPERT_BATCH_SIZES}")
        self.device = device
        self.gate_up = gate_up
        self.down = down
        self.hidden = hidden
        self.intermediate = intermediate
        self.stored_experts = stored_experts
        self.max_batch = max_batch
        self.rows = rows
        self.banks = device.dram_grid_size().x
        self.latent_tiles = hidden // 32
        self.inter_tiles = intermediate // 32
        if hidden % (32 * self.banks) or intermediate % (32 * self.banks):
            raise ValueError("hidden and intermediate dimensions must split into whole tiles per bank")
        grid = device.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
        self.core_set = _row_ranges(self.cores)
        self.weight_tile_bytes = gate_up.get_tile().get_tile_size(gate_up.dtype)
        self.cb_pages = self._plan_buffers(
            self.latent_tiles, self.inter_tiles, max_batch, self.weight_tile_bytes, rows
        )
        self._program = None
        self._signature = None

    @classmethod
    def _plan_buffers(cls, latent: int, inter: int, batch: int, weight_tile_bytes: int, rows: bool) -> dict:
        step = math.lcm(2 * latent, inter)
        weights = step * math.ceil(4 * latent / step)
        if (2 * latent * inter) % weights or (latent * inter) % weights:
            raise ValueError(
                f"no weight buffer size fits gate_up ({2 * latent}t) and down ({inter}t) for latent={latent}, inter={inter}"
            )
        pages = {
            0: (batch * latent, 2048),  # cb_x (BF16)
            1: (weights, weight_tile_bytes),  # cb_w (BFP4)
            2: (1, 64),  # cb_batch_n
            3: (1, 64),  # cb_batch_t
            4: ((cls.BLOCK_COLUMNS if rows else 2) * batch, 4096),  # cb_y (FP32)
            5: (batch, 2048),  # cb_route (BF16)
            6: (batch * inter, 2048),  # cb_h (BF16)
            7: (1, cls.META_BYTES),  # cb_meta
        }
        total = sum(n * sz for n, sz in pages.values())
        if total > cls.L1_BUDGET:
            raise ValueError(f"expert batches of {batch} need {total} B L1/core, over {cls.L1_BUDGET}")
        if rows:
            x_bytes, block_pages = batch * latent * 2048, batch * cls.BLOCK_COLUMNS
            if x_bytes % (block_pages * 4096):
                raise ValueError(f"cb_x ({x_bytes} B) cannot alias block_pages={block_pages} FP32 tiles")
            pages[8] = (x_bytes // 4096, 4096)
        return pages

    def _build(self, packed_x, packed_weights, experts, out):
        tile = ttnn.TileDescriptor(ttnn.Tile([32, 32]))
        w_tile = ttnn.TileDescriptor(self.gate_up.get_tile())
        formats = {0: ttnn.bfloat16, 1: self.gate_up.dtype, 4: ttnn.float32, 5: ttnn.bfloat16, 6: ttnn.bfloat16}
        cbs = []
        for idx, (pages, size) in self.cb_pages.items():
            if idx == 8:
                continue
            if idx in formats:
                cbs.append(_cb(self.core_set, idx, formats[idx], size, pages, w_tile if idx == 1 else tile))
            else:
                cbs.append(_scratch_cb(self.core_set, idx, pages * size))
        compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
        )
        if self.rows:
            cbs[0].format_descriptors = [
                ttnn.CBFormatDescriptor(0, ttnn.bfloat16, 2048, tile),
                ttnn.CBFormatDescriptor(8, ttnn.float32, 4096, tile),
            ]
            unpack = [ttnn.UnpackToDestMode.Default] * 64
            unpack[8] = ttnn.UnpackToDestMode.UnpackToDestFp32
            compute.unpack_to_dest_mode.extend(unpack)

        y_groups = int(out.shape[1]) if self.rows else int(out.shape[-2]) // 32
        max_groups = min(int(packed_x.shape[-2]) // 32, y_groups, int(experts.shape[-1]) - 1)
        meta_bytes = int(experts.shape[-1]) * 4
        if not 1 <= max_groups <= self.MAX_GROUPS or meta_bytes > self.META_BYTES:
            raise ValueError(f"expert batches: max_groups={max_groups} or meta_bytes={meta_bytes} out of range")

        common = [
            ("latent_tiles", self.latent_tiles),
            ("hidden_tiles", self.inter_tiles),
            ("banks", self.banks),
            ("max_batch_groups", self.max_batch),
            ("max_groups_ct", self.MAX_GROUPS),
            ("rows_out", int(self.rows)),
        ]
        inputs = (packed_x, experts, out, packed_weights)
        addrs = [int(t.buffer_address()) for t in inputs]
        w_addrs = [int(self.gate_up.buffer_address()), int(self.down.buffer_address())]
        n_workers = len(self.cores)
        kernel = UnifiedKernelDescriptor(
            kernel_source=str(_BATCH_KERNEL),
            core_ranges=self.core_set,
            brisc_compile_time_args=_brisc_accessors(inputs),
            brisc_named_compile_time_args=[
                *common,
                ("num_experts", self.stored_experts),
                ("max_metadata_bytes_ct", self.META_BYTES),
            ],
            ncrisc_named_compile_time_args=[*common, ("weight_tile_bytes", self.weight_tile_bytes)],
            trisc_named_compile_time_args=common,
            trisc_compute_config=compute,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                brisc_args=[(c, addrs + [i, n_workers, max_groups, meta_bytes]) for i, c in enumerate(self.cores)],
                ncrisc_args=[(c, w_addrs + [i]) for i, c in enumerate(self.cores)],
                trisc_args=[(c, [i]) for i, c in enumerate(self.cores)],
            ),
        )
        return ttnn.ProgramDescriptor(kernels=kernel.get_kernel_descriptors().kernels, cbs=cbs, semaphores=[])

    def __call__(self, packed_x, packed_weights, experts):
        rows = packed_x.shape[-2]
        if rows == 0 or rows % 32:
            raise ValueError("packed token capacity must be a positive multiple of 32")
        if self.rows:
            blocks = self.latent_tiles // self.BLOCK_COLUMNS
            out = ttnn.empty(
                [1, rows // 32, blocks, 32 * self.BLOCK_COLUMNS * 32],
                dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        else:
            out = ttnn.empty(
                [1, 1, rows, self.hidden], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        tensors = [packed_x, experts, out, self.gate_up, self.down, packed_weights]
        signature = tuple((int(t.buffer_address()), tuple(t.shape)) for t in tensors)
        if self._program is None or signature != self._signature:
            self._program = self._build(packed_x, packed_weights, experts, out)
            self._signature = signature
        ttnn.generic_op(tensors, self._program)
        return out
