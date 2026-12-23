# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Prefill MoE with all activations in L1 (QWEN4_FAST_MOE_PREFILL), bit-identical to
GroupedRouting + GroupedExperts + grouped_combine.

Those three stages exchange the packed token rows and the FP32 expert outputs through DRAM (~0.6 GB per
2,048-token layer). Here DRAM only sees x, the weights and the result:

  route.cpp         token top-k, group prefix sum and group map in one launch; x goes row-major into L1 on
                    the cores routing leaves free (untilize_rows.cpp)
  experts_up.cpp    reads each group's token rows through the map; gate_up + weighted SwiGLU -> BF16 in L1
  experts_down.cpp  per phase (a part of the output columns, since the full output does not fit in L1): writes
                    every token's FP32 row segment straight into its slot on the core that sums it
  reduce.cpp        per phase: FP32 sum in slot order, one BF16 rounding, output tiles

All buffers are invocation-local. ``plan`` picks the fastest layout that fits the free L1 and keeps it for that token
count; without one the caller keeps the DRAM path.
"""
from __future__ import annotations

import os
from pathlib import Path

import ttnn

from models.common.modules.moe.selected_experts import _CachedProgram, _row_ranges
from models.common.modules.moe.streaming_experts import _brisc_accessors, _cb, _scratch_cb
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (
    PerCoreRuntimeArgsDescriptor,
    UnifiedKernelDescriptor,
)

_KERNELS = Path(__file__).resolve().parent / "kernels" / "grouped_moe"
# (output columns per block, phases, SwiGLU output in L1, groups per gate/up batch, tilize strips), fastest first.
# Every phase must read from all banks.
_PLANS = ((4, 2, False, 6, 4), (4, 2, True, 4, 1), (4, 2, False, 4, 1), (2, 4, True, 4, 1), (2, 4, False, 4, 1))
_DOWN_BATCH = 4  # groups sharing one read of the down weights
# Weight tiles read over NoC 1: of the 128 of a gate + up column pair, and per output column of 16 (measured best).
_NOC1_UP, _NOC1_DOWN = 48, 3
_BF16, _FP32 = 2048, 4096  # tile bytes
# L1 per core left free when a layout is first chosen. A server chooses during warm-up and allocates more L1 later
# (35 KB measured with one sequence); the choice must still fit then, or a new program is built while serving.
_L1_RESERVE = 64 * 1024


def qwen4_fast_moe_prefill() -> bool:
    """QWEN4_FAST_MOE_PREFILL: L1-resident grouped prefill MoE (0 default off)."""
    return os.environ.get("QWEN4_FAST_MOE_PREFILL", "0").strip() == "1"


def _rows(device, shape, dtype, l1=True):
    return ttnn.empty(shape, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device,
                      memory_config=ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG)


class GroupedMoE:
    """``x`` [1,1,T,H] and router ``logits`` [1,1,T,E+32] -> MoE output [1,1,T,H], all BF16 DRAM tiles."""

    MIN_CORES = 110

    def __init__(self, device, gate_up, down, hidden: int, intermediate: int, num_experts: int, top_k: int,
                 shared_slot: int):
        self.device, self.gate_up, self.down = device, gate_up, down
        self.hidden, self.num_experts, self.top_k, self.shared_slot = hidden, num_experts, top_k, shared_slot
        self.latent, self.inter, self.selected = hidden // 32, intermediate // 32, top_k + 1
        self.banks = device.dram_grid_size().x
        grid = device.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
        self.weight_tile = gate_up.get_tile()
        self.weight_bytes = self.weight_tile.get_tile_size(gate_up.dtype)
        self.fits_model = (
            len(self.cores) >= self.MIN_CORES
            and all(self.latent % (columns * phases * self.banks) == 0 for columns, phases, *_ in _PLANS)
            and intermediate % (32 * self.banks) == 0
            and num_experts % 32 == 0 and num_experts <= shared_slot < 65536 and self.selected <= 16
            and gate_up.dtype == down.dtype == ttnn.bfloat4_b
        )
        self._programs = {}
        self._plans = {}  # token count -> layout, or None for the DRAM path

    # ---- sizes -------------------------------------------------------------------------------------------------

    def _groups(self, tokens):
        return min(tokens * self.top_k + (tokens + 31) // 32,
                   (tokens * self.selected + 31) // 32 + self.num_experts + 1)

    def _slice(self, cores):
        """Experts per histogram slice: a multiple of 4 (16-byte NoC alignment) with at most one slice per core."""
        return max(8, 4 * -(-(self.num_experts + 1) // (4 * cores)))

    def _up_cbs(self, meta_bytes, b, strips):
        k = self.latent
        return {0: (k // strips, _BF16), 1: (b * k, _BF16), 2: (4 * k, self.weight_bytes), 3: (b, _BF16), 4: (2 * b, _BF16),
                5: (1, 64), 6: (1, 64), 7: (1, meta_bytes), 8: (1, 128), 9: (2, 64)}

    def _down_cbs(self, meta_bytes, c):
        h, b = self.inter, _DOWN_BATCH
        return {0: (b * h, _BF16), 1: (2 * c * h, self.weight_bytes), 2: (2 * c, _FP32), 3: (2 * c, _FP32),
                4: (1, 64), 5: (1, 64), 6: (1, 64), 7: (1, meta_bytes), 8: (1, 2 * 128 * b), 9: (2, 64)}

    def _l1_need(self, tokens, banks, plan):
        """Largest L1 use per bank over the stages: live tensors plus circular buffers."""
        columns, phases, middle_l1, up_batch, strips = plan
        groups, tile_rows = self._groups(tokens), (tokens + 31) // 32
        meta = 4 * self._meta_words(groups)
        per_bank = lambda pages, size: -(-pages // banks) * size
        size = lambda cbs: sum(n * s for n, s in cbs.values())
        shared = per_bank(groups, 128) + meta + (per_bank(groups, self.inter * _BF16) if middle_l1 else 0)
        up = per_bank(tokens, 2 * self.hidden) + size(self._up_cbs(meta, up_batch, strips))
        reduction = self._items_per_core(tokens, plan) * self.selected * columns * _FP32
        reduce_cbs = _FP32 + 3 * columns * _BF16
        return shared + max(up, reduction + max(size(self._down_cbs(meta, columns)), reduce_cbs))

    def _items_per_core(self, tokens, plan):
        return -(-((tokens + 31) // 32 * (self.latent // plan[0] // plan[1])) // len(self.cores))

    @staticmethod
    def _meta_words(groups):
        return (groups + 32) // 32 * 32

    def plan(self, x, logits):
        """The layout for this token count, or None. It is chosen once, so later calls reuse the warmed programs."""
        if not self.fits_model:
            return None
        for tensor, width in ((x, self.hidden), (logits, self.num_experts + 32)):
            if (tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT
                    or tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                    or tuple(tensor.shape)[:2] != (1, 1) or tensor.shape[-1] != width
                    or tensor.shape[-2] != x.shape[-2] or tuple(tensor.get_tile().tile_shape) != (32, 32)):
                return None
        tokens = int(x.shape[-2])
        tile_rows = (tokens + 31) // 32
        if not 2 <= tile_rows <= 64 or -(-(self.num_experts + 1) // self._slice(tile_rows)) > tile_rows:
            return None
        view = ttnn.get_memory_view(self.device, ttnn.BufferType.L1)
        free, banks = int(view.largest_contiguous_bytes_free_per_bank), int(view.num_banks)
        fits = lambda plan, limit: self._l1_need(tokens, banks, plan) <= limit
        if tokens not in self._plans or (self._plans[tokens] and not fits(self._plans[tokens], free)):
            self._plans[tokens] = next((plan for plan in _PLANS if fits(plan, free - _L1_RESERVE)), None)
        return self._plans[tokens]

    # ---- programs ----------------------------------------------------------------------------------------------

    def _run(self, key, tensors, build):
        self._programs.setdefault(key, _CachedProgram()).run(tensors, build)

    def _program(self, name, cores, cbs, tensors, named, ncrisc=(), brisc=(), trisc=(), compute=None, common=None):
        """One unified kernel on ``cores``; every RISC gets the tensors' accessors as compile-time arguments and
        ``brisc``/``ncrisc``/``trisc`` map a worker index to its runtime arguments."""
        cs = _row_ranges(cores)
        accessors = _brisc_accessors(tensors)
        per_core = lambda make: [(c, make(i)) for i, c in enumerate(cores)] if make else []
        kernel = UnifiedKernelDescriptor(
            kernel_source=str(_KERNELS / name), core_ranges=cs,
            ncrisc_compile_time_args=accessors, brisc_compile_time_args=accessors,
            ncrisc_named_compile_time_args=named, brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            brisc_common_runtime_args=common or [], ncrisc_common_runtime_args=common or [],
            trisc_compute_config=compute or ttnn.ComputeConfigDescriptor(),
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=per_core(ncrisc), brisc_args=per_core(brisc), trisc_args=per_core(trisc)),
        )
        return kernel.get_kernel_descriptors().kernels, [make(cs) for make in cbs]

    def _coordinates(self, cores):
        physical = [self.device.worker_core_from_logical_core(c) for c in cores]
        return [int(c.x) | (int(c.y) << 16) for c in physical]

    def _tile_cb(self, index, dtype, page, pages, tile=None):
        descriptor = ttnn.TileDescriptor(tile or ttnn.Tile((32, 32)))
        return lambda cs: _cb(cs, index, dtype, page, pages, descriptor)

    def _build_route(self, x, logits, rows, group_map, meta):
        tokens = int(x.shape[-2])
        tile_rows = (tokens + 31) // 32
        routers, spare = self.cores[:tile_rows], self.cores[tile_rows:]
        spare = spare[:min(len(spare), tile_rows)]
        slice_experts = self._slice(tile_rows)
        slices = -(-(self.num_experts + 1) // slice_experts)
        table = slices * slice_experts * 4
        columns = self.num_experts // 32 + 1
        # Same layout as in route.cpp: records, row buffers, flags, tables, gathered slices, map cells, meta page.
        shared = (32 * 64 + 5 * columns * 64 + 64 + 4 * table + (tile_rows + 1) * slice_experts * 4
                  + 32 * self.selected * 16 + int(meta.shape[-1]) * 4)
        scratch = lambda index, size: lambda cs: _scratch_cb(cs, index, (size + 63) // 64 * 64)
        addresses = [t.buffer_address() for t in (logits, group_map, meta)]
        args = lambda i: [*addresses, i]
        kernels, cbs = self._program(
            "route.cpp", routers, [scratch(0, shared), self._tile_cb(1, ttnn.bfloat16, _BF16, columns)],
            (logits, group_map, meta),
            [("num_logits", self.num_experts), ("top_k", self.top_k), ("shared_slot", self.shared_slot),
             ("tokens", tokens), ("slice", slice_experts), ("meta_words", int(meta.shape[-1]))],
            ncrisc=args, brisc=args, trisc=args, common=self._coordinates(routers))
        route_set = _row_ranges(routers)
        args = lambda i: [x.buffer_address(), rows.buffer_address(), i, len(spare)]
        untilize, untilize_cbs = self._program(
            "untilize_rows.cpp", spare,
            [self._tile_cb(0, ttnn.bfloat16, _BF16, 2 * self.latent), self._tile_cb(1, ttnn.bfloat16, _BF16, 2 * self.latent)],
            (x, rows), [("tokens", tokens), ("width_tiles", self.latent)], ncrisc=args, brisc=args, trisc=args)
        return ttnn.ProgramDescriptor(
            kernels=[*kernels, *untilize], cbs=[*cbs, *untilize_cbs],
            semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=route_set, initial_value=0) for i in range(3)])

    def _expert_named(self, columns, phases, batch, strips, noc1_tiles):
        return [("latent_tiles", self.latent), ("hidden_tiles", self.inter), ("banks", self.banks),
                ("max_batch_groups", batch), ("strips", strips), ("num_experts", self.num_experts + 1), ("selected", self.selected),
                ("cores", len(self.cores)), ("block_columns", columns), ("phases", phases), ("weight_tile_bytes", self.weight_bytes), ("noc1_tiles", noc1_tiles)]

    def _build_experts(self, name, weights, tensors, sizes, formats, groups, plan, batch, noc1_tiles, phase=0):
        compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False)
        cbs = []
        for index, (pages, page) in sizes.items():
            if index in formats:
                dtype = formats[index]
                cbs.append(self._tile_cb(index, dtype, page, pages, self.weight_tile if dtype == weights.dtype else None))
            else:
                cbs.append(lambda cs, index=index, page=page, pages=pages: ttnn.CBDescriptor(
                    total_size=pages * page, core_ranges=cs,
                    format_descriptors=[ttnn.CBFormatDescriptor(index, ttnn.bfloat16, page)]))
        addresses = [t.buffer_address() for t in tensors]
        meta_bytes = int(tensors[2].shape[-1]) * 4
        kernels, cbs = self._program(
            name, self.cores, cbs, tensors, self._expert_named(*plan[:2], batch, plan[4], noc1_tiles),
            ncrisc=lambda i: [weights.buffer_address(), i, phase],
            brisc=lambda i: [*addresses, i, len(self.cores), groups, meta_bytes, weights.buffer_address(), phase],
            trisc=lambda i: [i], compute=compute, common=self._coordinates(self.cores))
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])

    def _build_reduce(self, reduction, out, plan, phase):
        columns, phases, *_ = plan
        compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        # FP32 inputs must bypass SrcA and unpack directly to DEST at full precision.
        unpack = [ttnn.UnpackToDestMode.Default] * 64
        unpack[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute.unpack_to_dest_mode.extend(unpack)
        args = lambda i: [reduction.buffer_address(), out.buffer_address(), i, len(self.cores), phase]
        kernels, cbs = self._program(
            "reduce.cpp", self.cores,
            [self._tile_cb(0, ttnn.float32, _FP32, 1),
             self._tile_cb(1, ttnn.bfloat16, _BF16, columns), self._tile_cb(2, ttnn.bfloat16, _BF16, 2 * columns)],
            (reduction, out),
            [("tokens", int(out.shape[-2])), ("latent_tiles", self.latent), ("selected", self.selected),
             ("block_columns", columns), ("phases", phases)],
            ncrisc=args, brisc=args, trisc=args, compute=compute)
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])

    # ---- run ---------------------------------------------------------------------------------------------------

    def __call__(self, x, logits, plan):
        device, tokens = self.device, int(x.shape[-2])
        columns, phases, middle_l1, up_batch, strips = plan
        groups, tile_rows = self._groups(tokens), (tokens + 31) // 32
        out = ttnn.empty([1, 1, tokens, self.hidden], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
        meta = _rows(device, [1, 1, 1, self._meta_words(groups)], ttnn.uint32)
        group_map = _rows(device, [1, 1, groups, 32], ttnn.uint32)
        middle = _rows(device, [1, 1, groups, self.inter * 1024], ttnn.bfloat16, l1=middle_l1)
        rows = _rows(device, [1, 1, tokens, self.hidden], ttnn.bfloat16)
        meta_bytes = int(meta.shape[-1]) * 4

        tensors = [x, logits, rows, group_map, meta]
        self._run(("route", tokens, plan), tensors, lambda: self._build_route(*tensors))
        up = (rows, group_map, meta, middle)
        self._run(("up", tokens, plan), [*up, self.gate_up], lambda: self._build_experts(
            "experts_up.cpp", self.gate_up, up, self._up_cbs(meta_bytes, up_batch, strips),
            {0: ttnn.bfloat16, 1: ttnn.bfloat16, 2: self.gate_up.dtype, 3: ttnn.bfloat16, 4: ttnn.bfloat16},
            groups, plan, up_batch, _NOC1_UP))
        ttnn.deallocate(rows)
        # One page per (tile row, column block), dealt round-robin to the cores that sum them.
        items, page = self._items_per_core(tokens, plan), self.selected * columns * 1024
        reduction = ttnn.empty(
            [1, 1, items * len(self.cores), page], dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device,
            memory_config=ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                ttnn.ShardSpec(_row_ranges(self.cores), (items, page), ttnn.ShardOrientation.ROW_MAJOR)))
        down = (middle, group_map, meta, reduction)
        for phase in range(phases):
            self._run(("down", tokens, plan, phase), [*down, self.down], lambda: self._build_experts(
                "experts_down.cpp", self.down, down, self._down_cbs(meta_bytes, columns),
                {0: ttnn.bfloat16, 1: self.down.dtype, 2: ttnn.float32, 3: ttnn.float32}, groups, plan,
                _DOWN_BATCH, _NOC1_DOWN * columns, phase))
            self._run(("reduce", tokens, plan, phase), [reduction, out],
                      lambda: self._build_reduce(reduction, out, plan, phase))
        for tensor in (reduction, middle, group_map, meta):
            ttnn.deallocate(tensor)
        return out
