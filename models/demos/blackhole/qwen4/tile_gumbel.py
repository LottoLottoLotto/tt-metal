# SPDX-License-Identifier: Apache-2.0
"""On-device exact integer Q12.20 / Q8.24 Gumbel-max sampler (Stage 2).

Bit-identical to Stage 1 host `sampled_mtp.py` (`gumbel_exact_spec.h`).
Metal-traceable `ttnn.generic_op` kernels:
  - `TileGumbelSampler`: 220-worker scan of DRAM BF16 TILE logits + `[7760, 32]` uint16 `pen_table`,
    Core 0 exact merge + top_k / temp / min_p / top_p / gumbel_q24 argmax.
  - `PenTableUpdate`: 1-core BRISC in-place update of `pen_table[t0]` (and `pen_table[t1]` if accepted)
    inside the Mega-Trace between verify and draft.
"""
from __future__ import annotations

import math
import os
import torch
import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (
    PerCoreRuntimeArgsDescriptor,
    UnifiedKernelDescriptor,
)

from .sampled_mtp import SamplingSpec, f32_to_q20

_GUMBEL_KERNEL = "models/demos/blackhole/qwen4/tile_gumbel_kernel.cpp"
_PEN_UPD_KERNEL = "models/demos/blackhole/qwen4/pen_table_update_kernel.cpp"

PEN_TABLE_ROWS = 7760   # 7760 * 32 = 248,320 vocab
PEN_TABLE_COLS = 32
MAX_ONDEVICE_TOP_K = 60  # k_keep=64 preserves >=4 ties at the top_k boundary


def ondevice_gumbel_enabled() -> bool:
    """Switch between Stage 2 on-device BRISC execution (=1) and Stage 1 host execution (=0)."""
    return os.environ.get("QWEN4_ONDEVICE_GUMBEL", "1") == "1"


def can_run_ondevice_gumbel(spec: SamplingSpec) -> bool:
    """True when `spec` is supported bit-identically by TileGumbelSampler (k_keep=64)."""
    if not ondevice_gumbel_enabled():
        return False
    if spec.greedy:
        return True
    # Require top_k in [1, 60] so global top-64 is guaranteed to contain all top_k + boundary ties.
    return 0 < int(spec.top_k) <= MAX_ONDEVICE_TOP_K


def pack_gumbel_params(
    spec: SamplingSpec,
    pos0: int,
    *,
    use_pos_dev: bool = False,
    draft_tok: int = 0xFFFFFFFF,
) -> torch.Tensor:
    """Pack SamplingSpec + step scalars into a [1, 16] uint32 tensor (64 B)."""
    seed = int(spec.seed) & 0xFFFFFFFFFFFFFFFF
    seed_lo = seed & 0xFFFFFFFF
    seed_hi = (seed >> 32) & 0xFFFFFFFF
    is_greedy = bool(spec.greedy)
    inv_t_q16 = 0 if is_greedy else int(round((1.0 / float(spec.temperature)) * (1 << 16)))
    top_k = int(spec.top_k) if int(spec.top_k) > 0 else 64
    top_p_q24 = int(round(float(spec.top_p) * (1 << 24)))
    min_p_q24 = int(round(float(spec.min_p) * (1 << 24))) if spec.min_p > 0.0 else 0

    use_pen = bool(spec.has_penalties)
    use_rep = spec.repetition_penalty != 1.0
    pres_q20 = f32_to_q20(spec.presence_penalty) if spec.presence_penalty != 0.0 else 0
    freq_q20 = f32_to_q20(spec.frequency_penalty) if spec.frequency_penalty != 0.0 else 0
    rep_q20 = f32_to_q20(spec.repetition_penalty) if use_rep else (1 << 20)
    inv_rep_q20 = f32_to_q20(1.0 / spec.repetition_penalty) if use_rep else (1 << 20)

    flags = (
        (1 if use_pen else 0)
        | (2 if use_rep else 0)
        | (4 if use_pos_dev else 0)
        | (8 if is_greedy else 0)
    )

    arr = [
        seed_lo,
        seed_hi,
        int(pos0) & 0xFFFFFFFF,
        inv_t_q16 & 0xFFFFFFFF,
        top_k & 0xFFFFFFFF,
        top_p_q24 & 0xFFFFFFFF,
        min_p_q24 & 0xFFFFFFFF,
        pres_q20 & 0xFFFFFFFF,
        freq_q20 & 0xFFFFFFFF,
        rep_q20 & 0xFFFFFFFF,
        inv_rep_q20 & 0xFFFFFFFF,
        flags & 0xFFFFFFFF,
        int(draft_tok) & 0xFFFFFFFF,
        0,
        0,
        0,
    ]
    # torch uint32 not always supported in from_torch on older torch -> use int32 view
    i32 = [x - 0x100000000 if x >= 0x80000000 else x for x in arr]
    return torch.tensor([i32], dtype=torch.int32)


def build_pen_table_host(
    prompt_set: set[int] | None,
    output_counts: dict[int, int] | None,
) -> torch.Tensor:
    """Build [7760, 32] uint16 penalty table (bit15=in_prompt, bits0..14=output_count)."""
    tbl = torch.zeros((PEN_TABLE_ROWS * PEN_TABLE_COLS,), dtype=torch.int32)
    if prompt_set:
        for tid in prompt_set:
            if 0 <= tid < PEN_TABLE_ROWS * PEN_TABLE_COLS:
                tbl[tid] |= 0x8000
    if output_counts:
        for tid, cnt in output_counts.items():
            if 0 <= tid < PEN_TABLE_ROWS * PEN_TABLE_COLS and cnt > 0:
                c = min(int(cnt), 0x7FFF)
                tbl[tid] = (tbl[tid] & 0x8000) | c
    return tbl.to(torch.uint16).view(PEN_TABLE_ROWS, PEN_TABLE_COLS)


class TileGumbelSampler:
    def __init__(self, k_keep: int = 64):
        assert 1 <= k_keep <= 64
        self.k_keep = int(k_keep)
        self._cache: dict[tuple, ttnn.ProgramDescriptor] = {}

    def _make_program(self, logits, params, pos_dev, pen_table, out, rows, tiles, vocab_limit):
        device = logits.device()
        grid = device.compute_with_storage_grid_size()
        cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
        workers = 2 * len(cores)
        if tiles < workers:
            raise ValueError("TileGumbelSampler needs at least one tile per worker")
        core_set = ttnn.CoreRangeSet({ttnn.CoreRange(cores[0], cores[-1])})
        gather = device.worker_core_from_logical_core(cores[0])
        named = [
            ("rows", rows),
            ("tiles", tiles),
            ("vocab_limit", vocab_limit),
            ("workers", workers),
            ("gather_x", gather.x),
            ("gather_y", gather.y),
            ("k_keep", self.k_keep),
        ]
        common = [
            int(logits.buffer_address()),
            int(params.buffer_address()),
            int(pos_dev.buffer_address()),
            int(pen_table.buffer_address()),
            int(out.buffer_address()),
        ]
        per_core = [(c, [i]) for i, c in enumerate(cores)]
        kernel = UnifiedKernelDescriptor(
            kernel_source=_GUMBEL_KERNEL,
            core_ranges=core_set,
            brisc_named_compile_time_args=named,
            ncrisc_named_compile_time_args=named,
            brisc_common_runtime_args=common,
            ncrisc_common_runtime_args=common,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                brisc_args=per_core, ncrisc_args=per_core
            ),
        )
        max_n_tiles = max(1, math.ceil(tiles / workers))
        slot_bytes = rows * self.k_keep * 8
        span = max(max_n_tiles * 192 + 128, slot_bytes + 128)
        span = ((span + 63) // 64) * 64
        gather_size = workers * slot_bytes
        cbs = [
            ttnn.CBDescriptor(
                total_size=size,
                core_ranges=core_set,
                format_descriptors=[ttnn.CBFormatDescriptor(cb, ttnn.uint32, size)],
            )
            for cb, size in ((0, span), (1, span), (2, gather_size))
        ]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=core_set, initial_value=0)]
        return ttnn.ProgramDescriptor(
            kernels=kernel.get_kernel_descriptors().kernels, cbs=cbs, semaphores=sems
        )

    def __call__(
        self,
        logits: ttnn.Tensor,
        params: ttnn.Tensor,
        pos_dev: ttnn.Tensor,
        pen_table: ttnn.Tensor,
        *,
        vocab_limit: int | None = None,
    ) -> ttnn.Tensor:
        shape = list(logits.shape)
        rows = math.prod(shape[:-1])
        width = shape[-1]
        vlim = int(vocab_limit) if vocab_limit is not None else int(width)
        if (
            logits.dtype != ttnn.bfloat16
            or logits.layout != ttnn.TILE_LAYOUT
            or not 1 <= rows <= 2
            or width % 32
            or int(logits.padded_shape[-2]) != 32
            or math.prod(list(logits.padded_shape)[:-2]) != 1
            or logits.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            raise ValueError("TileGumbelSampler needs interleaved DRAM BF16 TILE logits with 1-2 rows")
        out = ttnn.empty(
            shape[:-1],
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=logits.device(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        sig = (
            int(logits.buffer_address()),
            int(params.buffer_address()),
            int(pos_dev.buffer_address()),
            int(pen_table.buffer_address()),
            int(out.buffer_address()),
            tuple(shape),
            vlim,
        )
        prog = self._cache.get(sig)
        if prog is None:
            prog = self._make_program(
                logits, params, pos_dev, pen_table, out, rows, width // 32, vlim
            )
            self._cache[sig] = prog
        ttnn.generic_op([logits, params, pos_dev, pen_table, out], prog)
        return out


class PenTableUpdate:
    def __init__(self):
        self._cache: dict[tuple, ttnn.ProgramDescriptor] = {}

    def _make_program(self, pen_table, targets_i32, accepted_i32, params):
        core = ttnn.CoreCoord(0, 0)
        core_set = ttnn.CoreRangeSet({ttnn.CoreRange(core, core)})
        common = [
            int(pen_table.buffer_address()),
            int(targets_i32.buffer_address()),
            int(accepted_i32.buffer_address()),
            int(params.buffer_address()),
        ]
        kernel = UnifiedKernelDescriptor(
            kernel_source=_PEN_UPD_KERNEL,
            core_ranges=core_set,
            brisc_common_runtime_args=common,
        )
        cbs = [
            ttnn.CBDescriptor(
                total_size=512,
                core_ranges=core_set,
                format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, 512)],
            )
        ]
        return ttnn.ProgramDescriptor(
            kernels=kernel.get_kernel_descriptors().kernels, cbs=cbs, semaphores=[]
        )

    def __call__(
        self,
        pen_table: ttnn.Tensor,
        targets_i32: ttnn.Tensor,
        accepted_i32: ttnn.Tensor,
        params: ttnn.Tensor,
    ) -> None:
        sig = (
            int(pen_table.buffer_address()),
            int(targets_i32.buffer_address()),
            int(accepted_i32.buffer_address()),
            int(params.buffer_address()),
        )
        prog = self._cache.get(sig)
        if prog is None:
            prog = self._make_program(pen_table, targets_i32, accepted_i32, params)
            self._cache[sig] = prog
        ttnn.generic_op([pen_table, targets_i32, accepted_i32, params], prog)
