# SPDX-License-Identifier: Apache-2.0
"""Token rows at a prompt-dependent position, without a program per position.

``ttnn.slice`` compiles its start row into the program. After prefill that row is the prompt length, so every new
length built a program while serving, also with decode traces live.
"""
from __future__ import annotations

from pathlib import Path

import ttnn

_KERNEL = str(Path(__file__).resolve().parent / "row_window_kernel.cpp")
_WORKERS = 64


def row_window(x: ttnn.Tensor, first: int, rows: int, memory_config: ttnn.MemoryConfig | None = None,
               out: ttnn.Tensor | None = None) -> ttnn.Tensor:
    """``x[:, :, first:first + rows]`` for interleaved BF16 ``x`` [1, S, T, W], bit-exact, same layout as ``x``.
    Row-major takes any window; tiles take one row, whose tile padding is zero. Writes to ``out`` if given, else to a
    new tensor in ``memory_config``."""
    _, streams, tokens, width = (int(v) for v in x.shape)
    tiled = x.layout == ttnn.TILE_LAYOUT
    interleaved = ttnn.TensorMemoryLayout.INTERLEAVED
    if out is not None:
        memory_config = out.memory_config()
        if tuple(out.shape) != (1, streams, rows, width) or out.dtype != x.dtype or out.layout != x.layout:
            raise ValueError(f"out must be {(1, streams, rows, width)} with the dtype and layout of x")
    if (x.dtype != ttnn.bfloat16 or width % 32 or x.memory_config().memory_layout != interleaved
            or memory_config.memory_layout != interleaved or (tiled and rows != 1)):
        raise ValueError("row_window needs interleaved BF16 [1, S, T, W] with whole tiles of width, and one row if tiled")
    if first < 0 or rows < 1 or first + rows > tokens:
        raise ValueError(f"rows [{first}, {first + rows}) lie outside the {tokens} rows of x")
    device = x.device()
    if out is None:
        out = ttnn.empty([1, streams, rows, width], dtype=x.dtype, layout=x.layout, device=device, memory_config=memory_config)
    page_bytes = 2048 if tiled else 2 * width
    out_stride = width // 32 if tiled else rows
    in_stride = (tokens + 31) // 32 * out_stride if tiled else tokens
    grid = device.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(min(_WORKERS, streams * out_stride, grid.x * grid.y))]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    args = [int(tiled), page_bytes, out_stride, streams * out_stride]
    for tensor in (x, out):
        args.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    addresses = [x.buffer_address(), out.buffer_address()]
    kernel = ttnn.KernelDescriptor(
        kernel_source=_KERNEL, core_ranges=core_set, compile_time_args=args,
        runtime_args=[(c, [*addresses, first, in_stride, i, len(cores)]) for i, c in enumerate(cores)],
        config=ttnn.ReaderConfigDescriptor())
    scratch = ttnn.CBDescriptor(
        total_size=2 * page_bytes, core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.bfloat16, page_bytes)])
    ttnn.generic_op([x, out], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[scratch], semaphores=[]))
    return out
