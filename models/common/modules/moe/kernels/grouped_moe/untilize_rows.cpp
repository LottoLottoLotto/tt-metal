// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// BF16 tiles [T, width] -> one row-major page per token, on the cores the routing leaves free.
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#else
#include "api/dataflow/dataflow_api.h"
#endif

void kernel_main() {
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t width = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t tile_rows = (tokens + 31) / 32;
    constexpr uint32_t cb_tiles = 0, cb_rows = 1;
    const uint32_t worker = get_arg_val<uint32_t>(2), workers = get_arg_val<uint32_t>(3);
#if defined(COMPILE_FOR_NCRISC)
    constexpr auto x_args = TensorAccessorArgs<0>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), 2048);
    for (uint32_t t = worker; t < tile_rows; t += workers) {
        cb_reserve_back(cb_tiles, width);
        const uint32_t dst = get_write_ptr(cb_tiles);
        for (uint32_t c = 0; c < width; ++c) noc_async_read(get_noc_addr(t * width + c, x), dst + c * 2048, 2048);
        noc_async_read_barrier();
        cb_push_back(cb_tiles, width);
    }
#elif defined(COMPILE_FOR_BRISC)
    constexpr uint32_t row_bytes = width * 64;
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto rows_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto rows = TensorAccessor(rows_args, get_arg_val<uint32_t>(1), row_bytes);
    for (uint32_t t = worker; t < tile_rows; t += workers) {
        const uint32_t valid = tokens - t * 32 < 32 ? tokens - t * 32 : 32;
        cb_wait_front(cb_rows, width);
        const uint32_t src = get_read_ptr(cb_rows);
        for (uint32_t r = 0; r < valid; ++r) noc_async_write(src + r * row_bytes, get_noc_addr(t * 32 + r, rows), row_bytes);
        noc_async_writes_flushed();
        cb_pop_front(cb_rows, width);
    }
    noc_async_write_barrier();
#elif defined(COMPILE_FOR_TRISC)
    compute_kernel_hw_startup(cb_tiles, cb_rows);
    const uint32_t mine = worker < tile_rows ? (tile_rows - worker + workers - 1) / workers : 0;
    if (mine) compute_kernel_lib::untilize<width, cb_tiles, cb_rows>(mine);
#endif
}
