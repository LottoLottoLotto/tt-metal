// SPDX-License-Identifier: Apache-2.0
// Copies token rows [first, first + rows) of every stream to a small tensor. The row position is a runtime argument,
// so one program serves every prompt length (ttnn.slice builds one per start row). See row_window.py.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr bool tiled = get_compile_time_arg_val(0) != 0;    // tiles, rows == 1; otherwise one page per row
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t out_stride = get_compile_time_arg_val(2);  // output pages per stream
    constexpr uint32_t out_pages = get_compile_time_arg_val(3);
    constexpr auto in_args = TensorAccessorArgs<4>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const auto in = TensorAccessor(in_args, get_arg_val<uint32_t>(0), page_bytes);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(1), page_bytes);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t in_stride = get_arg_val<uint32_t>(3);  // input pages per stream
    const uint32_t worker = get_arg_val<uint32_t>(4), workers = get_arg_val<uint32_t>(5);

    const uint32_t src = get_write_ptr(0), dst = tiled ? src + page_bytes : src;
    auto* from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    auto* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    if constexpr (tiled) {
        for (uint32_t i = 0; i < page_bytes / 4; ++i) to[i] = 0;
    }
    // First input page of the window: a row, or the tile row that holds it.
    const uint32_t skip = tiled ? first / 32 * out_stride : first;
    for (uint32_t page = worker; page < out_pages; page += workers) {
        noc_async_writes_flushed();
        noc_async_read(get_noc_addr(page / out_stride * in_stride + skip + page % out_stride, in), src, page_bytes);
        noc_async_read_barrier();
        if constexpr (tiled) {  // BF16 tile: 8 words per face row
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t at = first % 32 / 16 * 256 + face * 128 + first % 16 * 8;
                for (uint32_t j = 0; j < 8; ++j) to[face * 128 + j] = from[at + j];
            }
        }
        noc_async_write(dst, get_noc_addr(page, out), page_bytes);
    }
    noc_async_write_barrier();
}
