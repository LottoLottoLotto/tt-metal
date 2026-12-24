// SPDX-FileCopyrightText: © 2026 Olof Johansson <olof@lixom.net>
// SPDX-License-Identifier: Apache-2.0
// Changed from olofj/tt-metal dcc2c0c43584 (hc_start.cpp): one page per core on an 8x8 rectangle without per-core args, a
// source of one stream (the embedding, copied to all four) or of four, L1 or DRAM.
//
// bf16 TILE [1, streams, rows, 2048] -> the stream buffer X: page n holds columns 32 n .. 32 n + 31 of streams 0..3 as fp32,
// for each stream two faces of TR rows x 16, decode row r in tile row r, the other rows zero. Exact: bf16 << 16.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t STREAMS = get_named_compile_time_arg_val("streams");
constexpr uint32_t TR = ROWS == 1 ? 1 : 8;
constexpr uint32_t BLK = 2 * TR * 64;  // one stream's part of a page

void kernel_main() {
    const uint32_t n = get_absolute_logical_y() * 8 + get_absolute_logical_x();
    const auto src = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<get_named_compile_time_arg_val("dram") != 0>(),
        get_common_arg_val<uint32_t>(0), 2048);
    const auto dst = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(1),
        get_named_compile_time_arg_val("x_page"));
    const uint32_t in = get_write_ptr(0), out = in + STREAMS * 1024;
    for (uint32_t s = 0; s < STREAMS; ++s) {  // faces 0 and 1 of the tile
        noc_async_read(get_noc_addr(s * 64 + n, src), in + s * 1024, 1024);
    }
    volatile uint32_t* o = reinterpret_cast<volatile uint32_t*>(out);
    for (uint32_t i = 0; i < 4 * BLK / 4; ++i) {
        o[i] = 0;
    }
    noc_async_read_barrier();
    for (uint32_t s = 0; s < 4; ++s) {
        const volatile uint32_t* e = reinterpret_cast<volatile uint32_t*>(in + (STREAMS == 1 ? 0 : s) * 1024);
        for (uint32_t f = 0; f < 2; ++f) {
            for (uint32_t r = 0; r < ROWS; ++r) {
                volatile uint32_t* d = o + (s * 2 * TR + f * TR + r) * 16;
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t w = e[f * 128 + r * 8 + k];
                    d[2 * k] = w << 16;
                    d[2 * k + 1] = w & 0xffff0000u;
                }
            }
        }
    }
    noc_async_write(out, get_noc_addr(n, dst), 4 * BLK);
    noc_async_write_barrier();
}
