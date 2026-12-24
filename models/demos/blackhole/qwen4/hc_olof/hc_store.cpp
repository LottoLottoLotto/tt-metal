// SPDX-License-Identifier: Apache-2.0
// The stream buffer X of the fused hyper-connections (hc_load.cpp has its layout) -> bf16 TILE [1, 4, rows, 2048] in L1:
// rounded to nearest, ties to even, padding rows zero. For the ops that want tiles: PLE and the draft head's input.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t ROWS = get_named_compile_time_arg_val("rows");
constexpr uint32_t TR = ROWS == 1 ? 1 : 8;
constexpr uint32_t BLK = 2 * TR * 64;

FORCE_INLINE uint32_t bf16(uint32_t v) { return (v + 0x7fffu + ((v >> 16) & 1u)) >> 16; }

void kernel_main() {
    const uint32_t n = get_absolute_logical_y() * 8 + get_absolute_logical_x();
    const auto src = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(0),
        get_named_compile_time_arg_val("x_page"));
    const auto dst = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(1), 2048);
    const uint32_t in = get_write_ptr(0), out = in + 4 * BLK;
    noc_async_read(get_noc_addr(n, src), in, 4 * BLK);
    volatile uint32_t* o = reinterpret_cast<volatile uint32_t*>(out);
    for (uint32_t i = 0; i < 4 * 512; ++i) {
        o[i] = 0;
    }
    noc_async_read_barrier();
    const volatile uint32_t* x = reinterpret_cast<volatile uint32_t*>(in);
    for (uint32_t s = 0; s < 4; ++s) {
        for (uint32_t f = 0; f < 2; ++f) {
            for (uint32_t r = 0; r < ROWS; ++r) {
                const volatile uint32_t* v = x + (s * 2 * TR + f * TR + r) * 16;
                volatile uint32_t* d = o + s * 512 + f * 128 + r * 8;
                for (uint32_t k = 0; k < 8; ++k) {
                    d[k] = bf16(v[2 * k + 1]) << 16 | bf16(v[2 * k]);
                }
            }
        }
        noc_async_write(out + s * 2048, get_noc_addr(s * 64 + n, dst), 2048);
    }
    noc_async_write_barrier();
}
