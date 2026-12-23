// SPDX-License-Identifier: Apache-2.0
// GDN prefill scalars from the raw [a | b] projection [1, T, 64] BF16 (tile column 0 = a, 1 = b), token-major:
//   DECAY=1 (32-bit DEST): g = A_neg * softplus(a + dt_bias), FLOAT32 [1, T, 32]
//   DECAY=0 (16-bit DEST): beta = sigmoid(b), BF16 [1, T, 32]
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/tile_move_copy.h"
#endif

void kernel_main() {
    constexpr uint32_t kIn = 0, kBias = 1, kScale = 2, kOut = 16;
    constexpr uint32_t kTile = 2048;
    const uint32_t begin = get_arg_val<uint32_t>(0);
    const uint32_t end = get_arg_val<uint32_t>(1);
#if defined(COMPILE_FOR_NCRISC)
    const auto dram = tensor_accessor::make_interleaved_dspec<true>();
    const auto input = TensorAccessor(dram, get_common_arg_val<uint32_t>(0), kTile);
#if DECAY
    // [32] constants: row 0 of one tile, repeated over the 32 rows.
    for (uint32_t c = 0; c < 2; ++c) {
        const auto source = TensorAccessor(dram, get_common_arg_val<uint32_t>(1 + c), kTile);
        cb_reserve_back(kBias + c, 1);
        const uint32_t address = get_write_ptr(kBias + c);
        noc_async_read(source.get_noc_addr(0), address, kTile);
        noc_async_read_barrier();
        auto p = reinterpret_cast<volatile uint32_t*>(address);
        for (uint32_t half = 0; half < 2; ++half)
            for (uint32_t row = 1; row < 32; ++row)
                for (uint32_t word = 0; word < 8; ++word)
                    p[(row / 16) * 256 + half * 128 + (row % 16) * 8 + word] = p[half * 128 + word];
        cb_push_back(kBias + c, 1);
    }
#endif
    for (uint32_t row = begin; row < end; ++row) {
        cb_reserve_back(kIn, 1);
        noc_async_read(input.get_noc_addr(row * 2 + (DECAY ? 0 : 1)), get_write_ptr(kIn), kTile);
        noc_async_read_barrier();
        cb_push_back(kIn, 1);
    }
#elif defined(COMPILE_FOR_BRISC)
    constexpr uint32_t bytes = DECAY ? 2 * kTile : kTile;
    const auto output = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), bytes);
    for (uint32_t row = begin; row < end; ++row) {
        cb_wait_front(kOut, 1);
        noc_async_write(get_read_ptr(kOut), output.get_noc_addr(row), bytes);
        noc_async_writes_flushed();
        cb_pop_front(kOut, 1);
    }
    noc_async_write_barrier();
#elif defined(COMPILE_FOR_TRISC)
    unary_op_init_common(kIn, kOut);
#if DECAY
    cb_wait_front(kBias, 1);
    cb_wait_front(kScale, 1);
#endif
    for (uint32_t row = begin; row < end; ++row) {
        cb_wait_front(kIn, 1);
        cb_reserve_back(kOut, 1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(kIn);
        copy_tile(kIn, 0, 0);
#if DECAY
        copy_tile(kBias, 0, 1);
        copy_tile(kScale, 0, 2);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        softplus_tile_init();
        softplus_tile(0, 0x3f800000u, 0x3f800000u, 0x41a00000u);  // beta 1, threshold 20
        mul_binary_tile_init();
        mul_binary_tile(2, 0, 0);
#else
        sigmoid_tile_init();
        sigmoid_tile(0);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, kOut);
        tile_regs_release();
        cb_push_back(kOut, 1);
        cb_pop_front(kIn, 1);
    }
#endif
}
