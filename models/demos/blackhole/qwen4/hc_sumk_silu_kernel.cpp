// SPDX-License-Identifier: Apache-2.0
// 9-core L1 Split-K reduction + fused SiLU for Qwen4 Hyper-Connections (1 <= M <= 32):
//   Cores 0..7: low_act[0, 0, :, col] = silu(sum_{b=0..K-1} di_k[0, b, :, col])
//   Core  8:    inj_raw[0, 0, :, 0]   =      sum_{b=0..K-1} di_k[0, b, :, 8]
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace hc_sumk {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kNumCols = 9;
constexpr uint32_t kSplitK = HC_SPLIT_K;  // 32 or 64
constexpr uint32_t kChunk = 4;
constexpr uint32_t kIn = 0;
constexpr uint32_t kOut = 16;
}  // namespace hc_sumk

void kernel_main() {
    using namespace hc_sumk;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const auto input = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_IN_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    for (uint32_t b = 0; b < kSplitK; b += kChunk) {
        cb_reserve_back(kIn, kChunk);
        const uint32_t dst = get_write_ptr(kIn);
        for (uint32_t i = 0; i < kChunk; ++i) {
            noc_async_read(get_noc_addr((b + i) * kNumCols + col, input), dst + i * kTileBytes, kTileBytes);
        }
        noc_async_read_barrier();
        cb_push_back(kIn, kChunk);
    }
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t low_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t inj_addr = get_common_arg_val<uint32_t>(1);
    const bool is_inj = (col == 8);
    const auto output = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<false>(), is_inj ? inj_addr : low_addr, kTileBytes);
    cb_wait_front(kOut, 1);
    noc_async_write(get_read_ptr(kOut), get_noc_addr(is_inj ? 0u : col, output), kTileBytes);
    noc_async_write_barrier();
    cb_pop_front(kOut, 1);
#elif defined(COMPILE_FOR_TRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    unary_op_init_common(kIn, kOut);
    copy_tile_to_dst_init_short(kIn);
    add_binary_tile_init();

    tile_regs_acquire();
    for (uint32_t b = 0; b < kSplitK; b += kChunk) {
        cb_wait_front(kIn, kChunk);
        if (b == 0) {
            copy_tile(kIn, 0, 0);
            for (uint32_t i = 1; i < kChunk; ++i) {
                copy_tile(kIn, i, 1);
                add_binary_tile(0, 1, 0);
            }
        } else {
            for (uint32_t i = 0; i < kChunk; ++i) {
                copy_tile(kIn, i, 1);
                add_binary_tile(0, 1, 0);
            }
        }
        cb_pop_front(kIn, kChunk);
    }
    if (col < 8) {
        silu_tile_init();
        silu_tile(0);
    } else {
        sigmoid_tile_init();
        sigmoid_tile(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x40000000u);  // 2.0f -> pre-activated 2*sigmoid(inj_raw)!
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(kOut, 1);
    pack_tile(0, kOut);
    tile_regs_release();
    cb_push_back(kOut, 1);
#endif
}
