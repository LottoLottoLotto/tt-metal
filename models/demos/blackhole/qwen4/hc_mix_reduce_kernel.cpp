// SPDX-License-Identifier: Apache-2.0
// Fused 64-core L1 Hyper-Connection mix-reduce for 1 <= M <= 32:
//   mixed[0, 0, :, c] = 0.25 * sum_{s=0..3} (w8[0, 0, :, s*64 + c] * hn4[0, s, :, c])
// Replaces 4x slice + concat + multiply + sum(dim=1) + multiply(0.25) with 1 op.
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace hc_mix_reduce {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kW = 0;
constexpr uint32_t kH = 1;
constexpr uint32_t kOut = 16;
constexpr uint32_t kQuarterF32Bits = 0x3e800000u;  // 0.25f
}  // namespace hc_mix_reduce

void kernel_main() {
    using namespace hc_mix_reduce;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const auto w_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_W_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    const auto h_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_H_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(1), kTileBytes);
    cb_reserve_back(kW, kStreams);
    cb_reserve_back(kH, kStreams);
    const uint32_t w_dst = get_write_ptr(kW);
    const uint32_t h_dst = get_write_ptr(kH);
    for (uint32_t s = 0; s < kStreams; ++s) {
        const uint32_t tid = s * kCols + col;
        noc_async_read(get_noc_addr(tid, w_in), w_dst + s * kTileBytes, kTileBytes);
        noc_async_read(get_noc_addr(tid, h_in), h_dst + s * kTileBytes, kTileBytes);
    }
    noc_async_read_barrier();
    cb_push_back(kW, kStreams);
    cb_push_back(kH, kStreams);
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const auto output = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    cb_wait_front(kOut, 1);
    noc_async_write(get_read_ptr(kOut), get_noc_addr(col, output), kTileBytes);
    noc_async_write_barrier();
    cb_pop_front(kOut, 1);
#elif defined(COMPILE_FOR_TRISC)
    binary_op_init_common(kW, kH, kOut);
    mul_tiles_init(kW, kH);
    cb_wait_front(kW, kStreams);
    cb_wait_front(kH, kStreams);
    cb_reserve_back(kOut, 1);
    tile_regs_acquire();
    for (uint32_t s = 0; s < kStreams; ++s) {
        mul_tiles(kW, kH, s, s, s);
    }
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, kQuarterF32Bits);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, kOut);
    tile_regs_release();
    cb_push_back(kOut, 1);
    cb_pop_front(kW, kStreams);
    cb_pop_front(kH, kStreams);
#endif
}
