// SPDX-License-Identifier: Apache-2.0
// Fused 64-core L1 Hyper-Connection norm-weight scale + split-K pack (1 <= M <= 16):
//   hn_sk32[s*64 + col] = n0[s*64 + col] * broadcast_row0(norm_w[s*64 + col])
// Replaces ttnn.multiply(n0, norm_w) + hc_pack_4to_splitk (2 ops -> 1 op).
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#endif

namespace hc_scale_pack {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kN0 = 0;
constexpr uint32_t kW = 1;
constexpr uint32_t kOut = 16;
}  // namespace hc_scale_pack

void kernel_main() {
    using namespace hc_scale_pack;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_common_arg_val<uint32_t>(2);
    const auto n0_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_N0_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    const auto w_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(1), kTileBytes);

    cb_reserve_back(kN0, kStreams);
    cb_reserve_back(kW, kStreams);
    const uint32_t n0_dst = get_write_ptr(kN0);
    const uint32_t w_dst = get_write_ptr(kW);

    for (uint32_t s = 0; s < kStreams; ++s) {
        const uint32_t tid = s * kCols + col;
        noc_async_read(get_noc_addr(tid, n0_in), n0_dst + s * kTileBytes, kTileBytes);
        noc_async_read(get_noc_addr(tid, w_in), w_dst + s * kTileBytes, kTileBytes);
    }
    noc_async_read_barrier();

    // Broadcast row 0 of norm_w tile into rows 1..num_rows-1 (Face 0: cols 0..15, Face 1: cols 16..31)
    if (num_rows > 1) {
        for (uint32_t s = 0; s < kStreams; ++s) {
            uint16_t* wp = reinterpret_cast<uint16_t*>(w_dst + s * kTileBytes);
            for (uint32_t r = 1; r < num_rows; ++r) {
                uint32_t f0 = r * 16u;
                uint32_t f1 = 256u + r * 16u;
                for (uint32_t k = 0; k < 16u; ++k) {
                    wp[f0 + k] = wp[k];
                    wp[f1 + k] = wp[256u + k];
                }
            }
        }
    }

    cb_push_back(kN0, kStreams);
    cb_push_back(kW, kStreams);
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const auto output = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    cb_wait_front(kOut, kStreams);
    const uint32_t src = get_read_ptr(kOut);
    for (uint32_t s = 0; s < kStreams; ++s) {
        noc_async_write(src + s * kTileBytes, get_noc_addr(s * kCols + col, output), kTileBytes);
    }
    noc_async_write_barrier();
    cb_pop_front(kOut, kStreams);
#elif defined(COMPILE_FOR_TRISC)
    binary_op_init_common(kN0, kW, kOut);
    mul_tiles_init(kN0, kW);
    cb_wait_front(kN0, kStreams);
    cb_wait_front(kW, kStreams);
    cb_reserve_back(kOut, kStreams);
    tile_regs_acquire();
    for (uint32_t s = 0; s < kStreams; ++s) {
        mul_tiles(kN0, kW, s, s, s);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t s = 0; s < kStreams; ++s) {
        pack_tile(s, kOut);
    }
    tile_regs_release();
    cb_push_back(kOut, kStreams);
    cb_pop_front(kN0, kStreams);
    cb_pop_front(kW, kStreams);
#endif
}
