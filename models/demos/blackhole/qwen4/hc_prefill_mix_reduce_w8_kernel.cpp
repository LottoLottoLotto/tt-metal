// SPDX-License-Identifier: Apache-2.0
// Fused 110-core DRAM-streaming prefill Hyper-Connection mix-reduce from 2D [1, 1, T, 8192] tensors:
//   mixed[0, 0, r, c] = 0.25 * sum_{s=0..3} (w8[0, 0, r, s*2048+c] * hn8[0, 0, r, s*2048+c])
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

namespace hc_pf_mix8 {
constexpr uint32_t kTileBytes = 2048;
#ifndef HC_W_TILE_BYTES
#define HC_W_TILE_BYTES 2048
#endif
#ifndef HC_H_TILE_BYTES
#define HC_H_TILE_BYTES 2048
#endif
constexpr uint32_t kWTileBytes = HC_W_TILE_BYTES;
constexpr uint32_t kHTileBytes = HC_H_TILE_BYTES;
constexpr uint32_t kCols = 64;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kW = 0;
constexpr uint32_t kH = 1;
constexpr uint32_t kOut = 16;
constexpr uint32_t kQuarterF32Bits = 0x3e800000u;  // 0.25f
}  // namespace hc_pf_mix8

void kernel_main() {
    using namespace hc_pf_mix8;
    const uint32_t begin = get_arg_val<uint32_t>(0);
    const uint32_t end = get_arg_val<uint32_t>(1);
#if defined(COMPILE_FOR_NCRISC)
    const auto w_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), kWTileBytes);
    const auto h_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(1), kHTileBytes);
    for (uint32_t item = begin; item < end; ++item) {
        const uint32_t tile_row = item / kCols;
        const uint32_t col = item % kCols;
        const uint32_t row_base = tile_row * (kStreams * kCols) + col;
        cb_reserve_back(kW, kStreams);
        cb_reserve_back(kH, kStreams);
        const uint32_t w_dst = get_write_ptr(kW);
        const uint32_t h_dst = get_write_ptr(kH);
        for (uint32_t s = 0; s < kStreams; ++s) {
            const uint32_t tid = row_base + s * kCols;
            noc_async_read(get_noc_addr(tid, w_in), w_dst + s * kWTileBytes, kWTileBytes);
            noc_async_read(get_noc_addr(tid, h_in), h_dst + s * kHTileBytes, kHTileBytes);
        }
        noc_async_read_barrier();
        cb_push_back(kW, kStreams);
        cb_push_back(kH, kStreams);
    }
#elif defined(COMPILE_FOR_BRISC)
    const auto output = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    for (uint32_t item = begin; item < end; ++item) {
        cb_wait_front(kOut, 1);
        noc_async_write(get_read_ptr(kOut), get_noc_addr(item, output), kTileBytes);
        noc_async_writes_flushed();
        cb_pop_front(kOut, 1);
    }
    noc_async_write_barrier();
#elif defined(COMPILE_FOR_TRISC)
    binary_op_init_common(kW, kH, kOut);
    for (uint32_t item = begin; item < end; ++item) {
        cb_wait_front(kW, kStreams);
        cb_wait_front(kH, kStreams);
        cb_reserve_back(kOut, 1);
        tile_regs_acquire();
        mul_tiles_init(kW, kH);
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
    }
#endif
}
