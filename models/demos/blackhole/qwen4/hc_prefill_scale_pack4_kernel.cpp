// SPDX-License-Identifier: Apache-2.0
// 110-core DRAM-streaming fused scale + pack4:
//   hn8[0, 0, r, s*2048 + c] = n0[0, s, r, c] * norm_w[0, s, 0, c]
// Replaces ttnn.multiply(n0, norm_w) + hc_prefill_pack4 (2 ops, 128 MB DRAM) with 1 op (64 MB DRAM).
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace hc_pf_sp4 {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kN0 = 0;   // 8 tiles (double-buffered)
constexpr uint32_t kW = 1;    // 8 tiles (double-buffered)
constexpr uint32_t kOut = 16; // 8 tiles (double-buffered)
}  // namespace hc_pf_sp4

void kernel_main() {
    using namespace hc_pf_sp4;
    const uint32_t begin = get_arg_val<uint32_t>(0);
    const uint32_t end = get_arg_val<uint32_t>(1);
    const uint32_t stream_stride = get_common_arg_val<uint32_t>(2);  // rows_tiles * 64
#if defined(COMPILE_FOR_NCRISC)
    const auto n0_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    const auto w_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(1), kTileBytes);
    for (uint32_t item = begin; item < end; ++item) {
        const uint32_t col = item % kCols;
        cb_reserve_back(kN0, kStreams);
        cb_reserve_back(kW, kStreams);
        const uint32_t n0_dst = get_write_ptr(kN0);
        const uint32_t w_dst = get_write_ptr(kW);
        for (uint32_t s = 0; s < kStreams; ++s) {
            noc_async_read(get_noc_addr(s * stream_stride + item, n0_in), n0_dst + s * kTileBytes, kTileBytes);
            noc_async_read(get_noc_addr(s * kCols + col, w_in), w_dst + s * kTileBytes, kTileBytes);
        }
        noc_async_read_barrier();
        cb_push_back(kN0, kStreams);
        cb_push_back(kW, kStreams);
    }
#elif defined(COMPILE_FOR_BRISC)
    const auto out = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    for (uint32_t item = begin; item < end; ++item) {
        const uint32_t tile_row = item / kCols;
        const uint32_t col = item % kCols;
        const uint32_t row_base = tile_row * (kStreams * kCols) + col;
        cb_wait_front(kOut, kStreams);
        const uint32_t src = get_read_ptr(kOut);
        for (uint32_t s = 0; s < kStreams; ++s) {
            noc_async_write(src + s * kTileBytes, get_noc_addr(row_base + s * kCols, out), kTileBytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(kOut, kStreams);
    }
    noc_async_write_barrier();
#elif defined(COMPILE_FOR_TRISC)
    init_bcast<EltwiseBinaryType::ELWMUL, BroadcastType::ROW>(kN0, kW, kOut);
    for (uint32_t item = begin; item < end; ++item) {
        cb_wait_front(kN0, kStreams);
        cb_wait_front(kW, kStreams);
        cb_reserve_back(kOut, kStreams);
        tile_regs_acquire();
        mul_bcast_rows_init_short(kN0, kW);
        for (uint32_t s = 0; s < kStreams; ++s) {
            mul_tiles_bcast_rows(kN0, kW, s, s, s);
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
    }
#endif
}
