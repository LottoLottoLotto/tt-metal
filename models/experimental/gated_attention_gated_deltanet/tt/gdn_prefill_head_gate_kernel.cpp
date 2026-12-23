// SPDX-License-Identifier: Apache-2.0
// 110-core DRAM-streaming tile-direct GDN prefill head-to-token permute + sigmoid/silu gate:
//   normalized: [1, 32, T, 128] BF16 TILE DRAM  (head-major, 4 col tiles/head)
//   gate:       [1,  1, T, 4096] BF16 TILE DRAM (token-major, 128 col tiles)
//   out:        [1,  1, T, 4096] BF16 TILE DRAM = permute(normalized) * act(gate)
// Replaces to_layout(ROW_MAJOR) + permute + to_layout(TILE) + act(gate) + clip + mul + clip
// (7 ops, 224 MB DRAM/layer = 6.72 GB) with 1 op (48 MB DRAM/layer = 1.44 GB).
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace gdn_pf_hg {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kOTileBytes = GDN_NORM_FP32 ? 4096 : 2048;
constexpr uint32_t kHeadTiles = 4;     // head_v_dim=128 -> 4 tiles
constexpr uint32_t kTotalCols = 128;   // 32 heads * 4 tiles = 128 tiles
constexpr uint32_t kO = 0;
constexpr uint32_t kG = 1;
constexpr uint32_t kOut = 16;
}  // namespace gdn_pf_hg

void kernel_main() {
    using namespace gdn_pf_hg;
    const uint32_t begin = get_arg_val<uint32_t>(0);
    const uint32_t end = get_arg_val<uint32_t>(1);
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t head_stride = get_common_arg_val<uint32_t>(2);  // rows_tiles * 4
    const auto o_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<GDN_IN_DRAM>(), get_common_arg_val<uint32_t>(0), kOTileBytes);
    const auto g_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<GDN_IN_DRAM>(), get_common_arg_val<uint32_t>(1), kTileBytes);
    for (uint32_t item = begin; item < end; ++item) {
        const uint32_t tile_row = item >> 7;      // item / 128
        const uint32_t col_tile = item & 127u;    // item % 128
        const uint32_t h = col_tile >> 2;         // col_tile / 4
        const uint32_t c_h = col_tile & 3u;       // col_tile % 4
        const uint32_t o_tid = h * head_stride + tile_row * kHeadTiles + c_h;
        cb_reserve_back(kO, 1);
        cb_reserve_back(kG, 1);
        noc_async_read(get_noc_addr(o_tid, o_in), get_write_ptr(kO), kOTileBytes);
        noc_async_read(get_noc_addr(item, g_in), get_write_ptr(kG), kTileBytes);
        noc_async_read_barrier();
        cb_push_back(kO, 1);
        cb_push_back(kG, 1);
    }
#elif defined(COMPILE_FOR_BRISC)
    const auto out = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    for (uint32_t item = begin; item < end; ++item) {
        cb_wait_front(kOut, 1);
        noc_async_write(get_read_ptr(kOut), get_noc_addr(item, out), kTileBytes);
        noc_async_writes_flushed();
        cb_pop_front(kOut, 1);
    }
    noc_async_write_barrier();
#elif defined(COMPILE_FOR_TRISC)
    unary_op_init_common(kG, kOut);
    for (uint32_t item = begin; item < end; ++item) {
        cb_wait_front(kO, 1);
        cb_wait_front(kG, 1);
        cb_reserve_back(kOut, 1);
        tile_regs_acquire();
#if GDN_NORM_FP32
        copy_tile_to_dst_init_short_with_dt(kO, kG);
#else
        copy_tile_to_dst_init_short(kG);
#endif
        copy_tile(kG, 0, 0);
#if GDN_GATE_USE_SILU
        silu_tile_init();
        silu_tile(0);
#else
        sigmoid_tile_init();
        sigmoid_tile(0);
#endif
#if GDN_NORM_FP32
        copy_tile_to_dst_init_short_with_dt(kG, kO);
#else
        copy_tile_to_dst_init_short(kO);
#endif
        copy_tile(kO, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, kOut);
        tile_regs_release();
        cb_push_back(kOut, 1);
        cb_pop_front(kO, 1);
        cb_pop_front(kG, 1);
    }
#endif
}
