// SPDX-License-Identifier: Apache-2.0
// 64-core pure-DMA M=2 speculative row & scalar selector (replaces 10 TTNN glue ops in Mega-Trace):
//   sel_hyper[0, s, 0, c] = hx[0, s, accepted, c]   (all 64 cores, streams 0..3)
//   next_tok_u32[0, 0]    = targets_i32[0, accepted] (core 0)
//   mtp_pos_u32[0, 0]     = pos2_i32[0, 0] + accepted (core 0)
//   mtp_pos_1d[0]         = pos2_i32[0, 0] + accepted (core 0)
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#endif

namespace v2_select_row {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kBufN = 0;  // 2 tiles for NCRISC (streams 0,1)
constexpr uint32_t kBufB = 1;  // 2 tiles for BRISC (streams 2,3)
constexpr uint32_t kScrN = 2;  // 1 tile scratch for scalars (NCRISC)
constexpr uint32_t kScrB = 3;  // 1 tile scratch for flag (BRISC)
}  // namespace v2_select_row

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
static inline void copy_selected_streams(uint32_t col, uint32_t s_base, uint32_t buf_cb, uint32_t scr_cb, bool do_scalars) {
    using namespace v2_select_row;
    // Common args: [hx(0), accepted(1), targets_i32(2), pos2_i32(3), sel_hyper(4), next_tok_u32(5), mtp_pos_u32(6), mtp_pos_1d(7)]
    const uint32_t scr = get_write_ptr(scr_cb);
    const auto acc_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<V2_ACC_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(1), 4);
    noc_async_read(get_noc_addr(0, acc_acc), scr, 4);
    if (do_scalars) {
        const auto tgt_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<V2_TGT_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(2), 8);
        const auto pos_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<V2_POS_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(3), 8);
        noc_async_read(get_noc_addr(0, tgt_acc), scr + 64, 8);
        noc_async_read(get_noc_addr(0, pos_acc), scr + 128, 8);
    }
    noc_async_read_barrier();

    const uint32_t accepted = (*reinterpret_cast<volatile uint32_t*>(scr) != 0) ? 1u : 0u;

    if (do_scalars) {
        const volatile uint32_t* tgts = reinterpret_cast<const volatile uint32_t*>(scr + 64);
        const volatile uint32_t* pos2 = reinterpret_cast<const volatile uint32_t*>(scr + 128);
        volatile uint32_t* out_nt = reinterpret_cast<volatile uint32_t*>(scr + 192);
        volatile uint32_t* out_pos = reinterpret_cast<volatile uint32_t*>(scr + 256);
        out_nt[0] = tgts[accepted];
        out_pos[0] = pos2[0] + accepted;

        const auto nt_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<V2_OUT_S_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(5), 4);
        const auto pu_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<V2_OUT_S_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(6), 4);
        const auto p1_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<V2_OUT_S_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(7), 4);
        noc_async_write(scr + 192, get_noc_addr(0, nt_acc), 4);
        noc_async_write(scr + 256, get_noc_addr(0, pu_acc), 4);
        noc_async_write(scr + 256, get_noc_addr(0, p1_acc), 4);
    }

    const auto hx_in = TensorAccessor(tensor_accessor::make_interleaved_dspec<V2_HX_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    const auto out_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(4), kTileBytes);
    const uint32_t buf = get_write_ptr(buf_cb);

    noc_async_read(get_noc_addr(s_base * kCols + col, hx_in), buf, kTileBytes);
    noc_async_read(get_noc_addr((s_base + 1u) * kCols + col, hx_in), buf + kTileBytes, kTileBytes);
    noc_async_read_barrier();

    if (accepted) {
        // Move row 1 into row 0 (Face 0: offsets 16..31 -> 0..15; Face 1: offsets 272..287 -> 256..271)
        for (uint32_t i = 0; i < 2; ++i) {
            uint16_t* p = reinterpret_cast<uint16_t*>(buf + i * kTileBytes);
            for (uint32_t k = 0; k < 16u; ++k) {
                p[k] = p[16u + k];
                p[256u + k] = p[272u + k];
            }
        }
    }

    noc_async_write(buf, get_noc_addr(s_base * kCols + col, out_acc), kTileBytes);
    noc_async_write(buf + kTileBytes, get_noc_addr((s_base + 1u) * kCols + col, out_acc), kTileBytes);
    noc_async_write_barrier();
}
#endif

void kernel_main() {
    using namespace v2_select_row;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    copy_selected_streams(col, 0u, kBufN, kScrN, col == 0u);
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    copy_selected_streams(col, 2u, kBufB, kScrB, false);
#elif defined(COMPILE_FOR_TRISC)
    // Pure DMA kernel
#endif
}
