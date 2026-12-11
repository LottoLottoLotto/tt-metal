// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// Batched 64-core PLE 4-tap Dilated Conv + SiLU + Residual Add (rows B <= 16).
// Bit-identical to ple_conv_add_kernel.cpp on every row r in 0..B-1:
//   c[r] = silu(tap0*r0_b[r] + tap1*r1_b[r] + tap2*r2_b[r] + tap3*gvn[r])
//   out[r] = hidden_states[r] + gated_val[r] + c[r]
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace ple_conv_add_b {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kStreams = 4;

constexpr uint32_t kR0 = 0;
constexpr uint32_t kR1 = 1;
constexpr uint32_t kR2 = 2;
constexpr uint32_t kGvn = 3;
constexpr uint32_t kT0 = 4;
constexpr uint32_t kT1 = 5;
constexpr uint32_t kT2 = 6;
constexpr uint32_t kT3 = 7;
constexpr uint32_t kGv = 8;
constexpr uint32_t kHs = 9;
constexpr uint32_t kOut = 16;
}  // namespace ple_conv_add_b

void kernel_main() {
    using namespace ple_conv_add_b;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    // Common args: [gvn(0), gv(1), hs(2), t0..t3(3..6), r0_b(7), r1_b(8), r2_b(9), batch_rows(10)]
    const auto gvn_in = TensorAccessor(tensor_accessor::make_interleaved_dspec<PLE_GVN_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    const auto gv_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<PLE_GV_IS_DRAM != 0>(),  get_common_arg_val<uint32_t>(1), kTileBytes);
    const auto hs_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<PLE_HS_IS_DRAM != 0>(),  get_common_arg_val<uint32_t>(2), kTileBytes);
    const auto t0_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(3), kTileBytes);
    const auto t1_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(4), kTileBytes);
    const auto t2_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(5), kTileBytes);
    const auto t3_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(6), kTileBytes);
    const auto r0_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<PLE_R_IS_DRAM != 0>(),   get_common_arg_val<uint32_t>(7), kTileBytes);
    const auto r1_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<PLE_R_IS_DRAM != 0>(),   get_common_arg_val<uint32_t>(8), kTileBytes);
    const auto r2_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<PLE_R_IS_DRAM != 0>(),   get_common_arg_val<uint32_t>(9), kTileBytes);
    const uint32_t batch_rows = get_common_arg_val<uint32_t>(10);

    for (uint32_t s = 0; s < kStreams; ++s) {
        const uint32_t tid = s * kCols + col;
        cb_reserve_back(kR0, 1); cb_reserve_back(kR1, 1); cb_reserve_back(kR2, 1);
        cb_reserve_back(kGvn, 1);
        cb_reserve_back(kT0, 1); cb_reserve_back(kT1, 1); cb_reserve_back(kT2, 1); cb_reserve_back(kT3, 1);
        cb_reserve_back(kGv, 1); cb_reserve_back(kHs, 1);

        const uint32_t p_r0  = get_write_ptr(kR0);
        const uint32_t p_r1  = get_write_ptr(kR1);
        const uint32_t p_r2  = get_write_ptr(kR2);
        const uint32_t p_gvn = get_write_ptr(kGvn);
        const uint32_t p_t0  = get_write_ptr(kT0);
        const uint32_t p_t1  = get_write_ptr(kT1);
        const uint32_t p_t2  = get_write_ptr(kT2);
        const uint32_t p_t3  = get_write_ptr(kT3);
        const uint32_t p_gv  = get_write_ptr(kGv);
        const uint32_t p_hs  = get_write_ptr(kHs);

        noc_async_read(get_noc_addr(tid, gvn_in), p_gvn, kTileBytes);
        noc_async_read(get_noc_addr(tid, gv_in),  p_gv,  kTileBytes);
        noc_async_read(get_noc_addr(tid, hs_in),  p_hs,  kTileBytes);
        noc_async_read(get_noc_addr(tid, t0_in),  p_t0,  kTileBytes);
        noc_async_read(get_noc_addr(tid, t1_in),  p_t1,  kTileBytes);
        noc_async_read(get_noc_addr(tid, t2_in),  p_t2,  kTileBytes);
        noc_async_read(get_noc_addr(tid, t3_in),  p_t3,  kTileBytes);
        noc_async_read(get_noc_addr(tid, r0_in),  p_r0,  kTileBytes);
        noc_async_read(get_noc_addr(tid, r1_in),  p_r1,  kTileBytes);
        noc_async_read(get_noc_addr(tid, r2_in),  p_r2,  kTileBytes);
        noc_async_read_barrier();

        // Broadcast row 0 of taps t0..t3 into rows 1..batch_rows-1 (face 0 and face 1, B <= 16).
        const uint32_t t_ptrs[4] = {p_t0, p_t1, p_t2, p_t3};
        for (uint32_t ti = 0; ti < 4; ++ti) {
            volatile uint32_t* tp = reinterpret_cast<volatile uint32_t*>(t_ptrs[ti]);
            for (uint32_t row = 1; row < batch_rows; ++row) {
                const uint32_t f0 = row * 8;
                const uint32_t f1 = 128 + row * 8;
                for (uint32_t w = 0; w < 8; ++w) {
                    tp[f0 + w] = tp[w];
                    tp[f1 + w] = tp[128 + w];
                }
            }
        }

        cb_push_back(kR0, 1); cb_push_back(kR1, 1); cb_push_back(kR2, 1);
        cb_push_back(kGvn, 1);
        cb_push_back(kT0, 1); cb_push_back(kT1, 1); cb_push_back(kT2, 1); cb_push_back(kT3, 1);
        cb_push_back(kGv, 1); cb_push_back(kHs, 1);
    }

#elif defined(COMPILE_FOR_BRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const auto out_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    cb_wait_front(kOut, kStreams);
    const uint32_t out_src = get_read_ptr(kOut);
    for (uint32_t s = 0; s < kStreams; ++s) {
        noc_async_write(out_src + s * kTileBytes, get_noc_addr(s * kCols + col, out_acc), kTileBytes);
    }
    noc_async_write_barrier();
    cb_pop_front(kOut, kStreams);

#elif defined(COMPILE_FOR_TRISC)
    binary_op_init_common(kR0, kT0, kOut);
    cb_reserve_back(kOut, kStreams);
    for (uint32_t s = 0; s < kStreams; ++s) {
        cb_wait_front(kR0, 1); cb_wait_front(kR1, 1); cb_wait_front(kR2, 1); cb_wait_front(kGvn, 1);
        cb_wait_front(kT0, 1); cb_wait_front(kT1, 1); cb_wait_front(kT2, 1); cb_wait_front(kT3, 1);
        cb_wait_front(kGv, 1); cb_wait_front(kHs, 1);

        tile_regs_acquire();
        mul_tiles_init(kR0, kT0);
        mul_tiles(kR0,  kT0, 0, 0, 0);
        mul_tiles(kR1,  kT1, 0, 0, 1);
        mul_tiles(kR2,  kT2, 0, 0, 2);
        mul_tiles(kGvn, kT3, 0, 0, 3);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        silu_tile_init();
        silu_tile(0);
        copy_tile_to_dst_init_short(kGv);
        copy_tile(kGv, 0, 1);
        copy_tile(kHs, 0, 2);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, kOut);
        tile_regs_release();

        cb_pop_front(kR0, 1); cb_pop_front(kR1, 1); cb_pop_front(kR2, 1); cb_pop_front(kGvn, 1);
        cb_pop_front(kT0, 1); cb_pop_front(kT1, 1); cb_pop_front(kT2, 1); cb_pop_front(kT3, 1);
        cb_pop_front(kGv, 1); cb_pop_front(kHs, 1);
    }
    cb_push_back(kOut, kStreams);
#endif
}
