// SPDX-License-Identifier: Apache-2.0
// Fused 64-core L1/DRAM PLE 4-tap Dilated Conv + SiLU + Residual Add + Row Split (M=2 verify_two):
//   For row r in {0, 1} and stream s in {0..3}:
//     c[r] = silu(tap0*ring[r] + tap1*ring[3+r] + tap2*ring[6+r] + tap3*gvn[r])
//     out[r] = hidden_states[r] + gated_val[r] + c[r]
//     x0[0] = gvn[0], x1[0] = gvn[1]
// Replaces 19 separate TTNN ops in PLE.forward_traced_v2_ondevice with ONE 64-core kernel!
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

namespace ple_conv_add {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kStreams = 4;

// Per-stream pipelined CBs (TRISC processes 1 stream at a time so L1 footprint stays tiny)
constexpr uint32_t kR0 = 0;    // 2 tiles (double-buffered): packed [ring[0], ring[1]]
constexpr uint32_t kR1 = 1;    // 2 tiles: packed [ring[3], ring[4]]
constexpr uint32_t kR2 = 2;    // 2 tiles: packed [ring[6], ring[7]]
constexpr uint32_t kGvn = 3;   // 2 tiles: gated_val_normed
constexpr uint32_t kT0 = 4;    // 2 tiles: tap0 (row0 bcast to row1)
constexpr uint32_t kT1 = 5;    // 2 tiles: tap1
constexpr uint32_t kT2 = 6;    // 2 tiles: tap2
constexpr uint32_t kT3 = 7;    // 2 tiles: tap3
constexpr uint32_t kGv = 8;    // 2 tiles: gated_val
constexpr uint32_t kHs = 9;    // 2 tiles: hidden_states
constexpr uint32_t kScr = 10;  // 3 scratch tiles for ring[1], ring[4], ring[7]
constexpr uint32_t kX0 = 11;   // 4 tiles: x0 (row0 of gvn) -> BRISC writes
constexpr uint32_t kX1 = 12;   // 4 tiles: x1 (row1 of gvn moved to row0) -> BRISC writes
constexpr uint32_t kOut = 16;  // 4 tiles: out -> BRISC writes
}  // namespace ple_conv_add

void kernel_main() {
    using namespace ple_conv_add;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    // Common args: [gvn(0), gv(1), hs(2), t0..t3(3..6), r0,r1,r3,r4,r6,r7(7..12)]
    const auto gvn_in = TensorAccessor(tensor_accessor::make_interleaved_dspec<PLE_GVN_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    const auto gv_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<PLE_GV_IS_DRAM != 0>(),  get_common_arg_val<uint32_t>(1), kTileBytes);
    const auto hs_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<PLE_HS_IS_DRAM != 0>(),  get_common_arg_val<uint32_t>(2), kTileBytes);
    const auto t0_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(3), kTileBytes);
    const auto t1_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(4), kTileBytes);
    const auto t2_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(5), kTileBytes);
    const auto t3_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(6), kTileBytes);
    const auto r0_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(7), kTileBytes);
    const auto r1_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(8), kTileBytes);
    const auto r3_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(9), kTileBytes);
    const auto r4_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(10), kTileBytes);
    const auto r6_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(11), kTileBytes);
    const auto r7_in  = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(12), kTileBytes);

    const uint32_t scr_base = get_write_ptr(kScr);
    cb_reserve_back(kX0, kStreams);
    cb_reserve_back(kX1, kStreams);
    const uint32_t x0_base = get_write_ptr(kX0);
    const uint32_t x1_base = get_write_ptr(kX1);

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
        noc_async_read(get_noc_addr(tid, r3_in),  p_r1,  kTileBytes);
        noc_async_read(get_noc_addr(tid, r6_in),  p_r2,  kTileBytes);
        noc_async_read(get_noc_addr(tid, r1_in),  scr_base,                  kTileBytes);
        noc_async_read(get_noc_addr(tid, r4_in),  scr_base + kTileBytes,     kTileBytes);
        noc_async_read(get_noc_addr(tid, r7_in),  scr_base + 2 * kTileBytes, kTileBytes);
        noc_async_read_barrier();

        // Pack row 0 of ring[1,4,7] into row 1 of kR0,kR1,kR2; broadcast row 0 of taps into row 1
        auto pack_row1 = [](uint32_t dst_addr, uint32_t src_addr) {
            uint16_t* d = reinterpret_cast<uint16_t*>(dst_addr);
            const uint16_t* q = reinterpret_cast<const uint16_t*>(src_addr);
            for (uint32_t k = 0; k < 16u; ++k) {
                d[16u + k] = q[k];
                d[272u + k] = q[256u + k];
            }
        };
        pack_row1(p_r0, scr_base);
        pack_row1(p_r1, scr_base + kTileBytes);
        pack_row1(p_r2, scr_base + 2 * kTileBytes);
        pack_row1(p_t0, p_t0);
        pack_row1(p_t1, p_t1);
        pack_row1(p_t2, p_t2);
        pack_row1(p_t3, p_t3);

        // Extract x0 (row0 of gvn) and x1 (row1 of gvn -> row0 of x1)
        const uint16_t* gp = reinterpret_cast<const uint16_t*>(p_gvn);
        uint16_t* x0p = reinterpret_cast<uint16_t*>(x0_base + s * kTileBytes);
        uint16_t* x1p = reinterpret_cast<uint16_t*>(x1_base + s * kTileBytes);
        for (uint32_t k = 0; k < 16u; ++k) {
            x0p[k] = gp[k];
            x0p[256u + k] = gp[256u + k];
            x1p[k] = gp[16u + k];
            x1p[256u + k] = gp[272u + k];
        }

        cb_push_back(kR0, 1); cb_push_back(kR1, 1); cb_push_back(kR2, 1);
        cb_push_back(kGvn, 1);
        cb_push_back(kT0, 1); cb_push_back(kT1, 1); cb_push_back(kT2, 1); cb_push_back(kT3, 1);
        cb_push_back(kGv, 1); cb_push_back(kHs, 1);
    }
    cb_push_back(kX0, kStreams);
    cb_push_back(kX1, kStreams);

#elif defined(COMPILE_FOR_BRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const auto out_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    const auto x0_acc  = TensorAccessor(tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(1), kTileBytes);
    const auto x1_acc  = TensorAccessor(tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(2), kTileBytes);

    cb_wait_front(kX0, kStreams);
    cb_wait_front(kX1, kStreams);
    const uint32_t x0_src = get_read_ptr(kX0);
    const uint32_t x1_src = get_read_ptr(kX1);
    for (uint32_t s = 0; s < kStreams; ++s) {
        const uint32_t tid = s * kCols + col;
        noc_async_write(x0_src + s * kTileBytes, get_noc_addr(tid, x0_acc), kTileBytes);
        noc_async_write(x1_src + s * kTileBytes, get_noc_addr(tid, x1_acc), kTileBytes);
    }
    cb_wait_front(kOut, kStreams);
    const uint32_t out_src = get_read_ptr(kOut);
    for (uint32_t s = 0; s < kStreams; ++s) {
        noc_async_write(out_src + s * kTileBytes, get_noc_addr(s * kCols + col, out_acc), kTileBytes);
    }
    noc_async_write_barrier();
    cb_pop_front(kX0, kStreams);
    cb_pop_front(kX1, kStreams);
    cb_pop_front(kOut, kStreams);

#elif defined(COMPILE_FOR_TRISC)
    // fp32_dest_acc_en=True -> 4 FP32 DST regs (0..3)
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
