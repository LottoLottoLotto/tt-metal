// SPDX-FileCopyrightText: © 2026 Olof Johansson <olof@lixom.net>
// SPDX-License-Identifier: Apache-2.0
// Changed from olofj/tt-metal dcc2c0c43584: SDK names only (hc_compat.hpp), for image 192022a02cbf.
//
// Fused hyper-connection step, norm core, compute (tt/fused/hc.py). cb_part holds what the 64 workers sent, worker j
// in row j % 32 of a tile pair (fp32); a matmul by a 1x32 row of ones adds the rows.
//   tiles 0, 1: columns 0..3 = the workers' sums of squares of streams 0..3
//               inv_s = rsqrt(sum_s / 2048 + eps)            -> cb_invo (fp32 1x32; its first 4 values)
//   tiles 2, 3: the inject partials (has_inj)
//               inj = 2 * sigmoid(sum / 4)                   -> cb_io (fp32 1x32; its first 4 values = the gates)
// SFPU ops touch rows 0..3 only.
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "tools/profiler/kernel_profiler.hpp"
#include "hc_compat.hpp"

constexpr uint32_t cb_part = 2, cb_row1 = 12, cb_invo = 16, cb_io = 17;
constexpr uint32_t has_inj = get_named_compile_time_arg_val("has_inj");
constexpr uint32_t inv_c = get_named_compile_time_arg_val("inv_c");  // fp32 bits of 1 / 2048
constexpr uint32_t eps = get_named_compile_time_arg_val("eps");      // fp32 bits
constexpr uint32_t quarter = 0x3e800000, two = 0x40000000;
constexpr int RIT = 2;
constexpr VectorMode ROWV = VectorMode::R;

FORCE_INLINE void mul_rows(uint32_t d, uint32_t p) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, MUL_UNARY, RIT),
        d,
        ROWV,
        p));
}
FORCE_INLINE void add_rows(uint32_t d, uint32_t p) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, ADD_UNARY, RIT),
        d,
        ROWV,
        p));
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_row1, cb_part, cb_invo);
    cb_wait_front(cb_row1, 1);
    cb_wait_front(cb_part, 2);
    {
        DeviceZoneScopedN("N_iv");
        matmul_block_init(cb_row1, cb_part, 0, 1, 1, 1);
        tile_regs_acquire();
        matmul_block(cb_row1, cb_part, 0, 0, 0, 0, 1, 1, 1);
        matmul_block(cb_row1, cb_part, 0, 1, 0, 0, 1, 1, 1);
        binop_with_scalar_tile_init();
        mul_rows(0, inv_c);
        add_rows(0, eps);
        rsqrt_tile_init();
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, RIT, DST_ACCUM_MODE, false, false), 0, ROWV));
        tile_regs_commit();
        cb_reserve_back(cb_invo, 1);
        tile_regs_wait();
        pack_tile<true>(0, cb_invo, 0);
        tile_regs_release();
        cb_push_back(cb_invo, 1);
    }
    if constexpr (has_inj) {
        cb_wait_front(cb_part, 4);
        DeviceZoneScopedN("N_ij");
        tile_regs_acquire();
        matmul_block(cb_row1, cb_part, 0, 2, 0, 0, 1, 1, 1);
        matmul_block(cb_row1, cb_part, 0, 3, 0, 0, 1, 1, 1);
        binop_with_scalar_tile_init();
        mul_rows(0, quarter);
        sigmoid_tile_init();
        sigmoid_tile_it<RIT>(0, ROWV);
        binop_with_scalar_tile_init();
        mul_rows(0, two);
        tile_regs_commit();
        cb_reserve_back(cb_io, 1);
        tile_regs_wait();
        pack_tile<true>(0, cb_io, 0);
        tile_regs_release();
        cb_push_back(cb_io, 1);
    }
}
