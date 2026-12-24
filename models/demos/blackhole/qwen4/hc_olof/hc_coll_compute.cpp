// SPDX-FileCopyrightText: © 2026 Olof Johansson <olof@lixom.net>
// SPDX-License-Identifier: Apache-2.0
// Changed from olofj/tt-metal dcc2c0c43584: SDK names only (hc_compat.hpp), for image 192022a02cbf.
//
// Fused hyper-connection step, collector core, compute (tt/fused/hc.py).
// cb_part holds the workers' partial sums of this collector's kpc column tiles of the down matmul: tile n of
// worker j is row j % 32 of tile 2 n + j / 32 (fp32).
//   d[n] = ones @ part[2 n] + ones @ part[2 n + 1]        (adds the 64 workers: a 1x32 row of ones as in0)
//   m    = silu(d / 4)              bf16 1x32 tiles -> cb_mo (the up matmul's in0)
// SFPU ops touch rows 0..3 only.
// rows = 2: decode row 1's partials sit in a second set of tiles (2 kpc + 2 n ..). in0 tile 1 has its ones in tile
// row 1, so their sum lands in tile row 1 of the same Dest tile (in0 tile 0, ones in row 0, adds exact zeros
// there, and tile 1 adds zeros to row 0 before row 0's own sums start): m comes out as 8x32 tiles with decode row t
// in tile row t, each row summed in the one-row order.
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "tools/profiler/kernel_profiler.hpp"
#include "hc_compat.hpp"

constexpr uint32_t cb_part = 2, cb_row1 = 12, cb_mo = 16;
constexpr uint32_t KPC = get_named_compile_time_arg_val("kpc");
constexpr uint32_t quarter = 0x3e800000;
constexpr uint32_t R = get_named_compile_time_arg_val("rows");  // decode rows: 1 .. 4
constexpr int RIT = 2;  // SFPU iterations per face: the first band of 4 tile rows (decode rows 0 .. R - 1)
constexpr VectorMode ROWV = VectorMode::R;

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_row1, cb_part, cb_mo);
    cb_wait_front(cb_row1, R);
    cb_wait_front(cb_part, 2 * KPC * R);
    DeviceZoneScopedN("C_m");
    matmul_block_init(cb_row1, cb_part, 0, 1, 1, 1);
    tile_regs_acquire();
    for (uint32_t n = 0; n < KPC; ++n) {
        for (uint32_t t = R - 1; t > 0; --t) {  // the last decode row first, row 0 last (as two rows)
            matmul_block(cb_row1, cb_part, t, 2 * KPC * t + 2 * n, n, 0, 1, 1, 1);
            matmul_block(cb_row1, cb_part, t, 2 * KPC * t + 2 * n + 1, n, 0, 1, 1, 1);
        }
        matmul_block(cb_row1, cb_part, 0, 2 * n, n, 0, 1, 1, 1);
        matmul_block(cb_row1, cb_part, 0, 2 * n + 1, n, 0, 1, 1, 1);
    }
    binop_with_scalar_tile_init();
    for (uint32_t n = 0; n < KPC; ++n) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_binop_with_scalar,
            (APPROX, MUL_UNARY, RIT),
            n,
            ROWV,
            quarter));
    }
    silu_tile_init();
    for (uint32_t n = 0; n < KPC; ++n) {
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, RIT), n, ROWV));
    }
    tile_regs_commit();
    cb_reserve_back(cb_mo, KPC);
    tile_regs_wait();
    for (uint32_t n = 0; n < KPC; ++n) {
        pack_tile<true>(n, cb_mo, n);
    }
    tile_regs_release();
    cb_push_back(cb_mo, KPC);
}
