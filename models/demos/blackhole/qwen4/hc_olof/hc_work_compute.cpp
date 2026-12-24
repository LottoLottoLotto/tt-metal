// SPDX-FileCopyrightText: © 2026 Olof Johansson <olof@lixom.net>
// SPDX-License-Identifier: Apache-2.0
// Changed from olofj/tt-metal dcc2c0c43584: SDK names (hc_compat.hpp), the form of hc_mul_rows and the srcB reconfig before the up matmul, for image 192022a02cbf.
//
// Fused hyper-connection step, worker core of column tile j, compute (tt/fused/hc.py). Every activation is a 1x32
// tile (row 0 of a Dest tile); stream s of the worker's 32 columns sits in Dest tile s. SFPU ops run on rows 0..3.
//   1. has_write: X_s += inj_s * y, exact fp32 (X and y unpacked straight to Dest) -> cb_Xo (the stream page);
//      has_norm: X_s^2 -> cb_sq.
//   2. sum of its 32 squares per stream (a matmul by a column of ones) -> cb_ss; the norm core adds the workers.
//   3. Xn_s = X_s * inv_s * (1 + w_s), inv_s from the norm core -> cb_xn (matmul operand) and cb_xnd (the mix).
//   A. down slice: partial d[n] = sum_s Xn_s @ w_down[(s, j)][n], n < 8, and (has_inj) partial i = sum_s Xn_s @
//      w_inj[(s, j)]; fp32 Dest -> cb_po. The collectors add the partials of all workers.
//   B. up + mix: u_s = m @ w_up[:, (s, j)] (Dest tiles 0..3), x = 1/4 sum_s sigmoid(u_s) * Xn_s -> cb_o.
// Matmuls: matmul_block at the kernel's fidelity, 1x32 in0, fp32 Dest. A buffer that is unpacked straight to Dest
// cannot also be a matmul operand, hence the two copies of Xn.
// rows = 2 .. 4 (the verify pass of speculative decode): every activation is an 8x32 (2 rows) or 16x32 tile with
// decode row t in tile row t. The matmuls run as before (a partial-face in0 is one pass over the rows), the SFPU ops
// run on the first band of 4 tile rows, which holds every decode row, and the per-stream scalars (gates, norm
// scalars) are per decode row: each SFPU lane takes its row's scalar (its lane group, vConstTileId >> 4, is its
// tile row) and multiplies with the instruction of the one-row program. Each decode row sees the instructions of
// the one-row program on its own values.
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "tools/profiler/kernel_profiler.hpp"
#include "hc_compat.hpp"
#include "hc_place.hpp"

namespace {
constexpr uint32_t cb_inv = 0, cb_m = 1;
constexpr uint32_t cb_X = 3, cb_y = 4, cb_g = 5, cb_nw = 6, cb_wd = 7, cb_wi = 8, cb_wu = 9, cb_ones = 10;
constexpr uint32_t cb_Xo = 16, cb_sq = 17, cb_ss = 18, cb_xn = 19, cb_po = 20, cb_o = 21, cb_xnd = 22;
constexpr uint32_t has_write = get_named_compile_time_arg_val("has_write");
constexpr uint32_t has_norm = get_named_compile_time_arg_val("has_norm");
constexpr uint32_t has_inj = get_named_compile_time_arg_val("has_inj");
constexpr uint32_t NC = get_named_compile_time_arg_val("nc");    // collectors
constexpr uint32_t KPC = get_named_compile_time_arg_val("kpc");  // tiles of m per collector (a flag tile follows)
constexpr uint32_t quarter = 0x3e800000;                         // fp32 bits of 0.25
constexpr uint32_t ND = 8, HC = 4, KU = 8;
#ifndef UP_LAST
#define UP_LAST KU  // tiles per hand-over of the last up stream (hc_work_reader.cpp)
#endif
constexpr uint32_t NP = ND + has_inj;                // partial tiles
constexpr uint32_t cb_P = has_write ? cb_Xo : cb_X;  // the stream after the write
constexpr uint32_t R = get_named_compile_time_arg_val("rows");  // decode rows: 1 .. 4
constexpr int RIT = 2;                      // SFPU iterations per face: the band of tile rows 0..3 (both parities)
constexpr VectorMode ROWV = VectorMode::R;  // faces 0 and 1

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
}  // namespace

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// tile row t times p_t (t < 4), the band of tile rows 0..3: a scalar per decode row. A lane's row in the band is
// its lane group, vConstTileId >> 4 (ckernel_sfpu_copy_dest_rows.h); the product is calculate_binop_with_scalar's.
inline void hc_mul_rows(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
    // The image's compiler crashes when a runtime scalar is loaded under a condition; load all four first. Same selection:
    // vConstTileId is 16 t .. 16 t + 14 in tile row t. Same product as calculate_binop_with_scalar.
    sfpi::vFloat p = Converter::as_float(p0);
    const sfpi::vFloat q1 = Converter::as_float(p1), q2 = Converter::as_float(p2), q3 = Converter::as_float(p3);
    v_if(sfpi::vConstTileId >= 16) { p = q1; }
    v_endif;
    v_if(sfpi::vConstTileId >= 32) { p = q2; }
    v_endif;
    v_if(sfpi::vConstTileId >= 48) { p = q3; }
    v_endif;
    for (int d = 0; d < 2; d++) {
        const sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = val * p;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace {
// Dest tile d times a scalar per decode row: p[s] for row 0, p[HC + s] for row 1, ... (rows past R: row 0's, on
// padding)
FORCE_INLINE void mul_scalars(uint32_t d, const uint32_t* p) {
    if constexpr (R == 1) {
        mul_rows(d, p[d]);
    } else {
        constexpr uint32_t r2 = R > 2 ? 2 * HC : 0, r3 = R > 3 ? 3 * HC : 0;
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC_MODE, DST_ACCUM_MODE, hc_mul_rows, d, ROWV, p[d], p[HC + d], p[r2 + d], p[r3 + d]));
    }
}
}  // namespace

void kernel_main() {
    if (hc_worker(0) == HC_IDLE) {
        return;  // an idle core of the worker rectangles (the common runtime args are the placement table)
    }
    if constexpr (has_norm) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_sq, cb_wd, cb_sq);  // in0 (SrcB): 1x32 fp32; in1 (SrcA): 32x32
    } else {
        compute_kernel_hw_startup(cb_X, cb_X, cb_Xo);
    }

    // ---- 1. the write, the squares
    cb_wait_front(cb_X, HC);
    {
        DeviceZoneScopedN("W_wr");
        uint32_t g[4 * HC] = {};
        if constexpr (has_write) {
            cb_wait_front(cb_y, 1);
            cb_wait_front(cb_g, 1);
            for (uint32_t s = 0; s < R * HC; ++s) {
                g[s] = read_tile_value(cb_g, 0, s);  // fp32 bits of the stream's gate (decode row 1: 4 + s)
            }
        }
        tile_regs_acquire();
        if constexpr (has_write) {
            reconfig_full_operand_srca(cb_y);
            copy_init(cb_y);
            for (uint32_t s = 0; s < HC; ++s) {
                copy_tile(cb_y, 0, s);
            }
            binop_with_scalar_tile_init();
            for (uint32_t s = 0; s < HC; ++s) {
                mul_scalars(s, g);
            }
            reconfig_full_operand_srca(cb_X);
            copy_init(cb_X);
            for (uint32_t s = 0; s < HC; ++s) {
                copy_tile(cb_X, s, HC + s);
            }
            add_binary_tile_init();
            for (uint32_t s = 0; s < HC; ++s) {
                add_binary_tile_it<RIT>(s, HC + s, s, ROWV);
            }
        } else {
            reconfig_full_operand_srca(cb_X);
            copy_init(cb_X);
            for (uint32_t s = 0; s < HC; ++s) {
                copy_tile(cb_X, s, s);
            }
        }
        if constexpr (has_norm) {
            mul_binary_tile_init();
            for (uint32_t s = 0; s < HC; ++s) {
                mul_binary_tile_it<RIT>(s, s, HC + s, ROWV);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (has_write) {
            cb_reserve_back(cb_Xo, HC);
            for (uint32_t s = 0; s < HC; ++s) {
                pack_tile<true>(s, cb_Xo, s);
            }
            cb_push_back(cb_Xo, HC);
        }
        if constexpr (has_norm) {
            cb_reserve_back(cb_sq, HC);
            for (uint32_t s = 0; s < HC; ++s) {
                pack_tile<true>(HC + s, cb_sq, s);
            }
            cb_push_back(cb_sq, HC);
        }
        tile_regs_release();
    }
    if constexpr (!has_norm) {
        return;
    }

    // ---- 2. the sums of squares: column 0 of Dest tile s
    cb_wait_front(cb_sq, HC);
    cb_wait_front(cb_ones, 1);
    {
        DeviceZoneScopedN("W_sq");
        reconfig_full_operand_srca(cb_ones);
        matmul_block_init(cb_sq, cb_ones, 0, 1, 1, 1);
        tile_regs_acquire();
        for (uint32_t s = 0; s < HC; ++s) {
            matmul_block(cb_sq, cb_ones, s, 0, s, 0, 1, 1, 1);
        }
        tile_regs_commit();
        cb_reserve_back(cb_ss, HC);
        tile_regs_wait();
        for (uint32_t s = 0; s < HC; ++s) {
            pack_tile<true>(s, cb_ss, s);
        }
        tile_regs_release();
        cb_push_back(cb_ss, HC);
    }

    // ---- 3. Xn = X * inv * (1 + w)
    {
        DeviceZoneScopedN("W_iv");
        cb_wait_front(cb_inv, 1);
    }
    cb_wait_front(cb_nw, HC);
    cb_wait_front(cb_P, HC);  // cb_Xo: also read by the writer, never popped
    {
        DeviceZoneScopedN("W_xn");
        uint32_t inv[4 * HC] = {};
        for (uint32_t s = 0; s < R * HC; ++s) {
            inv[s] = read_tile_value(cb_inv, 0, s);
        }
        reconfig_full_operand_srca(cb_P);
        copy_init(cb_P);
        tile_regs_acquire();
        for (uint32_t s = 0; s < HC; ++s) {
            copy_tile(cb_P, s, s);
        }
        binop_with_scalar_tile_init();
        for (uint32_t s = 0; s < HC; ++s) {
            mul_scalars(s, inv);
        }
        copy_init(cb_nw);
        for (uint32_t s = 0; s < HC; ++s) {
            copy_tile(cb_nw, s, HC + s);
        }
        mul_binary_tile_init();
        for (uint32_t s = 0; s < HC; ++s) {
            mul_binary_tile_it<RIT>(s, HC + s, s, ROWV);
        }
        tile_regs_commit();
        cb_reserve_back(cb_xn, HC);
        cb_reserve_back(cb_xnd, HC);
        tile_regs_wait();
        for (uint32_t s = 0; s < HC; ++s) {
            pack_tile<true>(s, cb_xn, s);
            pack_tile<true>(s, cb_xnd, s);
        }
        tile_regs_release();
        cb_push_back(cb_xn, HC);
        cb_push_back(cb_xnd, HC);
    }

    // ---- A: the down slice
    cb_wait_front(cb_xn, HC);
    cb_wait_front(cb_wd, ND);
    {
        DeviceZoneScopedN("W_dn");
        reconfig_full_operand_srca(cb_wd);
        matmul_block_init(cb_xn, cb_wd, 0, 1, 1, 1);
        tile_regs_acquire();
        for (uint32_t s = 0; s < HC; ++s) {
            cb_wait_front(cb_wd, (s + 1) * ND);  // the reader hands the down tiles over a stream at a time
            for (uint32_t n = 0; n < ND; ++n) {
                matmul_block(cb_xn, cb_wd, s, s * ND + n, n, 0, 1, 1, 1);
            }
        }
        tile_regs_commit();
        cb_reserve_back(cb_po, NP);
        tile_regs_wait();
        for (uint32_t n = 0; n < ND; ++n) {
            pack_tile<true>(n, cb_po, n);
        }
        tile_regs_release();
        if constexpr (has_inj) {
            cb_wait_front(cb_wi, HC);
            reconfig_data_format_srca(cb_wi);
            matmul_block_init(cb_xn, cb_wi, 0, 1, 1, 1);
            tile_regs_acquire();
            for (uint32_t s = 0; s < HC; ++s) {
                matmul_block(cb_xn, cb_wi, s, s, 0, 0, 1, 1, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_po, ND);
            tile_regs_release();
        }
        cb_push_back(cb_po, NP);
    }

    // ---- B: the up tile of the 4 streams and the mix. The reader hands the up tiles over a stream at a time, and a
    // bank serves its workers' streams in turn, so the last stream lands last on every worker: the first streams
    // are multiplied and mixed while it is on its way (m is here before the last up tiles).
    {
        DeviceZoneScopedN("W_m");
        cb_wait_front(cb_m, NC * (KPC + 1));
    }
    cb_wait_front(cb_xnd, HC);
    DeviceZoneScopedN("W_up");
    // <true>: his SDK resets the face stride on every format change, the image only with the tile-shape reconfig. Without
    // it columns 16..31 of m are read from the wrong place.
    reconfig_data_format_srcb<true>(cb_m);
    pack_reconfig_data_format(cb_o);
    pack_init(cb_o);
    tile_regs_acquire();
    // Streams 0..2 are multiplied and mixed while stream 3's tiles are on their way; then stream 3. Every element
    // sees the operations of the earlier form (the mix after the last up tile) in the same order (its matmul sum,
    // the sigmoid, the product, the sums (0 + 1) + (2 + 3)); only the time they run at changes.
    for (uint32_t part = 0; part < 2; ++part) {
        const uint32_t s0 = part ? HC - 1 : 0, s1 = part ? HC : HC - 1;
        reconfig_full_operand_srca(cb_wu);
        matmul_block_init(cb_m, cb_wu, 0, 1, 1, 1);
        for (uint32_t s = s0; s < s1; ++s) {
            const uint32_t n = s == HC - 1 ? UP_LAST : KU;  // the reader hands the last stream over in pieces
            for (uint32_t k = 0; k < KU; ++k) {
                if (k % n == 0) {
                    cb_wait_front(cb_wu, s * KU + k + n);
                }
                matmul_block(cb_m, cb_wu, k + k / KPC, s * KU + k, s, 0, 1, 1, 1);
            }
        }
        reconfig_full_operand_srca(cb_xnd);
        copy_init(cb_xnd);
        for (uint32_t s = s0; s < s1; ++s) {
            copy_tile(cb_xnd, s, HC + s);
        }
        sigmoid_tile_init();
        for (uint32_t s = s0; s < s1; ++s) {
            sigmoid_tile_it<RIT>(s, ROWV);
        }
        mul_binary_tile_init();
        for (uint32_t s = s0; s < s1; ++s) {
            mul_binary_tile_it<RIT>(s, HC + s, s, ROWV);
        }
        if (part == 0) {
            add_binary_tile_init();
            add_binary_tile_it<RIT>(0, 1, 0, ROWV);
        }
    }
    add_binary_tile_init();
    add_binary_tile_it<RIT>(2, 3, 2, ROWV);
    add_binary_tile_it<RIT>(0, 2, 0, ROWV);
    binop_with_scalar_tile_init();
    mul_rows(0, quarter);
    tile_regs_commit();
    cb_reserve_back(cb_o, 1);
    tile_regs_wait();
    pack_tile<true>(0, cb_o, 0);
    tile_regs_release();
    cb_push_back(cb_o, 1);
}
