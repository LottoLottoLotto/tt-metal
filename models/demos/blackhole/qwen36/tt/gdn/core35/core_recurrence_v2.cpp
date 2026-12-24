// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Fused GDN core, recurrence worker R(h, j) compute, 1..4 token rows (QWEN4_GDN_DECODE_V2).
//
// Same results, bit for bit, as recurrent_gated_delta_rule.cpp (FUSED_FRONTEND / VERIFY_TOKENS paths): every operation
// keeps its unit, its operand order, its order of accumulation and the format it is packed to. Only the grouping
// differs: more tiles share one DEST acquire, what does not depend on the state is computed for all rows up front, the
// decay is computed on one SFPU vector, and the writer reads the new state in place of a copy.
//
// The state update stays as r7.1 made it: decay in FP32, state * decay and + outer as two separate FP32 operations
// (never a fused multiply-add), one round-to-nearest-even to BF16 per row.
//
// FULL_SYNC (define) = the compute config has dst_full_sync_en: 8 FP32 DEST tiles per acquire instead of 4.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_g = 3, cb_beta = 4, cb_state = 5;
constexpr uint32_t cb_decay_bias = 6, cb_decay_scale = 7, cb_state_rows = 8, cb_decay16 = 9;
constexpr uint32_t cb_out = 16, cb_final = 17, cb_decayed = 18, cb_vread = 19;
constexpr uint32_t cb_delta = 20, cb_delta_beta = 21, cb_kcol = 22, cb_outer = 23;
constexpr uint32_t cb_newstate = 24, cb_decay32 = 25, cb_ones = 26, cb_sq = 27;
constexpr uint32_t cb_sum = 28, cb_scalars = 29, cb_qnorm = 30, cb_knorm = 31;

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t Vt = get_compile_time_arg_val(1);
constexpr uint32_t T = get_compile_time_arg_val(2);
constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(3);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(4);
constexpr uint32_t kv = Kt * Vt;
static_assert(T >= 1 && T <= 4);

#ifdef FULL_SYNC
constexpr uint32_t D = 8;
#else
constexpr uint32_t D = 4;
#endif

inline void wait(uint32_t cb, uint32_t count) { CircularBuffer(cb).wait_front(count); }
inline void pop(uint32_t cb, uint32_t count) { CircularBuffer(cb).pop_front(count); }
inline void reserve(uint32_t cb, uint32_t count) { CircularBuffer(cb).reserve_back(count); }
inline void push(uint32_t cb, uint32_t count) { CircularBuffer(cb).push_back(count); }

// result(i, slot) for i in [0, count), D tiles per acquire, packed to tile i of `out`. OWN = this kernel reads `out`
// itself; a buffer the writer pops must not be waited on here.
template <bool OWN = true, typename Op>
inline void passes(uint32_t out, uint32_t count, Op result) {
    reserve(out, count);
    pack_reconfig_data_format(out);
    for (uint32_t i0 = 0; i0 < count; i0 += D) {
        const uint32_t n = count - i0 < D ? count - i0 : D;
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            result(i0 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile(j, out, i0 + j);
        }
        tile_regs_release();
    }
    push(out, count);
    if constexpr (OWN) {
        wait(out, count);
    }
}

// Per row: [1 / sqrt(sum q^2 + eps) * scale, 1 / sqrt(sum k^2 + eps), sigmoid(beta)] -> cb_scalars. Only element [0, 0]
// of each tile is read later, so the SFPU works on the first vector of faces 0 and 1.
void scalars() {
    constexpr uint32_t kRows = D / 3;
    reserve(cb_scalars, 3 * T);
    pack_reconfig_data_format(cb_scalars);
    reconfig_data_format_srca(cb_sum);
    copy_tile_to_dst_init_short(cb_sum);
    for (uint32_t t0 = 0; t0 < T; t0 += kRows) {
        const uint32_t n = T - t0 < kRows ? T - t0 : kRows;
        tile_regs_acquire();
        for (uint32_t r = 0; r < n; ++r) {
            copy_tile(cb_sum, 2 * (t0 + r), 3 * r);
            copy_tile(cb_sum, 2 * (t0 + r) + 1, 3 * r + 1);
            copy_tile(cb_beta, t0 + r, 3 * r + 2);
        }
        binop_with_scalar_tile_init();
        for (uint32_t r = 0; r < n; ++r) {
            for (uint32_t s = 0; s < 2; ++s) {
                MATH(SFPU_UNARY_CALL(
                    DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar,
                    (APPROX, ADD_UNARY, 1), 3 * r + s, VectorMode::R, EPS_BITS));
            }
        }
        rsqrt_tile_init();
        for (uint32_t r = 0; r < n; ++r) {
            for (uint32_t s = 0; s < 2; ++s) {
                MATH(SFPU_UNARY_CALL(
                    DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt,
                    (APPROX, 1, DST_ACCUM_MODE, false, false), 3 * r + s, VectorMode::R));
            }
        }
        binop_with_scalar_tile_init();
        for (uint32_t r = 0; r < n; ++r) {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar,
                (APPROX, MUL_UNARY, 1), 3 * r, VectorMode::R, SCALE_BITS));
        }
        sigmoid_tile_init();
        for (uint32_t r = 0; r < n; ++r) {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid,
                (false, DST_ACCUM_MODE, 1), 3 * r + 2, VectorMode::R));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 3 * n; ++i) {
            pack_tile(i, cb_scalars, 3 * t0 + i);
        }
        tile_regs_release();
    }
    push(cb_scalars, 3 * T);
    wait(cb_scalars, 3 * T);
}

// exp(softplus(g + bias) * scale) per row -> cb_decay32 (FP32) and cb_decay16 (BF16). g, bias and scale are spread over
// the tile first, so all 32 lanes of the first SFPU vector hold the decay; only that vector is computed and read.
void decays() {
    reserve(cb_decay32, T);
    reserve(cb_decay16, T);
    reconfig_data_format_srca(cb_g);
    for (uint32_t t = 0; t < T; ++t) {
        tile_regs_acquire();
        unary_bcast_init<BroadcastType::SCALAR>(cb_g, cb_decay32);
        unary_bcast<BroadcastType::SCALAR>(cb_g, t, 0);
        unary_bcast<BroadcastType::SCALAR>(cb_decay_bias, 0, 1);
        unary_bcast<BroadcastType::SCALAR>(cb_decay_scale, 0, 2);
        unary_bcast_uninit<BroadcastType::SCALAR>(cb_g);
        add_binary_tile_init();
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary,
            (APPROX, ckernel::BinaryOp::ADD, 1, DST_ACCUM_MODE), 0, 1, 0, VectorMode::None)));
        softplus_tile_init();
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_softplus,
            (APPROX, DST_ACCUM_MODE, 1), 0, VectorMode::None, 0x3F800000u, 0x3F800000u, 0x41A00000u));
        mul_binary_tile_init();
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul,
            (APPROX, ckernel::BinaryOp::MUL, 1, DST_ACCUM_MODE), 0, 2, 0, VectorMode::None)));
        exp_tile_init<false, false>();
        exp_tile<false, false, InputClamping::ClampToNegative, 1>(0, VectorMode::None);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_decay32);
        pack_tile(0, cb_decay32, t);
        pack_reconfig_data_format(cb_decay16);
        pack_tile(0, cb_decay16, t);
        tile_regs_release();
    }
    push(cb_decay32, T);
    push(cb_decay16, T);
    wait(cb_decay32, T);
    wait(cb_decay16, T);
}

#ifdef TRISC_MATH
// LREG7 keeps the decay over the acquires of one state update: datacopies in between do not touch SFPU registers.
// LREG12..14 hold the constants of the Float32 -> Float16_b typecast (1, 0x7fff, 0xffff0000) and ADDR_MOD_6 advances
// DEST by one vector, both set by its init.
inline void load_decay() {
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
    _llk_math_eltwise_sfpu_done_();
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);  // the state tile lands in the same slot next
}

// DEST[SLOT] = round_bf16(DEST[SLOT] * LREG7 + DEST[SLOT + D / 2]) over a whole tile: the SFPMUL of mul_binary_tile, the
// SFPADD of add_binary_tile and the integer sequence of typecast_tile, without the trips through DEST in between.
template <uint32_t SLOT>
inline void update_tile() {
    constexpr uint32_t state = SLOT * 64, outer = (SLOT + D / 2) * 64;
#pragma GCC unroll 0
    for (int d = 0; d < 32; ++d) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, state);
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, outer);
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        TTI_SFPNOP;
        TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPNOP;
        TTI_SFPSHFT((-16) & 0xFFF, p_sfpu::LREG1, p_sfpu::LREG0, 5);                // lreg0 = lreg1 >> 16
        TTI_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG0, 0);                            // lreg0 &= 1
        TTI_SFPIADD(0, p_sfpu::LREG13, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_CC_NONE);  // lreg1 += 0x7fff
        TTI_SFPIADD(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_CC_NONE);   // lreg1 += lreg0
        TTI_SFPAND(0, p_sfpu::LREG14, p_sfpu::LREG1, 0);                            // lreg1 &= 0xffff0000
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::FP32, ADDR_MOD_6, state);
    }
}

template <uint32_t SLOT = 0>
inline void update_tiles() {
    _llk_math_eltwise_sfpu_start_(0);
    update_tile<SLOT>();
    _llk_math_eltwise_sfpu_done_();
    if constexpr (SLOT + 1 < D / 2) {
        update_tiles<SLOT + 1>();
    }
}
#endif

// new state = round_bf16(state * decay32 + outer), D / 2 tiles per acquire -> cb_newstate, handed to the writer through
// cb_final (same memory, its own counters) when there is more than one row.
void update_state(uint32_t state, uint32_t token) {
    static_assert(kv % (D / 2) == 0);
    reserve(cb_newstate, kv);
    pack_reconfig_data_format(cb_newstate);
    for (uint32_t i0 = 0; i0 < kv; i0 += D / 2) {
        tile_regs_acquire();
        if (i0 == 0) {
            reconfig_data_format_srca(cb_decay32);
            copy_tile_to_dst_init_short(cb_decay32);
            copy_tile(cb_decay32, token, 0);
            typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
            MATH((load_decay()));
            reconfig_data_format_srca(state);
            copy_tile_to_dst_init_short(state);
        }
        for (uint32_t j = 0; j < D / 2; ++j) {
            copy_tile(state, i0 + j, j);
        }
        for (uint32_t j = 0; j < D / 2; ++j) {
            copy_tile(cb_outer, i0 + j, j + D / 2);
        }
        MATH((update_tiles()));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < D / 2; ++j) {
            pack_tile(j, cb_newstate, i0 + j);
        }
        tile_regs_release();
    }
    if constexpr (T > 1) {
        reserve(cb_final, kv);
        push(cb_final, kv);
    }
    push(cb_newstate, kv);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(cb_q, cb_k, cb_out);

    // The reader streams the row-major persistent state one tile row (32 rows) at a time; tilize it in hardware.
    reserve(cb_state, kv);
    tilize_init(cb_state_rows, Vt, cb_state);
    for (uint32_t tile_row = 0; tile_row < Kt; ++tile_row) {
        wait(cb_state_rows, Vt);
        tilize_block(cb_state_rows, Vt, cb_state, 0, tile_row * Vt);
        pop(cb_state_rows, Vt);
    }
    tilize_uninit(cb_state_rows, cb_state);
    push(cb_state, kv);
    wait(cb_state, kv);
    wait(cb_decay_bias, 1);
    wait(cb_decay_scale, 1);
    wait(cb_ones, 1);
    wait(cb_q, T * Kt);
    wait(cb_k, T * Kt);
    wait(cb_v, T * Vt);
    wait(cb_g, T);
    wait(cb_beta, T);

    // ---- all rows: what does not depend on the state. Tile order per row: Kt tiles of q, then Kt tiles of k.
    const auto qk = [](uint32_t i) { return (i / Kt) % 2 ? cb_k : cb_q; };
    const auto at = [](uint32_t i) { return i / (2 * Kt) * Kt + i % Kt; };
    reconfig_data_format(cb_q, cb_q);
    mul_tiles_init(cb_q, cb_q);
    passes(cb_sq, 2 * Kt * T, [&](uint32_t i, uint32_t dst) { mul_tiles(qk(i), qk(i), at(i), at(i), dst); });
    reconfig_data_format(cb_ones, cb_sq);
    matmul_init(cb_sq, cb_ones, 0);
    passes(cb_sum, 2 * T, [](uint32_t i, uint32_t dst) {
        for (uint32_t k = 0; k < Kt; ++k) {
            matmul_tiles(cb_sq, cb_ones, i * Kt + k, 0, dst);
        }
    });
    scalars();
    decays();
    reconfig_data_format(cb_q, cb_scalars);
    mul_tiles_bcast_scalar_init_short(cb_q, cb_scalars);
    passes(cb_qnorm, Kt * T, [](uint32_t i, uint32_t dst) { mul_tiles_bcast_scalar(cb_q, cb_scalars, i, 3 * (i / Kt), dst); });
    passes(cb_knorm, Kt * T, [](uint32_t i, uint32_t dst) { mul_tiles_bcast_scalar(cb_k, cb_scalars, i, 3 * (i / Kt) + 1, dst); });
    reconfig_data_format_srca(cb_knorm);
    transpose_init(cb_knorm);
    passes(cb_kcol, Kt * T, [](uint32_t i, uint32_t dst) { transpose_tile(cb_knorm, i, dst); });

    // ---- row after row
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t state = t ? cb_newstate : cb_state;
        reconfig_data_format(state, cb_decay16);
        mul_tiles_bcast_scalar_init_short(state, cb_decay16);
        passes(cb_decayed, kv, [=](uint32_t i, uint32_t dst) { mul_tiles_bcast_scalar(state, cb_decay16, i, t, dst); });

        reconfig_data_format(cb_decayed, cb_knorm);
        matmul_init(cb_knorm, cb_decayed, 0);
        passes(cb_vread, Vt, [=](uint32_t j, uint32_t dst) {
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_tiles(cb_knorm, cb_decayed, t * Kt + k, k * Vt + j, dst);
            }
        });
        pop(cb_decayed, kv);
        reconfig_data_format(cb_v, cb_vread);
        sub_tiles_init(cb_v, cb_vread);
        passes(cb_delta, Vt, [=](uint32_t j, uint32_t dst) { sub_tiles(cb_v, cb_vread, t * Vt + j, j, dst); });
        pop(cb_vread, Vt);
        reconfig_data_format(cb_delta, cb_scalars);
        mul_tiles_bcast_scalar_init_short(cb_delta, cb_scalars);
        passes(cb_delta_beta, Vt, [=](uint32_t j, uint32_t dst) { mul_tiles_bcast_scalar(cb_delta, cb_scalars, j, 3 * t + 2, dst); });
        pop(cb_delta, Vt);

        reconfig_data_format(cb_delta_beta, cb_kcol);
        matmul_init(cb_kcol, cb_delta_beta, 0);
        passes(cb_outer, kv, [=](uint32_t i, uint32_t dst) { matmul_tiles(cb_kcol, cb_delta_beta, t * Kt + i / Vt, i % Vt, dst); });
        pop(cb_delta_beta, Vt);

        update_state(state, t);
        pop(cb_outer, kv);
        pop(state, kv);  // for t > 0 the row before's new state: the front is now this row's
        wait(cb_newstate, kv);

        reconfig_data_format(cb_newstate, cb_qnorm);
        matmul_init(cb_qnorm, cb_newstate, 0);
        passes<false>(cb_out, Vt, [=](uint32_t j, uint32_t dst) {
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_tiles(cb_qnorm, cb_newstate, t * Kt + k, k * Vt + j, dst);
            }
        });
    }

    if constexpr (T == 1) {
        // One row updates the live row-major state in place: untilize it, one tile row at a time, for the writer.
        pack_untilize_init<Vt, Vt>(cb_newstate, cb_final);
        for (uint32_t tile_row = 0; tile_row < Kt; ++tile_row) {
            reserve(cb_final, Vt);
            pack_untilize_block<Vt, Vt>(cb_newstate, 1, cb_final);
            push(cb_final, Vt);
            pop(cb_newstate, Vt);
        }
        pack_untilize_uninit(cb_final);
    } else {
        pop(cb_newstate, kv);
    }

    pop(cb_q, T * Kt);
    pop(cb_k, T * Kt);
    pop(cb_v, T * Vt);
    pop(cb_g, T);
    pop(cb_beta, T);
    pop(cb_decay_bias, 1);
    pop(cb_decay_scale, 1);
    pop(cb_ones, 1);
    pop(cb_sq, 2 * Kt * T);
    pop(cb_sum, 2 * T);
    pop(cb_scalars, 3 * T);
    pop(cb_decay32, T);
    pop(cb_decay16, T);
    pop(cb_qnorm, Kt * T);
    pop(cb_knorm, Kt * T);
    pop(cb_kcol, Kt * T);
}
