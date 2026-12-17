// SPDX-License-Identifier: Apache-2.0
// Verify-only copy of chunk_gated_delta_rule recurrent compute (VERIFY_TWO/VERIFY_TOKENS).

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
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_g = 3, cb_beta = 4, cb_state = 5;
constexpr uint32_t cb_decay_bias = 6, cb_decay_scale = 7;
constexpr uint32_t cb_out = 16, cb_final = 17, cb_decayed = 18, cb_vread = 19;
constexpr uint32_t cb_delta = 20, cb_delta_beta = 21, cb_kcol = 22, cb_outer = 23;
constexpr uint32_t cb_newstate = 24, cb_decay = 25, cb_ones = 26, cb_sq = 27;
constexpr uint32_t cb_sum = 28, cb_inv = 29;

inline void wait(uint32_t cb, uint32_t count) { CircularBuffer(cb).wait_front(count); }
inline void pop(uint32_t cb, uint32_t count) { CircularBuffer(cb).pop_front(count); }

void mm(uint32_t a, uint32_t b, uint32_t out, uint32_t Mt, uint32_t Kt, uint32_t Nt) {
    cb_reserve_back(out, Mt * Nt);
    pack_reconfig_data_format(out);
    reconfig_data_format(b, a);
    matmul_init(a, b, 0);
    for (uint32_t m = 0; m < Mt; ++m) {
        for (uint32_t n0 = 0; n0 < Nt; n0 += 4) {
            const uint32_t chunk = (Nt - n0 < 4) ? (Nt - n0) : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < chunk; ++j) {
                for (uint32_t k = 0; k < Kt; ++k) {
                    matmul_tiles(a, b, m * Kt + k, k * Nt + n0 + j, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < chunk; ++j) {
                pack_tile(j, out, m * Nt + n0 + j);
            }
            tile_regs_release();
        }
    }
    cb_push_back(out, Mt * Nt);
}

void ew_decay_add_sfpu_dual(
    uint32_t state_cb, uint32_t decay_f32_cb, uint32_t outer_cb,
    uint32_t out_a, uint32_t out_b, uint32_t count) {
    // Compute decay_f32 * S + outer in full 32-bit IEEE FP32 SFPU and round-to-nearest-even to BF16 once,
    // packing the exact same rounded tile to both out_a (cb_newstate) and out_b (cb_final).
    cb_reserve_back(out_a, count);
    cb_reserve_back(out_b, count);
    pack_reconfig_data_format(out_a);
    for (uint32_t i = 0; i < count; ++i) {
        tile_regs_acquire();
        reconfig_data_format_srca(decay_f32_cb);
        copy_tile_to_dst_init_short(decay_f32_cb);
        copy_tile(decay_f32_cb, 0, 2);
        reconfig_data_format_srca(state_cb);
        copy_tile_to_dst_init_short(state_cb);
        copy_tile(state_cb, i, 0);
        copy_tile(outer_cb, i, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
        typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_a, i);
        pack_tile(0, out_b, i);
        tile_regs_release();
    }
    cb_push_back(out_a, count);
    cb_push_back(out_b, count);
}

void ew(uint32_t a, uint32_t b, uint32_t out, uint32_t count, bool subtract) {
    cb_reserve_back(out, count);
    pack_reconfig_data_format(out);
    reconfig_data_format(a, b);
    if (subtract) {
        sub_tiles_init(a, b);
    } else {
        add_tiles_init(a, b);
    }
    for (uint32_t i0 = 0; i0 < count; i0 += 4) {
        const uint32_t chunk = (count - i0 < 4) ? (count - i0) : 4;
        tile_regs_acquire();
        for (uint32_t j = 0; j < chunk; ++j) {
            if (subtract) {
                sub_tiles(a, b, i0 + j, i0 + j, j);
            } else {
                add_tiles(a, b, i0 + j, i0 + j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < chunk; ++j) {
            pack_tile(j, out, i0 + j);
        }
        tile_regs_release();
    }
    cb_push_back(out, count);
}

void scalar_mul(uint32_t a, uint32_t scalar, uint32_t out, uint32_t count) {
    cb_reserve_back(out, count);
    pack_reconfig_data_format(out);
    reconfig_data_format(a, scalar);
    mul_tiles_bcast_scalar_init_short(a, scalar);
    for (uint32_t i0 = 0; i0 < count; i0 += 4) {
        const uint32_t chunk = (count - i0 < 4) ? (count - i0) : 4;
        tile_regs_acquire();
        for (uint32_t j = 0; j < chunk; ++j) {
            mul_tiles_bcast_scalar(a, scalar, i0 + j, 0, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < chunk; ++j) {
            pack_tile(j, out, i0 + j);
        }
        tile_regs_release();
    }
    cb_push_back(out, count);
}

void exp_one(uint32_t in, uint32_t out) {
    cb_reserve_back(out, 1);
    pack_reconfig_data_format(out);
    reconfig_data_format_srca(in);
    copy_tile_to_dst_init_short(in);
    exp_tile_init();
    tile_regs_acquire();
    copy_tile(in, 0, 0);
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out, 0);
    tile_regs_release();
    cb_push_back(out, 1);
}

void multiply_tiles(uint32_t a, uint32_t b, uint32_t out, uint32_t count) {
    cb_reserve_back(out, count);
    pack_reconfig_data_format(out);
    reconfig_data_format(a, b);
    mul_tiles_init(a, b);
    for (uint32_t i0 = 0; i0 < count; i0 += 4) {
        const uint32_t chunk = (count - i0 < 4) ? (count - i0) : 4;
        tile_regs_acquire();
        for (uint32_t j = 0; j < chunk; ++j) {
            mul_tiles(a, b, i0 + j, i0 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < chunk; ++j) {
            pack_tile(j, out, i0 + j);
        }
        tile_regs_release();
    }
    cb_push_back(out, count);
}

void rowsum_k(uint32_t in, uint32_t out, uint32_t Kt) {
    cb_reserve_back(out, 1);
    pack_reconfig_data_format(out);
    reconfig_data_format(cb_ones, in);
    matmul_init(in, cb_ones, 0);
    tile_regs_acquire();
    for (uint32_t k = 0; k < Kt; ++k) {
        matmul_tiles(in, cb_ones, k, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out, 0);
    tile_regs_release();
    cb_push_back(out, 1);
}

void inverse_norm(
    uint32_t in, uint32_t out, uint32_t eps_bits, uint32_t scale_bits, bool apply_scale) {
    cb_reserve_back(out, 1);
    pack_reconfig_data_format(out);
    reconfig_data_format_srca(in);
    copy_tile_to_dst_init_short(in);
    tile_regs_acquire();
    copy_tile(in, 0, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    if (apply_scale) {
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scale_bits);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out, 0);
    tile_regs_release();
    cb_push_back(out, 1);
}

void sigmoid_one(uint32_t in, uint32_t out) {
    cb_reserve_back(out, 1);
    pack_reconfig_data_format(out);
    reconfig_data_format_srca(in);
    copy_tile_to_dst_init_short(in);
    sigmoid_tile_init();
    tile_regs_acquire();
    copy_tile(in, 0, 0);
    sigmoid_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out, 0);
    tile_regs_release();
    cb_push_back(out, 1);
}

void softplus_one(uint32_t in, uint32_t out) {
    cb_reserve_back(out, 1);
    pack_reconfig_data_format(out);
    reconfig_data_format_srca(in);
    copy_tile_to_dst_init_short(in);
    softplus_tile_init();
    tile_regs_acquire();
    copy_tile(in, 0, 0);
    softplus_tile(0, 0x3F800000u, 0x3F800000u, 0x41A00000u);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out, 0);
    tile_regs_release();
    cb_push_back(out, 1);
}

// Row-wise L2 normalization of up to 32 rows at once: identical per-row arithmetic to
// normalize() (row sums by the ones matmul fill every column; each row is scaled by
// its own column-0 inverse instead of element (0, 0)).
void normalize_rows(
    uint32_t in, uint32_t out, uint32_t Kt, uint32_t eps_bits, uint32_t scale_bits, bool apply_scale) {
    multiply_tiles(in, in, cb_sq, Kt);
    wait(cb_sq, Kt);
    rowsum_k(cb_sq, cb_sum, Kt);
    wait(cb_sum, 1);
    pop(cb_sq, Kt);
    inverse_norm(cb_sum, cb_inv, eps_bits, scale_bits, apply_scale);
    wait(cb_inv, 1);
    pop(cb_sum, 1);
    cb_reserve_back(out, Kt);
    pack_reconfig_data_format(out);
    reconfig_data_format(in, cb_inv);
    mul_bcast_cols_init_short(in, cb_inv);
    for (uint32_t i = 0; i < Kt; ++i) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(in, cb_inv, i, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out, i);
        tile_regs_release();
    }
    cb_push_back(out, Kt);
    pop(cb_inv, 1);
    pop(in, Kt);
}

}  // namespace

constexpr uint32_t cb_qall = 8, cb_kall = 9, cb_qnall = 10, cb_knall = 11;
constexpr uint32_t cb_gall = 13, cb_ball = 14, cb_biasall = 15, cb_dall = 30, cb_sall = 31;

void kernel_main() {
#ifdef VERIFY_TOKENS
    constexpr uint32_t num_tokens = VERIFY_TOKENS;
    static_assert(num_tokens >= 2 && num_tokens <= 32);
#else
    constexpr uint32_t num_tokens = 2;
#endif
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Vt = get_compile_time_arg_val(1);
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(3);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(4);
    constexpr uint32_t kv = Kt * Vt;
    compute_kernel_hw_startup(cb_q, cb_k, cb_out);

    // All rows' q/k are normalized once; the reader hands row t back in row 0 of
    // cb_q/cb_k for token t. This runs before the state wait: the reader publishes
    // the state only after it has received these normalized rows.
    wait(cb_ones, 1);
    wait(cb_qall, Kt);
    normalize_rows(cb_qall, cb_qnall, Kt, EPS_BITS, SCALE_BITS, true);
    wait(cb_kall, Kt);
    normalize_rows(cb_kall, cb_knall, Kt, EPS_BITS, SCALE_BITS, false);
    // Decay exp(softplus(g + bias) * scale) and sigmoid(beta) for every row at once
    // (row t, column 0 per token; elementwise ops, the same per-element arithmetic).
    // The reader hands row t's values back at (0, 0) of cb_g / cb_beta.
    wait(cb_decay_bias, 1);
    wait(cb_decay_scale, 1);
    wait(cb_gall, 1);
    wait(cb_biasall, 1);
    // Compute exp(softplus(g + bias) * scale) in a single FP32 DST pass into Float32 cb_dall.
    cb_reserve_back(cb_dall, 1);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_gall);
    copy_tile_to_dst_init_short(cb_gall);
    copy_tile(cb_gall, 0, 0);
    copy_tile(cb_biasall, 0, 1);
    reconfig_data_format_srca(cb_decay_scale);
    unary_bcast_init<BroadcastType::SCALAR>(cb_decay_scale, cb_dall);
    unary_bcast<BroadcastType::SCALAR>(cb_decay_scale, 0, 2);
    unary_bcast_uninit<BroadcastType::SCALAR>(cb_decay_scale);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    softplus_tile_init();
    softplus_tile(0, 0x3F800000u, 0x3F800000u, 0x41A00000u);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    exp_tile_init<false, false>();
    exp_tile<false, false>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_dall);
    pack_tile(0, cb_dall, 0);
    tile_regs_release();
    cb_push_back(cb_dall, 1);
    pop(cb_gall, 1);
    pop(cb_biasall, 1);
    wait(cb_ball, 1);
    sigmoid_one(cb_ball, cb_sall);
    pop(cb_ball, 1);
#if !defined(BATCHED_USERS) && !defined(GROUP_ROWS)
    wait(cb_state, kv);
#endif

    uint32_t current_state = cb_state;
    for (uint32_t token = 0; token < num_tokens; ++token) {
        #ifdef TREE_FORK_POSITION
        if (token == 8) {
            pop(current_state, kv);
            wait(cb_state, kv);
            current_state = cb_state;
        }
        #endif
        #ifdef BATCHED_USERS
        // Every row is a different user: the reader has loaded this row's own state.
        wait(cb_state, kv);
        current_state = cb_state;
        #endif
        wait(cb_q, Kt);
        wait(cb_k, Kt);
        wait(cb_v, Vt);
        wait(cb_g, 1);
        wait(cb_decay, 1);
        wait(cb_beta, 1);
        #ifdef GROUP_ROWS
        // Reader flags (word 8 of this row's cb_g tile): bit 0 the row starts a group from the
        // state the reader loaded, bit 1 the next row continues this row's group.
        const uint32_t row_flags = read_tile_value(cb_g, 0, 8);
        if (row_flags & 1) {
            wait(cb_state, kv);
            current_state = cb_state;
        }
        #endif
        // cb_g carries this row's BF16 decay (for v_read), cb_decay its FP32 decay tile.
        scalar_mul(current_state, cb_g, cb_decayed, kv);
        wait(cb_decayed, kv);
        // current_state is kept alive until ew_decay_add_sfpu_dual (cb_newstate is double-buffered).

        mm(cb_k, cb_decayed, cb_vread, 1, Kt, Vt);
        wait(cb_vread, Vt);
        ew(cb_v, cb_vread, cb_delta, Vt, true);
        wait(cb_delta, Vt);
        scalar_mul(cb_delta, cb_beta, cb_delta_beta, Vt);
        wait(cb_delta_beta, Vt);

        cb_reserve_back(cb_kcol, Kt);
        pack_reconfig_data_format(cb_kcol);
        reconfig_data_format_srca(cb_k);
        transpose_init(cb_k);
        for (uint32_t k0 = 0; k0 < Kt; k0 += 4) {
            const uint32_t chunk = (Kt - k0 < 4) ? (Kt - k0) : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < chunk; ++j) {
                transpose_tile(cb_k, k0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < chunk; ++j) {
                pack_tile(j, cb_kcol, k0 + j);
            }
            tile_regs_release();
        }
        cb_push_back(cb_kcol, Kt);
        wait(cb_kcol, Kt);

        mm(cb_kcol, cb_delta_beta, cb_outer, Kt, 1, Vt);
        wait(cb_outer, kv);
        // newstate = decay_f32 * current_state + outer in FP32 SFPU, rounded once to BF16 and
        // packed twice: the double-buffered next-row input and the candidate for the writer.
        ew_decay_add_sfpu_dual(current_state, cb_decay, cb_outer, cb_newstate, cb_final, kv);
        pop(current_state, kv);
        wait(cb_newstate, kv);
        mm(cb_q, cb_newstate, cb_out, 1, Kt, Vt);

        pop(cb_q, Kt);
        pop(cb_k, Kt);
        pop(cb_v, Vt);
        pop(cb_g, 1);
        pop(cb_decay, 1);
        pop(cb_beta, 1);
        pop(cb_decayed, kv);
        pop(cb_vread, Vt);
        pop(cb_delta, Vt);
        pop(cb_delta_beta, Vt);
        pop(cb_kcol, Kt);
        pop(cb_outer, kv);

#ifdef BATCHED_USERS
        // The writer stores cb_final to this row's user; nothing carries to the next row.
        pop(cb_newstate, kv);
#elif defined(GROUP_ROWS)
        if (row_flags & 2) {
            current_state = cb_newstate;
        } else {
            pop(cb_newstate, kv);
        }
#else
        if (token + 1 < num_tokens) {
            // Keep the rounded state as the next row's input; cb_final has
            // already received the independent candidate consumed by the writer.
            current_state = cb_newstate;
        } else {
            pop(cb_newstate, kv);
        }
#endif
    }

    pop(cb_decay_bias, 1);
    pop(cb_decay_scale, 1);
    pop(cb_ones, 1);
}
