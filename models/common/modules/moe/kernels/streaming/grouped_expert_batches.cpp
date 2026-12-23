// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Routed + shared SwiGLU experts for prefill: one weight read per batch of token groups (QWEN4_EXPERT_BATCH).
// Adapted from Lottolabs' nemochonk_expert_batches.cpp to Qwen4's bank-shuffled BFP4 gate/up + SwiGLU + down layout.
//
// A batch is up to `cap` consecutive 32-row groups of one expert. One core runs the whole batch:
//   gate_up [latent, 2*hidden] + weighted SwiGLU -> BF16 kept in L1 (cb_h) -> down [hidden, latent] -> FP32 output.
// Every output tile executes the exact same LoFi + FP32 DEST + pack-thread SFPU sequence as grouped_experts_kernel.cpp,
// so outputs are bit-identical (max_abs == 0.0) while eliminating intermediate DRAM traffic and 8x input re-reads.
//
// With `rows_out` (QWEN4_EXPERT_ROWS) the FP32 output is untilized in L1 and written row-major in blocks of 4 columns,
// allowing grouped_combine to read token rows directly with zero DRAM untilize.
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#elif defined(COMPILE_FOR_TRISC)
#include <cstdint>
#include "models/demos/deepseek_v3_b1/kernel_includes/tt_metal/include/compute_kernel_api/deepseek_compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#endif
#include "models/common/modules/moe/kernels/streaming/experts_matmul.hpp"

#if defined(COMPILE_FOR_TRISC) && defined(TRISC_PACK)
namespace ckernel::sfpu {
// Exact same 8-slot pack-thread SwiGLU as grouped_experts_kernel.cpp.
inline void calculate_grouped_swiglu(const uint dst_gate, const uint dst_up, const uint dst_out) {
#pragma GCC unroll 8
    for (int slot = 0; slot < 8; ++slot) {
        const sfpi::vFloat gate = sfpi::dst_reg[dst_gate * 32];
        const sfpi::vFloat up = sfpi::dst_reg[dst_up * 32];
        const sfpi::vFloat weight = sfpi::dst_reg[(dst_gate + 2) * 32];
        sfpi::dst_reg[dst_out * 32] = gate * _sfpu_sigmoid_<true>(gate) * up * weight;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

constexpr uint32_t cb_x = 0, cb_w = 1, cb_batch_n = 2, cb_batch_t = 3, cb_y = 4, cb_route = 5, cb_h = 6, cb_meta = 7,
                   cb_block = 8;

constexpr uint32_t latent = get_named_compile_time_arg_val("latent_tiles");
constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden_tiles");
constexpr uint32_t banks = get_named_compile_time_arg_val("banks");
constexpr uint32_t cap = get_named_compile_time_arg_val("max_batch_groups");
constexpr uint32_t max_groups_ct = get_named_compile_time_arg_val("max_groups_ct");
constexpr bool rows_out = get_named_compile_time_arg_val("rows_out") != 0;
constexpr uint32_t block_columns = 4;  // FP32 DEST capacity and `chunk` of grouped_combine
static_assert(!rows_out || latent % block_columns == 0);

// Neighbouring cores and consecutive columns read from different DRAM banks.
constexpr uint32_t column_of(uint32_t i, uint32_t worker, uint32_t columns) {
    return (i + worker) % banks * (columns / banks) + i / banks;
}
constexpr uint32_t w1_column(uint32_t i, uint32_t worker) { return column_of(i, worker, hidden); }
constexpr uint32_t w2_column(uint32_t i, uint32_t worker) {
    return rows_out ? (i / block_columns + worker) % (latent / block_columns) * block_columns + i % block_columns
                    : column_of(i, worker, latent);
}

void kernel_main() {
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    constexpr uint32_t meta_bytes_ct = get_named_compile_time_arg_val("max_metadata_bytes_ct");
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto meta_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
    constexpr auto route_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    const uint32_t worker = get_arg_val<uint32_t>(4);
    const uint32_t workers = get_arg_val<uint32_t>(5);
    const uint32_t rt_max_groups = get_arg_val<uint32_t>(6);
    const uint32_t rt_meta_bytes = get_arg_val<uint32_t>(7);
    const uint32_t max_groups = rt_max_groups <= max_groups_ct ? rt_max_groups : max_groups_ct;
    const uint32_t meta_bytes = rt_meta_bytes <= meta_bytes_ct ? rt_meta_bytes : meta_bytes_ct;
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), 2048);
    const auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(1), rt_meta_bytes);
    const auto y = TensorAccessor(y_args, get_arg_val<uint32_t>(2), rows_out ? block_columns * 4096 : 4096);
    const auto route = TensorAccessor(route_args, get_arg_val<uint32_t>(3), 2048);

    const uint32_t meta_l1 = get_write_ptr(cb_meta);
    noc_async_read(get_noc_addr(0, meta), meta_l1, meta_bytes);
    noc_async_read_barrier();
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1);
    const uint32_t raw_count = words[0];
    const uint32_t count = raw_count <= max_groups ? raw_count : max_groups;
    auto* experts = words + 1;

    const auto batch_size = [&](uint32_t first) {
        uint32_t n = 1;
        while (n < cap && first + n < count && experts[first + n] == experts[first]) ++n;
        return n;
    };
    // Rank batches largest-first and deal snake-order across all workers (eliminates Zipfian stragglers).
    uint32_t next_rank[cap + 1] = {};
    for (uint32_t g = 0; g < count;) {
        const uint32_t n = batch_size(g);
        ++next_rank[n];
        g += n;
    }
    for (uint32_t n = cap, rank = 0; n > 0; --n) {
        const uint32_t batches = next_rank[n];
        next_rank[n] = rank;
        rank += batches;
    }

    const auto send_batch = [](uint32_t cb, uint32_t n, uint32_t expert) {
        cb_reserve_back(cb, 1);
        auto* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
        page[0] = n;
        page[1] = expert;
        cb_push_back(cb, 1);
    };

    for (uint32_t g = 0; g < count;) {
        const uint32_t first = g;
        const uint32_t n = batch_size(first);
        g += n;
        const uint32_t rank = next_rank[n]++;
        const uint32_t round = rank / workers, slot = rank % workers;
        if (((round & 1) ? workers - 1 - slot : slot) != worker) continue;

        const uint32_t expert = experts[first] < num_experts ? experts[first] : 0;
        send_batch(cb_batch_n, n, expert);
        send_batch(cb_batch_t, n, expert);

        cb_reserve_back(cb_x, cap * latent);
        cb_reserve_back(cb_route, cap);
        const uint32_t x_l1 = get_write_ptr(cb_x), route_l1 = get_write_ptr(cb_route);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t k = 0; k < latent; ++k) {
                noc_async_read(get_noc_addr((first + i) * latent + k, x), x_l1 + (i * latent + k) * 2048, 2048);
            }
            noc_async_read(get_noc_addr(first + i, route), route_l1 + i * 2048, 2048);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, cap * latent);
        cb_push_back(cb_route, cap);

        if constexpr (rows_out) {
            constexpr uint32_t blocks = latent / block_columns;
            for (uint32_t i = 0; i < blocks; ++i) {
                const uint32_t block = w2_column(i * block_columns, worker) / block_columns;
                for (uint32_t r = 0; r < cap; ++r) {
                    cb_wait_front(cb_y, block_columns);
                    if (r < n) {
                        noc_async_write(get_read_ptr(cb_y), get_noc_addr((first + r) * blocks + block, y),
                                        block_columns * 4096);
                        noc_async_writes_flushed();
                    }
                    cb_pop_front(cb_y, block_columns);
                }
            }
            continue;
        }
        for (uint32_t i = 0; i < latent; ++i) {
            const uint32_t column = w2_column(i, worker);
            cb_wait_front(cb_y, cap);
            const uint32_t y_l1 = get_read_ptr(cb_y);
            for (uint32_t r = 0; r < n; ++r) {
                noc_async_write(y_l1 + r * 4096, get_noc_addr((first + r) * latent + column, y), 4096);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_y, cap);
        }
    }
    send_batch(cb_batch_n, 0, 0);
    send_batch(cb_batch_t, 0, 0);
    noc_async_write_barrier();

#elif defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("weight_tile_bytes");
    const uint32_t w1_addr = get_arg_val<uint32_t>(0);
    const uint32_t w2_addr = get_arg_val<uint32_t>(1);
    const uint32_t worker = get_arg_val<uint32_t>(2);

    // Resident gate_up per bank stores [gate0, ..., gate_{P-1}, up0, ..., up_{P-1}] where P = hidden / banks.
    // Stream paired (gate, up) columns of `latent` tiles each into cb_w (2 * latent tiles per push).
    const auto stream_gate_up = [&](uint32_t expert) {
        constexpr uint32_t col_bytes = latent * tile_bytes;
        constexpr uint32_t per_bank = hidden / banks;
        for (uint32_t i = 0; i < hidden; ++i) {
            cb_reserve_back(cb_w, 2 * latent);
            const uint32_t col = w1_column(i, worker);
            const uint32_t bank = col / per_bank;
            const uint32_t local_col = col % per_bank;
            const uint32_t gate_off = (expert * (2 * per_bank) + local_col) * col_bytes;
            const uint32_t up_off = (expert * (2 * per_bank) + per_bank + local_col) * col_bytes;
            const uint32_t dst = get_write_ptr(cb_w);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, w1_addr + gate_off), dst, col_bytes);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, w1_addr + up_off), dst + col_bytes, col_bytes);
            noc_async_read_barrier();
            cb_push_back(cb_w, 2 * latent);
        }
    };

    const auto stream_down = [&](uint32_t expert) {
        constexpr uint32_t col_bytes = hidden * tile_bytes;
        constexpr uint32_t per_bank = latent / banks;
        for (uint32_t i = 0; i < latent; ++i) {
            cb_reserve_back(cb_w, hidden);
            const uint32_t col = w2_column(i, worker);
            const uint32_t bank = col / per_bank;
            const uint32_t local_col = col % per_bank;
            const uint32_t off = (expert * per_bank + local_col) * col_bytes;
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, w2_addr + off), get_write_ptr(cb_w), col_bytes);
            noc_async_read_barrier();
            cb_push_back(cb_w, hidden);
        }
    };

    for (uint32_t b = 0; b <= max_groups_ct; ++b) {
        cb_wait_front(cb_batch_n, 1);
        auto* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_batch_n));
        const uint32_t n = page[0], expert = page[1];
        cb_pop_front(cb_batch_n, 1);
        if (n == 0) break;
        stream_gate_up(expert);
        stream_down(expert);
    }

#elif defined(COMPILE_FOR_TRISC)
    static_assert(DST_ACCUM_MODE, "grouped expert matmuls require FP32 accumulation");
    const uint32_t worker = get_arg_val<uint32_t>(0);
    deepseek_compute_kernel_init();
    pack_reconfig_data_format<true>(cb_h);
    if constexpr (!rows_out) {
        PACK(SFPU_UNARY_INIT_FN(silu, sfpu::silu_init, (false)));
    }

    for (uint32_t b = 0; b <= max_groups_ct; ++b) {
        cb_wait_front(cb_batch_t, 1);
        const uint32_t n = read_tile_value(cb_batch_t, 0, 0);
        cb_pop_front(cb_batch_t, 1);
        if (n == 0) break;

        // 1. gate_up + weighted SwiGLU -> BF16 cb_h[group][column]
        cb_wait_front(cb_x, cap * latent);
        cb_wait_front(cb_route, cap);
        cb_reserve_back(cb_h, cap * hidden);
        pack_reconfig_data_format<true>(cb_h);
        if constexpr (rows_out) {
            PACK(SFPU_UNARY_INIT_FN(silu, sfpu::silu_init, (false)));
        }
        for (uint32_t i = 0; i < hidden; ++i) {
            const uint32_t column = w1_column(i, worker);
            cb_wait_front(cb_w, 2 * latent);
            for (uint32_t g = 0; g < n; ++g) {
                reconfig_data_format<SrcOrder::Reverse, true>(cb_x, cb_w);
                matmul_init(cb_x, cb_w, false);
                tile_regs_acquire();
                for (uint32_t k = 0; k < latent; ++k) {
                    matmul_tiles(cb_x, cb_w, g * latent + k, k, 0);
                }
                for (uint32_t k = 0; k < latent; ++k) {
                    matmul_tiles(cb_x, cb_w, g * latent + k, latent + k, 1);
                }
                reconfig_data_format(cb_route, cb_route);
                copy_tile_init(cb_route);
                copy_tile(cb_route, g, 2);
                tile_regs_commit();
                PACK(TTI_SEMWAIT(
                    p_stall::STALL_TDMA | p_stall::STALL_CFG,
                    semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
                PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                PACK((_llk_math_eltwise_binary_sfpu_params_(
                    ckernel::sfpu::calculate_grouped_swiglu, 0, 1, 0, VectorMode::RC)));
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                pack_tile<true>(0, cb_h, g * hidden + column);
                tile_regs_release();
            }
            cb_pop_front(cb_w, 2 * latent);
        }
        cb_push_back(cb_h, cap * hidden);
        cb_pop_front(cb_x, cap * latent);
        cb_pop_front(cb_route, cap);

        // 2. down -> FP32 output (tiled cb_y or block-untilized row-major cb_y via cb_block)
        cb_wait_front(cb_h, cap * hidden);
        constexpr uint32_t cb_w2 = rows_out ? cb_block : cb_y;
        constexpr uint32_t step = rows_out ? block_columns : 1;
        pack_reconfig_data_format<true>(cb_w2);
        if constexpr (!rows_out) {
            reconfig_data_format<SrcOrder::Reverse, true>(cb_h, cb_w);
            matmul_init(cb_h, cb_w, false);
        }
        for (uint32_t i = 0; i < latent; ++i) {
            cb_wait_front(cb_w, hidden);
            if (i % step == 0) {
                if constexpr (rows_out) {
                    reconfig_data_format<SrcOrder::Reverse, true>(cb_h, cb_w);
                    pack_reconfig_data_format<true>(cb_w2);
                    matmul_init(cb_h, cb_w, false);
                }
                cb_reserve_back(cb_w2, cap * step);
            }
            for (uint32_t g = 0; g < n; ++g) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < hidden; ++k) {
                    matmul_tiles(cb_h, cb_w, g * hidden + k, k, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, cb_w2, g * step + i % step);
                tile_regs_release();
            }
            cb_pop_front(cb_w, hidden);
            if (i % step == step - 1) {
                cb_push_back(cb_w2, cap * step);
                if constexpr (rows_out) {
                    compute_kernel_lib::untilize<block_columns, cb_block, cb_y>(cap);
                }
            }
        }
        cb_pop_front(cb_h, cap * hidden);
    }
#endif
}
