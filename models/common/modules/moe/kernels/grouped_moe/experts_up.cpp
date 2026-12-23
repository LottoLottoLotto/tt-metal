// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// First half of the L1 prefill experts: gate_up [latent, 2*hidden] + weighted SwiGLU -> BF16, kept in L1.
// Same tile math as grouped_expert_batches.cpp. The token rows of each group are read directly from the
// row-major L1 copy of x through the group map and tilized here, so there is no packed copy in DRAM.
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#include "models/common/modules/moe/kernels/grouped_moe/batches.hpp"
#elif defined(COMPILE_FOR_TRISC)
#include <cstdint>
#include "models/demos/deepseek_v3_b1/kernel_includes/tt_metal/include/compute_kernel_api/deepseek_compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "models/common/modules/moe/kernels/grouped_moe/matmul_columns.hpp"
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

constexpr uint32_t cb_rows = 0, cb_x = 1, cb_w = 2, cb_route = 3, cb_h = 4, cb_batch_n = 5, cb_batch_t = 6, cb_meta = 7,
                   cb_map = 8, cb_tail = 9;
constexpr uint32_t latent = get_named_compile_time_arg_val("latent_tiles");
constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden_tiles");
constexpr uint32_t banks = get_named_compile_time_arg_val("banks");
constexpr uint32_t cap = get_named_compile_time_arg_val("max_batch_groups");
constexpr uint32_t strips = get_named_compile_time_arg_val("strips");  // a group's rows are tilized in strips of columns
constexpr uint32_t strip = latent / strips;

// A column pair (gate, up) of weights is one slot of cb_w. NCRISC reads it over NoC 0 except for the last
// `noc1_tiles` tiles, which BRISC reads over NoC 1 (announced through cb_tail): NoC 0 alone cannot carry the DRAM
// bandwidth, and NoC 1 is slower because the responses of four banks share one grid column.
constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("weight_tile_bytes");
constexpr uint32_t noc1_tiles = get_named_compile_time_arg_val("noc1_tiles");
static_assert(noc1_tiles > 0 && noc1_tiles <= latent);

// Neighbouring cores and consecutive columns read from different DRAM banks.
constexpr uint32_t column_of(uint32_t i, uint32_t worker) { return (i + worker) % banks * (hidden / banks) + i / banks; }

void kernel_main() {
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    constexpr uint32_t row_bytes = latent * 64;
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto map_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto meta_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
    constexpr auto h_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
    const uint32_t worker = get_arg_val<uint32_t>(4), workers = get_arg_val<uint32_t>(5);
    const uint32_t max_groups = get_arg_val<uint32_t>(6), meta_bytes = get_arg_val<uint32_t>(7);
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), row_bytes);
    const auto map = TensorAccessor(map_args, get_arg_val<uint32_t>(1), 128);
    const auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(2), meta_bytes);
    const auto h = TensorAccessor(h_args, get_arg_val<uint32_t>(3), hidden * 2048);

    const uint32_t meta_l1 = get_write_ptr(cb_meta), map_l1 = get_write_ptr(cb_map);
    noc_async_read(get_noc_addr(0, meta), meta_l1, meta_bytes);
    noc_async_read_barrier();
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(map_l1);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    uint32_t slot = 0;  // of the two in cb_w

    grouped_moe::for_my_batches<cap>(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1), max_groups, worker, workers,
        [&](uint32_t first, uint32_t n, uint32_t expert, volatile tt_l1_ptr uint32_t* groups) {
            expert = expert < num_experts ? expert : 0;
            grouped_moe::send_batch(cb_batch_n, n, expert);
            grouped_moe::send_batch(cb_batch_t, n, expert);
            cb_reserve_back(cb_route, cap);
            const uint32_t route_l1 = get_write_ptr(cb_route);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t rows = groups[first + i] >> 16;
                noc_async_read(get_noc_addr(first + i, map), map_l1, 128);
                noc_async_read_barrier();
                const auto read_strip = [&](uint32_t s) {
                    constexpr uint32_t bytes = strip * 64;
                    cb_reserve_back(cb_rows, strip);
                    uint32_t dst = get_write_ptr(cb_rows);
                    for (uint32_t r = 0; r < 32; ++r, dst += bytes) {
                        if (r < rows) {
                            noc_async_read(get_noc_addr(grouped_moe::token_of(words[r]), x, s * bytes), dst, bytes);
                        } else {
                            for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
                                noc_async_read(zeros, dst + off, MEM_ZEROS_SIZE);
                            }
                        }
                    }
                };
                read_strip(0);
                // Route weight tile: every row repeats its BF16 weight across the columns.
                auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(route_l1 + i * 2048);
                for (uint32_t r = 0; r < 32; ++r) {
                    const uint32_t weight = r < rows ? grouped_moe::weight_of(words[r]) : 0;
                    const uint32_t pair = weight | (weight << 16);
                    for (uint32_t face = 0; face < 2; ++face) {
                        auto* line = tile + (r / 16) * 256 + face * 128 + (r % 16) * 8;
                        for (uint32_t j = 0; j < 8; ++j) line[j] = pair;
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_rows, strip);
                for (uint32_t s = 1; s < strips; ++s) {
                    read_strip(s);
                    noc_async_read_barrier();
                    cb_push_back(cb_rows, strip);
                }
            }
            cb_push_back(cb_route, cap);

            constexpr uint32_t col_bytes = latent * tile_bytes, per_bank = hidden / banks;
            const uint32_t up = get_arg_val<uint32_t>(8) + (expert * 2 + 1) * per_bank * col_bytes;
            const auto drain = [&](uint32_t i) {  // output column of step i: one tile per group
                cb_wait_front(cb_h, cap);
                const uint32_t src = get_read_ptr(cb_h);
                for (uint32_t g = 0; g < n; ++g) {
                    noc_async_write(src + g * 2048, get_noc_addr(first + g, h, column_of(i, worker) * 2048), 2048);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_h, cap);
            };
            for (uint32_t i = 0; i < hidden; ++i, slot ^= 1) {
                constexpr uint32_t head = (latent - noc1_tiles) * tile_bytes;
                const uint32_t column = column_of(i, worker);
                cb_reserve_back(cb_tail, 1);  // TRISC frees the slot in cb_w before this one
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(column / per_bank, up + column % per_bank * col_bytes + head),
                    get_write_ptr(cb_w) + (2 * slot + 1) * col_bytes + head, noc1_tiles * tile_bytes);
                if (i > 1) drain(i - 2);  // already there: TRISC freed this step's slot after it
                noc_async_read_barrier();
                cb_push_back(cb_tail, 1);
            }
            drain(hidden - 2);
            drain(hidden - 1);
        });
    grouped_moe::send_batch(cb_batch_n, 0, 0);
    grouped_moe::send_batch(cb_batch_t, 0, 0);
    noc_async_write_barrier();

#elif defined(COMPILE_FOR_NCRISC)
    // Resident gate_up per bank and expert: [gate columns of the bank, up columns of the bank].
    constexpr uint32_t col_bytes = latent * tile_bytes;
    constexpr uint32_t per_bank = hidden / banks;
    const uint32_t address = get_arg_val<uint32_t>(0), worker = get_arg_val<uint32_t>(1);
    while (true) {
        cb_wait_front(cb_batch_n, 1);
        auto* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_batch_n));
        const uint32_t n = page[0], expert = page[1];
        cb_pop_front(cb_batch_n, 1);
        if (n == 0) break;
        for (uint32_t i = 0; i < hidden; ++i) {
            cb_reserve_back(cb_w, 2 * latent);
            const uint32_t column = column_of(i, worker), bank = column / per_bank, local = column % per_bank;
            const uint32_t gate = address + (expert * 2 * per_bank + local) * col_bytes;
            const uint32_t dst = get_write_ptr(cb_w);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, gate), dst, col_bytes);
            if constexpr (noc1_tiles < latent) {
                noc_async_read(get_noc_addr_from_bank_id<true>(bank, gate + per_bank * col_bytes), dst + col_bytes,
                               col_bytes - noc1_tiles * tile_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(cb_w, 2 * latent);
        }
    }

#elif defined(COMPILE_FOR_TRISC)
    static_assert(DST_ACCUM_MODE, "grouped expert matmuls require FP32 accumulation");
    deepseek_compute_kernel_init();
    pack_reconfig_data_format<true>(cb_h);
    while (true) {
        cb_wait_front(cb_batch_t, 1);
        const uint32_t n = read_tile_value(cb_batch_t, 0, 0);
        cb_pop_front(cb_batch_t, 1);
        if (n == 0) break;

        compute_kernel_lib::tilize<strip, cb_rows, cb_x>(n * strips);
        if (n < cap) {  // keep the batch at the start of the ring
            cb_reserve_back(cb_x, (cap - n) * latent);
            cb_push_back(cb_x, (cap - n) * latent);
        }

        cb_wait_front(cb_x, cap * latent);
        cb_wait_front(cb_route, cap);
        pack_reconfig_data_format<true>(cb_h);
        PACK(SFPU_UNARY_INIT_FN(silu, sfpu::silu_init, (false)));
        for (uint32_t i = 0; i < hidden; ++i) {
            cb_reserve_back(cb_h, cap);
            cb_wait_front(cb_w, 2 * latent);
            cb_wait_front(cb_tail, 1);
            for (uint32_t g = 0; g < n; ++g) {
                reconfig_data_format<SrcOrder::Reverse, true>(cb_x, cb_w);
                matmul_block_init(cb_x, cb_w, 0, 2, 1, latent);
                UNPACK((grouped_moe::set_in1_stride(cb_w, latent)));
                tile_regs_acquire();
                for (uint32_t k = 0; k < latent; ++k) {  // gate -> DEST 0, up -> DEST 1
                    matmul_block(cb_x, cb_w, g * latent + k, k, 0, 0, 2, 1, latent);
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
                pack_tile<true>(0, cb_h, g);
                tile_regs_release();
            }
            cb_push_back(cb_h, cap);
            cb_pop_front(cb_w, 2 * latent);
            cb_pop_front(cb_tail, 1);
        }
        cb_pop_front(cb_x, cap * latent);
        cb_pop_front(cb_route, cap);
    }
#endif
}
