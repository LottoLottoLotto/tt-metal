// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// Second half of the L1 prefill experts: down [hidden, latent] for the output columns of one phase.
// Same tile math as grouped_expert_batches.cpp (FP32 output, untilized in L1). Every token row segment is
// written straight to its place in the reduction buffer: page (tile row, block, slot) = [row][block columns] FP32.
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#include "models/common/modules/moe/kernels/grouped_moe/batches.hpp"
#elif defined(COMPILE_FOR_TRISC)
#include <cstdint>
#include "models/demos/deepseek_v3_b1/kernel_includes/tt_metal/include/compute_kernel_api/deepseek_compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#endif

constexpr uint32_t cb_h = 0, cb_w = 1, cb_block = 2, cb_y = 3, cb_batch_n = 5, cb_batch_t = 6, cb_meta = 7, cb_map = 8;
constexpr uint32_t latent = get_named_compile_time_arg_val("latent_tiles");
constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden_tiles");
constexpr uint32_t banks = get_named_compile_time_arg_val("banks");
constexpr uint32_t cap = get_named_compile_time_arg_val("max_batch_groups");
constexpr uint32_t phases = get_named_compile_time_arg_val("phases");
constexpr uint32_t block_columns = get_named_compile_time_arg_val("block_columns");  // <= 4, FP32 DEST capacity
// Phase p owns the column blocks b * phases + p, so each phase spreads its reads over all banks.
constexpr uint32_t blocks = latent / block_columns / phases;
static_assert(block_columns <= 4 && latent == block_columns * phases * blocks && blocks % banks == 0);

void kernel_main() {
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    constexpr uint32_t selected = get_named_compile_time_arg_val("selected");
    constexpr uint32_t segment = block_columns * 32 * 4;
    constexpr auto h_args = TensorAccessorArgs<0>();
    constexpr auto map_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto meta_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
    const uint32_t worker = get_arg_val<uint32_t>(4), workers = get_arg_val<uint32_t>(5);
    const uint32_t max_groups = get_arg_val<uint32_t>(6), meta_bytes = get_arg_val<uint32_t>(7);
    const auto h = TensorAccessor(h_args, get_arg_val<uint32_t>(0), hidden * 2048);
    const auto map = TensorAccessor(map_args, get_arg_val<uint32_t>(1), 128);
    const auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(2), meta_bytes);
    const auto y = TensorAccessor(y_args, get_arg_val<uint32_t>(3), 32 * segment);

    const uint32_t meta_l1 = get_write_ptr(cb_meta), map_l1 = get_write_ptr(cb_map);
    noc_async_read(get_noc_addr(0, meta), meta_l1, meta_bytes);
    noc_async_read_barrier();
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(map_l1);

    grouped_moe::for_my_batches<cap>(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1), max_groups, worker, workers,
        [&](uint32_t first, uint32_t n, uint32_t expert, volatile tt_l1_ptr uint32_t* groups) {
            expert = expert < num_experts ? expert : 0;
            grouped_moe::send_batch(cb_batch_n, n, expert);
            cb_reserve_back(cb_h, cap * hidden);
            const uint32_t dst = get_write_ptr(cb_h);
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_read(get_noc_addr(first + i, h), dst + i * hidden * 2048, hidden * 2048);
                noc_async_read(get_noc_addr(first + i, map), map_l1 + i * 128, 128);
            }
            noc_async_read_barrier();
            cb_push_back(cb_h, cap * hidden);
            grouped_moe::send_batch(cb_batch_t, n, expert);

            for (uint32_t i = 0; i < blocks; ++i) {
                const uint32_t block = (i + worker) % blocks;
                for (uint32_t g = 0; g < n; ++g) {
                    const uint32_t rows = groups[first + g] >> 16;
                    cb_wait_front(cb_y, block_columns);
                    const uint32_t src = get_read_ptr(cb_y);
                    for (uint32_t r = 0; r < rows; ++r) {
                        const uint32_t word = words[g * 32 + r], token = grouped_moe::token_of(word);
                        noc_async_write(
                            src + r * segment,
                            get_noc_addr((token / 32 * blocks + block) * selected + grouped_moe::slot_of(word), y,
                                         token % 32 * segment),
                            segment);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_y, block_columns);
                }
            }
        });
    grouped_moe::send_batch(cb_batch_n, 0, 0);
    grouped_moe::send_batch(cb_batch_t, 0, 0);
    noc_async_write_barrier();

#elif defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t col_bytes = hidden * get_named_compile_time_arg_val("weight_tile_bytes");
    constexpr uint32_t per_bank = latent / banks;
    const uint32_t address = get_arg_val<uint32_t>(0), worker = get_arg_val<uint32_t>(1), phase = get_arg_val<uint32_t>(2);
    while (true) {
        cb_wait_front(cb_batch_n, 1);
        auto* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_batch_n));
        const uint32_t n = page[0], expert = page[1];
        cb_pop_front(cb_batch_n, 1);
        if (n == 0) break;
        for (uint32_t i = 0; i < blocks; ++i) {
            // The columns of one block are contiguous in one bank: one read per block.
            const uint32_t column = ((i + worker) % blocks * phases + phase) * block_columns;
            const uint32_t offset = (expert * per_bank + column % per_bank) * col_bytes;
            cb_reserve_back(cb_w, block_columns * hidden);
            noc_async_read(get_noc_addr_from_bank_id<true>(column / per_bank, address + offset), get_write_ptr(cb_w),
                           block_columns * col_bytes);
            noc_async_read_barrier();
            cb_push_back(cb_w, block_columns * hidden);
        }
    }

#elif defined(COMPILE_FOR_TRISC)
    static_assert(DST_ACCUM_MODE, "grouped expert matmuls require FP32 accumulation");
    deepseek_compute_kernel_init();
    while (true) {
        cb_wait_front(cb_batch_t, 1);
        const uint32_t n = read_tile_value(cb_batch_t, 0, 0);
        cb_pop_front(cb_batch_t, 1);
        if (n == 0) break;
        cb_wait_front(cb_h, cap * hidden);
        for (uint32_t i = 0; i < blocks; ++i) {
            reconfig_data_format<SrcOrder::Reverse, true>(cb_h, cb_w);
            pack_reconfig_data_format<true>(cb_block);
            matmul_init(cb_h, cb_w, false);
            cb_reserve_back(cb_block, cap * block_columns);
            for (uint32_t c = 0; c < block_columns; ++c) {
                cb_wait_front(cb_w, hidden);
                for (uint32_t g = 0; g < n; ++g) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < hidden; ++k) matmul_tiles(cb_h, cb_w, g * hidden + k, k, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0, cb_block, g * block_columns + c);
                    tile_regs_release();
                }
                cb_pop_front(cb_w, hidden);
            }
            cb_push_back(cb_block, cap * block_columns);
            compute_kernel_lib::untilize<block_columns, cb_block, cb_y>(n);
            if (n < cap) {  // keep the next block at the start of the ring
                cb_wait_front(cb_block, (cap - n) * block_columns);
                cb_pop_front(cb_block, (cap - n) * block_columns);
            }
        }
        cb_pop_front(cb_h, cap * hidden);
    }
#endif
}
