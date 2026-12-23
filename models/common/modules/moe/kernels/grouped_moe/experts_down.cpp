// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// Second half of the L1 prefill experts: down [hidden, latent] for the output columns of one phase.
// Same tile math as grouped_expert_batches.cpp (FP32 output, untilized in L1). Every token row segment is written
// straight to its place in the reduction buffer, in the L1 of the core that will sum it: item (tile row, block) lies
// on core item % cores as page item / cores, laid out [slot][row][block columns] FP32.
// These writes bound the stage, so BRISC and NCRISC share them: output (block step i, group g) goes through
// cb_y0 to BRISC if i + g is even, else through cb_y1 to NCRISC. They share the weight reads too: NCRISC reads each
// block of columns over NoC 0 except for the last `noc1_tiles` tiles, which BRISC reads over NoC 1 (cb_tail).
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
#include "api/compute/pack_untilize.h"
#include "models/common/modules/moe/kernels/grouped_moe/matmul_columns.hpp"
#endif

constexpr uint32_t cb_h = 0, cb_w = 1, cb_y0 = 2, cb_y1 = 3, cb_places = 4, cb_batch_n = 5, cb_batch_t = 6, cb_meta = 7,
                   cb_map = 8, cb_tail = 9;
constexpr uint32_t latent = get_named_compile_time_arg_val("latent_tiles");
constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden_tiles");
constexpr uint32_t banks = get_named_compile_time_arg_val("banks");
constexpr uint32_t cap = get_named_compile_time_arg_val("max_batch_groups");
constexpr uint32_t phases = get_named_compile_time_arg_val("phases");
constexpr uint32_t block_columns = get_named_compile_time_arg_val("block_columns");  // <= 4, FP32 DEST capacity
// Phase p owns the column blocks b * phases + p, so each phase spreads its reads over all banks.
constexpr uint32_t blocks = latent / block_columns / phases;
static_assert(block_columns <= 4 && latent == block_columns * phases * blocks && blocks % banks == 0);

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("weight_tile_bytes");
constexpr uint32_t block_tiles = block_columns * hidden, noc1_tiles = get_named_compile_time_arg_val("noc1_tiles");
constexpr uint32_t head_bytes = (block_tiles - noc1_tiles) * tile_bytes;
static_assert(noc1_tiles > 0 && noc1_tiles < block_tiles);

// The weight columns of one block are contiguous in one bank.
inline uint64_t block_address(uint32_t weights, uint32_t expert, uint32_t block, uint32_t phase, uint32_t offset) {
    constexpr uint32_t per_bank = latent / banks;
    const uint32_t column = (block * phases + phase) * block_columns;
    return get_noc_addr_from_bank_id<true>(
        column / per_bank, weights + (expert * per_bank + column % per_bank) * hidden * tile_bytes + offset);
}

constexpr uint32_t selected = get_named_compile_time_arg_val("selected");
constexpr uint32_t cores = get_named_compile_time_arg_val("cores");
constexpr uint32_t segment = block_columns * 32 * 4, page_bytes = selected * 32 * segment;
static_assert(blocks <= cores && cores < 256);

// Writes the outputs of this RISC-V. `places` holds, per group and row, core << 24 | L1 address in column block 0.
class Scatter {
public:
    Scatter() {
        for (uint32_t i = 0; i < cores; ++i) {
            const uint32_t xy = get_common_arg_val<uint32_t>(i);
            xy_[i] = get_noc_addr(xy & 0xffffu, xy >> 16, 0) >> NOC_ADDR_COORD_SHIFT;
        }
    }
    template <uint32_t cb, uint32_t parity, typename Rows>
    void drain(uint32_t step, uint32_t block, uint32_t n, const Rows& rows,
               volatile tt_l1_ptr uint32_t* places) const {
        for (uint32_t g = (step + parity) & 1u; g < n; g += 2) {
            const uint32_t count = rows[g];
            cb_wait_front(cb, block_columns);
            uint32_t src = get_read_ptr(cb);
            for (uint32_t r = 0; r < count; ++r, src += segment) {
                const uint32_t place = places[g * 32 + r];
                uint32_t core = (place >> 24) + block, address = place & 0xffffffu;
                if (core >= cores) {
                    core -= cores;
                    address += page_bytes;
                }
                writer_.write(src, xy_[core], address);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb, block_columns);
        }
    }

private:
    grouped_moe::SegmentWriter<segment> writer_;
    uint32_t xy_[cores];
};
#endif

void kernel_main() {
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    constexpr auto h_args = TensorAccessorArgs<0>();
    constexpr auto map_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto meta_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
    const uint32_t y = get_arg_val<uint32_t>(3);
    const uint32_t worker = get_arg_val<uint32_t>(4), workers = get_arg_val<uint32_t>(5);
    const uint32_t max_groups = get_arg_val<uint32_t>(6), meta_bytes = get_arg_val<uint32_t>(7);
    const auto h = TensorAccessor(h_args, get_arg_val<uint32_t>(0), hidden * 2048);
    const auto map = TensorAccessor(map_args, get_arg_val<uint32_t>(1), 128);
    const auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(2), meta_bytes);

    const uint32_t meta_l1 = get_write_ptr(cb_meta);
    uint32_t map_l1 = get_write_ptr(cb_map), other_map_l1 = map_l1 + cap * 128;
    noc_async_read(get_noc_addr(0, meta), meta_l1, meta_bytes);
    noc_async_read_barrier();
    const Scatter scatter;
    const uint32_t weights = get_arg_val<uint32_t>(8), phase = get_arg_val<uint32_t>(9);
    uint32_t slot = 0;  // of the two in cb_w

    grouped_moe::for_my_batches<cap>(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1), max_groups, worker, workers,
        [&](uint32_t first, uint32_t n, uint32_t expert, volatile tt_l1_ptr uint32_t* groups) {
            expert = expert < num_experts ? expert : 0;
            grouped_moe::send_batch(cb_batch_n, n, expert);
            cb_reserve_back(cb_h, cap * hidden);
            const uint32_t dst = get_write_ptr(cb_h);
            for (uint32_t g = 0; g < n; ++g) {
                noc_async_read(get_noc_addr(first + g, h), dst + g * hidden * 2048, hidden * 2048);
                noc_async_read(get_noc_addr(first + g, map), map_l1 + g * 128, 128);
            }
            noc_async_read_barrier();
            cb_push_back(cb_h, cap * hidden);
            grouped_moe::send_batch(cb_batch_t, n, expert);

            auto* places = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(map_l1);
            cb_reserve_back(cb_places, 1);
            auto* rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_places));
            rows[cap] = map_l1;
            for (uint32_t g = 0; g < n; ++g) {
                const uint32_t count = groups[first + g] >> 16;
                rows[g] = count;
                for (uint32_t r = 0; r < count; ++r) {
                    const uint32_t word = places[g * 32 + r], token = grouped_moe::token_of(word);
                    const uint32_t item = token / 32 * blocks;
                    places[g * 32 + r] = item % cores << 24 | (y + item / cores * page_bytes +
                                                              (grouped_moe::slot_of(word) * 32 + token % 32) * segment);
                }
            }
            cb_push_back(cb_places, 1);

            const auto* mine = groups + first;
            uint32_t counts[cap];  // NCRISC frees its page of counts on its own schedule
            for (uint32_t g = 0; g < n; ++g) counts[g] = mine[g] >> 16;
            const auto drain = [&](uint32_t i) {
                scatter.drain<cb_y0, 0>(i, (i + worker) % blocks, n, counts, places);
            };
            for (uint32_t i = 0; i < blocks; ++i, slot ^= 1) {
                cb_reserve_back(cb_tail, 1);  // TRISC frees the slot in cb_w before this one
                noc_async_read(block_address(weights, expert, (i + worker) % blocks, phase, head_bytes),
                               get_write_ptr(cb_w) + slot * block_tiles * tile_bytes + head_bytes,
                               noc1_tiles * tile_bytes);
                if (i > 0) drain(i - 1);
                noc_async_read_barrier();
                cb_push_back(cb_tail, 1);
            }
            drain(blocks - 1);
            // NCRISC may still be reading these places; it finishes them before it can feed the next batch.
            const uint32_t used = map_l1;
            map_l1 = other_map_l1;
            other_map_l1 = used;
        });
    grouped_moe::send_batch(cb_batch_n, 0, 0);
    grouped_moe::send_batch(cb_batch_t, 0, 0);
    noc_async_write_barrier();

#elif defined(COMPILE_FOR_NCRISC)
    const uint32_t weights = get_arg_val<uint32_t>(0), worker = get_arg_val<uint32_t>(1), phase = get_arg_val<uint32_t>(2);
    const Scatter scatter;
    while (true) {
        cb_wait_front(cb_batch_n, 1);
        auto* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_batch_n));
        const uint32_t n = page[0], expert = page[1];
        cb_pop_front(cb_batch_n, 1);
        if (n == 0) break;
        volatile tt_l1_ptr uint32_t *rows = nullptr, *places = nullptr;
        const auto drain = [&](uint32_t i) {
            if (i == 0) {
                cb_wait_front(cb_places, 1);
                invalidate_l1_cache();
                rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_places));
                places = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows[cap]);
            }
            scatter.drain<cb_y1, 1>(i, (i + worker) % blocks, n, rows, places);
        };
        for (uint32_t i = 0; i < blocks; ++i) {
            // While the weights are in flight, write the outputs of the previous block.
            cb_reserve_back(cb_w, block_tiles);
            noc_async_read(block_address(weights, expert, (i + worker) % blocks, phase, 0), get_write_ptr(cb_w), head_bytes);
            if (i > 0) drain(i - 1);
            noc_async_read_barrier();
            cb_push_back(cb_w, block_tiles);
        }
        drain(blocks - 1);
        cb_pop_front(cb_places, 1);
    }
    noc_async_write_barrier();

#elif defined(COMPILE_FOR_TRISC)
    static_assert(DST_ACCUM_MODE, "grouped expert matmuls require FP32 accumulation");
    deepseek_compute_kernel_init();
    // One h tile multiplies the `block_columns` weight tiles of row k at once. Weight columns are contiguous, so
    // the unpacker steps a whole column (not a tile) between them.
    reconfig_data_format<SrcOrder::Reverse, true>(cb_h, cb_w);
    matmul_block_init(cb_h, cb_w, 0, block_columns, 1, hidden);
    UNPACK((grouped_moe::set_in1_stride(cb_w, hidden)));
    pack_untilize_dest_init<block_columns>(cb_y0);
    while (true) {
        cb_wait_front(cb_batch_t, 1);
        const uint32_t n = read_tile_value(cb_batch_t, 0, 0);
        cb_pop_front(cb_batch_t, 1);
        if (n == 0) break;
        cb_wait_front(cb_h, cap * hidden);
        for (uint32_t i = 0; i < blocks; ++i) {
            cb_wait_front(cb_w, block_columns * hidden);
            cb_wait_front(cb_tail, 1);
            for (uint32_t g = 0; g < n; ++g) {
                const uint32_t cb_y = (i + g) & 1u ? cb_y1 : cb_y0;
                cb_reserve_back(cb_y, block_columns);
                tile_regs_acquire();
                for (uint32_t k = 0; k < hidden; ++k) {
                    matmul_block(cb_h, cb_w, g * hidden + k, k, 0, 0, block_columns, 1, hidden);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_untilize_dest<block_columns>(cb_y);
                tile_regs_release();
                cb_push_back(cb_y, block_columns);
            }
            cb_pop_front(cb_w, block_columns * hidden);
            cb_pop_front(cb_tail, 1);
        }
        cb_pop_front(cb_h, cap * hidden);
    }
#endif
}
