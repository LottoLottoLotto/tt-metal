// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// Prefill routing in one program: token top-k, expert histogram, group prefix sum and group map.
// Core t owns tile row t. Its five RISC-Vs share the 32 token rows, then BRISC does everything else:
//   1. BRISC histograms the 32 rows and sends slice s of the histogram to core s (`slice` experts each).
//   2. Core s turns its slice into per-tile-row cursors (sent back) and expert totals (sent to core 0).
//   3. Core 0 derives the first group of every expert, writes the meta page and sends the starts to all.
//   4. Every core writes one map word per (token, expert) straight to the word's place in the group map.
// Same route<> math as grouped_routing.cpp, and the same groups in the same order as
// grouped_routing_prefix.cpp; page formats are in batches.hpp.
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#else
#include "api/dataflow/dataflow_api.h"
#endif
#include "models/common/modules/moe/kernels/routing_math.hpp"

constexpr uint32_t num_logits = get_named_compile_time_arg_val("num_logits");
constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
constexpr uint32_t shared_slot = get_named_compile_time_arg_val("shared_slot");
constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
constexpr uint32_t slice = get_named_compile_time_arg_val("slice");  // experts per slice, multiple of 4
constexpr uint32_t meta_words = get_named_compile_time_arg_val("meta_words");
constexpr uint32_t columns = num_logits / 32 + 1;
constexpr uint32_t experts = num_logits + 1;  // the shared expert is the last one
constexpr uint32_t slices = (experts + slice - 1) / slice;
constexpr uint32_t selected = top_k + 1;
constexpr uint32_t cores = (tokens + 31) / 32;
static_assert(slice % 4 == 0 && slices <= cores && selected <= 16 && tokens <= 4096);
constexpr uint32_t cb_shared = 0, cb_logits = 1;

// Shared scratch: [32][16] record words (expert | weight << 16), then one row buffer and one done flag per helper.
constexpr uint32_t records_bytes = 32 * 64, row_bytes = columns * 64, workers = 5;
constexpr uint32_t flags_offset = records_bytes + workers * row_bytes;
constexpr uint32_t tables_offset = flags_offset + 64;

// BRISC has the rest of the work to do and takes fewer rows; helpers 0..3 are NCRISC and the three TRISCs.
constexpr uint32_t brisc_rows = 4;
constexpr uint32_t owner_of(uint32_t r) { return r < brisc_rows ? workers - 1 : (r - brisc_rows) % (workers - 1); }

inline void route_rows(uint32_t id, uint32_t logits, uint32_t scratch, uint32_t valid) {
    const uint32_t row_addr = scratch + records_bytes + id * row_bytes;
    auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(logits);
    auto* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_addr);
    for (uint32_t r = 0; r < valid; ++r) {
        if (owner_of(r) != id) continue;
        for (uint32_t c = 0; c < columns; ++c) {
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t src = c * 512 + (r / 16) * 256 + h * 128 + (r % 16) * 8;
                for (uint32_t j = 0; j < 8; ++j) row[c * 16 + h * 8 + j] = tile[src + j];
            }
        }
        uint32_t ids[top_k];
        uint16_t weights[top_k];
        uint16_t shared_weight = 0;
        route<num_logits, top_k, true>(row_addr, ids, weights, shared_weight);
        auto* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + r * 64);
        for (uint32_t k = 0; k < top_k; ++k) rec[k] = ids[k] | (uint32_t(weights[k]) << 16);
        rec[top_k] = num_logits | (uint32_t(shared_weight) << 16);
        (void)rec[top_k];
    }
    if (id + 1 < workers) {
        auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + flags_offset) + id;
        *flag = 1;
        (void)*flag;
    }
}

void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(3);
    const uint32_t valid = tokens - me * 32 < 32 ? tokens - me * 32 : 32;
#if defined(COMPILE_FOR_TRISC)
#if defined(TRISC_UNPACK)
    cb_wait_front(cb_logits, columns);
    const uint32_t logits = get_local_cb_interface(cb_logits).fifo_rd_ptr << 4;
    const uint32_t scratch = get_local_cb_interface(cb_shared).fifo_rd_ptr << 4;
    for (const auto thread : {ckernel::ThreadId::MathThreadId, ckernel::ThreadId::PackThreadId}) {
        ckernel::mailbox_write(thread, logits);
        ckernel::mailbox_write(thread, scratch);
    }
    constexpr uint32_t id = 1;
#else
    const uint32_t logits = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
    const uint32_t scratch = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
#if defined(TRISC_MATH)
    constexpr uint32_t id = 2;
#else
    constexpr uint32_t id = 3;
#endif
#endif
    invalidate_l1_cache();
    route_rows(id, logits, scratch, valid);
#elif defined(COMPILE_FOR_NCRISC)
    cb_wait_front(cb_logits, columns);
    invalidate_l1_cache();
    route_rows(0, get_read_ptr(cb_logits), get_write_ptr(cb_shared), valid);
#else
    constexpr auto logits_args = TensorAccessorArgs<0>();
    constexpr auto map_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();
    constexpr auto meta_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
    const uint32_t rec_base = get_write_ptr(cb_shared);
    auto* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_base + flags_offset);
    for (uint32_t i = 0; i + 1 < workers; ++i) done[i] = 0;  // before the helpers can see the logits
    (void)done[workers - 2];
    {
        const auto logits = TensorAccessor(logits_args, get_arg_val<uint32_t>(0), 2048);
        cb_reserve_back(cb_logits, columns);
        const uint32_t dst = get_write_ptr(cb_logits);
        for (uint32_t c = 0; c < columns; ++c) {
            noc_async_read(get_noc_addr(me * columns + c, logits), dst + c * 2048, 2048);
        }
        noc_async_read_barrier();
        cb_push_back(cb_logits, columns);
        route_rows(workers - 1, dst, rec_base, valid);
    }
    constexpr uint32_t table_bytes = slices * slice * 4, slice_bytes = slice * 4;
    const uint32_t hist_base = rec_base + tables_offset;
    const uint32_t cursor_base = hist_base + table_bytes;    // filled by the slice owners
    const uint32_t starts_base = cursor_base + table_bytes;  // filled by core 0
    const uint32_t gather_base = starts_base + table_bytes;  // slice owner: [cores][slice]
    const uint32_t totals_base = gather_base + cores * slice_bytes;  // core 0: [slices][slice]
    const uint32_t mine_base = totals_base + table_bytes;            // slice owner: its totals
    const uint32_t words_base = mine_base + slice_bytes;             // [32 * selected] 16-byte cells
    const uint32_t meta_base = words_base + 32 * selected * 16;
    auto* records = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_base);
    auto* hist = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hist_base);
    auto* cursors = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cursor_base);
    auto* starts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(starts_base);

    const auto map = TensorAccessor(map_args, get_arg_val<uint32_t>(1), 128);
    const auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(2), meta_words * 4);
    const uint32_t gathered_sem = get_semaphore(0), totals_sem = get_semaphore(1), ready_sem = get_semaphore(2);
    const auto at = [](uint32_t core, uint32_t address) {
        const uint32_t xy = get_common_arg_val<uint32_t>(core);
        return get_noc_addr(xy & 0xffffu, xy >> 16, address);
    };
    const auto wait_for = [](uint32_t semaphore, uint32_t value) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(semaphore), value);
    };

    for (uint32_t i = 0; i + 1 < workers; ++i) wait_for(rec_base + flags_offset + i * 4, 1);
    invalidate_l1_cache();

    // 1. Histogram, sliced over the owners.
    for (uint32_t e = 0; e < slices * slice; ++e) hist[e] = 0;
    for (uint32_t r = 0; r < valid; ++r) {
        for (uint32_t k = 0; k < selected; ++k) {
            const uint32_t e = records[r * 16 + k] & 0xffffu;
            hist[e] = hist[e] + 1;
        }
    }
    for (uint32_t s = 0; s < slices; ++s) {
        noc_async_write(hist_base + s * slice_bytes, at(s, gather_base + me * slice_bytes), slice_bytes);
    }
    noc_async_write_barrier();
    for (uint32_t s = 0; s < slices; ++s) noc_semaphore_inc(at(s, gathered_sem), 1);

    // 2. Slice owner: exclusive prefix over the tile rows.
    if (me < slices) {
        wait_for(gathered_sem, cores);
        invalidate_l1_cache();
        auto* gather = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_base);
        auto* mine = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mine_base);
        for (uint32_t e = 0; e < slice; ++e) {
            uint32_t sum = 0;
            for (uint32_t t = 0; t < cores; ++t) {
                const uint32_t n = gather[t * slice + e];
                gather[t * slice + e] = sum;
                sum += n;
            }
            mine[e] = sum;
        }
        noc_async_write(mine_base, at(0, totals_base + me * slice_bytes), slice_bytes);
        for (uint32_t t = 0; t < cores; ++t) {
            noc_async_write(gather_base + t * slice_bytes, at(t, cursor_base + me * slice_bytes), slice_bytes);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(at(0, totals_sem), 1);
        for (uint32_t t = 0; t < cores; ++t) noc_semaphore_inc(at(t, ready_sem), 1);
    }

    // 3. Core 0: groups in ascending expert order, shared expert last.
    if (me == 0) {
        wait_for(totals_sem, slices);
        invalidate_l1_cache();
        auto* totals = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(totals_base);
        auto* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_base);
        uint32_t groups = 0;
        for (uint32_t e = 0; e < experts; ++e) {
            starts[e] = groups;
            const uint32_t id = e == num_logits ? shared_slot : e;
            for (uint32_t rows = totals[e]; rows > 0;) {
                const uint32_t n = rows < 32 ? rows : 32;
                page[++groups] = id | (n << 16);
                rows -= n;
            }
        }
        page[0] = groups;
        noc_async_write(meta_base, get_noc_addr(0, meta), ((groups + 1 + 3) / 4) * 16);
        for (uint32_t t = 1; t < cores; ++t) noc_async_write(starts_base, at(t, starts_base), table_bytes);
        noc_async_write_barrier();
        for (uint32_t t = 0; t < cores; ++t) noc_semaphore_inc(at(t, ready_sem), 1);
    }

    // 4. Map words. NoC writes need source and destination equal modulo 16 bytes.
    wait_for(ready_sem, slices + 1);
    invalidate_l1_cache();
    uint32_t cell = words_base;
    for (uint32_t r = 0; r < valid; ++r) {
        for (uint32_t k = 0; k < selected; ++k) {
            const uint32_t record = records[r * 16 + k];
            const uint32_t e = record & 0xffffu;
            const uint32_t c = cursors[e];
            cursors[e] = c + 1;
            const uint32_t offset = (c & 31u) * 4, src = cell + (offset & 15u);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src) = (me * 32 + r) | (k << 12) | (record & 0xffff0000u);
            noc_async_write(src, get_noc_addr(starts[e] + (c >> 5), map, offset), 4);
            cell += 16;
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
#endif
}
