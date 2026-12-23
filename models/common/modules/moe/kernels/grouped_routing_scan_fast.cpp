// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// Stage 2 of parallel QWEN4_FAST_ROUTING (1 core, ~60 us):
// Reads local_counts[2*n_tiles, count_stride], computes global group starts + per-tile_row offsets,
// writes `experts` metadata and `tile_offsets[n_tiles + 1, count_stride]` (row n_tiles = global starts).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t experts = get_compile_time_arg_val(0);
    constexpr uint32_t shared_slot = get_compile_time_arg_val(1);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t expert_width = get_compile_time_arg_val(3);
    constexpr uint32_t count_stride = get_compile_time_arg_val(4);
    constexpr uint32_t slots = experts + 1;
    constexpr auto counts_args = TensorAccessorArgs<5>();
    constexpr auto offsets_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr auto experts_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();

    const auto local_counts = TensorAccessor(counts_args, get_arg_val<uint32_t>(0), count_stride * 4);
    const auto tile_offsets = TensorAccessor(offsets_args, get_arg_val<uint32_t>(1), count_stride * 4);
    const auto expert_ids = TensorAccessor(experts_args, get_arg_val<uint32_t>(2), expert_width * 4);

    const uint32_t base = get_write_ptr(0);
    const uint32_t n_halves = n_tiles * 2;
    const uint32_t row_bytes = count_stride * 4;
    const uint32_t counts_base = base;                                  // n_halves * row_bytes (~147 KB at 2K)
    const uint32_t starts_base = counts_base + n_halves * row_bytes;    // row_bytes
    const uint32_t cur_base = starts_base + row_bytes;                  // 2 * row_bytes (double-buffered out)
    const uint32_t meta_base = cur_base + 2 * row_bytes;                // 256 B (double-buffered metadata)

    auto* lc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts_base);
    auto* starts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(starts_base);
    auto* cur_out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cur_base);
    auto* metadata = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_base);

    // 1. Pipelined read of all local_counts rows in 1 burst
    for (uint32_t h = 0; h < n_halves; ++h) {
        noc_async_read(get_noc_addr(h, local_counts), counts_base + h * row_bytes, row_bytes);
    }
    noc_async_read_barrier();

    // 2. Sum across all halves per expert -> total count -> group starts
    uint32_t total_groups = 0;
    for (uint32_t e = 0; e < slots; ++e) {
        uint32_t s = 0;
        for (uint32_t h = 0; h < n_halves; ++h) {
            s += lc[h * count_stride + e];
        }
        starts[e] = total_groups;
        total_groups += (s + 31u) >> 5;
    }
    for (uint32_t e = slots; e < count_stride; ++e) starts[e] = 0;
    // Write global group starts into row `n_tiles` of tile_offsets
    noc_async_write(starts_base, get_noc_addr(n_tiles, tile_offsets), row_bytes);

    // 3. Stream experts metadata (double-buffered 128 B chunks)
    const uint64_t expert_dst = get_noc_addr(0, expert_ids);
    uint32_t m_buf = 0;
    metadata[0] = total_groups;
    uint32_t entry = 1;
    for (uint32_t e = 0; e < slots; ++e) {
        const uint32_t g_next = (e + 1 < slots) ? starts[e + 1] : total_groups;
        const uint32_t ng = g_next - starts[e];
        const uint32_t eid = (e == experts) ? shared_slot : e;
        for (uint32_t g = 0; g < ng; ++g) {
            metadata[m_buf * 32 + (entry & 31u)] = eid;
            ++entry;
            if ((entry & 31u) == 0) {
                noc_async_write(meta_base + m_buf * 128, expert_dst + (entry - 32) * 4, 128);
                m_buf ^= 1u;
                noc_async_writes_flushed();
            }
        }
    }
    if ((entry & 31u) != 0) {
        for (uint32_t i = entry & 31u; i < 32; ++i) metadata[m_buf * 32 + i] = 0;
        noc_async_write(meta_base + m_buf * 128, expert_dst + (entry / 32) * 128, 128);
    }

    // 4. Write per-tile_row starting cursors (within each expert) to tile_offsets[0..n_tiles-1]
    // Use cur_out[0..count_stride-1] and cur_out[count_stride..2*count_stride-1] as ping-pong buffers.
    for (uint32_t e = 0; e < count_stride; ++e) cur_out[e] = 0;
    uint32_t sel = 0;
    for (uint32_t t = 0; t < n_tiles; ++t) {
        const uint32_t cur_off = sel * count_stride;
        const uint32_t nxt_off = (sel ^ 1u) * count_stride;
        noc_async_write(cur_base + cur_off * 4, get_noc_addr(t, tile_offsets), row_bytes);
        if (t + 1 < n_tiles) {
            noc_async_writes_flushed();
            const uint32_t h0 = (2 * t) * count_stride;
            const uint32_t h1 = (2 * t + 1) * count_stride;
            for (uint32_t e = 0; e < slots; ++e) {
                cur_out[nxt_off + e] = cur_out[cur_off + e] + lc[h0 + e] + lc[h1 + e];
            }
            for (uint32_t e = slots; e < count_stride; ++e) cur_out[nxt_off + e] = 0;
            sel ^= 1u;
        }
    }
    noc_async_write_barrier();
}
