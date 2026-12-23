// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// Stage 3 of parallel QWEN4_FAST_ROUTING (64 cores, BRISC + NCRISC in parallel):
//   - BRISC: tile_row-parallel `inverse` scatter using tile_offsets[tile_row] + global starts (~15 us).
//   - NCRISC: expert-parallel `group_map` builder (each core owns ~4 experts, streams routes in 4 KB
//     chunks, writes complete 256 B group_map pages directly, ~80-120 us).
// 100% bit-identical to serial grouped_routing_prefix.cpp!
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"
#include "models/common/modules/moe/kernels/prefill_rows.hpp"
#endif

void kernel_main() {
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t experts = get_named_compile_time_arg_val("num_logits");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t shared_slot = get_named_compile_time_arg_val("shared_slot");
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t count_stride = get_named_compile_time_arg_val("count_stride");
    constexpr bool masked = get_named_compile_time_arg_val("masked") != 0;
    constexpr uint32_t slots = experts + 1;
    constexpr uint32_t n_tiles = (tokens + 31) / 32;
    constexpr uint32_t row_bytes = count_stride * 4;

    constexpr auto routes_args = TensorAccessorArgs<0>();
    constexpr auto offsets_args = TensorAccessorArgs<routes_args.next_compile_time_args_offset()>();
    constexpr auto map_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto inverse_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();

    const auto routes = TensorAccessor(routes_args, get_arg_val<uint32_t>(0), 128);
    const auto tile_offsets = TensorAccessor(offsets_args, get_arg_val<uint32_t>(1), row_bytes);
    const auto group_map = TensorAccessor(map_args, get_arg_val<uint32_t>(2), 256);
    const auto inverse = TensorAccessor(inverse_args, get_arg_val<uint32_t>(3), 128);
    const uint32_t worker = get_arg_val<uint32_t>(4);
    const uint32_t workers = get_arg_val<uint32_t>(5);

#if defined(COMPILE_FOR_BRISC)
    // BRISC: tile_row-parallel `inverse` scatter (CB 0)
    const uint32_t base = get_write_ptr(0);
    const uint32_t starts_base = base;
    const uint32_t cur_base = starts_base + row_bytes;
    const uint32_t rec_base = cur_base + row_bytes;       // 32 * 128 = 4096 B
    const uint32_t inv_base = rec_base + 4096;            // 32 * 128 = 4096 B
    auto* starts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(starts_base);
    auto* cursors = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cur_base);
    auto* records = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_base);
    auto* inv_rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inv_base);

    PrefillRows real;
    if constexpr (masked) {
        real.load(get_arg_val<uint32_t>(6), inv_base + 4096);
    }

    noc_async_read(get_noc_addr(n_tiles, tile_offsets), starts_base, row_bytes);
    noc_async_read_barrier();

    for (uint32_t tile_row = worker; tile_row < n_tiles; tile_row += workers) {
        const uint32_t begin = tile_row * 32;
        const uint32_t n = tokens - begin < 32 ? tokens - begin : 32;
        noc_async_read(get_noc_addr(tile_row, tile_offsets), cur_base, row_bytes);
        for (uint32_t r = 0; r < n; ++r) {
            noc_async_read(get_noc_addr(begin + r, routes), rec_base + r * 128, 128);
        }
        noc_async_read_barrier();
        noc_async_writes_flushed();
        for (uint32_t r = 0; r < n; ++r) {
            auto* inv_r = inv_rows + r * 32;
            for (uint32_t k = top_k + 1; k < 32; ++k) inv_r[k] = 0;
            if constexpr (masked) {
                if (!real.valid(begin + r)) {
                    for (uint32_t k = 0; k <= top_k; ++k) inv_r[k] = 0xffffffffu;
                    continue;
                }
            }
            const volatile tt_l1_ptr uint32_t* rec = records + r * 32;
            for (uint32_t k = 0; k <= top_k; ++k) {
                const uint32_t id = rec[k] & 0xffff;
                const uint32_t e = id == shared_slot ? experts : id;
                const uint32_t c = cursors[e];
                inv_r[k] = ((starts[e] + (c >> 5)) << 5) | (c & 31u);
                cursors[e] = c + 1;
            }
        }
        for (uint32_t r = 0; r < n; ++r) {
            noc_async_write(inv_base + r * 128, get_noc_addr(begin + r, inverse), 128);
        }
    }
    noc_async_write_barrier();

#elif defined(COMPILE_FOR_NCRISC)
    // NCRISC: expert-parallel `group_map` builder (CB 1)
    const uint32_t e_lo = (worker * slots) / workers;
    const uint32_t e_hi = ((worker + 1) * slots) / workers;
    if (e_lo >= e_hi) return;
    const uint32_t my_e = e_hi - e_lo;  // <= 16 experts per core

    const uint32_t base = get_write_ptr(1);
    const uint32_t starts_base = base;                                  // row_bytes
    const uint32_t rec_base = starts_base + row_bytes;                  // 2 * 4096 B (double-buffered 32 routes)
    const uint32_t grp_base = rec_base + 2 * 4096;                      // 2 * 16 * 256 B = 8192 B
    const uint32_t mask_base = grp_base + 2 * 16 * 256;
    auto* starts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(starts_base);
    auto* groups = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(grp_base);

    PrefillRows real;
    if constexpr (masked) {
        real.load(get_arg_val<uint32_t>(6), mask_base);
    }

    noc_async_read(get_noc_addr(n_tiles, tile_offsets), starts_base, row_bytes);
    noc_async_read_barrier();

    uint32_t my_starts[16];
    uint32_t my_cursors[16];
    uint32_t my_buf[16];
    for (uint32_t i = 0; i < my_e; ++i) {
        my_starts[i] = starts[e_lo + i];
        my_cursors[i] = 0;
        my_buf[i] = 0;
    }

    // Pipeline double-buffered 32-token route reads
    uint32_t r_sel = 0;
    auto issue_read = [&](uint32_t tile_row, uint32_t buf_sel) {
        const uint32_t begin = tile_row * 32;
        const uint32_t n = tokens - begin < 32 ? tokens - begin : 32;
        const uint32_t dst = rec_base + buf_sel * 4096;
        for (uint32_t r = 0; r < n; ++r) {
            noc_async_read(get_noc_addr(begin + r, routes), dst + r * 128, 128);
        }
    };

    issue_read(0, 0);
    for (uint32_t tile_row = 0; tile_row < n_tiles; ++tile_row) {
        noc_async_read_barrier();
        const uint32_t cur_sel = r_sel;
        if (tile_row + 1 < n_tiles) {
            r_sel ^= 1u;
            issue_read(tile_row + 1, r_sel);
        }
        noc_async_writes_flushed();
        const uint32_t begin = tile_row * 32;
        const uint32_t n = tokens - begin < 32 ? tokens - begin : 32;
        const volatile tt_l1_ptr uint32_t* records =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(rec_base + cur_sel * 4096);
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t tok = begin + r;
            if constexpr (masked) {
                if (!real.valid(tok)) continue;
            }
            const volatile tt_l1_ptr uint32_t* rec = records + r * 32;
            for (uint32_t k = 0; k <= top_k; ++k) {
                const uint32_t record = rec[k];
                const uint32_t id = record & 0xffff;
                const uint32_t e = id == shared_slot ? experts : id;
                if (e < e_lo || e >= e_hi) continue;
                const uint32_t li = e - e_lo;
                const uint32_t c = my_cursors[li];
                const uint32_t row = c & 31u;
                const uint32_t group = my_starts[li] + (c >> 5);
                const uint32_t bsel = my_buf[li];
                const uint32_t g_off = (bsel * 16 + li) * 64;
                groups[g_off + row] = tok;
                groups[g_off + 32 + row] = record >> 16;
                my_cursors[li] = c + 1;
                if (row == 31u) {
                    noc_async_write(grp_base + g_off * 4, get_noc_addr(group, group_map), 256);
                    my_buf[li] = bsel ^ 1u;
                }
            }
        }
    }

    // Flush partial tail groups for this core's experts
    for (uint32_t li = 0; li < my_e; ++li) {
        const uint32_t rows = my_cursors[li] & 31u;
        if (rows == 0) continue;
        const uint32_t bsel = my_buf[li];
        const uint32_t g_off = (bsel * 16 + li) * 64;
        for (uint32_t r = rows; r < 32; ++r) {
            groups[g_off + r] = 0xffffffffu;
            groups[g_off + 32 + r] = 0;
        }
        noc_async_write(grp_base + g_off * 4, get_noc_addr(my_starts[li] + (my_cursors[li] >> 5), group_map), 256);
    }
    noc_async_write_barrier();
#endif
#endif
}
