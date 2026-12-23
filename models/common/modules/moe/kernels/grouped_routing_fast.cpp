// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// Stage 1 of parallel QWEN4_FAST_ROUTING: dual-RISC token routing + per-half expert histogram.
// Bit-identical to grouped_routing.cpp (identical route<num_logits, top_k, true> math).
// BRISC routes rows 0..15 of each tile_row and writes local_counts[2*tile_row];
// NCRISC routes rows 16..31 and writes local_counts[2*tile_row + 1].
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"
#include "models/common/modules/moe/kernels/prefill_rows.hpp"
#include "models/common/modules/moe/kernels/routing_math.hpp"
#endif

void kernel_main() {
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t num_logits = get_named_compile_time_arg_val("num_logits");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t shared_slot = get_named_compile_time_arg_val("shared_slot");
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t count_stride = get_named_compile_time_arg_val("count_stride");  // >= slots, multiple of 32
    constexpr bool masked = get_named_compile_time_arg_val("masked") != 0;
    constexpr uint32_t slots = num_logits + 1;
    constexpr auto logits_args = TensorAccessorArgs<0>();
    constexpr auto routes_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<routes_args.next_compile_time_args_offset()>();
    constexpr uint32_t columns = num_logits / 32 + 1;

    const auto logits = TensorAccessor(logits_args, get_arg_val<uint32_t>(0), 2048);
    const auto routes = TensorAccessor(routes_args, get_arg_val<uint32_t>(1), 128);
    const auto local_counts = TensorAccessor(counts_args, get_arg_val<uint32_t>(2), count_stride * 4);
    const uint32_t worker = get_arg_val<uint32_t>(3);
    const uint32_t workers = get_arg_val<uint32_t>(4);

#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t cb_id = 0;
    constexpr uint32_t r_begin = 0;
    constexpr uint32_t r_end = 16;
    constexpr uint32_t half_idx = 0;
#else
    constexpr uint32_t cb_id = 1;
    constexpr uint32_t r_begin = 16;
    constexpr uint32_t r_end = 32;
    constexpr uint32_t half_idx = 1;
#endif
    const uint32_t scratch = get_write_ptr(cb_id);
    const uint32_t row_addr = scratch + columns * 2048;
    const uint32_t rec_base = row_addr + columns * 64;        // 16 * 128 B = 2048 B
    const uint32_t cnt_base = rec_base + 16 * 128;            // count_stride * 4 B (~1152 B)
    auto* tile = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
    auto* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row_addr);
    auto* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_base);

    PrefillRows real;
    if constexpr (masked) {
        real.load(get_arg_val<uint32_t>(5), cnt_base + count_stride * 4);
    }

    const uint32_t n_tiles = (tokens + 31) / 32;
    for (uint32_t tile_row = worker; tile_row < n_tiles; tile_row += workers) {
        noc_async_writes_flushed();
        for (uint32_t e = 0; e < count_stride; ++e) cnt[e] = 0;

        const uint32_t rows = tokens - tile_row * 32 < 32 ? tokens - tile_row * 32 : 32;
        const uint32_t my_end = rows < r_end ? rows : r_end;
        bool do_read = (r_begin < my_end);
        if constexpr (masked) {
            if (do_read) {
                bool any = false;
                for (uint32_t r = r_begin; r < my_end && !any; ++r) any = real.valid(tile_row * 32 + r);
                do_read = any;
            }
        }
        if (do_read) {
            for (uint32_t c = 0; c < columns; ++c) {
                noc_async_read(get_noc_addr(tile_row * columns + c, logits), scratch + c * 2048, 2048);
            }
            noc_async_read_barrier();
            for (uint32_t r = r_begin; r < my_end; ++r) {
                if constexpr (masked) {
                    if (!real.valid(tile_row * 32 + r)) continue;
                }
                for (uint32_t c = 0; c < columns; ++c) {
                    for (uint32_t h = 0; h < 2; ++h) {
                        const uint32_t src = c * 1024 + (r / 16) * 512 + h * 256 + (r % 16) * 16;
                        for (uint32_t j = 0; j < 16; ++j) row[c * 32 + h * 16 + j] = tile[src + j];
                    }
                }
                uint32_t ids[top_k];
                uint16_t weights[top_k];
                uint16_t shared_weight = 0;
                route<num_logits, top_k, true>(row_addr, ids, weights, shared_weight);
                const uint32_t slot = r - r_begin;
                const uint32_t r_dst = rec_base + slot * 128;
                auto* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(r_dst);
                for (uint32_t k = 0; k < top_k; ++k) {
                    rec[k] = ids[k] | (uint32_t(weights[k]) << 16);
                    const uint32_t e = ids[k] == shared_slot ? num_logits : ids[k];
                    cnt[e] = cnt[e] + 1;
                }
                rec[top_k] = shared_slot | (uint32_t(shared_weight) << 16);
                cnt[num_logits] = cnt[num_logits] + 1;
                for (uint32_t k = top_k + 1; k < 32; ++k) rec[k] = 0;
                noc_async_write(r_dst, get_noc_addr(tile_row * 32 + r, routes), 128);
            }
        }
        noc_async_write(cnt_base, get_noc_addr(tile_row * 2 + half_idx, local_counts), count_stride * 4);
    }
    noc_async_write_barrier();
#endif
}
