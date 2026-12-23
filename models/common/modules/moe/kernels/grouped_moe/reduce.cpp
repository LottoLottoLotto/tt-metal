// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// Sums each token's selected expert outputs for the column blocks of one phase: FP32, slot order (ascending
// experts, shared last), one BF16 rounding. Same math as grouped_routing_combine.cpp, but the segments are already
// gathered: the `selected` pages (tile row, block, slot) of the reduction buffer are the FP32 input of one work item.
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#else
#include "api/dataflow/dataflow_api.h"
#endif

void kernel_main() {
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t width_tiles = get_named_compile_time_arg_val("latent_tiles");
    constexpr uint32_t selected = get_named_compile_time_arg_val("selected");
    constexpr uint32_t phases = get_named_compile_time_arg_val("phases");
    constexpr uint32_t cb_in = 0, cb_sum = 1, cb_out = 2;
    constexpr uint32_t chunk = get_named_compile_time_arg_val("block_columns");
    constexpr uint32_t blocks = width_tiles / chunk / phases, items = (tokens + 31) / 32 * blocks;
    const uint32_t worker = get_arg_val<uint32_t>(2), workers = get_arg_val<uint32_t>(3);
#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t segment = chunk * 32 * 4;
    constexpr auto y_args = TensorAccessorArgs<0>();
    const auto y = TensorAccessor(y_args, get_arg_val<uint32_t>(0), 32 * segment);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    static_assert(segment <= MEM_ZEROS_SIZE);
    for (uint32_t item = worker; item < items; item += workers) {
        const uint32_t begin = item / blocks * 32, valid = tokens - begin < 32 ? tokens - begin : 32;
        cb_reserve_back(cb_in, selected * chunk);
        const uint32_t dst = get_write_ptr(cb_in);
        for (uint32_t s = 0; s < selected; ++s) {
            noc_async_read(get_noc_addr(item * selected + s, y), dst + s * 32 * segment, 32 * segment);
        }
        if (valid < 32) {  // rows past the tokens sum to zero
            noc_async_read_barrier();
            for (uint32_t s = 0; s < selected; ++s) {
                for (uint32_t r = valid; r < 32; ++r) noc_async_read(zeros, dst + (s * 32 + r) * segment, segment);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, selected * chunk);
    }
#elif defined(COMPILE_FOR_BRISC)
    constexpr auto y_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(1), 2048);
    const uint32_t phase = get_arg_val<uint32_t>(4);
    for (uint32_t item = worker; item < items; item += workers) {
        const uint32_t first = item / blocks * width_tiles + (item % blocks * phases + phase) * chunk;
        cb_wait_front(cb_out, chunk);
        for (uint32_t c = 0; c < chunk; ++c) {
            noc_async_write(get_read_ptr(cb_out) + c * 2048, get_noc_addr(first + c, out), 2048);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, chunk);
    }
    noc_async_write_barrier();
#elif defined(COMPILE_FOR_TRISC)
    unary_op_init_common(cb_in, cb_sum);
    for (uint32_t item = worker; item < items; item += workers) {
        cb_wait_front(cb_in, selected * chunk);
        cb_reserve_back(cb_sum, chunk);
        pack_reconfig_data_format(cb_sum);
        for (uint32_t p = 0; p < chunk; ++p) {
            tile_regs_acquire();
            add_binary_tile_init();
            for (uint32_t s = 0; s < selected; ++s) {
                copy_tile_to_dst_init_short_with_dt(cb_sum, cb_in);
                copy_tile(cb_in, s * chunk + p, s == 0 ? 0 : 1);
                if (s != 0) add_binary_tile(0, 1, 0);
            }
            typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
            typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_sum, p);
            tile_regs_release();
        }
        cb_push_back(cb_sum, chunk);
        cb_pop_front(cb_in, selected * chunk);
        compute_kernel_lib::tilize<chunk, cb_sum, cb_out>(1);
    }
#endif
}
