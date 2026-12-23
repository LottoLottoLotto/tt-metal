// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// Sums each token's selected expert outputs for the column blocks of one phase: FP32, slot order (ascending
// experts, shared last), one BF16 rounding. Same math as grouped_routing_combine.cpp, but the segments are already
// gathered: page (tile row, block) of the reduction buffer is the FP32 input of one work item, and it lies in the
// L1 of the core that sums it.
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

#if defined(COMPILE_FOR_TRISC) && defined(TRISC_MATH)
namespace ckernel::sfpu {
// DEST tile 0 = ((tile 0 + tile 1) + ...) + tile n, FP32: the additions of n add_binary_tile calls in the same order,
// with the running sum kept in a register.
template <uint32_t n>
inline void add_to_tile0(const uint, const uint, const uint) {
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        sfpi::vFloat sum = sfpi::dst_reg[0];
        sum = sum + sfpi::dst_reg[32];
        if constexpr (n > 1) sum = sum + sfpi::dst_reg[64];
        if constexpr (n > 2) sum = sum + sfpi::dst_reg[96];
        sfpi::dst_reg[0] = sum;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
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
    // The input is not a circular buffer: cb_in only carries its format and one token per item, and the unpacker is
    // pointed at the item's page in this core's L1.
    constexpr uint32_t segment = chunk * 32 * 4, page_bytes = selected * 32 * segment;
#if defined(COMPILE_FOR_NCRISC)
    uint32_t page = get_arg_val<uint32_t>(0);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    static_assert(segment <= MEM_ZEROS_SIZE);
    for (uint32_t item = worker; item < items; item += workers, page += page_bytes) {
        const uint32_t begin = item / blocks * 32, valid = tokens - begin < 32 ? tokens - begin : 32;
        for (uint32_t s = 0; s < selected && valid < 32; ++s) {  // rows past the tokens sum to zero
            for (uint32_t r = valid; r < 32; ++r) noc_async_read(zeros, page + (s * 32 + r) * segment, segment);
        }
        noc_async_read_barrier();
        cb_reserve_back(cb_in, 1);
        cb_push_back(cb_in, 1);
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
    uint32_t page = get_arg_val<uint32_t>(0);
    for (uint32_t item = worker; item < items; item += workers, page += page_bytes) {
        cb_wait_front(cb_in, 1);
        UNPACK(auto& ring = get_local_cb_interface(cb_in));
        UNPACK(const uint32_t ring_read = ring.fifo_rd_ptr);
        UNPACK(const uint32_t ring_limit = ring.fifo_limit);
        UNPACK(ring.fifo_rd_ptr = page >> 4);
        UNPACK(ring.fifo_limit = (page + page_bytes) >> 4);
        cb_reserve_back(cb_sum, chunk);
        pack_reconfig_data_format(cb_sum);
        copy_tile_to_dst_init_short_with_dt(cb_sum, cb_in);
        for (uint32_t p = 0; p < chunk; ++p) {
            tile_regs_acquire();
            add_binary_tile_init();
            const auto add = [&]<uint32_t n>(uint32_t s) {  // slots s .. s + n - 1
                for (uint32_t j = 0; j < n; ++j) copy_tile(cb_in, (s + j) * chunk + p, j + 1);
                MATH((_llk_math_eltwise_binary_sfpu_params_(ckernel::sfpu::add_to_tile0<n>, 0, 1, 0, VectorMode::RC)));
            };
            copy_tile(cb_in, p, 0);
            uint32_t s = 1;
            for (; s + 3 <= selected; s += 3) add.template operator()<3>(s);
            if constexpr ((selected - 1) % 3 == 2) add.template operator()<2>(s);
            if constexpr ((selected - 1) % 3 == 1) add.template operator()<1>(s);
            typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
            typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_sum, p);
            tile_regs_release();
        }
        cb_push_back(cb_sum, chunk);
        UNPACK(ring.fifo_rd_ptr = ring_read);
        UNPACK(ring.fifo_limit = ring_limit);
        cb_pop_front(cb_in, 1);
        compute_kernel_lib::tilize<chunk, cb_sum, cb_out>(1);
    }
#endif
}
