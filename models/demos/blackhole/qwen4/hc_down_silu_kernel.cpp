// SPDX-License-Identifier: Apache-2.0
// Fused 72-core (9 N-cols x 8 K-chunks) L1/DRAM Hyper-Connection w_down_inj + Split-K Reduce + SiLU/2*Sigmoid:
//   Input:  hn [1, 4, M, 2048] (or [1, 32, M, 256], 256 BF16 tiles in L1)
//           w_down_inj [8192, 288] (256 x 9 BFP8 or BFP4 tiles in DRAM)
//   Output: low_act [1, 1, M, 256] (8 BF16 tiles in L1, SiLU applied)
//           inj_raw [1, 1, M, 32]  (1 BF16 tile in L1, 2*sigmoid applied)
// Replaces w_down_inj_sk32 (32c matmul) + hc_sumk_silu (9c sum+SiLU) with ONE 72-core fused op!
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace hc_down_silu {
constexpr uint32_t kBf16Bytes = 2048;
constexpr uint32_t kWBytes = HC_W_TILE_BYTES;
constexpr uint32_t kNCols = HC_N_COLS;
constexpr uint32_t kChunks = 8;
constexpr uint32_t kTilesPerChunk = 32;  // 256 / 8 = 32 K-tiles per core
constexpr uint32_t kBlock = 8;           // double-buffered 8-tile K-block (only 4 barriers!)

constexpr uint32_t kA = 0;       // 16 tiles (2 x 8) BF16 (read by BRISC on NOC1!)
constexpr uint32_t kB = 1;       // 16 tiles (2 x 8) BFP8/BFP4 (read by NCRISC on NOC0!)
constexpr uint32_t kPart = 2;    // 1 tile BF16
constexpr uint32_t kGather = 3;  // 8 tiles BF16 (on reducer y==0)
constexpr uint32_t kOut = 16;    // 1 tile BF16 (on reducer y==0)
}  // namespace hc_down_silu

void kernel_main() {
    using namespace hc_down_silu;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);       // 0..8
    const uint32_t k_chunk = get_arg_val<uint32_t>(1);   // 0..7
    const uint32_t red_x = get_arg_val<uint32_t>(2);
    const uint32_t red_y = get_arg_val<uint32_t>(3);

    const auto b_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(1), kWBytes);

    const uint32_t sem_addr = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);

    if (k_chunk == 0) {
        cb_reserve_back(kGather, kChunks);
    }
    const uint32_t gather_base = get_write_ptr(kGather);
    const uint32_t k_start = k_chunk * kTilesPerChunk;

    for (uint32_t kb = 0; kb < kTilesPerChunk; kb += kBlock) {
        cb_reserve_back(kB, kBlock);
        const uint32_t b_dst = get_write_ptr(kB);
        for (uint32_t j = 0; j < kBlock; ++j) {
            const uint32_t k = k_start + kb + j;
            noc_async_read(get_noc_addr(k * kNCols + col, b_in), b_dst + j * kWBytes, kWBytes);
        }
        noc_async_read_barrier();
        cb_push_back(kB, kBlock);
    }

    // Send local partial tile (Face 0 + Face 1 = 1024B covers all rows 0..15, cols 0..31) to column reducer (col, 0)
    cb_wait_front(kPart, 1);
    const uint64_t dst_gather = get_noc_addr(red_x, red_y, gather_base + k_chunk * kBf16Bytes);
    noc_async_write(get_read_ptr(kPart), dst_gather, 1024);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(red_x, red_y, sem_addr), 1);
    cb_pop_front(kPart, 1);

    if (k_chunk == 0) {
        noc_semaphore_wait(sem_ptr, kChunks);
        noc_semaphore_set(sem_ptr, 0);
        cb_push_back(kGather, kChunks);
    }
    noc_async_atomic_barrier();

#elif defined(COMPILE_FOR_BRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t k_chunk = get_arg_val<uint32_t>(1);
    const auto a_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_A_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(2), kBf16Bytes);
    const uint32_t k_start = k_chunk * kTilesPerChunk;
    for (uint32_t kb = 0; kb < kTilesPerChunk; kb += kBlock) {
        cb_reserve_back(kA, kBlock);
        const uint32_t a_dst = get_write_ptr(kA);
        for (uint32_t j = 0; j < kBlock; ++j) {
            const uint32_t k = k_start + kb + j;
            noc_async_read(get_noc_addr(k, a_in), a_dst + j * kBf16Bytes, kBf16Bytes);
        }
        noc_async_read_barrier();
        cb_push_back(kA, kBlock);
    }
    if (k_chunk == 0) {
        const auto low_out = TensorAccessor(
            tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(0), kBf16Bytes);
        const auto inj_out = TensorAccessor(
            tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(1), kBf16Bytes);
        cb_wait_front(kOut, 1);
        const uint32_t src = get_read_ptr(kOut);
        if (col < 8) {
            noc_async_write(src, get_noc_addr(col, low_out), kBf16Bytes);
        } else {
            noc_async_write(src, get_noc_addr(0, inj_out), kBf16Bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(kOut, 1);
    }

#elif defined(COMPILE_FOR_TRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t k_chunk = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup<SrcOrder::Reverse>(kA, kB, kPart);
    matmul_init(kA, kB);
    tile_regs_acquire();
    for (uint32_t kb = 0; kb < kTilesPerChunk; kb += kBlock) {
        cb_wait_front(kA, kBlock);
        cb_wait_front(kB, kBlock);
        for (uint32_t j = 0; j < kBlock; ++j) {
            matmul_tiles(kA, kB, j, j, 0);
        }
        cb_pop_front(kA, kBlock);
        cb_pop_front(kB, kBlock);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(kPart, 1);
    pack_tile(0, kPart);
    tile_regs_release();
    cb_push_back(kPart, 1);

    if (k_chunk == 0) {
        cb_wait_front(kGather, kChunks);
        cb_reserve_back(kOut, 1);
        reconfig_data_format(kGather, kGather);
        copy_tile_to_dst_init_short(kGather);
        add_binary_tile_init();
        tile_regs_acquire();
        copy_tile(kGather, 0, 0);
        for (uint32_t i = 1; i < kChunks; ++i) {
            copy_tile(kGather, i, 1);
            add_binary_tile(0, 1, 0);
        }
        if (col < 8) {
            silu_tile_init();
            silu_tile(0);
        } else {
            sigmoid_tile_init();
            sigmoid_tile(0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, 0x40000000u);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, kOut);
        tile_regs_release();
        cb_push_back(kOut, 1);
        cb_pop_front(kGather, kChunks);
    }
#endif
}
