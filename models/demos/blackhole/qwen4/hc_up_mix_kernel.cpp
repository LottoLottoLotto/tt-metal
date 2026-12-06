// SPDX-License-Identifier: Apache-2.0
// Fused 64-core Dual-NoC L1/DRAM Hyper-Connection w_up + Sigmoid + Mix-Reduce:
//   Input:  low_act [1, 1, M, 256] (8 BF16 tiles in L1)
//           w_up    [256, 8192]    (8 x 256 BFP8 or BFP4 tiles in DRAM)
//           hn      [1, 4, M, 2048] (or [1, 32, M, 256], 256 BF16 tiles in L1)
//   Output: mixed   [1, 1, M, 2048] (64 BF16 tiles in L1) = 0.25 * sum_{s=0..3} sigmoid(low_act @ w_up[s]) * hn[s]
// Replaces 110-core w_up matmul+sigmoid (0.91 ms) + 64-core hc_mix_reduce (0.33 ms) with ONE 64-core op (zero semaphores!).
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace hc_up_mix {
constexpr uint32_t kBf16Bytes = 2048;
constexpr uint32_t kWBytes = HC_W_TILE_BYTES;
constexpr uint32_t kCols = 64;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kKTiles = 8;
constexpr uint32_t kNTotal = 256;  // 4 * 64

constexpr uint32_t kLow = 0;   // 8 tiles BF16 (read by BRISC on NOC1)
constexpr uint32_t kW0 = 1;    // 16 tiles (s=0,1) BFP8/BFP4 (read by NCRISC on NOC0 in 1 burst!)
constexpr uint32_t kW1 = 4;    // 16 tiles (s=2,3) BFP8/BFP4 (read by BRISC on NOC1 in 1 burst!)
constexpr uint32_t kHn = 2;    // 4 tiles BF16 (read by BRISC on NOC1)
constexpr uint32_t kW8 = 3;    // 4 tiles BF16 (TRISC scratch: sigmoid(low @ w_up[s]))
constexpr uint32_t kOut = 16;  // 1 tile BF16
}  // namespace hc_up_mix

void kernel_main() {
    using namespace hc_up_mix;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);  // 0..63
    const auto w_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), kWBytes);

    // NCRISC (NOC0): stream s=0 (8 tiles) then s=1 (8 tiles) so TRISC starts matmul immediately!
    for (uint32_t s = 0; s < 2; ++s) {
        cb_reserve_back(kW0, kKTiles);
        const uint32_t w0_dst = get_write_ptr(kW0);
        const uint32_t n_col = s * kCols + col;
        for (uint32_t k = 0; k < kKTiles; ++k) {
            noc_async_read(get_noc_addr(k * kNTotal + n_col, w_in), w0_dst + k * kWBytes, kWBytes);
        }
        noc_async_read_barrier();
        cb_push_back(kW0, kKTiles);
    }

#elif defined(COMPILE_FOR_BRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t mcast_sx = get_common_arg_val<uint32_t>(4);
    const uint32_t mcast_sy = get_common_arg_val<uint32_t>(5);
    const uint32_t mcast_ex = get_common_arg_val<uint32_t>(6);
    const uint32_t mcast_ey = get_common_arg_val<uint32_t>(7);
    const auto low_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_LOW_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(0), kBf16Bytes);
    const auto hn_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_HN_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(1), kBf16Bytes);
    const auto out_acc = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(2), kBf16Bytes);
    const auto w_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(3), kWBytes);

    const uint32_t sem_low_addr = get_semaphore(0);
    const uint32_t sem_one_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* sem_low_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_low_addr);

    // 1. Core 0 reads low_act (8 L1 tiles = 16KB) ONCE and multicasts to all 64 cores (zero 64-way L1 contention!)
    cb_reserve_back(kLow, kKTiles);
    const uint32_t low_dst = get_write_ptr(kLow);
    if (col == 0) {
        for (uint32_t k = 0; k < kKTiles; ++k) {
            noc_async_read(get_noc_addr(k, low_in), low_dst + k * kBf16Bytes, kBf16Bytes);
        }
        noc_async_read_barrier();
#if NOC_INDEX == 0
        const uint64_t mcast_low = get_noc_multicast_addr(mcast_sx, mcast_sy, mcast_ex, mcast_ey, low_dst);
        const uint64_t mcast_sem = get_noc_multicast_addr(mcast_sx, mcast_sy, mcast_ex, mcast_ey, sem_low_addr);
#else
        const uint64_t mcast_low = get_noc_multicast_addr(mcast_ex, mcast_ey, mcast_sx, mcast_sy, low_dst);
        const uint64_t mcast_sem = get_noc_multicast_addr(mcast_ex, mcast_ey, mcast_sx, mcast_sy, sem_low_addr);
#endif
        noc_async_write_multicast_loopback_src(low_dst, mcast_low, kKTiles * kBf16Bytes, kCols);
        noc_semaphore_set_multicast_loopback_src(sem_one_addr, mcast_sem, kCols);
        noc_async_write_barrier();
    }
    noc_semaphore_wait(sem_low_ptr, 1);
    noc_semaphore_set(sem_low_ptr, 0);
    cb_push_back(kLow, kKTiles);

    // 2. BRISC (NOC1): read streams s=2,3 (16 DRAM tiles) + hn (4 L1 tiles) in parallel with NCRISC!
    cb_reserve_back(kW1, 2 * kKTiles);
    cb_reserve_back(kHn, kStreams);
    const uint32_t w1_dst = get_write_ptr(kW1);
    const uint32_t hn_dst = get_write_ptr(kHn);
    for (uint32_t s = 0; s < 2; ++s) {
        const uint32_t n_col = (s + 2) * kCols + col;
        for (uint32_t k = 0; k < kKTiles; ++k) {
            noc_async_read(get_noc_addr(k * kNTotal + n_col, w_in), w1_dst + (s * kKTiles + k) * kWBytes, kWBytes);
        }
    }
    for (uint32_t s = 0; s < kStreams; ++s) {
        noc_async_read(get_noc_addr(s * kCols + col, hn_in), hn_dst + s * kBf16Bytes, kBf16Bytes);
    }
    noc_async_read_barrier();
    cb_push_back(kW1, 2 * kKTiles);
    cb_push_back(kHn, kStreams);

    cb_wait_front(kOut, 1);
    noc_async_write(get_read_ptr(kOut), get_noc_addr(col, out_acc), kBf16Bytes);
    noc_async_write_barrier();
    cb_pop_front(kOut, 1);

#elif defined(COMPILE_FOR_TRISC)
    // fp32_dest_acc_en=False -> 8 BF16 DST regs (0..7): fuse sigmoid + mul(kHn) + reduce + 0.25 in ONE single DST pass!
    compute_kernel_hw_startup<SrcOrder::Reverse>(kLow, kW0, kOut);
    matmul_init(kLow, kW0);
    cb_wait_front(kLow, kKTiles);

    tile_regs_acquire();
    for (uint32_t s = 0; s < 2; ++s) {
        cb_wait_front(kW0, kKTiles);
        for (uint32_t k = 0; k < kKTiles; ++k) {
            matmul_tiles(kLow, kW0, k, k, s);
        }
        cb_pop_front(kW0, kKTiles);
    }

    cb_wait_front(kW1, 2 * kKTiles);
    for (uint32_t s = 0; s < 2; ++s) {
        for (uint32_t k = 0; k < kKTiles; ++k) {
            matmul_tiles(kLow, kW1, k, s * kKTiles + k, s + 2);
        }
    }
    cb_pop_front(kW1, 2 * kKTiles);
    cb_pop_front(kLow, kKTiles);

    sigmoid_tile_init();
    for (uint32_t s = 0; s < kStreams; ++s) {
        sigmoid_tile(s);
    }

    cb_wait_front(kHn, kStreams);
    reconfig_data_format_srca(kHn);
    copy_tile_to_dst_init_short(kHn);
    for (uint32_t s = 0; s < kStreams; ++s) {
        copy_tile(kHn, s, 4 + s);
    }
    cb_pop_front(kHn, kStreams);

    mul_binary_tile_init();
    for (uint32_t s = 0; s < kStreams; ++s) {
        mul_binary_tile(s, 4 + s, s);
    }
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3E800000u);  // 0.25f

    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(kOut, 1);
    pack_tile(0, kOut);
    tile_regs_release();
    cb_push_back(kOut, 1);
#endif
}
