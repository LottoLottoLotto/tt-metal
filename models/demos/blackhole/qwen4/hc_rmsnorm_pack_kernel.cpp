// SPDX-License-Identifier: Apache-2.0
// Fused 64-core (4 streams x 16 cores/stream, 4 tiles/core) L1 Hyper-Connection RMSNorm + scale + split-K pack:
//   hn_sk32[s*64 + c] = (hyper_x[s*64 + c] / sqrt(mean(hyper_x[s]^2) + eps)) * broadcast_row0(norm_w[s*64 + c])
// Replaces ttnn.rms_norm(hyper_x) + hc_scale_pack (2 ops -> 1 op, ~1.1 ms/step saved across 81 HCs).
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace hc_rmsnorm_pack {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kCoresPerStream = 16;
constexpr uint32_t kTilesPerCore = 4;

constexpr uint32_t kX = 0;          // 4 tiles: hyper_x
constexpr uint32_t kW = 1;          // 4 tiles: norm_w (row0 broadcast)
constexpr uint32_t kScaler = 2;     // 1 tile: 1/2048 (0x3A00 BF16)
constexpr uint32_t kX2 = 3;         // 1 tile: sum_{i=0..3} x[i]^2
constexpr uint32_t kPart = 4;       // 1 tile: REDUCE_ROW(kX2) * (1/2048)
constexpr uint32_t kGather = 5;     // 16 tiles: gathered partials on reducer
constexpr uint32_t kInvRmsSrc = 6;  // 1 tile: inv_rms computed on reducer
constexpr uint32_t kInvRms = 7;     // 1 tile: multicast inv_rms received by all 16 cores
constexpr uint32_t kTmp = 8;        // 4 tiles: norm_w * inv_rms
constexpr uint32_t kOut = 16;       // 4 tiles: output hn_sk
}  // namespace hc_rmsnorm_pack

void kernel_main() {
    using namespace hc_rmsnorm_pack;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t stream = get_arg_val<uint32_t>(0);
    const uint32_t local_id = get_arg_val<uint32_t>(1);
    const uint32_t reducer_noc_x = get_arg_val<uint32_t>(2);
    const uint32_t reducer_noc_y = get_arg_val<uint32_t>(3);
    const uint32_t num_rows = get_common_arg_val<uint32_t>(2);

    const auto x_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_X_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    const auto w_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(1), kTileBytes);

    const uint32_t sem_reduce_addr = get_semaphore(0);
    const uint32_t sem_bcast_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* sem_reduce_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_reduce_addr);
    volatile tt_l1_ptr uint32_t* sem_bcast_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_addr);

    cb_reserve_back(kX, kTilesPerCore);
    cb_reserve_back(kW, kTilesPerCore);
    cb_reserve_back(kScaler, 1);
    cb_reserve_back(kInvRms, 1);
    if (local_id == 0) {
        cb_reserve_back(kGather, kCoresPerStream);
    }

    const uint32_t x_dst = get_write_ptr(kX);
    const uint32_t w_dst = get_write_ptr(kW);
    const uint32_t scaler_dst = get_write_ptr(kScaler);
    const uint32_t gather_base = get_write_ptr(kGather);

    const uint32_t tile_base = stream * kCols + local_id * kTilesPerCore;
    // 1. Read hyper_x from L1 FIRST and push immediately so TRISC Phase 1 starts without waiting for DRAM norm_w!
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        noc_async_read(get_noc_addr(tile_base + i, x_in), x_dst + i * kTileBytes, kTileBytes);
    }
    // Fill Face 0 + Face 1 of kScaler with BF16 1/2048 = 0x3A00 (2^-11, exact) — rows 0..15 only (M <= 16)
    uint32_t* sp = reinterpret_cast<uint32_t*>(scaler_dst);
    for (uint32_t k = 0; k < 256; k += 4) {
        sp[k] = 0x3A003A00u;
        sp[k + 1] = 0x3A003A00u;
        sp[k + 2] = 0x3A003A00u;
        sp[k + 3] = 0x3A003A00u;
    }
    noc_async_read_barrier();
    cb_push_back(kX, kTilesPerCore);
    cb_push_back(kScaler, 1);

    // 2. Issue DRAM reads for norm_w in background while TRISC runs Phase 1 (x^2 + REDUCE_ROW)!
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        noc_async_read(get_noc_addr(tile_base + i, w_in), w_dst + i * kTileBytes, kTileBytes);
    }

    // 3. Wait for local partial row-sum tile from TRISC, send Face 0 (512B, rows 0..15) to stream reducer core
    cb_wait_front(kPart, 1);
    const uint64_t dst_gather_noc = get_noc_addr(reducer_noc_x, reducer_noc_y, gather_base + local_id * kTileBytes);
    noc_async_write(get_read_ptr(kPart), dst_gather_noc, 512);
    noc_async_write_barrier();
    const uint64_t dst_sem_noc = get_noc_addr(reducer_noc_x, reducer_noc_y, sem_reduce_addr);
    noc_semaphore_inc(dst_sem_noc, 1);
    cb_pop_front(kPart, 1);

    if (local_id == 0) {
        noc_semaphore_wait(sem_reduce_ptr, kCoresPerStream);
        noc_semaphore_set(sem_reduce_ptr, 0);
        cb_push_back(kGather, kCoresPerStream);
    }

    // 4. Finish norm_w DRAM read + broadcast row 0 while reducer computes rsqrt + multicasts inv_rms!
    noc_async_read_barrier();
    if (num_rows > 1) {
        for (uint32_t i = 0; i < kTilesPerCore; ++i) {
            uint16_t* wp = reinterpret_cast<uint16_t*>(w_dst + i * kTileBytes);
            for (uint32_t r = 1; r < num_rows; ++r) {
                const uint32_t f0 = r * 16u;
                const uint32_t f1 = 256u + r * 16u;
                for (uint32_t k = 0; k < 16u; ++k) {
                    wp[f0 + k] = wp[k];
                    wp[f1 + k] = wp[256u + k];
                }
            }
        }
    }
    cb_push_back(kW, kTilesPerCore);

    // Wait for broadcast inv_rms from stream reducer BRISC
    noc_semaphore_wait(sem_bcast_ptr, 1);
    noc_semaphore_set(sem_bcast_ptr, 0);
    cb_push_back(kInvRms, 1);
    noc_async_atomic_barrier();

#elif defined(COMPILE_FOR_BRISC)
    const uint32_t stream = get_arg_val<uint32_t>(0);
    const uint32_t local_id = get_arg_val<uint32_t>(1);
    const uint32_t mcast_start_x = get_arg_val<uint32_t>(2);
    const uint32_t mcast_start_y = get_arg_val<uint32_t>(3);
    const uint32_t mcast_end_x = get_arg_val<uint32_t>(4);
    const uint32_t mcast_end_y = get_arg_val<uint32_t>(5);

    if (local_id == 0) {
        cb_wait_front(kInvRmsSrc, 1);
        const uint32_t src_addr = get_read_ptr(kInvRmsSrc);
        const uint32_t dst_inv_addr = get_write_ptr(kInvRms);
        const uint32_t sem_bcast_addr = get_semaphore(1);
        const uint32_t sem_one_addr = get_semaphore(2);
#if NOC_INDEX == 0
        const uint64_t mcast_inv = get_noc_multicast_addr(
            mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, dst_inv_addr);
        const uint64_t mcast_sem = get_noc_multicast_addr(
            mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, sem_bcast_addr);
#else
        const uint64_t mcast_inv = get_noc_multicast_addr(
            mcast_end_x, mcast_end_y, mcast_start_x, mcast_start_y, dst_inv_addr);
        const uint64_t mcast_sem = get_noc_multicast_addr(
            mcast_end_x, mcast_end_y, mcast_start_x, mcast_start_y, sem_bcast_addr);
#endif
        noc_async_write_multicast_loopback_src(src_addr, mcast_inv, 512, kCoresPerStream);
        noc_semaphore_set_multicast_loopback_src(sem_one_addr, mcast_sem, kCoresPerStream);
        noc_async_write_barrier();
        cb_pop_front(kInvRmsSrc, 1);
    }

    const auto output = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    cb_wait_front(kOut, kTilesPerCore);
    const uint32_t out_src = get_read_ptr(kOut);
    const uint32_t tile_base = stream * kCols + local_id * kTilesPerCore;
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        noc_async_write(out_src + i * kTileBytes, get_noc_addr(tile_base + i, output), kTileBytes);
    }
    noc_async_write_barrier();
    cb_pop_front(kOut, kTilesPerCore);

#elif defined(COMPILE_FOR_TRISC)
    const uint32_t local_id = get_arg_val<uint32_t>(0);
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(0);

    // Phase 1: sum_{i=0..3} x[i]^2 -> kX2 -> REDUCE_ROW * (1/2048) -> kPart
    cb_wait_front(kX, kTilesPerCore);
    cb_wait_front(kScaler, 1);

    binary_op_init_common(kX, kX, kX2);
    mul_tiles_init(kX, kX);
    tile_regs_acquire();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        mul_tiles(kX, kX, i, i, i);
    }
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(kX2, 1);
    pack_tile(0, kX2);
    tile_regs_release();
    cb_push_back(kX2, 1);

    cb_wait_front(kX2, 1);
    cb_reserve_back(kPart, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(kX2, kScaler, kPart);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(kX2, kScaler, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, kPart);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(kPart, 1);
    cb_pop_front(kX2, 1);
    cb_pop_front(kScaler, 1);

    // Phase 1.5: On non-reducer cores, compute kTmp = hyper_x * norm_w IN PARALLEL while reducer runs sum(16)+rsqrt+mcast!
    if (local_id == 0) {
        cb_wait_front(kGather, kCoresPerStream);
        cb_reserve_back(kInvRmsSrc, 1);
        copy_tile_to_dst_init_short(kGather);
        add_binary_tile_init();
        tile_regs_acquire();
        copy_tile(kGather, 0, 0);
        for (uint32_t i = 1; i < kCoresPerStream; ++i) {
            copy_tile(kGather, i, 1);
            add_binary_tile(0, 1, 0);
        }
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, kInvRmsSrc);
        tile_regs_release();
        cb_push_back(kInvRmsSrc, 1);
        cb_pop_front(kGather, kCoresPerStream);
    }

    // All 64 cores: kTmp = hyper_x * norm_w (runs completely hidden behind reducer+mcast on 60/64 cores!)
    cb_wait_front(kW, kTilesPerCore);
    cb_reserve_back(kTmp, kTilesPerCore);
    mul_tiles_init(kX, kW);
    tile_regs_acquire();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        mul_tiles(kX, kW, i, i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        pack_tile(i, kTmp);
    }
    tile_regs_release();
    cb_push_back(kTmp, kTilesPerCore);
    cb_pop_front(kW, kTilesPerCore);
    cb_pop_front(kX, kTilesPerCore);

    // Phase 2 (all 64 cores): kOut = kTmp * bcast_col(inv_rms)
    cb_wait_front(kTmp, kTilesPerCore);
    cb_wait_front(kInvRms, 1);
    cb_reserve_back(kOut, kTilesPerCore);
    mul_bcast_cols_init_short(kTmp, kInvRms);
    tile_regs_acquire();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        mul_tiles_bcast_cols(kTmp, kInvRms, i, 0, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        pack_tile(i, kOut);
    }
    tile_regs_release();
    cb_push_back(kOut, kTilesPerCore);
    cb_pop_front(kTmp, kTilesPerCore);
    cb_pop_front(kInvRms, 1);
#endif
}
