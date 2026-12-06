// SPDX-License-Identifier: Apache-2.0
// Fused 64-core (4 streams x 16 cores/stream, 4 tiles/core) Hyper-Connection Combine + Next RMSNorm + Scale + Pack:
//   hyper_out[s, r, c] = hyper_x[s, r, c] + inj_preact[r, s] * block_out[r, c]
//   hn_next[s, r, c]   = (hyper_out[s, r, c] / sqrt(mean(hyper_out[s, r]^2) + eps)) * next_norm_w[s, c]
// Replaces hc_combine (0.45 ms) + hc_rmsnorm_pack (1.02 ms) = 1.47 ms with ONE kernel across 79/80 HC boundaries!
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

namespace hc_combine_rmsnorm {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kCoresPerStream = 16;
constexpr uint32_t kTilesPerCore = 4;

constexpr uint32_t kHyper = 0;      // 4 tiles: hyper_x
constexpr uint32_t kBlock = 1;      // 4 tiles: block_out
constexpr uint32_t kScale = 2;      // 1 tile: broadcast inj_preact[r, stream]
constexpr uint32_t kInj = 3;        // 1 scratch tile: inj_raw
constexpr uint32_t kW = 4;          // 4 tiles: next_norm_w (row0 broadcast)
constexpr uint32_t kScaler = 5;     // 1 tile: 1/2048 (0x3A00 BF16)
constexpr uint32_t kTmp = 6;        // 4 tiles: scratch (scaled block_out, then hyper_out * next_norm_w)
constexpr uint32_t kX = 7;          // 4 tiles: hyper_out copy for RMSNorm TRISC
constexpr uint32_t kX2 = 8;         // 1 tile: sum_{i=0..3} x[i]^2
constexpr uint32_t kPart = 9;       // 1 tile: REDUCE_ROW(kX2) * (1/2048)
constexpr uint32_t kGather = 10;    // 16 tiles: gathered partials on reducer
constexpr uint32_t kInvRmsSrc = 11; // 1 tile: inv_rms computed on reducer
constexpr uint32_t kInvRms = 12;    // 1 tile: multicast inv_rms received by all 16 cores
constexpr uint32_t kHyperOut = 16;  // 4 tiles: output hyper_out -> BRISC writes to L1
constexpr uint32_t kHnOut = 17;     // 4 tiles: output hn_next -> BRISC writes to L1
}  // namespace hc_combine_rmsnorm

void kernel_main() {
    using namespace hc_combine_rmsnorm;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t stream = get_arg_val<uint32_t>(0);
    const uint32_t local_id = get_arg_val<uint32_t>(1);
    const uint32_t reducer_noc_x = get_arg_val<uint32_t>(2);
    const uint32_t reducer_noc_y = get_arg_val<uint32_t>(3);
    const uint32_t num_rows = get_common_arg_val<uint32_t>(4);

    const auto hyper_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_HYPER_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    const auto block_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_BLOCK_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(1), kTileBytes);
    const auto inj_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_INJ_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(2), kTileBytes);
#if HC_W_IS_RM
    const auto w_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(3), 4096u);
#else
    const auto w_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(3), kTileBytes);
#endif

    const uint32_t sem_reduce_addr = get_semaphore(0);
    const uint32_t sem_bcast_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* sem_reduce_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_reduce_addr);
    volatile tt_l1_ptr uint32_t* sem_bcast_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_addr);

    cb_reserve_back(kHyper, kTilesPerCore);
    cb_reserve_back(kBlock, kTilesPerCore);
    cb_reserve_back(kInj, 1);
    cb_reserve_back(kScale, 1);
    cb_reserve_back(kScaler, 1);
    cb_reserve_back(kW, kTilesPerCore);
    cb_reserve_back(kInvRms, 1);
    if (local_id == 0) {
        cb_reserve_back(kGather, kCoresPerStream);
    }

    const uint32_t hyper_dst = get_write_ptr(kHyper);
    const uint32_t block_dst = get_write_ptr(kBlock);
    const uint32_t inj_dst = get_write_ptr(kInj);
    const uint32_t scale_dst = get_write_ptr(kScale);
    const uint32_t scaler_dst = get_write_ptr(kScaler);
    const uint32_t w_dst = get_write_ptr(kW);
    const uint32_t gather_base = get_write_ptr(kGather);

    const uint32_t col_base = local_id * kTilesPerCore;
    const uint32_t tile_base = stream * kCols + col_base;

    // 1. Read hyper_x (4 tiles), block_out (4 tiles), inj_raw (1 tile) FIRST
    noc_async_read(get_noc_addr(0, inj_in), inj_dst, kTileBytes);
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        noc_async_read(get_noc_addr(tile_base + i, hyper_in), hyper_dst + i * kTileBytes, kTileBytes);
        noc_async_read(get_noc_addr(col_base + i, block_in), block_dst + i * kTileBytes, kTileBytes);
    }
    // Fill Face 0 + Face 1 of kScaler with BF16 1/2048 = 0x3A00
    uint32_t* sp = reinterpret_cast<uint32_t*>(scaler_dst);
    for (uint32_t k = 0; k < 256; k += 4) {
        sp[k] = 0x3A003A00u;
        sp[k + 1] = 0x3A003A00u;
        sp[k + 2] = 0x3A003A00u;
        sp[k + 3] = 0x3A003A00u;
    }
    noc_async_read_barrier();

    // Build 1 broadcast scale tile for this core's stream (pre-activated 2*sigmoid(inj_raw))
    volatile uint16_t* inj_ptr = reinterpret_cast<volatile uint16_t*>(inj_dst);
    uint16_t* sc_ptr = reinterpret_cast<uint16_t*>(scale_dst);
    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint16_t gb = inj_ptr[r * 16u + stream];
        const uint32_t f0 = r * 16u;
        const uint32_t f1 = 256u + r * 16u;
        for (uint32_t k = 0; k < 16u; ++k) {
            sc_ptr[f0 + k] = gb;
            sc_ptr[f1 + k] = gb;
        }
    }

    cb_push_back(kHyper, kTilesPerCore);
    cb_push_back(kBlock, kTilesPerCore);
    cb_push_back(kScale, 1);
    cb_push_back(kScaler, 1);
    cb_push_back(kInj, 1);
    cb_pop_front(kInj, 1);

    // 2. Issue DRAM read for next_norm_w in background while TRISC runs Combine + Phase 1!
#if HC_W_IS_RM
    // 16KB ROW_MAJOR [4, 2048]: read just 256B (128 BF16) into kInj scratch (already popped) — 32x less DRAM!
    noc_async_read(get_noc_addr(stream, w_in, local_id * 256u), inj_dst, 256u);
#else
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        noc_async_read(get_noc_addr(tile_base + i, w_in), w_dst + i * kTileBytes, kTileBytes);
    }
#endif

    // 3. Wait for local partial row-sum tile from TRISC, send Face 0 (512B) to stream reducer
    cb_wait_front(kPart, 1);
    const uint64_t dst_gather_noc = get_noc_addr(reducer_noc_x, reducer_noc_y, gather_base + local_id * kTileBytes);
    noc_async_write(get_read_ptr(kPart), dst_gather_noc, 512);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(reducer_noc_x, reducer_noc_y, sem_reduce_addr), 1);
    cb_pop_front(kPart, 1);

    if (local_id == 0) {
        noc_semaphore_wait(sem_reduce_ptr, kCoresPerStream);
        noc_semaphore_set(sem_reduce_ptr, 0);
        cb_push_back(kGather, kCoresPerStream);
    }

    // 4. Finish next_norm_w DRAM read + populate rows 0..num_rows-1 of kW tiles
    noc_async_read_barrier();
#if HC_W_IS_RM
    const volatile uint16_t* wrm = reinterpret_cast<const volatile uint16_t*>(inj_dst);
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        uint16_t* wp = reinterpret_cast<uint16_t*>(w_dst + i * kTileBytes);
        const uint32_t base_c = i * 32u;
        for (uint32_t r = 0; r < num_rows; ++r) {
            const uint32_t f0 = r * 16u;
            const uint32_t f1 = 256u + r * 16u;
            for (uint32_t k = 0; k < 16u; ++k) {
                wp[f0 + k] = wrm[base_c + k];
                wp[f1 + k] = wrm[base_c + 16u + k];
            }
        }
    }
#else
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
#endif
    cb_push_back(kW, kTilesPerCore);

    // 5. Wait for broadcast inv_rms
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

    const auto hyper_out_acc = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    const auto hn_out_acc = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(1), kTileBytes);
    const uint32_t tile_base = stream * kCols + local_id * kTilesPerCore;

    // 1. Write hyper_out (4 tiles) to L1 in parallel while TRISC runs Phase 1 RMSNorm!
    cb_wait_front(kHyperOut, kTilesPerCore);
    const uint32_t ho_src = get_read_ptr(kHyperOut);
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        noc_async_write(ho_src + i * kTileBytes, get_noc_addr(tile_base + i, hyper_out_acc), kTileBytes);
    }
    noc_async_write_barrier();
    cb_pop_front(kHyperOut, kTilesPerCore);

    // 2. Reducer multicasts inv_rms to all 16 cores in stream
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

    // 3. Write hn_next (4 tiles) to L1
    cb_wait_front(kHnOut, kTilesPerCore);
    const uint32_t hn_src = get_read_ptr(kHnOut);
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        noc_async_write(hn_src + i * kTileBytes, get_noc_addr(tile_base + i, hn_out_acc), kTileBytes);
    }
    noc_async_write_barrier();
    cb_pop_front(kHnOut, kTilesPerCore);

#elif defined(COMPILE_FOR_TRISC)
    const uint32_t local_id = get_arg_val<uint32_t>(0);
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(0);

    // Phase 0: hyper_out = hyper_x + scale * block_out -> pack to BOTH kHyperOut (for BRISC) and kX (for RMSNorm)
    cb_wait_front(kHyper, kTilesPerCore);
    cb_wait_front(kBlock, kTilesPerCore);
    cb_wait_front(kScale, 1);

    binary_op_init_common(kBlock, kScale, kTmp);
    mul_tiles_init(kBlock, kScale);
    tile_regs_acquire();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        mul_tiles(kBlock, kScale, i, 0, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(kTmp, kTilesPerCore);
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        pack_tile(i, kTmp);
    }
    tile_regs_release();
    cb_push_back(kTmp, kTilesPerCore);
    cb_pop_front(kBlock, kTilesPerCore);
    cb_pop_front(kScale, 1);

    cb_wait_front(kTmp, kTilesPerCore);
    add_tiles_init(kHyper, kTmp);
    tile_regs_acquire();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        add_tiles(kHyper, kTmp, i, i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(kHyperOut, kTilesPerCore);
    cb_reserve_back(kX, kTilesPerCore);
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        pack_tile(i, kHyperOut);
        pack_tile(i, kX);
    }
    tile_regs_release();
    cb_push_back(kHyperOut, kTilesPerCore);
    cb_push_back(kX, kTilesPerCore);
    cb_pop_front(kHyper, kTilesPerCore);
    cb_pop_front(kTmp, kTilesPerCore);

    // Phase 1: sum_{i=0..3} x[i]^2 -> kX2 -> REDUCE_ROW * (1/2048) -> kPart
    cb_wait_front(kX, kTilesPerCore);
    cb_wait_front(kScaler, 1);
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

    // Phase 1.5 (reducer only): sum 16 partials + eps -> rsqrt -> kInvRmsSrc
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

    // All 64 cores: kTmp = hyper_out * next_norm_w (runs hidden behind reducer+mcast!)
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

    // Phase 2: kHnOut = kTmp * bcast_col(inv_rms)
    cb_wait_front(kTmp, kTilesPerCore);
    cb_wait_front(kInvRms, 1);
    cb_reserve_back(kHnOut, kTilesPerCore);
    mul_bcast_cols_init_short(kTmp, kInvRms);
    tile_regs_acquire();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        mul_tiles_bcast_cols(kTmp, kInvRms, i, 0, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        pack_tile(i, kHnOut);
    }
    tile_regs_release();
    cb_push_back(kHnOut, kTilesPerCore);
    cb_pop_front(kTmp, kTilesPerCore);
    cb_pop_front(kInvRms, 1);
#endif
}
