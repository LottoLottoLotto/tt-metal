// SPDX-License-Identifier: Apache-2.0
// Fused 64-core PLE dot-product gate + value multiply (replaces 10 TTNN ops in Mega-Trace!):
//   Inputs:  key_normed, query_normed, value [1, 4, M, 2048] BF16 TILE in L1 (M <= 16)
//   Compute: dot = sum_{d=0..2047}(key_normed * query_normed) / sqrt(2048)
//            sig = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))
//            out = value * sig
//   Output:  gated_val [1, 4, M, 2048] BF16 TILE in L1
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace ple_gate {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kCoresPerStream = 16;
constexpr uint32_t kTilesPerCore = 4;

constexpr uint32_t kK = 0;       // 4 tiles
constexpr uint32_t kQ = 1;       // 4 tiles
constexpr uint32_t kV = 2;       // 4 tiles
constexpr uint32_t kScaler = 3;  // 1 tile (1.0f)
constexpr uint32_t kProd = 4;    // 4 tiles (K * Q)
constexpr uint32_t kPart = 5;    // 1 tile (local row-sum)
constexpr uint32_t kGather = 6;  // 16 tiles (reducer)
constexpr uint32_t kDot = 7;     // 1 tile (summed dot on reducer)
constexpr uint32_t kSig = 8;     // 1 tile (broadcast sigmoid)
constexpr uint32_t kOut = 16;    // 4 tiles (V * sig)
}  // namespace ple_gate

#if defined(COMPILE_FOR_BRISC)
static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v = {static_cast<uint32_t>(b) << 16};
    return v.f;
}
static inline uint16_t f32_to_bf16(float x) {
    union { float f; uint32_t u; } v = {x};
    uint32_t rounding = 0x7FFFu + ((v.u >> 16) & 1u);
    return static_cast<uint16_t>((v.u + rounding) >> 16);
}
static inline float exact_sqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    union { float f; uint32_t u; } v = {x};
    v.u = 0x1fbd1df5u + (v.u >> 1);
    float y = v.f;
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    return y;
}
static inline float exact_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return 1e35f;
    constexpr float inv_ln2 = 1.4426950408889634f;
    constexpr float ln2 = 0.6931471805599453f;
    int32_t n = static_cast<int32_t>(x * inv_ln2 + (x >= 0.0f ? 0.5f : -0.5f));
    float r = x - static_cast<float>(n) * ln2;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.001388889f)))));
    union { uint32_t u; float f; } s = {static_cast<uint32_t>(n + 127) << 23};
    return p * s.f;
}
#endif

void kernel_main() {
    using namespace ple_gate;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t stream = get_arg_val<uint32_t>(0);
    const uint32_t local_id = get_arg_val<uint32_t>(1);
    const uint32_t reducer_noc_x = get_arg_val<uint32_t>(2);
    const uint32_t reducer_noc_y = get_arg_val<uint32_t>(3);

    const auto k_in = TensorAccessor(tensor_accessor::make_interleaved_dspec<PLE_K_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    const auto q_in = TensorAccessor(tensor_accessor::make_interleaved_dspec<PLE_Q_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(1), kTileBytes);
    const auto v_in = TensorAccessor(tensor_accessor::make_interleaved_dspec<PLE_V_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(2), kTileBytes);

    const uint32_t sem_reduce_addr = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* sem_reduce_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_reduce_addr);

    cb_reserve_back(kK, kTilesPerCore);
    cb_reserve_back(kQ, kTilesPerCore);
    cb_reserve_back(kV, kTilesPerCore);
    cb_reserve_back(kScaler, 1);
    if (local_id == 0) {
        cb_reserve_back(kGather, kCoresPerStream);
    }

    const uint32_t k_dst = get_write_ptr(kK);
    const uint32_t q_dst = get_write_ptr(kQ);
    const uint32_t v_dst = get_write_ptr(kV);
    const uint32_t sc_dst = get_write_ptr(kScaler);
    const uint32_t gather_base = get_write_ptr(kGather);
    const uint32_t col_base = local_id * kTilesPerCore;
    const uint32_t tile_base = stream * kCols + col_base;

    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        noc_async_read(get_noc_addr(tile_base + i, k_in), k_dst + i * kTileBytes, kTileBytes);
        noc_async_read(get_noc_addr(tile_base + i, q_in), q_dst + i * kTileBytes, kTileBytes);
#if PLE_V_BCAST
        noc_async_read(get_noc_addr(col_base + i, v_in), v_dst + i * kTileBytes, kTileBytes);
#else
        noc_async_read(get_noc_addr(tile_base + i, v_in), v_dst + i * kTileBytes, kTileBytes);
#endif
    }
    // Fill Face 0 + Face 1 of kScaler with BF16 1.0f = 0x3F80
    uint32_t* sp = reinterpret_cast<uint32_t*>(sc_dst);
    for (uint32_t k = 0; k < 256; k += 4) {
        sp[k] = 0x3F803F80u;
        sp[k + 1] = 0x3F803F80u;
        sp[k + 2] = 0x3F803F80u;
        sp[k + 3] = 0x3F803F80u;
    }
    noc_async_read_barrier();

    cb_push_back(kK, kTilesPerCore);
    cb_push_back(kQ, kTilesPerCore);
    cb_push_back(kV, kTilesPerCore);
    cb_push_back(kScaler, 1);

    // Send local partial row-sum (Face 0 = 512B covers rows 0..15 col 0) to stream reducer
    cb_wait_front(kPart, 1);
    const uint64_t dst_gather = get_noc_addr(reducer_noc_x, reducer_noc_y, gather_base + local_id * kTileBytes);
    noc_async_write(get_read_ptr(kPart), dst_gather, 512);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(reducer_noc_x, reducer_noc_y, sem_reduce_addr), 1);
    cb_pop_front(kPart, 1);

    if (local_id == 0) {
        noc_semaphore_wait(sem_reduce_ptr, kCoresPerStream);
        noc_semaphore_set(sem_reduce_ptr, 0);
        cb_push_back(kGather, kCoresPerStream);
    }
    noc_async_atomic_barrier();

#elif defined(COMPILE_FOR_BRISC)
    const uint32_t stream = get_arg_val<uint32_t>(0);
    const uint32_t local_id = get_arg_val<uint32_t>(1);
    const uint32_t mcast_sx = get_arg_val<uint32_t>(2);
    const uint32_t mcast_sy = get_arg_val<uint32_t>(3);
    const uint32_t mcast_ex = get_arg_val<uint32_t>(4);
    const uint32_t mcast_ey = get_arg_val<uint32_t>(5);
    const uint32_t num_rows = get_common_arg_val<uint32_t>(1);

    const uint32_t sem_mcast_addr = get_semaphore(1);
    const uint32_t sem_one_addr = get_semaphore(2);
    volatile tt_l1_ptr uint32_t* sem_mcast_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_mcast_addr);

    cb_reserve_back(kSig, 1);
    const uint32_t sig_addr = get_write_ptr(kSig);

    if (local_id == 0) {
        cb_wait_front(kDot, 1);
        const volatile uint16_t* dot_ptr = reinterpret_cast<const volatile uint16_t*>(get_read_ptr(kDot));
        uint16_t* dst = reinterpret_cast<uint16_t*>(sig_addr);
        constexpr float inv_sqrt_d = 0.02209708691207961f;  // 1 / sqrt(2048)
        for (uint32_t r = 0; r < num_rows; ++r) {
            float x = bf16_to_f32(dot_ptr[r * 16u]) * inv_sqrt_d;
            float ax = (x >= 0.0f) ? x : -x;
            if (ax < 1e-6f) ax = 1e-6f;
            float s = exact_sqrtf(ax);
            float g = (x > 0.0f) ? s : ((x < 0.0f) ? -s : 0.0f);
            float sig = 1.0f / (1.0f + exact_expf(-g));
            uint16_t b = f32_to_bf16(sig);
            const uint32_t f0 = r * 16u;
            const uint32_t f1 = 256u + r * 16u;
            for (uint32_t k = 0; k < 16u; ++k) {
                dst[f0 + k] = b;
                dst[f1 + k] = b;
            }
        }
        cb_pop_front(kDot, 1);
#if NOC_INDEX == 0
        const uint64_t mcast_data = get_noc_multicast_addr(mcast_sx, mcast_sy, mcast_ex, mcast_ey, sig_addr);
        const uint64_t mcast_sem = get_noc_multicast_addr(mcast_sx, mcast_sy, mcast_ex, mcast_ey, sem_mcast_addr);
#else
        const uint64_t mcast_data = get_noc_multicast_addr(mcast_ex, mcast_ey, mcast_sx, mcast_sy, sig_addr);
        const uint64_t mcast_sem = get_noc_multicast_addr(mcast_ex, mcast_ey, mcast_sx, mcast_sy, sem_mcast_addr);
#endif
        noc_async_write_multicast_loopback_src(sig_addr, mcast_data, 1024, kCoresPerStream);
        noc_semaphore_set_multicast_loopback_src(sem_one_addr, mcast_sem, kCoresPerStream);
        noc_async_write_barrier();
    }

    noc_semaphore_wait(sem_mcast_ptr, 1);
    noc_semaphore_set(sem_mcast_ptr, 0);
    cb_push_back(kSig, 1);

    const auto out_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    const uint32_t tile_base = stream * kCols + local_id * kTilesPerCore;
    cb_wait_front(kOut, kTilesPerCore);
    const uint32_t out_src = get_read_ptr(kOut);
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        noc_async_write(out_src + i * kTileBytes, get_noc_addr(tile_base + i, out_acc), kTileBytes);
    }
    noc_async_write_barrier();
    cb_pop_front(kOut, kTilesPerCore);

#elif defined(COMPILE_FOR_TRISC)
    const uint32_t local_id = get_arg_val<uint32_t>(0);

    // Phase 1: prod = K * Q (4 tiles) -> reduce row-sum into kPart (1 tile)
    binary_op_init_common(kK, kQ, kProd);
    mul_tiles_init(kK, kQ);
    cb_wait_front(kK, kTilesPerCore);
    cb_wait_front(kQ, kTilesPerCore);
    cb_reserve_back(kProd, kTilesPerCore);
    tile_regs_acquire();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        mul_tiles(kK, kQ, i, i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        pack_tile(i, kProd);
    }
    tile_regs_release();
    cb_push_back(kProd, kTilesPerCore);
    cb_pop_front(kK, kTilesPerCore);
    cb_pop_front(kQ, kTilesPerCore);

    cb_wait_front(kProd, kTilesPerCore);
    cb_wait_front(kScaler, 1);
    cb_reserve_back(kPart, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(kProd, kScaler, kPart);
    tile_regs_acquire();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(kProd, kScaler, i, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, kPart);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(kPart, 1);
    cb_pop_front(kProd, kTilesPerCore);
    cb_pop_front(kScaler, 1);

    // Phase 2 (reducer only): sum 16 partial row-sum tiles into kDot
    if (local_id == 0) {
        cb_wait_front(kGather, kCoresPerStream);
        cb_reserve_back(kDot, 1);
        copy_tile_to_dst_init_short(kGather);
        add_binary_tile_init();
        tile_regs_acquire();
        copy_tile(kGather, 0, 0);
        for (uint32_t i = 1; i < kCoresPerStream; ++i) {
            copy_tile(kGather, i, 1);
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, kDot);
        tile_regs_release();
        cb_push_back(kDot, 1);
        cb_pop_front(kGather, kCoresPerStream);
    }

    // Phase 3 (all 64 cores): out = value * sig
    cb_wait_front(kV, kTilesPerCore);
    cb_wait_front(kSig, 1);
    cb_reserve_back(kOut, kTilesPerCore);
    mul_tiles_init(kV, kSig);
    tile_regs_acquire();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        mul_tiles(kV, kSig, i, 0, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < kTilesPerCore; ++i) {
        pack_tile(i, kOut);
    }
    tile_regs_release();
    cb_push_back(kOut, kTilesPerCore);
    cb_pop_front(kV, kTilesPerCore);
    cb_pop_front(kSig, 1);
#endif
}
