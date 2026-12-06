// SPDX-License-Identifier: Apache-2.0
// Fused 64-core L1 Hyper-Connection combine for 1 <= M <= 16:
//   g[s, r] = 2.0 * sigmoid(inj_raw[0, 0, r, s])
//   hyper_out[0, s, r, c] = hyper_x[0, s, r, c] + g[s, r] * block_out[0, 0, r, c]
// Replaces sigmoid + mul(2) + slice + permute + mul + add (6 ops) with 1 op.
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace hc_combine {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kHyper = 0;   // 4 tiles
constexpr uint32_t kBlock = 1;   // 1 tile
constexpr uint32_t kScale = 2;   // 4 tiles (broadcast 2*sigmoid(inj_raw))
constexpr uint32_t kInj = 3;     // 1 scratch tile for inj_raw
constexpr uint32_t kOut = 16;    // 4 tiles

#if defined(COMPILE_FOR_NCRISC)
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    // Round-to-nearest-even
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Accurate float32 exp(-x) for sigmoid (max abs error < 1e-6, exact after BF16 rounding).
static inline float fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return 5.54e34f;
    const float log2e = 1.4426950408889634f;
    const float ln2 = 0.6931471805599453f;
    float z = x * log2e;
    int32_t k = static_cast<int32_t>(z >= 0.0f ? (z + 0.5f) : (z - 0.5f));
    float r = x - static_cast<float>(k) * ln2;
    // Degree-5 minimax / Taylor polynomial on [-ln2/2, ln2/2]
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    uint32_t pow2k = static_cast<uint32_t>(k + 127) << 23;
    float scale;
    __builtin_memcpy(&scale, &pow2k, sizeof(scale));
    return p * scale;
}
#endif
}  // namespace hc_combine

void kernel_main() {
    using namespace hc_combine;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_common_arg_val<uint32_t>(3);
    const uint32_t inj_tile_idx = get_common_arg_val<uint32_t>(4);
    const auto hyper_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_HYPER_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    const auto block_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_BLOCK_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(1), kTileBytes);
    const auto inj_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_INJ_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(2), kTileBytes);

    cb_reserve_back(kHyper, kStreams);
    cb_reserve_back(kBlock, 1);
    cb_reserve_back(kInj, 1);
    cb_reserve_back(kScale, kStreams);

    const uint32_t hyper_dst = get_write_ptr(kHyper);
    const uint32_t block_dst = get_write_ptr(kBlock);
    const uint32_t inj_dst = get_write_ptr(kInj);
    const uint32_t scale_dst = get_write_ptr(kScale);

    noc_async_read(get_noc_addr(inj_tile_idx, inj_in), inj_dst, kTileBytes);
    noc_async_read(get_noc_addr(col, block_in), block_dst, kTileBytes);
    for (uint32_t s = 0; s < kStreams; ++s) {
        noc_async_read(get_noc_addr(s * kCols + col, hyper_in), hyper_dst + s * kTileBytes, kTileBytes);
    }
    noc_async_read_barrier();

    // Populate broadcast scale tiles for rows 0..num_rows-1 (Face 0: cols 0..15, Face 1: cols 16..31)
    volatile uint16_t* inj_ptr = reinterpret_cast<volatile uint16_t*>(inj_dst);
    for (uint32_t s = 0; s < kStreams; ++s) {
        uint16_t* sc_ptr = reinterpret_cast<uint16_t*>(scale_dst + s * kTileBytes);
        for (uint32_t r = 0; r < num_rows; ++r) {
#if HC_INJ_PREACTIVATED
            uint16_t gb = inj_ptr[r * 16u + s];
#else
            float v = bf16_to_f32(inj_ptr[r * 16u + s]);
            float g = 2.0f / (1.0f + fast_expf(-v));
            uint16_t gb = f32_to_bf16(g);
#endif
            uint32_t f0 = r * 16u;
            uint32_t f1 = 256u + r * 16u;
            for (uint32_t k = 0; k < 16u; ++k) {
                sc_ptr[f0 + k] = gb;
                sc_ptr[f1 + k] = gb;
            }
        }
    }

    cb_push_back(kHyper, kStreams);
    cb_push_back(kBlock, 1);
    cb_push_back(kScale, kStreams);
    cb_push_back(kInj, 1);
    cb_pop_front(kInj, 1);
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const auto output = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    cb_wait_front(kOut, kStreams);
    const uint32_t src = get_read_ptr(kOut);
    for (uint32_t s = 0; s < kStreams; ++s) {
        noc_async_write(src + s * kTileBytes, get_noc_addr(s * kCols + col, output), kTileBytes);
    }
    noc_async_write_barrier();
    cb_pop_front(kOut, kStreams);
#elif defined(COMPILE_FOR_TRISC)
    // fp32_dest_acc_en=False -> 8 BF16 DST regs (0..7), compute all 4 streams in 1 single batch!
    binary_op_init_common(kBlock, kScale, kOut);
    cb_wait_front(kHyper, kStreams);
    cb_wait_front(kBlock, 1);
    cb_wait_front(kScale, kStreams);
    cb_reserve_back(kOut, kStreams);

    tile_regs_acquire();
    mul_tiles_init(kBlock, kScale);
    for (uint32_t s = 0; s < kStreams; ++s) {
        mul_tiles(kBlock, kScale, 0, s, s);
    }
    copy_tile_to_dst_init_short(kHyper);
    for (uint32_t s = 0; s < kStreams; ++s) {
        copy_tile(kHyper, s, 4 + s);
    }
    add_binary_tile_init();
    for (uint32_t s = 0; s < kStreams; ++s) {
        add_binary_tile(s, 4 + s, s);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t s = 0; s < kStreams; ++s) {
        pack_tile(s, kOut);
    }
    tile_regs_release();

    cb_push_back(kOut, kStreams);
    cb_pop_front(kHyper, kStreams);
    cb_pop_front(kBlock, 1);
    cb_pop_front(kScale, kStreams);
#endif
}
