// SPDX-License-Identifier: Apache-2.0
// Fused 110-core DRAM-streaming prefill Hyper-Connection combine for T = 32*rows_tiles:
//   g[s, r] = 2.0 * sigmoid(inj_raw[0, 0, r, s])
//   hyper_out[0, s, r, c] = hyper_x[0, s, r, c] + g[s, r] * block_out[0, 0, r, c]
// Uses mul_tiles_bcast_cols so NCRISC fills only 32 col-0 entries per stream ONCE per tile_row.
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace hc_pf_comb {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kHyper = 0;   // 8 tiles (double-buffered)
constexpr uint32_t kBlock = 1;   // 2 tiles (double-buffered)
constexpr uint32_t kScale = 2;   // 8 tiles (double-buffered across tr transitions)
constexpr uint32_t kInj = 3;     // 1 scratch tile for inj_raw
constexpr uint32_t kOut = 16;    // 8 tiles (double-buffered)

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
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline float fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return 5.54e34f;
    const float log2e = 1.4426950408889634f;
    const float ln2 = 0.6931471805599453f;
    float z = x * log2e;
    int32_t k = static_cast<int32_t>(z >= 0.0f ? (z + 0.5f) : (z - 0.5f));
    float r = x - static_cast<float>(k) * ln2;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    uint32_t pow2k = static_cast<uint32_t>(k + 127) << 23;
    float scale;
    __builtin_memcpy(&scale, &pow2k, sizeof(scale));
    return p * scale;
}
#endif
}  // namespace hc_pf_comb

void kernel_main() {
    using namespace hc_pf_comb;
    const uint32_t begin = get_arg_val<uint32_t>(0);
    const uint32_t end = get_arg_val<uint32_t>(1);
    const uint32_t stream_stride = get_common_arg_val<uint32_t>(3);  // rows_tiles * 64
#if defined(COMPILE_FOR_NCRISC)
    const auto hyper_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    const auto block_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(1), kTileBytes);
    const auto inj_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(2), kTileBytes);

    cb_reserve_back(kInj, 1);
    const uint32_t inj_dst = get_write_ptr(kInj);
    uint32_t cached_tr = 0xFFFFFFFFu;

    for (uint32_t item = begin; item < end; ++item) {
        const uint32_t tr = item / kCols;
        const bool need_inj = (tr != cached_tr);
        if (need_inj) {
            cb_reserve_back(kScale, kStreams);
            noc_async_read(get_noc_addr(tr, inj_in), inj_dst, kTileBytes);
        }
        cb_reserve_back(kHyper, kStreams);
        cb_reserve_back(kBlock, 1);
        const uint32_t hyper_dst = get_write_ptr(kHyper);
        const uint32_t block_dst = get_write_ptr(kBlock);

        noc_async_read(get_noc_addr(item, block_in), block_dst, kTileBytes);
        for (uint32_t s = 0; s < kStreams; ++s) {
            noc_async_read(get_noc_addr(s * stream_stride + item, hyper_in), hyper_dst + s * kTileBytes, kTileBytes);
        }
        noc_async_read_barrier();

        if (need_inj) {
            const uint32_t scale_dst = get_write_ptr(kScale);
            volatile uint16_t* inj_ptr = reinterpret_cast<volatile uint16_t*>(inj_dst);
            for (uint32_t s = 0; s < kStreams; ++s) {
                uint16_t* sc = reinterpret_cast<uint16_t*>(scale_dst + s * kTileBytes);
                for (uint32_t r = 0; r < 16u; ++r) {
                    float v0 = bf16_to_f32(inj_ptr[r * 16u + s]);
                    sc[r * 16u] = f32_to_bf16(2.0f / (1.0f + fast_expf(-v0)));
                    float v1 = bf16_to_f32(inj_ptr[512u + r * 16u + s]);
                    sc[512u + r * 16u] = f32_to_bf16(2.0f / (1.0f + fast_expf(-v1)));
                }
            }
            cb_push_back(kScale, kStreams);
            cached_tr = tr;
        }

        cb_push_back(kHyper, kStreams);
        cb_push_back(kBlock, 1);
    }
    cb_push_back(kInj, 1);
    cb_pop_front(kInj, 1);
#elif defined(COMPILE_FOR_BRISC)
    const auto output = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    for (uint32_t item = begin; item < end; ++item) {
        cb_wait_front(kOut, kStreams);
        const uint32_t src = get_read_ptr(kOut);
        for (uint32_t s = 0; s < kStreams; ++s) {
            noc_async_write(src + s * kTileBytes, get_noc_addr(s * stream_stride + item, output), kTileBytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(kOut, kStreams);
    }
    noc_async_write_barrier();
#elif defined(COMPILE_FOR_TRISC)
    init_bcast<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(kBlock, kScale, kOut);
    uint32_t cached_tr = 0xFFFFFFFFu;
    for (uint32_t item = begin; item < end; ++item) {
        const uint32_t tr = item / kCols;
        if (tr != cached_tr) {
            if (cached_tr != 0xFFFFFFFFu) {
                cb_pop_front(kScale, kStreams);
            }
            cb_wait_front(kScale, kStreams);
            cached_tr = tr;
        }
        cb_wait_front(kHyper, kStreams);
        cb_wait_front(kBlock, 1);
        cb_reserve_back(kOut, kStreams);

        tile_regs_acquire();
        mul_bcast_cols_init_short(kBlock, kScale);
        for (uint32_t s = 0; s < kStreams; ++s) {
            mul_tiles_bcast_cols(kBlock, kScale, 0, s, s);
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
    }
    if (cached_tr != 0xFFFFFFFFu) {
        cb_pop_front(kScale, kStreams);
    }
#endif
}
