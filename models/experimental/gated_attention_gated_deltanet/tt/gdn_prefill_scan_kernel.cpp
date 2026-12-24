// SPDX-License-Identifier: Apache-2.0
// GDN prefill rule, sequential part: one core per value head walks the chunks and carries the 128 x 128 state.
// Same arithmetic and rounding points as ttnn chunk_gdn_scan.cpp (Tenstorrent, Apache-2.0): every FPU operand still
// passes through a packed FLOAT32 tile (or the BF16 initial state). Differences that do not change bits:
//  * independent products share a DEST window;
//  * the operands of chunk c arrive in this core's L1 ring from gdn_prefill_prep_kernel.cpp, which documents the hand-off;
//  * the initial state is read straight from, and the final state (the SFPU FLOAT32 -> BF16 typecast) written straight
//    to, the live row-major L1 shards. Each core touches only its own head's rows.
// STATE_FP32=1 changes bits: the state update S * dl + k_dec^T @ v_new runs in one SFPU pass on full FLOAT32 operands. On
// the FPU every operand is cut toward zero to 10 (SrcB) or 9 (SrcA) fraction bits, once per 32 tokens, which shrinks the
// state of heads with almost no decay by half over 90K tokens.
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#if STATE_FP32
#include "api/compute/cb_api.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpu/ckernel_sfpu_converter.h"
// DEST tiles 0, 1 = tiles 0, 1 * scale + tiles 2, 3. One call for all eight faces; two vectors at a time hide the latency
// of the multiply-add.
static void state_update_tiles(uint32_t scale_bits) {
    using namespace sfpi;
    constexpr int kUpdate = 2 * 32;  // two tiles further, in SFPU strides
    const vFloat scale = ckernel::sfpu::Converter::as_float(scale_bits);
#pragma GCC unroll 8
    for (int i = 0; i < 2 * 32; i += 2) {
        vFloat a = dst_reg[0], b = dst_reg[1];
        vFloat ua = dst_reg[kUpdate], ub = dst_reg[kUpdate + 1];
        a = a * scale + ua;
        b = b * scale + ub;
        dst_reg[0] = a;
        dst_reg[1] = b;
        dst_reg += 2;
    }
}
#endif
#endif
#endif

namespace gdn_scan {
constexpr uint32_t kChunks = get_named_compile_time_arg_val("chunks");
constexpr uint32_t kDepth = get_named_compile_time_arg_val("depth");
constexpr uint32_t kProducers = get_named_compile_time_arg_val("producers");
constexpr uint32_t kBatch = get_named_compile_time_arg_val("batch");
constexpr uint32_t kGroups = 32 / kBatch;
constexpr uint32_t kK = 4, kV = 4, kKV = kK * kV;
// Hand-off ring, the indices of the producer's outputs.
constexpr uint32_t vbeta = 25, kd = 26, qdecay = 27, intra = 28, kdect = 29, dl = 30, tinv = 31;
constexpr uint32_t s_in = 0, s_a = 1, s_b = 2, kds = 3, qds = 4, diff = 5, vnew = 6, iv = 7, supd = 8, sdl = 9, out = 16;
constexpr uint32_t s_last = 10;  // the buffer of s_b, unpacked to DEST at full precision
[[maybe_unused]] constexpr uint32_t s_a_full = 12;  // the same view of s_a, only with STATE_FP32
constexpr uint32_t s_out = 11;
// The last chunk writes s_b's buffer, so it must not read it.
static_assert(kChunks % 2 == 0 || kChunks == 1);
#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t kRowBytes = 256;  // one state row, 128 BF16 values
// Calls f(noc address of 32 bytes in the live state, byte offset of the same face row in the kK x kV BF16 tiles).
template <typename F>
FORCE_INLINE void state_rows(F&& f) {
    const uint32_t shard_rows = get_common_arg_val<uint32_t>(0);
    const uint32_t state = get_common_arg_val<uint32_t>(1);
    uint32_t local = get_arg_val<uint32_t>(1);  // first row inside the first shard
    uint32_t shard = 2;                          // arg index of its packed core coordinate
    for (uint32_t row = 0; row < 128; ++row) {
        const uint32_t core = get_arg_val<uint32_t>(shard);
        const uint32_t address = state + local * kRowBytes;
        for (uint32_t t = 0; t < kV; ++t)
            for (uint32_t face = 0; face < 2; ++face)
                f(get_noc_addr(core & 0xffff, core >> 16, address + t * 64 + face * 32),
                  ((row / 32) * kV + t) * 2048 + ((row % 32) / 16) * 1024 + face * 512 + (row % 16) * 32);
        if (++local == shard_rows) {
            local = 0;
            ++shard;
        }
    }
}
#endif
}  // namespace gdn_scan

#if defined(COMPILE_FOR_TRISC)
namespace {
using namespace gdn_scan;
// n output tiles, four per DEST window; math(first tile, count) forms them in DEST 0..count - 1.
template <typename F>
FORCE_INLINE void emit(uint32_t cb, uint32_t n, F&& math) {
    cb_reserve_back(cb, n);
    for (uint32_t t = 0; t < n; t += 4) {
        tile_regs_acquire();
        math(t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) pack_tile(j, cb);
        tile_regs_release();
    }
    cb_push_back(cb, n);
}
// out[kV] = a[1, kK] @ s[kK, kV]
FORCE_INLINE void row_times_state(uint32_t a, uint32_t s, uint32_t cb) {
    emit(cb, kV, [&](uint32_t t) {
        for (uint32_t c = 0; c < 4; ++c)
            for (uint32_t r = 0; r < kK; ++r) matmul_tiles(a, s, r, r * kV + t + c, c);
    });
}
#if STATE_FP32
// next = s * dl + supd, two tiles per DEST window (0, 1 = state, 2, 3 = update). supd and the full views of s_a and s_b
// unpack straight to DEST. Those views are never waited for or popped: each buffer holds exactly one state, so their read
// pointers stay at its start, and the caller has waited on s itself. The BF16 initial state loses nothing through SrcA.
FORCE_INLINE void update_state(uint32_t s, uint32_t next) {
    const uint32_t full = s == s_a ? s_a_full : s == s_b ? s_last : s_in;
    cb_wait_front(dl, 1);
    cb_wait_front(supd, kKV);
    UNPACK(asm volatile("fence");)  // the ring slot was written by another core
    [[maybe_unused]] const uint32_t scale_bits = read_tile_value(dl, 0, 0);
    reconfig_data_format_srca(full);
    copy_tile_to_dst_init_short(full);
    MATH((SFPU_UNARY_INIT(identity)));
    cb_reserve_back(next, kKV);
    for (uint32_t t = 0; t < kKV; t += 2) {
        tile_regs_acquire();
        if (s == s_in) {
            reconfig_data_format_srca(s_in);
            copy_tile_to_dst_init_short(s_in);
        }
        for (uint32_t j = 0; j < 2; ++j) copy_tile(full, t + j, j);
        if (s == s_in) {
            reconfig_data_format_srca(supd);
            copy_tile_to_dst_init_short(supd);
        }
        for (uint32_t j = 0; j < 2; ++j) copy_tile(supd, t + j, 2 + j);
        MATH((_llk_math_eltwise_unary_sfpu_params_(state_update_tiles, 0, VectorMode::None, scale_bits)));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 2; ++j) pack_tile(j, next);
        tile_regs_release();
    }
    cb_push_back(next, kKV);
    cb_pop_front(dl, 1);
    cb_pop_front(supd, kKV);
    cb_pop_front(s, kKV);
}
#endif
FORCE_INLINE void step(uint32_t s, uint32_t next) {
    cb_wait_front(kd, kK);
    cb_wait_front(qdecay, kK);
    cb_wait_front(s, kKV);
    reconfig_data_format(s, kd);
    matmul_init(kd, s, 0);
    row_times_state(kd, s, kds);
    row_times_state(qdecay, s, qds);
    cb_pop_front(kd, kK);
    cb_pop_front(qdecay, kK);
#if !STATE_FP32
    cb_wait_front(dl, 1);
    reconfig_data_format(s, dl);
    mul_tiles_bcast_scalar_init_short(s, dl);
    emit(sdl, kKV, [&](uint32_t t) { for (uint32_t j = 0; j < 4; ++j) mul_tiles_bcast_scalar(s, dl, t + j, 0, j); });
    cb_pop_front(dl, 1);
    cb_pop_front(s, kKV);
#endif
    // v_new = T_inv @ (v_beta - kd @ S)
    cb_wait_front(vbeta, kV);
    cb_wait_front(kds, kV);
    reconfig_data_format(vbeta, kds);
    sub_tiles_init(vbeta, kds);
    emit(diff, kV, [&](uint32_t t) { for (uint32_t j = 0; j < 4; ++j) sub_tiles(vbeta, kds, t + j, t + j, j); });
    cb_pop_front(vbeta, kV);
    cb_pop_front(kds, kV);
    cb_wait_front(tinv, 1);
    cb_wait_front(diff, kV);
    reconfig_data_format(diff, tinv);
    matmul_init(tinv, diff, 0);
    emit(vnew, kV, [&](uint32_t t) { for (uint32_t j = 0; j < 4; ++j) matmul_tiles(tinv, diff, 0, t + j, j); });
    cb_pop_front(tinv, 1);
    cb_pop_front(diff, kV);
    // intra @ v_new, k_dec^T @ v_new
    cb_wait_front(vnew, kV);
    cb_wait_front(intra, 1);
    cb_wait_front(kdect, kK);
    emit(iv, kV, [&](uint32_t t) { for (uint32_t j = 0; j < 4; ++j) matmul_tiles(intra, vnew, 0, t + j, j); });
    emit(supd, kKV, [&](uint32_t t) {
        for (uint32_t j = 0; j < 4; ++j) matmul_tiles(kdect, vnew, (t + j) / kV, (t + j) % kV, j);
    });
    cb_pop_front(intra, 1);
    cb_pop_front(kdect, kK);
    cb_pop_front(vnew, kV);
    // o = q_decay @ S + intra @ v_new; S <- S * dl + k_dec^T @ v_new
    cb_wait_front(qds, kV);
    cb_wait_front(iv, kV);
    reconfig_data_format(qds, iv);
    add_tiles_init(qds, iv);
    emit(out, kV, [&](uint32_t t) { for (uint32_t j = 0; j < 4; ++j) add_tiles(qds, iv, t + j, t + j, j); });
    cb_pop_front(qds, kV);
    cb_pop_front(iv, kV);
#if STATE_FP32
    update_state(s, next);
#else
    cb_wait_front(sdl, kKV);
    cb_wait_front(supd, kKV);
    emit(next, kKV, [&](uint32_t t) { for (uint32_t j = 0; j < 4; ++j) add_tiles(sdl, supd, t + j, t + j, j); });
    cb_pop_front(sdl, kKV);
    cb_pop_front(supd, kKV);
#endif
}
}  // namespace
#endif

void kernel_main() {
    using namespace gdn_scan;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t head = get_arg_val<uint32_t>(0);
    cb_reserve_back(s_in, kKV);
    const uint32_t base = get_write_ptr(s_in);
    state_rows([&](uint64_t src, uint32_t offset) { noc_async_read(src, base + offset, 32); });
    noc_async_read_barrier();
    cb_push_back(s_in, kKV);
    // Publish chunks in order as they become valid; grant a slot again once compute has released all seven parts.
    constexpr uint32_t parts[7][2] = {{vbeta, 4}, {kd, 4}, {qdecay, 4}, {intra, 1}, {kdect, 4}, {dl, 1}, {tinv, 1}};
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    const uint32_t credit = get_semaphore(0);
    uint32_t pushed = 0;        // chunks handed to compute
    uint32_t granted = kDepth;  // chunks whose slot the producers may write
    while (pushed < kChunks || granted < kChunks) {
        invalidate_l1_cache();
        if (pushed < kChunks && ((*valid >> (4 * (pushed % kDepth))) & 15) == pushed / kDepth + 1) {
            for (const auto& p : parts) cb_push_back(p[0], p[1]);
            ++pushed;
        }
        if (granted < kChunks && granted + 1 - pushed <= kDepth) {
            // Free slots in every part: chunk granted - kDepth has been popped.
            bool free = true;
            for (const auto& p : parts) free = free && cb_pages_reservable_at_back(p[0], (granted + 1 - pushed) * p[1]);
            if (free) {
                const uint32_t batch = granted * kGroups + head / kBatch;
                const uint32_t producer = get_common_arg_val<uint32_t>(2 + batch % kProducers);
                noc_semaphore_inc(get_noc_addr(producer & 0xffff, producer >> 16, credit), 1u << (2 * (batch / kProducers)));
                ++granted;
            }
        }
    }
    noc_async_atomic_barrier();
#elif defined(COMPILE_FOR_BRISC)
    constexpr uint32_t fp32 = 4096;
    const uint32_t head = get_arg_val<uint32_t>(0);
    const auto o = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(2), fp32);
    for (uint32_t chunk = 0; chunk < kChunks; ++chunk) {
        cb_wait_front(out, kV);
        for (uint32_t t = 0; t < kV; ++t)
            noc_async_write(get_read_ptr(out) + t * fp32, o.get_noc_addr((head * kChunks + chunk) * kV + t), fp32);
        noc_async_writes_flushed();
        cb_pop_front(out, kV);
    }
    cb_wait_front(s_out, kKV);
    const uint32_t base = get_read_ptr(s_out);
    state_rows([&](uint64_t dst, uint32_t offset) { noc_async_write(base + offset, dst, 32); });
    noc_async_write_barrier();
    cb_pop_front(s_out, kKV);
#elif defined(COMPILE_FOR_TRISC)
    compute_kernel_hw_startup(kd, vbeta, out);
    pack_reconfig_data_format(out);
    for (uint32_t chunk = 0; chunk < kChunks; ++chunk)
        step(chunk == 0 ? s_in : chunk & 1 ? s_a : s_b, chunk + 1 == kChunks ? s_last : chunk & 1 ? s_b : s_a);
    // The ttnn.typecast(FLOAT32 -> BFLOAT16) of the final state.
    cb_wait_front(s_last, kKV);
    cb_reserve_back(s_out, kKV);
    reconfig_data_format_srca(s_last);
    pack_reconfig_data_format(s_out);
    copy_tile_to_dst_init_short(s_last);
    for (uint32_t t = 0; t < kKV; ++t) {
        tile_regs_acquire();
        copy_tile(s_last, t, 0);
        typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, s_out);
        tile_regs_release();
    }
    cb_push_back(s_out, kKV);
    cb_pop_front(s_last, kKV);
#endif
}
