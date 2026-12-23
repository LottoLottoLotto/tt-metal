// SPDX-License-Identifier: Apache-2.0
// GDN prefill rule, sequential part: one core per (value head, half of its 128 value channels) walks the chunks.
// Same arithmetic and rounding points as ttnn chunk_gdn_scan.cpp (Tenstorrent, Apache-2.0): every FPU operand still
// passes through a packed FLOAT32 tile (or the BF16 initial state). Differences that do not change bits:
//  * independent products share a DEST window; operands are prefetched DEPTH chunks ahead with one barrier per chunk;
//  * the initial state is read straight from, and the final state (the SFPU FLOAT32 -> BF16 typecast) written straight
//    to, the live row-major L1 shards. Each core touches only its own rows and channels.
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
#endif

namespace gdn_scan {
constexpr uint32_t kChunks = get_named_compile_time_arg_val("chunks");
constexpr uint32_t kK = 4, kV = 2, kKV = kK * kV;
constexpr uint32_t s_in = 0, vbeta = 1, kd = 2, qdecay = 3, kdect = 4, intra = 5, dl = 6, tinv = 7;
constexpr uint32_t s_a = 8, s_b = 9, kds = 10, qds = 11, diff = 12, vnew = 13, iv = 14, supd = 15, out = 16, sdl = 17;
constexpr uint32_t s_last = 18, s_out = 19;
#if !defined(COMPILE_FOR_TRISC)
constexpr uint32_t kPages = 19;
constexpr uint32_t kRowBytes = 256;  // one state row, 128 BF16 values
constexpr uint32_t kRows = 128;
// Calls f(noc address of 32 bytes in the live state, byte offset of the same face row in the kK x kV BF16 tiles).
template <typename F>
FORCE_INLINE void state_rows(F&& f) {
    const uint32_t half = get_arg_val<uint32_t>(1);
    const uint32_t shard_rows = get_common_arg_val<uint32_t>(1);
    const uint32_t state = get_common_arg_val<uint32_t>(2);
    uint32_t local = get_arg_val<uint32_t>(2);  // first row inside the first shard
    uint32_t shard = 3;                          // arg index of its packed core coordinate
    for (uint32_t row = 0; row < kRows; ++row) {
        const uint32_t core = get_arg_val<uint32_t>(shard);
        const uint32_t address = state + local * kRowBytes + half * kV * 64;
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

void kernel_main() {
    using namespace gdn_scan;
#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t fp32 = 4096;
    const uint32_t head = get_arg_val<uint32_t>(0);
    const uint32_t half = get_arg_val<uint32_t>(1);
    const auto in = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), fp32);
    cb_reserve_back(s_in, kKV);
    const uint32_t base = get_write_ptr(s_in);
    state_rows([&](uint64_t src, uint32_t offset) { noc_async_read(src, base + offset, 32); });
    noc_async_read_barrier();
    cb_push_back(s_in, kKV);
    // cb, tiles, first page of the item
    const uint32_t order[7][3] = {{vbeta, kV, half * kV}, {kd, kK, 4}, {qdecay, kK, 8}, {kdect, kK, 12},
                                  {intra, 1, 16}, {dl, 1, 17}, {tinv, 1, 18}};
    for (uint32_t chunk = 0; chunk < kChunks; ++chunk) {
        const uint32_t page = (head * kChunks + chunk) * kPages;
        for (const auto& o : order) {
            cb_reserve_back(o[0], o[1]);
            const uint32_t dst = get_write_ptr(o[0]);
            for (uint32_t t = 0; t < o[1]; ++t) noc_async_read(in.get_noc_addr(page + o[2] + t), dst + t * fp32, fp32);
        }
        noc_async_read_barrier();
        for (const auto& o : order) cb_push_back(o[0], o[1]);
    }
#elif defined(COMPILE_FOR_BRISC)
    constexpr uint32_t fp32 = 4096;
    const uint32_t head = get_arg_val<uint32_t>(0);
    const uint32_t half = get_arg_val<uint32_t>(1);
    const auto o = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), fp32);
    for (uint32_t chunk = 0; chunk < kChunks; ++chunk) {
        cb_wait_front(out, kV);
        for (uint32_t t = 0; t < kV; ++t)
            noc_async_write(get_read_ptr(out) + t * fp32, o.get_noc_addr((head * kChunks + chunk) * 4 + half * kV + t), fp32);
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
    for (uint32_t chunk = 0; chunk < kChunks; ++chunk) {
        const uint32_t s = chunk == 0 ? s_in : chunk & 1 ? s_a : s_b;
        const uint32_t next = chunk + 1 == kChunks ? s_last : chunk & 1 ? s_b : s_a;
        // kd @ S and q_decay @ S
        cb_wait_front(kd, kK);
        cb_wait_front(qdecay, kK);
        cb_wait_front(dl, 1);
        cb_wait_front(s, kKV);
        cb_reserve_back(kds, kV);
        cb_reserve_back(qds, kV);
        reconfig_data_format(s, kd);
        matmul_init(kd, s, 0);
        tile_regs_acquire();
        for (uint32_t c = 0; c < kV; ++c)
            for (uint32_t r = 0; r < kK; ++r) matmul_tiles(kd, s, r, r * kV + c, c);
        for (uint32_t c = 0; c < kV; ++c)
            for (uint32_t r = 0; r < kK; ++r) matmul_tiles(qdecay, s, r, r * kV + c, kV + c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < kV; ++c) pack_tile(c, kds);
        for (uint32_t c = 0; c < kV; ++c) pack_tile(kV + c, qds);
        tile_regs_release();
        cb_push_back(kds, kV);
        cb_push_back(qds, kV);
        cb_pop_front(kd, kK);
        cb_pop_front(qdecay, kK);
        // S * dl
        cb_reserve_back(sdl, kKV);
        reconfig_data_format(s, dl);
        mul_tiles_bcast_scalar_init_short(s, dl);
        for (uint32_t t = 0; t < kKV; t += 4) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; ++j) mul_tiles_bcast_scalar(s, dl, t + j, 0, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) pack_tile(j, sdl);
            tile_regs_release();
        }
        cb_push_back(sdl, kKV);
        cb_pop_front(dl, 1);
        cb_pop_front(s, kKV);
        // v_new = T_inv @ (v_beta - kd @ S)
        cb_wait_front(vbeta, kV);
        cb_wait_front(kds, kV);
        cb_reserve_back(diff, kV);
        reconfig_data_format(vbeta, kds);
        sub_tiles_init(vbeta, kds);
        tile_regs_acquire();
        for (uint32_t c = 0; c < kV; ++c) sub_tiles(vbeta, kds, c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < kV; ++c) pack_tile(c, diff);
        tile_regs_release();
        cb_push_back(diff, kV);
        cb_pop_front(vbeta, kV);
        cb_pop_front(kds, kV);
        cb_wait_front(tinv, 1);
        cb_wait_front(diff, kV);
        cb_reserve_back(vnew, kV);
        reconfig_data_format(diff, tinv);
        matmul_init(tinv, diff, 0);
        tile_regs_acquire();
        for (uint32_t c = 0; c < kV; ++c) matmul_tiles(tinv, diff, 0, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < kV; ++c) pack_tile(c, vnew);
        tile_regs_release();
        cb_push_back(vnew, kV);
        cb_pop_front(tinv, 1);
        cb_pop_front(diff, kV);
        // intra @ v_new, k_dec^T @ v_new
        cb_wait_front(vnew, kV);
        cb_wait_front(intra, 1);
        cb_wait_front(kdect, kK);
        cb_reserve_back(iv, kV);
        cb_reserve_back(supd, kKV);
        tile_regs_acquire();
        for (uint32_t c = 0; c < kV; ++c) matmul_tiles(intra, vnew, 0, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < kV; ++c) pack_tile(c, iv);
        tile_regs_release();
        cb_push_back(iv, kV);
        for (uint32_t t = 0; t < kKV; t += 4) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; ++j) matmul_tiles(kdect, vnew, (t + j) / kV, (t + j) % kV, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) pack_tile(j, supd);
            tile_regs_release();
        }
        cb_push_back(supd, kKV);
        cb_pop_front(intra, 1);
        cb_pop_front(kdect, kK);
        cb_pop_front(vnew, kV);
        // o = q_decay @ S + intra @ v_new; S <- S * dl + k_dec^T @ v_new
        cb_wait_front(qds, kV);
        cb_wait_front(iv, kV);
        cb_reserve_back(out, kV);
        reconfig_data_format(qds, iv);
        add_tiles_init(qds, iv);
        tile_regs_acquire();
        for (uint32_t c = 0; c < kV; ++c) add_tiles(qds, iv, c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < kV; ++c) pack_tile(c, out);
        tile_regs_release();
        cb_push_back(out, kV);
        cb_pop_front(qds, kV);
        cb_pop_front(iv, kV);
        cb_wait_front(sdl, kKV);
        cb_wait_front(supd, kKV);
        cb_reserve_back(next, kKV);
        for (uint32_t t = 0; t < kKV; t += 4) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; ++j) add_tiles(sdl, supd, t + j, t + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) pack_tile(j, next);
            tile_regs_release();
        }
        cb_push_back(next, kKV);
        cb_pop_front(sdl, kKV);
        cb_pop_front(supd, kKV);
    }
    // The ttnn.typecast(FLOAT32 -> BFLOAT16) of the final state; s_last unpacks to DEST at full precision.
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
