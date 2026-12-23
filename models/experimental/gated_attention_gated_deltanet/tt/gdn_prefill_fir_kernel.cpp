// SPDX-License-Identifier: Apache-2.0
// GDN prefill K=4 causal FIR + SiLU + Q/K/V split straight from the projection output, BF16, B=1, D=8192.
//   projection [1, rows * 32, in_stride * 32] TILE DRAM, columns 0..255 are Q|K|V before the convolution
//   history    [1, 3, 8192] ROW_MAJOR on one L1 core: the three tokens before this chunk (the live conv state)
//   taps       4 x [1, 1, 8192] TILE DRAM
// out[t] = silu(((x[t-3] * w0 + x[t-2] * w1) + x[t-1] * w2) + x[t] * w3), rounded to BF16 after every step, which is
// the arithmetic of fused_fir_kernel.cpp: the 16-bit DEST rounds each step, so the accumulator never leaves DEST.
// The core that owns row 0 of a column reads that column's history and then replaces it by tokens
// valid_len - 3 .. valid_len - 1, so the concat, the state slice and the state copies disappear.
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#endif

namespace gdn_fir {
constexpr uint32_t kTile = 2048;
constexpr uint32_t kCols = 256;
constexpr uint32_t kOldest = 0, kTap0 = 1, kInputs = 2, kTaps = 3, kScratch = 6, kOut = 16;
constexpr uint32_t kRows = get_named_compile_time_arg_val("rows");
#if defined(COMPILE_FOR_NCRISC)
constexpr uint32_t kHalf = 32;       // one face row
constexpr uint32_t kRowBytes = 16384;  // one history row
FORCE_INLINE uint32_t offset(uint32_t row, uint32_t half) { return (row / 16) * 1024 + half * 512 + (row % 16) * kHalf; }
FORCE_INLINE void local(uint32_t src, uint32_t dst, uint32_t bytes) { noc_async_read(get_noc_addr(src), dst, bytes); }
// The tap's logical first row in every row, by integer copies.
FORCE_INLINE void broadcast_tap(uint32_t address) {
    auto p = reinterpret_cast<volatile uint32_t*>(address);
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t src = offset(0, half) / 4;
        for (uint32_t row = 1; row < 32; ++row) {
            const uint32_t dst = offset(row, half) / 4;
            for (uint32_t word = 0; word < 8; ++word) p[dst + word] = p[src + word];
        }
    }
}
// A tail holds the last three rows before a tile: [half][row 0..2] face rows, 96 B per half.
constexpr uint32_t kTailHalf = 3 * kHalf;
FORCE_INLINE void save_tail(uint32_t tile, uint32_t tail) {
    for (uint32_t half = 0; half < 2; ++half) local(tile + offset(29, half), tail + half * kTailHalf, kTailHalf);
}
// dst row r = row r - shift of the tail|tile sequence.
FORCE_INLINE void shift_tile(uint32_t tile, uint32_t tail, uint32_t dst, uint32_t shift) {
    const uint32_t s = shift * kHalf;
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t top = half * 512, bottom = 1024 + half * 512;
        local(tail + half * kTailHalf + kTailHalf - s, dst + top, s);
        local(tile + top, dst + top + s, 512 - s);
        local(tile + top + 512 - s, dst + bottom, s);
        local(tile + bottom, dst + bottom + s, 512 - s);
    }
}
#endif
}  // namespace gdn_fir

void kernel_main() {
    using namespace gdn_fir;
    const uint32_t begin = get_arg_val<uint32_t>(0);  // items are column-major: col * rows + row
    const uint32_t end = get_arg_val<uint32_t>(1);
#if defined(COMPILE_FOR_NCRISC)
    const auto dram = tensor_accessor::make_interleaved_dspec<true>();
    const auto input = TensorAccessor(dram, get_common_arg_val<uint32_t>(0), kTile);
    const uint32_t state = get_common_arg_val<uint32_t>(5);
    const uint64_t state_noc = get_noc_addr(get_common_arg_val<uint32_t>(6), get_common_arg_val<uint32_t>(7), state);
    const uint32_t valid_len = get_common_arg_val<uint32_t>(8);
    const uint32_t in_stride = get_common_arg_val<uint32_t>(9);
    cb_reserve_back(kScratch, 2);
    const uint32_t spare = get_write_ptr(kScratch);   // one tile
    uint32_t tail = spare + kTile;                     // two alternating tails, then the three history rows
    uint32_t next_tail = tail + 256;
    const uint32_t history = tail + 512;
    uint32_t row = begin % kRows;
    uint32_t col = begin / kRows;
    bool fresh = true;
    for (uint32_t item = begin; item < end; ++item) {
        if (fresh) {
            cb_reserve_back(kTap0, 1);
            cb_reserve_back(kTaps, 3);
            const uint32_t first = get_write_ptr(kTap0);
            const uint32_t others = get_write_ptr(kTaps);
            for (uint32_t tap = 0; tap < 4; ++tap) {
                const auto weight = TensorAccessor(dram, get_common_arg_val<uint32_t>(1 + tap), kTile);
                noc_async_read(weight.get_noc_addr(col), tap == 0 ? first : others + (tap - 1) * kTile, kTile);
            }
            if (row != 0) {
                noc_async_read(input.get_noc_addr((row - 1) * in_stride + col), spare, kTile);
            } else {
                for (uint32_t r = 0; r < 3; ++r) noc_async_read(state_noc + r * kRowBytes + col * 64, history + r * 64, 64);
            }
            noc_async_read_barrier();
            if (row != 0) {
                save_tail(spare, tail);
                noc_async_read_barrier();
            } else {
                for (uint32_t r = 0; r < 3; ++r) {
                    for (uint32_t half = 0; half < 2; ++half)
                        local(history + r * 64 + half * kHalf, tail + half * kTailHalf + r * kHalf, kHalf);
                }
                noc_async_read_barrier();
                // New history: rows valid_len .. valid_len + 2 of [history | tokens].
                uint32_t loaded = 0xFFFFFFFFu;
                for (uint32_t r = 0; r < 3; ++r) {
                    const uint32_t source = valid_len + r;
                    const uint64_t dst = state_noc + r * kRowBytes + col * 64;
                    if (source < 3) {
                        noc_async_write(history + source * 64, dst, 64);
                        continue;
                    }
                    const uint32_t token = source - 3;
                    if (token / 32 != loaded) {
                        noc_async_writes_flushed();
                        loaded = token / 32;
                        noc_async_read(input.get_noc_addr(loaded * in_stride + col), spare, kTile);
                        noc_async_read_barrier();
                    }
                    noc_async_write(spare + offset(token % 32, 0), dst, kHalf);
                    noc_async_write(spare + offset(token % 32, 1), dst + kHalf, kHalf);
                }
                noc_async_writes_flushed();
            }
            broadcast_tap(first);
            for (uint32_t tap = 0; tap < 3; ++tap) broadcast_tap(others + tap * kTile);
            cb_push_back(kTap0, 1);
            cb_push_back(kTaps, 3);
            fresh = false;
        }
        cb_reserve_back(kOldest, 1);
        cb_reserve_back(kInputs, 3);
        const uint32_t oldest = get_write_ptr(kOldest);
        const uint32_t inputs = get_write_ptr(kInputs);
        const uint32_t tile = inputs + 2 * kTile;
        noc_async_read(input.get_noc_addr(row * in_stride + col), tile, kTile);
        noc_async_read_barrier();
        shift_tile(tile, tail, oldest, 3);
        shift_tile(tile, tail, inputs, 2);
        shift_tile(tile, tail, inputs + kTile, 1);
        save_tail(tile, next_tail);
        noc_async_read_barrier();
        cb_push_back(kOldest, 1);
        cb_push_back(kInputs, 3);
        const uint32_t swap = tail;
        tail = next_tail;
        next_tail = swap;
        if (++row == kRows) {
            row = 0;
            ++col;
            fresh = true;
        }
    }
    noc_async_write_barrier();
#elif defined(COMPILE_FOR_BRISC)
    const auto dram = tensor_accessor::make_interleaved_dspec<true>();
    const auto q = TensorAccessor(dram, get_common_arg_val<uint32_t>(0), kTile);
    const auto k = TensorAccessor(dram, get_common_arg_val<uint32_t>(1), kTile);
    const auto v = TensorAccessor(dram, get_common_arg_val<uint32_t>(2), kTile);
    uint32_t row = begin % kRows;
    uint32_t col = begin / kRows;
    for (uint32_t item = begin; item < end; ++item) {
        cb_wait_front(kOut, 1);
        const uint64_t dst = col < 64    ? q.get_noc_addr(row * 64 + col)
                             : col < 128 ? k.get_noc_addr(row * 64 + col - 64)
                                         : v.get_noc_addr(row * 128 + col - 128);
        noc_async_write(get_read_ptr(kOut), dst, kTile);
        noc_async_writes_flushed();
        cb_pop_front(kOut, 1);
        if (++row == kRows) {
            row = 0;
            ++col;
        }
    }
    noc_async_write_barrier();
#elif defined(COMPILE_FOR_TRISC)
    unary_op_init_common(kOldest, kOut);
    uint32_t row = begin % kRows;
    bool fresh = true;
    for (uint32_t item = begin; item < end; ++item) {
        if (fresh) {
            cb_wait_front(kTap0, 1);
            cb_wait_front(kTaps, 3);
            fresh = false;
        }
        cb_wait_front(kOldest, 1);
        cb_wait_front(kInputs, 3);
        tile_regs_acquire();
        copy_tile_to_dst_init_short_with_dt(kTaps, kOldest);
        copy_tile(kOldest, 0, 0);
        copy_tile_to_dst_init_short_with_dt(kOldest, kTap0);
        copy_tile(kTap0, 0, 1);
        copy_tile_to_dst_init_short_with_dt(kTap0, kInputs);
        for (uint32_t tap = 0; tap < 3; ++tap) copy_tile(kInputs, tap, 2 + tap);
        copy_tile_to_dst_init_short_with_dt(kInputs, kTaps);
        for (uint32_t tap = 0; tap < 3; ++tap) copy_tile(kTaps, tap, 5 + tap);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        addcmul_tile_init();
        for (uint32_t tap = 0; tap < 3; ++tap)
            addcmul_tile<DataFormat::Float16_b>(0, 2 + tap, 5 + tap, 0, 0x3f800000u);
        silu_tile_init();
        silu_tile(0);
        tile_regs_commit();
        cb_pop_front(kOldest, 1);
        cb_pop_front(kInputs, 3);
        cb_reserve_back(kOut, 1);
        tile_regs_wait();
        pack_tile(0, kOut);
        tile_regs_release();
        cb_push_back(kOut, 1);
        if (++row == kRows) {
            row = 0;
            fresh = true;
            cb_pop_front(kTap0, 1);
            cb_pop_front(kTaps, 3);
        }
    }
#endif
}
