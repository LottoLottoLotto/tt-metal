// SPDX-License-Identifier: Apache-2.0
// GDN prefill rule, state-independent part of every (value head, 32-token chunk) item, BATCH items at a time.
// Same arithmetic and rounding points as ttnn chunk_gdn_prep.cpp (Tenstorrent, Apache-2.0) at Ct = 1: every FPU
// operand still passes through a packed FLOAT32 tile. Differences that do not change bits:
//  * each step runs for the whole batch, four tiles per DEST window;
//  * the two 16x16 Horner inversions share one block-diagonal tile;
//  * beta and g are read token-major (column h of tile c), so no head permute is needed;
//  * the seven results of an item go straight into the L1 ring of the core that scans its head (see below).
//
// Hand-off to gdn_prefill_scan_kernel.cpp. Producer p runs batches p, p + PRODUCERS, ...; batch = chunk * GROUPS + group,
// so every producer works in chunk order. The seven hand-off CBs have the same address on every core of the program and
// hold DEPTH chunks on the scan side; chunk c lives in slot c % DEPTH.
//  * credit (semaphore 0, on the producer): two bits per batch of this producer, counting the scan cores of the batch
//    that have freed slot c % DEPTH. The first DEPTH chunks need no credit.
//  * valid (semaphore 1, on the scan core): four bits per slot, counting how often the slot has been filled.
// Both only ever count up, in separate bit fields, by remote atomics; dispatch zeroes them before every launch.
// A producer only waits for scan cores that wait for batches with lower numbers, so the chain cannot lock up.
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/compute/reconfig_data_format.h"
#endif

namespace gdn_prep {
constexpr uint32_t kBatch = get_named_compile_time_arg_val("batch");
constexpr uint32_t kW = 4;  // tiles per head row (128 channels), for keys and values
constexpr uint32_t q = 0, k = 1, v = 2, g = 3, beta = 4, eye = 5, tril = 6, ones = 7, mask_diag = 8, mask_low = 9;
constexpr uint32_t sq = 10, rs = 11, inv = 12, qn = 13, kn = 14, kbeta = 15, scratch = 16;
constexpr uint32_t decay = 17, dexp = 18, dfac = 19, drow = 20, t1 = 21, t2 = 22, lmask = 23, nd = 24;
constexpr uint32_t o_vbeta = 25, o_kd = 26, o_qdecay = 27, o_intra = 28, o_kdect = 29, o_dl = 30, o_tinv = 31;
constexpr uint32_t kGroups = 32 / kBatch;  // batches per chunk
constexpr uint32_t kProducers = get_named_compile_time_arg_val("producers");
constexpr uint32_t kDepth = get_named_compile_time_arg_val("depth");
constexpr uint32_t kBatches = get_named_compile_time_arg_val("chunks") * kGroups;
}  // namespace gdn_prep

#if defined(COMPILE_FOR_NCRISC)
namespace {
FORCE_INLINE void zero(uint32_t address, uint32_t bytes) {
    for (; bytes > 0; bytes -= 512, address += 512) noc_async_read(get_noc_addr(MEM_ZEROS_BASE), address, 512);
}
template <typename F>
FORCE_INLINE void constant(uint32_t cb, F&& on) {
    cb_reserve_back(cb, 1);
    const uint32_t address = get_write_ptr(cb);
    zero(address, 4096);
    noc_async_read_barrier();
    auto p = reinterpret_cast<volatile uint32_t*>(address);
    for (uint32_t i = 0; i < 32; ++i)
        for (uint32_t j = 0; j < 32; ++j)
            if (on(i, j)) p[(i / 16) * 512 + (j / 16) * 256 + (i % 16) * 16 + j % 16] = 0x3f800000u;
    cb_push_back(cb, 1);
}
}  // namespace
#endif

#if defined(COMPILE_FOR_TRISC)
namespace {
using namespace gdn_prep;
FORCE_INLINE void need(uint32_t cb, uint32_t n) { cb_wait_front(cb, n); }
FORCE_INLINE void drop(uint32_t cb, uint32_t n) { cb_pop_front(cb, n); }

// n output tiles, four per DEST window; math(i, dst) forms tile i.
template <typename F>
FORCE_INLINE void emit(uint32_t out, uint32_t n, F&& math) {
    cb_reserve_back(out, n);
    for (uint32_t t = 0; t < n; t += 4) {
        const uint32_t m = n - t < 4 ? n - t : 4;
        tile_regs_acquire();
        math(t, m);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < m; ++j) pack_tile(j, out);
        tile_regs_release();
    }
    cb_push_back(out, n);
}
// Elementwise with b fixed (step 0) or walking (step 1).
void mul(uint32_t a, uint32_t b, uint32_t step, uint32_t out, uint32_t n) {
    reconfig_data_format(a, b);
    mul_tiles_init(a, b);
    emit(out, n, [&](uint32_t t, uint32_t m) { for (uint32_t j = 0; j < m; ++j) mul_tiles(a, b, t + j, (t + j) * step, j); });
}
void add(uint32_t a, uint32_t step, uint32_t b, uint32_t out, uint32_t n) {
    reconfig_data_format(a, b);
    add_tiles_init(a, b);
    emit(out, n, [&](uint32_t t, uint32_t m) { for (uint32_t j = 0; j < m; ++j) add_tiles(a, b, (t + j) * step, t + j, j); });
}
void sub(uint32_t a, uint32_t b, uint32_t out, uint32_t n) {
    reconfig_data_format(a, b);
    sub_tiles_init(a, b);
    emit(out, n, [&](uint32_t t, uint32_t m) { for (uint32_t j = 0; j < m; ++j) sub_tiles(a, b, t + j, t + j, j); });
}
// One product per output tile; a fixed (step 0) or walking.
void mm(uint32_t a, uint32_t step, uint32_t b, uint32_t out, uint32_t n) {
    reconfig_data_format(b, a);
    matmul_init(a, b, 0);
    emit(out, n, [&](uint32_t t, uint32_t m) { for (uint32_t j = 0; j < m; ++j) matmul_tiles(a, b, (t + j) * step, t + j, j); });
}
// out[i] = a[i, :] @ b[i, :]^T over the four key tiles.
void gram(uint32_t a, uint32_t b, uint32_t out, uint32_t n) {
    reconfig_data_format(b, a);
    matmul_init(a, b, 1);
    emit(out, n, [&](uint32_t t, uint32_t m) {
        for (uint32_t j = 0; j < m; ++j)
            for (uint32_t c = 0; c < kW; ++c) matmul_tiles(a, b, (t + j) * kW + c, (t + j) * kW + c, j);
    });
}
void rowsum(uint32_t a, uint32_t out, uint32_t n) {
    reconfig_data_format(ones, a);
    matmul_init(a, ones, 0);
    emit(out, n, [&](uint32_t t, uint32_t m) {
        for (uint32_t j = 0; j < m; ++j)
            for (uint32_t c = 0; c < kW; ++c) matmul_tiles(a, ones, (t + j) * kW + c, 0, j);
    });
}
// a has width tiles per item, scaled per row by column 0 of col[item].
void scale_rows(uint32_t a, uint32_t col, uint32_t out, uint32_t n) {
    reconfig_data_format(a, col);
    mul_bcast_cols_init_short(a, col);
    emit(out, n * kW, [&](uint32_t t, uint32_t m) {
        for (uint32_t j = 0; j < m; ++j) mul_tiles_bcast_cols(a, col, t + j, (t + j) / kW, j);
    });
}
void exp_of(uint32_t a, uint32_t out, uint32_t n) {
    reconfig_data_format_srca(a);
    copy_tile_to_dst_init_short(a);
    exp_tile_init();
    emit(out, n, [&](uint32_t t, uint32_t m) {
        for (uint32_t j = 0; j < m; ++j) copy_tile(a, t + j, j);
        for (uint32_t j = 0; j < m; ++j) exp_tile(j);
    });
}
void transposed(uint32_t a, uint32_t out, uint32_t n) {
    reconfig_data_format_srca(a);
    transpose_init(a);
    emit(out, n, [&](uint32_t t, uint32_t m) { for (uint32_t j = 0; j < m; ++j) transpose_tile(a, t + j, j); });
}
// x / sqrt(sum(x^2) + eps) [* scale]
void normalize(uint32_t x, uint32_t out, uint32_t n, bool scaled) {
    mul(x, x, 1, sq, n * kW);
    need(sq, n * kW);
    rowsum(sq, rs, n);
    need(rs, n);
    drop(sq, n * kW);
    reconfig_data_format_srca(rs);
    emit(inv, n, [&](uint32_t t, uint32_t m) {
        copy_tile_to_dst_init_short(rs);
        for (uint32_t j = 0; j < m; ++j) copy_tile(rs, t + j, j);
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < m; ++j) add_unary_tile(j, get_named_compile_time_arg_val("eps"));
        rsqrt_tile_init();
        for (uint32_t j = 0; j < m; ++j) rsqrt_tile(j);
        if (scaled) {
            binop_with_scalar_tile_init();
            for (uint32_t j = 0; j < m; ++j) mul_unary_tile(j, get_named_compile_time_arg_val("scale"));
        }
    });
    need(inv, n);
    drop(rs, n);
    scale_rows(x, inv, out, n);
    drop(inv, n);
    drop(x, n * kW);
}

void prep() {
    constexpr uint32_t n = kBatch;
    need(q, n * kW);
    need(k, n * kW);
    need(v, n * kW);
    need(g, n);
    need(beta, n);
    scale_rows(v, beta, o_vbeta, n);
    drop(v, n * kW);
    normalize(k, kn, n, false);
    normalize(q, qn, n, true);
    mm(tril, 0, g, decay, n);
    mm(ones, 0, g, t1, n);  // g_sum
    need(kn, n * kW);
    scale_rows(kn, beta, kbeta, n);
    drop(beta, n);
    drop(g, n);
    need(decay, n);
    exp_of(decay, dexp, n);
    transposed(decay, drow, n);
    need(t1, n);
    sub(t1, decay, t2, n);
    need(t2, n);
    drop(t1, n);
    exp_of(t2, dfac, n);
    drop(t2, n);
    // L_mask = tril(exp(tril(decay_i - decay_j)))
    reconfig_data_format(ones, decay);
    mul_bcast_cols_init_short(ones, decay);
    emit(t1, n, [&](uint32_t t, uint32_t m) { for (uint32_t j = 0; j < m; ++j) mul_tiles_bcast_cols(ones, decay, 0, t + j, j); });
    need(t1, n);
    need(drow, n);
    drop(decay, n);
    reconfig_data_format(t1, drow);
    sub_bcast_rows_init_short(t1, drow);
    emit(t2, n, [&](uint32_t t, uint32_t m) { for (uint32_t j = 0; j < m; ++j) sub_tiles_bcast_rows(t1, drow, t + j, t + j, j); });
    need(t2, n);
    drop(t1, n);
    drop(drow, n);
    mul(t2, tril, 0, t1, n);
    need(t1, n);
    drop(t2, n);
    exp_of(t1, t2, n);
    need(t2, n);
    drop(t1, n);
    mul(t2, tril, 0, lmask, n);
    drop(t2, n);
    // -N = diag(M) - M, M = (k_beta @ k^T) * L_mask
    need(kbeta, n * kW);
    gram(kbeta, kn, t1, n);
    need(lmask, n);
    need(t1, n);
    mul(t1, lmask, 1, t2, n);
    need(t2, n);
    drop(t1, n);
    mul(t2, eye, 0, t1, n);
    need(t1, n);
    sub(t1, t2, rs, n);
    need(rs, n);
    drop(t1, n);
    drop(t2, n);
    // T_inv = (I + N)^-1: Horner on the two diagonal 16x16 blocks at once, then the exact off-diagonal block.
    reconfig_data_format_srca(rs);
    copy_tile_to_dst_init_short(rs);
    emit(t1, n, [&](uint32_t t, uint32_t m) { for (uint32_t j = 0; j < m; ++j) copy_tile(rs, t + j, j); });
    need(t1, n);
    drop(rs, n);
    mul(t1, mask_diag, 0, nd, n);
    mul(t1, mask_low, 0, rs, n);
    drop(t1, n);
    need(nd, n);
    add(eye, 0, nd, t2, n);
    need(t2, n);
    for (uint32_t m = 2; m < 16; ++m) {
        mm(nd, 1, t2, t1, n);
        need(t1, n);
        drop(t2, n);
        add(eye, 0, t1, t2, n);
        need(t2, n);
        drop(t1, n);
    }
    drop(nd, n);
    need(rs, n);
    mm(t2, 1, rs, t1, n);
    need(t1, n);
    drop(rs, n);
    mm(t1, 1, t2, rs, n);
    mul(t2, mask_diag, 0, nd, n);
    drop(t1, n);
    drop(t2, n);
    need(rs, n);
    need(nd, n);
    add(nd, 1, rs, o_tinv, n);
    drop(rs, n);
    drop(nd, n);
    // Hand-off operands of the scan.
    need(dexp, n);
    scale_rows(kbeta, dexp, o_kd, n);
    drop(kbeta, n * kW);
    need(qn, n * kW);
    gram(qn, kn, t1, n);
    scale_rows(qn, dexp, o_qdecay, n);
    drop(qn, n * kW);
    need(dfac, n);
    scale_rows(kn, dfac, sq, n);
    drop(kn, n * kW);
    need(t1, n);
    mul(t1, lmask, 1, o_intra, n);
    drop(t1, n);
    drop(lmask, n);
    need(sq, n * kW);
    transposed(sq, o_kdect, n * kW);
    drop(sq, n * kW);
    mul(dfac, dexp, 1, o_dl, n);
    drop(dfac, n);
    drop(dexp, n);
}
}  // namespace
#endif

void kernel_main() {
    using namespace gdn_prep;
    const uint32_t producer = get_arg_val<uint32_t>(0);
    [[maybe_unused]] constexpr uint32_t n = kBatch;
#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t bf16 = 2048, fp32 = 4096;
    const auto dram = tensor_accessor::make_interleaved_dspec<true>();
    const auto q_in = TensorAccessor(dram, get_common_arg_val<uint32_t>(0), bf16);
    const auto k_in = TensorAccessor(dram, get_common_arg_val<uint32_t>(1), bf16);
    const auto v_in = TensorAccessor(dram, get_common_arg_val<uint32_t>(2), bf16);
    const auto g_in = TensorAccessor(dram, get_common_arg_val<uint32_t>(3), fp32);
    const auto b_in = TensorAccessor(dram, get_common_arg_val<uint32_t>(4), bf16);
    const uint32_t valid_len = get_common_arg_val<uint32_t>(5);
    // The first column of g and beta is rewritten per item; the rest of their buffers stays zero.
    zero(get_write_ptr(g), kBatch * fp32);
    zero(get_write_ptr(beta), kBatch * fp32);
    constant(eye, [](uint32_t i, uint32_t j) { return i == j; });
    constant(tril, [](uint32_t i, uint32_t j) { return j <= i; });
    constant(ones, [](uint32_t, uint32_t) { return true; });
    constant(mask_diag, [](uint32_t i, uint32_t j) { return (i < 16) == (j < 16); });
    constant(mask_low, [](uint32_t i, uint32_t j) { return i >= 16 && j < 16; });
    cb_reserve_back(scratch, 1);
    const uint32_t g_tiles = get_write_ptr(scratch);
    const uint32_t b_tiles = g_tiles + fp32;
    for (uint32_t batch = producer; batch < kBatches; batch += kProducers) {
        const uint32_t chunk = batch / kGroups, first = chunk * 32;
        const uint32_t valid = valid_len <= first ? 0 : valid_len - first < 32 ? valid_len - first : 32;
        const uint32_t cbs[3] = {q, k, v};
        uint32_t base[3];
        for (uint32_t s = 0; s < 3; ++s) {
            cb_reserve_back(cbs[s], n * kW);
            base[s] = get_write_ptr(cbs[s]);
        }
        cb_reserve_back(g, n);
        cb_reserve_back(beta, n);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t head = (batch % kGroups) * kBatch + i;
            const uint32_t at = i * kW * bf16;
            if (valid == 0) {
                for (uint32_t s = 0; s < 3; ++s) zero(base[s] + at, kW * bf16);
                continue;
            }
            for (uint32_t c = 0; c < kW; ++c) {
                noc_async_read(q_in.get_noc_addr(chunk * 64 + (head / 2) * kW + c), base[0] + at + c * bf16, bf16);
                noc_async_read(k_in.get_noc_addr(chunk * 64 + (head / 2) * kW + c), base[1] + at + c * bf16, bf16);
                noc_async_read(v_in.get_noc_addr(chunk * 128 + head * kW + c), base[2] + at + c * bf16, bf16);
            }
        }
        if (valid != 0) {
            noc_async_read(g_in.get_noc_addr(chunk), g_tiles, fp32);
            noc_async_read(b_in.get_noc_addr(chunk), b_tiles, bf16);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t head = (batch % kGroups) * kBatch + i;
            auto g_src = reinterpret_cast<volatile uint32_t*>(g_tiles);
            auto b_src = reinterpret_cast<volatile uint16_t*>(b_tiles);
            auto g_dst = reinterpret_cast<volatile uint32_t*>(get_write_ptr(g) + i * fp32);
            auto b_dst = reinterpret_cast<volatile uint32_t*>(get_write_ptr(beta) + i * fp32);
            for (uint32_t row = 0; row < 32; ++row) {
                const uint32_t dst = (row / 16) * 512 + (row % 16) * 16;
                const uint32_t src = dst + (head / 16) * 256 + head % 16;
                g_dst[dst] = row < valid ? g_src[src] : 0;
                b_dst[dst] = row < valid ? uint32_t(b_src[src]) << 16 : 0;
            }
            if (valid != 0 && valid != 32) {
                for (uint32_t s = 0; s < 3; ++s)
                    for (uint32_t c = 0; c < kW; ++c)
                        for (uint32_t row = valid; row < 32; ++row)
                            for (uint32_t half = 0; half < 2; ++half)
                                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), base[s] + (i * kW + c) * bf16 +
                                    (row / 16) * 1024 + half * 512 + (row % 16) * 32, 32);
                noc_async_read_barrier();
            }
        }
        for (uint32_t s = 0; s < 3; ++s) cb_push_back(cbs[s], n * kW);
        cb_push_back(g, n);
        cb_push_back(beta, n);
    }
#elif defined(COMPILE_FOR_BRISC)
    constexpr uint32_t fp32 = 4096;
    static_assert(kBatch < 4 && kDepth <= 8 && kDepth % kBatch == 0 && kBatches <= 16 * kProducers);
    // In the order compute finishes them: cb, tiles per item.
    constexpr uint32_t order[7][2] = {{o_vbeta, 4}, {o_tinv, 1}, {o_kd, 4}, {o_qdecay, 4}, {o_intra, 1}, {o_kdect, 4}, {o_dl, 1}};
    uint32_t ring[7];
    for (uint32_t o = 0; o < 7; ++o) ring[o] = get_read_ptr(order[o][0]);
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    const uint32_t valid = get_semaphore(1);
    uint32_t field = 0;
    for (uint32_t batch = producer; batch < kBatches; batch += kProducers, field += 2) {
        const uint32_t chunk = batch / kGroups, slot = chunk % kDepth;
        uint32_t scan[kBatch];  // packed coordinates of the scan cores of these heads
        for (uint32_t i = 0; i < kBatch; ++i) scan[i] = get_common_arg_val<uint32_t>((batch % kGroups) * kBatch + i);
        if (chunk >= kDepth) {
            do {
                invalidate_l1_cache();
            } while (((*credit >> field) & 3) != kBatch);
        }
        for (uint32_t o = 0; o < 7; ++o) {
            const uint32_t cb = order[o][0], bytes = order[o][1] * fp32;
            cb_wait_front(cb, kBatch * order[o][1]);
            const uint32_t src = get_read_ptr(cb);
            for (uint32_t i = 0; i < kBatch; ++i)
                noc_async_write(src + i * bytes, get_noc_addr(scan[i] & 0xffff, scan[i] >> 16, ring[o] + slot * bytes), bytes);
            noc_async_writes_flushed();
            cb_pop_front(cb, kBatch * order[o][1]);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < kBatch; ++i)
            noc_semaphore_inc(get_noc_addr(scan[i] & 0xffff, scan[i] >> 16, valid), 1u << (4 * slot));
    }
    noc_async_atomic_barrier();
#elif defined(COMPILE_FOR_TRISC)
    compute_kernel_hw_startup(q, k, o_vbeta);
    pack_reconfig_data_format(o_vbeta);  // every packed tile is FLOAT32
    need(eye, 1);
    need(tril, 1);
    need(ones, 1);
    need(mask_diag, 1);
    need(mask_low, 1);
    for (uint32_t batch = producer; batch < kBatches; batch += kProducers) prep();
#endif
}
