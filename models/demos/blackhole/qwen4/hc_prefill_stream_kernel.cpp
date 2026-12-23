// SPDX-License-Identifier: Apache-2.0
// Tile-row streaming prefill Hyper-Connection: [combine of the previous block +] whole mix of the next one.
//
//   x[s]    = hyper[s] + 2*sigmoid(inj[s]) * block              (HC_COMBINE only; also written to DRAM)
//   hn[s]   = x[s] * rsqrt(mean(x[s]^2) + eps) * norm_w[s]
//   low|inj = concat_s(hn) @ w_down                              (inj is written to DRAM)
//   mixed   = 0.25 * sum_s sigmoid(silu(low) @ w_up[s]) * hn[s]  (written to DRAM)
//
// One worker core owns one 32-token tile row (256 residual tiles) and keeps it in L1 from the single DRAM read to the
// single DRAM write. Sender cores read norm_w, w_down and w_up from DRAM once and multicast them, chunk by chunk, to all
// workers, which consume them in lockstep.
//
// HC_HELP=1 (64 workers on an 11x10 grid): the remaining 43 cores take the last 24 of the 64 output columns of the up
// projection and mix. Workers come in threes (a, b, c) with two helpers: helper 0 does all 24 columns of a and the even
// ones of b, helper 1 all of c and the odd ones of b. The workers send low and the hn columns; a second w_up sender
// feeds the helpers.
//
// The result is bit-identical to the ttnn op chain it replaces, so every rounding step of that chain is kept: DEST width,
// fidelity, matmul block order, FP32 packer L1 accumulation and BF16 intermediates.
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "models/demos/blackhole/qwen4/hc_prefill_sfpu.h"
#endif

namespace hc_stream {
constexpr uint32_t kBf16Bytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kTiles = kCols * kStreams;  // residual tiles per tile row, ordered [col][stream]
constexpr uint32_t kLowTiles = 8;

// CBs
constexpr uint32_t kHyper = 0;     // alias of kX: residual as read from DRAM (HC_COMBINE), combined in place
constexpr uint32_t kBlock = 1;     // block output read from DRAM (HC_COMBINE)
constexpr uint32_t kInjCol = 2;    // 4 tiles, inj_raw column s moved to column 0
constexpr uint32_t kGate = 3;      // 4 tiles, 2*sigmoid(inj)
constexpr uint32_t kX = 4;         // 256 tiles: combined residual
constexpr uint32_t kN0 = 5;        // alias of kX: x * inv_rms
constexpr uint32_t kHn = 6;        // alias of kX: x * inv_rms * norm_w
constexpr uint32_t kTmp = 7;       // 16 tiles scratch, alias of kGates and kX2
constexpr uint32_t kX2 = 8;        // 8 tiles FP32 squares, alias of kTmp and kGates
constexpr uint32_t kEx2 = 9;       // 4 tiles FP32
constexpr uint32_t kInv = 10;      // 4 tiles FP32
constexpr uint32_t kScaler = 11;
constexpr uint32_t kEps = 12;
constexpr uint32_t kNw = 13;       // norm_w chunks
constexpr uint32_t kWd = 14;       // w_down chunks
constexpr uint32_t kWu = 15;       // w_up chunks
constexpr uint32_t kMix = 16;      // mixed output
constexpr uint32_t kInjOut = 17;   // inj output
constexpr uint32_t kLowRaw = 18;   // 8 tiles
constexpr uint32_t kLow = 19;      // 8 tiles per source row (helpers: up to 2 rows)
constexpr uint32_t kGates = 20;    // 16 tiles
constexpr uint32_t kDone = 21;     // one token per kWriteCols residual columns sent to DRAM -> they may be overwritten
constexpr uint32_t kPart = 22;     // FP32 w_down partials (UnpackToDestFp32)
constexpr uint32_t kPartU = 23;    // FP32 running RMS sums, then w_up partials (UnpackToDestFp32), alias of kPart

// w_down output width in tiles (8 low + 1 inj, or 8), and DEST blocking.
constexpr uint32_t kDownW = HC_DOWN_W;
constexpr uint32_t kDownCt = (kDownW == 9) ? 3 : 4;
constexpr uint32_t kDownG = kDownW / kDownCt;

// Multicast chunking, in tiles.
constexpr uint32_t kNwChunk = 8;
constexpr uint32_t kNwChunks = kTiles / kNwChunk;
constexpr uint32_t kDownK = 4;
constexpr uint32_t kWdChunk = kDownK * kDownW;
constexpr uint32_t kWdChunks = kTiles * kDownW / kWdChunk;
constexpr uint32_t kUpCols = 2;  // w_up arrives per column pair: K rows 0..5 of both columns, then rows 6..7 of both
constexpr uint32_t kUpAccK = 6;
constexpr uint32_t kWuChunk = kLowTiles * kStreams;  // one output column of all streams
constexpr uint32_t kHelpCols = HC_HELP ? 24 : 0;     // output columns done by helpers
constexpr uint32_t kOwnCols = kCols - kHelpCols;     // output columns done by the worker that owns the row
constexpr uint32_t kHelpPairs = kHelpCols / kUpCols;
constexpr uint32_t kHelpTiles = kHelpCols * kStreams;    // hn of source row a or c on a helper
constexpr uint32_t kHelpTilesB = kHelpPairs * kStreams;  // hn of source row b (every other column) on a helper
constexpr uint32_t kReadCols = 8;  // residual columns per read batch: one per DRAM bank
constexpr uint32_t kWriteCols = 16;
constexpr uint32_t kSquares = 8;   // columns of squares reduced per DEST section
}  // namespace hc_stream

#if defined(COMPILE_FOR_NCRISC)
namespace hc_stream {
// Receive multicast chunks [first, last) of one sender into cb.
FORCE_INLINE void receive(
    uint32_t cb, uint32_t chunk, uint32_t first, uint32_t last, uint32_t stream, uint32_t sx, uint32_t sy) {
    const uint64_t ready = get_noc_addr(sx, sy, get_semaphore(stream));
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3 + stream));
    for (uint32_t i = first; i < last; ++i) {
        cb_reserve_back(cb, chunk);
        noc_semaphore_inc(ready, 1);
        noc_semaphore_wait_min(valid, i + 1);
        cb_push_back(cb, chunk);
    }
}

template <typename Acc>
FORCE_INLINE void send_read(
    uint32_t cb, uint32_t bytes, uint32_t chunk, uint32_t first, uint32_t last, const Acc& acc, uint32_t stream) {
    for (uint32_t i = first; i < last; ++i) {
        cb_reserve_back(cb, chunk);
        uint32_t dst = get_write_ptr(cb);
        for (uint32_t t = 0; t < chunk; ++t) {
            const uint32_t n = i * chunk + t;
            uint32_t page;
            if (stream == 0) {
                page = (n % kStreams) * kCols + n / kStreams;
            } else if (stream == 1) {
                page = n;
            } else {
                const uint32_t r = n % (kUpCols * kWuChunk);
                constexpr uint32_t acc = kUpAccK * kStreams;
                constexpr uint32_t rest = kWuChunk - acc;
                const bool first = r < kUpCols * acc;
                const uint32_t u = first ? r : r - kUpCols * acc;
                const uint32_t col = n / (kUpCols * kWuChunk) * kUpCols + u / (first ? acc : rest);
                const uint32_t k = (first ? u % acc : acc + u % rest) / kStreams;
                page = k * kTiles + (n % kStreams) * kCols + col;
            }
            noc_async_read(get_noc_addr(page, acc), dst, bytes);
            dst += bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb, chunk);
    }
}
}  // namespace hc_stream
#endif

#if defined(COMPILE_FOR_BRISC)
namespace hc_stream {
// Multicast every chunk of cb to `rects` core rectangles once all receivers have room for it. The CB has the same L1
// address and the same push sequence on sender and receivers. Rectangles are (x0, y0, x1, y1, cores) common args.
FORCE_INLINE void multicast(
    uint32_t cb, uint32_t chunk, uint32_t chunks, uint32_t bytes, uint32_t stream, uint32_t rect_arg, uint32_t rects) {
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(stream));
    const uint32_t valid_addr = get_semaphore(3 + stream);
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    uint64_t noc[2];
    uint32_t cores[2];
    uint32_t receivers = 0;
    for (uint32_t r = 0; r < rects; ++r) {
        const uint32_t a = rect_arg + 5 * r;
        const uint32_t x0 = get_common_arg_val<uint32_t>(a), y0 = get_common_arg_val<uint32_t>(a + 1);
        const uint32_t x1 = get_common_arg_val<uint32_t>(a + 2), y1 = get_common_arg_val<uint32_t>(a + 3);
#if NOC_INDEX == 0
        noc[r] = get_noc_multicast_addr(x0, y0, x1, y1, 0);
#else
        noc[r] = get_noc_multicast_addr(x1, y1, x0, y0, 0);
#endif
        cores[r] = get_common_arg_val<uint32_t>(a + 4);
        receivers += cores[r];
    }
    for (uint32_t i = 0; i < chunks; ++i) {
        cb_wait_front(cb, chunk);
        noc_semaphore_wait(ready, receivers);
        noc_semaphore_set(ready, 0);
        const uint32_t src = get_read_ptr(cb);
        for (uint32_t r = 0; r < rects; ++r) {
            noc_async_write_multicast(src, noc[r] | src, bytes, cores[r]);
        }
        noc_async_writes_flushed();  // Blackhole may otherwise send the flag before the last data packet
        *valid = i + 1;
        for (uint32_t r = 0; r < rects; ++r) {
            noc_semaphore_set_multicast(valid_addr, noc[r] | valid_addr, cores[r]);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb, chunk);
    }
    noc_async_write_barrier();
}
}  // namespace hc_stream
#endif

#if defined(COMPILE_FOR_TRISC)
namespace hc_stream {
using namespace ckernel;

ALWI void round_bf16_init_pack() {
    PACK((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::sigmoid>(sfpu::hc_round_init)));
}
ALWI void round_bf16_pack(uint32_t d) {
    PACK(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, hc_round_bf16, d, VectorMode::RC));
}

// 16-bit DEST sections reproduce the ttnn BF16 eltwise ops; call after the packer format has been configured.
ALWI void dest16() {
    disable_fp32_dest_acc();
}
ALWI void dest32() {
    enable_fp32_dest_acc();
}

// BF16-accurate sigmoid / SiLU (the variant ttnn uses for BF16 tensors), rounded to BF16 in DEST.
ALWI void sigmoid16(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, false, 8), d, VectorMode::RC));
}
ALWI void silu16(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (false, 8), d, VectorMode::RC));
}

// The kernel is built with HiFi4 for eltwise ops; matmuls and the mix-reduce use HiFi2 like the ops they replace.
ALWI void mm_init(uint32_t in0, uint32_t in1, uint32_t ct) {
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, ct, 1, 1)));
    MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE>(in0, in1, 0, ct, 1)));
    MATH((throttled_mop_status = 0));
}
ALWI void mm(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t ct) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, 1, 1)));
#ifdef TRISC_MATH
    // Same firmware-controlled throttle as ckernel::matmul_block, with an explicit fidelity.
    if (*throttle_ptr % 2) {
        if (throttled_mop_status != 1) {
            llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE_MAX>(in0, in1, 0, ct, 1);
            throttled_mop_status = 1;
        }
        llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE_MAX>(0, ct, 1);
    } else {
        if (throttled_mop_status != 0) {
            llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE>(in0, in1, 0, ct, 1);
            throttled_mop_status = 0;
        }
        llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE>(0, ct, 1);
    }
#endif
}
ALWI void mul2_init(uint32_t a, uint32_t b) {
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(a, b, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b)));
}
ALWI void mul2(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t d) {
    UNPACK((llk_unpack_AB(a, b, ia, ib)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::NONE,
          DST_ACCUM_MODE,
          MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(a, b, d, true)));
}

ALWI void pack4(uint32_t cb, uint32_t n = 4) {
    tile_regs_commit();
    cb_reserve_back(cb, n);
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(i, cb);
    }
    tile_regs_release();
    cb_push_back(cb, n);
}

// Let the pack thread run SFPU code on the DEST half it is about to pack, while math fills the other half.
ALWI void pack_sfpu_begin() {
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
}
ALWI void pack_sfpu_end() { PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)); }

// Pack 4 FP32 products as BF16, rounded to nearest even on the pack thread.
ALWI void round_pack4(uint32_t cb) {
    tile_regs_commit();
    cb_reserve_back(cb, kStreams);
    pack_sfpu_begin();
    for (uint32_t s = 0; s < kStreams; ++s) {
        round_bf16_pack(s);
    }
    pack_sfpu_end();
    for (uint32_t s = 0; s < kStreams; ++s) {
        pack_tile(s, cb);
    }
    tile_regs_release();
    cb_push_back(cb, kStreams);
}

#if HC_COMBINE
// gate = 2 * sigmoid(inj), one tile per stream with the value in column 0.
ALWI void combine_gate() {
    cb_wait_front(kInjCol, kStreams);
    reconfig_data_format(kInjCol, kInjCol);
    pack_reconfig_data_format(kGate);
    dest16();
    copy_tile_to_dst_init_short(kInjCol);
    tile_regs_acquire();
    for (uint32_t s = 0; s < kStreams; ++s) {
        copy_tile(kInjCol, s, s);
    }
    sigmoid_tile_init();
    for (uint32_t s = 0; s < kStreams; ++s) {
        sigmoid16(s);
    }
    binop_with_scalar_tile_init();
    for (uint32_t s = 0; s < kStreams; ++s) {
        mul_unary_tile(s, 0x40000000u);
    }
    pack4(kGate);
    cb_pop_front(kInjCol, kStreams);
    cb_wait_front(kGate, kStreams);
    round_bf16_init_pack();
}

// x = hyper + block * gate for the next 4 columns
ALWI void combine_columns() {
    constexpr uint32_t kBatch = 4;
    cb_wait_front(kHyper, kBatch * kStreams);
    cb_wait_front(kBlock, kBatch);
    reconfig_data_format(kBlock, kGate);
    pack_reconfig_data_format(kTmp);
    dest32();
    mul_bcast_cols_init_short(kBlock, kGate);
    for (uint32_t j = 0; j < kBatch; ++j) {
        tile_regs_acquire();
        for (uint32_t s = 0; s < kStreams; ++s) {
            mul_tiles_bcast_cols(kBlock, kGate, j, s, s);
        }
        round_pack4(kTmp);
    }
    cb_wait_front(kTmp, kBatch * kStreams);
    // ttnn.add runs on the FPU with a 16-bit DEST. The pack thread may still be rounding the last products; its SFPU
    // loads and stores name the FP32 format, so they do not depend on this switch.
    dest16();
    add_tiles_init(kHyper, kTmp);
    for (uint32_t j = 0; j < kBatch; ++j) {
        tile_regs_acquire();
        for (uint32_t s = 0; s < kStreams; ++s) {
            add_tiles(kHyper, kTmp, j * kStreams + s, j * kStreams + s, s);
        }
        pack4(kX);
    }
    cb_pop_front(kTmp, kBatch * kStreams);
    cb_pop_front(kHyper, kBatch * kStreams);
    cb_pop_front(kBlock, kBatch);
}
#endif

constexpr uint32_t kInvW = 0x3A000000u;  // 1/2048

// Adds columns [c0, c0 + kSquares) of x^2 to the FP32 row sums of all streams. Same steps as ttnn.rms_norm: FP32 tile of
// squares, then reduce. The running sums leave and re-enter DEST as FP32, so splitting the row changes nothing.
ALWI void square_columns(uint32_t c0) {
    cb_wait_front(kX, (c0 + kSquares) * kStreams);
    dest32();
    for (uint32_t s = 0; s < kStreams; ++s) {
        reconfig_data_format(kX, kX);
        pack_reconfig_data_format(kX2);
        mul_tiles_init(kX, kX);
        for (uint32_t c = c0; c < c0 + kSquares; c += 4) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t t = (c + i) * kStreams + s;
                mul_tiles(kX, kX, t, t, i);
            }
            pack4(kX2);
        }
        tile_regs_acquire();
        if (c0 != 0) {
            cb_wait_front(kPartU, 1);
            reconfig_data_format_srca(kPartU);
            copy_tile_to_dst_init_short(kPartU);
            copy_tile(kPartU, 0, 0);
            cb_pop_front(kPartU, 1);
        }
        reconfig_data_format(kScaler, kX2);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(kX2, kScaler, kEx2);
        cb_wait_front(kX2, kSquares);
        for (uint32_t c = 0; c < kSquares; ++c) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(kX2, kScaler, c, 0, 0);
        }
        cb_pop_front(kX2, kSquares);
        reduce_uninit();
        if (c0 + kSquares < kCols) {
            pack4(kPartU, 1);
        } else {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, kInvW);
            pack4(kEx2, 1);
        }
    }
}

// inv[s] = rsqrt(mean(x[s]^2) + eps) in FP32
ALWI void inv_rms() {
    cb_wait_front(kEx2, kStreams);
    reconfig_data_format(kEx2, kEps);
    pack_reconfig_data_format(kInv);
    tile_regs_acquire();
    add_tiles_init(kEx2, kEps);
    for (uint32_t s = 0; s < kStreams; ++s) {
        add_tiles(kEx2, kEps, s, 0, s);
    }
    rsqrt_tile_init();
    for (uint32_t s = 0; s < kStreams; ++s) {
        rsqrt_tile(s);
    }
    pack4(kInv);
    cb_pop_front(kEx2, kStreams);
}

// x for the whole row, and its inverse RMS while the DRAM reads are still running
ALWI void combine_and_inv_rms() {
    cb_wait_front(kScaler, 1);
    cb_wait_front(kEps, 1);
#if HC_COMBINE
    combine_gate();
#endif
    static_assert(kSquares == 8);
    for (uint32_t c = 0; c < kCols; c += kSquares) {
#if HC_COMBINE
        combine_columns();
        combine_columns();
#endif
        square_columns(c);
    }
#if HC_COMBINE
    cb_pop_front(kGate, kStreams);
#endif
    dest32();
    inv_rms();
}

// hn = (x * inv) * norm_w, in place over the kX memory, BF16 after each product. A block of columns is overwritten only
// after the writer has sent it to DRAM.
ALWI void normalize() {
    constexpr uint32_t kBlockCols = kWriteCols;
    constexpr uint32_t kBatch = kNwChunk / kStreams;
    cb_wait_front(kInv, kStreams);
    pack_reconfig_data_format(kN0);
    round_bf16_init_pack();
    for (uint32_t c0 = 0; c0 < kCols; c0 += kBlockCols) {
        cb_wait_front(kDone, c0 / kBlockCols + 1);
        reconfig_data_format(kX, kInv);
        mul_bcast_cols_init_short(kX, kInv);
        for (uint32_t c = c0; c < c0 + kBlockCols; ++c) {
            tile_regs_acquire();
            for (uint32_t s = 0; s < kStreams; ++s) {
                mul_tiles_bcast_cols(kX, kInv, c * kStreams + s, s, s);
            }
            pack4(kN0);
        }
        cb_wait_front(kN0, (c0 + kBlockCols) * kStreams);

        reconfig_data_format(kN0, kNw);
        mul_bcast_rows_init_short(kN0, kNw);
        for (uint32_t c = c0; c < c0 + kBlockCols; c += kBatch) {
            cb_wait_front(kNw, kNwChunk);
            for (uint32_t j = 0; j < kBatch; ++j) {
                tile_regs_acquire();
                for (uint32_t s = 0; s < kStreams; ++s) {
                    mul_tiles_bcast_rows(kN0, kNw, (c + j) * kStreams + s, j * kStreams + s, s);
                }
                round_pack4(kHn);
            }
            cb_pop_front(kNw, kNwChunk);
        }
    }
    cb_pop_front(kInv, kStreams);
    cb_wait_front(kHn, kTiles);
}

ALWI void project_down() {
    // One K tile per step, FP32 packer L1 accumulation, last step on top of the reloaded partials: this is what the
    // auto-configured 2D matmul (in0_block_w = 1) does.
    constexpr uint32_t kRaw = kLowRaw;
    dest32();
    pack_reconfig_data_format(kPart);
    dest32();
    reconfig_data_format<SrcOrder::Reverse>(kHn, kWd);
    mm_init(kHn, kWd, kDownCt);
    cb_reserve_back(kPart, kDownW);
    PACK((llk_pack_reconfig_l1_acc(0)));
    for (uint32_t k = 0; k < kTiles; ++k) {
        const uint32_t row = k % kDownK;
        const uint32_t idx = (k % kCols) * kStreams + k / kCols;
        if (row == 0) {
            cb_wait_front(kWd, kWdChunk);
        }
        if (k == 1) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        const bool last = (k == kTiles - 1);
        if (last) {
            cb_push_back(kPart, kDownW);
            cb_wait_front(kPart, kDownW);
        }
        for (uint32_t g = 0; g < kDownG; ++g) {
            tile_regs_acquire();
            if (last) {
                copy_tile_to_dst_init_short_with_dt(kWd, kPart);
                for (uint32_t i = 0; i < kDownCt; ++i) {
                    copy_tile(kPart, g * kDownCt + i, i);
                }
                reconfig_data_format_srca(kPart, kWd);
                mm_init(kHn, kWd, kDownCt);
            }
            mm(kHn, kWd, idx, row * kDownW + g * kDownCt, kDownCt);
            tile_regs_commit();
            tile_regs_wait();
            if (!last) {
                for (uint32_t i = 0; i < kDownCt; ++i) {
                    pack_tile<true>(i, kPart, g * kDownCt + i);
                }
            } else {
                if (g == 0) {
                    PACK((llk_pack_reconfig_l1_acc(0)));
                    pack_reconfig_data_format(kRaw);
                }
                for (uint32_t i = 0; i < kDownCt; ++i) {
                    const uint32_t n = g * kDownCt + i;
                    if (n < kLowTiles) {
                        cb_reserve_back(kRaw, 1);
                        pack_tile(i, kRaw);
                        cb_push_back(kRaw, 1);
                    } else {
                        cb_reserve_back(kInjOut, 1);
                        pack_tile(i, kInjOut);
                        cb_push_back(kInjOut, 1);
                    }
                }
            }
            tile_regs_release();
        }
        if (row == kDownK - 1) {
            cb_pop_front(kWd, kWdChunk);
        }
    }
    cb_pop_front(kPart, kDownW);

    cb_wait_front(kRaw, kLowTiles);
    reconfig_data_format(kRaw, kRaw);
    dest16();
    copy_tile_to_dst_init_short(kRaw);
    silu_tile_init();
    for (uint32_t i = 0; i < kLowTiles; i += 4) {
        copy_tile_to_dst_init_short(kRaw);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            copy_tile(kRaw, i + j, j);
        }
        silu_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            silu16(j);
        }
        pack4(kLow);
    }
    cb_pop_front(kRaw, kLowTiles);
}

ALWI void sigmoid_pack4(uint32_t cb) {
    // SFPU on the pack thread, so FPU work of the next DEST half can overlap.
    tile_regs_commit();
    cb_reserve_back(cb, kStreams);
    pack_sfpu_begin();
    for (uint32_t s = 0; s < kStreams; ++s) {
        PACK(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, hc_sigmoid_of_packed, s, VectorMode::RC));
    }
    pack_sfpu_end();
    for (uint32_t s = 0; s < kStreams; ++s) {
        pack_tile(s, cb);
    }
    tile_regs_release();
    cb_push_back(cb, kStreams);
}

// One output column of a w_up column pair: which row of low, which column of the pair, and its first hn tile, which
// advances by hn_step per pair.
struct Unit {
    uint32_t low, q, hn, hn_step;
};

// For every column pair and unit: gate = sigmoid(low @ w_up), mixed = 0.25 * sum_s gate[s] * hn[s].
// The mix runs after every `mix_pairs` pairs.
void project_up_and_mix(uint32_t pairs, const Unit* unit, uint32_t units, uint32_t mix_pairs) {
    constexpr uint32_t acc_tiles = kUpAccK * kStreams;
    constexpr uint32_t rest_tiles = (kLowTiles - kUpAccK) * kStreams;
    PACK((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::sigmoid>(sfpu::hc_sigmoid_init)));
    for (uint32_t pair0 = 0; pair0 < pairs; pair0 += mix_pairs) {
        for (uint32_t pair = 0; pair < mix_pairs; ++pair) {
            // The matmul runs as in ttnn (in0_block_w = 2): three FP32 L1-accumulated blocks, then the last block on top
            // of the reloaded partials. All units of a pair are accumulated first, so the pack thread does not have to
            // wait for the reload between its accumulation and its sigmoid.
            reconfig_data_format<SrcOrder::Reverse>(kLow, kWu);
            pack_reconfig_data_format(kPartU);
            mm_init(kLow, kWu, kStreams);
            cb_wait_front(kWu, kUpCols * acc_tiles);
            for (uint32_t u = 0; u < units; ++u) {
                const uint32_t w = unit[u].q * acc_tiles;
                cb_reserve_back(kPartU, kStreams);
                for (uint32_t k = 0; k < kUpAccK; k += 2) {
                    tile_regs_acquire();
                    mm(kLow, kWu, unit[u].low + k, w + k * kStreams, kStreams);
                    mm(kLow, kWu, unit[u].low + k + 1, w + (k + 1) * kStreams, kStreams);
                    tile_regs_commit();
                    tile_regs_wait();
                    if (k < 4) {
                        PACK((llk_pack_reconfig_l1_acc(k != 0)));
                    }
                    for (uint32_t s = 0; s < kStreams; ++s) {
                        pack_tile<true>(s, kPartU, s);
                    }
                    tile_regs_release();
                }
                cb_push_back(kPartU, kStreams);
            }
            cb_pop_front(kWu, kUpCols * acc_tiles);
            PACK((llk_pack_reconfig_l1_acc(0)));
            pack_reconfig_data_format(kGates);
            cb_wait_front(kWu, kUpCols * rest_tiles);
            for (uint32_t u = 0; u < units; ++u) {
                const uint32_t w = unit[u].q * rest_tiles;
                cb_wait_front(kPartU, kStreams);
                tile_regs_acquire();
                copy_tile_to_dst_init_short_with_dt(kWu, kPartU);
                for (uint32_t s = 0; s < kStreams; ++s) {
                    copy_tile(kPartU, s, s);
                }
                cb_pop_front(kPartU, kStreams);
                reconfig_data_format_srca(kPartU, kWu);
                mm_init(kLow, kWu, kStreams);
                for (uint32_t k = kUpAccK; k < kLowTiles; ++k) {
                    mm(kLow, kWu, unit[u].low + k, w + (k - kUpAccK) * kStreams, kStreams);
                }
                sigmoid_pack4(kGates);
            }
            cb_pop_front(kWu, kUpCols * rest_tiles);
        }
        uint32_t gate_tiles = mix_pairs * units * kStreams;
        if (gate_tiles == 12) {
            cb_reserve_back(kGates, kStreams);  // unused: keeps the 16-tile CB aligned
            cb_push_back(kGates, kStreams);
            gate_tiles = 16;
        }

        cb_wait_front(kGates, gate_tiles);
        reconfig_data_format(kGates, kHn);
        MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::sigmoid>(sfpu::hc_sum4_init)));
        mul2_init(kGates, kHn);
        uint32_t gate = 0;
        for (uint32_t pair = 0; pair < mix_pairs; ++pair) {
            for (uint32_t u = 0; u < units; ++u) {
                const uint32_t hn = unit[u].hn + (pair0 + pair) * unit[u].hn_step;
                tile_regs_acquire();
                for (uint32_t s = 0; s < kStreams; ++s) {
                    mul2(kGates, kHn, gate++, hn + s, s);
                }
                MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, hc_sum4_quarter, 0, VectorMode::RC));
                pack4(kMix, 1);
            }
        }
        cb_pop_front(kGates, gate_tiles);
    }
}
}  // namespace hc_stream

void hc_stream_compute() {
    using namespace hc_stream;
    compute_kernel_hw_startup(kX, kX, kX);
    combine_and_inv_rms();
    normalize();
    project_down();
    cb_wait_front(kLow, kLowTiles);  // never popped: the writer may still send it to the helpers
    dest32();
    const Unit unit[2] = {{0, 0, 0, kUpCols * kStreams}, {0, 1, kStreams, kUpCols * kStreams}};
    project_up_and_mix(kOwnCols / kUpCols, unit, 2, 2);
}

#if HC_HELP
// Helper: columns kOwnCols.. of source row a, and column q_b of every pair of source row b if there is one.
void hc_help_compute(uint32_t sources, uint32_t q_b) {
    using namespace hc_stream;
    compute_kernel_hw_startup(kX, kX, kX);
    cb_wait_front(kHn, kHelpTiles + kHelpTilesB);
    cb_wait_front(kLow, sources * kLowTiles);
    const Unit unit[3] = {
        {0, 0, 0, kUpCols * kStreams}, {0, 1, kStreams, kUpCols * kStreams}, {kLowTiles, q_b, kHelpTiles, kStreams}};
    project_up_and_mix(kHelpPairs, unit, sources + 1, 1);
}
#endif
#endif

void kernel_main() {
    using namespace hc_stream;
#if defined(COMPILE_FOR_NCRISC)
    // 0 worker, 1 norm_w + w_down sender, 2 w_up sender for the workers, 3 w_up sender for the helpers, 4 helper
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t tr = get_arg_val<uint32_t>(1);
    if (role == 1) {
        const auto nw =
            TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(10), kBf16Bytes);
        send_read(kNw, kBf16Bytes, kNwChunk, 0, kNwChunks, nw, 0);
        const auto wd =
            TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(11), HC_WD_BYTES);
        send_read(kWd, HC_WD_BYTES, kWdChunk, 0, kWdChunks, wd, 1);
        return;
    }
    if (role == 2 || role == 3) {
        const auto wu =
            TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(12), HC_WU_BYTES);
        send_read(kWu, HC_WU_BYTES, kWuChunk, role == 2 ? 0 : kOwnCols, role == 2 ? kOwnCols : kCols, wu, 2);
        return;
    }
#if HC_HELP
    if (role == 4) {
        const uint32_t sources = get_arg_val<uint32_t>(2);
        const uint32_t sx = get_common_arg_val<uint32_t>(8), sy = get_common_arg_val<uint32_t>(9);
        receive(kWu, kWuChunk, 0, 2, 2, sx, sy);  // fills the CB while the workers are still in the down projection
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6)), sources);
        cb_reserve_back(kHn, kHelpTiles + kHelpTilesB);  // the workers have written these tiles
        cb_push_back(kHn, kHelpTiles + kHelpTilesB);
        cb_reserve_back(kLow, sources * kLowTiles);
        cb_push_back(kLow, sources * kLowTiles);
        receive(kWu, kWuChunk, 2, kHelpCols, 2, sx, sy);
        noc_async_atomic_barrier();
        return;
    }
#endif
    const uint32_t stream_stride = get_common_arg_val<uint32_t>(3);
    const auto hyper_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), kBf16Bytes);

    // Constant tiles: reduce scaler (1.0 in row 0 of every face) and eps (column 0).
    {
        cb_reserve_back(kScaler, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(kScaler));
        for (uint32_t i = 0; i < kBf16Bytes / 4; ++i) {
            p[i] = 0;
        }
        for (uint32_t f = 0; f < 4; ++f) {
            for (uint32_t i = 0; i < 8; ++i) {
                p[f * 128 + i] = 0x3F803F80u;
            }
        }
        cb_push_back(kScaler, 1);
        cb_reserve_back(kEps, 1);
        volatile tt_l1_ptr uint16_t* e = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(kEps));
        const uint16_t eps16 = static_cast<uint16_t>(get_common_arg_val<uint32_t>(13) >> 16);
        for (uint32_t r = 0; r < 16; ++r) {
            e[r * 16] = eps16;
            e[512 + r * 16] = eps16;
        }
        cb_push_back(kEps, 1);
    }

#if HC_COMBINE
    const auto block_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(1), kBf16Bytes);
    const auto inj_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(2), kBf16Bytes);
    {
        cb_reserve_back(kInjCol, kStreams);
        const uint32_t base = get_write_ptr(kInjCol);
        noc_async_read(get_noc_addr(tr, inj_in), base, kBf16Bytes);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint16_t* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base);
        for (uint32_t s = 1; s < kStreams; ++s) {
            volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + s * kBf16Bytes);
            for (uint32_t r = 0; r < 16; ++r) {
                dst[r * 16] = src[r * 16 + s];
                dst[512 + r * 16] = src[512 + r * 16 + s];
            }
        }
        cb_push_back(kInjCol, kStreams);
    }
    constexpr uint32_t kDst = kHyper;
#else
    constexpr uint32_t kDst = kX;
#endif
    for (uint32_t c0 = 0; c0 < kCols; c0 += kReadCols) {
        cb_reserve_back(kDst, kReadCols * kStreams);
        const uint32_t dst = get_write_ptr(kDst);
#if HC_COMBINE
        cb_reserve_back(kBlock, kReadCols);
        const uint32_t bdst = get_write_ptr(kBlock);
#endif
        // Neighbouring columns are on different banks, all streams of one column on the same bank, and every worker
        // starts on another bank.
        const uint32_t row = tr * kCols + c0;
        for (uint32_t s = 0; s < kStreams; ++s) {
            for (uint32_t i = 0; i < kReadCols; ++i) {
                const uint32_t j = (i + tr) % kReadCols;
                noc_async_read(
                    get_noc_addr(s * stream_stride + row + j, hyper_in),
                    dst + (j * kStreams + s) * kBf16Bytes,
                    kBf16Bytes);
            }
        }
#if HC_COMBINE
        for (uint32_t i = 0; i < kReadCols; ++i) {
            const uint32_t j = (i + tr) % kReadCols;
            noc_async_read(get_noc_addr(row + j, block_in), bdst + j * kBf16Bytes, kBf16Bytes);
        }
#endif
        noc_async_read_barrier();
        cb_push_back(kDst, kReadCols * kStreams);
#if HC_COMBINE
        cb_push_back(kBlock, kReadCols);
#endif
    }
    receive(kNw, kNwChunk, 0, kNwChunks, 0, get_common_arg_val<uint32_t>(4), get_common_arg_val<uint32_t>(5));
    receive(kWd, kWdChunk, 0, kWdChunks, 1, get_common_arg_val<uint32_t>(4), get_common_arg_val<uint32_t>(5));
    receive(kWu, kWuChunk, 0, kOwnCols, 2, get_common_arg_val<uint32_t>(6), get_common_arg_val<uint32_t>(7));
    noc_async_atomic_barrier();

#elif defined(COMPILE_FOR_BRISC)
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t tr = get_arg_val<uint32_t>(1);
    if (role == 1) {
        multicast(kNw, kNwChunk, kNwChunks, kNwChunk * kBf16Bytes, 0, 5, 1);
        multicast(kWd, kWdChunk, kWdChunks, kWdChunk * HC_WD_BYTES, 1, 5, 1);
        return;
    }
    if (role == 2) {
        multicast(kWu, kWuChunk, kOwnCols, kWuChunk * HC_WU_BYTES, 2, 5, 1);
        return;
    }
    const auto mixed_out = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(1), kBf16Bytes);
#if HC_HELP
    if (role == 3) {
        multicast(kWu, kWuChunk, kHelpCols, kWuChunk * HC_WU_BYTES, 2, 10, 2);
        return;
    }
    if (role == 4) {
        const uint32_t sources = get_arg_val<uint32_t>(2);
        const uint32_t first = tr * kCols + kOwnCols;
        const uint32_t first_b = get_arg_val<uint32_t>(3) * kCols + kOwnCols + get_arg_val<uint32_t>(4);
        for (uint32_t pair = 0; pair < kHelpPairs; ++pair) {
            for (uint32_t u = 0; u < sources + 1; ++u) {
                const uint32_t page = (u < 2 ? first + u : first_b) + pair * kUpCols;
                cb_wait_front(kMix, 1);
                noc_async_write(get_read_ptr(kMix), get_noc_addr(page, mixed_out), kBf16Bytes);
                noc_async_writes_flushed();
                cb_pop_front(kMix, 1);
            }
        }
        noc_async_write_barrier();
        return;
    }
#endif
    const uint32_t stream_stride = get_common_arg_val<uint32_t>(3);
    cb_reserve_back(kDone, kCols / kWriteCols);
#if HC_COMBINE
    {
        const auto hyper_out = TensorAccessor(
            tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), kBf16Bytes);
        const uint32_t base = get_read_ptr(kX);
        for (uint32_t c0 = 0; c0 < kCols; c0 += kWriteCols) {
            cb_wait_front(kX, (c0 + kWriteCols) * kStreams);  // not popped: compute keeps using the row
            for (uint32_t st = 0; st < kStreams; ++st) {
                for (uint32_t i = 0; i < kWriteCols; ++i) {
                    const uint32_t c = c0 + (i + tr) % kWriteCols;
                    noc_async_write(
                        base + (c * kStreams + st) * kBf16Bytes,
                        get_noc_addr(st * stream_stride + tr * kCols + c, hyper_out),
                        kBf16Bytes);
                }
            }
            noc_async_writes_flushed();
            cb_push_back(kDone, 1);
        }
    }
#else
    cb_push_back(kDone, kCols / kWriteCols);
#endif
#if HC_HELP
    {
        // hn columns first (the down projection is still running), then low, then one count per helper.
        const bool shared = get_arg_val<uint32_t>(2) != 0;  // worker b of its group: two helpers
        const uint64_t h0 = get_noc_addr(get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4), 0);
        const uint64_t h1 = get_noc_addr(get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6), 0);
        cb_wait_front(kHn, kTiles);
        const uint32_t dst = get_read_ptr(kHn);  // same address on the helpers
        const uint32_t src = dst + kOwnCols * kStreams * kBf16Bytes;
        constexpr uint32_t col_bytes = kStreams * kBf16Bytes;
        if (shared) {
            for (uint32_t pair = 0; pair < kHelpPairs; ++pair) {
                const uint32_t to = dst + kHelpTiles * kBf16Bytes + pair * col_bytes;
                noc_async_write(src + 2 * pair * col_bytes, h0 | to, col_bytes);
                noc_async_write(src + (2 * pair + 1) * col_bytes, h1 | to, col_bytes);
            }
        } else {
            noc_async_write(src, h0 | dst, kHelpTiles * kBf16Bytes);
        }
        cb_wait_front(kLow, kLowTiles);  // never popped
        const uint32_t low = get_read_ptr(kLow);
        const uint32_t low_to = low + (shared ? kLowTiles * kBf16Bytes : 0);
        noc_async_write(low, h0 | low_to, kLowTiles * kBf16Bytes);
        if (shared) {
            noc_async_write(low, h1 | low_to, kLowTiles * kBf16Bytes);
        }
        noc_async_write_barrier();
        const uint32_t sem = get_semaphore(6);
        noc_semaphore_inc(h0 | sem, 1);
        if (shared) {
            noc_semaphore_inc(h1 | sem, 1);
        }
    }
#endif
#if HC_DOWN_W == 9
    {
        const auto inj_out = TensorAccessor(
            tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(2), kBf16Bytes);
        cb_wait_front(kInjOut, 1);
        noc_async_write(get_read_ptr(kInjOut), get_noc_addr(tr, inj_out), kBf16Bytes);
        noc_async_writes_flushed();
        cb_pop_front(kInjOut, 1);
    }
#endif
    for (uint32_t c = 0; c < kOwnCols; c += 4) {
        cb_wait_front(kMix, 4);
        const uint32_t src = get_read_ptr(kMix);
        for (uint32_t i = 0; i < 4; ++i) {
            noc_async_write(src + i * kBf16Bytes, get_noc_addr(tr * kCols + c + i, mixed_out), kBf16Bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(kMix, 4);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();

#elif defined(COMPILE_FOR_TRISC)
    const uint32_t role = get_arg_val<uint32_t>(0);
    if (role == 0) {
        hc_stream_compute();
    }
#if HC_HELP
    if (role == 4) {
        hc_help_compute(get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(4));
    }
#endif
#endif
}
