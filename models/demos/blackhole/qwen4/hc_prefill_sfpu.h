// SPDX-License-Identifier: Apache-2.0
// SFPU helpers of hc_prefill_stream_kernel.cpp. All work on FP32 DEST and leave values that are exactly BF16.
#pragma once
#include <cstdint>
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// Round to nearest even: what ttnn.multiply does to BF16 products. A product v of two BF16 values has at most 16
// significant bits, so in FP32 c = v * (2^16 + 1) rounds exactly at the BF16 position (ties to even), and
// c - v * 2^16 is the rounded value. Two vectors are interleaved to hide the SFPMAD latency.
inline void hc_round_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = 65537.0f;
    sfpi::vConstFloatPrgm1 = -65536.0f;
}
template <std::uint32_t D>
inline __attribute__((always_inline)) void hc_round_bf16_pair() {
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::FP32, ADDR_MOD_7, D);
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::FP32, ADDR_MOD_7, D + 2);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG2, p_sfpu::LREG4, 0);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG13, p_sfpu::LREG3, p_sfpu::LREG5, 0);
    TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::FP32, ADDR_MOD_7, D);
    TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::FP32, ADDR_MOD_7, D + 2);
}
inline void hc_round_bf16() {
    hc_round_bf16_pair<0>();
    hc_round_bf16_pair<4>();
    hc_round_bf16_pair<8>();
    hc_round_bf16_pair<12>();
}

// tile0 = 0.25 * ((tile0 + tile1) + (tile2 + tile3)), every step rounded to FP32 as in hc_prefill_mix_reduce.
// Uses no programmable constants: the pack thread keeps its own there.
template <std::uint32_t D>
inline __attribute__((always_inline)) void hc_sum4_quarter_pair() {
    constexpr std::uint32_t T = 64;  // DEST rows per tile
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::FP32, ADDR_MOD_7, D);
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::FP32, ADDR_MOD_7, D + T);
    TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::FP32, ADDR_MOD_7, D + 2 * T);
    TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::FP32, ADDR_MOD_7, D + 3 * T);
    TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::FP32, ADDR_MOD_7, D + 2);
    TTI_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::FP32, ADDR_MOD_7, D + T + 2);
    TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::FP32, ADDR_MOD_7, D + 2 * T + 2);
    TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::FP32, ADDR_MOD_7, D + 3 * T + 2);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG2, 0);
    TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);
    TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG6, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG4, 0);
    TTI_SFPMULI(0x3E80, p_sfpu::LREG0, 0);
    TTI_SFPMULI(0x3E80, p_sfpu::LREG4, 0);
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::FP32, ADDR_MOD_7, D);
    TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::FP32, ADDR_MOD_7, D + 2);
}
inline void hc_sum4_quarter() {
    hc_sum4_quarter_pair<0>();
    hc_sum4_quarter_pair<4>();
    hc_sum4_quarter_pair<8>();
    hc_sum4_quarter_pair<12>();
}
inline void hc_sum4_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

// sigmoid(BF16(v)) in BF16, where BF16() is the packer rounding (nearest, ties away from zero): the shipped chain packs
// the w_up matmul to BF16 and then runs ttnn.sigmoid on it. Same exp_21f polynomial and one Newton step as
// _sfpu_sigmoid_<false>, with the constants kept in registers and two vectors interleaved. Checked against
// _sfpu_sigmoid_<false> for every finite BF16 input.
inline void hc_sigmoid_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = 1.4426950408889634f;  // log2(e)
    sfpi::vConstFloatPrgm1 = 254.0f;  // exp(-x) >= 2^126 already gives 0 below, and 255 would make it inf
    sfpi::vConstFloatPrgm2 = 1.0017248f;  // exp_21f c0 (0x3F803885)
}
inline void hc_sigmoid_of_packed() {
    constexpr std::uint32_t C1 = p_sfpu::LREG6, C2 = p_sfpu::LREG7;
    constexpr std::uint32_t K = p_sfpu::LREG12, TOP = p_sfpu::LREG13, C0 = p_sfpu::LREG14;
    constexpr std::uint32_t ZERO = p_sfpu::LCONST_0, ONE = p_sfpu::LCONST_1;
    constexpr std::uint32_t a0 = 0, a1 = 1, a2 = 2, b0 = 3, b1 = 4, b2 = 5;
    TTI_SFPLOADI(C2, sfpi::SFPLOADI_MOD0_LOWER, 0xA418);
    TTI_SFPLOADI(C2, sfpi::SFPLOADI_MOD0_UPPER, 0x27AC);
    TTI_SFPLOADI(C1, sfpi::SFPLOADI_MOD0_LOWER, 0x5ADA);
    TTI_SFPLOADI(C1, sfpi::SFPLOADI_MOD0_UPPER, 0x33A8);
#pragma GCC unroll 4
    for (int d = 0; d < 4; d++) {
        TTI_SFPLOAD(a0, InstrModLoadStore::FP32, ADDR_MOD_7, 0);
        TTI_SFPLOAD(b0, InstrModLoadStore::FP32, ADDR_MOD_7, 2);
        TTI_SFP_STOCH_RND(0, 0, 0, a0, a0, 1);  // FP32 -> BF16, nearest, ties away
        TTI_SFP_STOCH_RND(0, 0, 0, b0, b0, 1);
        TTI_SFPMAD(a0, K, ZERO, a0, 1);  // -x * log2(e)
        TTI_SFPMAD(b0, K, ZERO, b0, 1);
        TTI_SFPADDI(0x42FE, a0, 0);  // + 127
        TTI_SFPADDI(0x42FE, b0, 0);
        TTI_SFPSWAP(0, a0, ZERO, 1);  // clamp to [0, TOP]; writes to constant registers are dropped
        TTI_SFPSWAP(0, b0, ZERO, 1);
        TTI_SFPSWAP(0, TOP, a0, 1);
        TTI_SFPSWAP(0, TOP, b0, 1);
        TTI_SFPEXEXP(0, a0, a1, 0);  // fixed point: integer part = exponent, fraction = mantissa
        TTI_SFPEXEXP(0, b0, b1, 0);
        TTI_SFPEXMAN(0, a0, a0, 0);
        TTI_SFPEXMAN(0, b0, b0, 0);
        TTI_SFPSHFT(0, a1, a0, 0);
        TTI_SFPSHFT(0, b1, b0, 0);
        TTI_SFPEXEXP(0, a0, a2, 1);
        TTI_SFPEXEXP(0, b0, b2, 1);
        TTI_SFPEXMAN(0, a0, a0, 1);
        TTI_SFPEXMAN(0, b0, b0, 1);
        TTI_SFPCAST(a0, a0, 0);
        TTI_SFPCAST(b0, b0, 0);
        TTI_SFPMAD(a0, C2, C1, a1, 0);
        TTI_SFPMAD(b0, C2, C1, b1, 0);
        TTI_SFPMAD(a0, a1, C0, a1, 0);
        TTI_SFPMAD(b0, b1, C0, b1, 0);
        TTI_SFPSETEXP(0, a1, a2, 0);  // exp(-x)
        TTI_SFPSETEXP(0, b1, b2, 0);
        TTI_SFPMAD(a2, ONE, ONE, a2, 0);  // d = exp(-x) + 1
        TTI_SFPMAD(b2, ONE, ONE, b2, 0);
        TTI_SFPARECIP(0, a2, a1, 0);
        TTI_SFPARECIP(0, b2, b1, 0);
        TTI_SFPLOADI(a0, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000);  // 2.0
        TTI_SFPMAD(b2, b1, a0, b0, 2);  // t = d*r - 2
        TTI_SFPMAD(a2, a1, a0, a0, 2);
        TTI_SFPMAD(b0, b1, ZERO, b1, 1);  // r = -t*r (r + r*(1 - d*r) would lose the correction for tiny r)
        TTI_SFPMAD(a0, a1, ZERO, a1, 1);
        TTI_SFP_STOCH_RND(0, 0, 0, a1, a1, 1);
        TTI_SFP_STOCH_RND(0, 0, 0, b1, b1, 1);
        TTI_SFPSTORE(a1, InstrModLoadStore::FP32, ADDR_MOD_7, 0);
        TTI_SFPSTORE(b1, InstrModLoadStore::FP32, ADDR_MOD_7, 2);
        TTI_INCRWC(0, 4, 0, 0);
    }
}

}  // namespace ckernel::sfpu
#endif
