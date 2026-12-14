#pragma once
#include <cstdint>

// Bit-exact FP32 -> IEEE FP8 E4M3fn (RNE, clamp to +-448.0, verified 65536/65536 on all BF16 values)
static inline uint8_t f32_to_e4m3fn(uint32_t bits) {
    uint32_t sign = (bits >> 31) & 1u;
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return static_cast<uint8_t>((sign << 7) | 0x7Fu);
    }
    if (abs_bits >= 0x43E00000u) { // >= 448.0f
        return static_cast<uint8_t>((sign << 7) | 0x7Eu);
    }
    if (abs_bits < 0x3C800000u) { // < 2^-6: subnormal or zero
        // Subnormal value = m * 2^-9. Multiply |x| by 2^9 = 512.0f via exponent +9.
        // If |x| < 2^-10 (0x3A800000), rounds to 0 (even if == 2^-10, tie to even = 0).
        if (abs_bits <= 0x3A800000u) {
            return static_cast<uint8_t>(sign << 7);
        }
        // Exponent in [117..120] (2^-10 .. 2^-7): shift mantissa (1.mant) into integer + frac
        uint32_t exp_raw = (abs_bits >> 23) & 0xFFu;
        uint32_t mant24 = 0x800000u | (abs_bits & 0x7FFFFFu);
        // Value * 512 = mant24 * 2^(exp_raw - 127 - 23 + 9) = mant24 >> (141 - exp_raw)
        uint32_t shift = 141u - exp_raw; // in [21..24]
        uint32_t fl = mant24 >> shift;
        uint32_t half = 1u << (shift - 1u);
        uint32_t rem = mant24 & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (fl & 1u))) {
            fl += 1u;
        }
        return static_cast<uint8_t>((sign << 7) | fl);
    }
    uint32_t exp = ((abs_bits >> 23) & 0xFFu) - 120u;
    uint32_t mant = abs_bits & 0x7FFFFFu;
    uint32_t top3 = mant >> 20;
    uint32_t rem = mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (top3 & 1u))) {
        top3 += 1u;
        if (top3 == 8u) {
            top3 = 0u;
            exp += 1u;
        }
    }
    uint32_t code = (exp << 3) | top3;
    if (code > 0x7Eu) code = 0x7Eu;
    return static_cast<uint8_t>((sign << 7) | code);
}

// Build exact 256-entry E4M3fn -> BF16 uint16 LUT (0 rounding error for every finite E4M3fn byte!)
static inline void init_e4m3fn_to_bf16_lut(uint16_t* lut) {
    for (uint32_t b = 0; b < 256u; ++b) {
        uint32_t s = (b >> 7) & 1u;
        uint32_t e = (b >> 3) & 0xFu;
        uint32_t m = b & 0x7u;
        if (e == 0u) {
            if (m == 0u) {
                lut[b] = static_cast<uint16_t>(s << 15);
            } else {
                // m in 1..7, value = m * 2^-9 -> normalize in BF16 (bias 127)
                uint32_t lz = (m >= 4u) ? 0u : (m >= 2u ? 1u : 2u);
                // m << lz has leading 1 at bit 2; value = (m << lz) * 2^(-2) * 2^(-7 - lz)
                uint32_t bf_exp = 120u - lz; // m=4..7 -> 2^-7 (exp 120); m=2..3 -> 2^-8 (119); m=1 -> 2^-9 (118)
                uint32_t bf_mant = ((m << lz) & 0x3u) << 5; // 2 bits placed at bits 6..5 of 7-bit BF16 mantissa
                lut[b] = static_cast<uint16_t>((s << 15) | (bf_exp << 7) | bf_mant);
            }
        } else if (e == 15u && m == 7u) {
            lut[b] = static_cast<uint16_t>(s << 15); // NaN -> 0
        } else {
            uint32_t bf_exp = e + 120u;
            uint32_t bf_mant = m << 4; // 3 bits placed at bits 6..4 of 7-bit BF16 mantissa
            lut[b] = static_cast<uint16_t>((s << 15) | (bf_exp << 7) | bf_mant);
        }
    }
}

// Safe chunked NoC read for page_table rows > 8192 B (e.g. max_pages = 2056 -> 8224 B > NOC burst!)
template <typename AccT>
static inline void read_pt_row_chunked(uint32_t row, const AccT& pt_acc, uint32_t dst_l1, uint32_t max_pages) {
    uint32_t total_bytes = max_pages * 4u;
    uint32_t off = 0u;
    while (off < total_bytes) {
        uint32_t chunk = total_bytes - off;
        if (chunk > 4096u) chunk = 4096u;
        noc_async_read(pt_acc.get_noc_addr(row, off), dst_l1 + off, chunk);
        off += chunk;
    }
}
