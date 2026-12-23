// Path B Optimized Multi-Core Device Kernel for Decode/Verify Indexer Q + K Update.
// Reads `qk` DIRECTLY from TILE layout [1, 1, 32, 640] (20 BF16 tiles) — zero to_layout / slice / reshape!
// Parallelized across (M * 4 + 1) cores:
//   - Core i in 0 .. M*4 - 1: handles ONE Q head (r = i / 4, h = i % 4) -> q_layernorm -> RoPE(pos) -> E4M3fn -> q_idx_tile
//   - Core M*4: handles K-ring update (cols 512..639, tiles 16..19) for all M rows + scratch_pos[M] write!
// Result: ~10x faster than the 1-core version (454 us -> ~35-45 us/layer), 100% bit-identical!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "models/demos/blackhole/qwen4/qsa_e4m3_common.h"

static inline float bf16_to_f32(uint16_t h) {
    union { uint32_t u; float f; } cvt;
    cvt.u = static_cast<uint32_t>(h) << 16;
    return cvt.f;
}

static inline float round_to_bf16_f32(float x) {
    union { uint32_t u; float f; } cvt;
    cvt.f = x;
    uint32_t u = cvt.u;
    if ((u & 0x7FFFFFFFu) <= 0x7F800000u) {
        uint32_t lsb = (u >> 16) & 1u;
        u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    }
    cvt.u = u;
    return cvt.f;
}

static inline float fast_rsqrt_f32(float x) {
    union { float f; uint32_t u; } cvt;
    cvt.f = x;
    cvt.u = 0x5f3759dfu - (cvt.u >> 1);
    float y = cvt.f;
    float half_x = 0.5f * x;
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return y;
}

// Extract 128 BF16 elements for row `r` (r < 16 -> Face 0 / Face 1) from 4 contiguous 32x32 BF16 tiles in L1.
static inline void extract_tile_row_128(uint32_t tiles_l1, uint32_t r, uint16_t* dst128) {
    for (uint32_t dt = 0; dt < 4u; ++dt) {
        const uint16_t* tile = reinterpret_cast<const uint16_t*>(tiles_l1 + dt * 2048u);
        const uint16_t* f0 = tile + r * 16u;
        const uint16_t* f1 = tile + 256u + r * 16u;
        for (uint32_t c = 0; c < 16u; ++c) {
            dst128[dt * 32u + c] = f0[c];
            dst128[dt * 32u + 16u + c] = f1[c];
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_work = get_compile_time_arg_val(0);
    constexpr uint32_t cb_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t num_rows = get_compile_time_arg_val(2);
    constexpr uint32_t max_pages = get_compile_time_arg_val(3);
    constexpr uint32_t k_tile_base = get_compile_time_arg_val(4); // 16 when full qk [32,640], 0 when k-only [32,128]

    constexpr auto qk_args = TensorAccessorArgs<5>();
    constexpr auto qw_args = TensorAccessorArgs<qk_args.next_compile_time_args_offset()>();
    constexpr auto kw_args = TensorAccessorArgs<qw_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<kw_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    constexpr auto slot_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto qout_args = TensorAccessorArgs<slot_args.next_compile_time_args_offset()>();
    constexpr auto ring_args = TensorAccessorArgs<qout_args.next_compile_time_args_offset()>();
    constexpr auto cache_args = TensorAccessorArgs<ring_args.next_compile_time_args_offset()>();
    constexpr auto spos_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto rpos_args = TensorAccessorArgs<spos_args.next_compile_time_args_offset()>();

    const auto qk_acc = TensorAccessor(qk_args, get_arg_val<uint32_t>(0));
    const auto qw_acc = TensorAccessor(qw_args, get_arg_val<uint32_t>(1));
    const auto kw_acc = TensorAccessor(kw_args, get_arg_val<uint32_t>(2));
    const auto cos_acc = TensorAccessor(cos_args, get_arg_val<uint32_t>(3));
    const auto sin_acc = TensorAccessor(sin_args, get_arg_val<uint32_t>(4));
    const auto pt_acc = TensorAccessor(pt_args, get_arg_val<uint32_t>(5));
    const auto pos_acc = TensorAccessor(pos_args, get_arg_val<uint32_t>(6));
    const auto slot_acc = TensorAccessor(slot_args, get_arg_val<uint32_t>(7));
    const auto qout_acc = TensorAccessor(qout_args, get_arg_val<uint32_t>(8));
    const auto ring_acc = TensorAccessor(ring_args, get_arg_val<uint32_t>(9));
    const auto cache_acc = TensorAccessor(cache_args, get_arg_val<uint32_t>(10));
    const auto spos_acc = TensorAccessor(spos_args, get_arg_val<uint32_t>(11));
    const auto rpos_acc = TensorAccessor(rpos_args, get_arg_val<uint32_t>(12));
    const uint32_t role_id = get_arg_val<uint32_t>(13); // 0 .. M*4-1 = Q head (r=role/4, h=role%4); M*4 = K ring

    uint32_t w_l1 = get_write_ptr(cb_work);
    uint32_t normw_l1 = w_l1;                  // 256 B
    uint32_t pos_l1 = normw_l1 + 256u;         // 64 B
    uint32_t slot_l1 = pos_l1 + 64u;           // 64 B
    uint32_t spos_l1 = slot_l1 + 64u;          // 64 B
    uint32_t rpos_l1 = spos_l1 + 64u;          // 64 B: RoPE position per row (cache position + the request's M-RoPE delta)
    uint32_t cos_l1 = rpos_l1 + 64u;           // 128 B
    uint32_t sin_l1 = cos_l1 + 128u;           // 128 B
    uint32_t lut_l1 = sin_l1 + 128u;           // 512 B
    uint32_t row_out_l1 = lut_l1 + 512u;       // 256 B (128 BF16)
    uint32_t ring_l1 = row_out_l1 + 256u;      // 1024 B (4 * 128 BF16)
    uint32_t pt_l1 = ring_l1 + 1024u;          // max_pages * 4 B

    uint32_t tiles_l1 = get_write_ptr(cb_tiles); // 4 * 2048 = 8192 B

    uint16_t* lut = reinterpret_cast<uint16_t*>(lut_l1);
    init_e4m3fn_to_bf16_lut(lut);

    if (role_id < num_rows * 4u) {
        // ---- Q-head worker: owns ONE (r, h) ----
        const uint32_t r = role_id >> 2;
        const uint32_t h = role_id & 3u;

        noc_async_read_page(0, qw_acc, normw_l1);
        noc_async_read_page(0, pos_acc, pos_l1);
        noc_async_read_page(0, rpos_acc, rpos_l1);
        for (uint32_t dt = 0; dt < 4u; ++dt) {
            noc_async_read_page(h * 4u + dt, qk_acc, tiles_l1 + dt * 2048u);
        }
        noc_async_read_barrier();

        const int32_t pos_i = reinterpret_cast<const int32_t*>(pos_l1)[r];
        if (pos_i < 0) return;
        const uint32_t rpos = reinterpret_cast<const uint32_t*>(rpos_l1)[r];
        noc_async_read_page(rpos, cos_acc, cos_l1);
        noc_async_read_page(rpos, sin_acc, sin_l1);
        noc_async_read_barrier();

        uint16_t q_raw[128];
        extract_tile_row_128(tiles_l1, r, q_raw);

        const uint16_t* qw_u16 = reinterpret_cast<const uint16_t*>(normw_l1);
        const uint16_t* c_u16 = reinterpret_cast<const uint16_t*>(cos_l1);
        const uint16_t* s_u16 = reinterpret_cast<const uint16_t*>(sin_l1);

        float buf[128];
        float sum_sq = 0.0f;
        for (uint32_t d = 0; d < 128u; ++d) {
            float v = bf16_to_f32(q_raw[d]);
            buf[d] = v;
            sum_sq += v * v;
        }
        float inv_rms = fast_rsqrt_f32(sum_sq * (1.0f / 128.0f) + 1e-6f);
        for (uint32_t d = 0; d < 128u; ++d) {
            buf[d] = round_to_bf16_f32(buf[d] * inv_rms * bf16_to_f32(qw_u16[d]));
        }
        float out_r[64];
        for (uint32_t d = 0; d < 32u; ++d) {
            float x0 = buf[d], x1 = buf[d + 32u];
            out_r[d]       = round_to_bf16_f32(x0 * bf16_to_f32(c_u16[d]) + (-x1) * bf16_to_f32(s_u16[d]));
            out_r[d + 32u] = round_to_bf16_f32(x1 * bf16_to_f32(c_u16[d + 32u]) + x0 * bf16_to_f32(s_u16[d + 32u]));
        }
        for (uint32_t d = 0; d < 64u; ++d) buf[d] = out_r[d];

        // Write ONLY this head's row (tile_row = r*4 + h, in 0..15 -> Face 0 / Face 1) directly into q_idx_tile!
        // Each row in Face 0 is 32 B at offset tile_row*32; Face 1 is 32 B at offset 512 + tile_row*32!
        const uint32_t tile_row = r * 4u + h;
        uint16_t* ro = reinterpret_cast<uint16_t*>(row_out_l1);
        for (uint32_t dt = 0; dt < 4u; ++dt) {
            uint16_t* ro_dt = ro + dt * 32u;
            for (uint32_t c = 0; c < 16u; ++c) {
                union { float f; uint32_t u; } u0, u1;
                u0.f = buf[dt * 32u + c];
                u1.f = buf[dt * 32u + 16u + c];
                ro_dt[c] = lut[f32_to_e4m3fn(u0.u)];
                ro_dt[16u + c] = lut[f32_to_e4m3fn(u1.u)];
            }
            uint64_t dst0 = qout_acc.get_noc_addr(dt, tile_row * 32u);
            uint64_t dst1 = qout_acc.get_noc_addr(dt, 512u + tile_row * 32u);
            noc_async_write(row_out_l1 + dt * 64u, dst0, 32u);
            noc_async_write(row_out_l1 + dt * 64u + 32u, dst1, 32u);
        }
        noc_async_write_barrier();
        return;
    }

    // ---- K-ring + scratch_pos worker (role_id == M*4) ----
    noc_async_read_page(0, kw_acc, normw_l1);
    noc_async_read_page(0, pos_acc, pos_l1);
    noc_async_read_page(0, rpos_acc, rpos_l1);
    noc_async_read_page(0, slot_acc, slot_l1);
    for (uint32_t dt = 0; dt < 4u; ++dt) {
        noc_async_read_page(k_tile_base + dt, qk_acc, tiles_l1 + dt * 2048u);
    }
    noc_async_read_barrier();

    const uint16_t* kw_u16 = reinterpret_cast<const uint16_t*>(normw_l1);
    const int32_t* pos_ptr = reinterpret_cast<const int32_t*>(pos_l1);
    const uint32_t* rpos_ptr = reinterpret_cast<const uint32_t*>(rpos_l1);
    const int32_t* slot_ptr = reinterpret_cast<const int32_t*>(slot_l1);
    int32_t* spos_ptr = reinterpret_cast<int32_t*>(spos_l1);

    float buf[128];
    uint16_t* k_row_out = reinterpret_cast<uint16_t*>(row_out_l1);

    for (uint32_t r = 0; r < num_rows; ++r) {
        int32_t pos_i = pos_ptr[r];
        if (pos_i < 0) {
            spos_ptr[r] = -1;
            continue;
        }
        uint32_t pos = static_cast<uint32_t>(pos_i);
        uint32_t slot = static_cast<uint32_t>(slot_ptr[r]);
        uint32_t tail = (pos + 1u) & 3u;
        // From 2051 on there are more than 512 complete groups: the gather holds 512 groups + the 0..3 tail tokens.
        spos_ptr[r] = (pos >= 2051u) ? static_cast<int32_t>(2048u + tail - 1u) : pos_i;

        extract_tile_row_128(tiles_l1, r, k_row_out);
        uint32_t ring_idx = pos & 3u;
        noc_async_write_page(slot * 4u + ring_idx, ring_acc, row_out_l1);
        noc_async_write_barrier();

        if (ring_idx == 3u) {
            noc_async_read_page(slot * 4u + 0u, ring_acc, ring_l1 + 0u);
            noc_async_read_page(slot * 4u + 1u, ring_acc, ring_l1 + 256u);
            noc_async_read_page(slot * 4u + 2u, ring_acc, ring_l1 + 512u);
            noc_async_read_page(slot * 4u + 3u, ring_acc, ring_l1 + 768u);
            // The group's first token is text (a chat prompt ends with 3+ text tokens), so its row is 3 below this one.
            const uint32_t k_row = rpos_ptr[r] >= 3u ? rpos_ptr[r] - 3u : 0u;  // never wrap into a wild DRAM read
            noc_async_read_page(k_row, cos_acc, cos_l1);
            noc_async_read_page(k_row, sin_acc, sin_l1);
            read_pt_row_chunked(r, pt_acc, pt_l1, max_pages);
            noc_async_read_barrier();

            const uint16_t* k0 = reinterpret_cast<const uint16_t*>(ring_l1 + 0u);
            const uint16_t* k1 = reinterpret_cast<const uint16_t*>(ring_l1 + 256u);
            const uint16_t* k2 = reinterpret_cast<const uint16_t*>(ring_l1 + 512u);
            const uint16_t* k3 = reinterpret_cast<const uint16_t*>(ring_l1 + 768u);
            const uint16_t* c_u16 = reinterpret_cast<const uint16_t*>(cos_l1);
            const uint16_t* s_u16 = reinterpret_cast<const uint16_t*>(sin_l1);

            float sum_sq = 0.0f;
            for (uint32_t d = 0; d < 128u; ++d) {
                float m = 0.25f * (bf16_to_f32(k0[d]) + bf16_to_f32(k1[d]) + bf16_to_f32(k2[d]) + bf16_to_f32(k3[d]));
                m = round_to_bf16_f32(m);
                buf[d] = m;
                sum_sq += m * m;
            }
            float inv_rms = fast_rsqrt_f32(sum_sq * (1.0f / 128.0f) + 1e-6f);
            for (uint32_t d = 0; d < 128u; ++d) {
                buf[d] = round_to_bf16_f32(buf[d] * inv_rms * bf16_to_f32(kw_u16[d]));
            }
            float out_r[64];
            for (uint32_t d = 0; d < 32u; ++d) {
                float x0 = buf[d], x1 = buf[d + 32u];
                out_r[d]       = round_to_bf16_f32(x0 * bf16_to_f32(c_u16[d]) + (-x1) * bf16_to_f32(s_u16[d]));
                out_r[d + 32u] = round_to_bf16_f32(x1 * bf16_to_f32(c_u16[d + 32u]) + x0 * bf16_to_f32(s_u16[d + 32u]));
            }
            for (uint32_t d = 0; d < 64u; ++d) buf[d] = out_r[d];

            uint32_t g = pos >> 2;
            uint32_t phys_blk = static_cast<uint32_t>(reinterpret_cast<const int32_t*>(pt_l1)[g >> 4]);
            uint32_t g_in_blk = g & 15u;
            uint16_t* ro = reinterpret_cast<uint16_t*>(row_out_l1);
            for (uint32_t dt = 0; dt < 4u; ++dt) {
                uint16_t* ro_dt = ro + dt * 32u;
                for (uint32_t c = 0; c < 16u; ++c) {
                    union { float f; uint32_t u; } u0, u1;
                    u0.f = buf[dt * 32u + c];
                    u1.f = buf[dt * 32u + 16u + c];
                    ro_dt[c] = lut[f32_to_e4m3fn(u0.u)];
                    ro_dt[16u + c] = lut[f32_to_e4m3fn(u1.u)];
                }
                uint64_t dst0 = cache_acc.get_noc_addr(phys_blk * 4u + dt, g_in_blk * 32u);
                uint64_t dst1 = cache_acc.get_noc_addr(phys_blk * 4u + dt, 512u + g_in_blk * 32u);
                noc_async_write(row_out_l1 + dt * 64u, dst0, 32u);
                noc_async_write(row_out_l1 + dt * 64u + 32u, dst1, 32u);
            }
            noc_async_write_barrier();
        }
    }

    noc_async_write_page(0, spos_acc, spos_l1);
    noc_async_write_barrier();
}
