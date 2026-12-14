// Path B S7: Device-side QSA Indexer Key Compression & Paged Face-Pair Write (Prefill, TILE-direct input).
// Consumes k_tile [1, 1, pad_T, 128] BF16 TILE directly from ttnn.matmul (eliminating to_layout(RM) + slice + reshape),
// computes exact upstream Qwen4MoeTextQSAIndexer compressed keys for complete 4-token groups,
// quantizes to bit-exact IEEE FP8 E4M3fn (0-mismatch vs torch.float8_e4m3fn), maps back to exact BF16,
// and writes directly into paged_idx_k_cache [num_blocks * 4, 512] BF16 face-pair layout!
// Also writes any (T_actual % 4) trailing raw keys into raw_k_ring[slot * 4 + 0..tail-1].
//
// Each 64-token KV block = 16 groups = 2 tile-rows (4 tiles per 32-token tile-row, 8 KB per half-block).
// Compile-time args:
//   [0] = cb_in  (L1 scratch: w_f32 256B + k_tiles 8192B + cos 128B + sin 128B + lut 512B + tail_row 256B + pt)
//   [1] = cb_out (4096 B L1 buffer for 4 face-pair pages = 1 full 16-group KV block)
//   [2] = max_pages
//   + TensorAccessorArgs for: k_tile [1,1,pad_T,128] BF16 TILE, k_norm_w [1,128] BF16 RM,
//                             cos_dev [max_seq,64] BF16 RM, sin_dev [max_seq,64] BF16 RM,
//                             page_table [1,max_pages] INT32 RM,
//                             paged_idx_k_cache [num_blocks*4,512] BF16 RM,
//                             raw_k_ring [max_slots*4,128] BF16 RM
//
// Runtime args per core:
//   [0] = k_tile_addr, [1] = w_addr, [2] = cos_addr, [3] = sin_addr,
//   [4] = pt_addr, [5] = cache_addr, [6] = ring_addr,
//   [7] = blk_start, [8] = blk_end, [9] = n_groups_total (T_actual / 4),
//   [10] = chunk_start_pos, [11] = T_actual, [12] = slot_id, [13] = core_id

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

template <typename Acc>
static inline void read_tile_row_4(uint32_t tr, const Acc& k_acc, uint32_t k_l1) {
    uint32_t base_tile = tr * 4u;
    noc_async_read_page(base_tile + 0u, k_acc, k_l1 + 0u);
    noc_async_read_page(base_tile + 1u, k_acc, k_l1 + 2048u);
    noc_async_read_page(base_tile + 2u, k_acc, k_l1 + 4096u);
    noc_async_read_page(base_tile + 3u, k_acc, k_l1 + 6144u);
}

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t max_pages = get_compile_time_arg_val(2);

    constexpr auto k_args = TensorAccessorArgs<3>();
    constexpr auto w_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto cache_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    constexpr auto ring_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();

    const uint32_t k_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t cos_addr = get_arg_val<uint32_t>(2);
    const uint32_t sin_addr = get_arg_val<uint32_t>(3);
    const uint32_t pt_addr = get_arg_val<uint32_t>(4);
    const uint32_t cache_addr = get_arg_val<uint32_t>(5);
    const uint32_t ring_addr = get_arg_val<uint32_t>(6);
    const uint32_t blk_start = get_arg_val<uint32_t>(7);
    const uint32_t blk_end = get_arg_val<uint32_t>(8);
    const uint32_t n_groups_total = get_arg_val<uint32_t>(9);
    const uint32_t chunk_start_pos = get_arg_val<uint32_t>(10);
    const uint32_t T_actual = get_arg_val<uint32_t>(11);
    const uint32_t slot_id = get_arg_val<uint32_t>(12);
    const uint32_t core_id = get_arg_val<uint32_t>(13);

    const auto k_acc = TensorAccessor(k_args, k_addr);
    const auto w_acc = TensorAccessor(w_args, w_addr);
    const auto cos_acc = TensorAccessor(cos_args, cos_addr);
    const auto sin_acc = TensorAccessor(sin_args, sin_addr);
    const auto pt_acc = TensorAccessor(pt_args, pt_addr);
    const auto cache_acc = TensorAccessor(cache_args, cache_addr);
    const auto ring_acc = TensorAccessor(ring_args, ring_addr);

    uint32_t base_l1 = get_write_ptr(cb_in);
    uint32_t w_l1 = base_l1;                  // 256 B
    uint32_t k_l1 = w_l1 + 256u;              // 8192 B (4 BF16 tiles = 32 tokens x 128 dims)
    uint32_t cos_l1 = k_l1 + 8192u;           // 128 B
    uint32_t sin_l1 = cos_l1 + 128u;          // 128 B
    uint32_t lut_l1 = sin_l1 + 128u;          // 512 B
    uint32_t tail_l1 = lut_l1 + 512u;         // 256 B
    uint32_t pt_l1 = tail_l1 + 256u;          // max_pages * 4 B
    uint32_t out_l1 = get_write_ptr(cb_out);  // 4096 B (4 pages of 1024 B = 1 KV block)

    // Core 0 writes any (T_actual % 4) trailing raw keys into raw_k_ring[slot_id * 4 + 0..tail-1]
    if (core_id == 0u) {
        uint32_t tail = T_actual & 3u;
        if (tail > 0u) {
            uint32_t t_base = T_actual & ~3u;
            uint32_t tr = t_base >> 5;
            read_tile_row_4(tr, k_acc, k_l1);
            noc_async_read_barrier();
            uint16_t* row_out = reinterpret_cast<uint16_t*>(tail_l1);
            for (uint32_t i = 0; i < tail; ++i) {
                uint32_t row_in_tile = (t_base + i) & 31u;
                uint32_t face_row_hi = (row_in_tile >> 4) << 1;  // 0 or 2
                uint32_t r_in_face = (row_in_tile & 15u) << 4;
                for (uint32_t dt = 0; dt < 4u; ++dt) {
                    const uint16_t* tile = reinterpret_cast<const uint16_t*>(k_l1 + dt * 2048u);
                    const uint16_t* f0 = tile + (face_row_hi << 8) + r_in_face;
                    const uint16_t* f1 = tile + ((face_row_hi | 1u) << 8) + r_in_face;
                    for (uint32_t c = 0; c < 16u; ++c) {
                        row_out[dt * 32u + c] = f0[c];
                        row_out[dt * 32u + 16u + c] = f1[c];
                    }
                }
                noc_async_write_page(slot_id * 4u + i, ring_acc, tail_l1);
                noc_async_write_barrier();
            }
        }
    }

    if (blk_start >= blk_end) return;

    uint16_t* lut = reinterpret_cast<uint16_t*>(lut_l1);
    init_e4m3fn_to_bf16_lut(lut);

    noc_async_read_page(0, w_acc, w_l1);
    read_pt_row_chunked(0, pt_acc, pt_l1, max_pages);
    noc_async_read_barrier();

    float w_f32[128];
    const uint16_t* w_bf16 = reinterpret_cast<const uint16_t*>(w_l1);
    for (uint32_t d = 0; d < 128u; ++d) w_f32[d] = bf16_to_f32(w_bf16[d]);
    const int32_t* pt_ptr = reinterpret_cast<const int32_t*>(pt_l1);

    uint32_t chunk_start_group = chunk_start_pos >> 2;
    float buf[128];

    for (uint32_t lb = blk_start; lb < blk_end; ++lb) {
        uint32_t g0_local = lb * 16u;
        uint32_t g_cnt = n_groups_total - g0_local;
        if (g_cnt > 16u) g_cnt = 16u;

        // Zero output block buffer (for partial last block)
        uint32_t* out32 = reinterpret_cast<uint32_t*>(out_l1);
        for (uint32_t i = 0; i < 1024u; ++i) out32[i] = 0u;

        uint32_t loaded_tr = 0xFFFFFFFFu;
        for (uint32_t r = 0; r < g_cnt; ++r) {
            uint32_t lg = g0_local + r;
            uint32_t t0 = lg * 4u;
            uint32_t tr = t0 >> 5;
            uint32_t global_pos = chunk_start_pos + t0;
            if (tr != loaded_tr) {
                read_tile_row_4(tr, k_acc, k_l1);
                loaded_tr = tr;
            }
            noc_async_read_page(global_pos, cos_acc, cos_l1);
            noc_async_read_page(global_pos, sin_acc, sin_l1);
            noc_async_read_barrier();

            // All 4 tokens [t0 .. t0+3] lie inside the same 16-row face (since t0 is a multiple of 4).
            uint32_t row_in_tile = t0 & 31u;
            uint32_t face_row_hi = (row_in_tile >> 4) << 1;  // 0 or 2
            uint32_t r_in_face = (row_in_tile & 15u) << 4;

            float sum_sq = 0.0f;
            for (uint32_t dt = 0; dt < 4u; ++dt) {
                const uint16_t* tile = reinterpret_cast<const uint16_t*>(k_l1 + dt * 2048u);
                const uint16_t* f0 = tile + (face_row_hi << 8) + r_in_face;
                const uint16_t* f1 = tile + ((face_row_hi | 1u) << 8) + r_in_face;
                for (uint32_t c = 0; c < 16u; ++c) {
                    float m0 = 0.25f * (bf16_to_f32(f0[c]) + bf16_to_f32(f0[16u + c]) + bf16_to_f32(f0[32u + c]) + bf16_to_f32(f0[48u + c]));
                    m0 = round_to_bf16_f32(m0);
                    buf[dt * 32u + c] = m0;
                    sum_sq += m0 * m0;

                    float m1 = 0.25f * (bf16_to_f32(f1[c]) + bf16_to_f32(f1[16u + c]) + bf16_to_f32(f1[32u + c]) + bf16_to_f32(f1[48u + c]));
                    m1 = round_to_bf16_f32(m1);
                    buf[dt * 32u + 16u + c] = m1;
                    sum_sq += m1 * m1;
                }
            }
            float inv_rms = fast_rsqrt_f32(sum_sq * (1.0f / 128.0f) + 1e-6f);
            for (uint32_t d = 0; d < 128u; ++d) {
                buf[d] = round_to_bf16_f32(buf[d] * inv_rms * w_f32[d]);
            }
            const uint16_t* c_bf16 = reinterpret_cast<const uint16_t*>(cos_l1);
            const uint16_t* s_bf16 = reinterpret_cast<const uint16_t*>(sin_l1);
            float out_r[64];
            for (uint32_t d = 0; d < 32u; ++d) {
                float x0 = buf[d], x1 = buf[d + 32u];
                out_r[d]       = round_to_bf16_f32(x0 * bf16_to_f32(c_bf16[d]) + (-x1) * bf16_to_f32(s_bf16[d]));
                out_r[d + 32u] = round_to_bf16_f32(x1 * bf16_to_f32(c_bf16[d + 32u]) + x0 * bf16_to_f32(s_bf16[d + 32u]));
            }
            for (uint32_t d = 0; d < 64u; ++d) buf[d] = out_r[d];

            // Quantize to exact FP8 E4M3fn -> exact BF16, pack into face-pair layout for row r!
            for (uint32_t dt = 0; dt < 4u; ++dt) {
                uint16_t* page_u16 = reinterpret_cast<uint16_t*>(out_l1 + dt * 1024u);
                uint16_t* f0_row = page_u16 + r * 16u;
                uint16_t* f1_row = page_u16 + 256u + r * 16u;
                for (uint32_t c = 0; c < 16u; ++c) {
                    union { float f; uint32_t u; } cvt0, cvt1;
                    cvt0.f = buf[dt * 32u + c];
                    cvt1.f = buf[dt * 32u + 16u + c];
                    f0_row[c] = lut[f32_to_e4m3fn(cvt0.u)];
                    f1_row[c] = lut[f32_to_e4m3fn(cvt1.u)];
                }
            }
        }

        uint32_t global_blk = (chunk_start_group + g0_local) >> 4;
        uint32_t phys_blk = static_cast<uint32_t>(pt_ptr[global_blk]);
        for (uint32_t dt = 0; dt < 4u; ++dt) {
            noc_async_write_page(phys_blk * 4u + dt, cache_acc, out_l1 + dt * 1024u);
        }
        noc_async_write_barrier();
    }
}
