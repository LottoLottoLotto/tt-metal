// Path B S7 (220-worker Dual-RISC): Device-side QSA Indexer Key Compression & Paged Face-Pair Write.
// Consumes k_tile [1, 1, pad_T, 128] BF16 TILE directly from ttnn.matmul,
// computes exact upstream Qwen4MoeTextQSAIndexer compressed keys for complete 4-token groups,
// quantizes to bit-exact IEEE FP8 E4M3fn (0-mismatch vs torch.float8_e4m3fn), maps back to exact BF16,
// and writes directly into paged_idx_k_cache [num_blocks * 4, 512] BF16 face-pair layout!
// Sharded by 4-token group across up to 110 cores x 2 RISCs = 220 workers (2-3 groups/worker for 2K chunks),
// with 4-group pipelined cos/sin reads and single-barrier write bursts (~6x faster than 32-core BRISC-only).
//
// Compile-time args:
//   [0] = cb_in  (0 for BRISC, 1 for NCRISC)
//   [1] = max_pages
//   + TensorAccessorArgs for: k_tile, k_norm_w, cos_dev, sin_dev, page_table, paged_idx_k_cache, raw_k_ring
//
// Runtime args per worker:
//   [0] = k_tile_addr, [1] = w_addr, [2] = cos_addr, [3] = sin_addr,
//   [4] = pt_addr, [5] = cache_addr, [6] = ring_addr,
//   [7] = g_start, [8] = g_end, [9] = n_groups_total (T_actual / 4),
//   [10] = chunk_start_pos, [11] = T_actual, [12] = slot_id, [13] = worker_id,
//   [14] = rope_row0: cos/sin row of the chunk's first token (chunk_start_pos for plain text)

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
    constexpr uint32_t max_pages = get_compile_time_arg_val(1);

    constexpr auto k_args = TensorAccessorArgs<2>();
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
    const uint32_t g_start = get_arg_val<uint32_t>(7);
    const uint32_t g_end = get_arg_val<uint32_t>(8);
    const uint32_t n_groups_total = get_arg_val<uint32_t>(9);
    const uint32_t chunk_start_pos = get_arg_val<uint32_t>(10);
    const uint32_t T_actual = get_arg_val<uint32_t>(11);
    const uint32_t slot_id = get_arg_val<uint32_t>(12);
    const uint32_t worker_id = get_arg_val<uint32_t>(13);
    const uint32_t rope_row0 = get_arg_val<uint32_t>(14);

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
    uint32_t cos_l1 = k_l1 + 8192u;           // 512 B (4 x 128 B)
    uint32_t sin_l1 = cos_l1 + 512u;          // 512 B (4 x 128 B)
    uint32_t lut_l1 = sin_l1 + 512u;          // 512 B
    uint32_t tail_l1 = lut_l1 + 512u;         // 256 B
    uint32_t out_l1 = tail_l1 + 256u;         // 1024 B (4 x 256 B = 4 groups x 4 tiles x 64 B)
    uint32_t pt_l1 = out_l1 + 1024u;          // max_pages * 4 B

    uint32_t active_pages = (((chunk_start_pos + T_actual + 63u) >> 6) + 15u) & ~15u;
    if (active_pages > max_pages) active_pages = max_pages;
    if (active_pages == 0u) active_pages = 16u;

    // Worker 0 writes any (T_actual % 4) trailing raw keys into raw_k_ring[slot_id * 4 + 0..tail-1]
    if (worker_id == 0u) {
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

    if (g_start >= g_end) {
        return;
    }

    uint16_t* lut = reinterpret_cast<uint16_t*>(lut_l1);
    init_e4m3fn_to_bf16_lut(lut);

    noc_async_read_page(0, w_acc, w_l1);
    read_pt_row_chunked(0, pt_acc, pt_l1, active_pages);
    noc_async_read_barrier();

    float w_f32[128];
    const uint16_t* w_bf16 = reinterpret_cast<const uint16_t*>(w_l1);
    for (uint32_t d = 0; d < 128u; ++d) w_f32[d] = bf16_to_f32(w_bf16[d]);
    const int32_t* pt_ptr = reinterpret_cast<const int32_t*>(pt_l1);

    const uint32_t chunk_start_group = chunk_start_pos >> 2;

    // If the chunk ends mid-block (n_groups_total % 16 != 0), worker 0 zeroes trailing rows of the last block.
    if (worker_id == 0u && n_groups_total > 0u) {
        uint32_t rem_in_blk = (chunk_start_group + n_groups_total) & 15u;
        if (rem_in_blk != 0u) {
            uint32_t* z32 = reinterpret_cast<uint32_t*>(tail_l1);
            for (uint32_t i = 0; i < 8u; ++i) z32[i] = 0u;
            uint32_t last_blk = (chunk_start_group + n_groups_total - 1u) >> 4;
            uint32_t phys_last = static_cast<uint32_t>(pt_ptr[last_blk]);
            for (uint32_t r = rem_in_blk; r < 16u; ++r) {
                for (uint32_t dt = 0; dt < 4u; ++dt) {
                    uint32_t page_id = phys_last * 4u + dt;
                    noc_async_write(tail_l1, cache_acc.get_noc_addr(page_id, r * 32u), 32u);
                    noc_async_write(tail_l1, cache_acc.get_noc_addr(page_id, 512u + r * 32u), 32u);
                }
            }
            noc_async_write_barrier();
        }
    }

    float buf[128];
    uint32_t loaded_tr = 0xFFFFFFFFu;

    for (uint32_t lg_base = g_start; lg_base < g_end; lg_base += 4u) {
        uint32_t batch = g_end - lg_base;
        if (batch > 4u) batch = 4u;

        // Pipeline all cos/sin reads for this batch (plus the first tile-row if not yet loaded) in ONE barrier!
        uint32_t tr0 = (lg_base * 4u) >> 5;
        if (tr0 != loaded_tr) {
            read_tile_row_4(tr0, k_acc, k_l1);
            loaded_tr = tr0;
        }
        for (uint32_t bi = 0; bi < batch; ++bi) {
            uint32_t rope_row = rope_row0 + (lg_base + bi) * 4u;
            noc_async_read_page(rope_row, cos_acc, cos_l1 + bi * 128u);
            noc_async_read_page(rope_row, sin_acc, sin_l1 + bi * 128u);
        }
        noc_async_read_barrier();

        for (uint32_t bi = 0; bi < batch; ++bi) {
            uint32_t lg = lg_base + bi;
            uint32_t t0 = lg * 4u;
            uint32_t tr = t0 >> 5;
            if (tr != loaded_tr) {
                read_tile_row_4(tr, k_acc, k_l1);
                noc_async_read_barrier();
                loaded_tr = tr;
            }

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
            const uint16_t* c_bf16 = reinterpret_cast<const uint16_t*>(cos_l1 + bi * 128u);
            const uint16_t* s_bf16 = reinterpret_cast<const uint16_t*>(sin_l1 + bi * 128u);
            float out_r[64];
            for (uint32_t d = 0; d < 32u; ++d) {
                float x0 = buf[d], x1 = buf[d + 32u];
                out_r[d]       = round_to_bf16_f32(x0 * bf16_to_f32(c_bf16[d]) + (-x1) * bf16_to_f32(s_bf16[d]));
                out_r[d + 32u] = round_to_bf16_f32(x1 * bf16_to_f32(c_bf16[d + 32u]) + x0 * bf16_to_f32(s_bf16[d + 32u]));
            }
            for (uint32_t d = 0; d < 64u; ++d) buf[d] = out_r[d];

            uint32_t global_g = chunk_start_group + lg;
            uint32_t global_blk = global_g >> 4;
            uint32_t r = global_g & 15u;
            uint32_t phys_blk = static_cast<uint32_t>(pt_ptr[global_blk]);
            uint32_t dst_row_l1 = out_l1 + bi * 256u;
            uint16_t* ro = reinterpret_cast<uint16_t*>(dst_row_l1);
            for (uint32_t dt = 0; dt < 4u; ++dt) {
                uint16_t* ro_dt = ro + dt * 32u;
                for (uint32_t c = 0; c < 16u; ++c) {
                    union { float f; uint32_t u; } cvt0, cvt1;
                    cvt0.f = buf[dt * 32u + c];
                    cvt1.f = buf[dt * 32u + 16u + c];
                    ro_dt[c] = lut[f32_to_e4m3fn(cvt0.u)];
                    ro_dt[16u + c] = lut[f32_to_e4m3fn(cvt1.u)];
                }
                uint32_t page_id = phys_blk * 4u + dt;
                noc_async_write(dst_row_l1 + dt * 64u, cache_acc.get_noc_addr(page_id, r * 32u), 32u);
                noc_async_write(dst_row_l1 + dt * 64u + 32u, cache_acc.get_noc_addr(page_id, 512u + r * 32u), 32u);
            }
        }
        noc_async_write_barrier();
    }
}
