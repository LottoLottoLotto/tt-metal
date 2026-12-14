// Bit-exact BFP8 4-token-group sparse KV gather (BRISC = K, NCRISC = V) — PIPELINED & DEDUPED:
// 1. Reads ONLY active_pages = ((cur_pos >> 6) + 16) & ~15 of the page table (16x less at 8K, 4x at 32K)
// 2. Deduplicates unique 32-token source tile-rows across all 8 groups of an output tile (1..8 unique tile-rows)
// 3. Pipelines ALL unique source tile-row reads in a SINGLE noc_async_read_barrier() burst (zero serial stalls!)
// 100% bit-identical (0.0 max_abs) to full-tile gather.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "models/demos/blackhole/qwen4/qsa_e4m3_common.h"

static constexpr uint32_t TILE_BYTES = 1088u;
static constexpr uint32_t DIM_TILES = 8u;
static constexpr uint32_t UNITS_PER_HEAD = 65u;

static inline void copy_bfp8_rows(
    const uint8_t* src_tile,
    uint8_t* dst_tile,
    uint32_t src_r0,
    uint32_t dst_r0,
    uint32_t n_rows
) {
    uint32_t sf_hi = (src_r0 >= 16u) ? 1u : 0u;
    uint32_t df_hi = (dst_r0 >= 16u) ? 1u : 0u;
    uint32_t sr = src_r0 & 15u;
    uint32_t dr = dst_r0 & 15u;

    uint32_t s_exp0 = sf_hi ? 32u : 0u;
    uint32_t s_exp1 = sf_hi ? 48u : 16u;
    uint32_t d_exp0 = df_hi ? 32u : 0u;
    uint32_t d_exp1 = df_hi ? 48u : 16u;

    uint32_t s_man0 = sf_hi ? 576u : 64u;
    uint32_t s_man1 = sf_hi ? 832u : 320u;
    uint32_t d_man0 = df_hi ? 576u : 64u;
    uint32_t d_man1 = df_hi ? 832u : 320u;

    for (uint32_t i = 0; i < n_rows; ++i) {
        dst_tile[d_exp0 + dr + i] = src_tile[s_exp0 + sr + i];
        dst_tile[d_exp1 + dr + i] = src_tile[s_exp1 + sr + i];
        const uint32_t* sm0 = reinterpret_cast<const uint32_t*>(src_tile + s_man0 + (sr + i) * 16u);
        uint32_t* dm0 = reinterpret_cast<uint32_t*>(dst_tile + d_man0 + (dr + i) * 16u);
        dm0[0] = sm0[0]; dm0[1] = sm0[1]; dm0[2] = sm0[2]; dm0[3] = sm0[3];
        const uint32_t* sm1 = reinterpret_cast<const uint32_t*>(src_tile + s_man1 + (sr + i) * 16u);
        uint32_t* dm1 = reinterpret_cast<uint32_t*>(dst_tile + d_man1 + (dr + i) * 16u);
        dm1[0] = sm1[0]; dm1[1] = sm1[1]; dm1[2] = sm1[2]; dm1[3] = sm1[3];
    }
}

void kernel_main() {
    constexpr uint32_t cb_src = get_compile_time_arg_val(0); // 64 tiles = 69632 B (up to 8 unique tile-rows!)
    constexpr uint32_t cb_dst = get_compile_time_arg_val(1); // 8 tiles = 8704 B
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
    constexpr uint32_t num_rows = get_compile_time_arg_val(3);
    constexpr uint32_t max_pages = get_compile_time_arg_val(4);
    constexpr uint32_t is_v = get_compile_time_arg_val(5);
    (void)is_v;

    constexpr auto kv_src_args = TensorAccessorArgs<6>();
    constexpr auto kv_dst_args = TensorAccessorArgs<kv_src_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<kv_dst_args.next_compile_time_args_offset()>();
    constexpr auto topk_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<topk_args.next_compile_time_args_offset()>();

    const uint32_t kv_src_addr = get_arg_val<uint32_t>(0);
    const uint32_t kv_dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t pt_addr = get_arg_val<uint32_t>(2);
    const uint32_t topk_addr = get_arg_val<uint32_t>(3);
    const uint32_t pos_addr = get_arg_val<uint32_t>(4);
    const uint32_t work_start = get_arg_val<uint32_t>(5);
    const uint32_t work_end = get_arg_val<uint32_t>(6);

    if (work_start >= work_end) {
        return;
    }

    const auto kv_src = TensorAccessor(kv_src_args, kv_src_addr);
    const auto kv_dst = TensorAccessor(kv_dst_args, kv_dst_addr);
    const auto pt_acc = TensorAccessor(pt_args, pt_addr);
    const auto topk_acc = TensorAccessor(topk_args, topk_addr);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr);

    uint32_t src_l1 = get_write_ptr(cb_src);
    uint32_t dst_l1 = get_write_ptr(cb_dst);
    uint32_t meta_l1 = get_write_ptr(cb_meta);

    uint32_t topk_l1 = meta_l1;
    uint32_t pt_l1 = meta_l1 + 2048u;
    uint32_t pos_l1 = pt_l1 + max_pages * 4u;

    noc_async_read_page(0, pos_acc, pos_l1);
    noc_async_read_barrier();
    const volatile int32_t* cur_pos_ptr = reinterpret_cast<const volatile int32_t*>(pos_l1);

    uint32_t loaded_row = 0xFFFFFFFFu;

    for (uint32_t u = work_start; u < work_end; ++u) {
        uint32_t row = u / (2u * UNITS_PER_HEAD);
        uint32_t rem = u - row * (2u * UNITS_PER_HEAD);
        uint32_t kv_head = rem / UNITS_PER_HEAD;
        uint32_t out_tok_tile = rem - kv_head * UNITS_PER_HEAD; // 0..64

        int32_t cur_pos_i = cur_pos_ptr[row];
        if (cur_pos_i < 0) continue;
        uint32_t cur_pos = static_cast<uint32_t>(cur_pos_i);

        if (row != loaded_row) {
            uint32_t active_pages = (((cur_pos >> 6) + 1u) + 15u) & ~15u;
            if (active_pages > max_pages) active_pages = max_pages;
            noc_async_read_page(row, topk_acc, topk_l1);
            read_pt_row_chunked(row, pt_acc, pt_l1, active_pages);
            noc_async_read_barrier();
            loaded_row = row;
        }

        const uint32_t* topk_ptr = reinterpret_cast<const uint32_t*>(topk_l1);
        const int32_t* pt_ptr = reinterpret_cast<const int32_t*>(pt_l1);
        uint32_t n_groups_avail = (cur_pos + 1u) >> 2;
        uint32_t active_groups = (n_groups_avail < 512u) ? n_groups_avail : 512u;
        uint32_t tail_tile = active_groups >> 3;        // 64 when sparse (>=512 groups), <64 when short-context in mixed batch
        uint32_t tail_dst_r0 = (active_groups & 7u) * 4u;

        if (out_tok_tile > tail_tile) {
            continue;
        }

        if (out_tok_tile < tail_tile) {
            // 1. Deduplicate unique source tile-rows across the 8 ascending groups & pipeline ALL reads in 1 burst!
            uint32_t base_g_idx = out_tok_tile * 8u;
            uint32_t uniq_tr[8];
            uint32_t slot_buf[8];
            uint32_t slot_sr0[8];
            uint32_t n_uniq = 0u;

            for (uint32_t slot = 0; slot < 8u; ++slot) {
                uint32_t g = topk_ptr[base_g_idx + slot];
                uint32_t log_page = g >> 4;
                uint32_t g_in_page = g & 15u;
                uint32_t phys_page = static_cast<uint32_t>(pt_ptr[log_page]);
                uint32_t tok_tile = g_in_page >> 3;
                uint32_t tr = ((phys_page * 2u) + kv_head) * 2u + tok_tile;
                slot_sr0[slot] = (g_in_page & 7u) * 4u;

                if (n_uniq > 0u && uniq_tr[n_uniq - 1u] == tr) {
                    slot_buf[slot] = n_uniq - 1u;
                } else {
                    uint32_t bi = n_uniq++;
                    uniq_tr[bi] = tr;
                    slot_buf[slot] = bi;
                    uint32_t base_tile = tr * DIM_TILES;
                    uint32_t dst_buf = src_l1 + bi * (DIM_TILES * TILE_BYTES);
                    for (uint32_t d = 0; d < DIM_TILES; ++d) {
                        noc_async_read_page(base_tile + d, kv_src, dst_buf + d * TILE_BYTES);
                    }
                }
            }
            noc_async_read_barrier();

            for (uint32_t slot = 0; slot < 8u; ++slot) {
                uint32_t buf_l1 = src_l1 + slot_buf[slot] * (DIM_TILES * TILE_BYTES);
                uint32_t sr0 = slot_sr0[slot];
                uint32_t dr0 = slot * 4u;
                for (uint32_t d = 0; d < DIM_TILES; ++d) {
                    copy_bfp8_rows(
                        reinterpret_cast<const uint8_t*>(buf_l1 + d * TILE_BYTES),
                        reinterpret_cast<uint8_t*>(dst_l1 + d * TILE_BYTES),
                        sr0, dr0, 4u
                    );
                }
            }
        } else {
            // Tail tile (out_tok_tile == tail_tile): zero dst, copy any partial groups (<8) when short-ctx, then tail_len rows
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_l1);
            for (uint32_t i = 0; i < (DIM_TILES * TILE_BYTES) / 4u; ++i) {
                dst32[i] = 0u;
            }
            uint32_t rem_groups = active_groups & 7u;
            uint32_t base_g_idx = out_tok_tile * 8u;
            for (uint32_t slot = 0; slot < rem_groups; ++slot) {
                uint32_t g = topk_ptr[base_g_idx + slot];
                uint32_t log_page = g >> 4;
                uint32_t g_in_page = g & 15u;
                uint32_t phys_page = static_cast<uint32_t>(pt_ptr[log_page]);
                uint32_t tok_tile = g_in_page >> 3;
                uint32_t sr0 = (g_in_page & 7u) * 4u;
                uint32_t base_tile = (((phys_page * 2u) + kv_head) * 2u + tok_tile) * DIM_TILES;
                for (uint32_t d = 0; d < DIM_TILES; ++d) {
                    noc_async_read_page(base_tile + d, kv_src, src_l1 + d * TILE_BYTES);
                }
                noc_async_read_barrier();
                for (uint32_t d = 0; d < DIM_TILES; ++d) {
                    copy_bfp8_rows(
                        reinterpret_cast<const uint8_t*>(src_l1 + d * TILE_BYTES),
                        reinterpret_cast<uint8_t*>(dst_l1 + d * TILE_BYTES),
                        sr0, slot * 4u, 4u
                    );
                }
            }
            uint32_t tail_len = (cur_pos + 1u) & 3u;
            if (tail_len > 0u) {
                uint32_t tail_start = (cur_pos + 1u) & ~3u;
                uint32_t log_page = tail_start >> 6;
                uint32_t tok_in_page = tail_start & 63u;
                uint32_t phys_page = static_cast<uint32_t>(pt_ptr[log_page]);
                uint32_t tok_tile = tok_in_page >> 5;
                uint32_t src_r0 = tok_in_page & 31u;
                uint32_t base_tile = (((phys_page * 2u) + kv_head) * 2u + tok_tile) * DIM_TILES;
                for (uint32_t d = 0; d < DIM_TILES; ++d) {
                    noc_async_read_page(base_tile + d, kv_src, src_l1 + d * TILE_BYTES);
                }
                noc_async_read_barrier();
                for (uint32_t d = 0; d < DIM_TILES; ++d) {
                    copy_bfp8_rows(
                        reinterpret_cast<const uint8_t*>(src_l1 + d * TILE_BYTES),
                        reinterpret_cast<uint8_t*>(dst_l1 + d * TILE_BYTES),
                        src_r0, tail_dst_r0, tail_len
                    );
                }
            }
        }

        uint32_t dst_blk = row * 33u + (out_tok_tile >> 1);
        uint32_t dst_tok_tile = out_tok_tile & 1u;
        uint32_t dst_base_tile = (((dst_blk * 2u) + kv_head) * 2u + dst_tok_tile) * DIM_TILES;
        for (uint32_t d = 0; d < DIM_TILES; ++d) {
            noc_async_write_page(dst_base_tile + d, kv_dst, dst_l1 + d * TILE_BYTES);
        }
        noc_async_write_barrier();
    }
}
