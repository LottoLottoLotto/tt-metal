// 32-core Tree-Reduced Parallel Deterministic Radix Top-512 Select — OPTIMIZED:
// 1. Dynamic 64B-aligned sharding across all 32 workers (64 floats/core at 8K, 256 at 32K, 512 at 64K, 1024 at 131K)
// 2. Active-set compaction after Pass 1/2/3 (shrinks inner loop from 1024 -> ~20 -> ~2 keys!)
// 3. 2-level 8x4 tree reduction + early exit when bin count == rem
// Output: 512 uint32 group IDs sorted in ASCENDING group_id order — 100% IDENTICAL to stable sort!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static constexpr uint32_t NUM_WORKERS = 32u;

static inline uint32_t fp32_to_ordered(uint32_t bits) {
    if (bits == 0x80000000u) bits = 0u;
    uint32_t mask = -int32_t(bits >> 31) | 0x80000000u;
    return bits ^ mask;
}

void kernel_main() {
    constexpr uint32_t cb_scores = get_compile_time_arg_val(0);
    constexpr uint32_t cb_work = get_compile_time_arg_val(1);
    constexpr uint32_t max_groups = get_compile_time_arg_val(2);
    constexpr uint32_t floats_per_page = get_compile_time_arg_val(3);
    constexpr uint32_t sem_gather_id = get_compile_time_arg_val(4);
    constexpr uint32_t sem_bcast_id = get_compile_time_arg_val(5);
    constexpr uint32_t pages_per_row = max_groups / floats_per_page;

    constexpr auto scores_args = TensorAccessorArgs<6>();
    constexpr auto out_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const uint32_t scores_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t pos_addr = get_arg_val<uint32_t>(2);
    const uint32_t row_id = get_arg_val<uint32_t>(3);
    const uint32_t wid = get_arg_val<uint32_t>(4);
    const uint32_t coord_x = get_arg_val<uint32_t>(5);
    const uint32_t coord_y = get_arg_val<uint32_t>(6);
    const uint32_t parent_x = get_arg_val<uint32_t>(7);
    const uint32_t parent_y = get_arg_val<uint32_t>(8);

    uint32_t sub_xy[8];
    uint32_t child_xy[4];
    const bool is_sub = ((wid & 3u) == 0u);
    const uint32_t sub_id = wid >> 2;
    const uint32_t slot_in_sub = wid & 3u;
    if (wid == 0u) {
        for (uint32_t s = 1u; s < 8u; ++s) sub_xy[s] = get_arg_val<uint32_t>(8u + s);
        for (uint32_t c = 1u; c < 4u; ++c) child_xy[c] = get_arg_val<uint32_t>(15u + c);
    } else if (is_sub) {
        for (uint32_t c = 1u; c < 4u; ++c) child_xy[c] = get_arg_val<uint32_t>(8u + c);
    }

    const auto scores_acc = TensorAccessor(scores_args, scores_addr);
    const auto out_acc = TensorAccessor(out_args, out_addr);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr);

    uint32_t scores_l1 = get_write_ptr(cb_scores); // 8192 B: [0..4095] keys[1024], [4096..8191] active[1024]
    uint32_t active_l1 = scores_l1 + 4096u;
    uint32_t work_l1 = get_write_ptr(cb_work);
    uint32_t hist_base = work_l1;
    uint32_t counts_all_l1 = work_l1 + 11264u;
    uint32_t bcast_l1 = work_l1 + 11520u;
    uint32_t out_l1 = work_l1 + 11776u;
    uint32_t pos_l1 = work_l1 + 13824u;

    uint32_t sem_gather_l1 = get_semaphore(sem_gather_id);
    uint32_t sem_bcast_l1 = get_semaphore(sem_bcast_id);
    volatile tt_l1_ptr uint32_t* sem_gather = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_gather_l1);
    volatile tt_l1_ptr uint32_t* sem_bcast = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_l1);
    uint64_t coord_sem_addr = get_noc_addr(coord_x, coord_y, sem_gather_l1);
    uint64_t parent_sem_addr = get_noc_addr(parent_x, parent_y, sem_gather_l1);

    noc_async_read_page(0, pos_acc, pos_l1);
    noc_async_read_barrier();
    int32_t cur_pos = reinterpret_cast<const volatile int32_t*>(pos_l1)[row_id];
    uint32_t n_groups = static_cast<uint32_t>(cur_pos + 1) >> 2;
    if (n_groups > max_groups) n_groups = max_groups;

    if (n_groups <= 512u) {
        if (wid == 0u) {
            uint32_t* out_ids = reinterpret_cast<uint32_t*>(out_l1);
            for (uint32_t i = 0; i < 512u; ++i) out_ids[i] = (i < n_groups) ? i : 0u;
            noc_async_write_page(row_id, out_acc, out_l1);
            noc_async_write_barrier();
        }
        return;
    }

    // Dynamic 64B-aligned (16-float) sharding across all 32 workers!
    uint32_t chunk = ((n_groups + 31u) >> 5);
    chunk = (chunk + 15u) & ~15u; // multiple of 16 floats = 64 B
    if (chunk > floats_per_page) chunk = floats_per_page;

    uint32_t g_start = wid * chunk;
    uint32_t g_end = g_start + chunk;
    if (g_end > n_groups) g_end = n_groups;
    uint32_t local_n = (g_start < n_groups) ? (g_end - g_start) : 0u;

    uint32_t* keys = reinterpret_cast<uint32_t*>(scores_l1);
    uint32_t* active = reinterpret_cast<uint32_t*>(active_l1);
    if (local_n > 0u) {
        // Read up to 2 contiguous 64B-aligned DRAM page slices covering [g_start, g_start + chunk)
        uint32_t read_floats = (local_n + 15u) & ~15u;
        uint32_t off = g_start;
        uint32_t dst = scores_l1;
        uint32_t rem_f = read_floats;
        while (rem_f > 0u) {
            uint32_t page_in_row = off >> 10; // / 1024
            uint32_t in_page = off & 1023u;
            uint32_t take = 1024u - in_page;
            if (take > rem_f) take = rem_f;
            noc_async_read(scores_acc.get_noc_addr(row_id * pages_per_row + page_in_row, in_page * 4u), dst, take * 4u);
            off += take;
            dst += take * 4u;
            rem_f -= take;
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < local_n; ++i) {
            keys[i] = fp32_to_ordered(keys[i]);
        }
    }

    uint32_t* h0 = reinterpret_cast<uint32_t*>(hist_base);
    volatile uint32_t* bcast_v = reinterpret_cast<volatile uint32_t*>(bcast_l1);
    uint32_t prefix = 0u;
    uint32_t rem = 512u;
    uint32_t bcast_round = 0u;
    uint32_t gather_target = 0u;
    uint32_t active_n = 0u;

    for (int shift = 24; shift >= 0; shift -= 8) {
        bcast_round++;
        uint32_t b_lo = (shift == 24) ? 128u : 0u;
        for (uint32_t b = b_lo; b < 256u; ++b) h0[b] = 0u;

        if (shift == 24) {
            for (uint32_t i = 0; i < local_n; ++i) {
                h0[(keys[i] >> 24) & 0xFFu]++;
            }
        } else {
            for (uint32_t i = 0; i < active_n; ++i) {
                h0[(active[i] >> shift) & 0xFFu]++;
            }
        }

        if (!is_sub) {
            uint32_t dst_slot = (sub_id == 0u) ? (7u + slot_in_sub) : slot_in_sub;
            uint32_t byte_off = (shift == 24) ? 512u : 0u;
            uint32_t byte_len = (shift == 24) ? 512u : 1024u;
            uint64_t dst = get_noc_addr(parent_x, parent_y, hist_base + dst_slot * 1024u + byte_off);
            noc_async_write(hist_base + byte_off, dst, byte_len);
            noc_async_write_barrier();
            noc_semaphore_inc(parent_sem_addr, 1u);
            noc_semaphore_wait(sem_bcast, bcast_round);
            prefix = bcast_v[0];
        } else if (wid != 0u) {
            gather_target += 3u;
            noc_semaphore_wait(sem_gather, gather_target);
            for (uint32_t c = 1u; c < 4u; ++c) {
                const uint32_t* hc = reinterpret_cast<const uint32_t*>(hist_base + c * 1024u);
                for (uint32_t b = b_lo; b < 256u; ++b) h0[b] += hc[b];
            }
            uint32_t byte_off = (shift == 24) ? 512u : 0u;
            uint32_t byte_len = (shift == 24) ? 512u : 1024u;
            uint64_t dst = get_noc_addr(coord_x, coord_y, hist_base + sub_id * 1024u + byte_off);
            noc_async_write(hist_base + byte_off, dst, byte_len);
            noc_async_write_barrier();
            noc_semaphore_inc(coord_sem_addr, 1u);
            noc_semaphore_wait(sem_bcast, bcast_round);
            prefix = bcast_v[0];
            for (uint32_t c = 1u; c < 4u; ++c) {
                uint32_t cx = child_xy[c] & 0xFFFFu, cy = child_xy[c] >> 16;
                noc_async_write(bcast_l1, get_noc_addr(cx, cy, bcast_l1), 32u);
            }
            noc_async_write_barrier();
            for (uint32_t c = 1u; c < 4u; ++c) {
                uint32_t cx = child_xy[c] & 0xFFFFu, cy = child_xy[c] >> 16;
                noc_semaphore_inc(get_noc_addr(cx, cy, sem_bcast_l1), 1u);
            }
        } else {
            gather_target += 10u;
            noc_semaphore_wait(sem_gather, gather_target);
            for (uint32_t s = 1u; s < 11u; ++s) {
                const uint32_t* hs = reinterpret_cast<const uint32_t*>(hist_base + s * 1024u);
                for (uint32_t b = b_lo; b < 256u; ++b) h0[b] += hs[b];
            }
            uint32_t done_early = 0u;
            for (int b = 255; b >= static_cast<int>(b_lo); --b) {
                if (h0[b] >= rem) {
                    prefix |= (static_cast<uint32_t>(b) << shift);
                    if (h0[b] == rem) done_early = 1u;
                    break;
                }
                rem -= h0[b];
            }
            bcast_v[0] = prefix;
            bcast_v[1] = done_early;
            for (uint32_t s = 1u; s < 8u; ++s) {
                uint32_t sx = sub_xy[s] & 0xFFFFu, sy = sub_xy[s] >> 16;
                noc_async_write(bcast_l1, get_noc_addr(sx, sy, bcast_l1), 32u);
            }
            for (uint32_t c = 1u; c < 4u; ++c) {
                uint32_t cx = child_xy[c] & 0xFFFFu, cy = child_xy[c] >> 16;
                noc_async_write(bcast_l1, get_noc_addr(cx, cy, bcast_l1), 32u);
            }
            noc_async_write_barrier();
            for (uint32_t s = 1u; s < 8u; ++s) {
                uint32_t sx = sub_xy[s] & 0xFFFFu, sy = sub_xy[s] >> 16;
                noc_semaphore_inc(get_noc_addr(sx, sy, sem_bcast_l1), 1u);
            }
            for (uint32_t c = 1u; c < 4u; ++c) {
                uint32_t cx = child_xy[c] & 0xFFFFu, cy = child_xy[c] >> 16;
                noc_semaphore_inc(get_noc_addr(cx, cy, sem_bcast_l1), 1u);
            }
        }
        if (bcast_v[1]) break;

        // Compact active keys matching updated prefix for next pass!
        if (shift > 0) {
            uint32_t next_mask = ~0u << shift;
            if (shift == 24) {
                uint32_t n_act = 0u;
                for (uint32_t i = 0; i < local_n; ++i) {
                    uint32_t k = keys[i];
                    if ((k & next_mask) == prefix) active[n_act++] = k;
                }
                active_n = n_act;
            } else {
                uint32_t n_act = 0u;
                for (uint32_t i = 0; i < active_n; ++i) {
                    uint32_t k = active[i];
                    if ((k & next_mask) == prefix) active[n_act++] = k;
                }
                active_n = n_act;
            }
        }
    }

    // Pass 5: count (n_gt, n_eq) -> direct to coord
    uint32_t thresh = prefix;
    uint32_t my_gt = 0u, my_eq = 0u;
    for (uint32_t i = 0; i < local_n; ++i) {
        uint32_t k = keys[i];
        if (k > thresh) my_gt++;
        else if (k == thresh) my_eq++;
    }
    uint32_t* my_cnt = reinterpret_cast<uint32_t*>(counts_all_l1 + wid * 8u);
    my_cnt[0] = my_gt;
    my_cnt[1] = my_eq;
    bcast_round++;

    if (wid != 0u) {
        uint64_t dst_cnt = get_noc_addr(coord_x, coord_y, counts_all_l1 + wid * 8u);
        noc_async_write(counts_all_l1 + wid * 8u, dst_cnt, 8u);
        noc_async_write_barrier();
        noc_semaphore_inc(coord_sem_addr, 1u);
        noc_semaphore_wait(sem_bcast, bcast_round);
        if (is_sub) {
            for (uint32_t c = 1u; c < 4u; ++c) {
                uint32_t cx = child_xy[c] & 0xFFFFu, cy = child_xy[c] >> 16;
                noc_async_write(bcast_l1, get_noc_addr(cx, cy, bcast_l1), NUM_WORKERS * 8u);
            }
            noc_async_write_barrier();
            for (uint32_t c = 1u; c < 4u; ++c) {
                uint32_t cx = child_xy[c] & 0xFFFFu, cy = child_xy[c] >> 16;
                noc_semaphore_inc(get_noc_addr(cx, cy, sem_bcast_l1), 1u);
            }
        }
    } else {
        gather_target += (NUM_WORKERS - 1u);
        noc_semaphore_wait(sem_gather, gather_target);
        const uint32_t* cnts = reinterpret_cast<const uint32_t*>(counts_all_l1);
        uint32_t total_gt = 0u;
        for (uint32_t w = 0; w < NUM_WORKERS; ++w) total_gt += cnts[w * 2u];
        uint32_t ties_left = 512u - total_gt;
        uint32_t off = 0u;
        for (uint32_t w = 0; w < NUM_WORKERS; ++w) {
            uint32_t gt_w = cnts[w * 2u];
            uint32_t eq_w = cnts[w * 2u + 1u];
            uint32_t take_eq = (eq_w < ties_left) ? eq_w : ties_left;
            ties_left -= take_eq;
            bcast_v[w * 2u] = off;
            bcast_v[w * 2u + 1u] = take_eq;
            off += gt_w + take_eq;
        }
        for (uint32_t s = 1u; s < 8u; ++s) {
            uint32_t sx = sub_xy[s] & 0xFFFFu, sy = sub_xy[s] >> 16;
            noc_async_write(bcast_l1, get_noc_addr(sx, sy, bcast_l1), NUM_WORKERS * 8u);
        }
        for (uint32_t c = 1u; c < 4u; ++c) {
            uint32_t cx = child_xy[c] & 0xFFFFu, cy = child_xy[c] >> 16;
            noc_async_write(bcast_l1, get_noc_addr(cx, cy, bcast_l1), NUM_WORKERS * 8u);
        }
        noc_async_write_barrier();
        for (uint32_t s = 1u; s < 8u; ++s) {
            uint32_t sx = sub_xy[s] & 0xFFFFu, sy = sub_xy[s] >> 16;
            noc_semaphore_inc(get_noc_addr(sx, sy, sem_bcast_l1), 1u);
        }
        for (uint32_t c = 1u; c < 4u; ++c) {
            uint32_t cx = child_xy[c] & 0xFFFFu, cy = child_xy[c] >> 16;
            noc_semaphore_inc(get_noc_addr(cx, cy, sem_bcast_l1), 1u);
        }
    }

    uint32_t my_off = bcast_v[wid * 2u];
    uint32_t my_ties = bcast_v[wid * 2u + 1u];
    uint32_t* local_out = reinterpret_cast<uint32_t*>(out_l1 + my_off * 4u);
    uint32_t emitted = 0u;
    for (uint32_t i = 0; i < local_n; ++i) {
        uint32_t k = keys[i];
        if (k > thresh) {
            local_out[emitted++] = g_start + i;
        } else if (k == thresh && my_ties > 0u) {
            local_out[emitted++] = g_start + i;
            my_ties--;
        }
    }

    if (wid != 0u) {
        if (emitted > 0u) {
            uint64_t dst_out = get_noc_addr(coord_x, coord_y, out_l1 + my_off * 4u);
            noc_async_write(out_l1 + my_off * 4u, dst_out, emitted * 4u);
            noc_async_write_barrier();
        }
        noc_semaphore_inc(coord_sem_addr, 1u);
    } else {
        gather_target += (NUM_WORKERS - 1u);
        noc_semaphore_wait(sem_gather, gather_target);
        noc_async_write_page(row_id, out_acc, out_l1);
        noc_async_write_barrier();
    }
}
