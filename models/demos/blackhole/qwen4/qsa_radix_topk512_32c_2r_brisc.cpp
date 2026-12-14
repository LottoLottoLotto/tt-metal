// 32-core x 2-RISC (64 threads/row) 1-Level Flat Packed-uint16 Deterministic Radix Top-512 Select — BRISC
// BRISC handles [0, half) + all inter-core NoC; NCRISC handles [half, local_n) in parallel on the same core!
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
    constexpr uint32_t cb_scores = get_compile_time_arg_val(0); // 8192 B: keys[1024] + active[1024]
    constexpr uint32_t cb_work = get_compile_time_arg_val(1);   // 24576 B
    constexpr uint32_t max_groups = get_compile_time_arg_val(2);
    constexpr uint32_t floats_per_page = get_compile_time_arg_val(3);
    constexpr uint32_t sem_gather_id = get_compile_time_arg_val(4);
    constexpr uint32_t sem_bcast_id = get_compile_time_arg_val(5);
    constexpr uint32_t sem_b2n_id = get_compile_time_arg_val(6);
    constexpr uint32_t sem_n2b_id = get_compile_time_arg_val(7);
    constexpr uint32_t pages_per_row = max_groups / floats_per_page;

    constexpr auto scores_args = TensorAccessorArgs<8>();
    constexpr auto out_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const uint32_t scores_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t pos_addr = get_arg_val<uint32_t>(2);
    const uint32_t row_id = get_arg_val<uint32_t>(3);
    const uint32_t wid = get_arg_val<uint32_t>(4);
    const uint32_t coord_x = get_arg_val<uint32_t>(5);
    const uint32_t coord_y = get_arg_val<uint32_t>(6);

    uint32_t worker_xy[NUM_WORKERS];
    if (wid == 0u) {
        for (uint32_t w = 1u; w < NUM_WORKERS; ++w) {
            worker_xy[w] = get_arg_val<uint32_t>(6u + w);
        }
    }

    const auto scores_acc = TensorAccessor(scores_args, scores_addr);
    const auto out_acc = TensorAccessor(out_args, out_addr);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr);

    constexpr uint32_t max_chunk = max_groups / 32u;
    uint32_t scores_l1 = get_write_ptr(cb_scores);
    uint32_t active_l1 = scores_l1 + max_chunk * 4u;
    uint32_t work_l1 = get_write_ptr(cb_work);
    // cb_work layout (24576 B):
    //   [0 .. 16383]    : hist_slots[32][256 uint16_t] (512 B each = 16384 B)
    //   [16384 .. 16895]: ncrisc_hist[256 uint16_t] (512 B)
    //   [16896 .. 17151]: counts_all[32][2 uint32_t] (256 B)
    //   [17152 .. 17407]: bcast_buf[64 uint32_t] (256 B)
    //   [17408 .. 19455]: out_ids[512 uint32_t] (2048 B)
    //   [19456 .. 19711]: cur_pos[M] (256 B)
    //   [19712 .. 19839]: sync[32] (128 B)
    uint32_t hist_base = work_l1;
    uint32_t nc_hist_l1 = work_l1 + 16384u;
    uint32_t counts_all_l1 = work_l1 + 16896u;
    uint32_t bcast_l1 = work_l1 + 17152u;
    uint32_t out_l1 = work_l1 + 17408u;
    uint32_t pos_l1 = work_l1 + 19456u;
    volatile uint32_t* sync = reinterpret_cast<volatile uint32_t*>(work_l1 + 19712u);

    uint32_t sem_gather_l1 = get_semaphore(sem_gather_id);
    uint32_t sem_bcast_l1 = get_semaphore(sem_bcast_id);
    volatile tt_l1_ptr uint32_t* sem_gather = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_gather_l1);
    volatile tt_l1_ptr uint32_t* sem_bcast = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_l1);
    volatile tt_l1_ptr uint32_t* sem_b2n = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_b2n_id));
    volatile tt_l1_ptr uint32_t* sem_n2b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_n2b_id));
    uint64_t coord_sem_addr = get_noc_addr(coord_x, coord_y, sem_gather_l1);

    sync[7] = 0u;
    noc_async_read_page(0, pos_acc, pos_l1);
    noc_async_read_barrier();
    int32_t cur_pos = reinterpret_cast<const volatile int32_t*>(pos_l1)[row_id];
    uint32_t n_groups = (cur_pos >= 0) ? (static_cast<uint32_t>(cur_pos + 1) >> 2) : 0u;
    if (n_groups > max_groups) n_groups = max_groups;

    if (n_groups <= 512u) {
        *sem_b2n = 99u;
        while (*sem_n2b != 99u) {}
        *sem_b2n = 0u;
        *sem_n2b = 0u;
        if (wid == 0u) {
            uint32_t* out_ids = reinterpret_cast<uint32_t*>(out_l1);
            for (uint32_t i = 0; i < 512u; ++i) out_ids[i] = (i < n_groups) ? i : 0u;
            noc_async_write_page(row_id, out_acc, out_l1);
            noc_async_write_barrier();
        }
        return;
    }

    // Dynamic 64B-aligned (16-float) sharding across 32 workers
    uint32_t chunk = (n_groups + 31u) >> 5;
    chunk = (chunk + 15u) & ~15u;
    if (chunk > max_chunk) chunk = max_chunk;

    uint32_t g_start = wid * chunk;
    uint32_t g_end = g_start + chunk;
    if (g_end > n_groups) g_end = n_groups;
    uint32_t local_n = (g_start < n_groups) ? (g_end - g_start) : 0u;
    uint32_t half = local_n >> 1;

    uint32_t* keys = reinterpret_cast<uint32_t*>(scores_l1);
    uint32_t* active = reinterpret_cast<uint32_t*>(active_l1);
    if (local_n > 0u) {
        uint32_t read_floats = (local_n + 15u) & ~15u;
        uint32_t off = g_start;
        uint32_t dst = scores_l1;
        uint32_t rem_f = read_floats;
        while (rem_f > 0u) {
            uint32_t page_in_row = off >> 10;
            uint32_t in_page = off & 1023u;
            uint32_t take = 1024u - in_page;
            if (take > rem_f) take = rem_f;
            noc_async_read(scores_acc.get_noc_addr(row_id * pages_per_row + page_in_row, in_page * 4u), dst, take * 4u);
            off += take;
            dst += take * 4u;
            rem_f -= take;
        }
        noc_async_read_barrier();
    }

    // Hand [half, local_n) to NCRISC for merged convert + Pass 1 hist!
    sync[2] = g_start;
    sync[3] = half;
    sync[4] = local_n;
    *sem_b2n = 1u;

    uint16_t* h0 = reinterpret_cast<uint16_t*>(hist_base);
    uint32_t* h0_32 = reinterpret_cast<uint32_t*>(hist_base);
    const uint32_t* hnc_32 = reinterpret_cast<const uint32_t*>(nc_hist_l1);
    volatile uint32_t* bcast_v = reinterpret_cast<volatile uint32_t*>(bcast_l1);
    uint32_t prefix = 0u;
    uint32_t rem = 512u;
    uint32_t bcast_round = 0u;
    uint32_t gather_target = 0u;
    uint32_t active_n = 0u;
    uint32_t sync_step = 1u;

    for (int shift = 24; shift >= 0; shift -= 8) {
        bcast_round++;
        uint32_t w_lo = (shift == 24) ? 64u : 0u;
        for (uint32_t w = w_lo; w < 128u; ++w) h0_32[w] = 0u;

        if (shift == 24) {
            // Merged convert + Pass 1 hist for [0, half)
            for (uint32_t i = 0; i < half; ++i) {
                uint32_t k = fp32_to_ordered(keys[i]);
                keys[i] = k;
                h0[(k >> 24) & 0xFFu]++;
            }
            while (*sem_n2b < sync_step) {}
            for (uint32_t w = 64u; w < 128u; ++w) h0_32[w] += hnc_32[w];
        } else {
            // Passes 2-4: trigger NCRISC on its compacted active set while BRISC does its own
            sync_step++;
            sync[5] = static_cast<uint32_t>(shift);
            sync[6] = prefix;
            sync[7] = 0u;
            *sem_b2n = sync_step;
            if (shift == 16) {
                uint32_t n_act = 0u;
                for (uint32_t i = 0; i < half; ++i) {
                    uint32_t k = keys[i];
                    if ((k & 0xFF000000u) == prefix) {
                        active[n_act++] = k;
                        h0[(k >> 16) & 0xFFu]++;
                    }
                }
                active_n = n_act;
            } else {
                uint32_t pmask = ~0u << (shift + 8);
                uint32_t n_act = 0u;
                for (uint32_t i = 0; i < active_n; ++i) {
                    uint32_t k = active[i];
                    if ((k & pmask) == prefix) {
                        active[n_act++] = k;
                        h0[(k >> shift) & 0xFFu]++;
                    }
                }
                active_n = n_act;
            }
            while (*sem_n2b < sync_step) {}
            for (uint32_t w = 0u; w < 128u; ++w) h0_32[w] += hnc_32[w];
        }

        if (wid != 0u) {
            uint32_t byte_off = (shift == 24) ? 256u : 0u;
            uint32_t byte_len = (shift == 24) ? 256u : 512u;
            uint64_t dst = get_noc_addr(coord_x, coord_y, hist_base + wid * 512u + byte_off);
            noc_async_write(hist_base + byte_off, dst, byte_len);
            noc_async_write_barrier();
            noc_semaphore_inc(coord_sem_addr, 1u);
            noc_semaphore_wait(sem_bcast, bcast_round);
            prefix = bcast_v[0];
        } else {
            gather_target += (NUM_WORKERS - 1u);
            noc_semaphore_wait(sem_gather, gather_target);
            // uint32_t coordinator reduction (prevents uint16_t overflow above 65,535 groups!)
            uint32_t g_hist[256];
            int b_lo = (shift == 24) ? 128 : 0;
            for (int b = b_lo; b < 256; ++b) g_hist[b] = static_cast<uint32_t>(h0[b]);
            for (uint32_t s = 1u; s < NUM_WORKERS; ++s) {
                const uint16_t* hs = reinterpret_cast<const uint16_t*>(hist_base + s * 512u);
                for (int b = b_lo; b < 256; ++b) g_hist[b] += static_cast<uint32_t>(hs[b]);
            }
            uint32_t done_early = 0u;
            for (int b = 255; b >= b_lo; --b) {
                uint32_t cnt = g_hist[b];
                if (cnt >= rem) {
                    prefix |= (static_cast<uint32_t>(b) << shift);
                    if (cnt == rem) done_early = 1u;
                    break;
                }
                rem -= cnt;
            }
            bcast_v[0] = prefix;
            bcast_v[1] = done_early;
            for (uint32_t w = 1u; w < NUM_WORKERS; ++w) {
                uint32_t wx = worker_xy[w] & 0xFFFFu, wy = worker_xy[w] >> 16;
                noc_async_write(bcast_l1, get_noc_addr(wx, wy, bcast_l1), 32u);
            }
            noc_async_write_barrier();
            for (uint32_t w = 1u; w < NUM_WORKERS; ++w) {
                uint32_t wx = worker_xy[w] & 0xFFFFu, wy = worker_xy[w] >> 16;
                noc_semaphore_inc(get_noc_addr(wx, wy, sem_bcast_l1), 1u);
            }
        }
        if (bcast_v[1]) break;
    }

    // Pass 5: count (n_gt, n_eq) in parallel with NCRISC
    uint32_t thresh = prefix;
    sync_step++;
    sync[6] = thresh;
    sync[7] = 10u; // op = count
    *sem_b2n = sync_step;

    uint32_t my_gt = 0u, my_eq = 0u;
    for (uint32_t i = 0; i < half; ++i) {
        uint32_t k = keys[i];
        if (k > thresh) my_gt++;
        else if (k == thresh) my_eq++;
    }
    while (*sem_n2b < sync_step) {}
    uint32_t nc_gt = sync[8];
    uint32_t nc_eq = sync[9];

    uint32_t* my_cnt = reinterpret_cast<uint32_t*>(counts_all_l1 + wid * 8u);
    my_cnt[0] = my_gt + nc_gt;
    my_cnt[1] = my_eq + nc_eq;
    bcast_round++;

    if (wid != 0u) {
        uint64_t dst_cnt = get_noc_addr(coord_x, coord_y, counts_all_l1 + wid * 8u);
        noc_async_write(counts_all_l1 + wid * 8u, dst_cnt, 8u);
        noc_async_write_barrier();
        noc_semaphore_inc(coord_sem_addr, 1u);
        noc_semaphore_wait(sem_bcast, bcast_round);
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
        for (uint32_t w = 1u; w < NUM_WORKERS; ++w) {
            uint32_t wx = worker_xy[w] & 0xFFFFu, wy = worker_xy[w] >> 16;
            noc_async_write(bcast_l1, get_noc_addr(wx, wy, bcast_l1), NUM_WORKERS * 8u);
        }
        noc_async_write_barrier();
        for (uint32_t w = 1u; w < NUM_WORKERS; ++w) {
            uint32_t wx = worker_xy[w] & 0xFFFFu, wy = worker_xy[w] >> 16;
            noc_semaphore_inc(get_noc_addr(wx, wy, sem_bcast_l1), 1u);
        }
    }

    // Pass 6: emit ascending IDs in parallel with NCRISC!
    uint32_t my_off = bcast_v[wid * 2u];
    uint32_t my_ties = bcast_v[wid * 2u + 1u];
    uint32_t brisc_ties = (my_eq < my_ties) ? my_eq : my_ties;
    uint32_t nc_ties = my_ties - brisc_ties;
    uint32_t nc_off = my_off + my_gt + brisc_ties;

    sync_step++;
    sync[7] = 20u; // op = emit
    sync[8] = nc_off;
    sync[9] = nc_ties;
    *sem_b2n = sync_step;

    uint32_t* local_out = reinterpret_cast<uint32_t*>(out_l1 + my_off * 4u);
    uint32_t emitted = 0u;
    uint32_t rem_t = brisc_ties;
    for (uint32_t i = 0; i < half; ++i) {
        uint32_t k = keys[i];
        if (k > thresh) {
            local_out[emitted++] = g_start + i;
        } else if (k == thresh && rem_t > 0u) {
            local_out[emitted++] = g_start + i;
            rem_t--;
        }
    }
    while (*sem_n2b < sync_step) {}
    uint32_t total_emitted = emitted + sync[10];
    *sem_b2n = 99u;
    while (*sem_n2b != 99u) {}
    *sem_b2n = 0u;
    *sem_n2b = 0u;

    if (wid != 0u) {
        if (total_emitted > 0u) {
            uint64_t dst_out = get_noc_addr(coord_x, coord_y, out_l1 + my_off * 4u);
            noc_async_write(out_l1 + my_off * 4u, dst_out, total_emitted * 4u);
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
