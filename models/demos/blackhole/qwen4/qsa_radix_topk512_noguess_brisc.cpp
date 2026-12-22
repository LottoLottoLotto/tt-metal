// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// 1-Op L1-Direct Dual-RISC Tree-Reduced No-Guess Parallel Radix Top-512 (BRISC).
//
// Zero speculation, zero cross-step metadata, zero text dependence, 100% bit-exact:
//   - C cores/row x 2 RISCs = W = 2*C workers/row (C=32 -> W=64 for M<=3; C=24 -> W=48 for M=4).
//   - Every worker reads its contiguous slice of scores_dram[row] ONCE into L1 (<= 4 KB).
//   - 2-level packed-uint32 tree reduction (in-core BR+NC -> 4-core group leader -> root core 0).
//   - Early-exit:
//       * done_pass == 1: boundary bin_c == rem (exact at current byte) -> single-shot emit.
//       * done_pass == 2: after Pass 1 (16-bit), bin_c <= 256 (100% of real model steps!) ->
//         single-shot emit of gt_ids + <=256 boundary (gid, low16) pairs; root resolves exact
//         low16 in L1 (~1 us) and merges sorted lists into out_ids[0..511].
//       * done_pass == 0: >256 ties at 16-bit (adversarial) -> exact 4-pass + tie-quota emit.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kK          = 512u;
constexpr uint32_t kEmitSlotB  = 4112u;  // 16B header + up to 511 gt_ids + 256*2 eq_pairs = 1027 u32 (4112 % 16 == 0)
constexpr uint32_t kHistB      = 512u;   // 256 * uint16_t
constexpr uint32_t kMaxWorkers = 64u;
constexpr uint32_t kMaxLocalN  = 1024u;  // up to 65536 groups (262K tok) for C=32, 49152 groups (196K tok) for C=24

static inline uint32_t fp32_to_ordered(uint32_t bits) {
    if (bits == 0x80000000u) bits = 0u;
    uint32_t mask = -int32_t(bits >> 31) | 0x80000000u;
    return bits ^ mask;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_scores     = get_compile_time_arg_val(0); // 8192 B: BRISC [0..4095], NCRISC [4096..8191]
    constexpr uint32_t cb_work       = get_compile_time_arg_val(1); // 278528 B
    constexpr uint32_t cb_ctrl       = get_compile_time_arg_val(2); // 12288 B
    constexpr uint32_t kMaxGroups    = get_compile_time_arg_val(3);
    constexpr uint32_t kFloatsPage   = get_compile_time_arg_val(4); // 1024
    constexpr uint32_t kNumCoresRow  = get_compile_time_arg_val(5); // 32 or 24 (multiple of 4)
    constexpr uint32_t kSemGrpId     = get_compile_time_arg_val(6);
    constexpr uint32_t kSemRootId    = get_compile_time_arg_val(7);
    constexpr uint32_t kSemBcastId   = get_compile_time_arg_val(8);
    constexpr uint32_t kSemNcGoId    = get_compile_time_arg_val(9);
    constexpr uint32_t kSemNcDoneId  = get_compile_time_arg_val(10);
    constexpr uint32_t kNumWorkers   = kNumCoresRow * 2u;
    constexpr uint32_t kNumGroups    = kNumCoresRow / 4u;
    constexpr uint32_t kPagesPerRow  = kMaxGroups / kFloatsPage;

    constexpr auto scores_args = TensorAccessorArgs<11>();
    constexpr auto out_args    = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr auto pos_args    = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const uint32_t scores_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr    = get_arg_val<uint32_t>(1);
    const uint32_t pos_addr    = get_arg_val<uint32_t>(2);
    const uint32_t row_id      = get_arg_val<uint32_t>(3);
    const uint32_t core_idx    = get_arg_val<uint32_t>(4);
    const uint32_t root_x      = get_arg_val<uint32_t>(5);
    const uint32_t root_y      = get_arg_val<uint32_t>(6);
    const uint32_t lead_x      = get_arg_val<uint32_t>(7);
    const uint32_t lead_y      = get_arg_val<uint32_t>(8);
    const uint32_t wid         = core_idx * 2u;
    const uint32_t grp_id      = core_idx >> 2;
    const uint32_t in_grp      = core_idx & 3u;

    uint32_t core_xy[32];
    if (core_idx == 0u) {
        for (uint32_t c = 1u; c < kNumCoresRow; ++c) {
            core_xy[c] = get_arg_val<uint32_t>(8u + c);
        }
    }

    const auto scores_acc = TensorAccessor(scores_args, scores_addr);
    const auto out_acc    = TensorAccessor(out_args, out_addr);
    const auto pos_acc    = TensorAccessor(pos_args, pos_addr);

    const uint32_t scores_l1 = get_write_ptr(cb_scores);
    const uint32_t work_l1   = get_write_ptr(cb_work);
    const uint32_t ctrl_l1   = get_write_ptr(cb_ctrl);

    // cb_work layout (276,480 B <= 278,528 B):
    const uint32_t emit_slots_l1 = work_l1;                                    // 64 * 4112 = 263,168 B
    const uint32_t grp_hists_l1  = emit_slots_l1 + kMaxWorkers * kEmitSlotB;   // 4 * 512   =   2,048 B
    const uint32_t root_hists_l1 = grp_hists_l1 + 4u * kHistB;                 // 8 * 512   =   4,096 B
    const uint32_t out_l1        = root_hists_l1 + 8u * kHistB;                // 2,048 B
    const uint32_t ghist_l1      = out_l1 + 2048u;                             // 1,024 B
    const uint32_t quotas_l1     = ghist_l1 + 1024u;                           // 64 * 16   =   1,024 B
    const uint32_t eq_buf_l1     = quotas_l1 + 1024u;                          // 256 * 8   =   2,048 B
    const uint32_t chosen_eq_l1  = eq_buf_l1 + 2048u;                          // 256 * 4   =   1,024 B

    // cb_ctrl layout (9,504 B <= 12,288 B):
    const uint32_t pos_l1     = ctrl_l1;          // 128 B
    const uint32_t bcast_l1   = ctrl_l1 + 128u;   // 128 B
    const uint32_t br_hist_l1 = ctrl_l1 + 256u;   // 512 B
    const uint32_t nc_hist_l1 = ctrl_l1 + 768u;   // 512 B
    const uint32_t br_send_l1 = ctrl_l1 + 1280u;  // 4112 B

    const uint32_t sem_grp_l1     = get_semaphore(kSemGrpId);
    const uint32_t sem_root_l1    = get_semaphore(kSemRootId);
    const uint32_t sem_bcast_l1   = get_semaphore(kSemBcastId);
    const uint32_t sem_nc_go_l1   = get_semaphore(kSemNcGoId);
    const uint32_t sem_nc_done_l1 = get_semaphore(kSemNcDoneId);
    volatile tt_l1_ptr uint32_t* sem_grp     = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_grp_l1);
    volatile tt_l1_ptr uint32_t* sem_root    = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_root_l1);
    volatile tt_l1_ptr uint32_t* sem_bcast   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_l1);
    volatile tt_l1_ptr uint32_t* sem_nc_go   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_nc_go_l1);
    volatile tt_l1_ptr uint32_t* sem_nc_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_nc_done_l1);

    const uint64_t root_sem_addr = get_noc_addr(root_x, root_y, sem_root_l1);
    const uint64_t lead_sem_addr = get_noc_addr(lead_x, lead_y, sem_grp_l1);

    noc_async_read_page(0, pos_acc, pos_l1);
    noc_async_read_barrier();
    const int32_t cur_pos = reinterpret_cast<const volatile int32_t*>(pos_l1)[row_id];
    uint32_t n_groups = (cur_pos >= 0) ? (static_cast<uint32_t>(cur_pos + 1) >> 2) : 0u;
    if (n_groups > kMaxGroups) n_groups = kMaxGroups;

    volatile tt_l1_ptr uint32_t* bcast = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bcast_l1);
    bcast[0] = 0u; bcast[1] = kK; bcast[2] = 0u; bcast[3] = 24u; bcast[4] = n_groups;
    *sem_nc_go = 1u;

    if (n_groups <= kK) {
        if (core_idx == 0u) {
            uint32_t* out_ids = reinterpret_cast<uint32_t*>(out_l1);
            for (uint32_t i = 0; i < kK; ++i) out_ids[i] = (i < n_groups) ? i : 0u;
            noc_async_write_page(row_id, out_acc, out_l1);
            noc_async_write_barrier();
        }
        return;
    }

    uint32_t chunk = (n_groups + kNumWorkers - 1u) / kNumWorkers;
    chunk = (chunk + 15u) & ~15u;
    if (chunk > kMaxLocalN) chunk = kMaxLocalN;
    const uint32_t g_start = wid * chunk;
    uint32_t g_end = g_start + chunk;
    if (g_end > n_groups) g_end = n_groups;
    const uint32_t local_n = (g_start < n_groups) ? (g_end - g_start) : 0u;

    uint32_t* keys = reinterpret_cast<uint32_t*>(scores_l1);
    if (local_n > 0u) {
        uint32_t off = g_start;
        uint32_t dst = scores_l1;
        uint32_t rem_r = (local_n + 15u) & ~15u;
        while (rem_r > 0u) {
            const uint32_t page_in_row = off >> 10;
            const uint32_t in_page = off & 1023u;
            uint32_t take = 1024u - in_page;
            if (take > rem_r) take = rem_r;
            noc_async_read(scores_acc.get_noc_addr(row_id * kPagesPerRow + page_in_row, in_page * 4u), dst, take * 4u);
            off += take; dst += take * 4u; rem_r -= take;
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < local_n; ++i) keys[i] = fp32_to_ordered(keys[i]);
    }

    uint32_t prefix = 0u;
    uint32_t rem = kK;
    uint32_t done_pass = 0u;
    uint32_t shift_done = 0u;
    uint32_t nc_phase = 1u;

    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - pass * 8u;
        uint16_t* bh = reinterpret_cast<uint16_t*>(br_hist_l1);
        uint32_t* bh32 = reinterpret_cast<uint32_t*>(br_hist_l1);
        for (uint32_t i = 0; i < 128u; ++i) bh32[i] = 0u;
        if (pass == 0u) {
            for (uint32_t i = 0; i < local_n; ++i) bh[keys[i] >> 24]++;
        } else {
            const uint32_t pshift = shift + 8u;
            for (uint32_t i = 0; i < local_n; ++i) {
                const uint32_t o = keys[i];
                if ((o >> pshift) == prefix) bh[(o >> shift) & 0xFFu]++;
            }
        }

        noc_semaphore_wait_min(sem_nc_done, pass + 1u);
        const volatile tt_l1_ptr uint32_t* nh32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(nc_hist_l1);
        for (uint32_t i = 0; i < 128u; ++i) bh32[i] += nh32[i];

        if (in_grp != 0u) {
            noc_async_write(br_hist_l1, get_noc_addr(lead_x, lead_y, grp_hists_l1 + in_grp * kHistB), kHistB);
            noc_async_write_barrier();
            noc_semaphore_inc(lead_sem_addr, 1u);
        } else {
            noc_semaphore_wait(sem_grp, 3u);
            noc_semaphore_set(sem_grp, 0u);
            for (uint32_t m = 1u; m < 4u; ++m) {
                const volatile tt_l1_ptr uint32_t* mh32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(grp_hists_l1 + m * kHistB);
                for (uint32_t i = 0; i < 128u; ++i) bh32[i] += mh32[i];
            }
            if (grp_id != 0u) {
                noc_async_write(br_hist_l1, get_noc_addr(root_x, root_y, root_hists_l1 + grp_id * kHistB), kHistB);
                noc_async_write_barrier();
                noc_semaphore_inc(root_sem_addr, 1u);
            }
        }

        if (core_idx == 0u) {
            noc_semaphore_wait(sem_root, kNumGroups - 1u);
            noc_semaphore_set(sem_root, 0u);

            uint32_t* ghist = reinterpret_cast<uint32_t*>(ghist_l1);
            for (uint32_t i = 0; i < 256u; ++i) ghist[i] = bh[i];
            for (uint32_t g = 1u; g < kNumGroups; ++g) {
                const volatile tt_l1_ptr uint32_t* gh32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(root_hists_l1 + g * kHistB);
                for (uint32_t i = 0; i < 128u; ++i) {
                    const uint32_t packed = gh32[i];
                    ghist[i * 2u]      += (packed & 0xFFFFu);
                    ghist[i * 2u + 1u] += (packed >> 16);
                }
            }

            uint32_t tb = 0u, acc = 0u, bin_c = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = ghist[b];
                if (acc + c >= rem) { tb = static_cast<uint32_t>(b); rem = rem - acc; bin_c = c; break; }
                acc += c;
            }
            prefix = (prefix << 8) | tb;
            if (bin_c == rem) {
                done_pass = 1u;
            } else if (pass == 1u && bin_c <= 256u) {
                done_pass = 2u;
            } else {
                done_pass = 0u;
            }
            shift_done = shift;

            bcast[0] = prefix; bcast[1] = rem; bcast[2] = done_pass; bcast[3] = shift_done;
            for (uint32_t c = 1u; c < kNumCoresRow; ++c) {
                const uint32_t cx = core_xy[c] & 0xFFFFu;
                const uint32_t cy = core_xy[c] >> 16;
                noc_async_write(bcast_l1, get_noc_addr(cx, cy, bcast_l1), 16u);
            }
            noc_async_write_barrier();
            for (uint32_t c = 1u; c < kNumCoresRow; ++c) {
                const uint32_t cx = core_xy[c] & 0xFFFFu;
                const uint32_t cy = core_xy[c] >> 16;
                noc_semaphore_inc(get_noc_addr(cx, cy, sem_bcast_l1), 1u);
            }
            nc_phase++;
            *sem_nc_go = nc_phase;
        } else {
            noc_semaphore_wait(sem_bcast, 1u);
            noc_semaphore_set(sem_bcast, 0u);
            prefix     = bcast[0];
            rem        = bcast[1];
            done_pass  = bcast[2];
            shift_done = bcast[3];
            nc_phase++;
            *sem_nc_go = nc_phase;
        }

        if (done_pass != 0u) break;
    }

    uint32_t take_eq = kK;
    if (done_pass == 0u) {
        uint32_t n_gt = 0u, n_eq = 0u;
        for (uint32_t i = 0; i < local_n; ++i) {
            if (keys[i] > prefix) n_gt++;
            else if (keys[i] == prefix) n_eq++;
        }
        if (core_idx == 0u) {
            volatile tt_l1_ptr uint32_t* sl0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(emit_slots_l1);
            sl0[0] = n_gt; sl0[1] = n_eq;
            noc_semaphore_wait(sem_root, kNumWorkers - 1u);
            noc_semaphore_set(sem_root, 0u);

            uint32_t ties_left = rem;
            for (uint32_t w = 0; w < kNumWorkers; ++w) {
                const volatile tt_l1_ptr uint32_t* sl = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(emit_slots_l1 + w * kEmitSlotB);
                const uint32_t ne = sl[1];
                const uint32_t tq = (ne < ties_left) ? ne : ties_left;
                ties_left -= tq;
                uint32_t* q = reinterpret_cast<uint32_t*>(quotas_l1 + (w >> 1) * 16u);
                q[w & 1u] = tq;
            }
            for (uint32_t c = 1u; c < kNumCoresRow; ++c) {
                const uint32_t cx = core_xy[c] & 0xFFFFu;
                const uint32_t cy = core_xy[c] >> 16;
                noc_async_write(quotas_l1 + c * 16u, get_noc_addr(cx, cy, bcast_l1 + 32u), 16u);
            }
            noc_async_write_barrier();
            const uint32_t* q0 = reinterpret_cast<const uint32_t*>(quotas_l1);
            bcast[8] = q0[0]; bcast[9] = q0[1];
            for (uint32_t c = 1u; c < kNumCoresRow; ++c) {
                const uint32_t cx = core_xy[c] & 0xFFFFu;
                const uint32_t cy = core_xy[c] >> 16;
                noc_semaphore_inc(get_noc_addr(cx, cy, sem_bcast_l1), 1u);
            }
            nc_phase++;
            *sem_nc_go = nc_phase;
            take_eq = q0[0];
        } else {
            uint32_t* sb = reinterpret_cast<uint32_t*>(br_send_l1);
            sb[0] = n_gt; sb[1] = n_eq; sb[2] = 0u; sb[3] = 0u;
            noc_async_write(br_send_l1, get_noc_addr(root_x, root_y, emit_slots_l1 + wid * kEmitSlotB), 16u);
            noc_async_write_barrier();
            noc_semaphore_inc(root_sem_addr, 1u);

            noc_semaphore_wait(sem_bcast, 1u);
            noc_semaphore_set(sem_bcast, 0u);
            nc_phase++;
            *sem_nc_go = nc_phase;
            take_eq = bcast[8];
        }
    }

    // Collect this worker's exact IDs
    uint32_t* sb = reinterpret_cast<uint32_t*>(core_idx == 0u ? emit_slots_l1 : br_send_l1);
    uint32_t cnt_gt = 0u, cnt_eq = 0u;
    if (done_pass == 1u) {
        for (uint32_t i = 0; i < local_n; ++i) {
            if ((keys[i] >> shift_done) >= prefix) sb[4u + cnt_gt++] = g_start + i;
        }
    } else if (done_pass == 2u) {
        for (uint32_t i = 0; i < local_n; ++i) {
            if ((keys[i] >> 16) > prefix) sb[4u + cnt_gt++] = g_start + i;
        }
        uint32_t* eqp = sb + 4u + cnt_gt;
        for (uint32_t i = 0; i < local_n; ++i) {
            if ((keys[i] >> 16) == prefix) {
                eqp[cnt_eq * 2u]      = g_start + i;
                eqp[cnt_eq * 2u + 1u] = keys[i] & 0xFFFFu;
                cnt_eq++;
            }
        }
    } else {
        uint32_t tl = take_eq;
        for (uint32_t i = 0; i < local_n; ++i) {
            if (keys[i] > prefix) {
                sb[4u + cnt_gt++] = g_start + i;
            } else if (keys[i] == prefix && tl > 0u) {
                sb[4u + cnt_gt++] = g_start + i;
                tl--;
            }
        }
    }
    sb[0] = cnt_gt;
    sb[1] = cnt_eq;

    if (core_idx != 0u) {
        const uint32_t words = cnt_gt + cnt_eq * 2u;
        const uint32_t wr_b = 16u + ((words * 4u + 15u) & ~15u);
        noc_async_write(br_send_l1, get_noc_addr(root_x, root_y, emit_slots_l1 + wid * kEmitSlotB), wr_b);
        noc_async_write_barrier();
        noc_semaphore_inc(root_sem_addr, 1u);
        return;
    }

    noc_semaphore_wait(sem_root, kNumWorkers - 1u);
    noc_semaphore_set(sem_root, 0u);

    uint32_t* out_ids = reinterpret_cast<uint32_t*>(out_l1);
    if (done_pass != 2u) {
        uint32_t pos_w = 0u;
        for (uint32_t w = 0; w < kNumWorkers && pos_w < kK; ++w) {
            const volatile tt_l1_ptr uint32_t* sl = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(emit_slots_l1 + w * kEmitSlotB);
            const uint32_t nw = sl[0];
            for (uint32_t i = 0; i < nw && pos_w < kK; ++i) out_ids[pos_w++] = sl[4u + i];
        }
    } else {
        // Resolve <= 256 boundary (gid, low16) pairs in L1 and merge with sorted gt_ids
        uint32_t* eq_buf = reinterpret_cast<uint32_t*>(eq_buf_l1);
        uint32_t tot_eq = 0u;
        for (uint32_t w = 0; w < kNumWorkers; ++w) {
            const volatile tt_l1_ptr uint32_t* sl = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(emit_slots_l1 + w * kEmitSlotB);
            const uint32_t ng = sl[0], ne = sl[1];
            const volatile tt_l1_ptr uint32_t* eqp = sl + 4u + ng;
            for (uint32_t i = 0; i < ne; ++i) {
                eq_buf[tot_eq * 2u]      = eqp[i * 2u];
                eq_buf[tot_eq * 2u + 1u] = eqp[i * 2u + 1u];
                tot_eq++;
            }
        }
        // 2-byte radix on low16
        uint32_t* h = reinterpret_cast<uint32_t*>(ghist_l1);
        for (uint32_t i = 0; i < 256u; ++i) h[i] = 0u;
        for (uint32_t i = 0; i < tot_eq; ++i) h[eq_buf[i * 2u + 1u] >> 8]++;
        uint32_t b2 = 0u, acc = 0u, rem2 = rem, bc2 = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint32_t c = h[b];
            if (acc + c >= rem2) { b2 = static_cast<uint32_t>(b); rem2 = rem2 - acc; bc2 = c; break; }
            acc += c;
        }
        uint32_t tau16 = b2 << 8;
        uint32_t tie_rem = rem2;
        uint32_t shift16 = 8u;
        uint32_t p16 = b2;
        if (bc2 > rem2) {
            for (uint32_t i = 0; i < 256u; ++i) h[i] = 0u;
            for (uint32_t i = 0; i < tot_eq; ++i) {
                const uint32_t v = eq_buf[i * 2u + 1u];
                if ((v >> 8) == b2) h[v & 0xFFu]++;
            }
            uint32_t b3 = 0u; acc = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = h[b];
                if (acc + c >= rem2) { b3 = static_cast<uint32_t>(b); tie_rem = rem2 - acc; break; }
                acc += c;
            }
            p16 = tau16 | b3;
            shift16 = 0u;
        }
        uint32_t* chosen_eq = reinterpret_cast<uint32_t*>(chosen_eq_l1);
        uint32_t n_chosen = 0u;
        for (uint32_t i = 0; i < tot_eq && n_chosen < rem; ++i) {
            const uint32_t v = eq_buf[i * 2u + 1u] >> shift16;
            if (v > p16) {
                chosen_eq[n_chosen++] = eq_buf[i * 2u];
            } else if (v == p16 && tie_rem > 0u) {
                chosen_eq[n_chosen++] = eq_buf[i * 2u];
                tie_rem--;
            }
        }
        // Merge sorted gt_ids (across w=0..W-1) and sorted chosen_eq[0..n_chosen-1]
        uint32_t pos_w = 0u, eq_idx = 0u;
        for (uint32_t w = 0; w < kNumWorkers && pos_w < kK; ++w) {
            const volatile tt_l1_ptr uint32_t* sl = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(emit_slots_l1 + w * kEmitSlotB);
            const uint32_t ng = sl[0];
            for (uint32_t i = 0; i < ng && pos_w < kK; ++i) {
                const uint32_t gid = sl[4u + i];
                while (eq_idx < n_chosen && chosen_eq[eq_idx] < gid && pos_w < kK) {
                    out_ids[pos_w++] = chosen_eq[eq_idx++];
                }
                if (pos_w < kK) out_ids[pos_w++] = gid;
            }
        }
        while (eq_idx < n_chosen && pos_w < kK) out_ids[pos_w++] = chosen_eq[eq_idx++];
    }
    noc_async_write_page(row_id, out_acc, out_l1);
    noc_async_write_barrier();
}
