// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// 1-Op L1-Direct Dual-RISC Tree-Reduced No-Guess Parallel Radix Top-512 (NCRISC: worker wid = 2*core_idx + 1).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kK          = 512u;
constexpr uint32_t kEmitSlotB  = 4112u;
constexpr uint32_t kMaxLocalN  = 1024u;

static inline uint32_t fp32_to_ordered(uint32_t bits) {
    if (bits == 0x80000000u) bits = 0u;
    uint32_t mask = -int32_t(bits >> 31) | 0x80000000u;
    return bits ^ mask;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_scores     = get_compile_time_arg_val(0);
    constexpr uint32_t cb_work       = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ctrl       = get_compile_time_arg_val(2);
    constexpr uint32_t kMaxGroups    = get_compile_time_arg_val(3);
    constexpr uint32_t kFloatsPage   = get_compile_time_arg_val(4);
    constexpr uint32_t kNumCoresRow  = get_compile_time_arg_val(5);
    constexpr uint32_t kSemRootId    = get_compile_time_arg_val(6);
    constexpr uint32_t kSemNcGoId    = get_compile_time_arg_val(7);
    constexpr uint32_t kSemNcDoneId  = get_compile_time_arg_val(8);
    constexpr uint32_t kNumWorkers   = kNumCoresRow * 2u;
    constexpr uint32_t kPagesPerRow  = kMaxGroups / kFloatsPage;

    constexpr auto scores_args = TensorAccessorArgs<9>();

    const uint32_t scores_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_id      = get_arg_val<uint32_t>(1);
    const uint32_t core_idx    = get_arg_val<uint32_t>(2);
    const uint32_t root_x      = get_arg_val<uint32_t>(3);
    const uint32_t root_y      = get_arg_val<uint32_t>(4);
    const uint32_t wid         = core_idx * 2u + 1u;

    const auto scores_acc = TensorAccessor(scores_args, scores_addr);

    const uint32_t scores_l1     = get_write_ptr(cb_scores) + 4096u;
    const uint32_t emit_slots_l1 = get_write_ptr(cb_work);
    const uint32_t ctrl_l1       = get_write_ptr(cb_ctrl);
    const uint32_t bcast_l1      = ctrl_l1 + 128u;
    const uint32_t nc_hist_l1    = ctrl_l1 + 768u;
    const uint32_t nc_send_l1    = ctrl_l1 + 5392u;  // 1280 + 4112 = 5392 (16B aligned; ends at 9504 <= 12288)

    const uint32_t sem_root_l1    = get_semaphore(kSemRootId);
    const uint32_t sem_nc_go_l1   = get_semaphore(kSemNcGoId);
    const uint32_t sem_nc_done_l1 = get_semaphore(kSemNcDoneId);
    volatile tt_l1_ptr uint32_t* sem_nc_go   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_nc_go_l1);
    volatile tt_l1_ptr uint32_t* sem_nc_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_nc_done_l1);
    const uint64_t root_sem_addr = get_noc_addr(root_x, root_y, sem_root_l1);

    noc_semaphore_wait_min(sem_nc_go, 1u);
    const volatile tt_l1_ptr uint32_t* bcast = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(bcast_l1);
    const uint32_t n_groups = bcast[4];
    if (n_groups <= kK) return;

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
    uint32_t done_pass = 0u;
    uint32_t shift_done = 0u;
    uint32_t nc_phase = 1u;

    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - pass * 8u;
        uint16_t* nh = reinterpret_cast<uint16_t*>(nc_hist_l1);
        uint32_t* nh32 = reinterpret_cast<uint32_t*>(nc_hist_l1);
        for (uint32_t i = 0; i < 128u; ++i) nh32[i] = 0u;
        if (pass == 0u) {
            for (uint32_t i = 0; i < local_n; ++i) nh[keys[i] >> 24]++;
        } else {
            const uint32_t pshift = shift + 8u;
            for (uint32_t i = 0; i < local_n; ++i) {
                const uint32_t o = keys[i];
                if ((o >> pshift) == prefix) nh[(o >> shift) & 0xFFu]++;
            }
        }
        *sem_nc_done = pass + 1u;

        nc_phase++;
        noc_semaphore_wait_min(sem_nc_go, nc_phase);
        prefix     = bcast[0];
        done_pass  = bcast[2];
        shift_done = bcast[3];
        if (done_pass != 0u) break;
    }

    uint32_t take_eq = kK;
    if (done_pass == 0u) {
        uint32_t n_gt = 0u, n_eq = 0u;
        for (uint32_t i = 0; i < local_n; ++i) {
            if (keys[i] > prefix) n_gt++;
            else if (keys[i] == prefix) n_eq++;
        }
        uint32_t* sb = reinterpret_cast<uint32_t*>(nc_send_l1);
        sb[0] = n_gt; sb[1] = n_eq; sb[2] = 0u; sb[3] = 0u;
        noc_async_write(nc_send_l1, get_noc_addr(root_x, root_y, emit_slots_l1 + wid * kEmitSlotB), 16u);
        noc_async_write_barrier();
        noc_semaphore_inc(root_sem_addr, 1u);

        nc_phase++;
        noc_semaphore_wait_min(sem_nc_go, nc_phase);
        take_eq = bcast[9];
    }

    uint32_t* sb = reinterpret_cast<uint32_t*>(nc_send_l1);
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
    const uint32_t words = cnt_gt + cnt_eq * 2u;
    const uint32_t wr_b = 16u + ((words * 4u + 15u) & ~15u);
    noc_async_write(nc_send_l1, get_noc_addr(root_x, root_y, emit_slots_l1 + wid * kEmitSlotB), wr_b);
    noc_async_write_barrier();
    noc_semaphore_inc(root_sem_addr, 1u);
}
