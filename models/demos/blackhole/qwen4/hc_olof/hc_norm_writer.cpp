// SPDX-FileCopyrightText: © 2026 Olof Johansson <olof@lixom.net>
// SPDX-License-Identifier: Apache-2.0
// Changed from olofj/tt-metal dcc2c0c43584: SDK names, for image 192022a02cbf; four "landed" flags, the signal to collector 0.
//
// Fused hyper-connection step, norm core, data movement (BRISC) (tt/fused/hc.py).
// 1. Fills the 1x32 row of ones (the in0 of the adding matmuls).
// 2. Waits until every worker wrote its sums of squares into cb_part (sem_q), hands tiles 0, 1 to compute.
// 3. Multicasts the 4 scalars into every core's cb_inv (same L1 address), 128 B with the "landed" flags
//    (hc_place.hpp) the workers wait for. When every core has acknowledged it, raises collector 0's sem_p: its
//    multicast must not be in flight together with this one.
// 4. has_inj: waits for the inject partials (sem_p), hands tiles 2, 3 to compute; writes the 4 stream gates
//    (fp32) into the gate page, which the workers of the next step read.
// Common runtime arg: gate page address. The grid's multicast rectangle comes from hc_place.hpp.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tools/profiler/kernel_profiler.hpp"
#include "hc_place.hpp"

constexpr uint32_t cb_inv = 0, cb_part = 2, cb_row1 = 12, cb_invo = 16, cb_io = 17;
constexpr uint32_t sem_q = get_named_compile_time_arg_val("sem_q");
constexpr uint32_t sem_p = get_named_compile_time_arg_val("sem_p");
constexpr uint32_t has_inj = get_named_compile_time_arg_val("has_inj");
constexpr uint32_t n_workers = get_named_compile_time_arg_val("n_workers");
constexpr uint32_t MAGIC = get_named_compile_time_arg_val("magic");
constexpr uint32_t R = get_named_compile_time_arg_val("rows");
constexpr uint32_t INV_BYTES = 128;  // 4 scalars a decode row (at most 64 B), then the flags

void kernel_main() {
    const uint32_t inj_addr = get_common_arg_val<uint32_t>(0);
    cb_reserve_back(cb_row1, 1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_row1));
        for (uint32_t i = 0; i < 16; ++i) {
            p[i] = 0x3f803f80;  // two bf16 ones
        }
    }
    cb_push_back(cb_row1, 1);
    {
        DeviceZoneScopedN("N_q");
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_q)), n_workers);
    }
    cb_reserve_back(cb_part, 2);
    cb_push_back(cb_part, 2);
    cb_wait_front(cb_invo, 1);
    {
        DeviceZoneScopedN("N_mc");
        const uint32_t src = get_read_ptr(cb_invo);
        hc_flags_set(src + INV_BYTES, MAGIC);
        noc_async_write_multicast(src, hc_grid_mcast(get_write_ptr(cb_inv)), INV_BYTES, hc_dests);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hc_cx[0], hc_cy[0], get_semaphore(sem_p)), 1);
    }
    if constexpr (has_inj) {
        {
            DeviceZoneScopedN("N_p");
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_p)), n_workers);
        }
        cb_reserve_back(cb_part, 2);
        cb_push_back(cb_part, 2);
        cb_wait_front(cb_io, 1);
        const InterleavedAddrGen<false> ij = {.bank_base_address = inj_addr, .page_size = 64};
        noc_async_write(get_read_ptr(cb_io), ij.get_noc_addr(0), 64);
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
