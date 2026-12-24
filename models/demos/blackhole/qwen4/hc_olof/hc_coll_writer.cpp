// SPDX-FileCopyrightText: © 2026 Olof Johansson <olof@lixom.net>
// SPDX-License-Identifier: Apache-2.0
// Changed from olofj/tt-metal dcc2c0c43584: profiler header, 8-row tiles for 3 and 4 rows.
//
// Fused hyper-connection step, collector core c, data movement (BRISC) (tt/fused/hc.py).
// 1. Fills the 1x32 row of ones (the in0 of the collector's adding matmul).
// 2. Waits until every worker wrote its partial tiles into cb_part (sem_p), hands them to compute.
// 3. Its kpc tiles of m (bf16 1x32) and a flag tile are segment c of every core's cb_m (same L1 address); the
//    last word of the flag tile is the "landed" flag the workers wait for. Collector 0 multicasts its segment.
//    The others write theirs into collector 0's cb_m, and collector 0 multicasts those segments in one piece
//    when their flags are in: multicasts of m from several cores would run one after the other.
// No runtime args: c and the grid's multicast rectangle come from hc_place.hpp.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tools/profiler/kernel_profiler.hpp"
#include "hc_place.hpp"

constexpr uint32_t cb_m = 1, cb_part = 2, cb_row1 = 12, cb_mo = 16;
constexpr uint32_t sem_p = get_named_compile_time_arg_val("sem_p");
constexpr uint32_t n_workers = get_named_compile_time_arg_val("n_workers");
constexpr uint32_t KPC = get_named_compile_time_arg_val("kpc");
constexpr uint32_t NC = get_named_compile_time_arg_val("nc");
constexpr uint32_t MAGIC = get_named_compile_time_arg_val("magic");
constexpr uint32_t R = get_named_compile_time_arg_val("rows");  // decode rows: 1 .. 4
constexpr uint32_t TR = R == 1 ? 1 : 8;  // rows of an activation tile (his: 16 for 3 and 4 rows)
constexpr uint32_t MT = 64 * TR;                                // bytes of a tile of m: 1x32, or TRx32 (row t)
constexpr uint32_t SEG = (KPC + 1) * MT;

void kernel_main() {
    const uint32_t c = hc_collector();
    const uint32_t m_base = get_write_ptr(cb_m);  // same L1 address on every core
    auto landed = [m_base](uint32_t k) {          // the flag of segment k
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(m_base + (k + 1) * SEG) - 1;
    };
    if (c == 0) {  // long before a collector has a sum
        for (uint32_t k = 1; k < NC; ++k) {
            *landed(k) = 0;
        }
    }
    cb_reserve_back(cb_row1, R);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_row1));
        if constexpr (R == 1) {
            for (uint32_t i = 0; i < 16; ++i) {
                p[i] = 0x3f803f80;  // two bf16 ones
            }
        } else {  // R TRx32 bf16 tiles: ones in tile row t of tile t (faces 0 and 1), else zero
            for (uint32_t i = 0; i < R * TR * 16; ++i) {
                p[i] = 0;
            }
            for (uint32_t t = 0; t < R; ++t) {
                for (uint32_t i = 0; i < 8; ++i) {
                    p[t * TR * 16 + t * 8 + i] = p[t * TR * 16 + TR * 8 + t * 8 + i] = 0x3f803f80;
                }
            }
        }
    }
    cb_push_back(cb_row1, R);
    {
        DeviceZoneScopedN("C_p");
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_p)), n_workers);
    }
    cb_reserve_back(cb_part, 2 * KPC * R);
    cb_push_back(cb_part, 2 * KPC * R);
    cb_wait_front(cb_mo, KPC);
    {
        DeviceZoneScopedN("C_mc");
        const uint32_t src = get_read_ptr(cb_mo);  // kpc tiles, then room for the flag tile
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + SEG)[-1] = MAGIC;
        if (c != 0) {
            noc_async_write(src, get_noc_addr(hc_cx[0], hc_cy[0], m_base + c * SEG), SEG);
        } else {
            noc_async_write_multicast(src, hc_grid_mcast(m_base), SEG, hc_dests);
            if constexpr (NC > 1) {
                for (uint32_t k = 1; k < NC; ++k) {
                    while (*landed(k) != MAGIC) {
                    }
                }
                noc_async_write_multicast(m_base + SEG, hc_grid_mcast(m_base + SEG), (NC - 1) * SEG, hc_dests);
            }
        }
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
