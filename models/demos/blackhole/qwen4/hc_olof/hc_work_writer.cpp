// SPDX-FileCopyrightText: © 2026 Olof Johansson <olof@lixom.net>
// SPDX-License-Identifier: Apache-2.0
// Changed from olofj/tt-metal dcc2c0c43584: profiler header, 8-row tiles for 3 and 4 rows, zeroes the page of x.
//
// Fused hyper-connection step, worker core of column tile j, writer (BRISC, NOC1) (tt/fused/hc.py).
// 0. Clears the "landed" flags of the two multicasts it will wait for; fills the ones column for the sums.
// 1. has_write: the updated stream page (cb_Xo, 512 B) back to its L1 page.
// 2. Its 4 sums of squares to the norm core's cb_part: row j % 32, columns 0..3 of tile j / 32; raises sem_q.
// 3. Waits for the norm core's multicast of the 4 scalars (flag in the last word), hands cb_inv to compute.
// 4. Its partial tiles (cb_po, fp32 1x32) to the collectors' cb_part: column tile n is row j % 32 of the tile
//    2 (n % kpc) + j / 32 of collector n / kpc (the inject partial: tiles 2, 3 of the norm core), so that the
//    receiver adds the workers with one matmul by a row of ones; raises sem_p there.
// 5. Waits for the collectors' multicasts of m (one flag each), hands cb_m to compute.
// 6. Writes its output tile: the decode rows of tile j of x (step 0 zeroed the page).
// Common runtime args: stream address, out address, then the placement table (hc_place.hpp), which gives j.
// rows = 2: the activation tiles are 8x32 with decode row t in tile row t (hc_work_reader.cpp). The sums of
// squares of row 1 go to columns 4..7 of the same row at the norm core, its inject partial likewise (columns 0..3
// of each row's partial into columns 4 t ..), its down partials to a second set of tiles at the collectors, and x
// is written at tile rows 0 and 1.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "tools/profiler/kernel_profiler.hpp"
#include "hc_place.hpp"

constexpr uint32_t cb_inv = 0, cb_m = 1, cb_part = 2, cb_ones = 10;
constexpr uint32_t cb_zero = 13;
constexpr uint32_t cb_Xo = 16, cb_ss = 18, cb_po = 20, cb_o = 21, cb_tmp = 23;
constexpr uint32_t sem_q = get_named_compile_time_arg_val("sem_q");
constexpr uint32_t sem_p = get_named_compile_time_arg_val("sem_p");
constexpr uint32_t has_write = get_named_compile_time_arg_val("has_write");
constexpr uint32_t has_norm = get_named_compile_time_arg_val("has_norm");
constexpr uint32_t has_inj = get_named_compile_time_arg_val("has_inj");
constexpr uint32_t NC = get_named_compile_time_arg_val("nc");
constexpr uint32_t KPC = get_named_compile_time_arg_val("kpc");
constexpr uint32_t MAGIC = get_named_compile_time_arg_val("magic");
constexpr uint32_t out_es = get_named_compile_time_arg_val("out_es");  // bytes per output element (2 or 4)
constexpr uint32_t out_l1 = get_named_compile_time_arg_val("out_l1");
constexpr uint32_t R = get_named_compile_time_arg_val("rows");  // decode rows: 1 .. 4
constexpr uint32_t TR = R == 1 ? 1 : 8;  // rows of an activation tile (his: 16 for 3 and 4 rows)
constexpr uint32_t INV_FLAG = R == 4 ? 31 : 15;                 // the landed word of cb_inv (16 scalars at 4 rows)
constexpr uint32_t TB = 128 * TR, MT = 64 * TR;                 // bytes of an fp32 activation tile, of a tile of m
constexpr uint32_t ND = 8, HC = 4, XPAGE = HC * TB;
// two rows: decode row 1 of x goes to row 0 of a tensor of its own (for a sublayer that runs once per row)
constexpr uint32_t out_split = get_named_compile_time_arg_val("out_split");
static_assert(R == 1 || !has_norm || out_l1 || out_es == 4, "two rows: x in L1, or fp32");

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

template <bool DRAM>
FORCE_INLINE void write_out(uint32_t out_addr, uint32_t out1_addr, uint32_t j, uint32_t src) {
    constexpr uint32_t n = 16 * out_es;
    for (uint32_t t = 0; t < R; ++t) {  // tile row t of cb_o's two faces -> row t of the 32x32 tile
        const InterleavedAddrGen<DRAM> out = {
            .bank_base_address = (out_split && t) ? out1_addr : out_addr, .page_size = 1024 * out_es};
        const uint32_t r = out_split ? 0 : t;
        noc_async_write(src + t * n, out.get_noc_addr(j, r * n), n);
        noc_async_write(src + (TR + t) * n, out.get_noc_addr(j, 256 * out_es + r * n), n);
    }
}

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    [[maybe_unused]] const uint32_t out1_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t j = hc_worker(3);
    if (j == HC_IDLE) {
        return;  // an idle core of the worker rectangles
    }
    constexpr uint32_t nx = hc_nx, ny = hc_ny;

    volatile tt_l1_ptr uint32_t* inv_flag = words(get_write_ptr(cb_inv)) + INV_FLAG;
    const uint32_t m_base = get_write_ptr(cb_m);
    if constexpr (has_norm) {
        // x is a new tensor each time: zero the whole page now, the rows follow at the end (barriers lie in between)
        static_assert(out_l1 && out_es == 2);
        Noc noc;
        noc.async_write_zeros(CircularBuffer(cb_zero), 2048);
        noc.write_zeros_l1_barrier();
        const InterleavedAddrGen<false> page = {.bank_base_address = out_addr, .page_size = 2048};
        noc_async_write(get_write_ptr(cb_zero), page.get_noc_addr(j), 2048);
        *inv_flag = 0;
        for (uint32_t c = 0; c < NC; ++c) {
            words(m_base + (c + 1) * (KPC + 1) * MT)[-1] = 0;
        }
        // bf16 1.0 in column 0 of all 32 rows (faces 0 and 2); the sums only use column 0 of the product
        cb_reserve_back(cb_ones, 1);
        volatile tt_l1_ptr uint32_t* p = words(get_write_ptr(cb_ones));
        for (uint32_t r = 0; r < 16; ++r) {
            p[r * 8] = 0x3f80;
            p[256 + r * 8] = 0x3f80;
        }
        cb_push_back(cb_ones, 1);
    }
    if constexpr (has_write) {
        DeviceZoneScopedN("W_wX");
        const InterleavedAddrGen<false> xs = {.bank_base_address = x_addr, .page_size = XPAGE};
        cb_wait_front(cb_Xo, HC);
        noc_async_write(get_read_ptr(cb_Xo), xs.get_noc_addr(j), XPAGE);
    }
    if constexpr (has_norm) {
        const uint32_t part = get_write_ptr(cb_part);  // same L1 address on every core
        const uint32_t r = j & 31;
        const uint32_t off = (j >> 5) * 4096 + (r >> 4) * 2048 + (r & 15) * 64;  // row r: faces 0/1 or 2/3
        cb_wait_front(cb_ss, HC);
        {
            DeviceZoneScopedN("W_q");
            volatile tt_l1_ptr uint32_t* t = words(get_write_ptr(cb_tmp));
            const uint32_t ss = get_read_ptr(cb_ss);
            for (uint32_t s = 0; s < R * HC; ++s) {  // decode row 1: tile row 1, to columns 4..7
                t[s] = words(ss + (s % HC) * TB + (s / HC) * 64)[0];
            }
            noc_async_write(get_write_ptr(cb_tmp), get_noc_addr(nx, ny, part + off), 16 * R);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(sem_q)), 1);
            cb_pop_front(cb_ss, HC);
        }
        {
            DeviceZoneScopedN("W_iv");
            while (*inv_flag != MAGIC) {
            }
        }
        cb_reserve_back(cb_inv, 1);
        cb_push_back(cb_inv, 1);

        cb_wait_front(cb_po, ND + has_inj);
        {
            DeviceZoneScopedN("W_p");
            const uint32_t src = get_read_ptr(cb_po);
            for (uint32_t n = 0; n < ND; ++n) {
                const uint32_t c = n / KPC;
                const uint32_t cx = hc_cx[c], cy = hc_cy[c];
                for (uint32_t d = 0; d < R; ++d) {  // decode row d: its own tiles at the collector
                    const uint32_t t = part + (d * 2 * KPC + 2 * (n - c * KPC)) * 4096 + off;
                    noc_async_write(src + n * TB + d * 64, get_noc_addr(cx, cy, t), 64);
                    noc_async_write(src + n * TB + TB / 2 + d * 64, get_noc_addr(cx, cy, t + 1024), 64);
                }
            }
            if constexpr (has_inj && R == 1) {  // columns 0..15 of the partial: the gates are columns 0..3
                const uint32_t t = part + 2 * 4096 + off;
                noc_async_write(src + ND * 128, get_noc_addr(nx, ny, t), 64);
            } else if constexpr (has_inj) {  // the 4 gate columns of each decode row, side by side
                volatile tt_l1_ptr uint32_t* t = words(get_write_ptr(cb_tmp));
                for (uint32_t i = 0; i < R * HC; ++i) {
                    t[i] = words(src + ND * TB + (i / HC) * 64)[i % HC];
                }
                noc_async_write(get_write_ptr(cb_tmp), get_noc_addr(nx, ny, part + 2 * 4096 + off), 16 * R);
            }
            noc_async_write_barrier();
            for (uint32_t c = 0; c < NC; ++c) {
                noc_semaphore_inc(get_noc_addr(hc_cx[c], hc_cy[c], get_semaphore(sem_p)), 1);
            }
            if constexpr (has_inj) {
                noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(sem_p)), 1);
            }
            cb_pop_front(cb_po, ND + has_inj);
        }
        {
            DeviceZoneScopedN("W_ms");
            for (uint32_t c = 0; c < NC; ++c) {
                while (words(m_base + (c + 1) * (KPC + 1) * MT)[-1] != MAGIC) {
                }
            }
        }
        cb_reserve_back(cb_m, NC * (KPC + 1));
        cb_push_back(cb_m, NC * (KPC + 1));

        cb_wait_front(cb_o, 1);
        DeviceZoneScopedN("W_o");
        if constexpr (out_l1) {
            write_out<false>(out_addr, out1_addr, j, get_read_ptr(cb_o));
        } else {
            write_out<true>(out_addr, out1_addr, j, get_read_ptr(cb_o));
        }
        noc_async_write_barrier();
        cb_pop_front(cb_o, 1);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
