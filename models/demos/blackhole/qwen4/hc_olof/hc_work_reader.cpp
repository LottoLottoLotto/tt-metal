// SPDX-FileCopyrightText: © 2026 Olof Johansson <olof@lixom.net>
// SPDX-License-Identifier: Apache-2.0
// Changed from olofj/tt-metal dcc2c0c43584: profiler header and the read-ID barrier (hc_place.hpp), 8-row tiles for 3 and 4 rows, bf16 y from DRAM for 2 to 4 rows.
//
// Fused hyper-connection step, worker core of column tile j, reader (NCRISC, NOC0) (tt/fused/hc.py).
// State first (L1, small): the worker's stream page (its 32 columns of the 4 streams: 4 tiles of 1x32 fp32) and,
// has_write, the 64 B gate page and row 0 of tile j of the sublayer output y. (Asked for after the down tiles,
// the state comes in 3.5 us later: measured, a site then takes 18.1 us in place of 14.6.)
// Then (has_norm) its weights, contiguous in its own DRAM bank in the order compute eats them (hc.py bank layout):
//   norm:   its 32 columns of the 4 norm weight vectors (4 tiles of 1x32 fp32, one 512 B page). Asked for before
//           anything else and handed over on its own, so that the bank serves it ahead of the other workers' down
//           tiles and Xn is ready when this worker's down tiles land;
//   down:   4 K-tiles (stream s, tile j) x 8 column tiles of w_down (BFP8), read as 4 parts of 8 tiles (one a
//           stream, each on its own trid) and handed over part by part, so compute starts on stream 0 while the
//           rest lands (the odd worker reads them as one);
//   inject: the same 4 K-tiles of w_inj (bf16, one column tile), has_inj only: faces 0 and 2 of each tile, half
//           its bytes (the weights are in columns 0..3), asked for once the state is handed over;
//   up:     4 streams x 8 K-tiles of w_up (BFP8), output tile j. Asked for when the down tiles are in: a bank
//           serves its requests in order, so every worker has its down tiles before any up tile moves. A stream
//           at a time, each asked for when the one before is in and handed over at once: the bank then serves
//           its workers in turn, and a worker multiplies its first streams while the last one lands.
//           UP_LAST = n: the last stream in pieces of n tiles, so that what is left to multiply when a worker's
//           very last tiles land is one piece.
// 64 workers on 7 banks leave one odd worker (slot 9 of bank 0). Its down and up tiles are spread over all the
// banks, a few per bank (hc.py odd_chunk), so that no bank serves more than the others.
// Common runtime args: stream address, gate address, y address, norm address, packed weight address, inject
// weight address, then the placement table (hc_place.hpp), which gives j; its bank is j % banks, its slot there
// j / banks.
// rows = 2 (two decode rows in one program, the verify pass of speculative decode): every activation tile is 8x32
// with decode row t in tile row t, so that the SFPU sees the rows as one band of 4 tile rows and one FPU pass
// covers both. The stream page is then the 4 tiles as they are (4 KB), y's rows 0 and 1 go to tile rows 0 and 1,
// and the norm weights are copied into both.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tools/profiler/kernel_profiler.hpp"
#include "hc_place.hpp"

constexpr uint32_t cb_X = 3, cb_y = 4, cb_g = 5, cb_nw = 6, cb_wd = 7, cb_wi = 8, cb_wu = 9, cb_stage = 11;
constexpr uint32_t nb = get_named_compile_time_arg_val("n_banks");
constexpr uint32_t n_dn = get_named_compile_time_arg_val("n_dn");  // down tiles per worker
constexpr uint32_t n_ij = get_named_compile_time_arg_val("n_ij");  // inject tiles per worker
constexpr uint32_t n_up = get_named_compile_time_arg_val("n_up");  // up tiles per worker
constexpr uint32_t has_write = get_named_compile_time_arg_val("has_write");
constexpr uint32_t has_norm = get_named_compile_time_arg_val("has_norm");
constexpr uint32_t has_inj = get_named_compile_time_arg_val("has_inj");
constexpr uint32_t wq_tile = get_named_compile_time_arg_val("wq_tile");  // bytes per packed weight tile
constexpr uint32_t y_es = get_named_compile_time_arg_val("y_es");        // bytes per y element (2 or 4)
constexpr uint32_t y_l1 = get_named_compile_time_arg_val("y_l1");        // y is L1 interleaved, else DRAM
constexpr uint32_t n_workers = get_named_compile_time_arg_val("n_workers");
constexpr uint32_t R = get_named_compile_time_arg_val("rows");  // decode rows: 1 .. 4
constexpr uint32_t TR = R == 1 ? 1 : 8;  // rows of an activation tile (his: 16 for 3 and 4 rows)
constexpr uint32_t HC = 4, NWPAGE = 512, XPAGE = NWPAGE * TR;
constexpr uint32_t full = n_workers / nb;                   // slots that every bank has
constexpr uint32_t odd_ch = (n_dn + nb - 1) / nb;           // rows per bank of an odd worker's down (or up) tiles
constexpr uint32_t dn_part = n_dn / HC;                     // down tiles of one stream
constexpr uint32_t up_part = n_up / HC;                     // up tiles of one stream
#ifndef UP_LAST
#define UP_LAST up_part  // tiles per read of the last up stream (a divisor of up_part)
#endif
static_assert(up_part % UP_LAST == 0);
constexpr uint32_t TRID_DN = 5;                             // down reads: TRID_DN + stream (5..8)
static_assert(dn_part * HC == n_dn);
constexpr bool y_staged = has_write && y_es == 2 && !y_l1 && R == 1;  // DRAM reads are whole 64 B blocks
// two rows: decode row 1 of y is row 0 of a tensor of its own (a sublayer that ran once per row)
constexpr uint32_t y_split = get_named_compile_time_arg_val("y_split");

// The packed weight tiles of this worker, n of them from tile `first` of its 64 (down 0.., up n_dn..) -> dst.
template <typename AddrGen>
FORCE_INLINE void read_packed(const AddrGen& wq, uint32_t slot, uint32_t bank, uint32_t first, uint32_t dst) {
    if (slot < full) {
        noc_async_read(wq.get_noc_addr((slot * (n_dn + n_up) + first) * nb + bank), dst, n_dn * wq_tile);
        return;
    }
    // odd worker (its number among the odd ones is its bank): per bank a chunk of n_dn / nb tiles, one more for
    // the first n_dn % nb banks after its own
    static_assert(n_dn == n_up);
    const uint32_t r0 = full * (n_dn + n_up) + bank * 2 * odd_ch + (first ? odd_ch : 0);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t d = (b + nb - bank) % nb;
        const uint32_t c = n_dn / nb + (d >= 1 && d <= n_dn % nb ? 1 : 0);
        noc_async_read(wq.get_noc_addr(r0 * nb + b), dst, c * wq_tile);
        dst += c * wq_tile;
    }
}

// Asks for the down tiles of this worker -> cb_wd (handed over later, part by part).
FORCE_INLINE void ask_down(uint32_t wq_addr, uint32_t slot, uint32_t bank) {
    const InterleavedAddrGen<true> wq = {.bank_base_address = wq_addr, .page_size = wq_tile};
    cb_reserve_back(cb_wd, n_dn);
#ifndef NO_READ
    if (slot < full) {  // a part a stream, each on its own trid, so compute starts on stream 0 early
        const uint64_t src = wq.get_noc_addr((slot * (n_dn + n_up)) * nb + bank);
        for (uint32_t s = 0; s < HC; ++s) {
            noc_async_read_set_trid(TRID_DN + s);
            noc_async_read(
                src + s * dn_part * wq_tile, get_write_ptr(cb_wd) + s * dn_part * wq_tile, dn_part * wq_tile);
        }
    } else {
        noc_async_read_set_trid(TRID_DN);
        read_packed(wq, slot, bank, 0, get_write_ptr(cb_wd));
    }
#endif
}

template <bool DRAM>
FORCE_INLINE void read_y(uint32_t y_addr, uint32_t y1_addr, uint32_t j, uint32_t dst) {
    // row t of a 32x32 tile: two 16-element chunks, in faces 0 and 1 -> tile row t of the two faces of cb_y
    if constexpr (R > 1 && y_es == 2) {  // the rows lie together in both layouts; DRAM reads are whole 64 B blocks
        const InterleavedAddrGen<DRAM> yb = {.bank_base_address = y_addr, .page_size = 2048};
        constexpr uint32_t bytes = DRAM ? (R + 1) / 2 * 64 : R * 32;
        noc_async_read(yb.get_noc_addr(j), dst, bytes);
        noc_async_read(yb.get_noc_addr(j, 512), dst + TR * 32, bytes);
        return;
    }
    const uint32_t n = y_staged ? 64 : 16 * y_es;
    for (uint32_t t = 0; t < R; ++t) {
        const InterleavedAddrGen<DRAM> ys = {
            .bank_base_address = (y_split && t) ? y1_addr : y_addr, .page_size = 1024 * y_es};
        const uint32_t r = y_split ? 0 : t;
        noc_async_read(ys.get_noc_addr(j, r * 16 * y_es), dst + t * n, n);
        noc_async_read(ys.get_noc_addr(j, (256 + r * 16) * y_es), dst + (TR + t) * n, n);
    }
}

void kernel_main() {
    uint32_t a = 0;
    const uint32_t x_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t y_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t nw_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t wq_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t wi_addr = get_common_arg_val<uint32_t>(a++);
    [[maybe_unused]] const uint32_t y1_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t j = hc_worker(a);
    if (j == HC_IDLE) {
        return;  // an idle core of the worker rectangles
    }
    const uint32_t slot = j / nb;
    const uint32_t bank = j - slot * nb;

    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    {
        DeviceZoneScopedN("W_st");
        if constexpr (has_norm) {
            const InterleavedAddrGen<true> nw = {.bank_base_address = nw_addr, .page_size = NWPAGE};
            noc_async_read_set_trid(4);
            cb_reserve_back(cb_nw, HC);
#ifndef NO_READ  // NO_READ: timing probe of everything but the weight reads (stale tiles, garbage result)
            noc_async_read(
                nw.get_noc_addr(slot * nb + bank), R == 1 ? get_write_ptr(cb_nw) : get_write_ptr(cb_stage), NWPAGE);
#endif
        }
        noc_async_read_set_trid(1);
        const InterleavedAddrGen<false> xs = {.bank_base_address = x_addr, .page_size = XPAGE};
        cb_reserve_back(cb_X, HC);
        noc_async_read(xs.get_noc_addr(j), get_write_ptr(cb_X), XPAGE);
        if constexpr (has_write) {
            const InterleavedAddrGen<false> gs = {.bank_base_address = g_addr, .page_size = 64};
            cb_reserve_back(cb_g, 1);
            noc_async_read(gs.get_noc_addr(0), get_write_ptr(cb_g), 64);
            cb_reserve_back(cb_y, 1);
            const uint32_t dst = y_staged ? get_write_ptr(cb_stage) : get_write_ptr(cb_y);
            if constexpr (y_l1) {
                read_y<false>(y_addr, y1_addr, j, dst);
            } else {
                read_y<true>(y_addr, y1_addr, j, dst);
            }
        }
        if constexpr (has_norm) {
            ask_down(wq_addr, slot, bank);
        }
        hc_trid_barrier(1);
        if constexpr (y_staged) {  // bf16 y from DRAM: the 16 values at the head of each staged block
            volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_stage));
            volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_y));
            for (uint32_t i = 0; i < 8; ++i) {
                d[i] = s[i];
                d[8 + i] = s[16 + i];
            }
        }
        cb_push_back(cb_X, HC);
        if constexpr (has_write) {
            cb_push_back(cb_g, 1);
            cb_push_back(cb_y, 1);
        }
        if constexpr (has_norm && has_inj) {
            // only columns 0..3 of an inject tile hold weights (the 4 gates): faces 0 and 2 of the bf16 tile (rows
            // 0..15 and 16..31 of columns 0..15). Faces 1 and 3 stay as the buffer has them: they only feed
            // columns 16..31 of the partial, which nothing reads. Eight small requests: after the state hand-over,
            // where the reader has nothing else to do.
            const InterleavedAddrGen<true> wi = {.bank_base_address = wi_addr, .page_size = 2048};
            noc_async_read_set_trid(2);
            cb_reserve_back(cb_wi, n_ij);
#ifndef NO_READ
            const uint64_t src = wi.get_noc_addr(slot * n_ij * nb + bank);
            const uint32_t dst = get_write_ptr(cb_wi);
            for (uint32_t t = 0; t < n_ij; ++t) {
                noc_async_read(src + t * 2048, dst + t * 2048, 512);
                noc_async_read(src + t * 2048 + 1024, dst + t * 2048 + 1024, 512);
            }
#endif
        }
    }
    if constexpr (has_norm) {
        const InterleavedAddrGen<true> wq = {.bank_base_address = wq_addr, .page_size = wq_tile};
        {
            DeviceZoneScopedN("W_rn");
            hc_trid_barrier(4);
            if constexpr (R > 1) {  // the 4 x 32 weights into tile rows 0 .. R - 1 of the 4 tiles (every decode row t)
                volatile tt_l1_ptr uint32_t* s =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_stage));
                volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_nw));
                for (uint32_t h = 0; h < 2 * HC; ++h) {  // h: stream, face
                    for (uint32_t i = 0; i < 16; ++i) {
                        const uint32_t v = s[h * 16 + i];
                        for (uint32_t t = 0; t < R; ++t) {
                            d[h * TR * 16 + t * 16 + i] = v;
                        }
                    }
                }
            }
            cb_push_back(cb_nw, HC);
        }
        {
            DeviceZoneScopedN("W_rd");
            for (uint32_t s = 0; s < HC; ++s) {
                hc_trid_barrier(slot < full ? TRID_DN + s : TRID_DN);
                cb_push_back(cb_wd, dn_part);
            }
            hc_trid_barrier(2);
            if constexpr (has_inj) {
                cb_push_back(cb_wi, n_ij);
            }
        }
        DeviceZoneScopedN("W_ru");
        noc_async_read_set_trid(3);
        cb_reserve_back(cb_wu, n_up);
        if (slot < full) {
            // a stream at a time, the next one asked for when this one is in: the bank then serves stream 0 of all
            // its workers, then stream 1, ..., and no worker gets its 32 tiles in one piece at the very end
            const uint64_t src = wq.get_noc_addr((slot * (n_dn + n_up) + n_dn) * nb + bank);
            for (uint32_t s = 0; s < HC; ++s) {
                // the last stream in pieces of UP_LAST tiles: what compute still has to do when the very last
                // tiles land is one piece, not a whole stream
                const uint32_t n = s == HC - 1 ? UP_LAST : up_part;
                for (uint32_t t = 0; t < up_part; t += n) {
#ifndef NO_READ
                    noc_async_read(src + (s * up_part + t) * wq_tile, get_write_ptr(cb_wu), n * wq_tile);
#endif
                    hc_trid_barrier(3);
                    cb_push_back(cb_wu, n);
                }
            }
        } else {
#ifndef NO_READ
            read_packed(wq, slot, bank, n_dn, get_write_ptr(cb_wu));
#endif
            hc_trid_barrier(3);
            cb_push_back(cb_wu, n_up);
        }
    }
    noc_async_read_set_trid(0);
}
