// SPDX-FileCopyrightText: © 2026 Olof Johansson <olof@lixom.net>
// SPDX-License-Identifier: Apache-2.0
// Changed from olofj/tt-metal dcc2c0c43584: hc_trid_barrier, for image 192022a02cbf; the "landed" flags.
//
// Placement of the fused hyper-connection step (tt/fused/hc.py HCStream), fixed per device. No kernel takes a
// per-core runtime argument: a kernel finds its role from its own logical coordinates. The worker kernels get,
// as common runtime args, a table with one byte per logical core (row-major, gx per row): the core's column tile,
// or HC_IDLE. They also run on the idle cores, which leave at once, so that their core set is two rectangles.
// The dispatcher then writes a few multicasts per call, not one write per core or row segment.
// The table is a runtime arg and not compiled in because it follows the bank-to-core assignment of the device,
// which a mock device reports differently: the kernels would not pre-compile on the mock.
// The norm core and the collectors sit in a column or a row (tt/fused/hc.py): their NOC coordinates and the grid's
// multicast rectangle are named compile-time args.
#pragma once

#include <cstdint>

#ifdef COMPILE_FOR_TRISC
#include "api/compute/common.h"
#else
#include "api/dataflow/dataflow_api.h"
#endif

constexpr uint32_t hc_gx = get_named_compile_time_arg_val("gx");
// The collectors: cv = 1 down a column from row c0, else leftwards along a row from column c0
constexpr uint32_t hc_cv = get_named_compile_time_arg_val("cv"), hc_c0 = get_named_compile_time_arg_val("c0");

// NOC coordinates: the norm core, the collectors (unused ones 0), the grid rectangle and its core count - 1
constexpr uint32_t hc_nx = get_named_compile_time_arg_val("nx"), hc_ny = get_named_compile_time_arg_val("ny");
constexpr uint32_t hc_cx[8] = {
    get_named_compile_time_arg_val("cx0"),
    get_named_compile_time_arg_val("cx1"),
    get_named_compile_time_arg_val("cx2"),
    get_named_compile_time_arg_val("cx3"),
    get_named_compile_time_arg_val("cx4"),
    get_named_compile_time_arg_val("cx5"),
    get_named_compile_time_arg_val("cx6"),
    get_named_compile_time_arg_val("cx7")};
constexpr uint32_t hc_cy[8] = {
    get_named_compile_time_arg_val("cy0"),
    get_named_compile_time_arg_val("cy1"),
    get_named_compile_time_arg_val("cy2"),
    get_named_compile_time_arg_val("cy3"),
    get_named_compile_time_arg_val("cy4"),
    get_named_compile_time_arg_val("cy5"),
    get_named_compile_time_arg_val("cy6"),
    get_named_compile_time_arg_val("cy7")};
constexpr uint32_t hc_rx0 = get_named_compile_time_arg_val("rx0"), hc_ry0 = get_named_compile_time_arg_val("ry0");
constexpr uint32_t hc_rx1 = get_named_compile_time_arg_val("rx1"), hc_ry1 = get_named_compile_time_arg_val("ry1");
constexpr uint32_t hc_dests = get_named_compile_time_arg_val("dests");

constexpr uint32_t HC_IDLE = 0xff;
constexpr uint32_t HC_TABLE_WORDS = 28;  // common runtime args of the table

extern uint8_t my_logical_x_;  // set by the firmware of every processor
extern uint8_t my_logical_y_;

// The column tile j of this worker core, or HC_IDLE; `arg` is the index of the table in the common runtime args.
inline __attribute__((always_inline)) uint32_t hc_worker(uint32_t arg) {
    const uint32_t i = my_logical_y_ * hc_gx + my_logical_x_;
    return (get_common_arg_val<uint32_t>(arg + (i >> 2)) >> ((i & 3) * 8)) & 0xff;
}

#ifndef COMPILE_FOR_TRISC
// noc_async_read_barrier_with_trid of his SDK (tt-metal #59623). The image's version can return before the read it waits
// for is counted, and compute then uses old data. The used read-back of the command register orders the two.
inline __attribute__((always_inline)) void hc_trid_barrier(uint32_t trid) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_barrier_with_trid(trid);
}

// "Landed" flags of a packet that ends at L1 address `end`. Blackhole writes a packet to L1 in four streams, one per 16 bytes
// in turn, and only keeps the order within a stream (NoC/Ordering.md). So the last word alone proves nothing: there is one
// flag in each of the last four 16-byte units, words -1, -5, -9 and -13. When all four are in, so is everything before them.
inline __attribute__((always_inline)) void hc_flags_set(uint32_t end, uint32_t value) {
    for (uint32_t i = 0; i < 4; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(end)[-1 - 4 * static_cast<int32_t>(i)] = value;
    }
}
inline __attribute__((always_inline)) void hc_flags_wait(uint32_t end, uint32_t value) {
    for (uint32_t i = 0; i < 4; ++i) {
        while (reinterpret_cast<volatile tt_l1_ptr uint32_t*>(end)[-1 - 4 * static_cast<int32_t>(i)] != value) {
        }
    }
}

// The number c of this collector core.
inline __attribute__((always_inline)) uint32_t hc_collector() {
    return hc_cv ? my_logical_y_ - hc_c0 : hc_c0 - my_logical_x_;
}

// Multicast address of an L1 address on every core of the grid (a NOC1 multicast starts at the far corner).
inline __attribute__((always_inline)) uint64_t hc_grid_mcast(uint32_t addr) {
    return noc_index != 0 ? get_noc_multicast_addr(hc_rx1, hc_ry1, hc_rx0, hc_ry0, addr)
                          : get_noc_multicast_addr(hc_rx0, hc_ry0, hc_rx1, hc_ry1, addr);
}
#endif
