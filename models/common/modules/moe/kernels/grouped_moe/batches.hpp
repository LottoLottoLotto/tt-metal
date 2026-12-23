// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
// Group metadata of the L1 prefill MoE (QWEN4_FAST_MOE_PREFILL), shared by its kernels.
//   meta page: word 0 = group count, word 1 + g = expert | (token rows in group << 16)
//   map page g: one word per row = token | (slot << 12) | (BF16 route weight << 16)
// `slot` is the position of the expert in the token's ascending selection (shared expert last).
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace grouped_moe {
constexpr uint32_t token_of(uint32_t word) { return word & 0xfffu; }
constexpr uint32_t slot_of(uint32_t word) { return (word >> 12) & 0xfu; }
constexpr uint32_t weight_of(uint32_t word) { return word >> 16; }

// Deals batches of up to `cap` consecutive groups of one expert to `workers` cores, largest first and in
// snake order, and calls run(first_group, groups, expert, meta words) for the ones this worker owns.
template <uint32_t cap, typename Run>
void for_my_batches(volatile tt_l1_ptr uint32_t* meta, uint32_t max_groups, uint32_t worker, uint32_t workers, Run&& run) {
    const uint32_t count = meta[0] <= max_groups ? meta[0] : max_groups;
    auto* groups = meta + 1;
    const auto batch_size = [&](uint32_t first) {
        const uint32_t expert = groups[first] & 0xffffu;
        uint32_t n = 1;
        while (n < cap && first + n < count && (groups[first + n] & 0xffffu) == expert) ++n;
        return n;
    };
    uint32_t next_rank[cap + 1] = {};
    for (uint32_t g = 0; g < count;) {
        const uint32_t n = batch_size(g);
        ++next_rank[n];
        g += n;
    }
    for (uint32_t n = cap, rank = 0; n > 0; --n) {
        const uint32_t batches = next_rank[n];
        next_rank[n] = rank;
        rank += batches;
    }
    for (uint32_t g = 0; g < count;) {
        const uint32_t first = g, n = batch_size(first);
        g += n;
        const uint32_t rank = next_rank[n]++;
        const uint32_t round = rank / workers, slot = rank % workers;
        if (((round & 1) ? workers - 1 - slot : slot) == worker) run(first, n, groups[first] & 0xffffu, groups);
    }
}

// Unicast writes of one fixed size (at most one packet) to L1: only the registers that change are written. The
// kernel must not use the write command buffer for anything else in between.
template <uint32_t bytes>
struct SegmentWriter {
    static_assert(bytes <= NOC_MAX_BURST_SIZE);
    SegmentWriter() {
        ncrisc_noc_write_set_state<false, true>(noc_index, write_cmd_buf, get_noc_addr(0), bytes, NOC_UNICAST_WRITE_VC);
    }
    FORCE_INLINE void write(uint32_t src, uint32_t xy, uint32_t address) const {
        while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_TARG_ADDR_LO, src);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_LO, address);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_COORDINATE, xy);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
        noc_nonposted_writes_num_issued[noc_index] += 1;
        noc_nonposted_writes_acked[noc_index] += 1;
    }
};

inline void send_batch(uint32_t cb, uint32_t n, uint32_t expert) {
    cb_reserve_back(cb, 1);
    auto* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
    page[0] = n;
    page[1] = expert;
    cb_push_back(cb, 1);
}
}  // namespace grouped_moe
