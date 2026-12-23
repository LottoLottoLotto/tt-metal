// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "api/compute/matmul.h"

#if defined(TRISC_UNPACK)
namespace grouped_moe {
// matmul_block(ct_dim = c) expects the c in1 tiles of one row next to each other. Expert weights are stored column
// by column; stepping `tiles` tiles between them reads row k of c adjacent columns without rearranging anything.
// Any srcA data format reconfiguration restores the default step of one tile.
inline void set_in1_step(uint32_t step) {  // 16-byte words
    TT_SETDMAREG(0, LOWER_HALFWORD(step), 0, LO_16(p_gpr_unpack::TILE_SIZE_A));
}
inline void set_in1_stride(uint32_t cb_in1, uint32_t tiles) {
    set_in1_step(get_local_cb_interface(get_operand_id(cb_in1)).fifo_page_size * tiles);
}
}  // namespace grouped_moe
#endif
