// SPDX-License-Identifier: Apache-2.0
// Names that Olof Johansson's hyper-connection kernels use and the SDK of image 192022a02cbf does not have, mapped to
// what it has (same LLK calls and template values). Compute kernels only.
#pragma once
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

namespace ckernel {
template <int ITERATIONS>
ALWI void mul_binary_tile_it(uint32_t a, uint32_t b, uint32_t o, VectorMode mode) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, ITERATIONS, DST_ACCUM_MODE),
        a, b, o, mode)));
}
template <int ITERATIONS>
ALWI void add_binary_tile_it(uint32_t a, uint32_t b, uint32_t o, VectorMode mode) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary, (APPROX, ckernel::BinaryOp::ADD, ITERATIONS), a, b, o, mode)));
}
template <int ITERATIONS>
ALWI void sigmoid_tile_it(uint32_t d, VectorMode mode) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, DST_ACCUM_MODE, ITERATIONS), d, mode));
}
ALWI void copy_init(uint32_t cb) { copy_tile_to_dst_init_short(cb); }
ALWI void reconfig_full_operand_srca(uint32_t cb) { reconfig_data_format_srca<true>(cb); }
}  // namespace ckernel
