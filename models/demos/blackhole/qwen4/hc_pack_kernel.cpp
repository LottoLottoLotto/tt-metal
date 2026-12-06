// SPDX-License-Identifier: Apache-2.0
// Zero-math 64-core L1 tile pack: [1, 4, M, 2048] -> [1, 1, M, 8192] for 1 <= M <= 32.
// Physical tiles (s * 64 + c) map 1-to-1 with identical row layout for all M <= 32.
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#endif

namespace hc_pack {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kBuf = 0;
}  // namespace hc_pack

void kernel_main() {
    using namespace hc_pack;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const auto input = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_IN_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    cb_reserve_back(kBuf, kStreams);
    const uint32_t dst = get_write_ptr(kBuf);
    for (uint32_t s = 0; s < kStreams; ++s) {
        noc_async_read(get_noc_addr(s * kCols + col, input), dst + s * kTileBytes, kTileBytes);
    }
    noc_async_read_barrier();
    cb_push_back(kBuf, kStreams);
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const auto output = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    cb_wait_front(kBuf, kStreams);
    const uint32_t src = get_read_ptr(kBuf);
    for (uint32_t s = 0; s < kStreams; ++s) {
        noc_async_write(src + s * kTileBytes, get_noc_addr(s * kCols + col, output), kTileBytes);
    }
    noc_async_write_barrier();
    cb_pop_front(kBuf, kStreams);
#elif defined(COMPILE_FOR_TRISC)
    // Pure data-movement kernel (NCRISC -> L1 CB -> BRISC).
#endif
}
