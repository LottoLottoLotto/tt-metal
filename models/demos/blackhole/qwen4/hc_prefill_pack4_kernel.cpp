// SPDX-License-Identifier: Apache-2.0
// 110-core DRAM-streaming tile pack: [1, 4, T, 2048] -> [1, 1, T, 8192] (bit-identical).
// Replaces 4x ttnn.slice + ttnn.concat (5 launches, 4 intermediate 8 MB buffers) with 1 launch.
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#endif

namespace hc_pf_pack4 {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kBuf = 0;  // double-buffered: 8 tiles
}  // namespace hc_pf_pack4

void kernel_main() {
    using namespace hc_pf_pack4;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t begin = get_arg_val<uint32_t>(0);
    const uint32_t end = get_arg_val<uint32_t>(1);
    const uint32_t stream_stride = get_common_arg_val<uint32_t>(1);  // rows_tiles * 64
    const auto h_in = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    for (uint32_t item = begin; item < end; ++item) {
        cb_reserve_back(kBuf, kStreams);
        const uint32_t dst = get_write_ptr(kBuf);
        for (uint32_t s = 0; s < kStreams; ++s) {
            noc_async_read(get_noc_addr(s * stream_stride + item, h_in), dst + s * kTileBytes, kTileBytes);
        }
        noc_async_read_barrier();
        cb_push_back(kBuf, kStreams);
    }
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t begin = get_arg_val<uint32_t>(0);
    const uint32_t end = get_arg_val<uint32_t>(1);
    const auto out = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    for (uint32_t item = begin; item < end; ++item) {
        const uint32_t tile_row = item / kCols;
        const uint32_t col = item % kCols;
        const uint32_t row_base = tile_row * (kStreams * kCols) + col;
        cb_wait_front(kBuf, kStreams);
        const uint32_t src = get_read_ptr(kBuf);
        for (uint32_t s = 0; s < kStreams; ++s) {
            noc_async_write(src + s * kTileBytes, get_noc_addr(row_base + s * kCols, out), kTileBytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(kBuf, kStreams);
    }
    noc_async_write_barrier();
#elif defined(COMPILE_FOR_TRISC)
    // Data-movement only
#endif
}
