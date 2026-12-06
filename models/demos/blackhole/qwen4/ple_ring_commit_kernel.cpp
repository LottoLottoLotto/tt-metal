// SPDX-License-Identifier: Apache-2.0
// 64-core Dual-NoC in-place PLE conv ring shift (replaces 9x ttnn.where + 9x ttnn.copy = 18 ops, 0.152 ms -> ~0.020 ms):
//   accepted == 0 (shift 1): ring[0..7] <- ring[1..8], ring[8] <- x0
//   accepted == 1 (shift 2): ring[0..6] <- ring[2..8], ring[7] <- x0, ring[8] <- x1
// NCRISC shifts streams 0,1 on NOC0; BRISC shifts streams 2,3 on NOC1. Zero TRISC, zero intermediate DRAM!
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#endif

namespace ple_ring_commit {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kCols = 64;
constexpr uint32_t kRingLen = 9;
constexpr uint32_t kBufN = 0;  // 2 tiles scratch for NCRISC (streams 0,1)
constexpr uint32_t kBufB = 1;  // 2 tiles scratch for BRISC (streams 2,3)
constexpr uint32_t kFlagN = 2; // 1 tile scratch for reading accepted flag (NCRISC)
constexpr uint32_t kFlagB = 3; // 1 tile scratch for reading accepted flag (BRISC)
}  // namespace ple_ring_commit

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
static inline void run_shift(uint32_t col, uint32_t s_base, uint32_t buf_cb, uint32_t flag_cb) {
    using namespace ple_ring_commit;
    // Common runtime args: [ring0..ring8 (0..8), x0 (9), x1 (10), accepted_i32_addr (11)]
    const uint32_t flag_buf = get_write_ptr(flag_cb);
    const auto acc_acc = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<PLE_ACC_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(11), 4);
    noc_async_read(get_noc_addr(0, acc_acc), flag_buf, 4);
    noc_async_read_barrier();
    const uint32_t accepted = (*reinterpret_cast<volatile uint32_t*>(flag_buf) != 0) ? 1u : 0u;

    uint32_t addrs[11];
    for (uint32_t i = 0; i < 11; ++i) {
        addrs[i] = get_common_arg_val<uint32_t>(i);
    }

    const uint32_t scratch = get_write_ptr(buf_cb);
    const uint32_t shift = 1u + accepted;  // 1 or 2

    for (uint32_t i = 0; i < kRingLen; ++i) {
        const uint32_t src_idx = i + shift;  // 1..9 (shift=1) or 2..10 (shift=2); 9=x0, 10=x1
        const bool src_is_dram = (src_idx < kRingLen) ? true : (PLE_X_IS_DRAM != 0);
        const uint32_t src_addr = addrs[src_idx];
        const uint32_t dst_addr = addrs[i];

        if (src_is_dram) {
            const auto src_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), src_addr, kTileBytes);
            noc_async_read(get_noc_addr(s_base * kCols + col, src_acc), scratch, kTileBytes);
            noc_async_read(get_noc_addr((s_base + 1u) * kCols + col, src_acc), scratch + kTileBytes, kTileBytes);
        } else {
            const auto src_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<false>(), src_addr, kTileBytes);
            noc_async_read(get_noc_addr(s_base * kCols + col, src_acc), scratch, kTileBytes);
            noc_async_read(get_noc_addr((s_base + 1u) * kCols + col, src_acc), scratch + kTileBytes, kTileBytes);
        }
        noc_async_read_barrier();

        const auto dst_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), dst_addr, kTileBytes);
        noc_async_write(scratch, get_noc_addr(s_base * kCols + col, dst_acc), kTileBytes);
        noc_async_write(scratch + kTileBytes, get_noc_addr((s_base + 1u) * kCols + col, dst_acc), kTileBytes);
        noc_async_write_barrier();
    }
}
#endif

void kernel_main() {
    using namespace ple_ring_commit;
#if defined(COMPILE_FOR_NCRISC)
    run_shift(get_arg_val<uint32_t>(0), 0u, kBufN, kFlagN);
#elif defined(COMPILE_FOR_BRISC)
    run_shift(get_arg_val<uint32_t>(0), 2u, kBufB, kFlagB);
#elif defined(COMPILE_FOR_TRISC)
    // Pure DMA kernel: no TRISC compute needed.
#endif
}
