// SPDX-License-Identifier: Apache-2.0
// 8-core L1 fused slice(0..256) + SiLU for Qwen4 Hyper-Connections (1 <= M <= 32):
//   low_act[0, 0, :, 0:256] = silu(di[0, 0, :, 0:256])
// Each of the 8 cores processes 1 tile (32 cols). Replaces slice(low) + slice(inj) + silu(low).
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace hc_silu_low {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kIn = 0;
constexpr uint32_t kOut = 16;
}  // namespace hc_silu_low

void kernel_main() {
    using namespace hc_silu_low;
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const auto input = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<HC_IN_IS_DRAM != 0>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    cb_reserve_back(kIn, 1);
    noc_async_read(get_noc_addr(col, input), get_write_ptr(kIn), kTileBytes);
    noc_async_read_barrier();
    cb_push_back(kIn, 1);
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t col = get_arg_val<uint32_t>(0);
    const auto output = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<false>(), get_common_arg_val<uint32_t>(0), kTileBytes);
    cb_wait_front(kOut, 1);
    noc_async_write(get_read_ptr(kOut), get_noc_addr(col, output), kTileBytes);
    noc_async_write_barrier();
    cb_pop_front(kOut, 1);
#elif defined(COMPILE_FOR_TRISC)
    init_sfpu(kIn, kOut);
    cb_wait_front(kIn, 1);
    cb_reserve_back(kOut, 1);
    tile_regs_acquire();
    copy_tile(kIn, 0, 0);
    silu_tile_init();
    silu_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, kOut);
    tile_regs_release();
    cb_push_back(kOut, 1);
    cb_pop_front(kIn, 1);
#endif
}
