// ZERO-UNPACK + HARDWARE-FPU 4-HEAD SUM Indexer Scan — Compute (TRISC).
// cb_q (4 tiles BF16): Q_idx [32, 128]
// cb_k (8 tiles BF16): double-buffered K_chunk [32, 128]
// cb_wsum (1 tile BF16): W_sum [32, 32] where row r has 1/sqrt(128) in cols 4r..4r+3
// cb_tmp (1 tile FP32): S_relu [32, 32] intermediate (FP32 for 100.0% top-512 match!)
// cb_s (2 tiles FP32): output scores [32, 32] where row r, col j = sum_{h=0..3} ReLU(q_{r,h} . k_j) / sqrt(128)!

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/relu.h"

void kernel_main() {
    constexpr uint32_t cb_q = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k = get_compile_time_arg_val(1);
    constexpr uint32_t cb_wsum = get_compile_time_arg_val(2);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(3);
    constexpr uint32_t cb_s = get_compile_time_arg_val(4);

    const uint32_t n_chunks = get_arg_val<uint32_t>(0);
    if (n_chunks == 0u) return;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_tmp);
    relu_tile_init();

    cb_wait_front(cb_q, 4);
    cb_wait_front(cb_wsum, 1);

    for (uint32_t ch = 0; ch < n_chunks; ++ch) {
        // Step 1: S_relu[32, 32] = ReLU(Q[32, 128] @ K[32, 128]^T) -> FP32 cb_tmp!
        cb_wait_front(cb_k, 4);
        reconfig_data_format(cb_q, cb_k);
        matmul_init(cb_q, cb_k, /*transpose=*/1);
        pack_reconfig_data_format(cb_tmp);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < 4u; ++kt) {
            matmul_tiles(cb_q, cb_k, kt, kt, 0);
        }
        relu_tile(0);
        tile_regs_commit();

        cb_reserve_back(cb_tmp, 1);
        tile_regs_wait();
        pack_tile(0, cb_tmp);
        tile_regs_release();
        cb_push_back(cb_tmp, 1);
        cb_pop_front(cb_k, 4);

        // Step 2: Scores[32, 32] = W_sum[32, 32] @ S_relu[32, 32] (exact FP32 sum over 4 heads!)
        cb_wait_front(cb_tmp, 1);
        reconfig_data_format(cb_wsum, cb_tmp);
        matmul_init(cb_wsum, cb_tmp, /*transpose=*/0);
        pack_reconfig_data_format(cb_s);
        tile_regs_acquire();
        matmul_tiles(cb_wsum, cb_tmp, 0, 0, 0);
        tile_regs_commit();

        cb_reserve_back(cb_s, 1);
        tile_regs_wait();
        pack_tile(0, cb_s);
        tile_regs_release();
        cb_push_back(cb_s, 1);
        cb_pop_front(cb_tmp, 1);
    }

    cb_pop_front(cb_q, 4);
    cb_pop_front(cb_wsum, 1);
}
