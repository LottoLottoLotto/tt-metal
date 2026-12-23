// QSA prefill scorer, compute: score[query][group] = sum over 4 heads of relu(q_h . k_g) in FP32, one unit =
// 32 queries x BAND * 32 groups. The packer applies relu and accumulates the heads in L1. The constant 1/sqrt(128) is
// left out (it does not change the order). Output: row-major BF16.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t BAND = get_compile_time_arg_val(0), Q_BLOCKS = get_compile_time_arg_val(1);
    constexpr uint32_t cb_q = 0, cb_k = 1, cb_acc = 2, cb_rm = 3, H = 4, D = 4;
    const uint32_t start = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    if (count == 0) return;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_acc);
    for (uint32_t u = start; u < start + count; ++u) {
        reconfig_data_format(cb_k, cb_q);        // matmul: in1 -> srcA, in0 -> srcB
        pack_reconfig_data_format(cb_acc);
        matmul_block_init(cb_q, cb_k, 1, 1, H, D);
        pack_relu_config(ReluConfig::zero());
        cb_wait_front(cb_q, H * D);
        cb_wait_front(cb_k, BAND * D);
        cb_reserve_back(cb_acc, BAND);
        for (uint32_t j = 0; j < BAND; ++j) {
            tile_regs_acquire();
            for (uint32_t d = 0; d < D; ++d) matmul_block(cb_q, cb_k, d, j * D + d, 0, 1, 1, H, D);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t h = 0; h < H; ++h) {
                pack_reconfig_l1_acc(h ? 1 : 0);
                pack_tile<true>(h, cb_acc, j);
            }
            tile_regs_release();
        }
        pack_reconfig_l1_acc(0);
        pack_relu_config(ReluConfig::none());
        cb_push_back(cb_acc, BAND);
        cb_pop_front(cb_q, H * D);
        if (u + 1 == start + count || (u + 1) % Q_BLOCKS == 0) cb_pop_front(cb_k, BAND * D);
        reconfig_data_format_srca(cb_acc);
        pack_reconfig_data_format(cb_rm);
        compute_kernel_lib::untilize<BAND, cb_acc, cb_rm>(1);
    }
}
