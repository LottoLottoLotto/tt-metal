// QSA sparse prefill attention, compute: the shipped streaming SDPA step (compute_streaming.hpp) with Sq = 8 Q heads of
// one 32-query tile row, DHt = 9 (8 head_dim tiles + mask/identity column) and vDHt = 8.
// Items may cover only part of a unit's K chunks: the unnormalized (max, sum, out) state goes to the next core, which
// merges it into its own state before normalizing or passing it on.
#include <cstdint>
#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_streaming.hpp"

void kernel_main() {
    constexpr uint32_t SK = get_compile_time_arg_val(0), scale = get_compile_time_arg_val(1);
    constexpr uint32_t cb_q = get_compile_time_arg_val(2), cb_k = get_compile_time_arg_val(3), cb_v = get_compile_time_arg_val(4);
    constexpr uint32_t cb_scale = get_compile_time_arg_val(5), cb_col = get_compile_time_arg_val(6), cb_recip = get_compile_time_arg_val(7);
    constexpr uint32_t cb_qk = get_compile_time_arg_val(8), cb_out_a = get_compile_time_arg_val(9), cb_out_b = get_compile_time_arg_val(10);
    constexpr uint32_t cb_max_a = get_compile_time_arg_val(11), cb_max_b = get_compile_time_arg_val(12);
    constexpr uint32_t cb_sum_a = get_compile_time_arg_val(13), cb_sum_b = get_compile_time_arg_val(14);
    constexpr uint32_t cb_corr = get_compile_time_arg_val(15), cb_out = get_compile_time_arg_val(16), cb_ctrl = get_compile_time_arg_val(17);
    constexpr uint32_t cb_rx_max = get_compile_time_arg_val(18), cb_rx_sum = get_compile_time_arg_val(19), cb_rx_out = get_compile_time_arg_val(20);
    constexpr uint32_t SQ = 8, D = 8;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_out);
    matmul_init(cb_q, cb_k);
    init_sdpa_streaming_semaphores();
    CircularBuffer(cb_scale).wait_front(1);
    CircularBuffer(cb_ctrl).wait_front(1);

    for (uint32_t item = 0;; ++item) {
        const uint32_t n = ckernel::read_tile_value(cb_ctrl, item, 0);
        if (n == 0) break;
        const bool recv = ckernel::read_tile_value(cb_ctrl, item, 1) != 0;
        const bool send = ckernel::read_tile_value(cb_ctrl, item, 2) != 0;
        const bool plain = !recv && !send;
        AccumulatorHalf prev = {cb_sum_a, cb_max_a, cb_out_a};
        AccumulatorHalf cur = {cb_sum_b, cb_max_b, cb_out_b};
        for (uint32_t c = 0; c < n; ++c) {
            const bool first = c == 0, last = plain && c == n - 1;
            sdpa_inner_loop_step<false, SQ, SK, 0, D + 1, D, scale, 2, 4, 2, 4, false, false, false,
                cb_q, cb_k, cb_v, cb_qk, cb_scale, cb_corr, cb_col, cb_recip, cb_out>(
                prev, cur, last, first, false, 0, SK, /*reduce_trigger=*/(SK / 4 > 1));
            if (!first) {
                sdpa_cb_pop_front_out_of_line(prev.max, SQ);
                sdpa_cb_pop_front_out_of_line(prev.sum, SQ);
            }
            if (last) sdpa_cb_pop_front_out_of_line(cur.max, SQ);
            else std::swap(prev, cur);
        }
        if (plain) continue;
        sdpa_cb_pop_front_out_of_line(cb_q, SQ * (D + 1));
        // own state = prev; cur is empty
        uint32_t own_max = prev.max;
        if (recv) {
            CircularBuffer(cb_rx_max).wait_front(SQ);
            CircularBuffer(cb_rx_sum).wait_front(SQ);
            configure_single_tile_pack(cur.max);
            max_block<VectorMode::C>(prev.max, cb_rx_max, cur.max, SQ);
            auto rescale = [&](uint32_t in_max, uint32_t in_out, uint32_t in_sum, bool acc) {
                exp_packthread_tile_init<EXP_APPROX_MODE>();
                CircularBuffer(cb_corr).reserve_back(SQ);
                for (uint32_t g = 0; g < SQ / 2; ++g) {
                    sub_exp_first_col_blocks<false, scale>(in_max, cur.max, cb_corr, g, 2);
                    CircularBuffer(cb_corr).push_back(2);
                }
                PACK((llk_pack_reconfig_l1_acc(acc ? 1 : 0)));
                for (uint32_t g = 0; g < SQ / 2; ++g) {
                    // The received output (acc) is popped head pair by head pair, so it and corr are read from the front.
                    salad_correct_fused<2, D, 8>(in_out, in_sum, cb_corr, prev.out, prev.sum, acc ? 0 : g, g, g);
                    if (acc) {
                        CircularBuffer(cb_corr).pop_front(2);
                        CircularBuffer(in_out).pop_front(2 * D);
                    }
                }
                PACK((llk_pack_reconfig_l1_acc(0)));
                if (!acc) CircularBuffer(cb_corr).pop_front(SQ);
                PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
                UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
                UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
            };
            rescale(prev.max, prev.out, prev.sum, false);
            rescale(cb_rx_max, cb_rx_out, cb_rx_sum, true);
            CircularBuffer(cb_rx_max).pop_front(SQ);
            CircularBuffer(cb_rx_sum).pop_front(SQ);
            CircularBuffer(prev.max).pop_front(SQ);
            own_max = cur.max;
        }
        if (send) {
            configure_single_tile_pack(cb_out);
            const uint32_t src[3] = {own_max, prev.sum, prev.out}, cnt[3] = {SQ, SQ, SQ * D};
            for (uint32_t s = 0; s < 3; ++s) {
                copy_tile_to_dst_init_short(src[s]);
                CircularBuffer(src[s]).wait_front(cnt[s]);
                for (uint32_t t = 0; t < cnt[s]; t += 8) {
                    CircularBuffer(cb_out).reserve_back(8);
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < 8; ++i) copy_tile(src[s], t + i, i);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < 8; ++i) pack_tile(i, cb_out);
                    tile_regs_release();
                    CircularBuffer(cb_out).push_back(8);
                }
                CircularBuffer(src[s]).pop_front(cnt[s]);
            }
        } else {
            normalize_row_streaming<false, D, 8, cb_col, cb_recip, cb_out, scale>(prev.sum, prev.out, SQ);
            CircularBuffer(own_max).pop_front(SQ);
        }
    }
}
