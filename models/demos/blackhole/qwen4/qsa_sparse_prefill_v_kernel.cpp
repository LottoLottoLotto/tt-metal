// QSA sparse prefill attention, BRISC: V gather, Q read, partial softmax states between cores, output write.
#include "models/demos/blackhole/qwen4/qsa_sparse_prefill_common.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp"

void kernel_main() {
    constexpr uint32_t SK = get_compile_time_arg_val(0), BR = get_compile_time_arg_val(1), NB = get_compile_time_arg_val(2);
    constexpr uint32_t cb_v = get_compile_time_arg_val(3), cb_q = get_compile_time_arg_val(4), cb_raw = get_compile_time_arg_val(5);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(6), cb_out = get_compile_time_arg_val(7);
    constexpr uint32_t cb_rx_max = get_compile_time_arg_val(8), cb_rx_sum = get_compile_time_arg_val(9), cb_rx_out = get_compile_time_arg_val(10);
    constexpr uint32_t cb_scale = get_compile_time_arg_val(11), cb_col = get_compile_time_arg_val(12);
    constexpr uint32_t max_pages = get_compile_time_arg_val(13), cores = get_compile_time_arg_val(14);
    constexpr auto kv_args = TensorAccessorArgs<15>();
    constexpr auto pt_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto un_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    constexpr auto q_args = TensorAccessorArgs<un_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr uint32_t T16 = 2048;
    const uint32_t core = get_arg_val<uint32_t>(0), next_xy = get_arg_val<uint32_t>(1);
    // common: v, page table, union, B, pos0, page-table row, active pages, q, out, state
    const uint32_t B = get_common_arg_val<uint32_t>(3), pos0 = get_common_arg_val<uint32_t>(4);
    const auto vacc = TensorAccessor(kv_args, get_common_arg_val<uint32_t>(0));
    const auto ptacc = TensorAccessor(pt_args, get_common_arg_val<uint32_t>(1));
    const auto uacc = TensorAccessor(un_args, get_common_arg_val<uint32_t>(2));
    const auto qacc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(7));
    const auto oacc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(8));
    const auto sacc = TensorAccessor(s_args, get_common_arg_val<uint32_t>(9));
    volatile tt_l1_ptr uint32_t* sem_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* sem_state = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));

    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        cb_scale, ckernel::PoolType::MAX, ckernel::ReduceDim::REDUCE_ROW, dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR>();
    generate_bcast_col_scalar(CircularBuffer(cb_col), 0x3F803F80u);

    const uint32_t raw = get_write_ptr(cb_raw), act = get_common_arg_val<uint32_t>(6);
    const uint32_t pt_l1 = raw + 4096 + 16384 + ((max_pages * 4 + 63) & ~63u);
    read_pt_row_chunked(get_common_arg_val<uint32_t>(5), ptacc, pt_l1, act);

    // Q's 9th column = identity tiles; cb_q holds exactly one item, so they stay in place.
    const uint32_t q_l1 = get_write_ptr(cb_q);
    for (uint32_t h = 0; h < 8; ++h) {
        volatile uint16_t* t = reinterpret_cast<volatile uint16_t*>(q_l1 + (h * 9 + 8) * T16);
        for (uint32_t w = 0; w < 512; ++w) reinterpret_cast<volatile uint32_t*>(t)[w] = 0;
        for (uint32_t i = 0; i < 16; ++i) { t[i * 17] = 0x3F80; t[768 + i * 17] = 0x3F80; }
    }
    noc_semaphore_wait_min(sem_go, 1);
    noc_async_read_barrier();
    invalidate_l1_cache();

    qsp::Plan<SK> plan;
    plan.init(reinterpret_cast<volatile uint32_t*>(raw), B, core, cores);

    auto finish_item = [&](const qsp::Item& it) {
        if (it.recv) {
            noc_semaphore_wait_min(sem_state, 1);
            while (!cb_pages_reservable_at_back(cb_v, 2 * SK * 8));   // cb_rx_out shares the score CB: last chunk must be done
            constexpr uint32_t cbs[3] = {cb_rx_max, cb_rx_sum, cb_rx_out}, n[3] = {8, 8, 64};
            uint32_t pg = core * qsp::STATE_TILES;
            qsp::set_tag(10);
            for (uint32_t c = 0; c < 3; ++c) {
                cb_reserve_back(cbs[c], n[c]);
                const uint32_t l1 = get_write_ptr(cbs[c]);
                for (uint32_t i = 0; i < n[c]; ++i, ++pg) {
                    const uint64_t a = sacc.get_noc_addr(pg);
                    qsp::set_src(a); qsp::rd((uint32_t)a, l1 + i * T16, T16);
                }
            }
            qsp::wait_tag(10);
            for (uint32_t c = 0; c < 3; ++c) cb_push_back(cbs[c], n[c]);
        }
        const uint32_t blk = it.unit % B, kvh = it.unit / B;
        const uint32_t rows = it.send ? qsp::STATE_TILES / 8 : 8;
        for (uint32_t r = 0; r < rows; ++r) {
            cb_wait_front(cb_out, 8);
            const uint32_t l1 = get_read_ptr(cb_out);
            for (uint32_t d = 0; d < 8; ++d) {
                if (it.send) noc_async_write_page((core + 1) * qsp::STATE_TILES + r * 8 + d, sacc, l1 + d * T16);
                else noc_async_write_page(((kvh * 8 + r) * B + blk) * 8 + d, oacc, l1 + d * T16);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 8);
        }
        if (it.send) {
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(next_xy & 0xFFFF, next_xy >> 16, get_semaphore(2)), 1);
        }
    };
    auto read_q = [&](const qsp::Item& it) {
        const uint32_t blk = it.unit % B, kvh = it.unit / B;
        cb_reserve_back(cb_q, 72);
        qsp::set_tag(10);
        for (uint32_t h = 0; h < 8; ++h) for (uint32_t d = 0; d < 8; ++d) {
            const uint64_t a = qacc.get_noc_addr(((kvh * 8 + h) * B + blk) * 8 + d);
            qsp::set_src(a); qsp::rd((uint32_t)a, q_l1 + (h * 9 + d) * T16, T16);
        }
        qsp::wait_tag(10);
        cb_push_back(cb_q, 72);
    };

    qsp::Gather<SK, BR, NB, false, decltype(uacc)> ga(plan, uacc);
    ga.pt = reinterpret_cast<const int32_t*>(pt_l1);
    ga.stage = get_write_ptr(cb_stage); ga.ent_l1 = raw + 4096 + 8192; ga.pos0 = pos0;
    for (uint32_t d = 0; d < 8; ++d) ga.bank[d] = vacc.get_noc_addr(d);
    ga.self = get_noc_addr(0);
    static qsp::Batch q[NB];
    uint32_t head = 0, tail = 0;
    ga.start_item();
    while (!ga.done || head != tail) {
        while (!ga.done && head - tail < NB) { ga.parse(q[head % NB]); ga.issue(q[head % NB], head % NB); ++head; }
        const qsp::Batch& b = q[tail % NB];
        if (b.first_of_item) {
            if (b.item > 0) finish_item(plan.get(b.item - 1));
            read_q(plan.get(b.item));
        }
        if (b.first_of_chunk) { cb_reserve_back(cb_v, SK * 8); ga.cb_base = get_write_ptr(cb_v); }
        ga.copy(b, tail % NB);
        ga.flush_copies();
        if (b.last_of_chunk) cb_push_back(cb_v, SK * 8);
        ++tail;
    }
    if (plan.n_items) finish_item(plan.get(plan.n_items - 1));
    qsp::set_tag(0);
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
