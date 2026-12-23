// QSA sparse prefill attention, NCRISC: union of each block's selected groups, K gather, per-query mask column.
// The mask is a 9th "head_dim" tile column of K: tile[token][query] = 0 if the query selected the token's group, else
// -2^14; Q's 9th column is the identity, so Q @ K^T adds it to the scores without a mask pass in compute.
// Causality is enforced here, whatever the scorer returns: query p keeps only groups < (p + 1) // 4.
#include "models/demos/blackhole/qwen4/qsa_sparse_prefill_common.h"

constexpr uint32_t TABLE_GROUPS = 32768;
constexpr uint32_t MASK_EXP = 0x8D8D8D8D;   // 2^14

template <typename Acc>
static uint32_t build_union(uint32_t blk, uint32_t pos0, uint32_t valid, uint32_t idx_l1, uint32_t table_l1, uint32_t out_l1,
                            const Acc& uacc) {
    const uint32_t G = (pos0 + blk * 32 + 32) >> 2;
    uint32_t n = 0;
    uint32_t* const out = reinterpret_cast<uint32_t*>(out_l1);
    for (uint32_t base = 0; base < G; base += TABLE_GROUPS) {
        const uint32_t lim = (G - base < TABLE_GROUPS) ? G - base : TABLE_GROUPS;
        uint32_t* tab = reinterpret_cast<uint32_t*>(table_l1);
        for (uint32_t i = 0; i < ((lim + 7) & ~7u); i += 8) {
            tab[i] = 0; tab[i + 1] = 0; tab[i + 2] = 0; tab[i + 3] = 0;
            tab[i + 4] = 0; tab[i + 5] = 0; tab[i + 6] = 0; tab[i + 7] = 0;
        }
        const uint32_t* p = reinterpret_cast<const uint32_t*>(idx_l1);
        // Padding queries select nothing: they would pull stale keys into the union and so into the work split.
        for (uint32_t r = 0; r < 32 && blk * 32 + r < valid; ++r) {
            const uint32_t vis = (pos0 + blk * 32 + r + 1) >> 2;
            uint32_t v = vis > base ? vis - base : 0;
            if (v > lim) v = lim;
            const uint32_t bit = 1u << r;
            for (uint32_t i = 0; i < 512; ++i) {
                const uint32_t g = *p++ - base;
                if (g < v) tab[g] |= bit;
            }
        }
        for (uint32_t g = 0; g < lim; g += 4) {
            const uint32_t a = tab[g], b = tab[g + 1], c = tab[g + 2], d = tab[g + 3];
            if ((a | b | c | d) == 0) continue;
            const uint32_t m[4] = {a, b, c, d};
            for (uint32_t i = 0; i < 4; ++i) {
                if (m[i] == 0 || g + i >= lim) continue;
                uint32_t* e = out + (n % (16 * qsp::PAGE_ENT)) * 2;
                e[0] = base + g + i; e[1] = m[i];
                ++n;
                if ((n % qsp::PAGE_ENT) == 0) {
                    const uint32_t pg = n / qsp::PAGE_ENT - 1;
                    noc_async_write_page(blk * qsp::UNION_PAGES + pg, uacc, out_l1 + (pg % 16) * 4096);
                    if ((pg % 16) == 15) noc_async_write_barrier();
                }
            }
        }
    }
    if (n % qsp::PAGE_ENT) {
        const uint32_t pg = n / qsp::PAGE_ENT;
        noc_async_write_page(blk * qsp::UNION_PAGES + pg, uacc, out_l1 + (pg % 16) * 4096);
    }
    noc_async_write_barrier();
    return n;
}

void kernel_main() {
    constexpr uint32_t SK = get_compile_time_arg_val(0), BR = get_compile_time_arg_val(1), NB = get_compile_time_arg_val(2);
    constexpr uint32_t cb_k = get_compile_time_arg_val(3), cb_ctrl = get_compile_time_arg_val(4), cb_raw = get_compile_time_arg_val(5);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(6), cb_idx = get_compile_time_arg_val(7), cb_table = get_compile_time_arg_val(8);
    constexpr uint32_t max_pages = get_compile_time_arg_val(9), cores = get_compile_time_arg_val(10);
    constexpr auto kv_args = TensorAccessorArgs<11>();
    constexpr auto pt_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto ix_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    constexpr auto un_args = TensorAccessorArgs<ix_args.next_compile_time_args_offset()>();
    const uint32_t core = get_arg_val<uint32_t>(0);
    // common: kv, page table, union, B, pos0, page-table row, active pages, idx stride (1 or 4), idx[4], xy[cores], valid tokens
    const uint32_t B = get_common_arg_val<uint32_t>(3), pos0 = get_common_arg_val<uint32_t>(4);
    const uint32_t stride = get_common_arg_val<uint32_t>(7);
    const auto kacc = TensorAccessor(kv_args, get_common_arg_val<uint32_t>(0));
    const auto ptacc = TensorAccessor(pt_args, get_common_arg_val<uint32_t>(1));
    const auto uacc = TensorAccessor(un_args, get_common_arg_val<uint32_t>(2));
    volatile tt_l1_ptr uint32_t* sem_cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));

    // cb_raw: [counts, 16 B per block][K entries 2 x 4096][V entries 2 x 4096][K page table][V page table]
    const uint32_t raw = get_write_ptr(cb_raw), ent_l1 = raw + 4096, pt_l1 = raw + 4096 + 16384;
    volatile uint32_t* counts = reinterpret_cast<volatile uint32_t*>(raw);
    read_pt_row_chunked(get_common_arg_val<uint32_t>(5), ptacc, pt_l1, get_common_arg_val<uint32_t>(6));

    if (core < B) {
        const uint32_t idx_l1 = get_write_ptr(cb_idx);      // 64 KB indices + 16 entry pages, in an output CB that is idle now
        for (uint32_t r = 0; r < 32; ++r) {
            const auto ix = TensorAccessor(ix_args, get_common_arg_val<uint32_t>(8 + (stride == 4 ? (r & 3) : 0)));
            noc_async_read_page((core * 32 + r) / stride, ix, idx_l1 + r * 2048);
        }
        noc_async_read_barrier();
        const uint32_t n = build_union(core, pos0, get_common_arg_val<uint32_t>(12 + cores), idx_l1, get_write_ptr(cb_table), idx_l1 + 65536, uacc);
        const uint32_t scratch = raw + 2048;
        *reinterpret_cast<volatile uint32_t*>(scratch) = n;
        const uint32_t xy = get_common_arg_val<uint32_t>(12);
        noc_async_write(scratch, get_noc_addr(xy & 0xFFFF, xy >> 16, raw + core * 16), 16);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, get_semaphore(0)), 1);
    }
    if (core == 0) {
        noc_semaphore_wait_min(sem_cnt, B);
        for (uint32_t c = 1; c < cores; ++c) {
            const uint32_t xy = get_common_arg_val<uint32_t>(12 + c);
            noc_async_write(raw, get_noc_addr(xy & 0xFFFF, xy >> 16, raw), B * 16);
        }
        noc_async_write_barrier();
        for (uint32_t c = 1; c < cores; ++c) {
            const uint32_t xy = get_common_arg_val<uint32_t>(12 + c);
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, get_semaphore(1)), 1);
        }
        noc_async_atomic_barrier();
        *sem_go = 1;
    }
    noc_semaphore_wait_min(sem_go, 1);
    noc_async_read_barrier();
    invalidate_l1_cache();

    qsp::Plan<SK> plan;
    plan.init(counts, B, core, cores);
    cb_reserve_back(cb_ctrl, plan.n_items + 1);
    volatile uint32_t* ctl = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_ctrl));
    for (uint32_t i = 0; i <= plan.n_items; ++i, ctl += 4) {
        if (i == plan.n_items) { ctl[0] = 0; break; }
        const qsp::Item it = plan.get(i);
        ctl[0] = it.c1 - it.c0; ctl[1] = it.recv; ctl[2] = it.send;
    }
    cb_push_back(cb_ctrl, plan.n_items + 1);

    // The mask tiles of both CB halves keep constant exponents; only mantissas change per chunk.
    const uint32_t kbase = get_write_ptr(cb_k);
    for (uint32_t h = 0; h < 2; ++h) for (uint32_t j = 0; j < SK; ++j) {
        volatile uint32_t* e = reinterpret_cast<volatile uint32_t*>(kbase + (h * SK * 9 + 8 * SK + j) * qsp::TB);
        for (uint32_t w = 0; w < 16; ++w) e[w] = MASK_EXP;
    }
    uint32_t lut[16];
    for (uint32_t v = 0; v < 16; ++v) {
        lut[v] = 0;
        for (uint32_t i = 0; i < 4; ++i) if (!((v >> i) & 1)) lut[v] |= 0xC0u << (8 * i);
    }

    qsp::Gather<SK, BR, NB, true, decltype(uacc)> ga(plan, uacc);
    ga.pt = reinterpret_cast<const int32_t*>(pt_l1);
    ga.stage = get_write_ptr(cb_stage); ga.ent_l1 = ent_l1; ga.pos0 = pos0;
    for (uint32_t d = 0; d < 8; ++d) ga.bank[d] = kacc.get_noc_addr(d);
    ga.self = get_noc_addr(0);
    static qsp::Batch q[NB];
    uint32_t head = 0, tail = 0;
    ga.start_item();
    while (!ga.done || head != tail) {
        while (!ga.done && head - tail < NB) { ga.parse(q[head % NB]); ga.issue(q[head % NB], head % NB); ++head; }
        const qsp::Batch& b = q[tail % NB];
        if (b.first_of_chunk) { cb_reserve_back(cb_k, SK * 9); ga.cb_base = get_write_ptr(cb_k); }
        ga.copy(b, tail % NB);
        for (uint32_t i = 0; i < b.n_slots; ++i) {
            const uint32_t s = b.slot0 + i;
            volatile uint32_t* t = reinterpret_cast<volatile uint32_t*>(
                ga.cb_base + (8 * SK + (s >> 3)) * qsp::TB + 64 + ((s & 7) >> 2) * 512 + (s & 3) * 64);
            if (b.tail && s < 8) {
                // own tile row: query r sees tokens (r & ~3) .. r of its incomplete group (none when r % 4 == 3)
                for (uint32_t row = 0; row < 4; ++row) {
                    uint32_t m = 0;
                    for (uint32_t r = row; r < 3; ++r) m |= 1u << (s * 4 + r);
                    for (uint32_t w = 0; w < 4; ++w) {
                        t[row * 4 + w] = lut[(m >> (4 * w)) & 15];
                        t[row * 4 + w + 64] = lut[(m >> (16 + 4 * w)) & 15];
                    }
                }
            } else {
                const uint32_t m = b.masks[i];
                for (uint32_t w = 0; w < 4; ++w) {
                    const uint32_t x = lut[(m >> (4 * w)) & 15], y = lut[(m >> (16 + 4 * w)) & 15];
                    t[w] = x; t[w + 4] = x; t[w + 8] = x; t[w + 12] = x;
                    t[w + 64] = y; t[w + 68] = y; t[w + 72] = y; t[w + 76] = y;
                }
            }
        }
        ga.flush_copies();
        if (b.last_of_chunk) cb_push_back(cb_k, SK * 9);
        ++tail;
    }
    qsp::set_tag(0);
    noc_async_read_barrier();
}
