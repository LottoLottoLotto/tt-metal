// QSA prefill selection, exact step (both data-movement RISCs, rows split between them).
// In: per query the 1,024 best groups by BF16 score, best first (stock topk_large_indices), and all scores in FP32 tiles.
// Out: the exact top 512 by (FP32 score descending, group id ascending), order of the ids unspecified.
// BF16 packing is monotone and moves a score by less than one BF16 ulp. With t = FP32 score of candidate 511 and a margin of
// 2 ulp, every candidate ranked above the first score > t + 2 ulp (walking up) is in, everything from the first score
// < t - 2 ulp (walking down) on is out; only the window between is ranked, by quickselect. If the walk down reaches the end of the list,
// the candidates may be incomplete: the row is then selected from all of its FP32 scores (counted in stats).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t K = 1024, KEEP = 512, NONE = 0xFFFFFFFF, MARGIN = 2u << 16, STEP = 32;

template <typename Acc>
static inline uint64_t score_addr(const Acc& fa, uint32_t row, uint32_t g, uint32_t wt) {
    const uint32_t r = row & 31, c = g & 31;
    return fa.get_noc_addr((row >> 5) * wt + (g >> 5), (((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16) * 4);
}

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr auto i_args = TensorAccessorArgs<1>();
    constexpr auto f_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<f_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const uint32_t start = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1), worker = get_arg_val<uint32_t>(2);
    const auto ia = TensorAccessor(i_args, get_common_arg_val<uint32_t>(0));
    const auto fa = TensorAccessor(f_args, get_common_arg_val<uint32_t>(1));
    const auto oa = TensorAccessor(o_args, get_common_arg_val<uint32_t>(2));
    const auto sa = TensorAccessor(s_args, get_common_arg_val<uint32_t>(3));
    const uint32_t wt = get_common_arg_val<uint32_t>(4), pos0 = get_common_arg_val<uint32_t>(5);
    // cb: [candidates 4096][output 2048][64 B score lines, 64][window ids 4096][window scores 4096][stats 64]
    const uint32_t l1 = get_write_ptr(cb), out_l1 = l1 + 4096, line = out_l1 + 2048, stats_l1 = line + 4096 + 8192;
    volatile uint32_t* idx = reinterpret_cast<volatile uint32_t*>(l1);
    volatile uint32_t* out = reinterpret_cast<volatile uint32_t*>(out_l1);
    uint32_t* wid = reinterpret_cast<uint32_t*>(line + 4096);
    uint32_t* wsc = reinterpret_cast<uint32_t*>(line + 8192);
    uint32_t fallbacks = 0, max_window = 0;

    // Keep wid/wsc[0..n) sorted by (score desc, id asc), at most cap entries.
    auto insert = [&](uint32_t& n, uint32_t cap, uint32_t g, uint32_t s) {
        if (n == cap) {
            if (cap == 0 || s < wsc[n - 1] || (s == wsc[n - 1] && g > wid[n - 1])) return;
            --n;
        }
        uint32_t p = n++;
        while (p > 0 && (wsc[p - 1] < s || (wsc[p - 1] == s && wid[p - 1] > g))) { wsc[p] = wsc[p - 1]; wid[p] = wid[p - 1]; --p; }
        wsc[p] = s; wid[p] = g;
    };
    auto before = [&](uint32_t sa, uint32_t ga, uint32_t sb, uint32_t gb) { return sa > sb || (sa == sb && ga < gb); };
    // Move the `need` best of wid/wsc[0..n) to the front.
    auto select = [&](uint32_t n, uint32_t need) {
        uint32_t lo = 0, hi = n;                       // the boundary lies in [lo, hi)
        while (hi - lo > 1 && need > lo && need < hi) {
            const uint32_t mid = lo + (hi - lo) / 2, ps = wsc[mid], pg = wid[mid];
            wsc[mid] = wsc[hi - 1]; wid[mid] = wid[hi - 1];
            uint32_t p = lo;
            for (uint32_t i = lo; i < hi - 1; ++i) {
                const uint32_t si = wsc[i], gi = wid[i];
                if (before(si, gi, ps, pg)) { wsc[i] = wsc[p]; wid[i] = wid[p]; wsc[p] = si; wid[p] = gi; ++p; }
            }
            wsc[hi - 1] = wsc[p]; wid[hi - 1] = wid[p]; wsc[p] = ps; wid[p] = pg;
            if (need == p || need == p + 1) break;
            if (need < p) hi = p; else lo = p + 1;
        }
    };
    // FP32 scores of candidates [a, b), b - a <= STEP, into score lines at `base`; one read per candidate.
    auto fetch = [&](uint32_t row, uint32_t a, uint32_t b, uint32_t base) {
        for (uint32_t i = a; i < b; ++i) if (idx[i] != NONE) noc_async_read(score_addr(fa, row, idx[i], wt), line + (base + i - a) * 64, 64);
        noc_async_read_barrier();
    };
    auto value = [&](uint32_t i, uint32_t slot) {
        return reinterpret_cast<volatile uint32_t*>(line + slot * 64)[idx[i] & 15] & 0x7FFFFFFFu;      // scores are >= 0
    };

    for (uint32_t row = start; row < start + count; ++row) {
        noc_async_read_page(row, ia, l1);
        noc_async_read_barrier();
        const uint32_t vis = (pos0 + row + 1) >> 2;
        // First lines: ranks [480, 544).
        fetch(row, KEEP - STEP, KEEP, 0);
        fetch(row, KEEP, KEEP + STEP, STEP);
        const uint32_t t = value(KEEP - 1, STEP - 1);
        const uint32_t hi = t + MARGIN, lo = t > MARGIN ? t - MARGIN : 0;
        uint32_t n = 0, end = KEEP, first = 0;
        bool open = true, complete = false;
        for (uint32_t b = KEEP, step = 0; open && b < K; b += STEP, ++step) {       // walk down
            if (step) fetch(row, b, b + STEP, STEP);
            for (uint32_t i = b; i < b + STEP; ++i) {
                if (idx[i] == NONE) { open = false; complete = true; break; }
                const uint32_t s = value(i, STEP + i - b);
                if (s < lo) { open = false; complete = true; break; }
                wsc[n] = s; wid[n++] = idx[i];
            }
        }
        if (complete) {
            open = true;
            for (uint32_t b = KEEP, step = 0; open && b > 0; b -= STEP, ++step) {   // walk up
                if (step) fetch(row, b - STEP, b, 0);
                for (uint32_t i = b; i-- > b - STEP;) {
                    const uint32_t s = value(i, i - (b - STEP));
                    if (s > hi) { first = i + 1; open = false; break; }
                    wsc[n] = s; wid[n++] = idx[i];             // at most K entries: every candidate enters once
                }
            }
        }
        if (n > max_window) max_window = n;
        if (complete) {
            select(n, KEEP - first);
            for (uint32_t i = 0; i < first; ++i) out[i] = idx[i];
            for (uint32_t i = first; i < KEEP; ++i) out[i] = wid[i - first];
        } else {
            ++fallbacks;
            n = 0;
            for (uint32_t g = 0; g < vis; g += 16 * 64) {
                const uint32_t e = vis - g < 1024 ? vis - g : 1024;
                for (uint32_t c = 0; c < e; c += 16) noc_async_read(score_addr(fa, row, g + c, wt), line + (c >> 4) * 64, 64);
                noc_async_read_barrier();
                const volatile uint32_t* s = reinterpret_cast<volatile uint32_t*>(line);
                for (uint32_t c = 0; c < e; ++c) insert(n, KEEP, g + c, s[c] & 0x7FFFFFFFu);
            }
            for (uint32_t i = 0; i < KEEP; ++i) out[i] = i < n ? wid[i] : NONE;
        }
        noc_async_write_page(row, oa, out_l1);
        noc_async_write_barrier();
    }
    volatile uint32_t* st = reinterpret_cast<volatile uint32_t*>(stats_l1);
    st[0] = fallbacks; st[1] = max_window;
    noc_async_write_page(worker, sa, stats_l1);
    noc_async_write_barrier();
}
