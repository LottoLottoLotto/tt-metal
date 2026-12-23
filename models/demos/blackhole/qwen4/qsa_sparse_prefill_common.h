// QSA sparse prefill attention: shared data-movement code (NCRISC = K + mask + union, BRISC = V + Q + output).
// Work unit = (KV head, 32-query block), 8 Q heads. Its K sequence is [own 32-token tile row][union of the 32 queries'
// selected 4-token groups, ascending], packed 8 groups per 32-token tile row and cut into K chunks of SK tile rows.
// Touched KV tile rows are read whole from the paged BFP8 cache (DRAM serves about one request per 21 cycles and bank,
// so 64 B reads are 10x too slow) and the chosen groups are copied inside L1 by the NoC.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "models/demos/blackhole/qwen4/qsa_e4m3_common.h"

namespace qsp {
constexpr uint32_t TB = 1088;             // BFP8 tile
constexpr uint32_t DT = 8;                // head_dim tiles (= DRAM banks: tile column d always sits in bank d)
constexpr uint32_t HEADS = 8;             // Q heads per KV head
constexpr uint32_t PAGE_ENT = 512;        // {group, query mask} entries per 4096 B union page
constexpr uint32_t UNION_PAGES = 32;      // per block: 32 queries x 512 groups = 16,384 entries at most
constexpr uint32_t STATE_TILES = 80;      // max 8, sum 8, out 64
constexpr uint32_t MAX_SLOTS = 32;

inline __attribute__((always_inline)) void rd(uint32_t src, uint32_t dst, uint32_t len) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, dst);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, src);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, len);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
    noc_reads_num_issued[noc_index] += 1;
}
inline void set_src(uint64_t a) { ncrisc_noc_read_set_state<DM_DEDICATED_NOC, false, false>(noc_index, read_cmd_buf, a); }
inline void set_tag(uint32_t t) { ncrisc_noc_set_transaction_id(noc_index, read_cmd_buf, t); }
inline void wait_tag(uint32_t t) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));   // the last request must have left the command buffer
    while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, t));
    invalidate_l1_cache();
}

struct Item { uint32_t unit, c0, c1; bool recv, send; };

// Contiguous share [T*c/N, T*(c+1)/N) of all K chunks. Execution order: the piece handed to the next core first,
// the piece that needs the previous core's state last.
template <uint32_t SK>
struct Plan {
    static constexpr uint32_t CS = SK * 8;   // slots (groups) per K chunk
    const volatile uint32_t* counts;
    uint32_t B, u0, u1, lo, hi, base0, n_items, last_start;
    uint32_t chunks(uint32_t u) const { return (8 + counts[(u % B) * 4] + CS - 1) / CS; }
    void init(const volatile uint32_t* cnt, uint32_t blocks, uint32_t core, uint32_t cores) {
        counts = cnt; B = blocks;
        uint32_t half = 0;
        for (uint32_t b = 0; b < B; ++b) half += chunks(b);
        const uint32_t T = 2 * half;
        n_items = 0;
        if (cores > T) cores = T;            // no empty core inside a chain of state hand-offs
        if (core >= cores) return;
        lo = T * core / cores; hi = T * (core + 1) / cores;
        uint32_t s = 0;
        for (uint32_t u = 0; u < 2 * B; ++u) {
            const uint32_t n = chunks(u);
            if (s < hi && s + n > lo) {
                if (n_items == 0) { u0 = u; base0 = s; }
                u1 = u; last_start = s; ++n_items;
            }
            s += n;
        }
    }
    Item get(uint32_t k) const {             // k-th in execution order
        uint32_t u = (n_items == 1) ? u0 : (k == 0 ? u1 : (k == n_items - 1 ? u0 : u0 + k));
        uint32_t s = base0;
        for (uint32_t v = u0; v < u; ++v) s += chunks(v);
        const uint32_t n = chunks(u);
        Item it;
        it.unit = u;
        it.c0 = lo > s ? lo - s : 0;
        it.c1 = hi < s + n ? hi - s : n;
        it.recv = it.c0 > 0; it.send = it.c1 < n;
        return it;
    }
};

struct Run { uint16_t stage_row, src, dst, len; uint8_t row, sw, dw, n; };
struct Batch {
    uint32_t n_runs, n_slots, slot0, n_rows, row_id[8];
    uint32_t masks[MAX_SLOTS];
    Run runs[MAX_SLOTS];
    uint8_t item, first_of_item, first_of_chunk, last_of_chunk, tail;
};

template <uint32_t SK, uint32_t BR, uint32_t NB, bool IS_K, typename UnionAcc>
struct Gather {
    static constexpr uint32_t CS = SK * 8;
    static constexpr uint32_t STAGE_ROW = DT * TB;
    Plan<SK>& plan;
    const UnionAcc& uacc;
    const int32_t* pt;
    uint32_t cb, stage, ent_l1, pos0;
    uint64_t bank[DT];
    uint64_t self;
    // cursor
    uint32_t k = 0, chunk = 0, slot = 0, page = 0xFFFFFFFF, U = 0;
    Item it;
    bool done = false;
    uint32_t cb_base = 0;

    Gather(Plan<SK>& p, const UnionAcc& u) : plan(p), uacc(u) {}
    void start_item() {
        if (page != 0xFFFFFFFF) { wait_tag(8); wait_tag(9); }   // an unused prefetch must not land on the next item's page
        if (k >= plan.n_items) { done = true; return; }
        it = plan.get(k);
        U = plan.counts[(it.unit % plan.B) * 4];
        chunk = it.c0; slot = 0; page = 0xFFFFFFFF;
    }
    // Entry pages: two halves; the next page is fetched while the current one is consumed (tags 8, 9).
    const uint32_t* entry(uint32_t e) {
        const uint32_t p = e / PAGE_ENT, blk = it.unit % plan.B;
        if (p != page) {
            if (page == 0xFFFFFFFF || p != page + 1) fetch(blk, p);
            wait_tag(8 + (p & 1));
            page = p;
            if ((p + 1) * PAGE_ENT < U) fetch(blk, p + 1);
        }
        return reinterpret_cast<const uint32_t*>(ent_l1 + (p & 1) * 4096) + (e % PAGE_ENT) * 2;
    }
    void fetch(uint32_t blk, uint32_t p) {
        const uint64_t a = uacc.get_noc_addr(blk * UNION_PAGES + p);
        set_tag(8 + (p & 1)); set_src(a);
        rd((uint32_t)a, ent_l1 + (p & 1) * 4096, 4096);
    }
    void parse(Batch& b) {
        const uint32_t blk = it.unit % plan.B, kvh = it.unit / plan.B;
        const uint32_t tail_g = (pos0 >> 2) + blk * 8;
        b.item = k; b.first_of_chunk = (slot == 0); b.first_of_item = (slot == 0 && chunk == it.c0);
        b.n_runs = 0; b.n_slots = 0; b.slot0 = slot; b.n_rows = 0;
        b.tail = (chunk == 0 && slot == 0);
        uint32_t cur_row = 0xFFFFFFFF, prev_g = 0xFFFFFFF0;
        while (slot < CS && b.n_slots < MAX_SLOTS) {
            const uint32_t s = chunk * CS + slot;
            uint32_t g, m;
            if (s < 8) { g = tail_g + s; m = 0; }
            else if (s - 8 < U) { const uint32_t* e = entry(s - 8); g = e[0]; m = e[1]; }
            else { g = (prev_g == 0xFFFFFFF0) ? tail_g : prev_g; m = 0; }   // padding: any valid group, fully masked
            const uint32_t row = g >> 3;
            if (row != cur_row) {
                if (b.n_rows == BR) break;
                b.row_id[b.n_rows++] = (((uint32_t)pt[g >> 4] * 2 + kvh) * 2 + (row & 1));
                cur_row = row;
                prev_g = 0xFFFFFFF0;
            }
            b.masks[b.n_slots] = m;
            const uint32_t di = slot & 7, gi = g & 7;
            if (g == prev_g + 1 && (gi & 3) && (di & 3)) {
                Run& r = b.runs[b.n_runs - 1];
                r.len += 64; r.n += 1;
            } else {
                Run& r = b.runs[b.n_runs++];
                r.stage_row = b.n_rows - 1;
                r.src = 64 + (gi >> 2) * 512 + (gi & 3) * 64;
                r.dst = 64 + (di >> 2) * 512 + (di & 3) * 64;
                r.sw = (gi >> 2) * 8 + (gi & 3); r.dw = (di >> 2) * 8 + (di & 3);
                r.len = 64; r.n = 1; r.row = slot >> 3;
            }
            prev_g = g;
            ++slot; ++b.n_slots;
        }
        b.last_of_chunk = (slot == CS);
        if (b.last_of_chunk) {
            slot = 0;
            if (++chunk == it.c1) { ++k; start_item(); }
        }
    }
    void issue(const Batch& b, uint32_t ring) {
        set_tag(1 + ring);
        const uint32_t st = stage + ring * BR * STAGE_ROW;
        for (uint32_t d = 0; d < DT; ++d) {
            set_src(bank[d]);
            const uint32_t lo = (uint32_t)bank[d];
            for (uint32_t r = 0; r < b.n_rows; ++r) rd(lo + b.row_id[r] * TB, st + (r * DT + d) * TB, TB);
        }
    }
    static uint32_t tile_of(uint32_t row, uint32_t d) { return IS_K ? d * SK + row : row * DT + d; }
    void copy(const Batch& b, uint32_t ring) {
        wait_tag(1 + ring);
        const uint32_t st = stage + ring * BR * STAGE_ROW, cbp = cb_base;
        set_src(self);
        for (uint32_t d = 0; d < DT; ++d) {
            if ((d & 3) == 0) set_tag(6 + (d >> 2));      // <= 255 requests in flight per tag
            for (uint32_t i = 0; i < b.n_runs; ++i) {
                const Run& r = b.runs[i];
                const uint32_t s = st + (r.stage_row * DT + d) * TB + r.src;
                const uint32_t t = cbp + tile_of(r.row, d) * TB + r.dst;
                rd(s, t, r.len);
                rd(s + 256, t + 256, r.len);
            }
        }
        for (uint32_t i = 0; i < b.n_runs; ++i) {         // shared exponents: 4 bytes per group and face
            const Run& r = b.runs[i];
            for (uint32_t d = 0; d < DT; ++d) {
                const uint32_t* s = reinterpret_cast<const uint32_t*>(st + (r.stage_row * DT + d) * TB) + r.sw;
                volatile uint32_t* t = reinterpret_cast<volatile uint32_t*>(cbp + tile_of(r.row, d) * TB) + r.dw;
                for (uint32_t n = 0; n < r.n; ++n) { t[n] = s[n]; t[n + 4] = s[n + 4]; }
            }
        }
    }
    void flush_copies() { wait_tag(6); wait_tag(7); }
};
}  // namespace qsp
