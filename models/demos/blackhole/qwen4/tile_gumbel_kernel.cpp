// SPDX-License-Identifier: Apache-2.0
// Exact integer Q12.20 / Q8.24 on-device Gumbel-max sampler over DRAM BF16 TILE logits (rows <= 2).
// Bit-identical to Python Stage 1 `sampled_mtp.py` (`gumbel_exact_spec.h`).
//
// 110 cores x 2 RISCs (220 workers) scan contiguous tile ranges of `logits` (and matching 64-B pages
// of `[7760, 32]` uint16 `pen_table` when penalties are active), maintain a local top-K_keep per row
// (K_keep <= 64, ordered by (val_q20 desc, tid asc)), and gather to Core 0 BRISC.
// Core 0 BRISC merges the global top-K_keep, runs exact top_k / temp / min_p / top_p / gumbel_q24
// argmax, and writes `rows` uint32 token IDs to `out`.
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)

static constexpr uint32_t kMaxK = 64u;

static constexpr uint64_t GUMBEL_C0 = 0x9E3779B97F4A7C15ULL;
static constexpr uint64_t GUMBEL_C1 = 0xBF58476D1CE4E5B9ULL;
static constexpr uint64_t GUMBEL_C2 = 0x94D049BB133111EBULL;
static constexpr int32_t  GUMBEL_LN2_Q24 = 11629080;
static constexpr int32_t  GUMBEL_INV_LN2_Q24 = 24204406;

static const int32_t GUMBEL_LN_LUT[257] = {
0, 65408, 130563, 195465, 260117, 324521, 388679, 452592, 516263, 579693, 642884, 705838, 768556, 831042, 893295, 955318, 1017112, 1078680, 1140023, 1201142, 1262040, 1322717, 1383175, 1443417, 1503443, 1563254, 1622854, 1682242, 1741421, 1800392, 1859157, 1917716, 1976071, 2034225, 2092177, 2149930, 2207485, 2264843, 2322006, 2378974, 2435750, 2492334, 2548728, 2604933, 2660951, 2716782, 2772428, 2827890, 2883169, 2938267, 2993184, 3047922, 3102482, 3156865, 3211073, 3265106, 3318965, 3372652, 3426168, 3479514, 3532691, 3585699, 3638541, 3691217, 3743728, 3796075, 3848259, 3900281, 3952143, 4003845, 4055388, 4106773, 4158001, 4209073, 4259990, 4310753, 4361364, 4411821, 4462128, 4512284, 4562291, 4612149, 4661859, 4711422, 4760840, 4810112, 4859240, 4908225, 4957067, 5005767, 5054326, 5102746, 5151025, 5199167, 5247170, 5295037, 5342767, 5390362, 5437822, 5485149, 5532342, 5579403, 5626332, 5673131, 5719799, 5766338, 5812748, 5859030, 5905184, 5951213, 5997115, 6042892, 6088544, 6134072, 6179477, 6224760, 6269921, 6314960, 6359879, 6404678, 6449358, 6493919, 6538362, 6582688, 6626896, 6670989, 6714966, 6758828, 6802576, 6846210, 6889730, 6933138, 6976434, 7019619, 7062693, 7105656, 7148510, 7191254, 7233890, 7276418, 7318838, 7361152, 7403359, 7445460, 7487455, 7529346, 7571132, 7612815, 7654394, 7695870, 7737245, 7778517, 7819688, 7860758, 7901728, 7942599, 7983370, 8024042, 8064615, 8105091, 8145469, 8185751, 8225936, 8266025, 8306018, 8345917, 8385720, 8425430, 8465045, 8504567, 8543997, 8583334, 8622579, 8661732, 8700794, 8739766, 8778647, 8817438, 8856140, 8894753, 8933277, 8971713, 9010061, 9048321, 9086495, 9124581, 9162582, 9200496, 9238326, 9276070, 9313729, 9351304, 9388795, 9426202, 9463527, 9500768, 9537927, 9575003, 9611998, 9648912, 9685745, 9722496, 9759168, 9795760, 9832271, 9868704, 9905058, 9941333, 9977530, 10013648, 10049690, 10085654, 10121541, 10157351, 10193086, 10228744, 10264327, 10299834, 10335266, 10370624, 10405907, 10441117, 10476252, 10511314, 10546303, 10581219, 10616063, 10650835, 10685534, 10720162, 10754719, 10789204, 10823619, 10857963, 10892237, 10926442, 10960577, 10994642, 11028638, 11062566, 11096425, 11130216, 11163939, 11197595, 11231183, 11264704, 11298158, 11331545, 11364866, 11398122, 11431311, 11464435, 11497493, 11530487, 11563416, 11596280, 11629080
};

static const uint32_t GUMBEL_EXP_LUT[257] = {
16777216, 16731851, 16686609, 16641490, 16596492, 16551616, 16506861, 16462228, 16417715, 16373322, 16329050, 16284897, 16240863, 16196949, 16153153, 16109476, 16065917, 16022476, 15979152, 15935945, 15892855, 15849882, 15807025, 15764283, 15721658, 15679147, 15636752, 15594471, 15552304, 15510252, 15468313, 15426487, 15384775, 15343175, 15301688, 15260313, 15219050, 15177899, 15136859, 15095929, 15055111, 15014403, 14973805, 14933316, 14892937, 14852668, 14812507, 14772455, 14732511, 14692675, 14652947, 14613326, 14573813, 14534406, 14495106, 14455912, 14416824, 14377841, 14338964, 14300193, 14261526, 14222963, 14184505, 14146151, 14107901, 14069754, 14031710, 13993769, 13955931, 13918195, 13880561, 13843028, 13805598, 13768268, 13731039, 13693911, 13656884, 13619956, 13583129, 13546401, 13509772, 13473242, 13436812, 13400479, 13364245, 13328109, 13292070, 13256129, 13220286, 13184539, 13148888, 13113335, 13077877, 13042515, 13007249, 12972078, 12937002, 12902021, 12867135, 12832343, 12797645, 12763041, 12728530, 12694113, 12659789, 12625557, 12591419, 12557372, 12523418, 12489555, 12455784, 12422104, 12388516, 12355018, 12321610, 12288294, 12255067, 12221930, 12188882, 12155924, 12123055, 12090275, 12057584, 12024981, 11992466, 11960039, 11927700, 11895448, 11863283, 11831206, 11799215, 11767310, 11735492, 11703760, 11672114, 11640553, 11609078, 11577687, 11546382, 11515161, 11484025, 11452973, 11422004, 11391120, 11360319, 11329601, 11298967, 11268415, 11237946, 11207559, 11177254, 11147032, 11116891, 11086831, 11056853, 11026956, 10997140, 10967404, 10937749, 10908174, 10878679, 10849263, 10819928, 10790671, 10761494, 10732395, 10703375, 10674434, 10645571, 10616786, 10588079, 10559449, 10530897, 10502422, 10474024, 10445703, 10417458, 10389290, 10361198, 10333182, 10305242, 10277377, 10249587, 10221873, 10194234, 10166669, 10139179, 10111763, 10084422, 10057154, 10029960, 10002839, 9975792, 9948818, 9921917, 9895089, 9868333, 9841650, 9815039, 9788499, 9762032, 9735636, 9709311, 9683058, 9656875, 9630764, 9604722, 9578752, 9552851, 9527021, 9501261, 9475570, 9449948, 9424396, 9398913, 9373499, 9348154, 9322877, 9297668, 9272528, 9247455, 9222451, 9197514, 9172644, 9147842, 9123107, 9098438, 9073837, 9049301, 9024833, 9000430, 8976093, 8951823, 8927617, 8903477, 8879403, 8855394, 8831449, 8807569, 8783754, 8760003, 8736317, 8712694, 8689136, 8665641, 8642209, 8618841, 8595536, 8572295, 8549116, 8525999, 8502945, 8479954, 8457025, 8434157, 8411352, 8388608
};

static inline int32_t bf16_to_q20(uint16_t bf16) {
    const uint32_t sign = (bf16 >> 15) & 1u;
    const uint32_t exp  = (bf16 >> 7) & 0xFFu;
    const uint32_t mant = bf16 & 0x7Fu;
    if (exp == 0u) return 0;
    if (exp == 0xFFu) return sign ? -0x7FFFFFFF : 0x7FFFFFFF;
    const uint32_t full_m = (1u << 23) | (mant << 16);
    const int32_t shift = int32_t(exp) - 130;
    uint32_t mag;
    if (shift >= 8) {
        mag = 0x7FFFFFFFu;
    } else if (shift >= 0) {
        const uint64_t m64 = uint64_t(full_m) << shift;
        mag = (m64 > 0x7FFFFFFFULL) ? 0x7FFFFFFFu : uint32_t(m64);
    } else if (shift > -25) {
        mag = full_m >> (-shift);
    } else {
        mag = 0u;
    }
    return sign ? -int32_t(mag) : int32_t(mag);
}

static inline uint32_t splitmix64_u32(uint64_t seed, uint64_t pos, uint64_t token_id) {
    uint64_t z = seed * GUMBEL_C0 + pos * GUMBEL_C1 + token_id * GUMBEL_C2;
    z = (z ^ (z >> 30)) * GUMBEL_C1;
    z = (z ^ (z >> 27)) * GUMBEL_C2;
    z = z ^ (z >> 31);
    return uint32_t(z >> 32);
}

static inline int32_t ln_q24_from_pos_u64(uint64_t x, int32_t frac_bits) {
    int32_t k = 63 - __builtin_clzll(x);
    uint64_t m = (k >= 24) ? (x >> (k - 24)) : (x << (24 - k));
    uint32_t rem = uint32_t(m - (1ULL << 24));
    uint32_t idx = (rem >> 16) & 0xFFu;
    uint32_t frac = rem & 0xFFFFu;
    int64_t diff = int64_t(GUMBEL_LN_LUT[idx + 1] - GUMBEL_LN_LUT[idx]);
    int32_t ln_m = GUMBEL_LN_LUT[idx] + int32_t((diff * int64_t(frac)) >> 16);
    return (k - frac_bits) * GUMBEL_LN2_Q24 + ln_m;
}

static inline int32_t gumbel_q24(uint64_t seed, uint64_t pos, uint64_t token_id) {
    uint32_t r = splitmix64_u32(seed, pos, token_id);
    uint64_t u33 = (uint64_t(r) << 1) | 1ULL;
    if (r >= 0xFC000000u) {
        uint64_t v33 = (1ULL << 33) - u33;
        uint64_t v_q40  = v33 << 7;
        uint64_t v2_q40 = (v33 * v33) >> 26;
        uint64_t v3_q40 = (v2_q40 * v33) >> 33;
        uint64_t v4_q40 = (v3_q40 * v33) >> 33;
        uint64_t neg_ln_u_q40 = v_q40 + (v2_q40 >> 1) + (v3_q40 / 3ULL) + (v4_q40 >> 2);
        return -ln_q24_from_pos_u64(neg_ln_u_q40, 40);
    }
    int32_t neg_ln_u = -ln_q24_from_pos_u64(u33, 33);
    return -ln_q24_from_pos_u64(uint64_t(neg_ln_u), 24);
}

static inline uint32_t exp_neg_q24(int64_t s_q24) {
    if (s_q24 >= 0) return (1u << 24);
    int64_t x = -s_q24;
    int64_t k = (x * int64_t(GUMBEL_INV_LN2_Q24)) >> 48;
    if (k >= 24) return 0u;
    int64_t rem = x - k * int64_t(GUMBEL_LN2_Q24);
    if (rem < 0) {
        k -= 1;
        rem += int64_t(GUMBEL_LN2_Q24);
    } else if (rem >= int64_t(GUMBEL_LN2_Q24)) {
        k += 1;
        rem -= int64_t(GUMBEL_LN2_Q24);
    }
    if (k >= 24) return 0u;
    if (k < 0) return (1u << 24);
    int64_t t_q24 = (rem * int64_t(GUMBEL_INV_LN2_Q24)) >> 24;
    if (t_q24 >= (1LL << 24)) t_q24 = (1LL << 24) - 1;
    uint32_t idx = uint32_t((t_q24 >> 16) & 0xFF);
    uint32_t frac = uint32_t(t_q24 & 0xFFFF);
    int64_t d = int64_t(GUMBEL_EXP_LUT[idx + 1]) - int64_t(GUMBEL_EXP_LUT[idx]);
    uint32_t e_frac = uint32_t(int64_t(GUMBEL_EXP_LUT[idx]) + ((d * int64_t(frac)) >> 16));
    return e_frac >> uint32_t(k);
}

static inline bool cand_better(int32_t v_a, uint32_t id_a, int32_t v_b, uint32_t id_b) {
    return (v_a > v_b) || (v_a == v_b && id_a < id_b);
}

static inline void topk_insert(int32_t* vals, uint32_t* ids, uint32_t& cnt, uint32_t cap, int32_t v, uint32_t tid) {
    if (cnt == cap && !cand_better(v, tid, vals[cap - 1], ids[cap - 1])) {
        return;
    }
    uint32_t pos = (cnt < cap) ? cnt++ : (cap - 1);
    while (pos > 0 && cand_better(v, tid, vals[pos - 1], ids[pos - 1])) {
        vals[pos] = vals[pos - 1];
        ids[pos] = ids[pos - 1];
        --pos;
    }
    vals[pos] = v;
    ids[pos] = tid;
}

#endif  // COMPILE_FOR_BRISC || COMPILE_FOR_NCRISC

void kernel_main() {
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr uint32_t tiles = get_named_compile_time_arg_val("tiles");
    constexpr uint32_t vocab_limit = get_named_compile_time_arg_val("vocab_limit");
    constexpr uint32_t workers = get_named_compile_time_arg_val("workers");
    constexpr uint32_t gather_x = get_named_compile_time_arg_val("gather_x");
    constexpr uint32_t gather_y = get_named_compile_time_arg_val("gather_y");
    constexpr uint32_t k_keep = get_named_compile_time_arg_val("k_keep");  // <= 64
    constexpr uint32_t slot_bytes = rows * k_keep * 8u;
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t lane = 0;
#else
    constexpr uint32_t lane = 1;
#endif
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t worker = core * 2 + lane;
    const uint32_t first = worker * tiles / workers;
    const uint32_t last = (worker + 1) * tiles / workers;
    const uint32_t n_tiles = last - first;

    const uint32_t buf = get_write_ptr(lane);     // CB 0 (BRISC) / CB 1 (NCRISC): logits (128B/tile) + pen (64B/tile) + params (64B)
    const uint32_t slots = get_write_ptr(2);      // CB 2: gather slots on core 0 (workers * slot_bytes)

    const uint32_t params_l1 = buf + n_tiles * 192u;
    const uint32_t pen_l1    = buf + n_tiles * 128u;

    const auto params_acc = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(1), 64);
    noc_async_read(get_noc_addr(0, params_acc), params_l1, 64);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* prm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(params_l1);
    const uint32_t seed_lo     = prm[0];
    const uint32_t seed_hi     = prm[1];
    const uint32_t pos0_param  = prm[2];
    const uint32_t inv_t_q16   = prm[3];
    const uint32_t top_k_param = prm[4];
    const uint32_t top_p_q24   = prm[5];
    const uint32_t min_p_q24   = prm[6];
    const int32_t  pres_q20    = int32_t(prm[7]);
    const int32_t  freq_q20    = int32_t(prm[8]);
    const int32_t  rep_q20     = int32_t(prm[9]);
    const int32_t  inv_rep_q20 = int32_t(prm[10]);
    const uint32_t flags       = prm[11];  // bit0: use_pen, bit1: use_rep, bit2: use_pos_dev, bit3: greedy
    const uint32_t draft_tok   = prm[12];  // for row 1 of M=2 verify: effective output_count[draft_tok] += 1

    const bool use_pen     = (flags & 1u) != 0u;
    const bool use_rep     = (flags & 2u) != 0u;
    const bool use_pos_dev = (flags & 4u) != 0u;
    const bool is_greedy   = (flags & 8u) != 0u;

    const auto logits_acc = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), 2048);
    const auto pen_acc = TensorAccessor(
        tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(3), 64);

    for (uint32_t t = first; t < last; ++t) {
        const uint64_t src = get_noc_addr(t, logits_acc);
        noc_async_read(src, buf + (t - first) * 128u, 64);
        noc_async_read(src + 512u, buf + (t - first) * 128u + 64u, 64);
        if (use_pen) {
            noc_async_read(get_noc_addr(t, pen_acc), pen_l1 + (t - first) * 64u, 64);
        }
    }
    noc_async_read_barrier();

    // Effective k_scan for local top-K (preserve >=4 ties at top_k boundary; greedy only needs 1)
    const uint32_t k_cap = is_greedy ? 1u : ((top_k_param > 0u && (top_k_param + 4u) < k_keep) ? (top_k_param + 4u) : k_keep);

    int32_t  loc_vals[rows][kMaxK];
    uint32_t loc_ids[rows][kMaxK];
    uint32_t loc_cnt[rows];
    for (uint32_t r = 0; r < rows; ++r) {
        loc_cnt[r] = 0u;
    }

    for (uint32_t t = first; t < last; ++t) {
        volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf + (t - first) * 128u);
        volatile tt_l1_ptr uint16_t* pe = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pen_l1 + (t - first) * 64u);
        for (uint32_t r = 0; r < rows; ++r) {
            int32_t*  rv = loc_vals[r];
            uint32_t* ri = loc_ids[r];
            uint32_t& rc = loc_cnt[r];
            for (uint32_t f = 0; f < 2u; ++f) {
                volatile tt_l1_ptr uint16_t* q = p + f * 32u + r * 16u;
                for (uint32_t c = 0; c < 16u; ++c) {
                    const uint32_t tid = t * 32u + f * 16u + c;
                    if (tid >= vocab_limit) continue;
                    int32_t v = bf16_to_q20(q[c]);
                    if (use_pen) {
                        const uint16_t entry = pe[f * 16u + c];
                        uint32_t in_out = uint32_t(entry & 0x7FFFu);
                        const bool in_prompt = (entry & 0x8000u) != 0u;
                        if (r == 1u && tid == draft_tok) {
                            in_out += 1u;
                        }
                        if (use_rep && (in_out > 0u || in_prompt)) {
                            const int64_t mul = (v > 0) ? int64_t(inv_rep_q20) : int64_t(rep_q20);
                            v = int32_t((int64_t(v) * mul) >> 20);
                        }
                        if (in_out > 0u) {
                            if (freq_q20 != 0) v -= int32_t(int64_t(freq_q20) * int64_t(in_out));
                            if (pres_q20 != 0) v -= pres_q20;
                        }
                    }
                    if (rc < k_cap || v > rv[k_cap - 1] || (v == rv[k_cap - 1] && tid < ri[k_cap - 1])) {
                        topk_insert(rv, ri, rc, k_cap, v, tid);
                    }
                }
            }
        }
    }

    // Pack local top-k_cap into `buf` (rows * k_cap * 8 B) and send to Core 0
    volatile tt_l1_ptr int32_t* send_buf = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t base = r * k_cap * 2u;
        for (uint32_t i = 0; i < loc_cnt[r]; ++i) {
            send_buf[base + 2u * i]     = loc_vals[r][i];
            send_buf[base + 2u * i + 1] = int32_t(loc_ids[r][i]);
        }
        for (uint32_t i = loc_cnt[r]; i < k_cap; ++i) {
            send_buf[base + 2u * i]     = -0x7FFFFFFF;
            send_buf[base + 2u * i + 1] = 0x7FFFFFFF;
        }
    }

    const uint32_t send_bytes = rows * k_cap * 8u;
    const uint32_t sem = get_semaphore(0);
    noc_async_write(buf, get_noc_addr(gather_x, gather_y, slots + worker * slot_bytes), send_bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(gather_x, gather_y, sem), 1);
    noc_async_atomic_barrier();

#if defined(COMPILE_FOR_BRISC)
    if (core == 0u) {
        volatile tt_l1_ptr uint32_t* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
        noc_semaphore_wait(count, workers);
        noc_semaphore_set(count, 0);

        uint32_t base_pos = pos0_param;
        if (use_pos_dev) {
            const auto pos_acc = TensorAccessor(
                tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(2), 4);
            noc_async_read(get_noc_addr(0, pos_acc), params_l1 + 64u, 4);
            noc_async_read_barrier();
            // mtp_pos_1d holds `pos + accepted`; next_pos for draft is `mtp_pos + 1`
            base_pos = (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(params_l1 + 64u)) + 1u;
        }

        const uint64_t seed64 = (uint64_t(seed_hi) << 32) | uint64_t(seed_lo);
        volatile tt_l1_ptr uint32_t* out_l1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);

        for (uint32_t r = 0; r < rows; ++r) {
            int32_t  g_vals[kMaxK];
            uint32_t g_ids[kMaxK];
            uint32_t g_cnt = 0u;
            for (uint32_t w = 0; w < workers; ++w) {
                volatile tt_l1_ptr int32_t* sw = reinterpret_cast<volatile tt_l1_ptr int32_t*>(
                    slots + w * slot_bytes + r * k_cap * 8u);
                for (uint32_t i = 0; i < k_cap; ++i) {
                    const int32_t  v   = sw[2u * i];
                    const uint32_t tid = uint32_t(sw[2u * i + 1]);
                    if (tid >= vocab_limit) break;
                    if (g_cnt < k_cap || v > g_vals[k_cap - 1] || (v == g_vals[k_cap - 1] && tid < g_ids[k_cap - 1])) {
                        topk_insert(g_vals, g_ids, g_cnt, k_cap, v, tid);
                    } else {
                        // Since worker list is sorted descending, remaining entries in this worker cannot enter!
                        break;
                    }
                }
            }

            uint32_t chosen = (g_cnt > 0u) ? g_ids[0] : 0u;
            if (!is_greedy && g_cnt > 1u) {
                uint32_t n = g_cnt;
                // 1. top_k with tie preservation
                if (top_k_param > 0u && top_k_param < n) {
                    const int32_t kth = g_vals[top_k_param - 1u];
                    uint32_t end = top_k_param;
                    while (end < n && g_vals[end] == kth) {
                        ++end;
                    }
                    n = end;
                }
                // 2. Temperature scaling -> s_q24 (<= 0)
                int64_t s_q24[kMaxK];
                const int64_t v0 = int64_t(g_vals[0]);
                for (uint32_t i = 0; i < n; ++i) {
                    s_q24[i] = ((int64_t(g_vals[i]) - v0) * int64_t(inv_t_q16)) >> 12;
                }
                // 3. min_p (if active)
                if (min_p_q24 > 0u && n > 1u) {
                    uint32_t exps_mp[kMaxK];
                    for (uint32_t i = 0; i < n; ++i) exps_mp[i] = exp_neg_q24(s_q24[i]);
                    const uint32_t mp_thresh = uint32_t((uint64_t(exps_mp[0]) * uint64_t(min_p_q24)) >> 24);
                    uint32_t keep = 1u;
                    for (uint32_t i = 1u; i < n; ++i) {
                        if (exps_mp[i] >= mp_thresh) {
                            g_ids[keep] = g_ids[i];
                            s_q24[keep] = s_q24[i];
                            ++keep;
                        }
                    }
                    n = keep;
                }
                // 4. top_p nucleus cut
                if (top_p_q24 < (1u << 24) && n > 1u) {
                    uint32_t exps[kMaxK];
                    uint64_t z_sum = 0ULL;
                    for (uint32_t i = 0; i < n; ++i) {
                        exps[i] = exp_neg_q24(s_q24[i]);
                        z_sum += uint64_t(exps[i]);
                    }
                    if (z_sum > 0ULL) {
                        const uint64_t thresh = (z_sum * uint64_t(top_p_q24)) >> 24;
                        uint64_t cum = 0ULL;
                        uint32_t keep_n = 0u;
                        for (uint32_t i = 0; i < n; ++i) {
                            if (i == 0u || cum < thresh) {
                                keep_n = i + 1u;
                                cum += uint64_t(exps[i]);
                            } else {
                                break;
                            }
                        }
                        n = keep_n;
                    }
                }
                // 5. Gumbel-max argmax (exact gumbel_q24, tie-break smallest tid)
                const uint64_t pos_r = uint64_t(base_pos + r);
                uint32_t best_id = g_ids[0];
                int64_t best_sc = s_q24[0] + int64_t(gumbel_q24(seed64, pos_r, uint64_t(best_id)));
                for (uint32_t i = 1u; i < n; ++i) {
                    const uint32_t tid = g_ids[i];
                    const int64_t sc = s_q24[i] + int64_t(gumbel_q24(seed64, pos_r, uint64_t(tid)));
                    if (sc > best_sc || (sc == best_sc && tid < best_id)) {
                        best_sc = sc;
                        best_id = tid;
                    }
                }
                chosen = best_id;
            }
            out_l1[r] = chosen;
        }

        const auto output = TensorAccessor(
            tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(4), rows * 4u);
        noc_async_write(buf, get_noc_addr(0, output), rows * 4u);
        noc_async_write_barrier();
    }
#endif
#endif
}
