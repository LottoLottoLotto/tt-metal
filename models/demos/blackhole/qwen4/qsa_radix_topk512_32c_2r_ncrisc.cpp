// 32-core x 2-RISC (64 threads/row) 1-Level Flat Packed-uint16 Deterministic Radix Top-512 Select — NCRISC
// Runs in parallel with BRISC on [half, local_n) of the same core's L1 keys[] buffer.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline uint32_t fp32_to_ordered(uint32_t bits) {
    if (bits == 0x80000000u) bits = 0u;
    uint32_t mask = -int32_t(bits >> 31) | 0x80000000u;
    return bits ^ mask;
}

void kernel_main() {
    constexpr uint32_t cb_scores = get_compile_time_arg_val(0);
    constexpr uint32_t cb_work = get_compile_time_arg_val(1);
    constexpr uint32_t sem_b2n_id = get_compile_time_arg_val(2);
    constexpr uint32_t sem_n2b_id = get_compile_time_arg_val(3);
    constexpr uint32_t max_groups = get_compile_time_arg_val(4);
    constexpr uint32_t max_chunk = max_groups / 32u;

    uint32_t scores_l1 = get_write_ptr(cb_scores);
    uint32_t active_l1 = scores_l1 + max_chunk * 4u + (max_chunk >> 1) * 4u;
    uint32_t work_l1 = get_write_ptr(cb_work);
    uint32_t nc_hist_l1 = work_l1 + 16384u;
    uint32_t out_l1 = work_l1 + 17408u;
    volatile uint32_t* sync = reinterpret_cast<volatile uint32_t*>(work_l1 + 19712u);
    volatile tt_l1_ptr uint32_t* sem_b2n = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_b2n_id));
    volatile tt_l1_ptr uint32_t* sem_n2b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_n2b_id));

    uint32_t* keys = reinterpret_cast<uint32_t*>(scores_l1);
    uint32_t* active = reinterpret_cast<uint32_t*>(active_l1);
    uint16_t* hnc = reinterpret_cast<uint16_t*>(nc_hist_l1);
    uint32_t* hnc_32 = reinterpret_cast<uint32_t*>(nc_hist_l1);

    while (*sem_b2n == 0u) {}
    if (*sem_b2n == 99u) {
        *sem_n2b = 99u;
        return;
    }

    const uint32_t g_start = sync[2];
    const uint32_t half = sync[3];
    const uint32_t local_n = sync[4];

    for (uint32_t w = 64u; w < 128u; ++w) hnc_32[w] = 0u;
    for (uint32_t i = half; i < local_n; ++i) {
        uint32_t k = fp32_to_ordered(keys[i]);
        keys[i] = k;
        hnc[(k >> 24) & 0xFFu]++;
    }
    uint32_t cur_step = 1u;
    *sem_n2b = cur_step;

    uint32_t active_n = 0u;
    while (true) {
        uint32_t cmd = 0u;
        while ((cmd = *sem_b2n) == cur_step) {}
        if (cmd == 99u) {
            *sem_n2b = 99u;
            return;
        }
        cur_step = cmd;

        uint32_t op = sync[7];
        if (op == 10u) {
            uint32_t thresh = sync[6];
            uint32_t my_gt = 0u, my_eq = 0u;
            for (uint32_t i = half; i < local_n; ++i) {
                uint32_t k = keys[i];
                if (k > thresh) my_gt++;
                else if (k == thresh) my_eq++;
            }
            sync[8] = my_gt;
            sync[9] = my_eq;
            *sem_n2b = cur_step;
        } else if (op == 20u) {
            uint32_t thresh = sync[6];
            uint32_t nc_off = sync[8];
            uint32_t nc_ties = sync[9];
            uint32_t* local_out = reinterpret_cast<uint32_t*>(out_l1 + nc_off * 4u);
            uint32_t emitted = 0u;
            for (uint32_t i = half; i < local_n; ++i) {
                uint32_t k = keys[i];
                if (k > thresh) {
                    local_out[emitted++] = g_start + i;
                } else if (k == thresh && nc_ties > 0u) {
                    local_out[emitted++] = g_start + i;
                    nc_ties--;
                }
            }
            sync[10] = emitted;
            *sem_n2b = cur_step;
        } else {
            uint32_t shift = sync[5];
            uint32_t prefix = sync[6];
            for (uint32_t w = 0u; w < 128u; ++w) hnc_32[w] = 0u;
            if (shift == 16u) {
                uint32_t n_act = 0u;
                for (uint32_t i = half; i < local_n; ++i) {
                    uint32_t k = keys[i];
                    if ((k & 0xFF000000u) == prefix) {
                        active[n_act++] = k;
                        hnc[(k >> 16) & 0xFFu]++;
                    }
                }
                active_n = n_act;
            } else {
                uint32_t pmask = ~0u << (shift + 8u);
                uint32_t n_act = 0u;
                for (uint32_t i = 0; i < active_n; ++i) {
                    uint32_t k = active[i];
                    if ((k & pmask) == prefix) {
                        active[n_act++] = k;
                        hnc[(k >> shift) & 0xFFu]++;
                    }
                }
                active_n = n_act;
            }
            *sem_n2b = cur_step;
        }
    }
}
