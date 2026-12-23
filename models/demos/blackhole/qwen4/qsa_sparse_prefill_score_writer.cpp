// QSA prefill scorer, writer: sets every group that is not complete at query p (group >= (p + 1) // 4) to -inf, then
// writes one row segment per query. The FP32 tiles of the unit are written as they are (unmasked): cb 2 holds two units and
// cb 3 one, so compute cannot reuse a unit's FP32 tiles before this kernel has popped the unit's BF16 rows.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t BAND = get_compile_time_arg_val(0), Q_BLOCKS = get_compile_time_arg_val(1);
    constexpr auto s_args = TensorAccessorArgs<2>();
    constexpr auto f_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr uint32_t COLS = BAND * 32, SEG = COLS * 2;
    const uint32_t start = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    // The row size grows with the prompt: passed at run time so that one program serves every depth.
    const auto sa = TensorAccessor(s_args, get_common_arg_val<uint32_t>(0), get_common_arg_val<uint32_t>(4));
    const uint32_t pos0 = get_common_arg_val<uint32_t>(1), wt = get_common_arg_val<uint32_t>(3);
    const auto fa = TensorAccessor(f_args, get_common_arg_val<uint32_t>(2));
    const uint32_t acc = get_write_ptr(2);
    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t g0 = (u / Q_BLOCKS) * COLS, b = u % Q_BLOCKS;
        cb_wait_front(3, BAND);
        const uint32_t l1 = get_read_ptr(3);
        const uint32_t fl1 = acc + ((u - start) & 1) * BAND * 4096;
        for (uint32_t j = 0; j < BAND; ++j) noc_async_write_page(b * wt + g0 / 32 + j, fa, fl1 + j * 4096);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t vis = (pos0 + b * 32 + r + 1) >> 2;
            volatile uint16_t* row = reinterpret_cast<volatile uint16_t*>(l1 + r * SEG);
            for (uint32_t c = vis > g0 ? vis - g0 : 0; c < COLS; ++c) row[c] = 0xFF80;
            noc_async_write(l1 + r * SEG, sa.get_noc_addr(b * 32 + r, g0 * 2), SEG);
        }
        noc_async_write_barrier();
        cb_pop_front(3, BAND);
    }
}
