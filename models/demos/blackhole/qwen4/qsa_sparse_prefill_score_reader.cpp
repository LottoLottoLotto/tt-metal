// QSA prefill scorer, reader. Units run band-major, so a core reads each key band once and streams the query blocks.
// The paged index cache holds BF16 face pairs of 16 groups: two pages make one 32-group key tile.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "models/demos/blackhole/qwen4/qsa_e4m3_common.h"

void kernel_main() {
    constexpr uint32_t BAND = get_compile_time_arg_val(0), Q_BLOCKS = get_compile_time_arg_val(1);
    constexpr auto q_args = TensorAccessorArgs<2>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    const uint32_t start = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    if (count == 0) return;
    const auto qa = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0));
    const auto ka = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1));
    const auto pa = TensorAccessor(pt_args, get_common_arg_val<uint32_t>(2));
    const uint32_t pt_row = get_common_arg_val<uint32_t>(3), act = get_common_arg_val<uint32_t>(4);
    const uint32_t blocks = get_common_arg_val<uint32_t>(5);      // KV blocks that hold visible groups
    const uint32_t pt_l1 = get_write_ptr(4);
    read_pt_row_chunked(pt_row, pa, pt_l1, act);
    noc_async_read_barrier();
    const uint32_t* pt = reinterpret_cast<const uint32_t*>(pt_l1);
    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t band = u / Q_BLOCKS, b = u % Q_BLOCKS;
        if (u == start || b == 0) {
            cb_reserve_back(1, BAND * 4);
            const uint32_t l1 = get_write_ptr(1);
            for (uint32_t j = 0; j < BAND * 2; ++j) {
                uint32_t lb = band * BAND * 2 + j;
                if (lb >= blocks) lb = 0;                          // past the end: any valid data, masked by the writer
                for (uint32_t d = 0; d < 4; ++d) noc_async_read_page(pt[lb] * 4 + d, ka, l1 + ((j >> 1) * 4 + d) * 2048 + (j & 1) * 1024);
            }
            noc_async_read_barrier();
            cb_push_back(1, BAND * 4);
        }
        cb_reserve_back(0, 16);
        const uint32_t l1 = get_write_ptr(0);
        for (uint32_t h = 0; h < 4; ++h) for (uint32_t d = 0; d < 4; ++d) noc_async_read_page((h * Q_BLOCKS + b) * 4 + d, qa, l1 + (h * 4 + d) * 2048);
        noc_async_read_barrier();
        cb_push_back(0, 16);
    }
}
