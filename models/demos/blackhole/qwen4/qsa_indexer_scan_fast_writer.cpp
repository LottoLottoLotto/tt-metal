// ZERO-SOFTFLOAT Writer (NCRISC) for Indexer Scan:
// Pops Scores[32, 32] FP32 from cb_s (already ReLU'd, 4-head summed, and /sqrt(128) scaled by TRISC FPU!).
// For each row r in 0..M-1: writes Face0 row r (16 floats = 64 B) and Face1 row r (16 floats = 64 B)
// directly to scores_dram[r, g0..g0+31] with ZERO arithmetic!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_s = get_compile_time_arg_val(0);
    constexpr uint32_t num_rows = get_compile_time_arg_val(1);
    constexpr uint32_t max_groups = get_compile_time_arg_val(2);
    constexpr uint32_t floats_per_page = get_compile_time_arg_val(3);
    constexpr uint32_t pages_per_row = max_groups / floats_per_page;

    constexpr auto scores_args = TensorAccessorArgs<4>();
    const uint32_t scores_addr = get_arg_val<uint32_t>(0);
    const uint32_t chunk_start = get_arg_val<uint32_t>(1);
    const uint32_t chunk_end = get_arg_val<uint32_t>(2);
    const uint32_t row_mask = get_arg_val<uint32_t>(3);

    if (chunk_start >= chunk_end) return;

    const auto scores_acc = TensorAccessor(scores_args, scores_addr);

    for (uint32_t ch = chunk_start; ch < chunk_end; ++ch) {
        cb_wait_front(cb_s, 1);
        uint32_t tile_l1 = get_read_ptr(cb_s);
        uint32_t g0 = ch * 32u;
        uint32_t page_in_row = g0 / floats_per_page;
        uint32_t offset_bytes = (g0 - page_in_row * floats_per_page) * 4u;

        for (uint32_t r = 0; r < num_rows; ++r) {
            if (((row_mask >> r) & 1u) == 0u) continue;
            uint64_t dst0 = scores_acc.get_noc_addr(r * pages_per_row + page_in_row, offset_bytes);
            uint64_t dst1 = scores_acc.get_noc_addr(r * pages_per_row + page_in_row, offset_bytes + 64u);
            // Face 0: offset r*64 B; Face 1: offset 1024 + r*64 B
            noc_async_write(tile_l1 + r * 64u, dst0, 64u);
            noc_async_write(tile_l1 + 1024u + r * 64u, dst1, 64u);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_s, 1);
    }
}
