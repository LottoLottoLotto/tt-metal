// ZERO-UNPACK 110-core Exact-E4M3fn Indexer Scan — Reader (BRISC).
// paged_idx_k_cache stores exact E4M3fn-quantized values in BF16 face-pair layout:
//   [num_blocks * 4, 512] uint16 (1024 B/page = 16 groups x 32 dims = Face0[16x16] + Face1[16x16]).
// Each 32-group chunk = 2 KV blocks (pb0, pb1). Reading pb0 -> tile+0 and pb1 -> tile+1024
// constructs a complete 32x32 BF16 tile of K[32, 32] directly in cb_k with ZERO CPU instructions!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "models/demos/blackhole/qwen4/qsa_e4m3_common.h"

void kernel_main() {
    constexpr uint32_t cb_q = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k = get_compile_time_arg_val(1);
    constexpr uint32_t cb_wsum = get_compile_time_arg_val(2);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(3);
    constexpr uint32_t max_pages = get_compile_time_arg_val(4);
    constexpr uint32_t num_rows = get_compile_time_arg_val(5);

    constexpr auto q_args = TensorAccessorArgs<6>();
    constexpr auto wsum_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto cache_args = TensorAccessorArgs<wsum_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();

    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t wsum_addr = get_arg_val<uint32_t>(1);
    const uint32_t cache_addr = get_arg_val<uint32_t>(2);
    const uint32_t pt_addr = get_arg_val<uint32_t>(3);
    const uint32_t pos_addr = get_arg_val<uint32_t>(4);
    const uint32_t chunk_start = get_arg_val<uint32_t>(5);
    const uint32_t chunk_end = get_arg_val<uint32_t>(6);
    const uint32_t pt_row = get_arg_val<uint32_t>(7);

    if (chunk_start >= chunk_end) return;

    const auto q_acc = TensorAccessor(q_args, q_addr);
    const auto wsum_acc = TensorAccessor(wsum_args, wsum_addr);
    const auto cache_acc = TensorAccessor(cache_args, cache_addr);
    const auto pt_acc = TensorAccessor(pt_args, pt_addr);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr);

    uint32_t meta_l1 = get_write_ptr(cb_meta);
    uint32_t pt_l1 = meta_l1;
    uint32_t pos_l1 = pt_l1 + max_pages * 4u;

    read_pt_row_chunked(pt_row, pt_acc, pt_l1, max_pages);
    noc_async_read_page(0, pos_acc, pos_l1);
    cb_reserve_back(cb_q, 4);
    uint32_t q_l1 = get_write_ptr(cb_q);
    for (uint32_t t = 0; t < 4u; ++t) {
        noc_async_read_page(t, q_acc, q_l1 + t * 2048u);
    }
    cb_reserve_back(cb_wsum, 1);
    noc_async_read_page(0, wsum_acc, get_write_ptr(cb_wsum));
    noc_async_read_barrier();
    cb_push_back(cb_q, 4);
    cb_push_back(cb_wsum, 1);

    const int32_t* pt_ptr = reinterpret_cast<const int32_t*>(pt_l1);
    const volatile int32_t* pos_ptr = reinterpret_cast<const volatile int32_t*>(pos_l1);
#ifdef QSA_GUARD_ROWS
    // Dense and sparse rows in one batch: only the rows of this lane count, an idle lane scans block 0, and no page
    // table entry can lead outside the cache.
    const uint32_t row_mask = get_arg_val<uint32_t>(8), num_blocks = get_arg_val<uint32_t>(9);
    int32_t max_pos = -1;
    for (uint32_t r = 0; r < num_rows; ++r) {
        if (((row_mask >> r) & 1u) && pos_ptr[r] > max_pos) max_pos = pos_ptr[r];
    }
    const uint32_t n_blocks_avail = ((static_cast<uint32_t>(max_pos + 1) >> 2) + 15u) >> 4;
    const auto block_of = [&](uint32_t lb) {
        const uint32_t pb = lb < n_blocks_avail ? static_cast<uint32_t>(pt_ptr[lb]) : 0u;
        return pb < num_blocks ? pb : 0u;
    };
#else
    int32_t max_pos = pos_ptr[0];
    for (uint32_t r = 1u; r < num_rows; ++r) {
        if (pos_ptr[r] > max_pos) max_pos = pos_ptr[r];
    }
    uint32_t n_blocks_avail = ((static_cast<uint32_t>(max_pos + 1) >> 2) + 15u) >> 4;
    if (n_blocks_avail == 0u) n_blocks_avail = 1u;
#endif

    for (uint32_t ch = chunk_start; ch < chunk_end; ++ch) {
        uint32_t lb0 = ch * 2u;
        uint32_t lb1 = lb0 + 1u;
#ifdef QSA_GUARD_ROWS
        const uint32_t pb0 = block_of(lb0), pb1 = block_of(lb1);
#else
        uint32_t pb0 = (lb0 < n_blocks_avail) ? static_cast<uint32_t>(pt_ptr[lb0]) : static_cast<uint32_t>(pt_ptr[0]);
        uint32_t pb1 = (lb1 < n_blocks_avail) ? static_cast<uint32_t>(pt_ptr[lb1]) : pb0;
#endif

        cb_reserve_back(cb_k, 4);
        uint32_t k_l1 = get_write_ptr(cb_k);
        // 8 direct 1024-byte DRAM reads straight into cb_k (4 tiles x 2 halves) — ZERO CPU unpack!
        for (uint32_t d = 0; d < 4u; ++d) {
            noc_async_read_page(pb0 * 4u + d, cache_acc, k_l1 + d * 2048u);
            noc_async_read_page(pb1 * 4u + d, cache_acc, k_l1 + d * 2048u + 1024u);
        }
        noc_async_read_barrier();
        cb_push_back(cb_k, 4);
    }
}
