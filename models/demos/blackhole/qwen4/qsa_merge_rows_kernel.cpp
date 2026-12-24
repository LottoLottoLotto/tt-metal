// Batched decode with dense and sparse rows: copies the attention output of every sparse row over the dense output.
// One core per batch row. A row is sparse (or idle, then its output is never used) when its dense position is -1.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0), tiles = get_compile_time_arg_val(1), tile_bytes = get_compile_time_arg_val(2);
    constexpr auto src_args = TensorAccessorArgs<3>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, get_arg_val<uint32_t>(0));
    const auto dst = TensorAccessor(dst_args, get_arg_val<uint32_t>(1));
    const auto pos = TensorAccessor(pos_args, get_arg_val<uint32_t>(2));
    const uint32_t row = get_arg_val<uint32_t>(3), l1 = get_write_ptr(cb);

    noc_async_read_page(0, pos, l1);
    noc_async_read_barrier();
    if (reinterpret_cast<const volatile int32_t*>(l1)[row] >= 0) return;
    for (uint32_t t = 0; t < tiles; ++t) noc_async_read_page(row * tiles + t, src, l1 + t * tile_bytes);
    noc_async_read_barrier();
    for (uint32_t t = 0; t < tiles; ++t) noc_async_write_page(row * tiles + t, dst, l1 + t * tile_bytes);
    noc_async_write_barrier();
}
