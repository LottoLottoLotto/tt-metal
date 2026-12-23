// SPDX-License-Identifier: Apache-2.0
// Prefill head split as a tile copy: [1,T,H*(256 q + 256 gate)], [1,T,Hkv*256] k and v ->
// q [1,H,T,256], gate [1,T,H*256], k and v [1,Hkv,T,256]. T and the head width are whole tiles, so no tile changes.
// One work unit is 8 tiles: one head's 256 columns in one tile row.
// Units of a tile row: 0..2H-1 = q/gate of head u/2, then Hkv k heads, then Hkv v heads.
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_buffer.h"
#endif

namespace split_heads {
constexpr uint32_t kTileBytes = 2048;
constexpr uint32_t kUnit = 8;
constexpr uint32_t kBuf = 0;
}  // namespace split_heads

void kernel_main() {
    using namespace split_heads;
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
    constexpr uint32_t kv_heads = get_named_compile_time_arg_val("kv_heads");
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr uint32_t row_units = 2 * heads + 2 * kv_heads;
    const uint32_t end = get_arg_val<uint32_t>(1);
    const auto at = [](uint32_t arg) {
        return TensorAccessor(
            tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(arg), kTileBytes);
    };
#endif
#if defined(COMPILE_FOR_NCRISC)
    const auto qg = at(0), k = at(1), v = at(2);
    for (uint32_t unit = get_arg_val<uint32_t>(0); unit < end; ++unit) {
        const uint32_t row = unit / row_units, u = unit % row_units;
        const bool is_qg = u < 2 * heads, is_k = u < 2 * heads + kv_heads;
        const uint32_t page = is_qg ? (row * 2 * heads + u) * kUnit
                                    : (row * kv_heads + u - 2 * heads - (is_k ? 0 : kv_heads)) * kUnit;
        cb_reserve_back(kBuf, kUnit);
        uint32_t dst = get_write_ptr(kBuf);
        for (uint32_t d = 0; d < kUnit; ++d, dst += kTileBytes) {
            const uint64_t src = is_qg ? get_noc_addr(page + d, qg)
                                       : (is_k ? get_noc_addr(page + d, k) : get_noc_addr(page + d, v));
            noc_async_read(src, dst, kTileBytes);
        }
        noc_async_read_barrier();
        cb_push_back(kBuf, kUnit);
    }
#elif defined(COMPILE_FOR_BRISC)
    const auto q = at(0), gate = at(1), k = at(2), v = at(3);
    for (uint32_t unit = get_arg_val<uint32_t>(0); unit < end; ++unit) {
        const uint32_t row = unit / row_units, u = unit % row_units;
        const bool is_qg = u < 2 * heads, is_gate = is_qg && (u & 1), is_k = u < 2 * heads + kv_heads;
        const uint32_t head = is_qg ? u / 2 : u - 2 * heads - (is_k ? 0 : kv_heads);
        const uint32_t page = (is_gate ? row * heads + head : head * rows + row) * kUnit;
        cb_wait_front(kBuf, kUnit);
        uint32_t src = get_read_ptr(kBuf);
        for (uint32_t d = 0; d < kUnit; ++d, src += kTileBytes) {
            const uint64_t dst = is_gate ? get_noc_addr(page + d, gate)
                                 : is_qg ? get_noc_addr(page + d, q)
                                         : (is_k ? get_noc_addr(page + d, k) : get_noc_addr(page + d, v));
            noc_async_write(src, dst, kTileBytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(kBuf, kUnit);
    }
    noc_async_write_barrier();
#endif
}
