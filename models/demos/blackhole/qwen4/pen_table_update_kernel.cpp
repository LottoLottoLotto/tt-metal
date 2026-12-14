// SPDX-License-Identifier: Apache-2.0
// 1-core BRISC on-device update of `[7760, 32]` uint16 `pen_table` (page_size = 64 B) inside Mega-Trace.
// Reads `targets_i32` ([t0, t1]), `accepted` ([0/1]), and `params` (checks bit0 `use_pen`).
// If `use_pen != 0`, increments `output_count` (bits 0..14, saturating at 0x7FFF) for `t0`,
// and if `accepted != 0`, also increments for `t1`.
#include <cstdint>
#include "models/demos/deepseek_v3_b1/unified_kernels/kernel_op_api.hpp"

void kernel_main() {
#if defined(COMPILE_FOR_BRISC)
    const uint32_t scr = get_write_ptr(0);
    // Common args: [pen_table(0), targets_i32(1), accepted_i32(2), params_u32(3)]
    const auto pen_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(0), 64);
    const auto tgt_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(1), 8);
    const auto acc_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(2), 4);
    const auto prm_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_common_arg_val<uint32_t>(3), 64);

    noc_async_read(get_noc_addr(0, prm_acc), scr, 64);
    noc_async_read(get_noc_addr(0, tgt_acc), scr + 64u, 8);
    noc_async_read(get_noc_addr(0, acc_acc), scr + 128u, 4);
    noc_async_read_barrier();

    const uint32_t flags = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + 11u * 4u);
    if ((flags & 1u) == 0u) {
        return;
    }

    const uint32_t t0  = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + 64u);
    const uint32_t t1  = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + 68u);
    const uint32_t acc = (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + 128u) != 0u) ? 1u : 0u;

    auto bump_token = [&](uint32_t tid) {
        if (tid >= 248320u) return;
        const uint32_t page = tid >> 5;
        const uint32_t off  = tid & 31u;
        const uint64_t addr = get_noc_addr(page, pen_acc);
        noc_async_read(addr, scr + 192u, 64);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint16_t* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + 192u);
        uint16_t cur = row[off];
        uint16_t cnt = cur & 0x7FFFu;
        if (cnt < 0x7FFFu) {
            row[off] = uint16_t((cur & 0x8000u) | (cnt + 1u));
            noc_async_write(scr + 192u, addr, 64);
            noc_async_write_barrier();
        }
    };

    bump_token(t0);
    if (acc != 0u) {
        bump_token(t1);
    }
#endif
}
