// SPDX-License-Identifier: Apache-2.0
// Fused B=2 x MTP-1 GDN recurrent reader: reads each (slot, head)'s DRAM state ONCE
// for Step 1 (cur) in canonical key order 0..127, then receives Step 1's updated s1
// state directly from L1 CB 11 (pushed by writer) for Step 2 (dft) with zero DRAM re-read.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t stride = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const auto state = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(3), 256);

    for (uint32_t job = 0; job < count; ++job) {
        const uint32_t index = first + job * stride;
        // Step 1 (cur): read s0 from DRAM in canonical key order 0..127
        cb_reserve_back(8, 16);
        const uint32_t rows1 = get_write_ptr(8);
        for (uint32_t r = 0; r < 128; ++r) {
            noc_async_read(get_noc_addr(index * 128 + r, state), rows1 + r * 256, 256);
        }
        noc_async_read_barrier();
        cb_push_back(8, 16);

        // Step 2 (dft): receive s1 directly from L1 CB 11 (written by writer after Step 1)
        cb_wait_front(11, 16);
        cb_reserve_back(8, 16);
        const uint32_t src_s1 = get_read_ptr(11);
        const uint32_t rows2 = get_write_ptr(8);
        noc_async_read(get_noc_addr(src_s1), rows2, 16 * 2048);
        noc_async_read_barrier();
        cb_push_back(8, 16);
        cb_pop_front(11, 16);
    }
}
