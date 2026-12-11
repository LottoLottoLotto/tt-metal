// SPDX-License-Identifier: Apache-2.0
// Fused B=2 x MTP-1 GDN recurrent writer: for each (slot, head) pair, runs Step 1 (row 2*slot)
// and Step 2 (row 2*slot+1) back-to-back in L1, writing out_cur to output[2*slot],
// s1 shadow to shadow_rec[index] AND L1 CB 11 (for Step 2 reader), out_dft to output[2*slot+1],
// and s2 to state[index]. Zero DRAM state re-read, zero slice/concat, zero copy_state_rows.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t kStage = 10, kScratch = 9;
    constexpr bool mega_dram = get_compile_time_arg_val(0) == 1;
    constexpr bool positions_dram = get_compile_time_arg_val(1) == 1;
    constexpr uint32_t positions_page_bytes = get_compile_time_arg_val(2);

    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t stride = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const auto qkv = TensorAccessor(tensor_accessor::make_interleaved_dspec<false>(), get_arg_val<uint32_t>(3), tile_bytes);
    const auto mega = TensorAccessor(tensor_accessor::make_interleaved_dspec<mega_dram>(), get_arg_val<uint32_t>(4), tile_bytes);
    const auto bias = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(5), tile_bytes);
    const auto scale = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(6), tile_bytes);
    const auto output = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(7), tile_bytes);
    const auto state = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(8), 256);
    const auto shadow_rec = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(9), 256);
    const auto positions = TensorAccessor(tensor_accessor::make_interleaved_dspec<positions_dram>(),
                                          get_arg_val<uint32_t>(10), positions_page_bytes);

    const uint32_t scratch = get_write_ptr(kScratch);
    const uint32_t stage = get_write_ptr(kStage);
    noc_async_read(get_noc_addr(0, positions), scratch, 64);

    Noc noc;
    constexpr uint32_t operands[] = {0, 1, 2, 3, 4, 6, 7};
    constexpr uint32_t pages[] = {8, 8, 8, 2, 2, 2, 2};
    for (uint32_t i = 0; i < 7; ++i) {
        cb_reserve_back(operands[i], pages[i]);
        noc.async_write_zeros(CircularBuffer(operands[i]), pages[i] * tile_bytes);
    }
    noc.write_zeros_l1_barrier();

    auto* ones = reinterpret_cast<volatile uint32_t*>(get_write_ptr(26));
    for (uint32_t i = 0; i < tile_bytes / 4; ++i) ones[i] = 0x3f803f80;
    auto* zero = reinterpret_cast<volatile uint32_t*>(scratch + 64);
    for (uint32_t i = 0; i < 8; ++i) zero[i] = 0;

    const uint32_t decay = stage + 1024;
    for (uint32_t head = 0; head < 32; ++head) {
        noc_async_read(get_noc_addr(head, bias), decay + head * 64, 64);
        noc_async_read(get_noc_addr(head, scale), decay + 2048 + head * 64, 64);
    }

    auto gather_row = [&](uint32_t row_idx, uint32_t head) {
        const uint32_t key = head / 2;
        const uint32_t face_row = (row_idx / 16) * 1024 + (row_idx % 16) * 32;
        cb_reserve_back(0, 4); cb_reserve_back(1, 4); cb_reserve_back(2, 4);
        cb_reserve_back(3, 1); cb_reserve_back(4, 1); cb_reserve_back(6, 1); cb_reserve_back(7, 1);
        const uint32_t sources[3] = {key * 4, 64 + key * 4, 128 + head * 4};
        for (uint32_t tile = 0; tile < 4; ++tile) {
            for (uint32_t face = 0; face < 2; ++face) {
                for (uint32_t operand = 0; operand < 3; ++operand) {
                    noc_async_read(get_noc_addr(sources[operand] + tile, qkv) + face_row + face * 512,
                                   get_write_ptr(operand) + tile * tile_bytes + face * 512, 32);
                }
            }
        }
        const uint32_t scalar = face_row + (head / 16) * 512;
        noc_async_read(get_noc_addr(256, mega) + scalar, stage + 512, 32);
        noc_async_read(get_noc_addr(257, mega) + scalar, stage + 544, 32);
        noc_async_read_barrier();
        const auto* scalars = reinterpret_cast<volatile uint16_t*>(stage + 512);
        const auto* constants = reinterpret_cast<volatile uint16_t*>(decay);
        reinterpret_cast<volatile uint16_t*>(get_write_ptr(3))[0] = scalars[head % 16];
        reinterpret_cast<volatile uint16_t*>(get_write_ptr(4))[0] = scalars[16 + head % 16];
        reinterpret_cast<volatile uint16_t*>(get_write_ptr(6))[0] = constants[head * 32];
        reinterpret_cast<volatile uint16_t*>(get_write_ptr(7))[0] = constants[1024 + head * 32];
        cb_push_back(0, 4); cb_push_back(1, 4); cb_push_back(2, 4);
        cb_push_back(3, 1); cb_push_back(4, 1); cb_push_back(6, 1); cb_push_back(7, 1);
        cb_reserve_back(26, 1);
        cb_push_back(26, 1);
    };

    for (uint32_t job = 0; job < count; ++job) {
        const uint32_t index = first + job * stride;
        const uint32_t slot = index / 32;
        const uint32_t head = index % 32;
        const uint32_t r_cur = 2 * slot;
        const uint32_t r_dft = 2 * slot + 1;

        // Gather Step 1 (cur) operands
        gather_row(r_cur, head);

        const bool active = reinterpret_cast<volatile int32_t*>(scratch)[r_cur] >= 0;

        // --- Step 1 (cur, row 2*slot) ---
        const uint32_t face_cur = r_cur * 32;
        cb_wait_front(16, 4);
        const uint32_t src1 = get_read_ptr(16);
        for (uint32_t tile = 0; tile < 4; ++tile) {
            const uint64_t dst = get_noc_addr(head * 4 + tile, output) + face_cur;
            for (uint32_t face = 0; face < 2; ++face) {
                noc_async_write(active ? src1 + tile * 2048 + face * 512 : scratch + 64, dst + face * 512, 32);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(16, 4);

        // Gather Step 2 (dft) operands now (Step 1 has already consumed CB 26 and operands)
        gather_row(r_dft, head);

        // Pass s1 to Step 2 via L1 CB 11 AND write s1 shadow to shadow_rec[index] in DRAM
        cb_reserve_back(11, 16);
        const uint32_t s1_l1 = get_write_ptr(11);
        for (uint32_t tile_row = 0; tile_row < 4; ++tile_row) {
            cb_wait_front(17, 4);
            const uint32_t rows = get_read_ptr(17);
            noc_async_write(rows, get_noc_addr(s1_l1 + tile_row * 4 * tile_bytes), 4 * tile_bytes);
            if (active) {
                for (uint32_t r = 0; r < 32; ++r) {
                    noc_async_write(rows + r * 256, get_noc_addr(index * 128 + tile_row * 32 + r, shadow_rec), 256);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(17, 4);
        }
        noc_async_write_barrier();
        cb_push_back(11, 16);

        // --- Step 2 (dft, row 2*slot + 1) ---
        const uint32_t face_dft = r_dft * 32;
        cb_wait_front(16, 4);
        const uint32_t src2 = get_read_ptr(16);
        for (uint32_t tile = 0; tile < 4; ++tile) {
            const uint64_t dst = get_noc_addr(head * 4 + tile, output) + face_dft;
            for (uint32_t face = 0; face < 2; ++face) {
                noc_async_write(active ? src2 + tile * 2048 + face * 512 : scratch + 64, dst + face * 512, 32);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(16, 4);

        for (uint32_t tile_row = 0; tile_row < 4; ++tile_row) {
            cb_wait_front(17, 4);
            if (active) {
                const uint32_t rows = get_read_ptr(17);
                for (uint32_t r = 0; r < 32; ++r) {
                    noc_async_write(rows + r * 256, get_noc_addr(index * 128 + tile_row * 32 + r, state), 256);
                }
                noc_async_writes_flushed();
            }
            cb_pop_front(17, 4);
        }
    }
    noc_async_write_barrier();
}
