// SPDX-License-Identifier: Apache-2.0
// Fused B=2 x MTP-1 GDN frontend reader: 4 rows [seq0_cur, seq0_dft, seq1_cur, seq1_dft].
// Reads each slot's 3-row conv history from DRAM once, builds the 4-row conv window in L1
// (draft row's newest tap comes directly from cur row's mega activation in L1), writes
// s1 shadow conv state to shadow_conv[slot] and s2 conv state to history[slot].
// Bit-identical to sequential M=1 r4.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t kTileBytes = 2048;
    constexpr uint32_t kHistoryPageBytes = 8192 * sizeof(uint16_t);
    constexpr uint32_t kRows = 0, kX = 1, kPositions = 7;
    constexpr bool mega_dram = get_compile_time_arg_val(0) == 1;
    constexpr bool positions_dram = get_compile_time_arg_val(1) == 1;
    constexpr uint32_t positions_page_bytes = get_compile_time_arg_val(2);

    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t tiles = get_arg_val<uint32_t>(1);
    const auto mega = TensorAccessor(tensor_accessor::make_interleaved_dspec<mega_dram>(),
                                     get_arg_val<uint32_t>(2), kTileBytes);
    const auto history = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(),
                                        get_arg_val<uint32_t>(3), kHistoryPageBytes);
    const auto shadow_conv = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(),
                                            get_arg_val<uint32_t>(4), kHistoryPageBytes);
    const auto positions = TensorAccessor(tensor_accessor::make_interleaved_dspec<positions_dram>(),
                                          get_arg_val<uint32_t>(5), positions_page_bytes);

    Noc noc;
    const uint32_t row_bytes = tiles * 64;
    cb_reserve_back(kRows, 3 * tiles);
    cb_reserve_back(kX, tiles);
    cb_reserve_back(kPositions, 1);
    noc.async_write_zeros(CircularBuffer(kRows), 3 * tiles * kTileBytes);
    noc.write_zeros_l1_barrier();

    const uint32_t rows = get_write_ptr(kRows);
    const uint32_t x = get_write_ptr(kX);
    const uint32_t scratch = get_write_ptr(kPositions);

    noc_async_read(get_noc_addr(0, positions), scratch, 64);
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        noc_async_read(get_noc_addr(first + tile, mega), x + tile * kTileBytes, kTileBytes);
    }
    // Read h[s, 0..2] into cur rows (2*s) and h[s, 1..2] into dft rows (2*s+1, taps 0..1)
    for (uint32_t slot = 0; slot < 2; ++slot) {
        const uint32_t r_cur = 2 * slot;
        const uint32_t r_dft = 2 * slot + 1;
        for (uint32_t tap = 0; tap < 3; ++tap) {
            const uint64_t h_addr = get_noc_addr(slot * 3 + tap, history) + first * 64;
            noc_async_read(h_addr, rows + tap * tiles * kTileBytes + r_cur * row_bytes, row_bytes);
            if (tap >= 1) {
                noc_async_read(h_addr, rows + (tap - 1) * tiles * kTileBytes + r_dft * row_bytes, row_bytes);
            }
        }
    }
    noc_async_read_barrier();

    // Populate dft rows' tap 2 directly from cur rows' mega activation in L1 (kX)
    for (uint32_t slot = 0; slot < 2; ++slot) {
        const uint32_t r_cur = 2 * slot;
        const uint32_t r_dft = 2 * slot + 1;
        const uint32_t face_row_cur = r_cur * 32;  // r_cur in {0, 2} < 16
        const uint32_t dst_tap2 = rows + 2 * tiles * kTileBytes + r_dft * row_bytes;
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            const uint32_t src_tile = x + tile * kTileBytes + face_row_cur;
            auto* dst = reinterpret_cast<volatile uint32_t*>(dst_tap2 + tile * 64);
            const auto* f0 = reinterpret_cast<const volatile uint32_t*>(src_tile);
            const auto* f1 = reinterpret_cast<const volatile uint32_t*>(src_tile + 512);
            for (uint32_t w = 0; w < 8; ++w) dst[w] = f0[w];
            for (uint32_t w = 0; w < 8; ++w) dst[8 + w] = f1[w];
        }
    }

    cb_push_back(kRows, 3 * tiles);
    cb_push_back(kX, tiles);

    // Transactional conv history updates: s1 -> shadow_conv[slot], s2 -> history[slot]
    const auto* position = reinterpret_cast<volatile int32_t*>(scratch);
    for (uint32_t slot = 0; slot < 2; ++slot) {
        const uint32_t r_cur = 2 * slot;
        const uint32_t r_dft = 2 * slot + 1;
        if (position[r_cur] < 0) continue;

        // s1 shadow: [h1, h2, cur] -> already laid out in dft row's taps 0, 1, 2!
        for (uint32_t tap = 0; tap < 3; ++tap) {
            noc_async_write(rows + tap * tiles * kTileBytes + r_dft * row_bytes,
                            get_noc_addr(slot * 3 + tap, shadow_conv) + first * 64, row_bytes);
        }
        // s2 committed: [h2, cur, dft] -> taps 1, 2 of dft row + dft mega row from kX
        noc_async_write(rows + 1 * tiles * kTileBytes + r_dft * row_bytes,
                        get_noc_addr(slot * 3 + 0, history) + first * 64, row_bytes);
        noc_async_write(rows + 2 * tiles * kTileBytes + r_dft * row_bytes,
                        get_noc_addr(slot * 3 + 1, history) + first * 64, row_bytes);
        const uint64_t newest = get_noc_addr(slot * 3 + 2, history) + first * 64;
        const uint32_t face_row_dft = r_dft * 32;  // r_dft in {1, 3} < 16
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            noc_async_write(x + tile * kTileBytes + face_row_dft, newest + tile * 64, 32);
            noc_async_write(x + tile * kTileBytes + face_row_dft + 512, newest + tile * 64 + 32, 32);
        }
    }
    noc_async_write_barrier();
}
