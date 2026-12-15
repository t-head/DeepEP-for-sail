#pragma once

#include <deep_ep/legacy/common/utils.cuh>

namespace deep_ep::legacy::internode_ll {

template <bool kRemote>
__device__ __forceinline__ void store_bulk_512b(int4* dst, const int4& value) {
    if constexpr (kRemote)
        st_na_global_rmt(dst, value);
    else
        st_na_global_bulk(dst, value);
}

template <bool kRemote>
__device__ __forceinline__ void store_bulk_256b(int4* dst, const uint2& value) {
    if constexpr (kRemote)
        __ppu_remote_store_bulk_volatile_b32x2(dst, value);
    else
        __ppu_global_store_bulk_volatile_b32x2(dst, value);
}

template <bool kRemote>
__device__ __forceinline__ void store_bulk_128b(int4* dst, uint32_t value) {
    if constexpr (kRemote)
        __ppu_remote_store_bulk_volatile_b32(dst, value);
    else
        __ppu_global_store_bulk_volatile_b32(dst, value);
}

template <int kCount, bool kRemote, int kBatch = 4>
__device__ __forceinline__ void copy_dispatch_shared_impl(
        const int4* source, int4* destination, int lane_id) {
    const auto words = reinterpret_cast<const int*>(source);
    auto load_chunk_512b = [&](int offset) -> int4 {
        const int base = offset * 4 + lane_id;
        return {words[base], words[base + 32], words[base + 64], words[base + 96]};
    };

    // Batch kBatch x 512B chunks (4 * kBatch VGPRs) per iteration: issues SMEM loads
    // back-to-back before issuing bulk stores so SMEM wait latency is amortized and
    // next-iteration SMEM loads do not immediately hit WAR stalls on in-flight stores.
    // Callers with tight register budgets (e.g. half-CU kNumBlocksPerSm > 1) pass kBatch=1.
    constexpr int kMainChunks = kCount / 32;
    constexpr int kMainEnd = kMainChunks * 32;
    constexpr int kBatchedChunks = (kMainChunks / kBatch) * kBatch;
    if constexpr (kBatchedChunks > 0) {
        #pragma unroll 1
        for (int c = 0; c < kBatchedChunks; c += kBatch) {
            int4 vals[kBatch];
            #pragma unroll
            for (int b = 0; b < kBatch; ++b)
                vals[b] = load_chunk_512b((c + b) * 32);
            #pragma unroll
            for (int b = 0; b < kBatch; ++b)
                store_bulk_512b<kRemote>(destination + (c + b) * 32, vals[b]);
        }
    }
    constexpr int kRemChunks = kMainChunks - kBatchedChunks;
    if constexpr (kRemChunks > 0) {
        int4 vals[kRemChunks];
        #pragma unroll
        for (int b = 0; b < kRemChunks; ++b)
            vals[b] = load_chunk_512b((kBatchedChunks + b) * 32);
        #pragma unroll
        for (int b = 0; b < kRemChunks; ++b)
            store_bulk_512b<kRemote>(destination + (kBatchedChunks + b) * 32, vals[b]);
    }

    // Batch remaining 256B (16 int4) and 128B (8 int4) tail SMEM loads before issuing stores.
    constexpr int kRemAfter32 = kCount - kMainEnd;
    constexpr bool kHas16 = (kRemAfter32 >= 16);
    constexpr int kAfter16 = kMainEnd + (kHas16 ? 16 : 0);
    constexpr int kRemAfter16 = kCount - kAfter16;
    constexpr bool kHas8 = (kRemAfter16 >= 8);
    constexpr int kAfter8 = kAfter16 + (kHas8 ? 8 : 0);

    uint2 val16{};
    uint32_t val8 = 0;
    if constexpr (kHas16) {
        const int base = kMainEnd * 4 + lane_id;
        val16 = {static_cast<uint32_t>(words[base]), static_cast<uint32_t>(words[base + 32])};
    }
    if constexpr (kHas8) {
        val8 = static_cast<uint32_t>(words[kAfter16 * 4 + lane_id]);
    }
    if constexpr (kHas16)
        store_bulk_256b<kRemote>(destination + kMainEnd, val16);
    if constexpr (kHas8)
        store_bulk_128b<kRemote>(destination + kAfter16, val8);
    if constexpr (kAfter8 < kCount) {
        for (int i = kAfter8 + lane_id; i < kCount; i += 32)
            st_cg_global(destination + i, source[i]);
    }
}

template <int kCount, int kBatch = 4>
__device__ __forceinline__ void copy_dispatch_shared(
        const int4* source, int4* destination, int lane_id, bool remote) {
    if (remote)
        copy_dispatch_shared_impl<kCount, true, kBatch>(source, destination, lane_id);
    else
        copy_dispatch_shared_impl<kCount, false, kBatch>(source, destination, lane_id);
}

}  // namespace deep_ep::legacy::internode_ll
