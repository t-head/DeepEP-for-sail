#pragma once

#include <cstdint>
#include <limits>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/layout/common/barrier.cuh>

namespace deep_ep::layout {

__forceinline__ __device__ __host__ constexpr int64_t get_pp_storage_bytes(int64_t tensor_bytes, int inflight) {
    EP_UNIFIED_ASSERT(tensor_bytes > 0 and tensor_bytes % kNumRDMAAlignmentBytes == 0 and inflight > 0);
    EP_UNIFIED_ASSERT(tensor_bytes <= (std::numeric_limits<int64_t>::max() -
                      (kNumAllocationAlignmentBytes - 1)) / 4 / inflight);
    return math::constexpr_align<int64_t>(4 * tensor_bytes * inflight, kNumAllocationAlignmentBytes);
}

__forceinline__ __device__ __host__ constexpr int64_t get_pp_slot_offset(
    int side, int inflight, int64_t slot, int64_t tensor_bytes) {
    return (static_cast<int64_t>(side) * inflight + slot) * tensor_bytes;
}

// Pipeline-parallel send/recv state, indexed by the ring direction
struct alignas(kNumRDMAAlignmentBytes) PPSignals {
    BarrierSignals barrier;
    int64_t send_count[2] = {};
    int64_t recv_count[2] = {};
    int64_t arrival[2][2] = {};  // Ring direction, QP index
    int64_t release[2] = {};
};
EP_STATIC_ASSERT(sizeof(PPSignals) <= kNumMaxSignalBytes, "Too many signals");

}  // namespace deep_ep::layout
