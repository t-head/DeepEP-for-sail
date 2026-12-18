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
    static constexpr int kNumMaxQPs = 2;
    static constexpr int kCopyUnroll = 4;
    static constexpr int64_t kCopyBulkAlignBytes = 512;

    BarrierSignals barrier;
    int64_t send_count[2] = {};
    int64_t recv_count[2] = {};
    int64_t arrival[2][kNumMaxQPs] = {};  // Ring direction, QP index
    int64_t release[2] = {};
    int send_done[2] = {};       // Per-direction CTA completion counter (non-cooperative send)
    int recv_done[2] = {};       // Per-direction CTA completion counter (non-cooperative recv)
};
EP_STATIC_ASSERT(sizeof(PPSignals) <= kNumMaxSignalBytes, "Too many signals");

// Derive active CTA count from transfer bytes and warp-wave granularity so small tensors avoid
// idle CTAs, cross-CTA atomic contention, and unnecessary SM occupancy.
__forceinline__ __device__ __host__ constexpr int get_pp_effective_num_sms(
    int64_t num_x_bytes, int num_warps, int max_sms) {
    EP_UNIFIED_ASSERT(num_x_bytes > 0 and num_warps > 0 and max_sms > 0);
    const int64_t min_bytes_per_cta =
        static_cast<int64_t>(num_warps) * PPSignals::kCopyUnroll * PPSignals::kCopyBulkAlignBytes;
    const int64_t needed_sms = math::constexpr_ceil_div(num_x_bytes, min_bytes_per_cta);
    if (needed_sms < 1)
        return 1;
    return needed_sms > max_sms ? max_sms : static_cast<int>(needed_sms);
}

}  // namespace deep_ep::layout
