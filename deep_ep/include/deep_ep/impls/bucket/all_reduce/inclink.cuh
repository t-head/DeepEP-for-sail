#pragma once

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/impls/bucket/lsa_reduce.cuh>
#include <deep_ep/layout/bucket/workspace.cuh>

namespace deep_ep::bucket {

template <int kNumRanks, int kNumSMs, int kNumThreads,
          int64_t kNumTimeoutCycles, bool kWithScale, int kContextIdx,
          int kNumBlocksPerStep = 4, int kNumPeersPerBatch = 2>
__global__ void __launch_bounds__(kNumThreads, 1)
nvlink_all_reduce(const pcclDevComm_t pccl_dev_comm, const pcclWindow_t window,
                  void* workspace_ptr,
                  void* buffer,
                  const float scale,
                  const int num_buckets,
                  const __grid_constant__ comm::BucketList buckets) {
    constexpr int kNumWarps = kNumThreads / 32;

    // Indices
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx();
    const auto lane_idx = ptx::get_lane_idx();
    const auto rank_idx = pcclTeamLsa(pccl_dev_comm).rank;

    // Symmetric views of the buffer on every rank
    const comm::PCCLGin gin(pccl_dev_comm, window, 0);
    __shared__ int8_t* lsa_buffers[kNumRanks];
    get_lsa_buffers<kNumRanks>(gin, buffer, lsa_buffers, thread_idx);

    // Barrier to ensure data is arrived
    auto& workspace = *static_cast<layout::BucketWorkspace*>(workspace_ptr);
    auto& barrier_signals = workspace.signals[kContextIdx].barrier;
    comm::gpu_barrier<true, 1, kNumRanks,
                      kNumSMs, kNumThreads, 1,
                      kNumTimeoutCycles, comm::kKernelBarrierTag, false, true, true>(
        gin, barrier_signals, 0, rank_idx, sm_idx, thread_idx);

    // Reduce-scatter phase: only the owner writes its shard, so no rank overwrites peer input.
    for (int bucket_idx = 0; bucket_idx < num_buckets; ++ bucket_idx) {
        // NOTES: the bucket covers the full tensor, each rank owns one shard of it
        const auto& bucket = buckets[bucket_idx];
        const auto num_shard_bytes = bucket.num_bytes / kNumRanks;
        const auto shard_offset = bucket.offset + rank_idx * num_shard_bytes;

        // TODO: merge iterations between buckets
        lsa_reduce<kNumRanks, kNumSMs * kNumWarps, kNumBlocksPerStep, kNumPeersPerBatch, kWithScale>(
            lsa_buffers, rank_idx, sm_idx * kNumWarps + warp_idx, lane_idx,
            shard_offset, num_shard_bytes, scale,
            [=](const int64_t& offset, uint4& value) {
                ptx::bulk_store_local_cg(lsa_buffers[rank_idx] + offset, value);
            },
            [=](const int64_t& offset, const float4& value) {
                *reinterpret_cast<float4*>(lsa_buffers[rank_idx] + offset) = value;
            });
    }

    // Do not start all-gather until every owner has finished reading all peer inputs.
    comm::gpu_barrier<true, 1, kNumRanks,
                      kNumSMs, kNumThreads, 1,
                      kNumTimeoutCycles, comm::kKernelBarrierTag, true, true, true>(
        gin, barrier_signals, 0, rank_idx, sm_idx, thread_idx);

    // All-gather phase: each warp broadcasts blocks of this rank's reduced shard.
    for (int bucket_idx = 0; bucket_idx < num_buckets; ++ bucket_idx) {
        const auto& bucket = buckets[bucket_idx];
        const auto num_shard_bytes = bucket.num_bytes / kNumRanks;
        const auto shard_offset = bucket.offset + rank_idx * num_shard_bytes;
        constexpr int kChunkBytes = 32 * 1024;
        const int num_chunks = static_cast<int>(math::ceil_div<int64_t>(num_shard_bytes, kChunkBytes));
        for (int chunk = sm_idx * kNumWarps + warp_idx; chunk < num_chunks; chunk += kNumSMs * kNumWarps) {
            const int64_t offset = shard_offset + static_cast<int64_t>(chunk) * kChunkBytes;
            const int bytes = static_cast<int>(min(static_cast<int64_t>(kChunkBytes),
                                                   shard_offset + num_shard_bytes - offset));
            lsa_broadcast<kNumRanks>(lsa_buffers[rank_idx] + offset, lsa_buffers,
                                    offset, bytes, lane_idx, rank_idx);
        }
    }

    // Ensure no overlapping writes
    comm::gpu_barrier<true, 1, kNumRanks,
                      kNumSMs, kNumThreads, 1,
                      kNumTimeoutCycles, comm::kKernelBarrierTag, true, true, false>(
        gin, barrier_signals, 0, rank_idx, sm_idx, thread_idx);
}

}  // namespace deep_ep::bucket
