#pragma once

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/common/utils.cuh>
#include <deep_ep/impls/bucket/lsa_reduce.cuh>
#include <deep_ep/layout/bucket/workspace.cuh>

namespace deep_ep::bucket {


template <int kNumRDMARanks, int kNumNVLRanks,
          int kNumSMs,
          int kNumLocalWarps, int kNumLocalWarpsPerGroup, int kNumIssueWarps, int kNumReduceWarps,
          int kNumQPs,
          int64_t kNumTimeoutCycles, bool kWithScale, int kContextIdx,
          int kNumChunkBytes = 32 * 1024,
          int kNumThreads = (kNumLocalWarps + kNumIssueWarps + kNumReduceWarps) * 32,
          int kNumLocalGroups = kNumLocalWarps / kNumLocalWarpsPerGroup,
          int kNumLocalThreadsPerGroup = kNumLocalWarpsPerGroup * 32>
__global__ void __launch_bounds__(kNumThreads, 1)
hybrid_reduce_scatter(const pcclDevComm_t pccl_dev_comm, const pcclWindow_t window,
                      void* workspace_ptr, void* buffer,
                      const float scale,
                      const int num_buckets,
                      const __grid_constant__ comm::BucketList buckets) {
    // Check slots
    // Chunk indices fit in int for every supported workspace size.
    constexpr int kNumIssueChunksPerBatch = 2;
    constexpr int kNumSlotsPerRank = std::min(
        layout::ChunkStorage::kNumBytes / kNumChunkBytes / kNumRDMARanks,
        layout::ReduceScatterSignals::kNumTotalSlots / kNumRDMARanks);
    EP_STATIC_ASSERT(kNumSlotsPerRank > 0, "Insufficient chunk storage for hybrid reduce-scatter");
    EP_STATIC_ASSERT(kNumLocalWarps % kNumLocalWarpsPerGroup == 0,
                     "Local warps must be evenly divided across groups");
    EP_STATIC_ASSERT(kNumIssueWarps == kNumLocalGroups,
                     "Each local group requires one issue warp");
    EP_STATIC_ASSERT(kNumLocalWarps % 4 == 0 and (kNumIssueWarps + kNumReduceWarps) % 4 == 0,
                     "Register roles must align to warp groups");
    EP_STATIC_ASSERT(kNumRDMARanks <= 32, "Insufficient issue lanes for RDMA peers");
    EP_STATIC_ASSERT(kNumRDMARanks * kNumSlotsPerRank <= layout::ReduceScatterSignals::kNumTotalSlots,
                     "Reduce-scatter slots exceed the signal workspace");

    // Barriers
    constexpr int kLocalBarrierBaseIdx = 1;
    EP_STATIC_ASSERT(kLocalBarrierBaseIdx + kNumLocalGroups - 1 < 16, "Too many local groups for named barriers");

    // Indices
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx();
    const auto lane_idx = ptx::get_lane_idx();
    const auto rdma_rank_idx = pcclTeamRail(pccl_dev_comm).rank;
    const auto nvl_rank_idx = pcclTeamLsa(pccl_dev_comm).rank;
    const auto global_thread_idx = sm_idx * kNumThreads + thread_idx;

    // Init Gin
    constexpr int kNumChannelsPerSM = kNumLocalGroups + kNumReduceWarps;
    constexpr int kNumUsedQPs = std::min(kNumQPs, kNumSMs * kNumChannelsPerSM);
    const int channel_idx = warp_idx < kNumLocalWarps ?
        warp_idx / kNumLocalWarpsPerGroup : warp_idx - kNumLocalWarps;
    const auto [qp_idx, sharing_mode] =
        comm::get_qp_mode<kNumSMs, kNumQPs, kNumChannelsPerSM>(sm_idx, channel_idx);
    const comm::PCCLGin gin(pccl_dev_comm, window, qp_idx, sharing_mode);

    __shared__ int8_t* lsa_buffers[kNumNVLRanks];
    get_lsa_buffers<kNumNVLRanks>(gin, buffer, lsa_buffers, thread_idx);

    auto& workspace = *static_cast<layout::BucketWorkspace*>(workspace_ptr);
    auto& bucket_signals = workspace.signals[kContextIdx];
    auto& barrier_signals = bucket_signals.barrier;
    auto& signals = bucket_signals.reduce_scatter;

    // Every launch starts a fresh receive-credit ring; zero only the slots used by this call.
    int num_total_chunks = 0;
    for (int b = 0; b < num_buckets; ++ b)
        num_total_chunks += static_cast<int>(math::ceil_div<int64_t>(buckets[b].num_bytes, kNumChunkBytes));
    const int num_used_slots = min(kNumSlotsPerRank, num_total_chunks);
    for (int i = global_thread_idx; i < kNumRDMARanks * num_used_slots; i += kNumSMs * kNumThreads) {
        const int peer_rank_idx = i / num_used_slots;
        const int slot_idx = i % num_used_slots;
        ptx::st_relaxed_sys(signals.get_head_ptr<kNumSlotsPerRank>(peer_rank_idx, slot_idx), int64_t(0));
        ptx::st_relaxed_sys(signals.get_tail_ptr<kNumSlotsPerRank>(peer_rank_idx, slot_idx), int64_t(0));
    }
    __ppu_wait_vstcnt(0);
    comm::gpu_barrier<true, kNumRDMARanks, kNumNVLRanks,
                      kNumSMs, kNumThreads, kNumQPs,
                      kNumTimeoutCycles, comm::kKernelBarrierTag,
                      false, true, true>(
        gin, barrier_signals, rdma_rank_idx, nvl_rank_idx,
        sm_idx, thread_idx);

    // Different warp roles
    if (warp_idx < kNumLocalWarps) {
        // Local reduce
        constexpr int kNumGlobalLocalGroups = kNumSMs * kNumLocalGroups;
        const int local_group_idx = warp_idx / kNumLocalWarpsPerGroup;
        const int local_warp_idx = warp_idx % kNumLocalWarpsPerGroup;

        // NOTES: must visit the same chunk sequence as the paired issue warp
        auto iterator = layout::ChunkIterator<kNumChunkBytes, kNumGlobalLocalGroups>(num_buckets, buckets, sm_idx * kNumLocalGroups + local_group_idx);
        while (iterator.next()) {
            // LSA domain reduction
            #pragma unroll 1
            for (int peer_begin = 0; peer_begin < kNumRDMARanks; peer_begin += kNumIssueChunksPerBatch) {
                const int num_batch_peers = min(kNumIssueChunksPerBatch, kNumRDMARanks - peer_begin);
                #pragma unroll 1
                for (int i = 0; i < num_batch_peers; ++ i) {
                    const auto dst_rdma_rank_idx = (rdma_rank_idx + peer_begin + i) % kNumRDMARanks;
                    const auto dst_rank_idx = dst_rdma_rank_idx * kNumNVLRanks + nvl_rank_idx;
                    const auto src_offset = iterator.bucket.offset + dst_rank_idx * iterator.bucket.num_bytes + iterator.chunk_offset_in_bucket;
                    const auto local_buffer = lsa_buffers[nvl_rank_idx];
                    lsa_reduce<kNumNVLRanks, kNumLocalWarpsPerGroup, 4, 4, false>(
                        lsa_buffers, nvl_rank_idx, local_warp_idx, lane_idx,
                        src_offset, iterator.num_chunk_bytes, scale,
                        [=](const int64_t& offset, uint4& value) { lsa_bulk_store_local(local_buffer + offset, value); },
                        [=](const int64_t& offset, const float4& value) { __stcg(reinterpret_cast<float4*>(local_buffer + offset), value); });
                }

                // Hand this batch to the issue warp once all L1-bypassing (.kp2) stores reach L2/system.
                __ppu_wait_vstcnt(0);
                __ppu_threadfence_system_uncache();
                // Notify issue warps
                ptx::named_barrier_unaligned<kNumLocalThreadsPerGroup + 32>(kLocalBarrierBaseIdx + local_group_idx);
            }
        }
    } else {
        if (warp_idx < kNumLocalWarps + kNumIssueWarps) {
            // RDMA issue
            constexpr int kNumGlobalLocalGroups = kNumSMs * kNumLocalGroups;
            const auto local_group_idx = warp_idx - kNumLocalWarps;
            const auto chunks = layout::ChunkView2D<kNumRDMARanks, kNumSlotsPerRank, kNumChunkBytes>{workspace.chunk_storage};

            // NOTES: must visit the same chunk sequence as the paired local group
            auto iterator = layout::ChunkIterator<kNumChunkBytes, kNumGlobalLocalGroups>(num_buckets, buckets, sm_idx * kNumLocalGroups + local_group_idx);
            while (iterator.next()) {
                const int slot_idx = iterator.chunk_idx % kNumSlotsPerRank;
                const int head_target = iterator.chunk_idx / kNumSlotsPerRank;
                #pragma unroll 1
                for (int peer_begin = 0; peer_begin < kNumRDMARanks; peer_begin += kNumIssueChunksPerBatch) {
                    const int num_batch_peers = min(kNumIssueChunksPerBatch, kNumRDMARanks - peer_begin);
                    const int dst_rdma_rank_idx = (rdma_rank_idx + peer_begin + lane_idx) % kNumRDMARanks;
                    const int dst_rank_idx = dst_rdma_rank_idx * kNumNVLRanks + nvl_rank_idx;
                    const auto src_ptr = math::advance_ptr<float4>(
                        buffer, iterator.bucket.offset + dst_rank_idx * iterator.bucket.num_bytes + iterator.chunk_offset_in_bucket);
                    const auto head_ptr = signals.get_head_ptr<kNumSlotsPerRank>(dst_rdma_rank_idx, slot_idx);
                    const auto tail_ptr = signals.get_tail_ptr<kNumSlotsPerRank>(rdma_rank_idx, slot_idx);

                    // Wait until the previous generation has been consumed
                    // NOTES: this only depends on the remote consumers, so it overlaps with the local reduction
                    comm::timeout_while<kNumTimeoutCycles>(lane_idx < num_batch_peers, [=](const bool& is_last_check) {
                        const auto head = ptx::ld_volatile<int64_t>(head_ptr);
                        if (head >= head_target)
                            return true;

                        if (is_last_check) {
                            printf("DeepEP hybrid reduce-scatter send timeout: RDMA rank %d, NVL rank %d, "
                                   "peer %d, chunk %d, head target %d, head %lld\n",
                                   rdma_rank_idx, nvl_rank_idx, dst_rdma_rank_idx,
                                   iterator.chunk_idx, head_target, static_cast<long long>(head));
                        }
                        return false;
                    });

                    // Wait reduction finish
                    ptx::named_barrier_unaligned<kNumLocalThreadsPerGroup + 32>(kLocalBarrierBaseIdx + local_group_idx);

                    // Issue RDMA
                    if (lane_idx < num_batch_peers and dst_rdma_rank_idx == rdma_rank_idx) {
                        // The local chunk is already in L2; signal local reduce warp without L2 wbinv
                        ptx::red_add(tail_ptr, static_cast<int64_t>(1));
                    } else if (lane_idx < num_batch_peers) {
                        // Push the reduced chunk and publish its arrival
                        gin.put<pcclTeamTagRail>(
                            chunks.get_chunk_ptr(rdma_rank_idx, slot_idx),
                            src_ptr, iterator.num_chunk_bytes, dst_rdma_rank_idx,
                            pcclGinOptFlagsDefault,
                            pcclGin_VASignalAdd(window, gin.get_sym_offset(tail_ptr), 1));
                    }
                    __syncwarp();
                }
            }
        } else {
            // Preserve the receive order and credit protocol; a whole warp performs the register reduction.
            constexpr int kNumGlobalReduceWarps = kNumSMs * kNumReduceWarps;
            const int rank_idx = rdma_rank_idx * kNumNVLRanks + nvl_rank_idx;
            const int reduce_warp_idx = warp_idx - kNumLocalWarps - kNumIssueWarps;
            const auto chunks = layout::ChunkView2D<kNumRDMARanks, kNumSlotsPerRank, kNumChunkBytes>{workspace.chunk_storage};
            auto iterator = layout::ChunkIterator<kNumChunkBytes, kNumGlobalReduceWarps>(
                num_buckets, buckets, sm_idx * kNumReduceWarps + reduce_warp_idx);
            while (iterator.next()) {
                const auto slot_idx = iterator.chunk_idx % kNumSlotsPerRank;
                const auto tail_target = iterator.chunk_idx / kNumSlotsPerRank + 1;
                const auto head_ptr = signals.get_head_ptr<kNumSlotsPerRank>(rdma_rank_idx, slot_idx);
                const auto dst_ptr = math::advance_ptr<float>(buffer,
                    iterator.bucket.offset + rank_idx * iterator.bucket.num_bytes + iterator.chunk_offset_in_bucket);
                for (int i = 0; i < kNumRDMARanks; ++ i) {
                    const int src_rdma_rank_idx = (rdma_rank_idx - i + kNumRDMARanks) % kNumRDMARanks;
                    const auto tail_ptr = signals.get_tail_ptr<kNumSlotsPerRank>(src_rdma_rank_idx, slot_idx);
                    comm::timeout_while<kNumTimeoutCycles>([=](const bool& last) {
                        const auto tail = ptx::ld_volatile<int64_t>(tail_ptr);
                        if (last and tail < tail_target and lane_idx == 0)
                            printf("Hybrid RS timeout r=%d n=%d peer=%d chunk=%d tail=%lld\n",
                                   rdma_rank_idx, nvl_rank_idx, src_rdma_rank_idx,
                                   iterator.chunk_idx, static_cast<long long>(tail));
                        return tail >= tail_target;
                    });
                    __syncwarp();
                    if (i == 0) {
                        if (lane_idx == 0)
                            ptx::red_add(head_ptr, static_cast<int64_t>(1));
                        continue;
                    }
                    const auto recv_ptr = chunks.get_chunk_ptr(src_rdma_rank_idx, slot_idx);
                    if constexpr (kWithScale) {
                        if (i == kNumRDMARanks - 1)
                            reduce_add_local<true>(dst_ptr, recv_ptr, iterator.num_chunk_bytes, scale, lane_idx);
                        else
                            reduce_add_local<false>(dst_ptr, recv_ptr, iterator.num_chunk_bytes, scale, lane_idx);
                    } else {
                        reduce_add_local<false>(dst_ptr, recv_ptr, iterator.num_chunk_bytes, scale, lane_idx);
                    }
                    __ppu_wait_vstcnt(0);
                    __syncwarp();
                    if (iterator.chunk_idx < iterator.num_total_chunks - kNumSlotsPerRank and lane_idx == 0)
                        gin.put_value<pcclTeamTagRail>(head_ptr, static_cast<int64_t>(tail_target), src_rdma_rank_idx);
                    __syncwarp();
                }
            }
        }
    }

    // Barrier to ensure data arrival
    comm::gpu_barrier<true, kNumRDMARanks, kNumNVLRanks,
                      kNumSMs, kNumThreads, kNumUsedQPs,
                      kNumTimeoutCycles, comm::kKernelBarrierTag,
                      true, true, false>(
        gin, barrier_signals, rdma_rank_idx, nvl_rank_idx,
        sm_idx, thread_idx);
}

}  // namespace deep_ep::bucket
