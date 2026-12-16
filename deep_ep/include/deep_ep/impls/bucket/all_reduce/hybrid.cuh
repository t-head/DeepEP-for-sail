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
          int kNumLocalWarpsPerGroup, int kNumIssueWarps, int kNumReduceWarps, int kNumBroadcastWarps,
          int kNumQPs,
          int64_t kNumTimeoutCycles, bool kWithScale, int kContextIdx,
          int kNumChunkBytes,
          int kNumLocalWarps = kNumLocalWarpsPerGroup * kNumIssueWarps,
          int kNumThreads = (kNumLocalWarps + kNumIssueWarps + kNumReduceWarps + kNumBroadcastWarps) * 32>
__global__ void __launch_bounds__(kNumThreads, 1)
hybrid_all_reduce(const pcclDevComm_t pccl_dev_comm, const pcclWindow_t window,
                  void* workspace_ptr, void* buffer,
                  const float scale,
                  const int num_buckets,
                  const __grid_constant__ comm::BucketList buckets) {
    // Check slots
    constexpr int kNumGlobalIssueWarps = kNumSMs * kNumIssueWarps;
    constexpr int kNumGlobalReduceWarps = kNumSMs * kNumReduceWarps;
    constexpr int kMaxSignalSlots = (layout::AllReduceSignals::kNumTotalSlots - kNumGlobalReduceWarps * kNumRDMARanks) / (2 * kNumRDMARanks);
    constexpr int kNumSlots = std::min(layout::ChunkStorage::kNumBytes / kNumChunkBytes / kNumRDMARanks, kMaxSignalSlots);
    constexpr int kNumSignalSlots = 2 * kNumRDMARanks * kNumSlots + kNumGlobalReduceWarps * kNumRDMARanks;
    EP_STATIC_ASSERT(kNumRDMARanks > 1 and kNumRDMARanks <= 128 and kNumNVLRanks > 1,
                     "Unsupported hybrid topology");
    EP_STATIC_ASSERT(kNumSMs >= 2 and kNumSlots > 0, "Invalid ring or SM count");
    EP_STATIC_ASSERT(kNumSignalSlots <= layout::AllReduceSignals::kNumTotalSlots,
                     "Hybrid all-reduce signals exceed the workspace");

    // Warp roles
    constexpr int kNumEmissionLanes = 8;
    constexpr int kNumPartitions = kNumBroadcastWarps / kNumReduceWarps;
    EP_STATIC_ASSERT(kNumLocalWarps % 4 == 0 and (kNumIssueWarps + kNumReduceWarps + kNumBroadcastWarps) % 4 == 0,
                     "Invalid warp groups");
    EP_STATIC_ASSERT(kNumBroadcastWarps >= kNumReduceWarps and kNumBroadcastWarps % kNumReduceWarps == 0 and
                     kNumPartitions <= kNumRDMARanks and math::constexpr_ceil_div(kNumRDMARanks, kNumPartitions) <= 32,
                     "Each broadcast lane must own at most one AG stream");

    // Barriers
    constexpr int kLocalBarrierBaseIdx = 1;
    EP_STATIC_ASSERT(kNumIssueWarps > 0 and kLocalBarrierBaseIdx + kNumIssueWarps - 1 < 16,
                     "Invalid named barrier count");

    // Indices
    const int sm_idx = blockIdx.x;
    const int thread_idx = threadIdx.x;
    const int warp_idx = ptx::get_warp_idx();
    const int lane_idx = ptx::get_lane_idx();
    const int rdma_rank_idx = pcclTeamRail(pccl_dev_comm).rank;
    const int nvl_rank_idx = pcclTeamLsa(pccl_dev_comm).rank;

    // Init Gin
    constexpr int kNumChannels = kNumIssueWarps + kNumReduceWarps;
    const int channel_idx = warp_idx < kNumLocalWarps ?
        warp_idx / kNumLocalWarpsPerGroup : (warp_idx - kNumLocalWarps) % kNumChannels;
    const auto [qp_idx, sharing_mode] =
        comm::get_qp_mode<kNumSMs, kNumQPs, kNumChannels>(sm_idx, channel_idx);
    const comm::PCCLGin gin(pccl_dev_comm, window, qp_idx, sharing_mode);

    __shared__ int8_t* lsa_buffers[kNumNVLRanks];
    get_lsa_buffers<kNumNVLRanks>(gin, buffer, lsa_buffers, thread_idx);

    auto& workspace = *static_cast<layout::BucketWorkspace*>(workspace_ptr);
    auto& signals = workspace.signals[kContextIdx].all_reduce;
    auto& barrier_signals = workspace.signals[kContextIdx].barrier;
    const auto bcst_head = signals.counters;
    const auto rs_tail = bcst_head + kNumRDMARanks * kNumSlots;
    const auto ag_tail = rs_tail + kNumRDMARanks * kNumSlots;
    const auto chunks = layout::ChunkView2D<kNumRDMARanks, kNumSlots, kNumChunkBytes>{workspace.chunk_storage};

    // Every launch starts with fresh signal counters; zero only the slots used by this call.
    int num_total_chunks = 0;
    for (int b = 0; b < num_buckets; ++ b)
        num_total_chunks += static_cast<int>(math::ceil_div<int64_t>(buckets[b].num_bytes, kNumChunkBytes));
    const int num_used_slots = min(kNumSlots, math::ceil_div(num_total_chunks, kNumNVLRanks * kNumRDMARanks));
    const int global_thread_idx = sm_idx * kNumThreads + thread_idx;
    const int total_threads = kNumSMs * kNumThreads;
    for (int i = global_thread_idx; i < kNumRDMARanks * num_used_slots; i += total_threads) {
        const int owner = i / num_used_slots;
        const int slot = i % num_used_slots;
        ptx::st_relaxed_sys(bcst_head + owner * kNumSlots + slot, int64_t(0));
        ptx::st_relaxed_sys(rs_tail + owner * kNumSlots + slot, int64_t(0));
    }
    for (int i = global_thread_idx; i < kNumGlobalReduceWarps * kNumRDMARanks; i += total_threads)
        ptx::st_relaxed_sys(ag_tail + i, int64_t(0));
    __ppu_wait_vstcnt(0);

    comm::gpu_barrier<true, kNumRDMARanks, kNumNVLRanks,
                      kNumSMs, kNumThreads, kNumQPs,
                      kNumTimeoutCycles, comm::kKernelBarrierTag, false, true, true>(
        gin, barrier_signals, rdma_rank_idx, nvl_rank_idx,
        sm_idx, thread_idx);

    // Different warp roles
    if (warp_idx < kNumLocalWarps) {
        // Intra-node reduction
        const int group_idx = warp_idx / kNumLocalWarpsPerGroup;
        const int group_warp_idx = warp_idx % kNumLocalWarpsPerGroup;
        const int global_group_idx = sm_idx * kNumIssueWarps + group_idx;
        auto iterator = layout::ChunkIterator<kNumChunkBytes, kNumNVLRanks * kNumGlobalIssueWarps>(
            num_buckets, buckets, nvl_rank_idx + kNumNVLRanks * global_group_idx);
        while (iterator.next()) {
            const auto local_buffer = lsa_buffers[nvl_rank_idx];
            lsa_reduce<kNumNVLRanks, kNumLocalWarpsPerGroup, 4, 4, kWithScale>(
                lsa_buffers, nvl_rank_idx, group_warp_idx, lane_idx,
                iterator.bucket.offset + iterator.chunk_offset_in_bucket, iterator.num_chunk_bytes, scale,
                [=](const int64_t& offset, uint4& value) { lsa_bulk_store_local(local_buffer + offset, value); },
                [=](const int64_t& offset, const float4& value) { __stcg(reinterpret_cast<float4*>(local_buffer + offset), value); });
            __ppu_wait_vstcnt(0);
            __ppu_threadfence_system_uncache();
            // Notify the issue warp
            ptx::named_barrier_unaligned<(kNumLocalWarpsPerGroup + 1) * 32>(kLocalBarrierBaseIdx + group_idx);
        }
    } else {
        if (warp_idx < kNumLocalWarps + kNumIssueWarps) {
            // RS Issue warp
            const int group_idx = warp_idx - kNumLocalWarps;
            const int global_group_idx = sm_idx * kNumIssueWarps + group_idx;
            auto iterator = layout::ChunkIterator<kNumChunkBytes, kNumNVLRanks * kNumGlobalIssueWarps>(
                num_buckets, buckets, nvl_rank_idx + kNumNVLRanks * global_group_idx);
            while (iterator.next()) {
                const int rail_seq = iterator.chunk_idx / kNumNVLRanks;
                const int owner = rail_seq % kNumRDMARanks;
                const int owner_seq = rail_seq / kNumRDMARanks;
                const int slot = owner_seq % kNumSlots;
                const int round = owner_seq / kNumSlots;
                if (ptx::elect_one_sync()) {
                    // Wait until the previous generation has been consumed
                    comm::timeout_while<kNumTimeoutCycles>([&](const bool& last) {
                        const auto head = ptx::ld_volatile<int64_t>(bcst_head + owner * kNumSlots + slot);
                        if (last and head < round)
                            printf("Hybrid all_reduce credit timeout r=%d n=%d owner=%d chunk=%d slot=%d round=%d head=%lld\n",
                                   rdma_rank_idx, nvl_rank_idx, owner, iterator.chunk_idx, slot, round,
                                   static_cast<long long>(head));
                        return head >= round;
                    });
                }
                // Wait for the group's intra-node reduction
                ptx::named_barrier_unaligned<(kNumLocalWarpsPerGroup + 1) * 32>(kLocalBarrierBaseIdx + group_idx);
                if (ptx::elect_one_sync()) {
                    auto* tail = rs_tail + rdma_rank_idx * kNumSlots + slot;
                    if (owner == rdma_rank_idx) {
                        ptx::red_add(tail, static_cast<int64_t>(1));
                    } else {
                        gin.put<pcclTeamTagRail>(
                            chunks.get_chunk_ptr(rdma_rank_idx, slot), math::advance_ptr<void>(buffer, iterator.bucket.offset + iterator.chunk_offset_in_bucket),
                            iterator.num_chunk_bytes, owner, 0,
                            pcclGin_VASignalAdd(window, gin.get_sym_offset(tail), 1));
                    }
                }
                __syncwarp();
            }
        } else if (warp_idx < kNumLocalWarps + kNumChannels) {
            // Reduce warps: Accumulate remote chunks and send fully reduced chunks back
            const int reduce_warp_idx = warp_idx - kNumLocalWarps - kNumIssueWarps;
            const int global_reduce_warp_idx = sm_idx * kNumReduceWarps + reduce_warp_idx;
            auto iterator = layout::ChunkIterator<kNumChunkBytes, kNumNVLRanks * kNumRDMARanks * kNumGlobalReduceWarps>(
                num_buckets, buckets, nvl_rank_idx + kNumNVLRanks * (rdma_rank_idx + kNumRDMARanks * global_reduce_warp_idx));
            while (iterator.next()) {
                const int owner_seq = iterator.chunk_idx / (kNumNVLRanks * kNumRDMARanks);
                const int slot = owner_seq % kNumSlots;
                const int target = owner_seq / kNumSlots + 1;
                const auto input = math::advance_ptr<void>(buffer, iterator.bucket.offset + iterator.chunk_offset_in_bucket);
                const auto out = chunks.get_chunk_ptr(rdma_rank_idx, slot);

                // Wait for all inputs before overwriting this slot's reduced result
                // NOTES: New arrivals also acknowledge consumption of the previous result
                for (int source = lane_idx; source < kNumRDMARanks; source += 32) {
                    comm::timeout_while<kNumTimeoutCycles>([&](const bool& last) {
                        const auto tail = ptx::ld_volatile<int64_t>(rs_tail + source * kNumSlots + slot);
                        if (last and tail < target)
                            printf("Hybrid all_reduce RS timeout r=%d n=%d source=%d chunk=%d slot=%d target=%d tail=%lld\n",
                                   rdma_rank_idx, nvl_rank_idx, source, iterator.chunk_idx, slot, target,
                                   static_cast<long long>(tail));
                        return tail >= target;
                    });
                }
                __syncwarp();
                // Fused local + remote node shard reduction in one pass (avoids redundant copy + RMW)
                reduce_local_all_peers<kNumRDMARanks>(
                    out, input, rdma_rank_idx, iterator.num_chunk_bytes, lane_idx,
                    [&](const int& source) { return chunks.get_chunk_ptr(source, slot); });
                __ppu_wait_vstcnt(0);
                __ppu_threadfence_system_uncache();
                __syncwarp();
                if (ptx::elect_one_sync())
                    ptx::red_add(ag_tail + global_reduce_warp_idx * kNumRDMARanks + rdma_rank_idx,
                                 static_cast<int64_t>(1));
                __syncwarp();

                #pragma unroll 1
                for (int d = lane_idx; lane_idx < kNumEmissionLanes and d < kNumRDMARanks - 1; d += kNumEmissionLanes) {
                    const int peer = (rdma_rank_idx + 1 + d) % kNumRDMARanks;
                    gin.put<pcclTeamTagRail>(
                        math::advance_ptr<void>(buffer, iterator.bucket.offset + iterator.chunk_offset_in_bucket),
                        out, iterator.num_chunk_bytes, peer, 0,
                        pcclGin_VASignalAdd(window, gin.get_sym_offset(ag_tail + global_reduce_warp_idx * kNumRDMARanks + rdma_rank_idx), 1));
                }
                __syncwarp();
            }
        } else {
            // Intra-node broadcast
            const int broadcast_warp_idx = warp_idx - kNumLocalWarps - kNumChannels;
            const int global_reduce_warp_idx = sm_idx * kNumReduceWarps + broadcast_warp_idx % kNumReduceWarps;
            // Each broadcast warp watches a contiguous range of peers
            const int partition_idx = broadcast_warp_idx / kNumReduceWarps;
            const int peer_begin = partition_idx * kNumRDMARanks / kNumPartitions;
            const int peer_end = (partition_idx + 1) * kNumRDMARanks / kNumPartitions;
            const int peer = peer_begin + lane_idx;
            constexpr int kStride = kNumNVLRanks * kNumRDMARanks * kNumGlobalReduceWarps;
            auto iterator = layout::ChunkIterator<kNumChunkBytes, kStride>(
                num_buckets, buckets, nvl_rank_idx + kNumNVLRanks * (peer + kNumRDMARanks * global_reduce_warp_idx));
            iterator.next();
            const int length = peer < peer_end and iterator.chunk_idx < iterator.num_total_chunks
                ? (iterator.num_total_chunks - 1 - iterator.chunk_idx) / kStride + 1 : 0;
            int delivered = 0;

            while (ptx::any(delivered < length)) {
                unsigned ready = 0;
                comm::timeout_while<kNumTimeoutCycles>([&](const bool& last) {
                    const auto arrived = delivered < length ? ptx::ld_volatile<int64_t>(ag_tail + global_reduce_warp_idx * kNumRDMARanks + peer) : delivered;
                    ready = ptx::gather(arrived > delivered);
                    if (last and delivered < length and arrived <= delivered)
                        printf("Hybrid all_reduce AG timeout r=%d n=%d owner=%d j=%d delivered=%d length=%d tail=%lld\n",
                               rdma_rank_idx, nvl_rank_idx, peer, global_reduce_warp_idx, delivered, length,
                               static_cast<long long>(arrived));
                    return ready != 0;
                });
                __syncwarp();
                while (ready) {
                    const int selected_lane_idx = ptx::ffs(ready);
                    const int owner = peer_begin + selected_lane_idx;
                    int chunk_idx = 0;
                    int num_bytes = 0;
                    int64_t offset = 0;
                    if (lane_idx == selected_lane_idx) {
                        chunk_idx = iterator.chunk_idx;
                        num_bytes = iterator.num_chunk_bytes;
                        offset = iterator.bucket.offset + iterator.chunk_offset_in_bucket;
                        iterator.next();
                        ++ delivered;
                    }
                    chunk_idx = ptx::exchange(chunk_idx, selected_lane_idx);
                    num_bytes = ptx::exchange(num_bytes, selected_lane_idx);
                    offset = ptx::exchange(offset, selected_lane_idx);
                    const int slot = chunk_idx / (kNumNVLRanks * kNumRDMARanks) % kNumSlots;
                    if (owner == rdma_rank_idx) {
                        lsa_broadcast<kNumNVLRanks, /*kSkipSelf=*/false>(
                            static_cast<const int8_t*>(chunks.get_chunk_ptr(rdma_rank_idx, slot)),
                            lsa_buffers, offset, num_bytes, lane_idx, nvl_rank_idx);
                    } else {
                        // Remote RDMA put already placed the reduced chunk in local `buffer + offset`.
                        lsa_broadcast<kNumNVLRanks, /*kSkipSelf=*/true>(
                            math::advance_ptr<const int8_t>(buffer, offset),
                            lsa_buffers, offset, num_bytes, lane_idx, nvl_rank_idx);
                    }
                    if (ptx::elect_one_sync())
                        ptx::red_add(bcst_head + owner * kNumSlots + slot, static_cast<int64_t>(1));
                    __syncwarp();
                    ready &= ready - 1;
                }
            }
        }
    }

    comm::gpu_barrier<true, kNumRDMARanks, kNumNVLRanks, kNumSMs, kNumThreads, kNumQPs,
                      kNumTimeoutCycles, comm::kKernelBarrierTag, true, true, false>(
        gin, barrier_signals, rdma_rank_idx, nvl_rank_idx, sm_idx, thread_idx);
}

}  // namespace deep_ep::bucket
