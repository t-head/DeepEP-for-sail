#pragma once

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/impls/bucket/lsa_reduce.cuh>
#include <deep_ep/layout/bucket/workspace.cuh>

namespace deep_ep::bucket {

template <int kNumRanks, int kNumSMs, int kNumThreads,
          int64_t kNumTimeoutCycles, bool kWithScale, int kContextIdx,
          int kNumBlocksPerStep = 4, int kNumPeersPerBatch = 4>
__global__ void __launch_bounds__(kNumThreads, 1)
lsa_all_reduce(const pcclDevComm_t pccl_dev_comm, const pcclWindow_t window,
                  void* workspace_ptr,
                  void* buffer,
                  const float scale,
                  const int num_buckets,
                  const __grid_constant__ comm::BucketList buckets) {
    constexpr int kNumWarps = kNumThreads / 32;
    constexpr int kNumPeers = kNumRanks - 1;

    // Indices
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx();
    const auto rank_idx = pcclTeamLsa(pccl_dev_comm).rank;

    // Symmetric views of the buffer on every rank (doubled remote peer ring for modulo-free staggering)
    const comm::PCCLGin gin(pccl_dev_comm, window, 0);
    int8_t* local_buffer = nullptr;
    __shared__ int8_t* lsa_peers[2 * kNumPeers];
    get_lsa_peer_ring<kNumRanks>(gin, buffer, rank_idx, local_buffer, lsa_peers, thread_idx);

    // Per-CTA entry barrier: each CTA syncs directly with its peer CTA without cooperative grid sync.
    // Stream ordering guarantees prior kernels finished writing all peers' input buffers before entry.
    auto& workspace = *static_cast<layout::BucketWorkspace*>(workspace_ptr);
    auto& lsa_sync = workspace.signals[kContextIdx].lsa_sync;
    lsa_block_barrier<kNumRanks, kNumSMs, kNumThreads, kNumTimeoutCycles, /*kWaitWrites=*/false>(
        gin, lsa_sync, rank_idx, sm_idx, thread_idx);

    // Fused one-shot reduce + broadcast over this rank's owned shard:
    // Only this rank reads any peer's input for its owned shard, so once reduced in registers
    // it can immediately broadcast to all ranks with no middle barrier and full-duplex RX/TX overlap.
    lsa_reduce_buckets_ring<kNumRanks, kNumBlocksPerStep, kNumPeersPerBatch, kWithScale,
                            /*kFullTensor=*/true, /*kBroadcastResult=*/true>(
        buckets, num_buckets, local_buffer, lsa_peers, rank_idx,
        sm_idx * kNumWarps + warp_idx, kNumSMs * kNumWarps,
        sm_idx * kNumThreads + thread_idx, kNumSMs * kNumThreads, scale);

    // Ensure all local and remote broadcasts are visible before kernel exit
    lsa_block_barrier<kNumRanks, kNumSMs, kNumThreads, kNumTimeoutCycles, /*kWaitWrites=*/true>(
        gin, lsa_sync, rank_idx, sm_idx, thread_idx);
}

}  // namespace deep_ep::bucket
