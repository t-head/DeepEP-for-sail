#pragma once

#include <algorithm>
#include <deep_ep/common/cooperative_groups.cuh>
#include <utility>

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/comm/handle.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/pp/workspace.cuh>

namespace deep_ep::pp {

// Returns `(local_idx, peer_idx)`. `local_idx` is this rank's buffer half for the peer (0 for the
// next rank, 1 for the previous rank) and `peer_idx` is the symmetric index the peer uses to
// address the same half.
template <int kNumRanks>
__device__ __forceinline__ std::pair<int, int> get_pp_buffer_offset(
    const int& src_rank_idx, const int& dst_rank_idx) {
    const auto next_rank_idx = (src_rank_idx + 1) % kNumRanks;
    return dst_rank_idx == next_rank_idx ? std::make_pair(0, 1) : std::make_pair(1, 0);
}

// Copy with whole-warp vector loads and stores; every SM takes an interleaved share.
template <int kNumSMs>
__device__ __forceinline__ void pp_warp_copy(void* src, void* dst, const int64_t& num_bytes, const int& sm) {
    EP_DEVICE_ASSERT(num_bytes % sizeof(int4) == 0);
    const auto input = static_cast<const int4*>(src);
    auto output = static_cast<int4*>(dst);
    for (int64_t i = sm * 32 + ptx::get_lane_idx(); i < num_bytes / sizeof(int4); i += kNumSMs * 32)
        output[i] = input[i];
    ptx::fence_acq_rel_sys();
}

// Send `x` to an adjacent rank. `x` is first copied into a local send slot, then pushed into
// the peer's recv slot through Gin. One slot is released back to us once the peer has consumed it.
// Same-direction calls must be ordered because their sequence counters are non-atomic.
template <int kNumSMs,
          int kNumRanks,
          int kNumSmemBytes,
          int kNumQPs,
          int64_t kNumTimeoutCycles>
__global__ void __launch_bounds__(32, 1)
pp_send_impl(const pcclDevComm_t pccl_dev_comm, const pcclWindow_t pccl_window,
             void* x, const int64_t num_x_bytes,
             void* buffer, void* workspace,
             const int rank_idx, const int dst_rank_idx,
             const int64_t num_max_tensor_bytes,
             const int num_max_inflight_tensors) {
    const auto sm_idx = static_cast<int>(blockIdx.x);
    auto& pp = *static_cast<layout::PPSignals*>(workspace);
    const auto [local_idx_in_dst, dst_idx_in_local] = get_pp_buffer_offset<kNumRanks>(rank_idx, dst_rank_idx);

    EP_STATIC_ASSERT(kNumQPs > 0 and kNumQPs <= 2, "Invalid number of PP QPs");

    // Buffer offsets
    const auto send_count = pp.send_count[dst_idx_in_local];
    const auto slot_idx = send_count % num_max_inflight_tensors;
    auto send_buffer_ptr = math::advance_ptr(
        buffer, layout::get_pp_slot_offset(dst_idx_in_local + 2, num_max_inflight_tensors, slot_idx, num_max_tensor_bytes));
    auto recv_buffer_ptr = math::advance_ptr(
        buffer, layout::get_pp_slot_offset(local_idx_in_dst, num_max_inflight_tensors, slot_idx, num_max_tensor_bytes));

    // Wait for the buffer slot release, then copy into the send buffer
    if (ptx::elect_one_sync()) {
        const auto release_target = send_count - num_max_inflight_tensors + 1;
        comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
            if (ptx::ld_acquire_sys(&pp.release[dst_idx_in_local]) >= release_target)
                return true;
            if (is_last_check)
                printf("DeepEP PP send timeout, rank %d, peer %d, recv buffer is full\n", rank_idx, dst_rank_idx);
            return false;
        });
    }
    __syncwarp();
    pp_warp_copy<kNumSMs>(x, send_buffer_ptr, num_x_bytes, sm_idx);
    cooperative_groups::this_grid().sync();

    // Issue RDMA put
    if (ptx::elect_one_sync()) {
        // Split buffer among QPs
        const auto num_bytes_per_qp = num_x_bytes / kNumQPs / kNumRDMAAlignmentBytes * kNumRDMAAlignmentBytes;
        for (int context_idx = sm_idx; context_idx < kNumQPs; context_idx += kNumSMs) {
            const auto gin = comm::PCCLGin(pccl_dev_comm, pccl_window, context_idx, PCCL_GIN_RESOURCE_SHARING_CTA);
            const auto offset = context_idx * num_bytes_per_qp;
            const auto num_bytes = context_idx == kNumQPs - 1 ? num_x_bytes - offset : num_bytes_per_qp;
            // The unique QP owner completes its payload before publishing progress.
            if (num_bytes > 0) {
                gin.put<pcclTeamTagWorld>(
                    math::advance_ptr(recv_buffer_ptr, offset), math::advance_ptr(send_buffer_ptr, offset),
                    num_bytes, dst_rank_idx);
                gin.flush<>();
            }
            // Signal even an empty QP partition. Sequence is per direction,
            // never multiplied by QP count, SM count, or slot index.
            gin.notify_progress<pcclTeamTagWorld>(
                &pp.arrival[local_idx_in_dst][context_idx], int64_t{1}, send_count + 1, dst_rank_idx);
        }
        if (sm_idx == 0)
            pp.send_count[dst_idx_in_local] += 1;
    }
}

// Receive `x` from an adjacent rank. The data is staged in our recv slot by the peer, then copied
// out with warp copies. Once copied, we release the slot back to the peer.
template <int kNumSMs,
          int kNumRanks,
          int kNumSmemBytes,
          int kNumQPs,
          int64_t kNumTimeoutCycles>
__global__ void __launch_bounds__(32, 1)
pp_recv_impl(const pcclDevComm_t pccl_dev_comm, const pcclWindow_t pccl_window,
             void* x, const int64_t num_x_bytes,
             void* buffer, void* workspace,
             const int rank_idx, const int src_rank_idx,
             const int64_t num_max_tensor_bytes,
             const int num_max_inflight_tensors) {
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    auto& pp = *static_cast<layout::PPSignals*>(workspace);
    const auto [src_idx_in_local, local_idx_in_src] = get_pp_buffer_offset<kNumRanks>(src_rank_idx, rank_idx);
    EP_STATIC_ASSERT(kNumQPs > 0 and kNumQPs <= 2, "Invalid number of PP QPs");

    // Gin handle
    const auto gin = comm::PCCLGin(pccl_dev_comm, pccl_window, 0, PCCL_GIN_RESOURCE_SHARING_CTA);

    // Buffer offsets
    const auto recv_count = pp.recv_count[src_idx_in_local];
    const auto slot_idx = recv_count % num_max_inflight_tensors;
    auto recv_buffer_ptr = math::advance_ptr(
        buffer, layout::get_pp_slot_offset(src_idx_in_local, num_max_inflight_tensors, slot_idx, num_max_tensor_bytes));

    // Wait arrival and copy from the buffer into a new tensor
    if (thread_idx < kNumQPs) {
        const auto& context_idx = thread_idx;
        const auto arrival_target = recv_count + 1;
        comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
            const auto arrival = ptx::ld_acquire_sys(&pp.arrival[src_idx_in_local][context_idx]);
            if (arrival >= arrival_target)
                return true;
            if (is_last_check)
                printf("DeepEP PP recv timeout, rank %d, peer %d, context %d, arrival %lld, target %lld\n",
                       rank_idx, src_rank_idx, context_idx,
                       static_cast<long long>(arrival), static_cast<long long>(arrival_target));
            return false;
        });
    }
    __syncwarp();
    pp_warp_copy<kNumSMs>(recv_buffer_ptr, x, num_x_bytes, sm_idx);
    cooperative_groups::this_grid().sync();

    // Release the slot back to the peer
    if (sm_idx == 0 and ptx::elect_one_sync()) {
        // Only the receiver's SM 0/lane 0 releases this direction, after all
        // payload readers have finished. Remote TROCE SET; local/other backends ADD.
        gin.notify_progress<pcclTeamTagWorld>(
            &pp.release[local_idx_in_src], int64_t{1}, recv_count + 1, src_rank_idx);
        pp.recv_count[src_idx_in_local] += 1;
    }
}

}  // namespace deep_ep::pp
