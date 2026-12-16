#pragma once

#include <algorithm>
#include <hggc/atomic>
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

// Local HBM staging copy using L1-bypassing 512B warp-bulk loads/stores across all warps in the
// grid. Transposed warp indexing spreads even small tensors across every active CTA.
template <int kNumWarps, int kUnroll = layout::PPSignals::kCopyUnroll>
__device__ __forceinline__ void pp_copy_local(
    const void* src, void* dst, const int64_t& num_bytes,
    const int& num_blocks, const int& sm_idx, const int& warp_idx, const int& lane_idx) {
    EP_STATIC_ASSERT(kNumTMAAlignmentBytes % sizeof(int4) == 0, "Invalid alignment");
    EP_STATIC_ASSERT(ptx::kNumBulkAlignBytes == layout::PPSignals::kCopyBulkAlignBytes,
                     "Bulk alignment mismatch");
    EP_STATIC_ASSERT(ptx::kNumBulkAlignBytes % kNumTMAAlignmentBytes == 0, "Invalid bulk alignment");
    EP_DEVICE_ASSERT(num_bytes % sizeof(int4) == 0);
    EP_DEVICE_ASSERT(reinterpret_cast<uintptr_t>(src) % sizeof(int4) == 0 and
                     reinterpret_cast<uintptr_t>(dst) % sizeof(int4) == 0);

    const int total_warps = num_blocks * kNumWarps;
    const int global_warp_idx = warp_idx * num_blocks + sm_idx;
    const int64_t num_bulk_blocks = num_bytes / ptx::kNumBulkAlignBytes;
    const int64_t num_full_tiles = num_bulk_blocks / kUnroll;

    for (int64_t tile = global_warp_idx; tile < num_full_tiles; tile += total_warps) {
        const int64_t byte_off = tile * (kUnroll * ptx::kNumBulkAlignBytes);
        uint4 regs[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            ptx::bulk_load_cg(regs[u], math::advance_ptr(src, byte_off + u * ptx::kNumBulkAlignBytes));
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            ptx::bulk_store_local(math::advance_ptr(dst, byte_off + u * ptx::kNumBulkAlignBytes), regs[u]);
    }

    const int64_t rem_block = num_full_tiles * kUnroll + global_warp_idx;
    if (rem_block < num_bulk_blocks) {
        const int64_t byte_off = rem_block * ptx::kNumBulkAlignBytes;
        uint4 reg;
        ptx::bulk_load_cg(reg, math::advance_ptr(src, byte_off));
        ptx::bulk_store_local(math::advance_ptr(dst, byte_off), reg);
    }

    const int64_t bulk_bytes = num_bulk_blocks * ptx::kNumBulkAlignBytes;
    if (global_warp_idx == 0 and bulk_bytes < num_bytes) {
        const int rem_int4 = static_cast<int>((num_bytes - bulk_bytes) / sizeof(int4));
        const auto* src_v4 = static_cast<const int4*>(math::advance_ptr(src, bulk_bytes));
        auto* dst_v4 = static_cast<int4*>(math::advance_ptr(dst, bulk_bytes));
        if (lane_idx < rem_int4)
            dst_v4[lane_idx] = __ldcg(src_v4 + lane_idx);
    }

    ptx::wait_vector_stores();
}

// Send `x` to an adjacent rank. `x` is first copied into a local send slot, then pushed into
// the peer's recv slot asynchronously through GIN with an ordered arrival signal on the same QP.
// One slot is released back to us once the peer has consumed it.
// Same-direction calls must be ordered because their sequence and completion counters are per-direction.
template <int kNumWarps,
          int kNumRanks,
          int kNumQPs,
          bool kDedicatedRecvCtx,
          int64_t kNumTimeoutCycles>
__global__ void __launch_bounds__(kNumWarps * 32, 1)
pp_send_impl(const pcclDevComm_t pccl_dev_comm, const pcclWindow_t pccl_window,
             void* x, const int64_t num_x_bytes,
             void* buffer, void* workspace,
             const int rank_idx, const int dst_rank_idx,
             const int64_t num_max_tensor_bytes,
             const int num_max_inflight_tensors) {
    const auto num_blocks = static_cast<int>(gridDim.x);
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = thread_idx >> 5;
    const auto lane_idx = ptx::get_lane_idx();
    auto& pp = *static_cast<layout::PPSignals*>(workspace);
    const auto [local_idx_in_dst, dst_idx_in_local] = get_pp_buffer_offset<kNumRanks>(rank_idx, dst_rank_idx);

    EP_STATIC_ASSERT(kNumQPs > 0 and kNumQPs <= layout::PPSignals::kNumMaxQPs, "Invalid number of PP QPs");
    constexpr auto kGinResourceSharingMode = kDedicatedRecvCtx
        ? PCCL_GIN_RESOURCE_SHARING_CTA : PCCL_GIN_RESOURCE_SHARING_GPU;

    // Buffer offsets
    const auto send_count = pp.send_count[dst_idx_in_local];
    const auto slot_idx = send_count % num_max_inflight_tensors;
    auto send_buffer_ptr = math::advance_ptr(
        buffer, layout::get_pp_slot_offset(dst_idx_in_local + 2, num_max_inflight_tensors, slot_idx, num_max_tensor_bytes));
    auto recv_buffer_ptr = math::advance_ptr(
        buffer, layout::get_pp_slot_offset(local_idx_in_dst, num_max_inflight_tensors, slot_idx, num_max_tensor_bytes));

    // Wait for the buffer slot release using volatile polling (avoids spin-loop cache flushes),
    // followed by a single system-scope acquire fence before reusing the slot.
    if (thread_idx == 0) {
        const auto release_target = send_count - num_max_inflight_tensors + 1;
        if (release_target > 0) {
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                if (ptx::ld_volatile<int64_t>(&pp.release[dst_idx_in_local]) >= release_target)
                    return true;
                if (is_last_check)
                    printf("DeepEP PP send timeout, rank %d, peer %d, recv buffer is full\n", rank_idx, dst_rank_idx);
                return false;
            });
            ptx::fence_acquire_sys();
        }
    }
    __syncthreads();
    pp_copy_local<kNumWarps>(x, send_buffer_ptr, num_x_bytes, num_blocks, sm_idx, warp_idx, lane_idx);
    __syncthreads();

    // Non-cooperative grid completion: every CTA releases its local stores via device-scope
    // `release` on `send_done`; only the last CTA performs one system-scope `acq_rel` fence
    // (acquiring all earlier CTAs' releases and making all writes visible to NIC DMA), then
    // lanes 0..kNumQPs-1 issue all QPs in parallel.
    __shared__ int smem_is_last_cta;
    if (warp_idx == 0) {
        if (lane_idx == 0) {
            bool is_last_cta = true;
            if (num_blocks > 1) {
                hggc::atomic_ref<int, hggc::thread_scope_device> done(pp.send_done[dst_idx_in_local]);
                const int arrived = done.fetch_add(1, hggc::memory_order_release) + 1;
                is_last_cta = (arrived == num_blocks);
                if (is_last_cta)
                    done.store(0, hggc::memory_order_relaxed);
            }
            if (is_last_cta)
                ptx::fence_acq_rel_sys();
            smem_is_last_cta = is_last_cta ? 1 : 0;
        }
        __syncwarp();
        if (smem_is_last_cta) {
            if (lane_idx < kNumQPs) {
                const int context_idx = lane_idx;
                const auto num_bytes_per_qp = num_x_bytes / kNumQPs / kNumRDMAAlignmentBytes * kNumRDMAAlignmentBytes;
                const auto gin = comm::PCCLGin(pccl_dev_comm, pccl_window, context_idx, kGinResourceSharingMode);
                const auto offset = context_idx * num_bytes_per_qp;
                const auto num_bytes = context_idx == kNumQPs - 1 ? num_x_bytes - offset : num_bytes_per_qp;
                // Signal even an empty QP partition. Sequence is per direction,
                // never multiplied by QP count, SM count, or slot index.
                gin.put_with_progress<pcclTeamTagWorld>(
                    math::advance_ptr(recv_buffer_ptr, offset),
                    math::advance_ptr(send_buffer_ptr, offset),
                    num_bytes,
                    &pp.arrival[local_idx_in_dst][context_idx],
                    int64_t{1}, send_count + 1,
                    dst_rank_idx);
            }
            if (lane_idx == 0)
                pp.send_count[dst_idx_in_local] = send_count + 1;
        }
    }
}

// Receive `x` from an adjacent rank. The data is staged in our recv slot by the peer, then copied
// out in parallel. Once all CTAs finish reading the recv slot, the last CTA releases it back.
template <int kNumWarps,
          int kNumRanks,
          int kNumQPs,
          int kRecvSignalContextIdx,
          int64_t kNumTimeoutCycles>
__global__ void __launch_bounds__(kNumWarps * 32, 1)
pp_recv_impl(const pcclDevComm_t pccl_dev_comm, const pcclWindow_t pccl_window,
             void* x, const int64_t num_x_bytes,
             void* buffer, void* workspace,
             const int rank_idx, const int src_rank_idx,
             const int64_t num_max_tensor_bytes,
             const int num_max_inflight_tensors) {
    const auto num_blocks = static_cast<int>(gridDim.x);
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = thread_idx >> 5;
    const auto lane_idx = ptx::get_lane_idx();
    auto& pp = *static_cast<layout::PPSignals*>(workspace);
    const auto [src_idx_in_local, local_idx_in_src] = get_pp_buffer_offset<kNumRanks>(src_rank_idx, rank_idx);
    EP_STATIC_ASSERT(kNumQPs > 0 and kNumQPs <= layout::PPSignals::kNumMaxQPs, "Invalid number of PP QPs");
    constexpr auto kGinResourceSharingMode = kRecvSignalContextIdx > 0
        ? PCCL_GIN_RESOURCE_SHARING_CTA : PCCL_GIN_RESOURCE_SHARING_GPU;

    // Buffer offsets
    const auto recv_count = pp.recv_count[src_idx_in_local];
    const auto slot_idx = recv_count % num_max_inflight_tensors;
    auto recv_buffer_ptr = math::advance_ptr(
        buffer, layout::get_pp_slot_offset(src_idx_in_local, num_max_inflight_tensors, slot_idx, num_max_tensor_bytes));

    // Wait arrival from every QP with volatile polling, then issue one system-scope acquire fence
    // before reading `recv_buffer_ptr`.
    if (warp_idx == 0) {
        if (lane_idx < kNumQPs) {
            const int context_idx = lane_idx;
            const auto arrival_target = recv_count + 1;
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                const auto arrival = ptx::ld_volatile<int64_t>(&pp.arrival[src_idx_in_local][context_idx]);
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
        if (lane_idx == 0)
            ptx::fence_acquire_sys();
    }
    __syncthreads();
    pp_copy_local<kNumWarps>(recv_buffer_ptr, x, num_x_bytes, num_blocks, sm_idx, warp_idx, lane_idx);
    __syncthreads();

    // Non-cooperative grid completion: once every CTA finishes reading `recv_buffer_ptr` and
    // draining stores to `x`, each CTA releases on `recv_done`; only the last CTA acquires
    // all earlier CTAs' releases before releasing the slot back to the peer.
    if (thread_idx == 0) {
        bool is_last_cta = true;
        if (num_blocks > 1) {
            hggc::atomic_ref<int, hggc::thread_scope_device> done(pp.recv_done[src_idx_in_local]);
            const int arrived = done.fetch_add(1, hggc::memory_order_release) + 1;
            is_last_cta = (arrived == num_blocks);
            if (is_last_cta) {
                hggc::atomic_thread_fence(hggc::memory_order_acquire, hggc::thread_scope_device);
                done.store(0, hggc::memory_order_relaxed);
            }
        }
        if (is_last_cta) {
            const auto gin = comm::PCCLGin(
                pccl_dev_comm, pccl_window, kRecvSignalContextIdx, kGinResourceSharingMode);
            // Only the receiver's last CTA releases this direction, after all
            // payload readers have finished. Remote TROCE SET; local/other backends ADD.
            gin.notify_progress<pcclTeamTagWorld>(
                &pp.release[local_idx_in_src], int64_t{1}, recv_count + 1, src_rank_idx);
            pp.recv_count[src_idx_in_local] = recv_count + 1;
        }
    }
}

}  // namespace deep_ep::pp
