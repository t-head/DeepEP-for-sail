#pragma once

#if defined(DEEPEP_USE_SDK_2V3)
#include <sail/cooperative_groups.h>
namespace cg = sail::cooperative_groups;
#else
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#endif
#include <deep_ep/common/comm.cuh>
#include <deep_ep/common/layout.cuh>
#include <deep_ep/common/ptx.cuh>


namespace deep_ep::elastic {

template <int kNumRanks>
__device__ __forceinline__ std::pair<int, int> get_buffer_offset(
    const int& src_rank_idx, const int& dst_rank_idx) {
    const auto next_rank_idx = (src_rank_idx + 1) % kNumRanks;
    return dst_rank_idx == next_rank_idx ? std::make_pair(0, 1) : std::make_pair(1, 0);
}

template <int64_t kNumTimeoutCycles, typename timeout_print_t>
__device__ __forceinline__ void check_signal(
    const handle::PCCLGin& gin,
    const pcclGinSignal_t& signal_idx,
    const int64_t& target,
    const timeout_print_t& timeout_print) {
    comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
        const auto signal = static_cast<int64_t>(gin.gin.readSignal(signal_idx));
        if (signal >= target)
            return true;

        if (is_last_check)
            timeout_print();
        return false;
    });
}

template <int kNumSMs,
          int kNumSmemBytes,
          int kNumStages = 2,
          int kNumBytesPerStage = math::constexpr_align<int, false>(
              (kNumSmemBytes - kNumStages * sizeof(ptx::mbarrier)) / kNumStages, ptx::kNumVectorAlignBytes),
          int kNumChunksPerStage = kNumBytesPerStage / ptx::kNumVectorAlignBytes>
__device__ __forceinline__ void copy_gmem_via_smem(
    void* src_ptr, void* dst_ptr,
    const int64_t& num_bytes, const int& sm_idx) {
    extern __shared__ __align__(ptx::kNumVectorAlignBytes) int8_t smem[];
    const auto stage_buffers = smem;
    const auto mbarriers = reinterpret_cast<ptx::mbarrier*>(smem + kNumStages * kNumBytesPerStage);
    EP_STATIC_ASSERT(kNumBytesPerStage > 0, "Invalid shared memory bytes");
    EP_STATIC_ASSERT(kNumStages >= 2, "Need at least 2 stages for pipelining");

    // Init copy phases
    ptx::arrival_phase phases[kNumStages];
    #pragma unroll
    for (int s = 0; s < kNumStages; ++ s)
        phases[s] = 0;

    // Work partitioning across blocks
    EP_DEVICE_ASSERT(num_bytes % ptx::kNumVectorAlignBytes == 0);
    const auto num_chunks = num_bytes / ptx::kNumVectorAlignBytes;
    const auto num_chunks_per_sm = math::ceil_div<int64_t>(num_chunks, kNumSMs);
    const auto start_chunk_idx = sm_idx * num_chunks_per_sm;
    const auto end_chunk_idx = std::min(start_chunk_idx + num_chunks_per_sm, num_chunks);
    const auto num_iterations = math::ceil_div<int64_t>(end_chunk_idx - start_chunk_idx, kNumChunksPerStage);

    auto get_iter_info = [&](const int64_t& iter_idx) {
        const auto i = start_chunk_idx + iter_idx * kNumChunksPerStage;
        const auto offset = i * ptx::kNumVectorAlignBytes;
        const auto num_transaction_bytes =
            std::min<int>(kNumChunksPerStage, end_chunk_idx - i) * ptx::kNumVectorAlignBytes;
        return std::make_pair(offset, num_transaction_bytes);
    };

    for (int64_t iter_idx = 0; iter_idx < num_iterations; ++ iter_idx) {
        const auto stage_idx = static_cast<int>(iter_idx % kNumStages);
        const auto [store_offset, num_store_bytes] = get_iter_info(iter_idx);

        // Fill pipeline: issue loads for the first kNumStages iterations
        if (iter_idx < kNumStages) {
            ptx::cp_async_ca_warp(
                stage_buffers + stage_idx * kNumBytesPerStage,
                math::advance_ptr(src_ptr, store_offset),
                mbarriers + stage_idx, num_store_bytes);
            ptx::mbarrier_arrive_and_set_tx(mbarriers + stage_idx, num_store_bytes);
        }

        // Wait for all committed copies, then store this stage
        ptx::mbarrier_wait_and_flip_phase(mbarriers + stage_idx, phases[stage_idx]);
        ptx::store_smem_warp(
            math::advance_ptr(dst_ptr, store_offset),
            stage_buffers + stage_idx * kNumBytesPerStage,
            num_store_bytes);

        // Fence stores before reusing this stage for prefetch
        const auto next_iter_idx = iter_idx + kNumStages;
        if (next_iter_idx < num_iterations) {
            ptx::tma_store_wait<kNumStages - 1>();
            const auto [load_offset, num_load_bytes] = get_iter_info(next_iter_idx);
            ptx::cp_async_ca_warp(
                stage_buffers + stage_idx * kNumBytesPerStage,
                math::advance_ptr(src_ptr, load_offset),
                mbarriers + stage_idx, num_load_bytes);
            ptx::mbarrier_arrive_and_set_tx(mbarriers + stage_idx, num_load_bytes);
        }
    }

    // Fence global stores before returning
    ptx::tma_store_wait();
}

template <int kNumSMs,
          int kNumRanks,
          int kNumSmemBytes,
          int64_t kNumTimeoutCycles>
__global__ void __launch_bounds__(32, 1)
pp_send_impl(const pcclDevComm_t pccl_dev_comm, const pcclWindow_t pccl_window,
             void* x, const int64_t num_x_bytes,
             void* buffer, void* workspace,
             const int rank_idx, const int dst_rank_idx,
             const int64_t num_max_tensor_bytes,
             const int num_max_inflight_tensors) {
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto workspace_layout = layout::WorkspaceLayout(workspace, 1, kNumRanks, 0);
    const auto [local_idx_in_dst, dst_idx_in_local] = get_buffer_offset<kNumRanks>(rank_idx, dst_rank_idx);

    // Gin handle
    const auto gin = handle::PCCLGin(pccl_dev_comm, pccl_window, 0, PCCL_GIN_RESOURCE_SHARING_CTA);

    // Buffer offsets
    const auto send_count_ptr = workspace_layout.get_pp_send_count_ptr(dst_idx_in_local);
    const auto send_count = __ldg(send_count_ptr);
    const auto slot_idx = send_count % num_max_inflight_tensors;
    auto send_buffer_ptr = math::advance_ptr(
        buffer, ((dst_idx_in_local + 2) * num_max_inflight_tensors + slot_idx) * num_max_tensor_bytes);
    auto recv_buffer_ptr = math::advance_ptr(
        buffer, ((local_idx_in_dst + 0) * num_max_inflight_tensors + slot_idx) * num_max_tensor_bytes);

    // Wait for buffer slot release and copy into the send buffer
    if (ptx::elect_one_sync()) {
        check_signal<kNumTimeoutCycles>(
            gin,
            static_cast<pcclGinSignal_t>(kNumRanks + dst_idx_in_local + 2),
            send_count - num_max_inflight_tensors + 1,
            []() { printf("DeepEP PP send timeout, recv buffer is full"); }
        );
    }
    __syncwarp();
    copy_gmem_via_smem<kNumSMs, kNumSmemBytes>(x, send_buffer_ptr, num_x_bytes, sm_idx);
    cg::this_grid().sync();

    // Issue RDMA put
    if (sm_idx == 0 and ptx::elect_one_sync()) {
#if defined(PCCLX_GIN_TROCE_ENABLE) && PCCLX_GIN_TROCE_ENABLE
        if (gin.gin._ginBackend == PCCLX_NET_DEVICE_GIN_TROCE) {
            // One sender per direction. Publish its sequence after the tensor is visible.
            const auto ready = static_cast<pcclGinSignal_t>(local_idx_in_dst + kNumRanks);
            gin.put<pcclTeamTagWorld>(
                recv_buffer_ptr, send_buffer_ptr, num_x_bytes, dst_rank_idx, 0,
                pcclxGin_SignalSet{ready, static_cast<uint64_t>(send_count + 1)});
        } else
#endif
        {
            gin.put<pcclTeamTagWorld>(
                recv_buffer_ptr,
                send_buffer_ptr,
                num_x_bytes, dst_rank_idx,
                0,
                // TODO: is this signal highly optimized?
                pcclGin_SignalInc(static_cast<pcclGinSignal_t>(local_idx_in_dst + kNumRanks)));
        }
        *send_count_ptr += 1;
    }
}

template <int kNumSMs,
          int kNumRanks,
          int kNumSmemBytes,
          int64_t kNumTimeoutCycles>
__global__ void __launch_bounds__(32, 1)
pp_recv_impl(const pcclDevComm_t pccl_dev_comm, const pcclWindow_t pccl_window,
             void* x, int64_t num_x_bytes,
             void* buffer, void* workspace,
             const int rank_idx, const int src_rank_idx,
             const int64_t num_max_tensor_bytes,
             const int num_max_inflight_tensors) {
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto workspace_layout = layout::WorkspaceLayout(workspace, 1, kNumRanks, 0);
    const auto [src_idx_in_local, local_idx_in_src] = get_buffer_offset<kNumRanks>(src_rank_idx, rank_idx);

    // Gin handle
    const auto gin = handle::PCCLGin(pccl_dev_comm, pccl_window, 0, PCCL_GIN_RESOURCE_SHARING_CTA);

    // Buffer offsets
    const auto recv_count_ptr = workspace_layout.get_pp_recv_count_ptr(src_idx_in_local);
    const auto recv_count = __ldg(recv_count_ptr);
    const auto slot_idx = recv_count % num_max_inflight_tensors;
    const auto recv_buffer_ptr = math::advance_ptr(
        buffer, ((src_idx_in_local + 0) * num_max_inflight_tensors + slot_idx) * num_max_tensor_bytes);

    // Copy from the buffer into a new tensor
    if (ptx::elect_one_sync()) {
        check_signal<kNumTimeoutCycles>(
            gin,
            static_cast<pcclGinSignal_t>(src_idx_in_local + kNumRanks),
            recv_count + 1,
            []() { printf("DeepEP PP recv timeout, recv buffer is empty\n"); }
        );
    }
    __syncwarp();
    copy_gmem_via_smem<kNumSMs, kNumSmemBytes>(recv_buffer_ptr, x, num_x_bytes, sm_idx);
    cg::this_grid().sync();

    // TODO: add a comment
    if (sm_idx == 0 and ptx::elect_one_sync()) {
#if defined(PCCLX_GIN_TROCE_ENABLE) && PCCLX_GIN_TROCE_ENABLE
        if (gin.gin._ginBackend == PCCLX_NET_DEVICE_GIN_TROCE) {
            // Only this receiver releases the slots for this direction.
            const auto released = static_cast<pcclGinSignal_t>(kNumRanks + local_idx_in_src + 2);
            gin.signal<pcclTeamTagWorld>(src_rank_idx, pcclxGin_SignalSet{released, static_cast<uint64_t>(recv_count + 1)});
        } else
#endif
        {
            gin.signal<pcclTeamTagWorld>(
                src_rank_idx, pcclGin_SignalInc(static_cast<pcclGinSignal_t>(kNumRanks + local_idx_in_src + 2))
            );
        }
        *recv_count_ptr += 1;
    }
}

} // namespace deep_ep::elastic
