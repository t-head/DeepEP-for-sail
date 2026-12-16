#pragma once

#include <pccl.h>
#include <pccl_device.h>

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/ep/workspace.cuh>
#include <deep_ep/layout/ep/eplb.cuh>


namespace deep_ep::ep {

template <int kNumSMs,
          int kNumWarps,
          int kNumRanks,
          int kNumLocalExperts,
          int kNumRedundantExperts,
          int kNumChunkBytes,
          int64_t kNumTimeoutCycles>
__global__ void __launch_bounds__(kNumWarps * 32, 1)
lb_reduce_grads(const int* redundancy_mapping,
                const pcclDevComm_t pccl_dev_comm, const pcclWindow_t pccl_window,
                void* workspace,
                const __grid_constant__ layout::EPWeight weight) {
    // Indices
    const auto sm_idx = static_cast<int>(blockIdx.x), thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx();

    // Checks
    constexpr int kNumThreads = kNumWarps * 32;
    EP_STATIC_ASSERT(kNumWarps > 0 and kNumWarps <= 32, "Invalid number of warps");

    // Shared memory
    // Plain register reduction uses shared memory only for the task list.
    extern __shared__ __align__(ptx::kNumVectorAlignBytes) int8_t smem[];
    auto& smem_layout = *reinterpret_cast<layout::EPLBSharedMemoryLayout*>(smem);

    // Communication
    const auto gin = comm::PCCLGin(pccl_dev_comm, pccl_window, 0);
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumRanks * kNumLocalExperts);

    // Build tasks
    const int rank_idx = pcclTeamLsa(pccl_dev_comm).rank;
    smem_layout.build_tasks<kNumRanks, kNumLocalExperts, kNumRedundantExperts, kNumThreads, kNumWarps * kNumChunkBytes>(
        redundancy_mapping, rank_idx, thread_idx, nullptr);

    // Reset the chunk counter
    if (ptx::elect_one_sync()) {
        // Cleanup task fetch
        if (sm_idx == 0 and warp_idx == 0)
            *workspace_layout.get_lb_chunk_idx_counter_ptr() = 0;
    }
    __syncwarp();

    // Entry barrier
    comm::gpu_barrier<true, 1, kNumRanks,
                      kNumSMs, kNumThreads, 1, kNumTimeoutCycles, comm::kKernelBarrierTag, false, false, true>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

    // Reduce
    auto iterator = layout::EPWeightIterator<1, kNumChunkBytes>(
        gin, smem_layout, &weight, workspace_layout.get_lb_chunk_idx_counter_ptr());
    const int lane = ptx::get_lane_idx();
    while (true) {
        int active = 0, num_bytes = 0;
        void *src = nullptr, *dst = nullptr;
        if (lane == 0) {
            active = iterator.next();
            if (active) {
                src = iterator.src_ptr;
                dst = iterator.dst_ptr;
                num_bytes = iterator.num_chunk_bytes;
            }
        }
        if (ptx::exchange(active, 0) == 0)
            break;
        src = ptx::exchange(src, 0);
        dst = ptx::exchange(dst, 0);
        num_bytes = ptx::exchange(num_bytes, 0);
        for (int i = lane; i < num_bytes / sizeof(float); i += 32)
            atomicAdd(static_cast<float*>(src) + i, static_cast<const volatile float*>(dst)[i]);
        __syncwarp();
    }
    ptx::fence_acq_rel_sys();
    __syncwarp();

    // Completion barrier
    comm::gpu_barrier<true, 1, kNumRanks,
                      kNumSMs, kNumThreads, 1, kNumTimeoutCycles, comm::kKernelBarrierTag, true, true, false>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);
}

}  // namespace deep_ep::ep
