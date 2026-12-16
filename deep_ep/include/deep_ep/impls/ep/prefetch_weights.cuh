#pragma once

#include <cstdint>
#include <pccl.h>
#include <pccl_device.h>

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/ep/eplb.cuh>
#include <deep_ep/layout/ep/workspace.cuh>

namespace deep_ep::ep {

namespace detail {

static constexpr int kLBPrefetchBulkBytes = 512;

__device__ __forceinline__ void lb_tail_store_remote(void* ptr, const float4& val) {
    const auto* u = reinterpret_cast<const uint64_t*>(&val);
    auto* dst = static_cast<uint64_t*>(ptr);
    ptx::st_relaxed_sys(dst, u[0]);
    ptx::st_relaxed_sys(dst + 1, u[1]);
}

__device__ __forceinline__ void lb_tail_store_local(void* ptr, const float4& val) {
    __stcg(static_cast<float4*>(ptr), val);
}

struct LBPrefetchTask {
    uint16_t local_expert_idx;
    uint16_t dst_rank;
    uint16_t redundant_expert_idx;
    uint16_t pad;
};

// Double-buffered 512B L1-bypassing bulk copy from local HBM to a peer (or self) redundant slot.
// Requires `src` and `dst` to be 16-byte aligned and `num_bytes` to be a multiple of 16.
template <int kUnroll = 4>
__device__ __forceinline__ void lb_copy_chunk(
    int8_t* dst, const int8_t* src, const int& num_bytes,
    const bool& is_local, const int& lane_idx) {
    constexpr int kStepBytes = kUnroll * kLBPrefetchBulkBytes;
    const int num_steps = num_bytes / kStepBytes;

    auto store_step = [&](const int& off, uint4 (&regs)[kUnroll]) {
        if (is_local) {
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u)
                ptx::bulk_store_local(dst + off + u * kLBPrefetchBulkBytes, regs[u]);
        } else {
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u)
                ptx::bulk_store_remote(dst + off + u * kLBPrefetchBulkBytes, regs[u]);
        }
    };

    if (num_steps > 0) {
        uint4 v[2][kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            ptx::bulk_load_cg(v[0][u], src + u * kLBPrefetchBulkBytes);
        int s = 0;
        for (; s + 2 < num_steps; s += 2) {
            #pragma unroll
            for (int phase = 0; phase < 2; ++ phase) {
                const int cur_off = (s + phase) * kStepBytes;
                const int nxt_off = (s + phase + 1) * kStepBytes;
                const int nxt = phase ^ 1;
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u)
                    ptx::bulk_load_cg(v[nxt][u], src + nxt_off + u * kLBPrefetchBulkBytes);
                store_step(cur_off, v[phase]);
            }
        }
        if (s + 1 < num_steps) {
            const int cur_off = s * kStepBytes;
            const int nxt_off = (s + 1) * kStepBytes;
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u)
                ptx::bulk_load_cg(v[1][u], src + nxt_off + u * kLBPrefetchBulkBytes);
            store_step(cur_off, v[0]);
            store_step(nxt_off, v[1]);
        } else {
            store_step(s * kStepBytes, v[0]);
        }
    }

    int off = num_steps * kStepBytes;
    for (; off + kLBPrefetchBulkBytes <= num_bytes; off += kLBPrefetchBulkBytes) {
        uint4 reg;
        ptx::bulk_load_cg(reg, src + off);
        if (is_local)
            ptx::bulk_store_local(dst + off, reg);
        else
            ptx::bulk_store_remote(dst + off, reg);
    }

    if (off < num_bytes) {
        const int num_vecs = (num_bytes - off) / static_cast<int>(sizeof(float4));
        if (lane_idx < num_vecs) {
            const int vec_off = off + lane_idx * static_cast<int>(sizeof(float4));
            const float4 val = __ldcg(reinterpret_cast<const float4*>(src + vec_off));
            if (is_local)
                lb_tail_store_local(dst + vec_off, val);
            else
                lb_tail_store_remote(dst + vec_off, val);
        }
        __syncwarp();
    }
}

// Compute an adaptive 2 KiB-aligned chunk size for a weight entry:
// - Floors at 4 KiB (2 * kStepBytes) whenever possible so 2-phase double buffering stays active;
// - Caps at 64 KiB so large weights retain fine-grained load balance across all warps.
__device__ __forceinline__ int64_t compute_lb_chunk_bytes(
    const int64_t& num_bytes_per_expert, const int& num_tasks, const int& num_global_warps) {
    constexpr int64_t kAlignBytes = 2 * 1024;
    constexpr int64_t kMinDoubleBufBytes = 4 * 1024;
    constexpr int64_t kMaxChunkBytes = 64 * 1024;
    if (num_bytes_per_expert <= kMinDoubleBufBytes)
        return num_bytes_per_expert;
    int64_t chunk_bytes = (num_bytes_per_expert * num_tasks) / (static_cast<int64_t>(num_global_warps) * 4);
    chunk_bytes = (chunk_bytes / kAlignBytes) * kAlignBytes;
    chunk_bytes = max(kMinDoubleBufBytes, min(kMaxChunkBytes, chunk_bytes));
    return min(chunk_bytes, num_bytes_per_expert);
}

}  // namespace detail

template <int kNumSMs,
          int kNumWarps,
          int kNumRanks,
          int kNumLocalExperts,
          int kNumRedundantExperts,
          int kNumWeights,
          int64_t kNumTimeoutCycles>
__global__ void __launch_bounds__(kNumWarps * 32, 1)
lb_prefetch_weights(const int* redundancy_mapping,
                    const pcclDevComm_t pccl_dev_comm, const pcclWindow_t pccl_window,
                    void* workspace,
                    const __grid_constant__ layout::EPWeightList weights) {
    constexpr int kNumThreads = kNumWarps * 32;
    constexpr int kNumGlobalWarps = kNumSMs * kNumWarps;
    constexpr int kMappingSize = kNumRanks * kNumRedundantExperts;
    constexpr int kMaxCachedTasks = kMappingSize <= 0 ? 1 : (kMappingSize < 2048 ? kMappingSize : 2048);
    constexpr bool kCanCacheTasks = kNumRedundantExperts <= 65535 and kNumRanks <= 65535 and kNumLocalExperts <= 65535;
    EP_STATIC_ASSERT(kNumWarps > 0 and kNumWarps <= 32, "Invalid number of warps");
    EP_STATIC_ASSERT(kNumTMAAlignmentBytes % static_cast<int>(sizeof(float4)) == 0,
                     "TMA alignment must be a multiple of 16 bytes");
    EP_STATIC_ASSERT(kNumSMs <= layout::EPSignals::kNumMaxLBBlockBarriers,
                     "Too many SMs for per-CTA EPLB barrier");
    EP_STATIC_ASSERT(kNumLocalExperts > 0 and kNumLocalExperts <= layout::EPSignals::kNumMaxExpertsPerRank,
                     "Invalid number of local experts");
    EP_STATIC_ASSERT(kNumWeights > 0 and kNumWeights <= layout::kNumMaxWeightEntries,
                     "Invalid number of weights");

    const int sm_idx = static_cast<int>(blockIdx.x);
    const int thread_idx = static_cast<int>(threadIdx.x);
    const int warp_idx = ptx::get_warp_idx();
    const int lane_idx = ptx::get_lane_idx();
    const int global_warp_idx = sm_idx * kNumWarps + warp_idx;

    const auto gin = comm::PCCLGin(pccl_dev_comm, pccl_window, 0);
    const int rank_idx = pcclTeamLsa(pccl_dev_comm).rank;
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumRanks * kNumLocalExperts);

    // Compact shared memory: cached peer symmetric pointers + flat rotated task list.
    __shared__ int8_t* s_sym_bases[kNumWeights][kNumRanks];
    __shared__ detail::LBPrefetchTask s_tasks[kMaxCachedTasks];
    __shared__ int s_num_tasks;

    // Validate redundancy_mapping and cache symmetric peer base pointers in parallel.
    for (int i = thread_idx; i < kMappingSize; i += kNumThreads) {
        const int expert_idx = redundancy_mapping[i];
        EP_DEVICE_ASSERT(expert_idx >= -1 and static_cast<int64_t>(expert_idx) <
                         static_cast<int64_t>(kNumRanks) * kNumLocalExperts);
    }
    for (int idx = thread_idx; idx < kNumWeights * kNumRanks; idx += kNumThreads) {
        const int w = idx / kNumRanks;
        const int r = idx % kNumRanks;
        s_sym_bases[w][r] = gin.get_sym_ptr<pcclTeamTagLsa>(
            static_cast<int8_t*>(weights[w].redundant_expert_weights), r);
    }

    // Collect this rank's outgoing tasks in peer-interleaved rotated order so consecutive
    // tasks target distinct peers `(rank_idx + 1) % N, (rank_idx + 2) % N, ...`,
    // spreading warp writes across all destinations simultaneously to avoid RX incast/HOL blocking.
    if (thread_idx == 0) {
        int count = 0;
        for (int c = 0; c < kNumRedundantExperts; ++ c) {
            for (int step = 1; step <= kNumRanks; ++ step) {
                const int peer = (rank_idx + step) % kNumRanks;
                const int expert_idx = redundancy_mapping[peer * kNumRedundantExperts + c];
                if (expert_idx >= 0 and expert_idx / kNumLocalExperts == rank_idx) {
                    if (kCanCacheTasks and count < kMaxCachedTasks) {
                        s_tasks[count] = {
                            static_cast<uint16_t>(expert_idx % kNumLocalExperts),
                            static_cast<uint16_t>(peer),
                            static_cast<uint16_t>(c),
                            0
                        };
                    }
                    ++ count;
                }
            }
        }
        s_num_tasks = count;
    }
    __syncthreads();

    auto& barrier_slot = workspace_layout.get_lb_block_barrier_slot(sm_idx);
    comm::lsa_block_barrier<kNumRanks, kNumThreads, kNumTimeoutCycles, /*kWaitWrites=*/false>(
        gin, barrier_slot, rank_idx, sm_idx, thread_idx);

    const int num_tasks = s_num_tasks;
    if (kCanCacheTasks and num_tasks > 0 and num_tasks <= kMaxCachedTasks) {
        // Fast path: flatten all (weight, task, chunk) items evenly across all warps.
        // Because every task is a single equal-sized copy in rotated peer order, all warps
        // receive identical work with zero skew and zero global atomic contention.
        int64_t prefix = 0;
        #pragma unroll 1
        for (int w = 0; w < kNumWeights; ++ w) {
            const int64_t num_bytes_per_expert = weights[w].num_bytes_per_expert;
            if (num_bytes_per_expert <= 0)
                continue;
            const auto* const local_base = static_cast<const int8_t*>(weights[w].expert_weights);
            int8_t* const* const sym_bases = s_sym_bases[w];
            const int64_t chunk_bytes = detail::compute_lb_chunk_bytes(
                num_bytes_per_expert, num_tasks, kNumGlobalWarps);
            const int64_t num_chunks_per_task = math::ceil_div<int64_t>(num_bytes_per_expert, chunk_bytes);
            const int64_t total_items = num_chunks_per_task * num_tasks;

            // Chunk-major traversal (`task = item % num_tasks`) spreads all warps across all
            // outgoing tasks/peers simultaneously, preventing head-of-line blocking under random skew.
            const int64_t first = (global_warp_idx - prefix % kNumGlobalWarps + kNumGlobalWarps) % kNumGlobalWarps;
            for (int64_t item = first; item < total_items; item += kNumGlobalWarps) {
                const int task_idx = static_cast<int>(item % num_tasks);
                const int64_t chunk_idx = item / num_tasks;
                const detail::LBPrefetchTask task = s_tasks[task_idx];
                const int64_t chunk_offset = chunk_idx * chunk_bytes;
                const int copy_bytes = static_cast<int>(min(chunk_bytes, num_bytes_per_expert - chunk_offset));
                const int8_t* const src = local_base +
                    static_cast<int64_t>(task.local_expert_idx) * num_bytes_per_expert + chunk_offset;
                int8_t* const dst = sym_bases[task.dst_rank] +
                    static_cast<int64_t>(task.redundant_expert_idx) * num_bytes_per_expert + chunk_offset;
                detail::lb_copy_chunk<4>(dst, src, copy_bytes, task.dst_rank == rank_idx, lane_idx);
            }
            prefix += total_items;
        }
    } else if (num_tasks > 0) {
        // Safe streaming fallback when tasks exceed cache capacity or uint16_t index range.
        #pragma unroll 1
        for (int step = 1; step <= kNumRanks; ++ step) {
            const int peer = (rank_idx + step) % kNumRanks;
            const int row_base = peer * kNumRedundantExperts;
            for (int c = 0; c < kNumRedundantExperts; ++ c) {
                const int expert_idx = redundancy_mapping[row_base + c];
                if (expert_idx < 0 or expert_idx / kNumLocalExperts != rank_idx)
                    continue;
                const int local_expert_idx = expert_idx % kNumLocalExperts;
                for (int w = 0; w < kNumWeights; ++ w) {
                    const int64_t num_bytes_per_expert = weights[w].num_bytes_per_expert;
                    if (num_bytes_per_expert <= 0)
                        continue;
                    const auto* const local_base = static_cast<const int8_t*>(weights[w].expert_weights);
                    int8_t* const dst_base = s_sym_bases[w][peer] +
                        static_cast<int64_t>(c) * num_bytes_per_expert;
                    const int8_t* const src_base = local_base +
                        static_cast<int64_t>(local_expert_idx) * num_bytes_per_expert;
                    const int64_t chunk_bytes = detail::compute_lb_chunk_bytes(
                        num_bytes_per_expert, 1, kNumGlobalWarps);
                    const int64_t num_chunks = math::ceil_div<int64_t>(num_bytes_per_expert, chunk_bytes);
                    for (int64_t chunk_idx = global_warp_idx; chunk_idx < num_chunks; chunk_idx += kNumGlobalWarps) {
                        const int64_t chunk_offset = chunk_idx * chunk_bytes;
                        const int copy_bytes = static_cast<int>(min(chunk_bytes, num_bytes_per_expert - chunk_offset));
                        detail::lb_copy_chunk<4>(
                            dst_base + chunk_offset, src_base + chunk_offset,
                            copy_bytes, peer == rank_idx, lane_idx);
                    }
                }
            }
        }
    }

    comm::lsa_block_barrier<kNumRanks, kNumThreads, kNumTimeoutCycles, /*kWaitWrites=*/true>(
        gin, barrier_slot, rank_idx, sm_idx, thread_idx);
}

}  // namespace deep_ep::ep
