#pragma once

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>

#ifdef __HGGCCC__
#include <deep_ep/comm/handle.cuh>
#endif

namespace deep_ep::layout {

// Legacy 32 KiB dynamic SMEM task list (`EPLBTask` / `EPLBSharedMemoryLayout`) and global-atomic
// chunk iterator (`EPWeightIterator`) are superseded by compact per-kernel static SMEM metadata
// and lock-free partitioning in `prefetch_weights.cuh` and `reduce_grads.cuh`.
#if 0
// One exchange pair between an original expert and a redundant expert slot
struct EPLBTask {
    int local_expert_idx;
    int dst_nvl_rank_idx;
    int redundant_expert_idx;
};

struct alignas(ptx::kNumVectorAlignBytes) EPLBSharedMemoryLayout {
    static constexpr int kNumBytes = 32 * 1024;
    static constexpr int kNumMaxTasks = (kNumBytes - sizeof(int)) / sizeof(EPLBTask);

    int num_tasks;
    EPLBTask tasks[kNumMaxTasks];

#ifdef __HGGCCC__
    template <int kNumRanks, int kNumLocalExperts, int kNumRedundantExperts, int kNumThreads, int kNumWorkspaceBytes>
    __forceinline__ __device__ void build_tasks(const int* redundancy_mapping, const int& rank_idx, const int& thread_idx,
                                               void* smem_workspace_ptr) {
        EP_STATIC_ASSERT(kNumLocalExperts > 0, "Invalid number of local experts");

        // Compact the tasks serially in mapping order.
        if (thread_idx == 0) {
            int count = 0;
            for (int i = 0; i < kNumRanks * kNumRedundantExperts; ++i) {
                const int expert_idx = redundancy_mapping[i];
                EP_DEVICE_ASSERT(expert_idx >= -1 and static_cast<int64_t>(expert_idx) <
                                 static_cast<int64_t>(kNumRanks) * kNumLocalExperts);
                if (expert_idx >= 0 and expert_idx / kNumLocalExperts == rank_idx) {
                    EP_DEVICE_ASSERT(count < kNumMaxTasks);
                    tasks[count++] = {expert_idx % kNumLocalExperts,
                                      i / kNumRedundantExperts, i % kNumRedundantExperts};
                }
            }
            num_tasks = count;
        }
        __syncthreads();
    }
#endif
};
EP_STATIC_ASSERT(sizeof(EPLBSharedMemoryLayout) <= EPLBSharedMemoryLayout::kNumBytes, "LB metadata exceeds shared-memory capacity");
#endif

static constexpr int kNumMaxWeightEntries = 16;

struct EPWeight {
    void* redundant_expert_weights;
    void* expert_weights;
    int64_t num_bytes_per_expert;

    template <int kNumBytesPerChunk>
    __forceinline__ __device__ __host__ constexpr int64_t get_num_chunks(int num_tasks) const {
        EP_STATIC_ASSERT(kNumBytesPerChunk > 0, "Invalid chunk size");
        return (num_bytes_per_expert / kNumBytesPerChunk +
                (num_bytes_per_expert % kNumBytesPerChunk != 0)) * static_cast<int64_t>(num_tasks);
    }
};

struct EPWeightList {
    EPWeight weights[kNumMaxWeightEntries] = {};

    __forceinline__ __device__ __host__ EPWeight& operator[](const int& weight_idx) {
        return weights[weight_idx];
    }

    __forceinline__ __device__ __host__ const EPWeight& operator[](const int& weight_idx) const {
        return weights[weight_idx];
    }
};

#if 0
#ifdef __HGGCCC__
// Claim chunks in weight, chunk, task order
template <int kNumWeights, int kNumBytesPerChunk>
struct EPWeightIterator {
    const comm::PCCLGin& gin;
    const EPLBSharedMemoryLayout& smem_layout;
    const EPWeight* weights;
    const int num_tasks;
    int64_t* chunk_idx_counter;

    // States, valid after a successful `next()`
    int num_chunk_bytes;
    void *src_ptr, *dst_ptr;

    __forceinline__ __device__ EPWeightIterator(const comm::PCCLGin& gin, const EPLBSharedMemoryLayout& smem_layout,
                                                const EPWeight* weights,
                                                int64_t* chunk_idx_counter):
        gin(gin), smem_layout(smem_layout), weights(weights), num_tasks(smem_layout.num_tasks),
        chunk_idx_counter(chunk_idx_counter) {
    }

    __forceinline__ __device__ bool next() {
        // Claim a chunk
        int64_t chunk_idx = static_cast<int64_t>(atomicAdd(
            reinterpret_cast<unsigned long long*>(chunk_idx_counter), 1ull)) - num_skipped_chunks;

        // Advance weight monotonically
        while (weight_idx < kNumWeights) {
            const int64_t num_chunks = weights[weight_idx].template get_num_chunks<kNumBytesPerChunk>(num_tasks);
            if (chunk_idx < num_chunks)
                break;

            chunk_idx -= num_chunks;
            num_skipped_chunks += num_chunks;
            weight_idx ++;
        }
        if (weight_idx == kNumWeights)
            return false;

        // Locate task and resolve pointers
        const auto& [redundant_expert_weights, expert_weights, num_bytes_per_expert] = weights[weight_idx];
        const auto& [local_expert_idx, dst_nvl_rank_idx, redundant_expert_idx] = smem_layout.tasks[chunk_idx % num_tasks];
        const int64_t chunk_offset = static_cast<int64_t>(chunk_idx / num_tasks) * kNumBytesPerChunk;
        num_chunk_bytes = static_cast<int>(min(static_cast<int64_t>(kNumBytesPerChunk), num_bytes_per_expert - chunk_offset));
        src_ptr = math::advance_ptr(expert_weights, local_expert_idx * num_bytes_per_expert + chunk_offset);
        dst_ptr = gin.get_sym_ptr<pcclTeamTagLsa>(math::advance_ptr(redundant_expert_weights,
            redundant_expert_idx * num_bytes_per_expert + chunk_offset), dst_nvl_rank_idx);
        return true;
    }

private:
    int weight_idx = 0;
    int64_t num_skipped_chunks = 0;
};
#endif
#endif

}  // namespace deep_ep::layout
