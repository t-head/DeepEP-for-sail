#pragma once

#include <deep_ep/legacy/common/backend_traits.cuh>

namespace deep_ep::legacy::internode_ll {

template <typename Backend, int kNumThreads> __launch_bounds__(kNumThreads, 1)
__global__ void clean_low_latency_buffer(int64_t* clean_0, int num_clean_count_0,
                                         int64_t* clean_1, int num_clean_count_1,
                                         typename Backend::Handle comm_handle) {
    // Barrier before cleaning (in case of unfinished chunked EP)
    // NOTES: a preprocessor branch, not `if constexpr (Backend::kind == ...)`. Only one
    // backend exists per build (see `ActiveBackend`), and each side names something the
    // other build cannot see: `nvshmemx_barrier_all_block` is a non-dependent name
    // that would have to resolve without the nvshmem headers, while `world_barrier` is
    // a member of PcclGinBackend only.
#ifdef DEEPEP_LEGACY_BACKEND_GIN
    if (threadIdx.x < 32) Backend::world_barrier(comm_handle);
    __syncthreads();
#else
    nvshmemx_barrier_all_block();
#endif

    // Clean
    auto thread_id = static_cast<int>(threadIdx.x);
    #pragma unroll
    for (int i = thread_id; i < num_clean_count_0; i += kNumThreads)
        clean_0[i] = 0;
    #pragma unroll
    for (int i = thread_id; i < num_clean_count_1; i += kNumThreads)
        clean_1[i] = 0;

    // Barrier after cleaning (make sure the low-latency mode works fine)
#ifdef DEEPEP_LEGACY_BACKEND_GIN
    if (threadIdx.x < 32) Backend::world_barrier(comm_handle);
    __syncthreads();
#else
    nvshmemx_barrier_all_block();
#endif
}

#ifdef DEEPEP_LEGACY_BACKEND_GIN
// Templated on Backend so Backend::quiet_all / world_barrier are DEPENDENT names,
// resolved at instantiation (device pass) — same trick as clean_low_latency_buffer.
// Using the concrete PcclGinBackend here would make them non-dependent names that
// the host pass eagerly resolves, but those members live under #ifdef __HGGC_ARCH__.
template <typename Backend, int kNumThreads> __launch_bounds__(kNumThreads, 1)
__global__ void gin_world_barrier_kernel(typename Backend::Handle comm_handle) {
    // (1) Drain all in-flight GIN ops across every context (== nvshmem_quiet).
    Backend::quiet_all(comm_handle, static_cast<int>(threadIdx.x), kNumThreads);
    __syncthreads();
    // (2) Global cross-rank barrier: LSA intra-node + Rail inter-node.
    if (threadIdx.x < 32) Backend::world_barrier(comm_handle);
    __syncthreads();
}
#endif

template <int kCyclesPerUs>
__global__ void kernel_sleep(int period_us) {
    auto start = clock64();
    if (threadIdx.x == 0) {
        while(clock64() - start < static_cast<unsigned long long>(period_us) * kCyclesPerUs);
    }
    __syncthreads();
}

}  // namespace deep_ep::legacy::internode_ll
