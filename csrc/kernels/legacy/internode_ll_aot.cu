// ============================================================================
// internode_ll AOT: lightweight kernels plus the combine_aot runtime
// dispatcher.
//
// The heavy AOT template families used to live here, which made this single
// object the critical path of the whole wheel build (391.7s of a 428s build,
// with 27 of 32 CI cores idle). They now compile as independent objects:
//   - dispatch_aot single slot -> internode_ll_dispatch_aot.cu
//   - dispatch_aot multi slot  -> internode_ll_dispatch_aot_multislot.cu
//   - combine_aot per num_topk -> internode_ll_combine_aot_topk{4,6,7,8,10,11,16}.cu
//   - combine_aot fallback     -> internode_ll_combine_aot_topk_dynamic.cu
// The num_topk switch that combine_aot used to perform inside its own launcher
// body now happens here, before dispatching into the per-num_topk entry point,
// and so does the dispatch send-mapping choice between the two dispatch objects.
// A num_topk with no static entry point lands in the fallback object, which
// takes num_topk at runtime.
// ============================================================================

#include <deep_ep/legacy/common/configs.cuh>
#include "launch.cuh"

#include "internode_ll_combine_aot.cuh"
#include "internode_ll_dispatch_aot.cuh"
#include "backend.cuh"

namespace deep_ep::legacy {

namespace internode_ll {

// ============================================================================
// clean_low_latency_buffer: simple kernel, always AOT (no JIT needed)
// ============================================================================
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

void clean_low_latency_buffer(int64_t* clean_0, int num_clean_count_0,
                              int64_t* clean_1, int num_clean_count_1,
                              hggcStream_t stream) {
    constexpr int kNumThreads = 256;

    SETUP_LAUNCH_CONFIG(1, kNumThreads, stream);
    LAUNCH_KERNEL(&cfg, (clean_low_latency_buffer<ActiveBackend, kNumThreads>),
                  clean_0, num_clean_count_0, clean_1, num_clean_count_1,
                  active_backend_handle());
}

// ============================================================================
// gin_world_barrier: GIN-only global barrier, mirroring nvshmem_barrier_all
// (drain/quiet all contexts + World-team cross-rank barrier). Always AOT.
// NOTE: sailshmem uses nvshmemx_barrier_all_on_stream; this is the GIN peer.
// ============================================================================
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

void gin_world_barrier(hggcStream_t stream) {
    constexpr int kNumThreads = 256;
    SETUP_LAUNCH_CONFIG(1, kNumThreads, stream);
    LAUNCH_KERNEL(&cfg, (gin_world_barrier_kernel<ActiveBackend, kNumThreads>), active_backend_handle());
}
#endif  // DEEPEP_LEGACY_BACKEND_GIN

// ============================================================================
// sleep: simple utility kernel, always AOT
// ============================================================================
#define NUM_CYCLES_PER_US 1700ull // 1.7GHz 1us cycles
__global__ void kernel_sleep(int period_us) {
    auto start = clock64();
    if (threadIdx.x == 0) {
        while(clock64() - start < period_us * NUM_CYCLES_PER_US);
    }
    __syncthreads();
}

void sleep(int period_us, hggcStream_t stream) {
    kernel_sleep<<<1, 1, 1, stream>>>(period_us);
}

// ============================================================================
// dispatch_aot / combine_aot: route to the specialized translation units
// ============================================================================
#if !defined(DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE)
void dispatch_aot(DEEPEP_LL_DISPATCH_AOT_PARAMS) {
    // The send phase maps top-k slots onto warps. One warp per slot is both
    // cheaper and the only mapping the pre-num_topk-16 kernel had, but it needs
    // at least num_topk warps; when the geometry cannot provide them a warp has
    // to serve several slots, which is a different instantiation because the
    // warp-strided loop costs stack frame and object size unconditionally (see
    // internode_ll_dispatch.cuh).
    //
    // Architectures with device_capability < 89 keep the 32-warp budget (num_warps in
    // 22..32), so num_topk <= 22 always picks the single-slot object. On device_capability >= 89
    // with the halved 16-warp budget, num_warps = g * (16 / g) can drop below num_topk,
    // routing to the multi-slot object.
    const bool icn_only = is_icn_only(icn_use);
    const bool dispatch_token_balanced = getKernelEnvCache().use_dispatch_token_balanced(icn_only);
    const auto geo = dispatch_launch_geometry(num_experts, num_tokens, num_device_sms,
                                              device_capability, dispatch_token_balanced,
                                              num_topk, num_ranks, icn_only);
    if (num_topk <= geo.num_warps)
        dispatch_aot_single_slot(DEEPEP_LL_DISPATCH_AOT_ARGS);
    else
        dispatch_aot_multi_slot(DEEPEP_LL_DISPATCH_AOT_ARGS);
}

void combine_aot(DEEPEP_LL_COMBINE_AOT_PARAMS) {
    // DEEPEP_COMBINE_TOPK_FALLBACK=1 forces the runtime-num_topk kernel even when a
    // static entry point exists, so the fallback can be compared against the static
    // path at the same num_topk. Off by default.
    if (getKernelEnvCache().combine_topk_fallback) {
        combine_aot_topk_dynamic(DEEPEP_LL_COMBINE_AOT_ARGS);
        return;
    }
    switch (num_topk) {
        case 4:  combine_aot_topk4(DEEPEP_LL_COMBINE_AOT_ARGS);  break;
        case 6:  combine_aot_topk6(DEEPEP_LL_COMBINE_AOT_ARGS);  break;
        case 7:  combine_aot_topk7(DEEPEP_LL_COMBINE_AOT_ARGS);  break;
        case 8:  combine_aot_topk8(DEEPEP_LL_COMBINE_AOT_ARGS);  break;
        case 10: combine_aot_topk10(DEEPEP_LL_COMBINE_AOT_ARGS); break;
        case 11: combine_aot_topk11(DEEPEP_LL_COMBINE_AOT_ARGS); break;
        case 16: combine_aot_topk16(DEEPEP_LL_COMBINE_AOT_ARGS); break;
        // Any other num_topk: the runtime-num_topk kernel rather than a hard
        // failure. Slower than a static instantiation, but functional, so a new
        // model shape no longer needs a rebuild with an added case above.
        default: combine_aot_topk_dynamic(DEEPEP_LL_COMBINE_AOT_ARGS); break;
    }
}
#endif // !DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE

} // namespace internode_ll

} // namespace deep_ep::legacy
