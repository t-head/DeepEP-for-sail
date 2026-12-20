// ============================================================================
// internode_ll dispatch AOT: shared implementation, instantiated once per
// kMultiSlotTopK value in a dedicated translation unit.
//
// Rationale (compile time): dispatch_aot expands the full hidden x quant_size
// product in one body, and each expansion instantiates the whole `dispatch<...>`
// kernel family. That already made it the slowest object of the wheel build
// (391.7s of a 428s build when it still shared a TU with combine), so the
// kMultiSlotTopK dimension gets its own object rather than doubling this one.
//
// Rationale (why kMultiSlotTopK is a template argument at all): the warp-strided
// top-k send loop costs stack frame and object size even when num_topk <=
// num_warps makes it a single iteration, and the frame is sized for the worst
// path, so a runtime branch cannot recover it. See internode_ll_dispatch.cuh.
//
// The host-side launch configuration logic is identical for both values, so it
// lives here as a template and the .cu files only pin kMultiSlotTopK.
// ============================================================================

#pragma once

#include "internode_ll_dispatch_aot.cuh"
#include "launch.cuh"

#include <deep_ep/legacy/impls/internode_ll_dispatch.cuh>
#include "backend.cuh"

#if !defined(DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE)

namespace deep_ep::legacy {

namespace internode_ll {

// Shared host-side launcher. kMultiSlotTopK selects how the kernel maps top-k
// slots onto warps; everything else is identical between the two entry points.
template <bool kMultiSlotTopK>
void dispatch_aot_impl(DEEPEP_LL_DISPATCH_AOT_PARAMS) {
    auto& env = getKernelEnvCache();
    if (!env.disable_hgtx) {
        std::string profiler_name = "[deepep]t:" + std::to_string(num_tokens) + " k:" + std::to_string(num_topk) + \
        " e:" + std::to_string(num_experts) + " h:" + std::to_string(hidden) + " r:" + std::to_string(rank) + \
        " w:" + std::to_string(num_ranks) + " q:" + std::to_string(quant_size) + " p:" + std::to_string(phases) + \
        " i:" + std::to_string(icn_use);
        hgtxRangePushA(profiler_name.c_str());
    }

    constexpr int kNumBlocksPerSm = 1;
    // Hard device cap: the combine kernel sizes its per-token register arrays
    // for at most 32 top-k slots. num_topk does NOT otherwise constrain the
    // launch shape: on the kMultiSlotTopK instantiation the dispatch send phase
    // walks top-k slots with a warp-strided loop (see internode_ll_dispatch.cuh),
    // so a warp can serve several slots. Keeping num_topk out of the sizing math
    // is what lets num_topk = 16 run on configurations where num_warps_per_group
    // collapses to 1.
    constexpr int kNumMaxTopK = 32;

    const bool icn_only = is_icn_only(icn_use);
    const bool dispatch_token_balanced = env.use_dispatch_token_balanced(icn_only);
    const auto geo = dispatch_launch_geometry(num_experts, num_tokens, num_device_sms,
                                              device_capability, dispatch_token_balanced,
                                              num_topk, num_ranks, icn_only);
    num_device_sms = geo.num_device_sms;
    const int num_warp_groups = geo.num_warp_groups;
    const int num_warps_per_group = geo.num_warps_per_group;
    EP_HOST_ASSERT(num_warp_groups > 0 and num_warps_per_group > 0);

    const auto num_warps = geo.num_warps;
    const auto num_sms = geo.num_sms;
    EP_HOST_ASSERT(num_warps <= WARP_SIZE);
    EP_HOST_ASSERT(dispatch_token_balanced ? (num_warp_groups <= num_warps)
                                           : (num_warp_groups <= kNumMaxNamedBarrierGroups));
    EP_HOST_ASSERT(num_topk <= kNumMaxTopK);
    // One warp per top-k slot is only valid when there are enough warps. The
    // runtime dispatcher in internode_ll_aot.cu routes geometries that violate
    // this to the kMultiSlotTopK entry point, so reaching here means the choice
    // and the geometry disagree.
    if constexpr (not kMultiSlotTopK)
        EP_HOST_ASSERT_MSG(num_topk <= num_warps,
                           "single-slot dispatch needs num_topk <= num_warps, got num_topk="
                           << num_topk << " num_warps=" << num_warps
                           << " (num_experts=" << num_experts << ")");
    EP_HOST_ASSERT(num_experts <= geo.max_supported_experts);
    EP_HOST_ASSERT(num_sms <= num_device_sms);
    // NOTE: deliberately no `num_experts / num_ranks <= kNumMaxLocalExperts` here.
    // That constant bounds a shared-memory array that exists only in the overlap
    // combine kernel; dispatch has no local-expert-indexed static array, and the
    // combine launchers enforce the bound on the branch where it applies.

    // Workspace checks
    auto atomic_counter_per_expert = static_cast<int*>(workspace);
    auto atomic_finish_counter_per_expert = atomic_counter_per_expert + num_experts;
    EP_HOST_ASSERT(num_experts * sizeof(int) * 2 <= NUM_WORKSPACE_BYTES);
    EP_HOST_ASSERT(quant_size == 32 or quant_size == 128 or quant_size == hidden);

    // for dispatch strategy config
    LegacyDispatchConfig config;
    config.dispatch_policy = LEGACY_DISPATCH_MASK_ADAPTIVE;
    config.one_batch_per_ce = 1;
    config.num_blocks = num_sms;

    bool use_quant = use_fp8 or use_int8 or use_ue8m0 or use_mxfp4;

    // FP8 / MXFP4 checks
    if (use_ue8m0)
        EP_HOST_ASSERT(use_mxfp4 or round_scale and "UE8M0 SF requires `round_scale=True`");
    if (use_mxfp4 and not mxfp4_scale_row_major)
        EP_HOST_ASSERT(use_ue8m0 and "MXFP4 with column-major scales requires use_ue8m0=True");

#define DISPATCH_LAUNCH_BY_DATA_TYPE(BK, hidden, numBlocksPerSm, quantSize, icn_only, dispatchTokenBalanced) \
do { \
    if constexpr (quantSize == QUANT_SIZE_GROUP_32) { \
        EP_HOST_ASSERT(use_mxfp4); \
        if (mxfp4_scale_row_major) \
            dispatch_func = dispatch<BK, false, true, false, true, hidden, quantSize, numBlocksPerSm, icn_only, true, dispatchTokenBalanced, kMultiSlotTopK>; \
        else \
            dispatch_func = dispatch<BK, false, true, false, true, hidden, quantSize, numBlocksPerSm, icn_only, false, dispatchTokenBalanced, kMultiSlotTopK>; \
    } else if constexpr (quantSize == QUANT_SIZE_GROUP_128) { \
        EP_HOST_ASSERT(use_int8 or use_fp8); \
        if (use_int8) \
            dispatch_func = dispatch<BK, false, false, true, false, hidden, quantSize, numBlocksPerSm, icn_only, true, dispatchTokenBalanced, kMultiSlotTopK>; \
        else if (use_ue8m0) \
            dispatch_func = dispatch<BK, true, true, false, false, hidden, quantSize, numBlocksPerSm, icn_only, true, dispatchTokenBalanced, kMultiSlotTopK>; \
        else \
            dispatch_func = dispatch<BK, true, false, false, false, hidden, quantSize, numBlocksPerSm, icn_only, true, dispatchTokenBalanced, kMultiSlotTopK>; \
    } else { \
        EP_HOST_ASSERT(not use_mxfp4); \
        if (use_int8) \
            dispatch_func = dispatch<BK, false, false, true, false, hidden, quantSize, numBlocksPerSm, icn_only, true, dispatchTokenBalanced, kMultiSlotTopK>; \
        else if (use_fp8 and use_ue8m0) \
            dispatch_func = dispatch<BK, true, true, false, false, hidden, quantSize, numBlocksPerSm, icn_only, true, dispatchTokenBalanced, kMultiSlotTopK>; \
        else if (use_fp8) \
            dispatch_func = dispatch<BK, true, false, false, false, hidden, quantSize, numBlocksPerSm, icn_only, true, dispatchTokenBalanced, kMultiSlotTopK>; \
        else \
            dispatch_func = dispatch<BK, false, false, false, false, hidden, quantSize, numBlocksPerSm, icn_only, true, dispatchTokenBalanced, kMultiSlotTopK>; \
    } \
} while(false)

#define DISPATCH_LAUNCH_CASE_IMPL(BK, HANDLE, RCOUNT, NCLEAN, hidden, quantSize) { \
    decltype(&dispatch<BK, false, false, false, false, hidden, QUANT_SIZE_CHANNEL, kNumBlocksPerSm, true, true, false, kMultiSlotTopK>) dispatch_func = nullptr; \
    const bool dispatch_token_balanced_enabled = dispatch_token_balanced; \
    if (device_capability < 89 && attr[1].value.yieldMultiprocessor == HGAD_YIELD_MULTIPROCESSOR_DISPERSE) { \
        if (icn_only) { \
            if (dispatch_token_balanced_enabled) \
                DISPATCH_LAUNCH_BY_DATA_TYPE(BK, hidden, kNumBlocksPerSm * LL_LAUNCH_BOUNDS_HALF_CU_SCALE_FACTOR, quantSize, true, true); \
            else \
                DISPATCH_LAUNCH_BY_DATA_TYPE(BK, hidden, kNumBlocksPerSm * LL_LAUNCH_BOUNDS_HALF_CU_SCALE_FACTOR, quantSize, true, false); \
        } else { \
            if (dispatch_token_balanced_enabled) \
                DISPATCH_LAUNCH_BY_DATA_TYPE(BK, hidden, kNumBlocksPerSm * LL_LAUNCH_BOUNDS_HALF_CU_SCALE_FACTOR, quantSize, false, true); \
            else \
                DISPATCH_LAUNCH_BY_DATA_TYPE(BK, hidden, kNumBlocksPerSm * LL_LAUNCH_BOUNDS_HALF_CU_SCALE_FACTOR, quantSize, false, false); \
        } \
    } else { \
        if (icn_only) { \
            if (dispatch_token_balanced_enabled) \
                DISPATCH_LAUNCH_BY_DATA_TYPE(BK, hidden, kNumBlocksPerSm, quantSize, true, true); \
            else \
                DISPATCH_LAUNCH_BY_DATA_TYPE(BK, hidden, kNumBlocksPerSm, quantSize, true, false); \
        } else { \
            if (dispatch_token_balanced_enabled) \
                DISPATCH_LAUNCH_BY_DATA_TYPE(BK, hidden, kNumBlocksPerSm, quantSize, false, true); \
            else \
                DISPATCH_LAUNCH_BY_DATA_TYPE(BK, hidden, kNumBlocksPerSm, quantSize, false, false); \
        } \
    } \
    HGfunction kernelPtr = nullptr; \
    HGGC_CHECK(hggcGetFuncBySymbol(reinterpret_cast<hggcFunction_t*>(&kernelPtr), (const void*)dispatch_func)); \
    EP_HOST_ASSERT(set_dispatch_strategy(kernelPtr, &config) == 0); \
    LAUNCH_KERNEL(&cfg, dispatch_func, \
          packed_recv_x, packed_recv_x_scales, \
          packed_recv_src_info, packed_recv_layout_range, \
          packed_recv_count, \
          cumulative_local_expert_recv_stats, \
          dispatch_wait_recv_cost_stats, \
          rdma_recv_x, RCOUNT, rdma_x, \
          x, topk_idx, \
          atomic_counter_per_expert, atomic_finish_counter_per_expert, \
          NCLEAN, num_next_clean_count, \
          num_tokens, num_max_dispatch_tokens_per_rank, \
          num_topk, num_experts, rank, num_ranks, num_warp_groups, num_warps_per_group, round_scale, phases, profiler_info, (HANDLE)); \
} break

    with_ll_backend([&](auto backend) {
    using LLBackend = decltype(backend);
    SETUP_LAUNCH_CONFIG(num_sms, num_warps * 32, stream);
#define DISPATCH_LAUNCH_CASE(hidden, quantSize) DISPATCH_LAUNCH_CASE_IMPL(LLBackend, active_backend_handle(), rdma_recv_count, next_clean, hidden, quantSize)
    SWITCH_HIDDEN_AND_QUANTSIZE(DISPATCH_LAUNCH_CASE);
#undef DISPATCH_LAUNCH_CASE
#undef DISPATCH_LAUNCH_CASE_IMPL
#undef DISPATCH_LAUNCH_BY_DATA_TYPE
    });
    if (!env.disable_hgtx) {
        hgtxRangePop();
    }
}

} // namespace internode_ll

} // namespace deep_ep::legacy

#endif // !DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE
