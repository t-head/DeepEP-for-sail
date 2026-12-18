#pragma once

// ============================================================================
// internode_ll combine AOT: shared implementation, instantiated once per
// num_topk in a dedicated translation unit.
//
// Rationale (compile time): combine_aot used to expand the full
// num_topk x hidden x quant_size product in a single body, and each expansion
// instantiates the whole `combine<...>` kernel family. Keeping all of them in
// internode_ll_aot.cu made that single object the critical path of the whole
// build (391.7s out of a 428s wheel build, while 27 of 32 CI cores sat idle).
// Splitting the num_topk dimension into separate objects lets ninja compile
// them concurrently.
//
// The host-side launch configuration logic is identical for every num_topk, so
// it lives here as a template and the .cu files only pin kNumTopk.
// ============================================================================

#include "internode_ll_combine_aot.cuh"
#include "launch.cuh"

#include <deep_ep/legacy/impls/internode_ll_combine.cuh>
#include "backend.cuh"

namespace deep_ep::legacy {

namespace internode_ll {

#if !defined(DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE)

// Shared host-side launcher. kNumTopk replaces the runtime num_topk switch
// that this body used to perform over the hidden/quant_size product; the
// switch now happens in combine_aot() before the call.
template <int kNumTopk>
void combine_aot_impl(DEEPEP_LL_COMBINE_AOT_PARAMS) {
    if constexpr (kNumTopk == 0) {
        // num_topk fallback instantiation: num_topk is a runtime value here, so the
        // only requirement is that the kernel's top-k loop bound is in range.
        EP_HOST_ASSERT_MSG(num_topk >= 1 and num_topk <= kNumMaxTopK,
                           "num_topk fallback supports [1, " << kNumMaxTopK << "], got " << num_topk);
    } else {
        EP_HOST_ASSERT(num_topk == kNumTopk);
    }

    auto& env = getKernelEnvCache();
    if (!env.disable_hgtx) {
        std::string profiler_name = "[deepep]t:" + std::to_string(num_combined_tokens) + " k:" + std::to_string(num_topk) + \
        " e:" + std::to_string(num_experts) + " h:" + std::to_string(hidden) + " r:" + std::to_string(rank) + \
        " w:" + std::to_string(num_ranks) + " z:" + std::to_string(zero_copy) + " p:" + std::to_string(phases) + \
        " o:" + std::to_string(overlap) + " i:" + std::to_string(icn_use);
        hgtxRangePushA(profiler_name.c_str());
    }
    constexpr int kNumBlocksPerSm = 1;
    // Bound of the shared, local-expert-indexed prefix-sum array in the overlap
    // combine kernel, passed below as the kernel's `kSmemMaxLocalExperts` template
    // argument. It is NOT a cap on `num_experts`; only the overlap branch turns it
    // into a capacity (`* num_ranks`) and the kernel re-checks it with
    // EP_DEVICE_ASSERT. Kept local to this launcher (combine_jit has the twin
    // definition) so no other path can mistake it for a global expert limit.
    constexpr int kNumMaxLocalExperts = 512;
    int num_warp_groups, num_warps_per_group, num_recv_per_sm, num_warps;
    int group_width = 1;
    // Expert capacity is branch-specific: the launch configurations below
    // map experts onto blocks in different ways, so each one sets its own
    // limit and the shared assert after the branch just enforces it. Seeded with
    // an impossible capacity so that a future branch which forgets to assign it
    // trips the assert instead of reading an indeterminate value.
    int max_supported_experts = -1;

    // for dispatch strategy config
    LegacyDispatchConfig config;
    config.dispatch_policy = LEGACY_DISPATCH_MASK_ADAPTIVE;
    config.one_batch_per_ce = 1;

    constexpr int kNumMaxWarpGroups = 15;
    int maxWarps = 32;

    auto fits_experts = [&](int eff_sms, int warps) {
        int g = ceil_div(num_experts, eff_sms);
        if (g > kNumMaxWarpGroups) return false;
        const int wpg = warps / g;
        if (wpg < 1) return false;
        return ceil_div(num_experts, g) <= eff_sms;
    };

    if (overlap == true and phases == LOW_LATENCY_SEND_PHASE) {
        num_warp_groups = 1;
        num_warps_per_group = 32;
        num_recv_per_sm = ceil_div(num_combined_tokens, num_device_sms);
        EP_HOST_ASSERT(num_warp_groups > 0 and num_warps_per_group > 0 and num_recv_per_sm >= 0);
        num_warps = num_warp_groups * num_warps_per_group;
        config.dispatch_policy = LEGACY_DISPATCH_MASK_FULL;
        // This branch does NOT map one expert onto one warp group: the kernel walks
        // `valid_signal_idx` strided by the grid size (see the kOverlap send path in
        // internode_ll_combine.cuh), so a single block can serve arbitrarily many
        // experts and `num_experts <= num_device_sms * kNumMaxWarpGroups` is simply
        // the wrong invariant here. The real bound is the per-expert prefix-sum array
        // in shared memory, which is indexed by *local* expert id.
        max_supported_experts = kNumMaxLocalExperts * num_ranks;
    } else if (env.combine_token_balanced && !overlap) {
        max_supported_experts = configureTokenBalancedCombine(
            is_icn_only(icn_use) && !use_fp8 && !use_int8, num_device_sms, num_experts, num_ranks,
            num_max_dispatch_tokens_per_rank, num_combined_tokens, hidden,
            num_sms, num_warps, num_warp_groups, num_warps_per_group, group_width);
    } else {
        const bool need_half = not fits_experts(num_device_sms, maxWarps);
        const bool half_warps = need_half and fits_experts(num_device_sms * 2, maxWarps / 2);
        if (half_warps) {
            maxWarps /= 2;
            num_device_sms *= 2;
        }
        num_warp_groups = ceil_div(num_experts, num_device_sms);
        num_warp_groups = min(num_warp_groups, kNumMaxWarpGroups);
        num_warps_per_group = maxWarps / num_warp_groups;
        num_recv_per_sm = ceil_div(num_combined_tokens, num_device_sms);
        EP_HOST_ASSERT(num_warp_groups > 0 and num_warps_per_group > 0 and num_recv_per_sm >= 0);

        num_warps = num_warp_groups * num_warps_per_group;
        if (overlap)
            num_sms = max(ceil_div(num_experts, num_warp_groups),
                    num_recv_per_sm == 0 ? 1 : ceil_div(num_combined_tokens, num_recv_per_sm));
        else
            num_sms = ceil_div(num_experts, num_warp_groups);
        // One expert per warp group, `num_sms` co-resident cooperative blocks: this is
        // the branch the device-derived capacity was written for. `num_device_sms` here
        // is already doubled when the half-warps path fired.
        max_supported_experts = num_device_sms * kNumMaxWarpGroups;
    }

    config.num_blocks = num_sms;

    // Check workspace
    auto atomic_clean_flag = static_cast<int*>(workspace);
    auto atomic_finish_counter_per_expert = atomic_clean_flag + 1;
    EP_HOST_ASSERT((1 + num_experts) * sizeof(int) <= NUM_WORKSPACE_BYTES);
    EP_HOST_ASSERT(num_experts <= max_supported_experts &&
        "num_experts exceeds this combine launch configuration's capacity");

    bool use_quant = use_fp8 or use_int8;
    bool icn_only = is_icn_only(icn_use);

    EP_HOST_ASSERT(!(use_quant && (!icn_only) && zero_copy) && "quant is unsupported when input tensor is in RDMA buffer(zero_copy under rdma)");


#define COMBINE_LAUNCH_BY_DATA_TYPE(BK, hidden, numTopk, numBlocksPerSm, smemMaxLocalExperts, overlap, quantSize, combineTokenBalanced) \
do { \
    if (icn_only) { \
        if (use_int8) \
            combine_func = combine<BK, false, true, hidden, quantSize, numTopk, numBlocksPerSm, smemMaxLocalExperts, overlap, true, combineTokenBalanced>; \
        else if (use_fp8) \
            combine_func = combine<BK, true, false, hidden, quantSize, numTopk, numBlocksPerSm, smemMaxLocalExperts, overlap, true, combineTokenBalanced>; \
        else \
            combine_func = combine<BK, false, false, hidden, quantSize, numTopk, numBlocksPerSm, smemMaxLocalExperts, overlap, true, combineTokenBalanced>; \
    } else { \
        if (use_int8) \
            combine_func = combine<BK, false, true, hidden, quantSize, numTopk, numBlocksPerSm, smemMaxLocalExperts, overlap, false, combineTokenBalanced>; \
        else if (use_fp8) \
            combine_func = combine<BK, true, false, hidden, quantSize, numTopk, numBlocksPerSm, smemMaxLocalExperts, overlap, false, combineTokenBalanced>; \
        else \
            combine_func = combine<BK, false, false, hidden, quantSize, numTopk, numBlocksPerSm, smemMaxLocalExperts, overlap, false, combineTokenBalanced>; \
    } \
} while(false)

#define COMBINE_LAUNCH_CASE_IMPL(BK, HANDLE, RFLAG, NCLEAN, hidden, quantSize, numTopk) { \
auto combine_func = combine<BK, false, false, hidden, quantSize, numTopk, kNumBlocksPerSm, kNumMaxLocalExperts, false, false>; \
const bool combine_token_balanced_enabled = env_cache.combine_token_balanced; \
if (device_capability < 89 && attr[1].value.yieldMultiprocessor == HGAD_YIELD_MULTIPROCESSOR_DISPERSE) { \
    if (overlap) \
        COMBINE_LAUNCH_BY_DATA_TYPE(BK, hidden, numTopk, kNumBlocksPerSm * LL_LAUNCH_BOUNDS_HALF_CU_SCALE_FACTOR, kNumMaxLocalExperts, true, quantSize, false); \
    else { \
        if (combine_token_balanced_enabled) \
            COMBINE_LAUNCH_BY_DATA_TYPE(BK, hidden, numTopk, kNumBlocksPerSm * LL_LAUNCH_BOUNDS_HALF_CU_SCALE_FACTOR, kNumMaxLocalExperts, false, quantSize, true); \
        else \
            COMBINE_LAUNCH_BY_DATA_TYPE(BK, hidden, numTopk, kNumBlocksPerSm * LL_LAUNCH_BOUNDS_HALF_CU_SCALE_FACTOR, kNumMaxLocalExperts, false, quantSize, false); \
    } \
} else { \
    if (overlap) \
        COMBINE_LAUNCH_BY_DATA_TYPE(BK, hidden, numTopk, kNumBlocksPerSm, kNumMaxLocalExperts, true, quantSize, false); \
    else { \
        if (combine_token_balanced_enabled) \
            COMBINE_LAUNCH_BY_DATA_TYPE(BK, hidden, numTopk, kNumBlocksPerSm, kNumMaxLocalExperts, false, quantSize, true); \
        else \
            COMBINE_LAUNCH_BY_DATA_TYPE(BK, hidden, numTopk, kNumBlocksPerSm, kNumMaxLocalExperts, false, quantSize, false); \
    } \
} \
HGfunction kernelPtr = nullptr; \
HGGC_CHECK(hggcGetFuncBySymbol(reinterpret_cast<hggcFunction_t*>(&kernelPtr), (const void*)combine_func)); \
EP_HOST_ASSERT(set_dispatch_strategy(kernelPtr, &config) == 0); \
LAUNCH_KERNEL(&cfg, combine_func, \
              combined_x, \
              rdma_recv_x, RFLAG, rdma_send_x, \
              x, topk_idx, topk_weights, src_info, layout_range, \
              packed_recv_count, comp_signal, block_m, threshold, \
              combine_wait_recv_cost_stats, \
              NCLEAN, num_next_clean_count, \
              atomic_clean_flag, atomic_finish_counter_per_expert, \
              num_combined_tokens, hidden, \
              num_max_dispatch_tokens_per_rank, \
              num_topk, \
              num_experts, rank, num_ranks, \
              num_warp_groups, num_warps_per_group, group_width, \
              phases, zero_copy, round_scale, profiler_info, (HANDLE)); } break

    with_ll_backend([&](auto backend) {
    using LLBackend = decltype(backend);
    SETUP_LAUNCH_CONFIG(num_sms, num_warps * 32, stream);
#define COMBINE_LAUNCH_CASE(hidden, quantSize, numTopk) COMBINE_LAUNCH_CASE_IMPL(LLBackend, active_backend_handle(), rdma_recv_flag, next_clean, hidden, quantSize, numTopk)
    SWITCH_HIDDEN_AND_QUANTSIZE_WITH_NUMTOPK(COMBINE_LAUNCH_CASE, kNumTopk);
#undef COMBINE_LAUNCH_CASE
#undef COMBINE_LAUNCH_CASE_IMPL
#undef COMBINE_LAUNCH_BY_DATA_TYPE
    });
    if (!env.disable_hgtx) {
        hgtxRangePop();
    }
}

#endif // !DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE

} // namespace internode_ll

} // namespace deep_ep::legacy
