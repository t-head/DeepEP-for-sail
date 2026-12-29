#pragma once

#include <algorithm>
#include <cstdlib>
#include <utility>

#include <deep_ep/legacy/common/configs.cuh>
#include "deep_ep/common/exception.cuh"
#include "hggc_ad.h"

inline int getCurrentComputeCapability() {
    int device, major, minor;
    if (hggcGetDevice(&device) != hggcSuccess) return 0;
    if (hggcDeviceGetAttribute(&major, hggcDevAttrComputeCapabilityMajor, device) != hggcSuccess) return 0;
    if (hggcDeviceGetAttribute(&minor, hggcDevAttrComputeCapabilityMinor, device) != hggcSuccess) return 0;
    return major * 10 + minor;
}

inline bool isAiuSupportedComputeCapability() {
    const int cc = getCurrentComputeCapability();
    return cc == 80 || cc == 89;
}

struct KernelEnvCache {
    bool disperse;
    bool disable_sub_dispatch;
    bool disable_hgtx;
    // Direct-dispatch only: when true, atomic warps still do
    // reservation/publish-count (lane 0 only), then ALL warps participate
    // in the send wave.
    bool all_warps_send;
    bool combine_token_balanced;
    // Tri-state override for token-balanced low-latency dispatch:
    //   -1 (unset): auto — enabled on ICN-only paths, disabled on RDMA/hybrid paths
    //    0: force disabled
    //    1: force enabled
    int dispatch_token_balanced;
    // Token-balanced launch overrides (0 = automatic).
    int  combine_num_sms;
    int  combine_num_warps;
    // Force low-latency combine to use runtime num_topk (kNumTopk == 0).
    bool combine_topk_fallback;
    bool enable_profiler;

    bool use_dispatch_token_balanced(bool icn_only) const {
        return dispatch_token_balanced < 0 ? icn_only : (dispatch_token_balanced == 1);
    }
};

inline const KernelEnvCache& getKernelEnvCache() {
    static const KernelEnvCache cfg = []{
        char * dispatch_disperse_env = getenv("DEEPEP_DISPATCH_DISPERSE");
        char * disable_sub_dispatch_env = getenv("DEEPEP_DISABLE_SUB_DISPATCH");
        char * disable_hgtx_env = getenv("DEEPEP_DISABLE_HGTX");
        char * all_warps_send_env = getenv("DEEPEP_DIRECT_ALL_WARPS_SEND");
        char * combine_token_balanced_env = getenv("DEEPEP_COMBINE_TOKEN_BALANCED");
        char * dispatch_token_balanced_env = getenv("DEEPEP_DISPATCH_TOKEN_BALANCED");
        char * combine_num_sms_env = getenv("DEEPEP_COMBINE_NUM_SMS");
        char * combine_num_warps_env = getenv("DEEPEP_COMBINE_NUM_WARPS");
        char * combine_topk_fallback_env = getenv("DEEPEP_COMBINE_TOPK_FALLBACK");
        char * enable_profiler_env = getenv("DEEPEP_PROFILER_ENABLE");
        KernelEnvCache c {
            strtoll(dispatch_disperse_env ? dispatch_disperse_env : "0", NULL, 0) == 1,
            strtoll(disable_sub_dispatch_env ? disable_sub_dispatch_env : "0", NULL, 0) == 1,
            strtoll(disable_hgtx_env ? disable_hgtx_env : "0", NULL, 0) == 1,
            strtoll(all_warps_send_env ? all_warps_send_env : "0", NULL, 0) == 1,
            strtoll(combine_token_balanced_env ? combine_token_balanced_env : "1", NULL, 0) == 1,
            (dispatch_token_balanced_env && dispatch_token_balanced_env[0] != '\0')
                ? (int)strtoll(dispatch_token_balanced_env, NULL, 0)
                : -1,
            (int)strtoll(combine_num_sms_env ? combine_num_sms_env : "0", NULL, 0),
            (int)strtoll(combine_num_warps_env ? combine_num_warps_env : "0", NULL, 0),
            strtoll(combine_topk_fallback_env ? combine_topk_fallback_env : "0", NULL, 0) == 1,
            strtoll(enable_profiler_env ? enable_profiler_env : "0", NULL, 0) == 1,
        };
        return c;
    }();
    return cfg;
}

// Both launchers must use the same block shape and task limits.
inline int configureTokenBalancedCombine(bool grouped_icn, int device_sms, int experts, int ranks,
                                         int capacity, int tokens, int hidden, int& blocks, int& warps,
                                         int& warp_groups, int& warps_per_group, int& group_width) {
    const auto& env = getKernelEnvCache();
    const auto div_up = [](int n, int d) { return n / d + (n % d != 0); };
    EP_HOST_ASSERT(env.combine_num_sms >= 0 && env.combine_num_warps >= 0 &&
                   "DEEPEP_COMBINE_NUM_SMS and DEEPEP_COMBINE_NUM_WARPS must be nonnegative");
    warps = env.combine_num_warps > 0 ? env.combine_num_warps : (grouped_icn ? 16 : 32);
    EP_HOST_ASSERT(warps <= 32);
    group_width = 1;
    if (!grouped_icn) {
        // One warp per completion flag and one lane per prefix-sum entry.
        blocks = env.combine_num_sms > 0 ? env.combine_num_sms : device_sms;
        const int tasks = div_up(experts, blocks);
        EP_HOST_ASSERT(tasks <= WARP_SIZE && tasks <= warps &&
                       "Token-balanced combine needs one warp per expert task");
        warp_groups = std::min(tasks, 15);
        warps_per_group = 1;
        return blocks * WARP_SIZE;
    }

    // Group heads index remote completion flags. Use only dimensions shared by all ranks.
    const int local = experts / ranks;
    const int target_groups = std::max(4, div_up(capacity, 8));
    group_width = std::clamp(div_up(local, target_groups), 4, WARP_SIZE);

    // Size the local grid for group sends and independent reduction columns.
    const int send = ranks * div_up(local, group_width);
    const int64_t recv = int64_t(tokens) * div_up(hidden, 256 * warps);
    const int budget = device_sms * std::min(2, 32 / warps);
    blocks = env.combine_num_sms > 0 ? env.combine_num_sms : static_cast<int>(std::min<int64_t>(budget, send + recv));
    EP_HOST_ASSERT(blocks > 0 && blocks <= budget &&
                   "DEEPEP_COMBINE_NUM_SMS exceeds the grouped combine budget for DEEPEP_COMBINE_NUM_WARPS");
    warp_groups = 1;
    warps_per_group = warps;
    return experts;
}

// TODO: runtime do not support hggcLaunchKernelExAD yet, munally workaround here
// need remove after driver support
template<typename... ExpTypes, typename... ActTypes>
static __inline__ __host__ hggcError_t launch_kernel_ex_ad(
  HGlaunchConfigAD *config,
  void (*kernel)(ExpTypes...),
  ActTypes &&... args
)
{
    HGfunction hfunc;
    hggcGetFuncBySymbol(&hfunc, (const void*)kernel);
    return [&](ExpTypes... coercedArgs) {
        void *pArgs[] = { &coercedArgs... };
        return (hggcError_t)(hgLaunchKernelExAD(config, hfunc, pArgs, nullptr));
    }(std::forward<ActTypes>(args)...);
}

#ifndef SETUP_LAUNCH_CONFIG
#define SETUP_LAUNCH_CONFIG(num_sms, num_threads, stream) \
    auto & env_cache = getKernelEnvCache(); \
    HGlaunchConfigAD cfg = {num_sms, 1, 1, num_threads, 1, 1, 0, stream, nullptr, 0}; \
    HGlaunchAttributeAD attr[2]; \
    attr[0].id = HGAD_LAUNCH_ATTRIBUTE_COOPERATIVE; \
    attr[0].value.cooperative = 1; \
    attr[1].id = HGAD_LAUNCH_ATTRIBUTE_YIELD_MULTIPROCESSOR; \
    attr[1].value.yieldMultiprocessor = env_cache.disperse ? \
                                    HGAD_YIELD_MULTIPROCESSOR_DISPERSE : HGAD_YIELD_MULTIPROCESSOR_NONE; \
    cfg.attrs = attr; \
    cfg.numAttrs = 2
#endif

#ifndef LAUNCH_KERNEL
#define LAUNCH_KERNEL(config, kernel, ...) HGGC_CHECK(launch_kernel_ex_ad(config, kernel, ##__VA_ARGS__))
#endif

#ifndef SETUP_LAUNCH_CONFIG
#define SETUP_LAUNCH_CONFIG(num_sms, num_threads, stream) \
    hggcLaunchConfig_t cfg = {(num_sms), (num_threads), 0, stream, nullptr, 0}; \
    hggcLaunchAttribute attr[1]; \
    attr[0].id = hggcLaunchAttributeCooperative; \
    attr[0].val.cooperative = 1; \
    cfg.attrs = attr; \
    cfg.numAttrs = 1
#endif

#ifndef LAUNCH_KERNEL
#define LAUNCH_KERNEL(config, kernel, ...) HGGC_CHECK(hggcLaunchKernelEx(config, kernel, ##__VA_ARGS__))
#endif
