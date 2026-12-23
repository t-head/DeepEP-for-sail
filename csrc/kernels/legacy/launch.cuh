#pragma once

#include <algorithm>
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
    // Force the combine kernel's num_topk fallback (the runtime-num_topk
    // instantiation, kNumTopk == 0) even when a static instantiation exists for
    // this num_topk. Off by default: the fallback is otherwise only reached for a
    // num_topk that has no AOT/JIT specialization. Its purpose is A/B-ing the
    // fallback against the static path at a num_topk both support (e.g. 8).
    bool combine_topk_fallback;
    // Runtime profiler toggle. AOT-only kernels (e.g. dispatch_direct) pick
    // between the kEnableProfiler=true/false template instantiations based on
    // this flag; JIT kernels bake the same value into the JIT source string.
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

namespace deep_ep::legacy {

inline HGlaunchConfigAD make_helper_launch_config(HGlaunchAttributeAD (&attr)[2],
                                                 int grid, int threads, hggcStream_t stream) {
    auto& env_cache = getKernelEnvCache();
    HGlaunchConfigAD config = {
        static_cast<unsigned>(grid), 1, 1,
        static_cast<unsigned>(threads), 1, 1,
        0,
        stream,
        nullptr, 0
    };
    attr[0].id = HGAD_LAUNCH_ATTRIBUTE_COOPERATIVE;
    attr[0].value.cooperative = 1;
    attr[1].id = HGAD_LAUNCH_ATTRIBUTE_YIELD_MULTIPROCESSOR;
    attr[1].value.yieldMultiprocessor = env_cache.disperse ?
                                    HGAD_YIELD_MULTIPROCESSOR_DISPERSE : HGAD_YIELD_MULTIPROCESSOR_NONE;
    config.attrs = attr;
    config.numAttrs = 2;
    return config;
}

template <typename... Args>
inline void launch_cooperative(HGfunction kernel, hggcStream_t stream, int grid, int threads, Args... args) {
    HGlaunchAttributeAD attrs[2];
    auto config = make_helper_launch_config(attrs, grid, threads, stream);
    void* params[] = {&args...};
    HGGC_DRIVER_CHECK(hgLaunchKernelExAD(&config, kernel, params, nullptr));
}

}  // namespace deep_ep::legacy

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

#ifndef SETUP_LAUNCH_CONFIG_SUB_DISPATCH
#define SETUP_LAUNCH_CONFIG_SUB_DISPATCH(num_sms, num_threads, stream) \
    auto & env_cache = getKernelEnvCache(); \
    HGlaunchConfigAD cfg = {num_sms, 1, 1, num_threads, 1, 1, 0, stream, nullptr, 0}; \
    HGlaunchAttributeAD attr[3]; \
    attr[0].id = HGAD_LAUNCH_ATTRIBUTE_COOPERATIVE; \
    attr[0].value.cooperative = 1; \
    attr[1].id = HGAD_LAUNCH_ATTRIBUTE_YIELD_MULTIPROCESSOR; \
    attr[1].value.yieldMultiprocessor = env_cache.disperse ? \
                                    HGAD_YIELD_MULTIPROCESSOR_DISPERSE : HGAD_YIELD_MULTIPROCESSOR_NONE; \
    attr[2].id = HGAD_LAUNCH_ATTRIBUTE_SCHED_PREFERENCE; \
    attr[2].value.schedPreference.blocksPerMultiprocessor = 1; \
    attr[2].value.schedPreference.gridStepX = 1; \
    attr[2].value.schedPreference.gridStepY = 1; \
    attr[2].value.schedPreference.flags = env_cache.disable_sub_dispatch ? HGAD_SCHED_PREFER_NONE : HGAD_SCHED_PREFER_SYMM; \
    cfg.attrs = attr; \
    cfg.numAttrs = 3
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

#define SWITCH_RANKS(case_macro, ranks) \
    switch (ranks) { \
        case 2: case_macro(2); \
        case 4: case_macro(4); \
        case 8: case_macro(8); \
        case 16: case_macro(16); \
        default: EP_HOST_ASSERT(false and "Unsupported ranks"); \
    } while (false)

// Intranode-only: the intranode kernels handle more ranks than warps (see
// `RankWarpTiling`), so they also instantiate 32/64. Kept separate from
// `SWITCH_RANKS` on purpose -- internode passes `num_local_ranks` there and its
// kernels are not built for those counts.
#define SWITCH_RANKS_EXT(case_macro, ranks) \
    switch (ranks) { \
        case 2: case_macro(2); \
        case 4: case_macro(4); \
        case 8: case_macro(8); \
        case 16: case_macro(16); \
        case 32: case_macro(32); \
        case 64: case_macro(64); \
        default: EP_HOST_ASSERT(false and "Unsupported ranks"); \
    } while (false)

#define SWITCH_LOCAL_RANKS(case_macro, num_rdma_ranks, num_local_ranks) do { \
    switch (num_local_ranks) { \
        case 8: case_macro(num_rdma_ranks, 8); \
        case 16: case_macro(num_rdma_ranks, 16); \
        default: EP_HOST_ASSERT(false and "Unsupported local ranks"); \
    } \
} while (false)

#define SWITCH_RDMA_AND_LOCAL_RANKS(case_macro) do { \
    switch (num_rdma_ranks) { \
        case 2: SWITCH_LOCAL_RANKS(case_macro, 2, num_local_ranks); break; \
        case 4: SWITCH_LOCAL_RANKS(case_macro, 4, num_local_ranks); break; \
        case 8: SWITCH_LOCAL_RANKS(case_macro, 8, num_local_ranks); break; \
        case 16: SWITCH_LOCAL_RANKS(case_macro, 16, num_local_ranks); break; \
        default: EP_HOST_ASSERT(false and "Unsupported RDMA ranks"); break; \
    } \
} while (false)

#define SWITCH_RANKS_WITH_DTYPE(dtype, case_macro) \
    switch (num_ranks) { \
        case 2: case_macro(dtype, 2); \
        case 4: case_macro(dtype, 4); \
        case 8: case_macro(dtype, 8); \
        case 16: case_macro(dtype, 16); \
        default: EP_HOST_ASSERT(false && "Unsupported ranks"); \
    } while (false)

// Intranode-only, see `SWITCH_RANKS_EXT`.
#define SWITCH_RANKS_WITH_DTYPE_EXT(dtype, case_macro) \
    switch (num_ranks) { \
        case 2: case_macro(dtype, 2); \
        case 4: case_macro(dtype, 4); \
        case 8: case_macro(dtype, 8); \
        case 16: case_macro(dtype, 16); \
        case 32: case_macro(dtype, 32); \
        case 64: case_macro(dtype, 64); \
        default: EP_HOST_ASSERT(false && "Unsupported ranks"); \
    } while (false)

#define SWITCH_TYPES(case_macro) \
    switch (type) { \
        case HGGC_R_16BF: case_macro(ppu_bfloat16); \
        default: EP_HOST_ASSERT(false && "Unsupported type"); \
    } while (false)

#define SWITCH_QUANTSIZE_WITH_HIDDEN(case_macro, hidden, quant_size) \
    switch (quant_size) { \
        case 32: case_macro(hidden, 32); break; \
        case 128: case_macro(hidden, 128); break; \
        default: EP_HOST_ASSERT(false && "Unsupported quant size"); break; \
    } while (false)

#define SWITCH_HIDDEN_AND_QUANTSIZE(case_macro) do { \
    if ((hidden == quant_size) or (not use_quant)) { \
        switch (hidden) { \
            case 2048: case_macro(2048, 0); break; \
            case 2560: case_macro(2560, 0); break; \
            case 3072: case_macro(3072, 0); break; \
            case 3584: case_macro(3584, 0); break; \
            case 4096: case_macro(4096, 0); break; \
            case 5120: case_macro(5120, 0); break; \
            case 6144: case_macro(6144, 0); break; \
            case 7168: case_macro(7168, 0); break; \
            case 8192: case_macro(8192, 0); break; \
            default: EP_HOST_ASSERT(false and "Unsupported hidden"); break; \
        } \
    } else { \
        switch (hidden) { \
            case 2048: SWITCH_QUANTSIZE_WITH_HIDDEN(case_macro, 2048, quant_size); break; \
            case 2560: SWITCH_QUANTSIZE_WITH_HIDDEN(case_macro, 2560, quant_size); break; \
            case 3072: SWITCH_QUANTSIZE_WITH_HIDDEN(case_macro, 3072, quant_size); break; \
            case 3584: SWITCH_QUANTSIZE_WITH_HIDDEN(case_macro, 3584, quant_size); break; \
            case 4096: SWITCH_QUANTSIZE_WITH_HIDDEN(case_macro, 4096, quant_size); break; \
            case 5120: SWITCH_QUANTSIZE_WITH_HIDDEN(case_macro, 5120, quant_size); break; \
            case 6144: SWITCH_QUANTSIZE_WITH_HIDDEN(case_macro, 6144, quant_size); break; \
            case 7168: SWITCH_QUANTSIZE_WITH_HIDDEN(case_macro, 7168, quant_size); break; \
            case 8192: SWITCH_QUANTSIZE_WITH_HIDDEN(case_macro, 8192, quant_size); break; \
            default: EP_HOST_ASSERT(false and "Unsupported hidden"); break; \
        } \
    } \
} while (false)

#define SWITCH_HIDDEN(case_macro) do { \
    switch (hidden) { \
        case 2048: case_macro(2048); break; \
        case 2560: case_macro(2560); break; \
        case 3072: case_macro(3072); break; \
        case 3584: case_macro(3584); break; \
        case 4096: case_macro(4096); break; \
        case 5120: case_macro(5120); break; \
        case 6144: case_macro(6144); break; \
        case 7168: case_macro(7168); break; \
        case 8192: case_macro(8192); break; \
        default: EP_HOST_ASSERT(false and "Unsupported hidden"); break; \
    } \
} while (false)

#define SWITCH_QUANTSIZE_WITH_HIDDEN_AND_NUMTOPK(case_macro, hidden, quant_size, numTopk) \
    switch (quant_size) { \
        case 128: case_macro(hidden, 128, numTopk); break; \
        case 512: case_macro(hidden, 512, numTopk); break; \
        default: EP_HOST_ASSERT(false && "Unsupported quant size"); break; \
    } while (false)

#define SWITCH_HIDDEN_AND_QUANTSIZE_WITH_NUMTOPK(case_macro, numTopk) do { \
    if ((hidden == quant_size) or (not use_quant)) { \
        switch (hidden) { \
            case 2048: case_macro(2048, 0, numTopk); break; \
            case 2560: case_macro(2560, 0, numTopk); break; \
            case 3072: case_macro(3072, 0, numTopk); break; \
            case 3584: case_macro(3584, 0, numTopk); break; \
            case 4096: case_macro(4096, 0, numTopk); break; \
            case 5120: case_macro(5120, 0, numTopk); break; \
            case 6144: case_macro(6144, 0, numTopk); break; \
            case 7168: case_macro(7168, 0, numTopk); break; \
            case 8192: case_macro(8192, 0, numTopk); break; \
            default: EP_HOST_ASSERT(false and "Unsupported hidden"); break; \
        } \
    } else { \
        switch (hidden) { \
            case 2048: SWITCH_QUANTSIZE_WITH_HIDDEN_AND_NUMTOPK(case_macro, 2048, quant_size, numTopk); break; \
            case 2560: SWITCH_QUANTSIZE_WITH_HIDDEN_AND_NUMTOPK(case_macro, 2560, quant_size, numTopk); break; \
            case 3072: SWITCH_QUANTSIZE_WITH_HIDDEN_AND_NUMTOPK(case_macro, 3072, quant_size, numTopk); break; \
            case 3584: SWITCH_QUANTSIZE_WITH_HIDDEN_AND_NUMTOPK(case_macro, 3584, quant_size, numTopk); break; \
            case 4096: SWITCH_QUANTSIZE_WITH_HIDDEN_AND_NUMTOPK(case_macro, 4096, quant_size, numTopk); break; \
            case 5120: SWITCH_QUANTSIZE_WITH_HIDDEN_AND_NUMTOPK(case_macro, 5120, quant_size, numTopk); break; \
            case 6144: SWITCH_QUANTSIZE_WITH_HIDDEN_AND_NUMTOPK(case_macro, 6144, quant_size, numTopk); break; \
            case 7168: SWITCH_QUANTSIZE_WITH_HIDDEN_AND_NUMTOPK(case_macro, 7168, quant_size, numTopk); break; \
            case 8192: SWITCH_QUANTSIZE_WITH_HIDDEN_AND_NUMTOPK(case_macro, 8192, quant_size, numTopk); break; \
            default: EP_HOST_ASSERT(false and "Unsupported hidden"); break; \
        } \
    } \
} while (false)
