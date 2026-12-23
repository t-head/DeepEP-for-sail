#pragma once

#include <cstdlib>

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
    // Optional overrides for the token-balanced combine launcher shape.
    // Only consulted when combine_token_balanced==true. 0 means auto (unchanged behavior).
    // Rationale: the default token-balanced launch uses grid=num_device_sms + blockDim=1024,
    // which over-provisions for small num_experts (e.g. 128exp on 39-SM leaves 7 idle blocks).
    // These envs let a user pin grid/block to reclaim occupancy.
    int  combine_num_sms;
    int  combine_num_warps;
    // Force runtime TopK for low-latency combine comparisons.
    bool combine_topk_fallback;
    // Part of the JIT specialization and cache key.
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
            strtoll(combine_token_balanced_env ? combine_token_balanced_env : "0", NULL, 0) == 1,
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
