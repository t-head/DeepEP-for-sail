#pragma once

#include <type_traits>
#include <utility>

#include <hggc.h>
#include <hggc_runtime.h>
#include <pccl.h>
#include <pccl_device.h>

#if __has_include(<pccl_device/kernel_dispatch.h>)
#define DEEPEP_HAS_KERNEL_DISPATCH_CONFIG 1
#else
#define DEEPEP_HAS_KERNEL_DISPATCH_CONFIG 0
#endif

namespace deep_ep {

enum KernelDispatchPolicy : int {
    KERNEL_DISPATCH_OFF         = -1,
#if DEEPEP_HAS_KERNEL_DISPATCH_CONFIG
    KERNEL_DISPATCH_AUTO        = PCCLX_KERNEL_DISPATCH_AUTO,
    KERNEL_DISPATCH_DRV_DEFAULT = PCCLX_KERNEL_DISPATCH_DRV_DEFAULT,
    KERNEL_DISPATCH_CUSTOM      = PCCLX_KERNEL_DISPATCH_CUSTOM,
#else
    KERNEL_DISPATCH_AUTO        = 0,
    KERNEL_DISPATCH_DRV_DEFAULT = 1,
    KERNEL_DISPATCH_CUSTOM      = 2,
#endif
};

inline bool is_kernel_ping_pong_supported() {
    static const bool supported = [] {
        int device = 0, major = 0, minor = 0;
        if (hggcGetDevice(&device) != hggcSuccess or
            hggcDeviceGetAttribute(&major, hggcDevAttrComputeCapabilityMajor, device) != hggcSuccess or
            hggcDeviceGetAttribute(&minor, hggcDevAttrComputeCapabilityMinor, device) != hggcSuccess)
            return false;
        return major * 10 + minor >= 89;
    }();
    return supported;
}

namespace detail {

template <typename ConfigT, typename = void>
struct has_dispatch_num_blocks : std::false_type {};

template <typename ConfigT>
struct has_dispatch_num_blocks<
    ConfigT, std::void_t<decltype(std::declval<ConfigT&>().numBlocks)>> : std::true_type {};

template <typename ConfigT>
inline void set_dispatch_num_blocks(ConfigT& config, const int num_blocks) {
    if constexpr (has_dispatch_num_blocks<ConfigT>::value) {
        if (num_blocks > 0)
            config.numBlocks = num_blocks;
    } else {
        (void)config, (void)num_blocks;
    }
}

}  // namespace detail

template <typename KernelHandleT>
inline int set_kernel_dispatch_config(KernelHandleT kernel, const int& policy,
                                      const int& one_batch_per_ce = 1,
                                      const int& d2d_disp_ping_pong_en = 0,
                                      const int& num_blocks = 0) {
#if DEEPEP_HAS_KERNEL_DISPATCH_CONFIG
    if constexpr (std::is_same_v<KernelHandleT, HGfunction>) {
        if (policy != KERNEL_DISPATCH_OFF) {
            pcclxKernelDispatchConfig_t config = PCCLX_KERNEL_DISPATCH_CONFIG_INITIALIZER;
            config.policy = static_cast<pcclxKernelCuMaskPolicy_t>(policy);
            config.oneBatchPerCe = one_batch_per_ce;
            config.d2dDispPingPongEn = (d2d_disp_ping_pong_en != 0 and is_kernel_ping_pong_supported()) ? 1 : 0;
            detail::set_dispatch_num_blocks(config, num_blocks);
            return static_cast<int>(pcclxKernelSetDispatchConfigByHandle(kernel, &config));
        }
    }
#endif
    (void)kernel, (void)policy, (void)one_batch_per_ce, (void)d2d_disp_ping_pong_en, (void)num_blocks;
    return 0;
}

}  // namespace deep_ep
