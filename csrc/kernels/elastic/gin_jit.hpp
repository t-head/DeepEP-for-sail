#pragma once

#include <pccl.h>
#include <pccl_device.h>
#include <algorithm>
#include <iterator>
#include <string>
#include <utility>

#if __has_include(<pccl_device/gin/gin_device_common.h>)
#include <pccl_device/net_device.h>
#endif

namespace deep_ep::elastic {

// Specialize only this JIT input. The complete source is part of the cache key.
inline std::string gin_jit_source(const pcclDevComm_t& comm, std::string code) {
#if __has_include(<pccl_device/gin/gin_device_common.h>)
    const auto count = comm.ginConnectionCount;
    if (count == 0 || count > std::size(comm.ginNetDeviceTypes))
        return code;

    struct Backend {
        unsigned type;
        const char* flag;
        bool used = false;
    };
    Backend backends[] = {
        {PCCL_NET_DEVICE_GIN_PROXY, "PCCL_GIN_PROXY_ENABLE"},
        {PCCL_NET_DEVICE_GIN_GDAKI, "PCCL_GIN_GDAKI_ENABLE"},
#if __has_include(<pccl_device/gin/troce/gin_troce.h>)
        {PCCLX_NET_DEVICE_GIN_TROCE, "PCCLX_GIN_TROCE_ENABLE"},
#endif
#if __has_include(<pccl_device/gin/eic/gin_eic.h>)
        {PCCLX_NET_DEVICE_GIN_EIC, "PCCLX_GIN_EIC_ENABLE"},
#endif
    };

    for (unsigned i = 0; i < count; ++i) {
        const auto type = comm.ginNetDeviceTypes[i];
        const auto it = std::find_if(std::begin(backends), std::end(backends),
                                     [type](const Backend& b) { return b.type == type; });
        if (it == std::end(backends))
            return code;  // Unknown backend: preserve the complete configuration.
        it->used = true;
    }

    // A fixed order gives the same key for reordered or repeated connections.
    // Keep explicit compiler overrides and place defaults before PCCL includes.
    std::string prefix;
    for (const auto& b : backends) {
        if (!b.used)
            prefix.append("#ifndef ").append(b.flag).append("\n#define ").append(b.flag).append(" 0\n#endif\n");
    }
    code.insert(0, prefix);
#else
    (void)comm;
#endif
    return code;
}

// Only barrier, dispatch and combine can be entirely local. Direct RDMA also
// has one scale-out rank, while Hybrid can have a local scale-up domain.
inline std::string collective_jit_source(const pcclDevComm_t& comm, bool is_scaleup_nvlink,
                                         int num_scaleout_ranks, std::string code) {
    if (is_scaleup_nvlink && num_scaleout_ranks == 1)
        return code;
    return gin_jit_source(comm, std::move(code));
}

}  // namespace deep_ep::elastic
