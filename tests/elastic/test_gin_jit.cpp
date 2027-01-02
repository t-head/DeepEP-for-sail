// Host-only test. Build with C++17 and the PCCL and PPU SDK include directories.
#include <iostream>
#include "../../csrc/kernels/elastic/gin_jit.hpp"

int main() {
    using deep_ep::elastic::collective_jit_source;
    using deep_ep::elastic::gin_jit_source;
    const std::string source = "#include <deep_ep/impls/dispatch.cuh>\n";
    pcclDevComm_t comm{};
    if (gin_jit_source(comm, source) != source || collective_jit_source(comm, false, 1, source) != source)
        return 1;

#if !__has_include(<pccl_device/gin/gin_device_common.h>)
    std::cout << "SKIP: PCCL GIN device headers unavailable\n";
    return 77;
#else
    struct Backend {
        unsigned type;
        std::string flag;
    };
    const Backend backends[] = {
        {PCCL_NET_DEVICE_GIN_PROXY, "PCCL_GIN_PROXY_ENABLE"},
        {PCCL_NET_DEVICE_GIN_GDAKI, "PCCL_GIN_GDAKI_ENABLE"},
#if __has_include(<pccl_device/gin/troce/gin_troce.h>)
        {PCCLX_NET_DEVICE_GIN_TROCE, "PCCLX_GIN_TROCE_ENABLE"},
#endif
#if __has_include(<pccl_device/gin/eic/gin_eic.h>)
        {PCCLX_NET_DEVICE_GIN_EIC, "PCCLX_GIN_EIC_ENABLE"},
#endif
    };
    static_assert(std::size(backends) <= std::size(comm.ginNetDeviceTypes));

    // Exercise every non-empty subset of the backends available in this SDK.
    unsigned tested = 0;
    for (unsigned mask = 1; mask < (1u << std::size(backends)); ++mask) {
        comm.ginConnectionCount = 0;
        std::string prefix;
        for (unsigned i = 0; i < std::size(backends); ++i) {
            const auto& [type, flag] = backends[i];
            if (mask & (1u << i))
                comm.ginNetDeviceTypes[comm.ginConnectionCount++] = type;
            else
                prefix += "#ifndef " + flag + "\n#define " + flag + " 0\n#endif\n";
        }
        if (gin_jit_source(comm, source) != prefix + source)
            return 2;
        // Pure LSA shares one source with or without GIN. Direct and Hybrid still use the NIC.
        if (collective_jit_source(comm, true, 1, source) != source)
            return 7;
        if (collective_jit_source(comm, false, 1, source) != prefix + source ||
            collective_jit_source(comm, true, 2, source) != prefix + source)
            return 8;
        std::reverse(comm.ginNetDeviceTypes, comm.ginNetDeviceTypes + comm.ginConnectionCount);
        if (gin_jit_source(comm, source) != prefix + source)
            return 3;
        if (comm.ginConnectionCount < std::size(comm.ginNetDeviceTypes)) {
            comm.ginNetDeviceTypes[comm.ginConnectionCount++] = comm.ginNetDeviceTypes[0];
            if (gin_jit_source(comm, source) != prefix + source)
                return 4;
        }
        ++tested;
    }

    // An unknown connection anywhere in the list must disable pruning.
    comm.ginConnectionCount = 2;
    comm.ginNetDeviceTypes[0] = PCCL_NET_DEVICE_GIN_PROXY;
    comm.ginNetDeviceTypes[1] = 255;
    if (gin_jit_source(comm, source) != source)
        return 5;
    std::swap(comm.ginNetDeviceTypes[0], comm.ginNetDeviceTypes[1]);
    if (gin_jit_source(comm, source) != source)
        return 5;

    for (auto& type : comm.ginNetDeviceTypes)
        type = PCCL_NET_DEVICE_GIN_PROXY;
    comm.ginConnectionCount = 255;
    if (gin_jit_source(comm, source) != source)
        return 6;
    std::cout << "GIN JIT selection passed (" << std::size(backends) << " backends, " << tested << " subsets)\n";
#endif
}
