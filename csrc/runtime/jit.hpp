#pragma once

#include <memory>
#include <string>
#include <utility>

#include <deep_ep/common/compiled.cuh>

#include "../jit/api.hpp"
#include "../jit/launch_runtime.hpp"
#include "../kernels/dispatch_config.hpp"

namespace deep_ep::runtime {

// Free-function launchers on top of the local JIT; legacy launchers keep using the CRTP runtimes.
struct LaunchOptions {
    hggcStream_t stream = nullptr;
    int num_smem_bytes = 0;
    dim3 grid_dim = dim3(1, 1, 1);
    dim3 block_dim = dim3(1, 1, 1);
    dim3 cluster_dim = dim3(1, 1, 1);
    bool cooperative = false;
    bool enable_pdl = false;
};

class Runtime {
public:
    jit::DeviceRuntime& device;

    Runtime(): device(*jit::device_runtime.operator->()) {}

    std::shared_ptr<jit::KernelRuntime> compile(const std::string& name, const std::string& code) const {
        // Hash the actual entry header so different communication paths of the same
        // op do not reuse a wrong include hash.
        const auto hashed_code = fmt::format("// Includes' hash value: {}\n{}",
                                             jit::include_parser->get_hash_value(code), code);
        return jit::compiler->build(name, hashed_code, /*init_sailshmem=*/false, /*skip_rdc=*/true);
    }

    template <typename... Args>
    void launch(const std::shared_ptr<jit::KernelRuntime>& kernel,
                const LaunchOptions& options, Args&&... args) const {
        EP_HOST_ASSERT(kernel != nullptr and "JIT kernel must be pre-warmed before graph capture");
        EP_HOST_ASSERT(options.cluster_dim.y == 1 and options.cluster_dim.z == 1);
        auto config = jit::construct_launch_config(
            kernel->kernel, options.stream, options.num_smem_bytes,
            options.grid_dim, options.block_dim, static_cast<int>(options.cluster_dim.x),
            options.cooperative, options.enable_pdl);
        set_kernel_dispatch_config(
            jit::get_driver_function(kernel->kernel), KERNEL_DISPATCH_AUTO,
            /*one_batch_per_ce=*/1, /*d2d_disp_ping_pong_en=*/1,
            static_cast<int>(options.grid_dim.x * options.grid_dim.y * options.grid_dim.z));
        EP_HGGC_UNIFIED_CHECK(jit::launch_kernel(kernel->kernel, config, std::forward<Args>(args)...));
    }
};

inline Runtime* get() {
    static Runtime runtime;
    return &runtime;
}

}  // namespace deep_ep::runtime
