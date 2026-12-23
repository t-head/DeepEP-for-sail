#pragma once

#include <hggc.h>
#include <hggc_runtime.h>
#include <array>
#include <filesystem>
#include <memory>
#include <thread>
#include <variant>
#include <deep_ep/common/exception.cuh>

#include "../utils/lazy_driver.hpp"
#include "../utils/system.hpp"

#ifndef DEEPEP_LEGACY_BACKEND_GIN
// Use the SDK's Host declarations and aliases; do not redefine its ABI here.
#include <host/nvshmemx_api.h>
#endif

namespace deep_ep::jit {

#if HGGCRT_VERSION >= 12080 and defined(EP_JIT_USE_RUNTIME_API)

// Use HGGC runtime API
struct LibraryHandle {
    hggcLibrary_t library;
    bool init_sailshmem;
};
using KernelHandle = hggcKernel_t;
using LaunchConfigHandle = hggcLaunchConfig_t;
using LaunchAttrHandle = hggcLaunchAttribute;

#define EP_HGGC_UNIFIED_CHECK HGGC_RUNTIME_CHECK

static KernelHandle load_kernel(const std::filesystem::path& hgbin_path, const std::string& func_name,
                                LibraryHandle *library_opt = nullptr, bool init_sailshmem = false) {
#ifdef DEEPEP_LEGACY_BACKEND_GIN
    EP_HOST_ASSERT(not init_sailshmem and "init_sailshmem is not supported in a PCCL GIN build");
#endif
    hggcLibrary_t library{};
    KernelHandle kernel{};
    HGGC_RUNTIME_CHECK(hggcLibraryLoadFromFile(&library, hgbin_path.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0));
    ScopeExit rollback([&]() noexcept {
        best_effort_cleanup("hggcLibraryUnload after failed load", [&] { return hggcLibraryUnload(library); });
    });
    // Resolve the entry point before registering persistent SailSHMEM device state.
    HGGC_RUNTIME_CHECK(hggcLibraryGetKernel(&kernel, library, func_name.c_str()));
#ifndef DEEPEP_LEGACY_BACKEND_GIN
    if (init_sailshmem) {
        const auto ret = nvshmemx_hglibrary_init(library);
        EP_HOST_ASSERT(ret == 0 and "nvshmemx_hglibrary_init failed; sailSHMEM device state not registered");
    }
#endif

    if (library_opt != nullptr)
        *library_opt = {library, init_sailshmem};
    rollback.release();
    return kernel;
}

static void unload_library(const LibraryHandle& library) {
    // NVSHMEM modules persist for process lifetime — do not unload.
    if (library.init_sailshmem)
        return;
    const auto error = hggcLibraryUnload(library.library);
    EP_HOST_ASSERT(error == hggcSuccess or error == hggcErrorHggcrtUnloading);
}

static LaunchConfigHandle construct_launch_config(const KernelHandle& kernel,
                                                  const hggcStream_t& stream, const int& smem_size,
                                                  const dim3& grid_dim, const dim3& block_dim, const int& cluster_dim,
                                                  const bool& cooperative, const bool& enable_pdl) {
    if (smem_size > 0)
        HGGC_RUNTIME_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));

    LaunchConfigHandle config;
    config.gridDim = grid_dim;
    config.blockDim = block_dim;
    config.dynamicSmemBytes = smem_size;
    config.stream = stream;
    config.numAttrs = 0;

    // NOTES: must use `static` or the `attr` will be deconstructed
    thread_local static LaunchAttrHandle attrs[3];
    config.attrs = attrs;
    if (cooperative) {
        auto& attr = attrs[config.numAttrs ++];
        attr.id = hggcLaunchAttributeCooperative;
        attr.val.cooperative = 1;
    }
    if (cluster_dim > 1) {
        auto& attr = attrs[config.numAttrs ++];
        attr.id = hggcLaunchAttributeClusterDimension;
        attr.val.clusterDim = {static_cast<unsigned>(cluster_dim), 1, 1};
    }
    if (enable_pdl) {
        auto& attr = attrs[config.numAttrs ++];
        attr.id = hggcLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
    }
    return config;
}

template<typename... ActTypes>
static auto launch_kernel(const KernelHandle& kernel, const LaunchConfigHandle& config, ActTypes&&... args) {
    // Driver/runtime APIs copy each value from host argument storage, including device-pointer values.
    std::array<void*, sizeof...(ActTypes)> ptr_args{const_cast<void*>(static_cast<const void*>(std::addressof(args)))...};
    return hggcLaunchKernelExC(&config, kernel, sizeof...(ActTypes) == 0 ? nullptr : ptr_args.data());
}

#else

// Use HGGC driver API
using LibraryHandle = std::variant<HGmodule, HGlibrary>;
using KernelHandle = HGfunction;
using LaunchConfigHandle = HGlaunchConfig;
using LaunchAttrHandle = HGlaunchAttribute;

#define EP_HGGC_UNIFIED_CHECK HGGC_DRIVER_CHECK

static KernelHandle load_kernel(const std::filesystem::path& hgbin_path, const std::string& func_name,
                               LibraryHandle *library_opt = nullptr, bool init_sailshmem = false) {
    KernelHandle kernel{};

    if (init_sailshmem) {
#ifdef DEEPEP_LEGACY_BACKEND_GIN
        EP_HOST_ASSERT(false and "init_sailshmem is not supported in a PCCL GIN build");
#else
        // The library API exposes constant device state to the sailSHMEM initializer.
        HGlibrary hglib{};
        HGGC_DRIVER_CHECK(hgLibraryLoadFromFile(&hglib, hgbin_path.c_str(),
                                                nullptr, nullptr, 0, nullptr, nullptr, 0));
        ScopeExit rollback([&]() noexcept {
            best_effort_cleanup("hgLibraryUnload after failed load", [&] { return hgLibraryUnload(hglib); });
        });
        HGkernel hgkernel{};
        HGGC_DRIVER_CHECK(hgLibraryGetKernel(&hgkernel, hglib, func_name.c_str()));
        HGGC_DRIVER_CHECK(hgKernelGetFunction(&kernel, hgkernel));
        // Register state only after both lookups succeed; registered Sail libraries persist for process lifetime.
        const auto ret = nvshmemx_hglibrary_init(hglib);
        EP_HOST_ASSERT(ret == 0 and "nvshmemx_hglibrary_init failed; sailSHMEM device state not registered");

        if (library_opt != nullptr)
            *library_opt = hglib;
        rollback.release();
#endif
    } else {
        // Standard path for non-NVSHMEM kernels (e.g., elastic)
        HGmodule module{};
        HGGC_DRIVER_CHECK(lazy_hgModuleLoad(&module, hgbin_path.c_str()));
        ScopeExit rollback([&]() noexcept {
            best_effort_cleanup("hgModuleUnload after failed load", [&] { return lazy_hgModuleUnload(module); });
        });
        HGGC_DRIVER_CHECK(lazy_hgModuleGetFunction(&kernel, module, func_name.c_str()));

        if (library_opt != nullptr)
            *library_opt = module;
        rollback.release();
    }
    return kernel;
}

static void unload_library(const LibraryHandle& library) {
    std::visit([](auto&& handle) {
        using T = std::decay_t<decltype(handle)>;
        if constexpr (std::is_same_v<T, HGmodule>) {
            const auto error = lazy_hgModuleUnload(handle);
            EP_HOST_ASSERT(error == HGGC_SUCCESS or error == HGGC_ERROR_DEINITIALIZED);
        }
        // HGlibrary: NVSHMEM modules persist for process lifetime — do not unload.
    }, library);
}

static LaunchConfigHandle construct_launch_config(const KernelHandle& kernel,
                                                 const hggcStream_t& stream, const int& smem_size,
                                                 const dim3& grid_dim, const dim3& block_dim, const int& cluster_dim,
                                                 const bool& cooperative, const bool& enable_pdl) {
    if (smem_size > 0)
        HGGC_DRIVER_CHECK(lazy_hgFuncSetAttribute(kernel, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_size));

    LaunchConfigHandle config;
    config.gridDimX = grid_dim.x;
    config.gridDimY = grid_dim.y;
    config.gridDimZ = grid_dim.z;
    config.blockDimX = block_dim.x;
    config.blockDimY = block_dim.y;
    config.blockDimZ = block_dim.z;
    config.sharedMemBytes = smem_size;
    config.hStream = stream;

    // Create attributes
    thread_local static LaunchAttrHandle attrs[3];
    config.attrs = attrs;
    config.numAttrs = 0;

    // Cooperative launch
    if (cooperative) {
        auto& attr = attrs[config.numAttrs ++];
        attr.id = HG_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attr.value.cooperative = 1;
    }

    // Cluster size
    // NOTES: must use `static` or the `attr` will be deconstructed
    if (cluster_dim > 1) {
        auto& attr = attrs[config.numAttrs ++];
        attr.id = HG_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attr.value.clusterDim.x = cluster_dim;
        attr.value.clusterDim.y = 1;
        attr.value.clusterDim.z = 1;
    }

    // Dependent kernel launch
    if (enable_pdl) {
        auto& attr = attrs[config.numAttrs ++];
        attr.id = HG_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attr.value.programmaticStreamSerializationAllowed = 1;
    }
    // fprintf(stderr, "gird[%d:%d:%d] block[%d:%d:%d] smem_size %d cooperative %d cluster_dim %d enable_pdl %d\n",
    //         config.gridDimX, config.gridDimY, config.gridDimZ, config.blockDimX, config.blockDimY, config.blockDimZ,
    //         config.sharedMemBytes, cooperative, cluster_dim, enable_pdl);
    return config;
}

template<typename... ActTypes>
static auto launch_kernel(const KernelHandle& kernel, const LaunchConfigHandle& config, ActTypes&&... args) {
    // Keep argument addresses until the synchronous API call has copied all scalar/POD/pointer values.
    std::array<void*, sizeof...(ActTypes)> ptr_args{const_cast<void*>(static_cast<const void*>(std::addressof(args)))...};
    return lazy_hgLaunchKernelEx(&config, kernel, sizeof...(ActTypes) == 0 ? nullptr : ptr_args.data(), nullptr);
}

#endif

static HGfunction get_driver_function(const KernelHandle& kernel) {
#if HGGCRT_VERSION >= 12080 and defined(EP_JIT_USE_RUNTIME_API)
    HGfunction function;
    HGGC_DRIVER_CHECK(hgKernelGetFunction(&function, kernel));
    return function;
#else
    return kernel;
#endif
}

} // namespace deep_ep::jit
