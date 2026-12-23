#pragma once

// Host-side runtime state for the legacy internode backend.
//
// Backend support is intentionally scoped to the legacy path ONLY, so this
// abstraction lives under kernels/legacy/ rather than the shared kernels/backend/
// directory (which is used by elastic/v2).
//
// WHICH backend is used is a build-time decision (`ActiveBackend` in
// backend_traits.cuh). Everything PCCL-specific in this header is compiled only
// for a GIN build so that a sailSHMEM build never needs the PCCL headers or the
// libpccl link. `LegacyBackendKind` stays unconditional: it is the wire value
// Python passes to the `Buffer` constructor, cross-checked against
// `kCompiledBackendKind`.

#include <cstdint>

#include <deep_ep/legacy/common/backend_traits.cuh>

#ifdef DEEPEP_LEGACY_BACKEND_GIN
#include <pccl.h>
#include <pccl_device.h>

#include "../dispatch_config.hpp"
#endif

#ifndef DEEPEP_LEGACY_BACKEND_GIN
namespace deep_ep::sailshmem {
    int ll_single_device_path();
}
#endif

namespace deep_ep::legacy {

enum LegacyBackendKind : int {
    LEGACY_BACKEND_SAILSHMEM = 0,
    LEGACY_BACKEND_PCCL_GIN  = 1,
};

#ifdef DEEPEP_LEGACY_BACKEND_GIN

// Device-side GIN handles, published once by Buffer::sync() (which owns the comm /
// dev-comm / window) and read by the AOT and JIT launchers. A process-wide
// singleton mirrors the existing `sailshmem::cpu_rdma_team` global so host launcher
// signatures don't need a backend argument.
struct LegacyBackendState {
    pcclDevComm_t pccl_dev_comm{};
    pcclWindow_t pccl_window{};
};

LegacyBackendState& legacy_backend_state();

#endif  // DEEPEP_LEGACY_BACKEND_GIN

inline ActiveBackend::Handle active_backend_handle() {
#ifdef DEEPEP_LEGACY_BACKEND_GIN
    return ActiveBackend::Handle{legacy_backend_state().pccl_dev_comm, legacy_backend_state().pccl_window};
#else
    return ActiveBackend::Handle{};
#endif
}


inline ActiveBackend::Handle active_backend_handle(int32_t rdma_team) {
#ifdef DEEPEP_LEGACY_BACKEND_GIN
    (void)rdma_team;
    return ActiveBackend::Handle{legacy_backend_state().pccl_dev_comm, legacy_backend_state().pccl_window};
#else
    return ActiveBackend::Handle{rdma_team};
#endif
}

// Select once per LL launch, not per WQE/notification. Every supported path has
// the same specialization rule; mixed QP protocols keep per-QP dispatch.
// Unsupported device layouts are rejected during LL initialization.
template <typename Launch>
inline void with_ll_backend(Launch&& launch) {
#ifdef DEEPEP_LEGACY_BACKEND_GIN
    launch(ActiveBackend{});
#else
    switch (sailshmem::ll_single_device_path()) {
        case QP_DATA_PATH_MLX5: launch(SailshmemLLBackend<QP_DATA_PATH_MLX5>{}); break;
        case QP_DATA_PATH_EIC: launch(SailshmemLLBackend<QP_DATA_PATH_EIC>{}); break;
        case QP_DATA_PATH_TROCE: launch(SailshmemLLBackend<QP_DATA_PATH_TROCE>{}); break;
        default: launch(ActiveBackend{}); break;
    }
#endif
}

inline const char* ll_backend_type_name() {
#ifndef DEEPEP_LEGACY_BACKEND_GIN
    switch (sailshmem::ll_single_device_path()) {
        case QP_DATA_PATH_MLX5: return "deep_ep::legacy::SailshmemLLBackend<QP_DATA_PATH_MLX5>";
        case QP_DATA_PATH_EIC: return "deep_ep::legacy::SailshmemLLBackend<QP_DATA_PATH_EIC>";
        case QP_DATA_PATH_TROCE: return "deep_ep::legacy::SailshmemLLBackend<QP_DATA_PATH_TROCE>";
        default: break;
    }
#endif
    return kCompiledBackendTypeName;
}

#ifdef DEEPEP_LEGACY_BACKEND_GIN
struct LegacyDispatchConfig {
    int dispatch_policy;
    int num_blocks;
    int one_batch_per_ce;
};
enum {
    LEGACY_DISPATCH_MASK_ADAPTIVE = KERNEL_DISPATCH_AUTO,
    LEGACY_DISPATCH_MASK_FULL     = KERNEL_DISPATCH_DRV_DEFAULT,
};
#else
using LegacyDispatchConfig = sailshmemi_dispatch_config;
enum {
    LEGACY_DISPATCH_MASK_ADAPTIVE = SAILSHMEM_DISPATCH_STRATEGY_MASK_ADAPTIVE,
    LEGACY_DISPATCH_MASK_FULL     = SAILSHMEM_DISPATCH_STRATEGY_MASK_FULL,
};
#endif

template <typename KernelHandleT, typename ConfigT>
inline int set_dispatch_strategy(KernelHandleT kernel_handle, ConfigT* config) {
#ifdef DEEPEP_LEGACY_BACKEND_GIN
    return set_kernel_dispatch_config(kernel_handle, config->dispatch_policy,
                                      config->one_batch_per_ce,
                                      /*d2d_disp_ping_pong_en=*/0,
                                      config->num_blocks);
#else
    return sailshmemx_set_dispatch_strategy_by_handle(kernel_handle, config);
#endif
}

}  // namespace deep_ep::legacy
