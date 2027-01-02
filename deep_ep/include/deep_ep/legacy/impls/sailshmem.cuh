#pragma once

#include <deep_ep/legacy/common/configs.cuh>
#include <deep_ep/legacy/common/ibgda_device.cuh>

namespace deep_ep::sailshmem {

// Prepare RQEs for LL WRITE_IMM terminal notifications on remote EIC QPs.
// Dispatch by each QP's final data path; MLX5 requires no receive preparation.
template <int kNumThreads>
__global__ __launch_bounds__(kNumThreads) void init_ibgda_recv_queues() {
#ifdef __HGGC_ARCH__
    if (!nvshmemi_device_state_d.ibgda_is_initialized)
        return;

    const int peer = static_cast<int>(blockIdx.x);
    if (peer == nvshmemi_device_state_d.mype || peer >= nvshmemi_device_state_d.npes)
        return;

    auto* state = legacy::ibgda_get_state();
    const int rcs_per_peer = state->num_rc_per_pe * state->num_devices_initialized;
    const int warp_id = static_cast<int>(threadIdx.x) / WARP_SIZE;
    constexpr int num_warps = kNumThreads / WARP_SIZE;

    for (int qp_id = warp_id; qp_id < rcs_per_peer; qp_id += num_warps) {
        auto* qp = legacy::ibgda_get_rc(peer, qp_id);
        legacy::sailshmemi_ibgda_init_recv_queue(qp);
    }
#endif
}

template <typename T>
__global__ void query_ll_single_device_path(T* output) {
#ifdef __HGGC_ARCH__
    int result = legacy::ibgda_single_device_qp_path(
        nvshmemi_device_state_d.ibgda_is_initialized,
        nvshmemi_device_state_d.mype, nvshmemi_device_state_d.npes);
    *output = result;
#endif
}

template <typename T>
__global__ void check_ll_buffer_keys(const void* ptr, size_t size, T* output) {
#ifdef __HGGC_ARCH__
    // With networking disabled, LL uses only P2P and never looks up RDMA keys.
    *output = !nvshmemi_device_state_d.ibgda_is_initialized ||
        legacy::ibgda_ll_buffer_uses_const_lkeys(reinterpret_cast<uint64_t>(ptr), size);
#endif
}

}  // namespace deep_ep::sailshmem
