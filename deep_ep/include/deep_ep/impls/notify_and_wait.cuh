#pragma once

#include <hggc_runtime.h>

namespace deep_ep::hggc_driver {

__device__ __forceinline__ void st_release_sys_u32(int* ptr, int v) {
    asm volatile("ppu.st.release.sys.global.u32 [%0], %1;"
                 :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ int ld_acquire_sys_u32(const int* ptr) {
    int v;
    asm volatile("ppu.ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

// One thread per peer:
//   1) release-store `value` to peer's local recv slot ("I'm done")
//   2) acquire-poll our local recv slot until value >= target ("peer is done")
__global__ __launch_bounds__(1024)
void notify_and_wait_kernel(int* const* __restrict__ write_ptrs,
                            int* const* __restrict__ wait_ptrs,
                            const int num_peers,
                            const int value) {
    const int tid = threadIdx.x;
    if (tid >= num_peers) return;

    st_release_sys_u32(write_ptrs[tid], value);

    while (ld_acquire_sys_u32(wait_ptrs[tid]) < value) {
        __nanosleep(20);
    }
}

}  // namespace deep_ep::hggc_driver
