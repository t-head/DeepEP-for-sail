#pragma once

#include <cstdint>
#include <deep_ep/common/ptx.cuh>

namespace deep_ep::driver {

struct CopyEngineSignalList {
    static constexpr int kMaxSignals = 128;
    uint64_t* pointers[kMaxSignals];
};
static_assert(2 * sizeof(CopyEngineSignalList) + sizeof(uint64_t) + 2 * sizeof(int) <= 4096);

#ifdef __HGGCCC__
__global__ void __launch_bounds__(CopyEngineSignalList::kMaxSignals, 1)
notify_and_wait_kernel(const CopyEngineSignalList writes, const CopyEngineSignalList waits,
                      const int num_writes, const int num_waits, const uint64_t value) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < num_writes; i += blockDim.x)
        ptx::st_release_sys(writes.pointers[i], value);

    // Every thread must finish its notifications before any thread starts waiting, otherwise a
    // blocked waiting warp could keep other warps from notifying their peers.
    __syncthreads();
    for (int i = tid; i < num_waits; i += blockDim.x) {
        while (ptx::ld_acquire_sys(waits.pointers[i]) < value)
            __nanosleep(20);
    }
}
#endif

}  // namespace deep_ep::driver
