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
    // Stream ordering guarantees prior Copy Engine DMAs have completed globally before this
    // kernel launches; use L1-bypassing st_relaxed_sys + remote vstcnt wait and ld_volatile
    // to avoid per-thread / per-poll L1/L2 wbinv flushes on PPU.
    for (int i = tid; i < num_writes; i += blockDim.x)
        ptx::st_relaxed_sys(writes.pointers[i], value);
    if (num_writes > 0)
        __ppu_wait_remote_vstcnt(0);

    // Every thread must finish its notifications before any thread starts waiting, otherwise a
    // blocked waiting warp could keep other warps from notifying their peers.
    __syncthreads();
    for (int i = tid; i < num_waits; i += blockDim.x) {
        while (ptx::ld_volatile<uint64_t>(waits.pointers[i]) < value)
            __nanosleep(20);
    }
}
#endif

}  // namespace deep_ep::driver
