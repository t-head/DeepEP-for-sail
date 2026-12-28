#include <hggc.h>
#include <hggc/atomic>
#include <hggc_runtime.h>
#include <pybind11/pytypes.h>
#include <pybind11/stl.h>

#include <deep_ep/common/exception.cuh>

#include "api.cuh"
#include "agrs.cuh"
#include "../../utils/lazy_driver.hpp"
#include "../../utils/hgtx.hpp"

namespace deep_ep::hggc_driver {

namespace {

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

// AGRS slots are disjoint within a session. The preceding session's
// notify/wait and the producer event on comm_stream already guard reuse.
__global__ void agrs_kernel(const __grid_constant__ AGRSBatch batch) {
    constexpr int kPeers = AGRSBatch::kRanks - 1;
    constexpr int64_t kChunk = 64 * 1024;
    const int rank = batch.rank;
    const int lane = threadIdx.x % 32;
    const int warp = (threadIdx.x / 32) * gridDim.x + blockIdx.x;
    const int stride = gridDim.x * (blockDim.x / 32);
    int64_t task = warp;
    for (int i = 0; i < batch.count; ++i) {
        const auto& [src, offset, bytes] = batch.shards[i];
        const int64_t tasks = ((bytes + kChunk - 1) / kChunk) * kPeers;
        for (; task < tasks; task += stride) {
            const int peer = (rank + 1 + task % kPeers) % AGRSBatch::kRanks;
            const int64_t chunk = task / kPeers * kChunk;
            auto* dst = batch.buffers[peer] + offset + chunk;
            const unsigned size = bytes - chunk < kChunk ? bytes - chunk : kChunk;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 170
            // A full warp constructs one descriptor. Never predicate this on lane 0.
            const unsigned pipe = (task / kPeers + peer + blockIdx.x) % 6;
            __ppu_remote_store_bulk_trcp(src + chunk, dst, size, 0, pipe, hggcAtomOp::None, 1, 1, 1, 0);
#else
            for (unsigned j = lane; j < size / sizeof(int4); j += 32)
                reinterpret_cast<int4*>(dst)[j] = reinterpret_cast<const int4*>(src + chunk)[j];
#endif
        }
        task -= tasks;
        auto* self = batch.buffers[rank] + offset;
        if (src != self) {
            for (int64_t j = warp * 32 + lane; j < bytes / 16; j += stride * 32)
                reinterpret_cast<int4*>(self)[j] = reinterpret_cast<const int4*>(src)[j];
        }
    }

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 170
    __ppu_wait_vstcnt(0);
#else
    __threadfence_system();
#endif
    __syncthreads();
    // Drain each CTA before counting it. Only the last CTA publishes and
    // polls, so no resident CTA waits for an unscheduled CTA on this device.
    __shared__ bool last;
    if (threadIdx.x == 0) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 170
        __ppu_threadfence_system_uncache();
#endif
        // Neither CE nor another rank writes our own receive slot.
        hggc::atomic_ref<int, hggc::thread_scope_device> done(batch.signals[rank][rank]);
        last = done.fetch_add(1, hggc::memory_order_acq_rel) == gridDim.x - 1;
        if (last)
            done.store(0, hggc::memory_order_relaxed);
    }
    __syncthreads();
    if (last and threadIdx.x < kPeers) {
        const int peer = (rank + 1 + threadIdx.x) % AGRSBatch::kRanks;
        st_release_sys_u32(batch.signals[peer] + rank, batch.session);
        while (ld_acquire_sys_u32(batch.signals[rank] + peer) < batch.session)
            __nanosleep(20);
    }
}

}  // namespace

void launch_agrs(HGstream stream, const AGRSBatch& batch, int blocks, int threads) {
    agrs_kernel<<<blocks, threads, 0, stream>>>(batch);
    HGGC_RUNTIME_CHECK(hggcGetLastError());
}

static HGstreamBatchMemOpParams create_mem_op(
    void *ptr, const int& value,
    const HGstreamBatchMemOpType& type,
    const HGstreamWaitValue_flags& wait_flag = HG_STREAM_WAIT_VALUE_EQ) {
    HGstreamBatchMemOpParams params;
    if (type == HG_STREAM_MEM_OP_WRITE_VALUE_32) {
        params.operation = HG_STREAM_MEM_OP_WRITE_VALUE_32;
        params.writeValue.address = reinterpret_cast<HGdeviceptr>(ptr);
        params.writeValue.value = value;
        params.writeValue.flags = 0;
    } else {
        params.operation = HG_STREAM_MEM_OP_WAIT_VALUE_32;
        params.waitValue.address = reinterpret_cast<HGdeviceptr>(ptr);
        params.waitValue.value = value;
        params.waitValue.flags = wait_flag;
    }
    return params;
}

void batched_write(HGstream stream, const std::vector<void*>& ptrs, const int& value) {
    std::vector<HGstreamBatchMemOpParams> ops(ptrs.size());
    for (int i = 0; i < ptrs.size(); ++ i)
        ops[i] = create_mem_op(ptrs[i], value, HG_STREAM_MEM_OP_WRITE_VALUE_32);
    HGGC_DRIVER_CHECK(lazy_hgStreamBatchMemOp(stream, ops.size(), ops.data(), 0));
}

void batched_wait(HGstream stream, const std::vector<void*>& ptrs, const int& value) {
    std::vector<HGstreamBatchMemOpParams> ops(ptrs.size());
    for (int i = 0; i < ptrs.size(); ++ i)
        ops[i] = create_mem_op(ptrs[i], value, HG_STREAM_MEM_OP_WAIT_VALUE_32, HG_STREAM_WAIT_VALUE_GEQ);
    HGGC_DRIVER_CHECK(lazy_hgStreamBatchMemOp(stream, ops.size(), ops.data(), 0));
}

void batched_write_and_wait(HGstream stream, const std::vector<void*>& write_ptrs, const std::vector<void*>& wait_ptrs, const int& value) {
    std::vector<HGstreamBatchMemOpParams> ops(write_ptrs.size() + wait_ptrs.size());
    for (int i = 0; i < write_ptrs.size(); ++ i)
       ops[i] = create_mem_op(write_ptrs[i], value, HG_STREAM_MEM_OP_WRITE_VALUE_32);
    for (int i = 0; i < wait_ptrs.size(); ++ i)
       ops[write_ptrs.size() + i] = create_mem_op(wait_ptrs[i], value, HG_STREAM_MEM_OP_WAIT_VALUE_32, HG_STREAM_WAIT_VALUE_GEQ);
    HGGC_DRIVER_CHECK(lazy_hgStreamBatchMemOp(stream, ops.size(), ops.data(), 0));
}

void kernel_notify_and_wait(HGstream stream,
                            const std::vector<void*>& write_ptrs,
                            const std::vector<void*>& wait_ptrs,
                            const int& value,
                            void* scratch_dev) {
    EP_HOST_ASSERT(write_ptrs.size() == wait_ptrs.size());
    const int num_peers = static_cast<int>(write_ptrs.size());
    if (num_peers == 0)
        return;

    int** d_write = static_cast<int**>(scratch_dev);
    int** d_wait  = d_write + num_peers;
    const size_t bytes = num_peers * sizeof(void*);

    HGGC_RUNTIME_CHECK(hggcMemcpyAsync(d_write, write_ptrs.data(), bytes,
                                       hggcMemcpyHostToDevice, stream));
    HGGC_RUNTIME_CHECK(hggcMemcpyAsync(d_wait,  wait_ptrs.data(),  bytes,
                                       hggcMemcpyHostToDevice, stream));

    const int threads = ((num_peers + 31) / 32) * 32;
    const profiler::hgtx_range range([&] {
        return fmt::format("[deepep]n:{} x:{} b:1 nt:{} smem:0",
                           num_peers, value, threads);
    });
    notify_and_wait_kernel<<<1, threads, 0, stream>>>(d_write, d_wait, num_peers, value);
    HGGC_RUNTIME_CHECK(hggcGetLastError());
}

}  // namespace deep_ep::hggc_driver
