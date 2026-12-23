#include <hggc.h>
#include <hggc_runtime.h>
#include <pybind11/pytypes.h>
#include <pybind11/stl.h>

#include <deep_ep/common/exception.cuh>

#include "../../jit/launch_runtime.hpp"
#include "api.cuh"
#include "../../utils/lazy_driver.hpp"
#include "../../utils/hgtx.hpp"

namespace deep_ep::hggc_driver {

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

    const auto runtime = jit::build_kernel("notify_and_wait", "deep_ep/impls/notify_and_wait.cuh",
                                           "deep_ep::hggc_driver::notify_and_wait_kernel");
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
    jit::launch_simple(runtime->kernel, stream, 1, threads, 0, d_write, d_wait, num_peers, value);
}

}  // namespace deep_ep::hggc_driver
