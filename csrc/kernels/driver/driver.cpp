#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <hggc.h>
#include <hggc_runtime_api.h>

#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/impls/comm/copy_engine.cuh>

#include "../../runtime/jit.hpp"
#include "../../utils/hgtx.hpp"
#include "../../utils/lazy_driver.hpp"
#include "api.hpp"

namespace deep_ep::driver {

uint64_t increase_seq_idx(const HGstream& stream, uint64_t& seq_idx) {
    hggcStreamCaptureStatus status;
    HGGC_RUNTIME_CHECK(hggcStreamIsCapturing(stream, &status));
    EP_HOST_ASSERT(status == hggcStreamCaptureStatusNone and "Sequence indices do not support HGGC graph capture");
    return ++ seq_idx;
}

static bool supports_batch_mem_ops() {
    const auto [major, minor] = runtime::get()->device.get_arch_pair();
    return major * 10 + minor >= 89;
}

static void kernel_notify_and_wait(HGstream stream, const uint64_t value,
                                   const std::vector<uint64_t*>& writes, const std::size_t write_offset, const int num_writes,
                                   const std::vector<uint64_t*>& waits, const std::size_t wait_offset, const int num_waits) {
    if (num_writes == 0 and num_waits == 0)
        return;
    EP_HOST_ASSERT(num_writes >= 0 and num_writes <= CopyEngineSignalList::kMaxSignals);
    EP_HOST_ASSERT(num_waits >= 0 and num_waits <= CopyEngineSignalList::kMaxSignals);
    CopyEngineSignalList write_list = {}, wait_list = {};
    for (int i = 0; i < num_writes; ++i) {
        EP_HOST_ASSERT(writes[write_offset + i] != nullptr);
        write_list.pointers[i] = writes[write_offset + i];
    }
    for (int i = 0; i < num_waits; ++i) {
        EP_HOST_ASSERT(waits[wait_offset + i] != nullptr);
        wait_list.pointers[i] = waits[wait_offset + i];
    }
    const auto kernel = runtime::get()->compile("copy_engine_notify_and_wait", R"(
#include <deep_ep/impls/comm/copy_engine.cuh>

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&deep_ep::driver::notify_and_wait_kernel);
}
)");
    const int threads = math::align(std::max(num_writes, num_waits), 32);
    const runtime::LaunchOptions options {
        .stream = stream,
        .grid_dim = dim3(1, 1, 1),
        .block_dim = dim3(threads, 1, 1),
    };
    const profiler::hgtx_range range([&] {
        return fmt::format("[deepep]ce_sync nw:{} nr:{} x:{}", num_writes, num_waits, value);
    }, options);
    runtime::get()->launch(kernel, options, write_list, wait_list, num_writes, num_waits, value);
}

static void launch_kernel_mem_ops(HGstream stream, const uint64_t value,
                                  const std::vector<uint64_t*>& writes, const std::vector<uint64_t*>& waits) {
    constexpr auto capacity = CopyEngineSignalList::kMaxSignals;
    if (writes.size() <= capacity and waits.size() <= capacity) {
        kernel_notify_and_wait(stream, value, writes, 0, writes.size(), waits, 0, waits.size());
        return;
    }
    // Large lists are chunked; all write kernels must be enqueued before any wait kernel.
    for (std::size_t offset = 0; offset < writes.size(); offset += capacity) {
        const int count = std::min<std::size_t>(capacity, writes.size() - offset);
        kernel_notify_and_wait(stream, value, writes, offset, count, waits, 0, 0);
    }
    for (std::size_t offset = 0; offset < waits.size(); offset += capacity) {
        const int count = std::min<std::size_t>(capacity, waits.size() - offset);
        kernel_notify_and_wait(stream, value, writes, 0, 0, waits, offset, count);
    }
}

static HGstreamBatchMemOpParams create_mem_op(
    uint64_t* signal,
    const uint64_t& value,
    const HGstreamBatchMemOpType& type,
    const HGstreamWaitValue_flags& wait_flag = HG_STREAM_WAIT_VALUE_EQ) {
    HGstreamBatchMemOpParams params = {};
    if (type == HG_STREAM_MEM_OP_WRITE_VALUE_64) {
        params.operation = HG_STREAM_MEM_OP_WRITE_VALUE_64;
        params.writeValue.address = reinterpret_cast<HGdeviceptr>(signal);
        params.writeValue.value64 = value;
        params.writeValue.flags = 0;
    } else {
        params.operation = HG_STREAM_MEM_OP_WAIT_VALUE_64;
        params.waitValue.address = reinterpret_cast<HGdeviceptr>(signal);
        params.waitValue.value64 = value;
        params.waitValue.flags = wait_flag;
    }
    return params;
}

static void launch_batched_mem_ops(HGstream stream, std::vector<HGstreamBatchMemOpParams>& ops) {
    static constexpr int kNumMaxBatchMemOps = 255;
    for (std::size_t offset = 0; offset < ops.size(); offset += kNumMaxBatchMemOps) {
        const auto num_ops = static_cast<unsigned int>(
            std::min<std::size_t>(kNumMaxBatchMemOps, ops.size() - offset));
        HGGC_DRIVER_CHECK(lazy_hgStreamBatchMemOp(stream, num_ops, ops.data() + offset, 0));
    }
}

void copy_engine_push(const HGstream& stream,
                      const std::vector<void*>& dsts,
                      const std::vector<void*>& srcs,
                      const std::vector<size_t>& sizes) {
    EP_HOST_ASSERT(dsts.size() == srcs.size() and srcs.size() == sizes.size());
    if (dsts.empty())
        return;

    // hggcMemcpyBatchAsync first appears in the 13.x SDK headers (absent in 12.9).
#if HGGCRT_VERSION >= 13000
    hggcMemcpyAttributes attrs = {};
    attrs.srcAccessOrder = hggcMemcpySrcAccessOrderStream;
    attrs.flags = hggcMemcpyFlagPreferOverlapWithCompute;
    size_t attr_idx = 0;
    const auto result = hggcMemcpyBatchAsync(
        dsts.data(), srcs.data(), sizes.data(), dsts.size(),
        &attrs, &attr_idx, 1, stream);
    if (result == hggcSuccess)
        return;
    if (result != hggcErrorNotSupported)
        HGGC_RUNTIME_CHECK(result);
#endif
    // Fallback when the batch API is unavailable: submit in order on the same stream;
    // a host callback is not a valid substitute.
    for (std::size_t i = 0; i < dsts.size(); ++i)
        HGGC_RUNTIME_CHECK(hggcMemcpyAsync(dsts[i], srcs[i], sizes[i], hggcMemcpyDefault, stream));
}

void copy_engine_sync(const HGstream& stream, const uint64_t& seq_idx,
                      const std::vector<uint64_t*>& write_signals,
                      const std::vector<uint64_t*>& wait_signals) {
    if (not supports_batch_mem_ops()) {
        launch_kernel_mem_ops(stream, seq_idx, write_signals, wait_signals);
        return;
    }
    // Write and wait signals
    std::vector<HGstreamBatchMemOpParams> ops(write_signals.size() + wait_signals.size());
    for (int i = 0; i < write_signals.size(); ++ i) {
        ops[i] = create_mem_op(write_signals[i], seq_idx, HG_STREAM_MEM_OP_WRITE_VALUE_64);
    }
    for (int i = 0; i < wait_signals.size(); ++ i) {
        ops[write_signals.size() + i] = create_mem_op(
            wait_signals[i], seq_idx, HG_STREAM_MEM_OP_WAIT_VALUE_64, HG_STREAM_WAIT_VALUE_GEQ);
    }
    launch_batched_mem_ops(stream, ops);
}

void copy_engine_wait(const HGstream& stream, const std::vector<uint64_t*>& signals, const uint64_t& target) {
    if (not supports_batch_mem_ops()) {
        launch_kernel_mem_ops(stream, target, {}, signals);
        return;
    }
    std::vector<HGstreamBatchMemOpParams> ops(signals.size());
    for (int i = 0; i < signals.size(); ++ i)
        ops[i] = create_mem_op(signals[i], target, HG_STREAM_MEM_OP_WAIT_VALUE_64, HG_STREAM_WAIT_VALUE_GEQ);
    launch_batched_mem_ops(stream, ops);
}

}  // namespace deep_ep::driver
