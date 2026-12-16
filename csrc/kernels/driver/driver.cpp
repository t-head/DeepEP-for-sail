#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <hggc.h>
#include <hggc_runtime_api.h>

#include <deep_ep/common/exception.cuh>

#include "../../utils/lazy_driver.hpp"
#include "api.hpp"

namespace deep_ep::driver {

uint64_t increase_seq_idx(const HGstream& stream, uint64_t& seq_idx) {
    hggcStreamCaptureStatus status;
    HGGC_RUNTIME_CHECK(hggcStreamIsCapturing(stream, &status));
    EP_HOST_ASSERT(status == hggcStreamCaptureStatusNone and "Sequence indices do not support HGGC graph capture");
    return ++ seq_idx;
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
    std::vector<HGstreamBatchMemOpParams> ops(signals.size());
    for (int i = 0; i < signals.size(); ++ i)
        ops[i] = create_mem_op(signals[i], target, HG_STREAM_MEM_OP_WAIT_VALUE_64, HG_STREAM_WAIT_VALUE_GEQ);
    launch_batched_mem_ops(stream, ops);
}

}  // namespace deep_ep::driver
