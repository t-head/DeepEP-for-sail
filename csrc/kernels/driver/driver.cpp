#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <hggc.h>
#include <hggc_runtime_api.h>

#include <c10/cuda/CUDAGuard.h>

#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/impls/comm/copy_engine.cuh>

#include "../../runtime/jit.hpp"
#include "../../utils/hgtx.hpp"
#include "../../utils/lazy_driver.hpp"
#include "../../utils/system.hpp"
#include "api.hpp"

namespace deep_ep::driver {

CopyEngineGroup::CopyEngineGroup(std::vector<void*> peer_buffers,
                                 std::vector<uint64_t*> write_signals,
                                 std::vector<uint64_t*> wait_signals,
                                 const c10::DeviceIndex device_idx):
    peer_buffers(std::move(peer_buffers)),
    write_signals(std::move(write_signals)),
    wait_signals(std::move(wait_signals)) {
    EP_HOST_ASSERT(this->write_signals.size() == this->peer_buffers.size() and
                   this->wait_signals.size() == this->peer_buffers.size());
    const c10::cuda::CUDAGuard device_guard(device_idx);
    const auto num_streams = std::min(kNumMaxCopyStreams, this->peer_buffers.size());
    if (num_streams <= 1)
        return;

    // Sharing workers relies on the comm stream serializing complete group submissions.
    static std::mutex stream_mutex;
    static std::unordered_map<c10::DeviceIndex, std::vector<at::cuda::CUDAStream>> stream_cache;
    const std::lock_guard lock(stream_mutex);
    auto& cached_streams = stream_cache[device_idx];
    while (cached_streams.size() < kNumMaxCopyStreams - 1)
        cached_streams.push_back(at::cuda::getStreamFromPool(false, device_idx));
    workers.reserve(num_streams - 1);
    for (std::size_t i = 1; i < num_streams; ++ i)
        workers.emplace_back(cached_streams[i - 1]);
}

bool CopyEngineGroup::use_parallel(const int num_buckets, const int64_t num_shard_bytes,
                                   const float nvl_bandwidth, const bool has_local_copies) const {
    if (workers.empty())
        return false;
    // Cost coefficients are calibrated for the M890 CE/ICN fabric.
    constexpr double kSingleStreamBandwidthFraction = 0.52;
    constexpr double kExtraStreamLaunchSeconds = 1.8e-6;
    constexpr double kExtraCopyDescriptorSeconds = 0.16e-6;
    constexpr double kRequiredPredictedGain = 0.02;
    constexpr int64_t kMinSplitChunkBytes = 256 * 1024;
    const double num_peers = peer_buffers.size();
    const auto num_streams = workers.size() + 1;
    const bool splits_copies = num_buckets > 0 and
        (num_shard_bytes / num_buckets) >= static_cast<int64_t>(num_streams) * kMinSplitChunkBytes;
    const double extra_descriptors = splits_copies ? (workers.size() * num_peers * num_buckets) : 0.0;
    const auto serial_seconds = num_peers * num_shard_bytes / (nvl_bandwidth * kSingleStreamBandwidthFraction);
    const auto parallel_seconds = (num_peers + 1) * num_shard_bytes / nvl_bandwidth +
        workers.size() * kExtraStreamLaunchSeconds +
        extra_descriptors * kExtraCopyDescriptorSeconds +
        (has_local_copies ? kExtraStreamLaunchSeconds : 0);
    return parallel_seconds < (1 - kRequiredPredictedGain) * serial_seconds;
}

void CopyEngineGroup::push_parallel(const at::cuda::CUDAStream& stream, const CopyBatch& copies,
                                    const int num_buckets) {
    const auto num_remote_copies = peer_buffers.size() * static_cast<std::size_t>(num_buckets);
    EP_HOST_ASSERT(num_buckets > 0 and not workers.empty());
    EP_HOST_ASSERT(copies.dsts.size() == copies.srcs.size() and copies.srcs.size() == copies.sizes.size());
    EP_HOST_ASSERT(copies.sizes.size() >= num_remote_copies);

    comm_copies.clear();
    for (auto& worker: workers)
        worker.copies.clear();

    // Bound host scratch/submission size, not a hardware descriptor limit.
    constexpr std::size_t kMaxBatchDescriptors = 512;
    constexpr int64_t kMinSplitChunkBytes = 256 * 1024;
    const auto flush_batch = [](const at::cuda::CUDAStream& copy_stream, CopyBatch& batch) {
        copy_engine_push(copy_stream, batch.dsts, batch.srcs, batch.sizes);
        batch.clear();
    };
    const auto num_streams = workers.size() + 1;
    std::size_t num_started = 0;
    try {
        ready.record(stream);
        for (auto& worker: workers) {
            ++ num_started;
            worker.stream.unwrap().wait(ready);
        }

        for (std::size_t copy_idx = 0; copy_idx < num_remote_copies; ++ copy_idx) {
            const auto size = static_cast<int64_t>(copies.sizes[copy_idx]);
            if (size == 0)
                continue;
            const bool split_copy = num_remote_copies < num_streams or
                size >= static_cast<int64_t>(num_streams) * kMinSplitChunkBytes;
            if (split_copy) {
                const auto stride = math::checked_align(size / num_streams + (size % num_streams != 0), 4096);
                for (std::size_t slot = 0; slot < num_streams; ++ slot) {
                    const auto offset = static_cast<int64_t>(slot) * stride;
                    if (offset >= size)
                        break;
                    auto& batch = slot == 0 ? comm_copies : workers[slot - 1].copies;
                    batch.dsts.push_back(math::advance_ptr(copies.dsts[copy_idx], offset));
                    batch.srcs.push_back(math::advance_ptr(copies.srcs[copy_idx], offset));
                    batch.sizes.push_back(std::min(stride, size - offset));
                    if (batch.sizes.size() == kMaxBatchDescriptors)
                        flush_batch(slot == 0 ? stream : workers[slot - 1].stream, batch);
                }
            } else {
                // Distribute whole small/medium copies across streams without fragmenting DMA bursts
                // or multiplying descriptor count (crucial for multi-bucket and 16/64-rank LSA).
                const std::size_t slot = copy_idx % num_streams;
                auto& batch = slot == 0 ? comm_copies : workers[slot - 1].copies;
                batch.dsts.push_back(copies.dsts[copy_idx]);
                batch.srcs.push_back(copies.srcs[copy_idx]);
                batch.sizes.push_back(static_cast<size_t>(size));
                if (batch.sizes.size() == kMaxBatchDescriptors)
                    flush_batch(slot == 0 ? stream : workers[slot - 1].stream, batch);
            }
        }

        flush_batch(stream, comm_copies);
        for (auto& worker: workers) {
            flush_batch(worker.stream, worker.copies);
            worker.done.record(worker.stream);
        }
        // Local destinations may alias remote sources, so join every remote read first.
        for (const auto& worker: workers)
            stream.unwrap().wait(worker.done);
        for (std::size_t copy_idx = num_remote_copies; copy_idx < copies.sizes.size(); ++ copy_idx) {
            comm_copies.dsts.push_back(copies.dsts[copy_idx]);
            comm_copies.srcs.push_back(copies.srcs[copy_idx]);
            comm_copies.sizes.push_back(copies.sizes[copy_idx]);
            if (comm_copies.sizes.size() == kMaxBatchDescriptors)
                flush_batch(stream, comm_copies);
        }
        flush_batch(stream, comm_copies);
    } catch (...) {
        // A failed batch may have queued reads beyond its last completion event.
        for (std::size_t i = 0; i < num_started; ++ i)
            best_effort_cleanup("copy-engine worker drain", [&] { workers[i].stream.synchronize(); });
        throw;
    }
}

uint64_t increase_seq_idx(const HGstream& stream, uint64_t& seq_idx) {
    hggcStreamCaptureStatus status;
    HGGC_RUNTIME_CHECK(hggcStreamIsCapturing(stream, &status));
    EP_HOST_ASSERT(status == hggcStreamCaptureStatusNone and "Sequence indices do not support HGGC graph capture");
    return ++ seq_idx;
}

// Stream batch memory ops (`hgStreamBatchMemOp`) are supported on PPU 1.5+ (arch >= 8.9);
// earlier PPU 1.0/1.1 architectures fall back to the lightweight sync kernel.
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
