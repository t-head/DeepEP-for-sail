#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/pytypes.h>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>

#include "../backend/api.cuh"

namespace deep_ep::elastic {

static void submit_copy_engine_batch(void** destinations, void** sources, size_t* sizes,
                                     const size_t count, const hggcStream_t stream) {
    hggcMemcpyAttributes attrs = {
        .srcAccessOrder = hggcMemcpySrcAccessOrderStream,
        .flags = hggcMemcpyFlagPreferOverlapWithCompute
    };
#if defined(HGGCRT_VERSION) and HGGCRT_VERSION >= 13000
    HGGC_RUNTIME_CHECK(hggcMemcpyBatchAsync(
        destinations, sources, sizes, count, attrs, stream));
#else
    HGGC_RUNTIME_CHECK(hggcMemcpyBatchAsync(
        destinations, sources, sizes, count, attrs, nullptr, stream));
#endif
}

// Immutable after dispatch. Source rows are the exclusive prefix of the
// incoming counts, including a sentinel for computing the last peer's count.
// No device storage or pointers into the reusable dispatch workspace.
struct CopyEngineCombinePlan {
    const int rank_idx, num_max_tokens_per_rank, num_topk;
    std::vector<int> source_rows, peer_recv_offsets, recv_offsets;

    CopyEngineCombinePlan(int rank, int ranks, int max_tokens, int topk):
        rank_idx(rank), num_max_tokens_per_rank(max_tokens), num_topk(topk),
        source_rows(ranks + 1), peer_recv_offsets(ranks), recv_offsets(ranks + 1) {}

    int count(int peer) const {
        return source_rows[peer + 1] - source_rows[peer];
    }
};

// Owned by one ElasticBuffer. The fixed stream schedule needs no vendor-private
// channel hints and keeps all completion dependencies on that buffer's comm stream.
class CopyEngineCombineState {
public:
    static constexpr int kNumLanes = 8;
    static constexpr int kNumHalves = 2;
    static constexpr int kNumStreams = kNumLanes * kNumHalves;

    struct Batch {
        std::vector<void*> destinations, sources;
        std::vector<size_t> sizes;
        void clear() { destinations.clear(); sources.clear(); sizes.clear(); }
    };

    const int device;
    const hggcStream_t comm_stream;
    std::array<hggcStream_t, kNumStreams> streams{};
    std::array<hggcEvent_t, kNumStreams> completed{};
    hggcEvent_t ready = nullptr;
    std::array<Batch, kNumStreams> batches;

    explicit CopyEngineCombineState(const at::cuda::CUDAStream& stream):
        device(stream.device_index()), comm_stream(stream) {
        const c10::cuda::CUDAGuard guard(device);
        try {
            HGGC_RUNTIME_CHECK(hggcEventCreateWithFlags(&ready, hggcEventDisableTiming));
            for (int index = 0; index < kNumStreams; ++ index) {
                HGGC_RUNTIME_CHECK(hggcStreamCreateWithFlags(&streams[index], hggcStreamNonBlocking));
                HGGC_RUNTIME_CHECK(hggcEventCreateWithFlags(&completed[index], hggcEventDisableTiming));
            }
        } catch (...) {
            release_noexcept();
            throw;
        }
    }

    // Attempt every stream even if one reports an error. destroy() invokes this
    // before freeing any symmetric memory, including after a partial submission.
    void synchronize() const {
        const c10::cuda::CUDAGuard guard(device);
        auto first_error = hggcSuccess;
        for (const auto stream: streams) {
            if (stream != nullptr) {
                const auto error = hggcStreamSynchronize(stream);
                if (first_error == hggcSuccess) first_error = error;
            }
        }
        HGGC_RUNTIME_CHECK(first_error);
    }

    ~CopyEngineCombineState() noexcept {
        try {
            const c10::cuda::CUDAGuard guard(device);
            try { synchronize(); } catch (...) {}
            release_noexcept();
        } catch (...) {
            // Runtime teardown must not throw from a resource destructor.
        }
    }
    CopyEngineCombineState(const CopyEngineCombineState&) = delete;
    CopyEngineCombineState& operator=(const CopyEngineCombineState&) = delete;

private:
    void release_noexcept() noexcept {
        for (int index = 0; index < kNumStreams; ++ index) {
            if (streams[index]) hggcStreamDestroy(streams[index]);
            if (completed[index]) hggcEventDestroy(completed[index]);
            streams[index] = nullptr;
            completed[index] = nullptr;
        }
        if (ready) hggcEventDestroy(ready);
        ready = nullptr;
    }
};

// The caller validates the collective mode and owns both peer barriers. Source
// rows are packed in absolute peer order; transport scheduling uses relative
// peer order without changing source offsets. Each destination supplies the
// start of this producer's segment in its tightly packed receive layout.
static void launch_copy_engine_combine(
    const void* x, void* buffer, const pccl::PCCLSymmetricMemoryContext& context,
    const CopyEngineCombinePlan& plan, const int hidden,
    const at::cuda::CUDAStream& stream, std::unique_ptr<CopyEngineCombineState>& state,
    const float* topk_weights) {
    static_assert(sizeof(ppu_bfloat16) == 2, "Copy Engine combine requires BF16 rows");
    const auto& source_rows = plan.source_rows;
    const auto& peer_recv_offsets = plan.peer_recv_offsets;
    const int num_topk = plan.num_topk;
    const int local_count = plan.count(context.rank_idx);
    if (source_rows.back() == 0) return;
    const bool has_remote = source_rows.back() != local_count;
    const int64_t row_bytes = static_cast<int64_t>(hidden) * sizeof(ppu_bfloat16);
    // Each original token returns at most one row per selected rank, so the
    // total receive capacity is bounded by min(ranks, top-k), not by ranks.
    const int64_t max_rows = static_cast<int64_t>(std::min(context.num_ranks, num_topk)) * plan.num_max_tokens_per_rank;
    const int64_t payload_bytes = max_rows * row_bytes;
    const auto* source = static_cast<const uint8_t*>(x);
    const int64_t weight_row_bytes = topk_weights != nullptr ? static_cast<int64_t>(num_topk) * sizeof(float) : 0;
    auto* local_receive = static_cast<uint8_t*>(buffer) + static_cast<int64_t>(peer_recv_offsets[context.rank_idx]) * row_bytes;
    auto* local_weights = static_cast<uint8_t*>(buffer) + payload_bytes +
                          static_cast<int64_t>(peer_recv_offsets[context.rank_idx]) * weight_row_bytes;

    const c10::cuda::CUDAGuard guard(stream.device_index());
    if (has_remote and not state)
        state = std::make_unique<CopyEngineCombineState>(stream);
    if (state) {
        EP_HOST_ASSERT(state->device == stream.device_index() and state->comm_stream == static_cast<hggcStream_t>(stream));
        for (auto& batch: state->batches) batch.clear();
    }
    // Construct every remote descriptor before submitting asynchronous work.
    for (int offset = 1; offset < context.num_ranks; ++ offset) {
        const int peer = (context.rank_idx + offset) % context.num_ranks;
        const int count = plan.count(peer);
        if (count == 0) continue;
        const size_t bytes = static_cast<size_t>(count * row_bytes / CopyEngineCombineState::kNumHalves);
        auto* destination = static_cast<uint8_t*>(context.get_sym_ptr(
            static_cast<uint8_t*>(buffer) + static_cast<int64_t>(peer_recv_offsets[peer]) * row_bytes, peer));
        const auto* src = source + source_rows[peer] * row_bytes;
        for (int half = 0; half < CopyEngineCombineState::kNumHalves; ++ half) {
            auto& batch = state->batches[half * CopyEngineCombineState::kNumLanes + offset % CopyEngineCombineState::kNumLanes];
            batch.destinations.push_back(destination + half * bytes);
            batch.sources.push_back(const_cast<uint8_t*>(src + half * bytes));
            batch.sizes.push_back(bytes);
        }
        if (topk_weights != nullptr) {
            auto& batch = state->batches[offset % CopyEngineCombineState::kNumLanes];
            batch.destinations.push_back(context.get_sym_ptr(
                static_cast<uint8_t*>(buffer) + payload_bytes +
                static_cast<int64_t>(peer_recv_offsets[peer]) * weight_row_bytes, peer));
            batch.sources.push_back(const_cast<float*>(topk_weights + static_cast<int64_t>(source_rows[peer]) * num_topk));
            batch.sizes.push_back(count * weight_row_bytes);
        }
    }

    const auto submit_local = [&]() {
        if (local_count > 0) {
            void* destinations[2] = {local_receive, local_weights};
            void* sources[2] = {const_cast<uint8_t*>(source + source_rows[context.rank_idx] * row_bytes), nullptr};
            size_t sizes[2] = {static_cast<size_t>(local_count * row_bytes),
                               static_cast<size_t>(local_count * weight_row_bytes)};
            if (topk_weights != nullptr)
                sources[1] = const_cast<float*>(topk_weights + static_cast<int64_t>(source_rows[context.rank_idx]) * num_topk);
            submit_copy_engine_batch(destinations, sources, sizes, topk_weights != nullptr ? 2 : 1, stream);
        }
    };

    try {
        // The caller has ordered input readiness and the entry barrier on this
        // stream. Remote copies use disjoint segments and need not wait for the
        // self copy; keep both covered by the comm-stream completion below.
        if (has_remote)
            HGGC_RUNTIME_CHECK(hggcEventRecord(state->ready, stream));
        submit_local();
        if (not has_remote) return;
        // Preserve the tested peer-then-half submission order. For larger EP
        // groups, relative offsets 8, 16, ... share lane zero after lanes 1..7.
        for (int step = 1; step <= CopyEngineCombineState::kNumLanes; ++ step) {
            const int lane = step % CopyEngineCombineState::kNumLanes;
            if (state->batches[lane].sizes.empty()) continue;
            for (int half = 0; half < CopyEngineCombineState::kNumHalves; ++ half) {
                const int index = half * CopyEngineCombineState::kNumLanes + step % CopyEngineCombineState::kNumLanes;
                auto& batch = state->batches[index];
                if (batch.sizes.empty()) continue;
                const auto ce_stream = state->streams[index];
                HGGC_RUNTIME_CHECK(hggcStreamWaitEvent(ce_stream, state->ready, 0));
                submit_copy_engine_batch(batch.destinations.data(), batch.sources.data(), batch.sizes.data(), batch.sizes.size(), ce_stream);
                HGGC_RUNTIME_CHECK(hggcEventRecord(state->completed[index], ce_stream));
            }
        }
        for (int index = 0; index < CopyEngineCombineState::kNumStreams; ++ index)
            if (not state->batches[index].sizes.empty())
                HGGC_RUNTIME_CHECK(hggcStreamWaitEvent(stream, state->completed[index], 0));
    } catch (...) {
        // A failed submit may leave a stream absent from the normal join set.
        // Drain it while the caller still owns x and the symmetric window.
        if (state) {
            try { state->synchronize(); } catch (...) {}
        }
        // Include the self copy if a runtime failure occurred before its normal
        // comm-stream completion could be returned to the caller.
        (void) hggcStreamSynchronize(stream);
        throw;
    }
}

}  // namespace deep_ep::elastic
