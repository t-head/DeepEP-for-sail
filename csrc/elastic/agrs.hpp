#pragma once

#include "agrs_plan.hpp"
#include "../kernels/backend/api.cuh"
#include "../kernels/backend/agrs.cuh"
#include "../utils/event.hpp"

namespace deep_ep::elastic::agrs {

using Shard = hggc_driver::AGRSBatch::Shard;

struct CopyBatch {
    std::vector<void*> dsts, srcs;
    std::vector<size_t> sizes;

    void push(const at::cuda::CUDAStream& stream) {
        if (sizes.empty())
            return;
        hggcMemcpyAttributes attrs = {
            .srcAccessOrder = hggcMemcpySrcAccessOrderStream,
            .flags = hggcMemcpyFlagPreferOverlapWithCompute
        };
#if defined(HGGCRT_VERSION) and HGGCRT_VERSION >= 13000
        HGGC_RUNTIME_CHECK(hggcMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), sizes.size(), attrs, stream));
#else
        HGGC_RUNTIME_CHECK(hggcMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), sizes.size(), attrs, nullptr, stream));
#endif
    }
};

inline void copy_shards(const std::vector<Shard>& shards, const pccl::PCCLSymmetricMemoryContext& context,
                        void* buffer, const at::cuda::CUDAStream& comm,
                        const std::vector<at::cuda::CUDAStream>& workers, int64_t total) {
    const int peers = context.num_ranks - 1;
    const int streams = copy_streams(workers.size() + 1, peers, shards.size(), total);
    CopySchedule schedule{streams};
    std::array<CopyBatch, kMaxStreams> batches;
    const auto capacity = (shards.size() * context.num_ranks + streams - 1) / streams;
    for (int s = 0; s < streams; ++s) {
        batches[s].dsts.reserve(capacity);
        batches[s].srcs.reserve(capacity);
        batches[s].sizes.reserve(capacity);
    }
    // Exact self aliases are skipped. All remaining sources are outside
    // the session, so local repairs can overlap the remote reads.
    for (int i = 0; i <= peers; ++i) {
        const auto peer = (context.rank_idx + i) % context.num_ranks;
        auto* base = static_cast<uint8_t*>(context.get_sym_ptr(buffer, peer));
        for (const auto& [src, offset, bytes] : shards) {
            if (src == base + offset)
                continue;
            schedule.add(bytes, [&](int s, int64_t start, int64_t size) {
                batches[s].dsts.push_back(base + offset + start);
                batches[s].srcs.push_back(src + start);
                batches[s].sizes.push_back(size);
            });
        }
    }
    if (streams == 1) {
        batches[0].push(comm);
        return;
    }
    const auto ready = EventHandle(comm);
    try {
        for (int s = 1; s < streams; ++s) {
            stream_wait(workers[s - 1], ready);
            batches[s].push(workers[s - 1]);
        }
        batches[0].push(comm);
        for (int s = 1; s < streams; ++s)
            stream_wait(comm, workers[s - 1]);
    } catch (...) {
        // A failed submission may still have outstanding reads.
        for (const auto& worker : workers)
            hggcStreamSynchronize(worker);
        hggcStreamSynchronize(comm);
        throw;
    }
}

}  // namespace deep_ep::elastic::agrs
