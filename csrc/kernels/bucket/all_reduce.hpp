#pragma once

#include <algorithm>
#include <cstdint>
#include "../../utils/format.hpp"

#include <ATen/cuda/CUDAContext.h>

#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/layout/bucket/workspace.cuh>

#include "../../runtime/jit.hpp"
#include "../../utils/hgtx.hpp"
#include "../comm/api.hpp"
#include "lsa_plan.hpp"

namespace deep_ep::bucket {

static void launch_all_reduce(
    const comm::Context& context,
    const int& num_buckets, const comm::BucketList& buckets,
    const int& context_idx,
    const int& num_sms,
    const int64_t& num_timeout_cycles, const float& scale,
    const bool& is_multi_context,
    const float& nvl_bandwidth,
    const LsaTopology& lsa_topo,
    LsaRingLayout& last_ring_layout,
    const at::cuda::CUDAStream& stream) {
    // Checks
    EP_HOST_ASSERT(num_buckets > 0 and num_buckets <= comm::kNumMaxBuckets);
    EP_HOST_ASSERT(num_sms > 0 and num_sms <= runtime::get()->device.get_num_sms());

    if (context.num_rdma_ranks > 1 and context.num_nvl_ranks > 1) {
        EP_HOST_ASSERT(num_sms >= 2 and "Hybrid all-reduce requires at least 2 SMs");
        EP_HOST_ASSERT(context.num_rdma_ranks <= 128 and context.num_rdma_ranks * context.num_nvl_ranks <= 1024);

        const int rdma = context.num_rdma_ranks, nvl = context.num_nvl_ranks;
        const int local_warps = 4;
        const int issue_warps = rdma <= 32 ? 2 : 1;
        const int reduce_warps = rdma <= 32 ? 2 : 1;
        const int min_broadcast_warps = std::max(reduce_warps * math::ceil_div(rdma, 32),
                                                 std::min(rdma, 2) * reduce_warps);
        const int broadcast_warps = math::align(issue_warps + reduce_warps + min_broadcast_warps, 4) - issue_warps - reduce_warps;

        // Adapt chunk size to total payload so small/medium messages still fill all ranks and SMs
        // while large messages keep coarse RDMA puts to minimize QP lock contention.
        int64_t total_bytes = 0;
        for (int i = 0; i < num_buckets; ++ i)
            total_bytes += buckets[i].num_bytes;
        const int max_chunk_bytes = (rdma <= 4 ? 256 : 64) * 1024;
        constexpr int kMinChunkBytes = 8 * 1024;
        int num_chunk_bytes = max_chunk_bytes;
        const int64_t target_chunks = static_cast<int64_t>(nvl) * rdma * num_sms * reduce_warps;
        while (num_chunk_bytes > kMinChunkBytes and total_bytes / num_chunk_bytes < target_chunks)
            num_chunk_bytes /= 2;

        const int num_threads = (local_warps * issue_warps + issue_warps + reduce_warps + broadcast_warps) * 32;
        const int max_signal_slots = (layout::AllReduceSignals::kNumTotalSlots - num_sms * reduce_warps * rdma) / (2 * rdma);
        const int num_slots = std::min(layout::ChunkStorage::kNumBytes / num_chunk_bytes / rdma, max_signal_slots);
        EP_HOST_ASSERT(num_slots > 0 and "Hybrid all-reduce signals exceed the workspace");

        // Compile
        const auto kernel = runtime::get()->compile("bucket_all_reduce", fmt::format(R"(
#include <deep_ep/impls/bucket/all_reduce/hybrid.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::bucket::hybrid_all_reduce<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", rdma, nvl, num_sms, local_warps, issue_warps, reduce_warps, broadcast_warps,
            context.num_allocated_qps, num_timeout_cycles, scale != 1.0f, context_idx, num_chunk_bytes));
        // Launch
        const auto options = runtime::LaunchOptions {
            .stream = stream,
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(num_threads, 1, 1),
            .cooperative = true,
        };
        runtime::get()->launch(
            kernel, options,
            context.dev_comm, context.window,
            context.workspace, context.buffer,
            scale, num_buckets, buckets
        );
    } else if (context.num_rdma_ranks == 1) {
        // Pure LSA (ICN) only: choose analytically between fused one-shot Direct (`lsa_all_reduce`,
        // O(1) sync steps, optimal for small/medium payloads) and persistent push-only multi-channel
        // Ring with Direct-to-Output All-Gather (`lsa_ring_all_reduce`, single kernel, zero write incast).
        EP_HOST_ASSERT(context.num_nvl_ranks > 1);

        int64_t total_shard_bytes = 0;
        for (int i = 0; i < num_buckets; ++ i)
            total_shard_bytes += buckets[i].num_bytes / context.num_nvl_ranks;

        const auto plan = plan_lsa_collective(
            context.num_nvl_ranks, num_sms, total_shard_bytes, nvl_bandwidth,
            /*is_all_reduce=*/true, runtime::get()->device.get_l2_cache_bytes(), lsa_topo);

        if (plan.use_ring) {
            launch_lsa_ring_collective</*kIsAllReduce=*/true>(
                context.dev_comm, context.window, context.workspace, context.buffer,
                context.num_nvl_ranks, num_sms, num_timeout_cycles, scale,
                num_buckets, buckets, context_idx, is_multi_context,
                lsa_topo, plan, last_ring_layout, stream);
        } else {
            const auto kernel = runtime::get()->compile("bucket_all_reduce", fmt::format(R"(
#include <deep_ep/impls/bucket/all_reduce/inclink.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::bucket::lsa_all_reduce<{}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", context.num_nvl_ranks, plan.active_sms, LsaCollectivePlan::kNumDirectThreads,
                num_timeout_cycles, scale != 1.0f, context_idx,
                plan.num_blocks_per_step, LsaCollectivePlan::kNumPeersPerBatch));

            const auto options = runtime::LaunchOptions {
                .stream = stream,
                .grid_dim = dim3(plan.active_sms, 1, 1),
                .block_dim = dim3(LsaCollectivePlan::kNumDirectThreads, 1, 1),
                .cooperative = false,
            };
            runtime::get()->launch(
                kernel, options,
                context.dev_comm, context.window,
                context.workspace, context.buffer,
                scale, num_buckets,
                buckets
            );
        }
    } else {
        // RDMA only
        constexpr int kNumIssueWarps = 8;
        constexpr int kNumReduceWarps = 8;
        constexpr int kNumThreads = (kNumIssueWarps + kNumReduceWarps) * 32;

        // Compile
        const auto kernel = runtime::get()->compile("bucket_all_reduce", fmt::format(R"(
#include <deep_ep/impls/bucket/all_reduce/rdma.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::bucket::rdma_all_reduce<{}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", context.num_rdma_ranks, num_sms,
            kNumIssueWarps, kNumReduceWarps,
            context.num_allocated_qps,
            num_timeout_cycles, scale != 1.0f, context_idx));

        // Launch
        const auto options = runtime::LaunchOptions {
            .stream = stream,
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(kNumThreads, 1, 1),
            .cooperative = true,
        };
        runtime::get()->launch(
            kernel, options,
            context.dev_comm, context.window,
            context.workspace, context.buffer,
            scale, num_buckets,
            buckets
        );
    }
}

}  // namespace deep_ep::bucket
