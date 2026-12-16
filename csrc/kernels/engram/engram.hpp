#pragma once

#include <cstddef>
#include <cstdint>
#include "../../utils/format.hpp"
#include <string>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <pccl.h>
#include <pccl_device.h>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/layout/engram/workspace.cuh>

#include "../../runtime/jit.hpp"
#include "../../utils/hgtx.hpp"

namespace deep_ep::engram {

static void launch_engram_fetch(const pcclDevComm_t& pccl_dev_comm, const pcclWindow_t& pccl_window,
                                pcclWindow_t* storage_windows, void* fetched, void* workspace,
                                int* indices,
                                pcclGinRequest_t* last_gin_requests,
                                void* sf_shards, void* fetched_sf,
                                const int64_t& sf_token_stride, const int64_t& sf_hidden_stride,
                                const int64_t& sf_layer_stride,
                                const int& num_sf_shards,
                                const std::vector<int>& num_entries_per_layer,
                                const int& hidden, const int& elem_size, const int& num_sf_packs,
                                const int& num_entries_per_token,
                                const int& num_tokens, const int& num_max_tokens,
                                const int& num_rdma_peers, const int& num_ranks_per_rdma_peer,
                                const int& num_qps, const int& flush_depth,
                                const int64_t& num_timeout_cycles,
                                const bool& use_fast_group_exclusive,
                                const at::cuda::CUDAStream& stream) {
    EP_HOST_ASSERT(num_tokens >= 0);
    if (num_tokens == 0)
        return;
    constexpr int kNumSFWarpsPerSM = 4;
    const auto num_sms = runtime::get()->device.get_num_sms();

    const auto num_sf_warps_per_sm = num_sf_packs > 0 ? kNumSFWarpsPerSM : 0;
    EP_HOST_ASSERT(flush_depth > 0);
    EP_HOST_ASSERT(num_sms > 0 and num_rdma_peers > 0 and num_qps > 0);
    const auto num_peer_contexts = math::checked_mul(num_rdma_peers, num_qps);
    EP_HOST_ASSERT(num_peer_contexts <= layout::EngramWorkspace::kNumMaxPeerContexts);

    const auto num_token_tiles = layout::get_engram_token_tiles(num_tokens);
    const auto issue_warp_config = layout::get_engram_issue_warp_config(
        num_sms, static_cast<int>(num_peer_contexts), num_sf_warps_per_sm,
        num_qps, num_token_tiles, use_fast_group_exclusive);
    const auto num_issue_warps_per_sm = issue_warp_config.num_issue_warps_per_sm;
    const auto num_threads = (num_sf_warps_per_sm + num_issue_warps_per_sm) * 32;
    EP_HOST_ASSERT(num_threads <= runtime::get()->device.get_max_threads_per_block());
    const auto hidden_bytes = math::checked_mul(hidden, elem_size);
    EP_HOST_ASSERT(hidden_bytes <= std::numeric_limits<int>::max());

    std::string num_entries_per_layer_string;
    num_entries_per_layer_string.reserve(num_entries_per_layer.size() * 12);
    for (const auto num_entries : num_entries_per_layer) {
        if (not num_entries_per_layer_string.empty())
            num_entries_per_layer_string += ", ";
        num_entries_per_layer_string += std::to_string(num_entries);
    }
    const bool fast_group_only = use_fast_group_exclusive;
    const auto func_name = fmt::format(
        "engram_fetch_impl<{}, {}, {}, {}, {}, {}, {}, deep_ep::layout::EngramLayout<{}, {}, {}, {}, {}>, {}, {}, {}, {}, {}, {}>",
        num_sms, num_qps, num_sf_warps_per_sm, num_issue_warps_per_sm,
        issue_warp_config.cta_exclusive ? "true" : "false",
        fast_group_only ? "true" : "false",
        layout::get_engram_tokens_per_tile(num_tokens),
        num_rdma_peers * num_ranks_per_rdma_peer, num_sf_shards,
        hidden_bytes, num_entries_per_token,
        num_entries_per_layer_string,
        num_sf_packs, num_max_tokens,
        num_rdma_peers, num_ranks_per_rdma_peer,
        flush_depth, num_timeout_cycles);

    // Compile
    const auto kernel = runtime::get()->compile("engram_fetch", fmt::format(R"(
#include <deep_ep/impls/engram/engram_fetch.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::engram::{});
}}
)", func_name));

    // Launch
    const auto options = runtime::LaunchOptions {
        .stream = stream.stream(),
        .grid_dim = dim3(issue_warp_config.num_blocks, 1, 1),
        .block_dim = dim3(num_threads, 1, 1),
    };
    const profiler::hgtx_range range([&] {
        return fmt::format("[deepep]t:{} h:{} w:{} et:{} q:{}",
                           num_tokens, hidden, num_rdma_peers * num_ranks_per_rdma_peer, num_entries_per_token, num_qps);
    }, options);
    runtime::get()->launch(
        kernel, options,
        pccl_dev_comm, pccl_window,
        storage_windows, fetched, workspace,
        indices,
        last_gin_requests,
        static_cast<sf_pack_t*>(sf_shards), static_cast<sf_pack_t*>(fetched_sf),
        sf_token_stride, sf_hidden_stride, sf_layer_stride,
        num_tokens
    );
}

static void launch_engram_fetch_wait(pcclGinRequest_t* last_gin_requests,
                                     const pcclDevComm_t& pccl_dev_comm, const pcclWindow_t& pccl_window,
                                     const int& num_rdma_peers,
                                     const int& num_active_gin_contexts,
                                     const at::cuda::CUDAStream& stream) {
    EP_HOST_ASSERT(num_rdma_peers > 0 and num_active_gin_contexts >= 0);
    if (num_active_gin_contexts == 0)
        return;
    const auto num_active_peer_contexts = math::checked_mul(num_rdma_peers, num_active_gin_contexts);
    const auto num_wait_threads = layout::get_engram_wait_threads(
        static_cast<int>(num_active_peer_contexts),
        runtime::get()->device.get_max_threads_per_block());

    // Compile
    const auto func_name = fmt::format(
        "engram_fetch_wait_impl<{}, {}>", num_rdma_peers, num_wait_threads);
    const auto kernel = runtime::get()->compile("engram_fetch_wait", fmt::format(R"(
#include <deep_ep/impls/engram/engram_fetch_wait.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::engram::{});
}}
)", func_name));

    // Launch
    const auto options = runtime::LaunchOptions {
        .stream = stream.stream(),
        .grid_dim = dim3(1, 1, 1),
        .block_dim = dim3(num_wait_threads, 1, 1),
    };
    const profiler::hgtx_range range([&] {
        return fmt::format("[deepep]rr:{} q:{}", num_rdma_peers, num_active_gin_contexts);
    }, options);
    runtime::get()->launch(
        kernel, options,
        pccl_dev_comm, pccl_window,
        last_gin_requests,
        num_active_gin_contexts
    );
}

}  // namespace deep_ep::engram
