#pragma once

#include <algorithm>
#include <cstdint>
#include "../../utils/format.hpp"
#include <string>

#include <ATen/cuda/CUDAContext.h>
#include <pccl.h>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/layout/ep/token.cuh>

#include "../../runtime/jit.hpp"
#include "../../utils/hgtx.hpp"

namespace deep_ep::ep {

static layout::TokenLayout get_combine_token_layout(
    const int& hidden, const int& elem_size, const int& num_topk, const bool& has_topk_weights = true) {
    const auto hidden_bytes = math::checked_mul(hidden, elem_size);
    EP_HOST_ASSERT(hidden_bytes <= std::numeric_limits<int>::max());
    return layout::TokenLayout::for_combine(static_cast<int>(hidden_bytes), num_topk, has_topk_weights);
}

static void* launch_combine(void* x,
                            void* topk_weights,
                            int* src_metadata,
                            int* psum_num_recv_tokens_per_scaleup_rank,
                            int* token_metadata_at_forward,
                            int* channel_linked_list,
                            const pcclDevComm_t& pccl_dev_comm, const pcclWindow_t& pccl_window,
                            void* buffer, void* workspace,
                            const int& num_reduced_tokens, const int& num_max_tokens_per_rank,
                            const int& hidden,
                            const int& num_experts, const int& num_topk,
                            const int& num_qps, const int64_t& num_timeout_cycles,
                            const int& num_scaleout_ranks, const int& num_scaleup_ranks,
                            const int& scaleout_rank_idx, const int& scaleup_rank_idx,
                            const bool& is_scaleup_nvlink,
                            const int& num_sms, const int& num_smem_bytes,
                            const int& num_channels,
                            const bool& use_expanded_layout, const bool& allow_multiple_reduction,
                            const at::cuda::CUDAStream& stream) {
    // Maximize shared memory utilization
    const auto token_layout = get_combine_token_layout(hidden, sizeof(ppu_bfloat16), num_topk,
        layout::combine_has_topk_weights(use_expanded_layout, allow_multiple_reduction, topk_weights != nullptr));
    auto num_warps = std::min(num_smem_bytes / token_layout.get_num_bytes<true>(), 32);
    EP_HOST_ASSERT(num_warps > 0 and "Combine token does not fit the shared-memory budget");

    // Decide warps
    int num_scaleup_warps = 0, num_forward_warps = 0;
    if (num_scaleout_ranks > 1) {
        EP_HOST_ASSERT(num_channels % num_sms == 0 and
                       "Invalid number of channels or SMs, you may use a different SM count than dispatch");
        EP_HOST_ASSERT(num_channels / num_sms <= 16);

        num_scaleup_warps = num_forward_warps = num_channels / num_sms;
        num_warps = num_scaleup_warps + num_forward_warps;
        EP_HOST_ASSERT(num_warps * token_layout.get_num_bytes<true>() <= num_smem_bytes and
                       "Invalid combine SM count, please try to match your dispatch config");
    }

    const auto num_threads = num_warps * 32;

    // Compile
    std::string header_name, func_name;
    if (num_scaleout_ranks == 1) {
        header_name = "combine";
        func_name = fmt::format("combine_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>",
                                is_scaleup_nvlink,
                                use_expanded_layout, allow_multiple_reduction, topk_weights != nullptr,
                                num_sms,
                                num_threads / 32,
                                num_scaleup_ranks * num_scaleout_ranks,
                                hidden,
                                num_max_tokens_per_rank,
                                num_experts,
                                num_topk,
                                num_qps, num_timeout_cycles);
    } else {
        header_name = "hybrid_combine";
        func_name = fmt::format("hybrid_combine_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>",
                                use_expanded_layout, allow_multiple_reduction, topk_weights != nullptr,
                                num_sms,
                                num_scaleup_warps, num_forward_warps,
                                num_scaleout_ranks, num_scaleup_ranks,
                                hidden,
                                num_max_tokens_per_rank,
                                num_experts,
                                num_topk,
                                num_qps,
                                num_timeout_cycles);
    }
    const auto kernel = runtime::get()->compile("combine", fmt::format(R"(
#include <deep_ep/impls/ep/{}.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::ep::{});
}}
)", header_name, func_name));

    // Launch
    // Both layouts write hidden directly to their destinations, so no dynamic shared memory is needed
    const auto options = runtime::LaunchOptions {
        .stream = stream.stream(),
        .grid_dim = dim3(num_sms, 1, 1),
        .block_dim = dim3(num_threads, 1, 1),
        .cooperative = true,
    };
    const profiler::hgtx_range range([&] {
        return fmt::format("[deepep]t:{} k:{} e:{} h:{} r:{} w:{} "
                           "so:{} su:{} mt:{} q:{} ch:{} ex:{} "
                           "mr:{} tw:{} nv:{} uw:{} fw:{}",
                           num_reduced_tokens, num_topk, num_experts, hidden,
                           scaleout_rank_idx * num_scaleup_ranks + scaleup_rank_idx, num_scaleout_ranks * num_scaleup_ranks,
                           num_scaleout_ranks, num_scaleup_ranks, num_max_tokens_per_rank, num_qps, num_channels,
                           use_expanded_layout, allow_multiple_reduction, topk_weights != nullptr,
                           is_scaleup_nvlink, num_scaleup_warps, num_forward_warps);
    }, options);
    if (num_scaleout_ranks == 1) {
        runtime::get()->launch(
            kernel, options,
            static_cast<ppu_bfloat16*>(x), static_cast<float*>(topk_weights),
            src_metadata, psum_num_recv_tokens_per_scaleup_rank,
            pccl_dev_comm, pccl_window,
            buffer, workspace,
            scaleup_rank_idx,
            num_reduced_tokens
        );
    } else {
        runtime::get()->launch(
            kernel, options,
            static_cast<ppu_bfloat16*>(x), static_cast<float*>(topk_weights),
            src_metadata,
            psum_num_recv_tokens_per_scaleup_rank,
            token_metadata_at_forward,
            channel_linked_list,
            pccl_dev_comm, pccl_window,
            buffer, workspace,
            scaleout_rank_idx, scaleup_rank_idx,
            num_reduced_tokens
        );
    }

    // Return the buffer to be reduced
    if (num_scaleout_ranks == 1)
        return buffer;

    // For hybrid mode, we have to skip the scale-up buffer
    const bool is_scaleup_buffer_rank_layout =
        allow_multiple_reduction ? (num_scaleup_ranks <= num_topk) : false;
    const auto scaleup_buffer = layout::BufferLayout<false>(
        token_layout,
        is_scaleup_buffer_rank_layout ? num_scaleup_ranks : num_topk,
        static_cast<int64_t>(num_scaleout_ranks) * num_max_tokens_per_rank,
        buffer);
    return scaleup_buffer.get_buffer_end_ptr();
}

static void launch_combine_reduce_epilogue(void* combined_x,
                                           float* combined_topk_weights,
                                           topk_idx_t* combined_topk_idx,
                                           const int& num_combined_tokens, const int& num_max_tokens_per_rank,
                                           const int& hidden,
                                           const int& num_experts, const int& num_topk,
                                           void* reduce_buffer,
                                           void* bias_0, void* bias_1,
                                           const int& num_scaleout_ranks, const int& num_scaleup_ranks,
                                           const int& scaleout_rank_idx, const int& scaleup_rank_idx,
                                           const int& num_sms, const int& num_smem_bytes,
                                           const bool& use_expanded_layout, const bool& allow_multiple_reduction,
                                           const at::cuda::CUDAStream& stream) {
    // Maximize shared memory utilization
    // Too many warps may cause performance degrade, so we limit into 1024
    const auto hidden_bytes = math::checked_mul(hidden, sizeof(ppu_bfloat16));
    EP_HOST_ASSERT(hidden_bytes <= std::numeric_limits<int>::max());
    const auto token_layout = layout::TokenLayout::for_tensor(static_cast<int>(hidden_bytes));
    const auto num_warps = std::min<int>(num_smem_bytes / token_layout.get_num_bytes<false>(), 32);
    EP_HOST_ASSERT(num_warps > 0 and "Combine output does not fit the shared-memory budget");
    const auto num_threads = num_warps * 32;

    // Compile
    const auto kernel = runtime::get()->compile("combine_reduce_epilogue", fmt::format(R"(
#include <deep_ep/impls/ep/combine_reduce_epilogue.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::ep::combine_reduce_epilogue_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", use_expanded_layout, allow_multiple_reduction, combined_topk_weights != nullptr,
        num_sms, num_threads / 32,
        num_scaleout_ranks, num_scaleup_ranks,
        hidden,
        num_max_tokens_per_rank,
        num_experts, num_topk));

    // Launch
    const auto options = runtime::LaunchOptions {
        .stream = stream.stream(),
        .num_smem_bytes = num_smem_bytes,
        .grid_dim = dim3(num_sms, 1, 1),
        .block_dim = dim3(num_threads, 1, 1),
    };
    const profiler::hgtx_range range([&] {
        return fmt::format("[deepep]t:{} k:{} e:{} h:{} r:{} w:{} "
                           "so:{} su:{} mt:{} ex:{} mr:{} "
                           "tw:{} b0:{} b1:{}",
                           num_combined_tokens, num_topk, num_experts, hidden,
                           scaleout_rank_idx * num_scaleup_ranks + scaleup_rank_idx, num_scaleout_ranks * num_scaleup_ranks,
                           num_scaleout_ranks, num_scaleup_ranks, num_max_tokens_per_rank,
                           use_expanded_layout, allow_multiple_reduction, combined_topk_weights != nullptr,
                           bias_0 != nullptr, bias_1 != nullptr);
    }, options);
    runtime::get()->launch(
        kernel, options,
        static_cast<ppu_bfloat16*>(combined_x),
        combined_topk_weights,
        combined_topk_idx,
        reduce_buffer,
        bias_0, bias_1,
        num_combined_tokens,
        scaleout_rank_idx, scaleup_rank_idx
    );
}

}  // namespace deep_ep::ep
