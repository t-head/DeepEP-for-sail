#pragma once

// NOTE: This header requires the following to be included beforehand:
//   - configs.cuh (for sailshmem types)
//   - launch.cuh (for HGlaunchConfigAD, getKernelEnvCache, etc.)
//   - ../../jit/compiler.hpp (for jit::compiler)
//   - ../../jit/launch_runtime.hpp (for jit::LaunchRuntime)
// This ordering is enforced in internode_ll_jit_host.cpp to avoid
// Layout enum / sailSHMEM header conflicts with ATen / PyTorch headers.

#include <deep_ep/legacy/common/backend_traits.cuh>
#include "backend.cuh"

namespace deep_ep::legacy::internode_ll {

// ============================================================================
// Legacy Dispatch Low-Latency JIT Runtime
// ============================================================================
class LegacyDispatchLLRuntime final : public jit::LaunchRuntime<LegacyDispatchLLRuntime> {
public:
    struct Args {
        // Template parameters (compile-time specialization)
        bool use_fp8, use_ue8m0, use_int8, use_mxfp4;
        int hidden, quant_size, num_blocks_per_sm;
        bool icn_only, mxfp4_scale_row_major;
        bool dispatch_token_balanced;
        // Runtime-toggleable profiler; baked into the JIT source string so the
        // cache picks distinct hgbins for enabled/disabled builds.
        bool enable_profiler;
        // True only when num_topk exceeds the launch geometry's num_warps, i.e.
        // when one warp really has to serve several top-k slots. Keeping this a
        // template argument means the warp-strided send loop is not codegen'd
        // for the common case; see internode_ll_dispatch.cuh for why a runtime
        // branch is not good enough on PPU.
        bool multi_slot_topk;

        // Runtime kernel parameters
        void* packed_recv_x;
        void* packed_recv_x_scales;
        int64_t* packed_recv_src_info;
        int64_t* packed_recv_layout_range;
        int* packed_recv_count;
        int* cumulative_local_expert_recv_stats;
        int64_t* dispatch_wait_recv_cost_stats;
        void* rdma_recv_x;
        int64_t* rdma_recv_count;
        void* rdma_x;
        const void* x;
        const int64_t* topk_idx;
        int* atomic_counter_per_expert;
        int* atomic_finish_counter_per_expert;
        int64_t* next_clean;
        int num_next_clean_count;
        int num_tokens;
        int num_max_dispatch_tokens_per_rank;
        int num_topk;
        int num_experts;
        int rank;
        int num_ranks;
        int num_warp_groups;
        int num_warps_per_group;
        bool round_scale;
        int phases;
        volatile uintptr_t* profiler_info;

        // Stream to launch on (passed from caller, not getCurrentCUDAStream).
        // why: caller may run dispatch on a side stream (e.g. overlap with attn) or
        // inside CUDA graph capture on a non-current stream; using
        // at::cuda::getCurrentCUDAStream() here silently breaks both cases.
        hggcStream_t stream;

        // Dispatch strategy config
        int dispatch_policy;
        int num_sms_for_config;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/legacy/impls/internode_ll_dispatch.cuh>

using namespace deep_ep::legacy::internode_ll;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&dispatch<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)",
            ll_backend_type_name(),
            args.use_fp8 ? "true" : "false",
            args.use_ue8m0 ? "true" : "false",
            args.use_int8 ? "true" : "false",
            args.use_mxfp4 ? "true" : "false",
            args.hidden, args.quant_size, args.num_blocks_per_sm,
            args.icn_only ? "true" : "false",
            args.mxfp4_scale_row_major ? "true" : "false",
            args.dispatch_token_balanced ? "true" : "false",
            args.multi_slot_topk ? "true" : "false",
            args.enable_profiler ? "true" : "false");
    }

    static void launch_impl(const jit::KernelHandle& kernel_handle,
                            const jit::LaunchConfigHandle& /*config_unused*/,
                            const Args& args) {
        const auto kernel = jit::get_driver_function(kernel_handle);
        const auto& la = args.launch_args;
        const auto stream = args.stream;

        // Set dispatch strategy via by_handle API (works with HGfunction from dynamically loaded modules)
        LegacyDispatchConfig dispatch_config;
        dispatch_config.dispatch_policy = args.dispatch_policy;
        dispatch_config.one_batch_per_ce = 1;
        dispatch_config.num_blocks = args.num_sms_for_config;
        set_dispatch_strategy(kernel, &dispatch_config);

        // Build PPU-specific launch config (HGlaunchConfigAD) with cooperative + yield_multiprocessor
        auto& env_cache = getKernelEnvCache();
        HGlaunchConfigAD config = {
            static_cast<unsigned>(la.grid_dim.first), 1, 1,  // grid dims
            static_cast<unsigned>(la.num_threads), 1, 1,      // block dims
            0,                                                 // shared mem
            stream,                                            // stream
            nullptr, 0                                         // attrs (set below)
        };
        HGlaunchAttributeAD attr[2];
        attr[0].id = HGAD_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attr[0].value.cooperative = 1;
        attr[1].id = HGAD_LAUNCH_ATTRIBUTE_YIELD_MULTIPROCESSOR;
        attr[1].value.yieldMultiprocessor = env_cache.disperse ?
                                        HGAD_YIELD_MULTIPROCESSOR_DISPERSE : HGAD_YIELD_MULTIPROCESSOR_NONE;
        config.attrs = attr;
        config.numAttrs = 2;

        // Pack kernel arguments (each element = pointer to the argument value)
        auto comm_handle = active_backend_handle();
        void* comm_handle_ptr = (void*)&comm_handle;
        void* kernel_args[] = {
            (void*)&args.packed_recv_x,
            (void*)&args.packed_recv_x_scales,
            (void*)&args.packed_recv_src_info,
            (void*)&args.packed_recv_layout_range,
            (void*)&args.packed_recv_count,
            (void*)&args.cumulative_local_expert_recv_stats,
            (void*)&args.dispatch_wait_recv_cost_stats,
            (void*)&args.rdma_recv_x,
            (void*)&args.rdma_recv_count,
            (void*)&args.rdma_x,
            (void*)&args.x,
            (void*)&args.topk_idx,
            (void*)&args.atomic_counter_per_expert,
            (void*)&args.atomic_finish_counter_per_expert,
            (void*)&args.next_clean,
            (void*)&args.num_next_clean_count,
            (void*)&args.num_tokens,
            (void*)&args.num_max_dispatch_tokens_per_rank,
            (void*)&args.num_topk,
            (void*)&args.num_experts,
            (void*)&args.rank,
            (void*)&args.num_ranks,
            (void*)&args.num_warp_groups,
            (void*)&args.num_warps_per_group,
            (void*)&args.round_scale,
            (void*)&args.phases,
            (void*)&args.profiler_info,
            comm_handle_ptr
        };

        auto launch_ret = hgLaunchKernelExAD(&config, kernel, kernel_args, nullptr);
        if (launch_ret != 0) {
            fprintf(stderr, "[JIT LAUNCH] hgLaunchKernelExAD dispatch failed: %d, grid=%d block=%d\n",
                    launch_ret, la.grid_dim.first, la.num_threads);
        }
        HGGC_DRIVER_CHECK(launch_ret);
    }
};

// ============================================================================
// Legacy Combine Low-Latency JIT Runtime
// ============================================================================
class LegacyCombineLLRuntime final : public jit::LaunchRuntime<LegacyCombineLLRuntime> {
public:
    struct Args {
        // Template parameters (compile-time specialization)
        bool use_fp8, use_int8;
        int hidden, quant_size, num_topk, num_blocks_per_sm;
        int num_max_local_experts;
        bool overlap, icn_only;
        bool combine_token_balanced;
        // Runtime-toggleable profiler; baked into the JIT source string so the
        // cache picks distinct hgbins for enabled/disabled builds.
        bool enable_profiler;

        // Runtime kernel parameters
        void* combined_x;
        void* rdma_recv_x;
        int64_t* rdma_recv_flag;
        void* rdma_send_x;
        const void* x;
        const int64_t* topk_idx;
        const float* topk_weights;
        const int64_t* src_info;
        const int64_t* layout_range;
        int* packed_recv_count;
        int* comp_signal;
        int block_m;
        int threshold;
        int64_t* combine_wait_recv_cost_stats;
        int64_t* next_clean;
        int num_next_clean_count;
        int* atomic_clean_flag;
        int* atomic_finish_counter_per_expert;
        int num_combined_tokens;
        int hidden_rt;  // runtime hidden value (same as template kHidden)
        int num_max_dispatch_tokens_per_rank;
        // Runtime num_topk. Same as the template `num_topk` above except for the
        // fallback instantiation, where the template value is the sentinel 0 and
        // the kernel takes the real top-k count from here.
        int num_topk_rt;
        int num_experts;
        int rank;
        int num_ranks;
        int num_warp_groups;
        int num_warps_per_group;
        int group_width;
        int phases;
        bool zero_copy;
        bool round_scale;
        volatile uintptr_t* profiler_info;

        // Stream to launch on (passed from caller, not getCurrentCUDAStream).
        // why: same reason as dispatch — caller may run combine on a side stream
        // (overlap with attention) or inside CUDA graph capture on a non-current
        // stream; using at::cuda::getCurrentCUDAStream() silently breaks both.
        hggcStream_t stream;

        // Dispatch strategy config
        int dispatch_policy;
        int num_sms_for_config;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/legacy/impls/internode_ll_combine.cuh>

using namespace deep_ep::legacy::internode_ll;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&combine<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)",
            ll_backend_type_name(),
            args.use_fp8 ? "true" : "false",
            args.use_int8 ? "true" : "false",
            args.hidden, args.quant_size, args.num_topk, args.num_blocks_per_sm,
            args.num_max_local_experts,
            args.overlap ? "true" : "false",
            args.icn_only ? "true" : "false",
            args.combine_token_balanced ? "true" : "false",
            args.enable_profiler ? "true" : "false");
    }

    static void launch_impl(const jit::KernelHandle& kernel_handle,
                            const jit::LaunchConfigHandle& /*config_unused*/,
                            const Args& args) {
        const auto kernel = jit::get_driver_function(kernel_handle);
        const auto& la = args.launch_args;
        const auto stream = args.stream;

        // Set dispatch strategy via by_handle API (works with HGfunction from dynamically loaded modules)
        LegacyDispatchConfig dispatch_config;
        dispatch_config.dispatch_policy = args.dispatch_policy;
        dispatch_config.one_batch_per_ce = 1;
        dispatch_config.num_blocks = args.num_sms_for_config;
        set_dispatch_strategy(kernel, &dispatch_config);

        // Build PPU-specific launch config (HGlaunchConfigAD) with cooperative + yield_multiprocessor
        auto& env_cache = getKernelEnvCache();
        HGlaunchConfigAD config = {
            static_cast<unsigned>(la.grid_dim.first), 1, 1,  // grid dims
            static_cast<unsigned>(la.num_threads), 1, 1,      // block dims
            0,                                                 // shared mem
            stream,                                            // stream
            nullptr, 0                                         // attrs (set below)
        };
        HGlaunchAttributeAD attr[2];
        attr[0].id = HGAD_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attr[0].value.cooperative = 1;
        attr[1].id = HGAD_LAUNCH_ATTRIBUTE_YIELD_MULTIPROCESSOR;
        attr[1].value.yieldMultiprocessor = env_cache.disperse ?
                                        HGAD_YIELD_MULTIPROCESSOR_DISPERSE : HGAD_YIELD_MULTIPROCESSOR_NONE;
        config.attrs = attr;
        config.numAttrs = 2;

        // Pack kernel arguments (each element = pointer to the argument value)
        auto comm_handle = active_backend_handle();
        void* comm_handle_ptr = (void*)&comm_handle;
        void* kernel_args[] = {
            (void*)&args.combined_x,
            (void*)&args.rdma_recv_x,
            (void*)&args.rdma_recv_flag,
            (void*)&args.rdma_send_x,
            (void*)&args.x,
            (void*)&args.topk_idx,
            (void*)&args.topk_weights,
            (void*)&args.src_info,
            (void*)&args.layout_range,
            (void*)&args.packed_recv_count,
            (void*)&args.comp_signal,
            (void*)&args.block_m,
            (void*)&args.threshold,
            (void*)&args.combine_wait_recv_cost_stats,
            (void*)&args.next_clean,
            (void*)&args.num_next_clean_count,
            (void*)&args.atomic_clean_flag,
            (void*)&args.atomic_finish_counter_per_expert,
            (void*)&args.num_combined_tokens,
            (void*)&args.hidden_rt,
            (void*)&args.num_max_dispatch_tokens_per_rank,
            (void*)&args.num_topk_rt,
            (void*)&args.num_experts,
            (void*)&args.rank,
            (void*)&args.num_ranks,
            (void*)&args.num_warp_groups,
            (void*)&args.num_warps_per_group,
            (void*)&args.group_width,
            (void*)&args.phases,
            (void*)&args.zero_copy,
            (void*)&args.round_scale,
            (void*)&args.profiler_info,
            comm_handle_ptr
        };

        HGGC_DRIVER_CHECK(hgLaunchKernelExAD(&config, kernel, kernel_args, nullptr));
    }
};

// ============================================================================
// Legacy Direct Dispatch Low-Latency JIT Runtime
// ============================================================================
class LegacyDispatchDirectLLRuntime final : public jit::LaunchRuntime<LegacyDispatchDirectLLRuntime> {
public:
    struct Args {
        // Template parameters (compile-time specialization)
        const char* quant_type;
        int hidden;
        bool enable_profiler;

        // Runtime kernel parameters
        void* packed_recv_x;
        void* packed_recv_x_scales;
        int64_t* packed_recv_src_info;
        int64_t* packed_recv_layout_range;
        int* packed_recv_count;
        int* cumulative_local_expert_recv_stats;
        int64_t* dispatch_wait_recv_cost_stats;
        int64_t* rdma_recv_count;
        int* rdma_recv_begin;
        int* rdma_packed_recv_count;
        float* rdma_packed_recv_x_scales;
        void* staging_buffer;
        const void* x;
        const int64_t* topk_idx;
        int* atomic_counter_per_expert;
        int* atomic_finish_counter_per_expert;
        int* begin_cache_per_expert;
        int64_t* next_clean;
        int num_next_clean_count;
        int num_tokens;
        int num_max_dispatch_tokens_per_rank;
        int num_topk;
        int num_experts;
        int rank;
        int num_ranks;
        int num_warp_groups;
        bool round_scale;
        bool all_warps_send;
        int phases;
        uintptr_t* profiler_info;

        hggcStream_t stream;
        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/legacy/impls/internode_ll_direct.cuh>

using namespace deep_ep::legacy::internode_ll;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&dispatch_direct<{}, {}, {}, {}>);
}}
)",
            kCompiledBackendTypeName,
            args.quant_type,
            args.hidden,
            args.enable_profiler ? "true" : "false");
    }

    static void launch_impl(const jit::KernelHandle& kernel_handle,
                            const jit::LaunchConfigHandle& /*config_unused*/,
                            const Args& args) {
        const auto kernel = jit::get_driver_function(kernel_handle);
        const auto& la = args.launch_args;
        const auto stream = args.stream;

        LegacyDispatchConfig dispatch_config{};
        dispatch_config.dispatch_policy = LEGACY_DISPATCH_MASK_ADAPTIVE;
        dispatch_config.one_batch_per_ce = 1;
        dispatch_config.num_blocks = la.grid_dim.first;
        EP_HOST_ASSERT(set_dispatch_strategy(kernel, &dispatch_config) == 0);

        auto& env_cache = getKernelEnvCache();
        HGlaunchConfigAD config = {
            static_cast<unsigned>(la.grid_dim.first), 1, 1,  // grid dims
            static_cast<unsigned>(la.num_threads), 1, 1,      // block dims
            0,                                                 // shared mem
            stream,                                            // stream
            nullptr, 0                                         // attrs (set below)
        };
        HGlaunchAttributeAD attr[2];
        attr[0].id = HGAD_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attr[0].value.cooperative = 1;
        attr[1].id = HGAD_LAUNCH_ATTRIBUTE_YIELD_MULTIPROCESSOR;
        attr[1].value.yieldMultiprocessor = env_cache.disperse ?
                                        HGAD_YIELD_MULTIPROCESSOR_DISPERSE : HGAD_YIELD_MULTIPROCESSOR_NONE;
        config.attrs = attr;
        config.numAttrs = 2;

        auto comm_handle = active_backend_handle();
        void* comm_handle_ptr = (void*)&comm_handle;
        void* kernel_args[] = {
            (void*)&args.packed_recv_x,
            (void*)&args.packed_recv_x_scales,
            (void*)&args.packed_recv_src_info,
            (void*)&args.packed_recv_layout_range,
            (void*)&args.packed_recv_count,
            (void*)&args.cumulative_local_expert_recv_stats,
            (void*)&args.dispatch_wait_recv_cost_stats,
            (void*)&args.rdma_recv_count,
            (void*)&args.rdma_recv_begin,
            (void*)&args.rdma_packed_recv_count,
            (void*)&args.rdma_packed_recv_x_scales,
            (void*)&args.staging_buffer,
            (void*)&args.x,
            (void*)&args.topk_idx,
            (void*)&args.atomic_counter_per_expert,
            (void*)&args.atomic_finish_counter_per_expert,
            (void*)&args.begin_cache_per_expert,
            (void*)&args.next_clean,
            (void*)&args.num_next_clean_count,
            (void*)&args.num_tokens,
            (void*)&args.num_max_dispatch_tokens_per_rank,
            (void*)&args.num_topk,
            (void*)&args.num_experts,
            (void*)&args.rank,
            (void*)&args.num_ranks,
            (void*)&args.num_warp_groups,
            (void*)&args.round_scale,
            (void*)&args.all_warps_send,
            (void*)&args.phases,
            (void*)&args.profiler_info,
            comm_handle_ptr
        };

        auto launch_ret = hgLaunchKernelExAD(&config, kernel, kernel_args, nullptr);
        if (launch_ret != 0) {
            fprintf(stderr, "[JIT LAUNCH] hgLaunchKernelExAD dispatch_direct failed: %d, grid=%d block=%d\n",
                    launch_ret, la.grid_dim.first, la.num_threads);
        }
        HGGC_DRIVER_CHECK(launch_ret);
    }
};

} // namespace deep_ep::legacy::internode_ll
