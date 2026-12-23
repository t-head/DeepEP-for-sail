#pragma once

// NOTE: This header requires the following to be included beforehand:
//   - configs.cuh (for Layout enum, sailshmem types)
//   - launch.cuh (for HGlaunchConfigAD, getKernelEnvCache, etc.)
//   - ../../jit/compiler.hpp (for jit::compiler)
//   - ../../jit/launch_runtime.hpp (for jit::LaunchRuntime)
// This ordering is enforced in internode_jit_host.cpp to avoid
// Layout enum / sailSHMEM header conflicts with ATen / PyTorch headers.

#include <deep_ep/legacy/common/backend_traits.cuh>
#include "backend.cuh"

namespace deep_ep::legacy::internode {

// ============================================================================
// Legacy Internode Dispatch JIT Runtime
// ============================================================================
class LegacyInternodeDispatchRuntime final : public jit::LaunchRuntime<LegacyInternodeDispatchRuntime> {
public:
    struct Args {
        // Template parameters (compile-time specialization)
        int num_rdma_ranks;
        int num_local_ranks;
        bool low_latency_mode;
        bool is_cached_dispatch;
        uint8_t scale_layout;  // MXFP4_COL_MAJOR_LAYOUT => uint16_t, else float

        // Runtime kernel parameters (matches `dispatch` kernel signature in internode.cu)
        void* recv_x;          // int4*
        void* recv_x_scales;
        int64_t* recv_topk_idx;
        float* recv_topk_weights;
        void* recv_src_meta;   // SourceMeta*
        const void* x;         // const int4*
        const void* x_scales;
        const int64_t* topk_idx;
        const float* topk_weights;
        int* send_rdma_head;
        int* send_nvl_head;
        int* recv_rdma_channel_prefix_matrix;
        int* recv_gbl_channel_prefix_matrix;
        const int* rdma_channel_prefix_matrix;
        const int* recv_rdma_rank_prefix_sum;
        const int* gbl_channel_prefix_matrix;
        const int* recv_gbl_rank_prefix_sum;
        const bool* is_token_in_rank;
        int num_tokens;
        int num_worst_tokens;
        int hidden_int4;
        int num_scales;
        int num_topk;
        int num_experts;
        int scale_token_stride;
        int scale_hidden_stride;
        void* rdma_buffer_ptr;
        int num_max_rdma_chunked_send_tokens;
        int num_max_rdma_chunked_recv_tokens;
        void** buffer_ptrs;
        int num_max_nvl_chunked_send_tokens;
        int num_max_nvl_chunked_recv_tokens;
        int rank;
        int num_ranks;
        uint64_t timeout_cycles;
        int recv_scale_token_stride;
        int recv_scale_hidden_stride;

        // Stream and launch config
        hggcStream_t stream;
        int dispatch_policy;
        int num_sms_for_config;
        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        const char* scale_type = (args.scale_layout == MXFP4_COL_MAJOR_LAYOUT) ? "uint16_t" : "float";
        return fmt::format(R"(
#include <deep_ep/legacy/impls/internode_dispatch.cuh>

using namespace deep_ep::legacy::internode;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&dispatch<{}, {}, {}, {}, 7, {}, {}>);
}}
)",
            kCompiledBackendTypeName,
            args.low_latency_mode ? "true" : "false",
            args.num_rdma_ranks,
            args.is_cached_dispatch ? "true" : "false",
            args.num_local_ranks,
            scale_type);
    }

    static void launch_impl(const jit::KernelHandle& kernel_handle,
                            const jit::LaunchConfigHandle& /*config_unused*/,
                            const Args& args) {
        const auto kernel = jit::get_driver_function(kernel_handle);
        const auto& la = args.launch_args;
        const auto stream = args.stream;

        // Set dispatch strategy via by_handle API
        LegacyDispatchConfig dispatch_config;
        dispatch_config.dispatch_policy = args.dispatch_policy;
        dispatch_config.one_batch_per_ce = 0;
        dispatch_config.num_blocks = args.num_sms_for_config;
        set_dispatch_strategy(kernel, &dispatch_config);

        // Build PPU-specific launch config (HGlaunchConfigAD) — internode dispatch uses
        // plain SETUP_LAUNCH_CONFIG (cooperative + yield only, no sched_preference)
        auto& env_cache = getKernelEnvCache();
        HGlaunchConfigAD config = {
            static_cast<unsigned>(la.grid_dim.first), 1, 1,
            static_cast<unsigned>(la.num_threads), 1, 1,
            0,
            stream,
            nullptr, 0
        };
        HGlaunchAttributeAD attr[2];
        attr[0].id = HGAD_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attr[0].value.cooperative = 1;
        attr[1].id = HGAD_LAUNCH_ATTRIBUTE_YIELD_MULTIPROCESSOR;
        attr[1].value.yieldMultiprocessor = env_cache.disperse ?
                                        HGAD_YIELD_MULTIPROCESSOR_DISPERSE : HGAD_YIELD_MULTIPROCESSOR_NONE;
        config.attrs = attr;
        config.numAttrs = 2;

        // Pack kernel arguments matching internode dispatch kernel signature:
        //   (int4* recv_x, void* recv_x_scales, int64_t* recv_topk_idx, float* recv_topk_weights,
        //    SourceMeta* recv_src_meta,
        //    const int4* x, const void* x_scales, const int64_t* topk_idx, const float* topk_weights,
        //    int* send_rdma_head, int* send_nvl_head,
        //    int* recv_rdma_channel_prefix_matrix, int* recv_gbl_channel_prefix_matrix,
        //    const int* rdma_channel_prefix_matrix, const int* recv_rdma_rank_prefix_sum,
        //    const int* gbl_channel_prefix_matrix, const int* recv_gbl_rank_prefix_sum,
        //    const bool* is_token_in_rank,
        //    int num_tokens, int num_worst_tokens, int hidden_int4, int num_scales, int num_topk, int num_experts,
        //    int scale_token_stride, int scale_hidden_stride,
        //    void* rdma_buffer_ptr, int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens,
        //    void** buffer_ptrs, int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
        //    int rank, int num_ranks, uint64_t timeout_cycles,
        //    int recv_scale_token_stride, int recv_scale_hidden_stride)
        auto comm_handle = active_backend_handle();
        void* comm_handle_ptr = (void*)&comm_handle;
        void* kernel_args[] = {
            (void*)&args.recv_x,
            (void*)&args.recv_x_scales,
            (void*)&args.recv_topk_idx,
            (void*)&args.recv_topk_weights,
            (void*)&args.recv_src_meta,
            (void*)&args.x,
            (void*)&args.x_scales,
            (void*)&args.topk_idx,
            (void*)&args.topk_weights,
            (void*)&args.send_rdma_head,
            (void*)&args.send_nvl_head,
            (void*)&args.recv_rdma_channel_prefix_matrix,
            (void*)&args.recv_gbl_channel_prefix_matrix,
            (void*)&args.rdma_channel_prefix_matrix,
            (void*)&args.recv_rdma_rank_prefix_sum,
            (void*)&args.gbl_channel_prefix_matrix,
            (void*)&args.recv_gbl_rank_prefix_sum,
            (void*)&args.is_token_in_rank,
            (void*)&args.num_tokens,
            (void*)&args.num_worst_tokens,
            (void*)&args.hidden_int4,
            (void*)&args.num_scales,
            (void*)&args.num_topk,
            (void*)&args.num_experts,
            (void*)&args.scale_token_stride,
            (void*)&args.scale_hidden_stride,
            (void*)&args.rdma_buffer_ptr,
            (void*)&args.num_max_rdma_chunked_send_tokens,
            (void*)&args.num_max_rdma_chunked_recv_tokens,
            (void*)&args.buffer_ptrs,
            (void*)&args.num_max_nvl_chunked_send_tokens,
            (void*)&args.num_max_nvl_chunked_recv_tokens,
            (void*)&args.rank,
            (void*)&args.num_ranks,
            (void*)&args.timeout_cycles,
            (void*)&args.recv_scale_token_stride,
            (void*)&args.recv_scale_hidden_stride,
            comm_handle_ptr
        };

        auto launch_ret = hgLaunchKernelExAD(&config, kernel, kernel_args, nullptr);
        if (launch_ret != 0) {
            fprintf(stderr, "[JIT LAUNCH] hgLaunchKernelExAD internode dispatch failed: %d, grid=%d block=%d\n",
                    launch_ret, la.grid_dim.first, la.num_threads);
        }
        HGGC_DRIVER_CHECK(launch_ret);
    }
};

// ============================================================================
// Legacy Internode Combine JIT Runtime
// ============================================================================
class LegacyInternodeCombineRuntime final : public jit::LaunchRuntime<LegacyInternodeCombineRuntime> {
public:
    struct Args {
        // Template parameters (compile-time specialization)
        int num_rdma_ranks;
        int num_local_ranks;
        bool low_latency_mode;
        bool use_aiu;
        // dtype is hard-coded as ppu_bfloat16; combine host function asserts type == HGGC_R_16BF.
        // kNumCombineForwarderWarps is hard-coded as 22 (matches AOT host function).

        // Runtime kernel parameters (matches `combine` kernel signature in internode.cu)
        void* combined_x;            // int4*
        float* combined_topk_weights;
        const bool* is_combined_token_in_rank;
        const void* x;               // const int4*
        const float* topk_weights;
        const void* bias_0;          // const int4*
        const void* bias_1;          // const int4*
        const int* combined_rdma_head;
        const int* combined_nvl_head;
        const void* src_meta;        // const SourceMeta*
        const int* rdma_channel_prefix_matrix;
        const int* rdma_rank_prefix_sum;
        const int* gbl_channel_prefix_matrix;
        const int* gbl_rank_prefix_sum;
        int num_tokens;
        int num_combined_tokens;
        int hidden;
        int num_topk;
        void* rdma_buffer_ptr;
        int num_max_rdma_chunked_send_tokens;
        int num_max_rdma_chunked_recv_tokens;
        void** buffer_ptrs;
        int num_max_nvl_chunked_send_tokens;
        int num_max_nvl_chunked_recv_tokens;
        int rank;
        int num_ranks;
        uint64_t timeout_cycles;

        // Stream and launch config
        hggcStream_t stream;
        int dispatch_policy;
        int num_sms_for_config;
        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/legacy/impls/internode_combine.cuh>

using namespace deep_ep::legacy::internode;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&combine<{}, {}, {}, ppu_bfloat16, 22, {}, {}>);
}}
)",
            kCompiledBackendTypeName,
            args.low_latency_mode ? "true" : "false",
            args.num_rdma_ranks,
            args.num_local_ranks,
            args.use_aiu ? "true" : "false");
    }

    static void launch_impl(const jit::KernelHandle& kernel_handle,
                            const jit::LaunchConfigHandle& /*config_unused*/,
                            const Args& args) {
        const auto kernel = jit::get_driver_function(kernel_handle);
        const auto& la = args.launch_args;
        const auto stream = args.stream;

        // Set dispatch strategy via by_handle API
        LegacyDispatchConfig dispatch_config;
        dispatch_config.dispatch_policy = args.dispatch_policy;
        dispatch_config.one_batch_per_ce = 0;
        dispatch_config.num_blocks = args.num_sms_for_config;
        set_dispatch_strategy(kernel, &dispatch_config);

        auto& env_cache = getKernelEnvCache();
        HGlaunchConfigAD config = {
            static_cast<unsigned>(la.grid_dim.first), 1, 1,
            static_cast<unsigned>(la.num_threads), 1, 1,
            0,
            stream,
            nullptr, 0
        };
        HGlaunchAttributeAD attr[2];
        attr[0].id = HGAD_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attr[0].value.cooperative = 1;
        attr[1].id = HGAD_LAUNCH_ATTRIBUTE_YIELD_MULTIPROCESSOR;
        attr[1].value.yieldMultiprocessor = env_cache.disperse ?
                                        HGAD_YIELD_MULTIPROCESSOR_DISPERSE : HGAD_YIELD_MULTIPROCESSOR_NONE;
        config.attrs = attr;
        config.numAttrs = 2;

        // Pack kernel arguments matching internode combine kernel signature:
        //   (int4* combined_x, float* combined_topk_weights,
        //    const bool* is_combined_token_in_rank,
        //    const int4* x, const float* topk_weights,
        //    const int4* bias_0, const int4* bias_1,
        //    const int* combined_rdma_head, const int* combined_nvl_head,
        //    const SourceMeta* src_meta, const int* rdma_channel_prefix_matrix, const int* rdma_rank_prefix_sum, const int* gbl_channel_prefix_matrix,
        //    const int* gbl_rank_prefix_sum, int num_tokens, int num_combined_tokens, int hidden, int num_topk,
        //    void* rdma_buffer_ptr, int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens,
        //    void** buffer_ptrs, int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
        //    int rank, int num_ranks, uint64_t timeout_cycles)
        auto comm_handle = active_backend_handle();
        void* comm_handle_ptr = (void*)&comm_handle;
        void* kernel_args[] = {
            (void*)&args.combined_x,
            (void*)&args.combined_topk_weights,
            (void*)&args.is_combined_token_in_rank,
            (void*)&args.x,
            (void*)&args.topk_weights,
            (void*)&args.bias_0,
            (void*)&args.bias_1,
            (void*)&args.combined_rdma_head,
            (void*)&args.combined_nvl_head,
            (void*)&args.src_meta,
            (void*)&args.rdma_channel_prefix_matrix,
            (void*)&args.rdma_rank_prefix_sum,
            (void*)&args.gbl_channel_prefix_matrix,
            (void*)&args.gbl_rank_prefix_sum,
            (void*)&args.num_tokens,
            (void*)&args.num_combined_tokens,
            (void*)&args.hidden,
            (void*)&args.num_topk,
            (void*)&args.rdma_buffer_ptr,
            (void*)&args.num_max_rdma_chunked_send_tokens,
            (void*)&args.num_max_rdma_chunked_recv_tokens,
            (void*)&args.buffer_ptrs,
            (void*)&args.num_max_nvl_chunked_send_tokens,
            (void*)&args.num_max_nvl_chunked_recv_tokens,
            (void*)&args.rank,
            (void*)&args.num_ranks,
            (void*)&args.timeout_cycles,
            comm_handle_ptr
        };

        auto launch_ret = hgLaunchKernelExAD(&config, kernel, kernel_args, nullptr);
        if (launch_ret != 0) {
            fprintf(stderr, "[JIT LAUNCH] hgLaunchKernelExAD internode combine failed: %d, grid=%d block=%d\n",
                    launch_ret, la.grid_dim.first, la.num_threads);
        }
        HGGC_DRIVER_CHECK(launch_ret);
    }
};

// ============================================================================
// Legacy Internode Get-Dispatch-Layout JIT Runtime
// Kernel: get_dispatch_layout<256, 32, 16, kNumRanksPerNode>(...)
// Launch: grid = ceil(num_experts/32) + ceil(num_ranks/16), block = 256
// Does NOT use sailSHMEM device APIs -> init_sailshmem=false, skip_rdc=true
// ============================================================================
class LegacyGetDispatchLayoutRuntime final : public jit::LaunchRuntime<LegacyGetDispatchLayoutRuntime> {
public:
    struct Args {
        int num_local_ranks;  // template kNumRanksPerNode

        const int64_t* topk_idx;
        int* num_tokens_per_rank;
        int* num_tokens_per_rdma_rank;
        int* num_tokens_per_expert;
        bool* is_token_in_rank;
        int num_tokens;
        int num_topk;
        int num_ranks;
        int num_experts;

        hggcStream_t stream;
        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/legacy/impls/internode_layout.cuh>

using namespace deep_ep::legacy::internode;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&get_dispatch_layout<256, 32, 16, {}>);
}}
)",
            args.num_local_ranks);
    }

    static void launch_impl(const jit::KernelHandle& kernel_handle,
                            const jit::LaunchConfigHandle& /*config_unused*/,
                            const Args& args) {
        const auto kernel = jit::get_driver_function(kernel_handle);
        const auto& la = args.launch_args;
        HGlaunchAttributeAD attr[2];
        HGlaunchConfigAD config = make_helper_launch_config(attr, la.grid_dim.first, la.num_threads, args.stream);

        void* kernel_args[] = {
            (void*)&args.topk_idx,
            (void*)&args.num_tokens_per_rank,
            (void*)&args.num_tokens_per_rdma_rank,
            (void*)&args.num_tokens_per_expert,
            (void*)&args.is_token_in_rank,
            (void*)&args.num_tokens,
            (void*)&args.num_topk,
            (void*)&args.num_ranks,
            (void*)&args.num_experts
        };
        auto launch_ret = hgLaunchKernelExAD(&config, kernel, kernel_args, nullptr);
        if (launch_ret != 0) {
            fprintf(stderr, "[JIT LAUNCH] hgLaunchKernelExAD internode get_dispatch_layout failed: %d, grid=%d block=%d\n",
                    launch_ret, la.grid_dim.first, la.num_threads);
        }
        HGGC_DRIVER_CHECK(launch_ret);
    }
};

// ============================================================================
// Legacy Internode Notify-Dispatch JIT Runtime
// Kernel: notify_dispatch<kLowLatencyMode, kNumRDMARanks, kNumRanksPerNode>(...)
// Launch: grid = 1 + num_rdma_ranks, block = 512
// Uses sailSHMEM device APIs -> init_sailshmem=true
// ============================================================================
class LegacyInternodeNotifyDispatchRuntime final : public jit::LaunchRuntime<LegacyInternodeNotifyDispatchRuntime> {
public:
    struct Args {
        // Template parameters
        bool low_latency_mode;
        int num_rdma_ranks;
        int num_local_ranks;

        // Runtime kernel parameters
        const int* num_tokens_per_rank;
        int* moe_recv_counter_mapped;
        int num_ranks;
        const int* num_tokens_per_rdma_rank;
        int* moe_recv_rdma_counter_mapped;
        const int* num_tokens_per_expert;
        int* moe_recv_expert_counter_mapped;
        int num_experts;
        const bool* is_token_in_rank;
        int num_tokens;
        int num_worst_tokens;
        int num_channels;
        int expert_alignment;
        int rdma_clean_offset;
        int rdma_num_int_clean;
        int nvl_clean_offset;
        int nvl_num_int_clean;
        int* rdma_channel_prefix_matrix;
        int* recv_rdma_rank_prefix_sum;
        int* gbl_channel_prefix_matrix;
        int* recv_gbl_rank_prefix_sum;
        void* rdma_buffer_ptr;
        void** buffer_ptrs;
        int** barrier_signal_ptrs;
        int rank;
        int32_t rdma_team;  // == sailshmem_team_t (typedef int32_t); use raw type to avoid include-order coupling
        uint64_t timeout_cycles;

        hggcStream_t stream;
        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/legacy/impls/internode_notify.cuh>

using namespace deep_ep::legacy::internode;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&notify_dispatch<{}, {}, {}, {}>);
}}
)",
            kCompiledBackendTypeName,
            args.low_latency_mode ? "true" : "false",
            args.num_rdma_ranks,
            args.num_local_ranks);
    }

    static void launch_impl(const jit::KernelHandle& kernel_handle,
                            const jit::LaunchConfigHandle& /*config_unused*/,
                            const Args& args) {
        const auto kernel = jit::get_driver_function(kernel_handle);
        const auto& la = args.launch_args;
        HGlaunchAttributeAD attr[2];
        HGlaunchConfigAD config = make_helper_launch_config(attr, la.grid_dim.first, la.num_threads, args.stream);

        auto comm_handle = active_backend_handle(args.rdma_team);
        void* comm_handle_ptr = (void*)&comm_handle;
        void* kernel_args[] = {
            (void*)&args.num_tokens_per_rank,
            (void*)&args.moe_recv_counter_mapped,
            (void*)&args.num_ranks,
            (void*)&args.num_tokens_per_rdma_rank,
            (void*)&args.moe_recv_rdma_counter_mapped,
            (void*)&args.num_tokens_per_expert,
            (void*)&args.moe_recv_expert_counter_mapped,
            (void*)&args.num_experts,
            (void*)&args.is_token_in_rank,
            (void*)&args.num_tokens,
            (void*)&args.num_worst_tokens,
            (void*)&args.num_channels,
            (void*)&args.expert_alignment,
            (void*)&args.rdma_clean_offset,
            (void*)&args.rdma_num_int_clean,
            (void*)&args.nvl_clean_offset,
            (void*)&args.nvl_num_int_clean,
            (void*)&args.rdma_channel_prefix_matrix,
            (void*)&args.recv_rdma_rank_prefix_sum,
            (void*)&args.gbl_channel_prefix_matrix,
            (void*)&args.recv_gbl_rank_prefix_sum,
            (void*)&args.rdma_buffer_ptr,
            (void*)&args.buffer_ptrs,
            (void*)&args.barrier_signal_ptrs,
            (void*)&args.rank,
            comm_handle_ptr,
            (void*)&args.timeout_cycles
        };
        auto launch_ret = hgLaunchKernelExAD(&config, kernel, kernel_args, nullptr);
        if (launch_ret != 0) {
            fprintf(stderr, "[JIT LAUNCH] hgLaunchKernelExAD internode notify_dispatch failed: %d, grid=%d block=%d\n",
                    launch_ret, la.grid_dim.first, la.num_threads);
        }
        HGGC_DRIVER_CHECK(launch_ret);
    }
};

// ============================================================================
// Legacy Internode Cached-Notify JIT Runtime
// Kernel: cached_notify<kLowLatencyMode, kNumRanksPerNode>(...)
// Launch: grid = num_channels * 2, block = max(128, 32 * num_channels)
// Uses sailSHMEM device APIs -> init_sailshmem=true
// ============================================================================
class LegacyInternodeCachedNotifyRuntime final : public jit::LaunchRuntime<LegacyInternodeCachedNotifyRuntime> {
public:
    struct Args {
        // Template parameters
        bool low_latency_mode;
        int num_local_ranks;

        // Runtime kernel parameters
        int rdma_clean_offset;
        int rdma_num_int_clean;
        int nvl_clean_offset;
        int nvl_num_int_clean;
        int* combined_rdma_head;
        int num_combined_tokens;
        int num_channels;
        const int* rdma_channel_prefix_matrix;
        const int* rdma_rank_prefix_sum;
        int* combined_nvl_head;
        void* rdma_buffer_ptr;
        void** buffer_ptrs;
        int** barrier_signal_ptrs;
        int rank;
        int num_ranks;
        bool is_cached_dispatch;
        int32_t rdma_team;  // == sailshmem_team_t (typedef int32_t); use raw type to avoid include-order coupling
        uint64_t timeout_cycles;

        hggcStream_t stream;
        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/legacy/impls/internode_notify.cuh>

using namespace deep_ep::legacy::internode;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&cached_notify<{}, {}, {}>);
}}
)",
            kCompiledBackendTypeName,
            args.low_latency_mode ? "true" : "false",
            args.num_local_ranks);
    }

    static void launch_impl(const jit::KernelHandle& kernel_handle,
                            const jit::LaunchConfigHandle& /*config_unused*/,
                            const Args& args) {
        const auto kernel = jit::get_driver_function(kernel_handle);
        const auto& la = args.launch_args;
        HGlaunchAttributeAD attr[2];
        HGlaunchConfigAD config = make_helper_launch_config(attr, la.grid_dim.first, la.num_threads, args.stream);

        auto comm_handle = active_backend_handle(args.rdma_team);
        void* comm_handle_ptr = (void*)&comm_handle;
        void* kernel_args[] = {
            (void*)&args.rdma_clean_offset,
            (void*)&args.rdma_num_int_clean,
            (void*)&args.nvl_clean_offset,
            (void*)&args.nvl_num_int_clean,
            (void*)&args.combined_rdma_head,
            (void*)&args.num_combined_tokens,
            (void*)&args.num_channels,
            (void*)&args.rdma_channel_prefix_matrix,
            (void*)&args.rdma_rank_prefix_sum,
            (void*)&args.combined_nvl_head,
            (void*)&args.rdma_buffer_ptr,
            (void*)&args.buffer_ptrs,
            (void*)&args.barrier_signal_ptrs,
            (void*)&args.rank,
            (void*)&args.num_ranks,
            (void*)&args.is_cached_dispatch,
            comm_handle_ptr,
            (void*)&args.timeout_cycles
        };
        auto launch_ret = hgLaunchKernelExAD(&config, kernel, kernel_args, nullptr);
        if (launch_ret != 0) {
            fprintf(stderr, "[JIT LAUNCH] hgLaunchKernelExAD internode cached_notify failed: %d, grid=%d block=%d\n",
                    launch_ret, la.grid_dim.first, la.num_threads);
        }
        HGGC_DRIVER_CHECK(launch_ret);
    }
};

} // namespace deep_ep::legacy::internode
