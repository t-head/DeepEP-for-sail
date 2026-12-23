#pragma once

// NOTE: This header requires the following to be included beforehand:
//   - configs.cuh (for Layout enum, sailshmem types)
//   - launch.cuh (for HGlaunchConfigAD, getKernelEnvCache, etc.)
//   - ../../jit/compiler.hpp (for jit::compiler)
//   - ../../jit/launch_runtime.hpp (for jit::LaunchRuntime)
// This ordering is enforced in intranode_jit_host.cpp to avoid
// Layout enum / sailSHMEM header conflicts with ATen / PyTorch headers.

#include "backend.cuh"

namespace deep_ep::legacy::intranode {

// ============================================================================
// Legacy Intranode Dispatch JIT Runtime
// ============================================================================
class LegacyIntranodeDispatchRuntime final : public jit::LaunchRuntime<LegacyIntranodeDispatchRuntime> {
public:
    struct Args {
        // Template parameters (compile-time specialization)
        int num_ranks;
        uint8_t scale_layout;  // 0 = float (default), MXFP4_COL_MAJOR_LAYOUT = uint16_t

        // Runtime kernel parameters
        void* recv_x;
        void* recv_x_scales;
        int* recv_src_idx;
        int64_t* recv_topk_idx;
        float* recv_topk_weights;
        int* recv_channel_offset;
        int* send_head;
        const void* x;
        const void* x_scales;
        const int64_t* topk_idx;
        const float* topk_weights;
        const bool* is_token_in_rank;
        const int* channel_prefix_matrix;
        int num_tokens;
        int num_worst_tokens;
        int hidden_int4;
        int num_topk;
        int num_experts;
        int num_scales;
        int scale_token_stride;
        int scale_hidden_stride;
        void** buffer_ptrs;
        int rank;
        int num_sms;
        int num_max_send_tokens;
        int num_recv_buffer_tokens;
        uint64_t timeout_cycles;
        int recv_scale_token_stride;
        int recv_scale_hidden_stride;

        // Stream to launch on (passed from caller, not getCurrentCUDAStream)
        hggcStream_t stream;

        // Dispatch strategy config
        int dispatch_policy;
        int num_sms_for_config;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        const char* scale_type = (args.scale_layout == MXFP4_COL_MAJOR_LAYOUT) ? "uint16_t" : "float";
        // Must match the launch block dim chosen in intranode_jit_host.cpp (both from num_ranks):
        // >=16 ranks -> 1024 threads (32 warps) to keep ranks_per_warp<=2 at 64 ranks.
        const int num_threads = (args.num_ranks >= 16) ? 1024 : 512;
        // kBatchScales: -1 = generic metadata; 0/1 specializes paired dispatch
        // without top-k metadata and with zero or one scale per token.
        const int batch_scales = (args.num_ranks >= 2 and args.num_topk == 0 and args.num_scales <= 1)
                               ? args.num_scales : -1;
        // `kHiddenInt4` takes the actual row width so that row-width arithmetic folds at compile
        // time; only AOT keeps the default zero, i.e. the runtime row width.
        return fmt::format(R"(
#include <deep_ep/legacy/impls/intranode_dispatch.cuh>

using namespace deep_ep::legacy::intranode;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&dispatch<{}, {}, {}, {}, {}>);
}}
)",
            args.num_ranks, num_threads, scale_type, batch_scales, args.hidden_int4);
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

        // Build PPU-specific launch config (HGlaunchConfigAD) with cooperative + yield + sched_preference
        auto& env_cache = getKernelEnvCache();
        HGlaunchConfigAD config = {
            static_cast<unsigned>(la.grid_dim.first), 1, 1,  // grid dims
            static_cast<unsigned>(la.num_threads), 1, 1,      // block dims
            0,                                                 // shared mem
            stream,                                            // stream
            nullptr, 0                                         // attrs (set below)
        };
        HGlaunchAttributeAD attr[3];
        attr[0].id = HGAD_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attr[0].value.cooperative = 1;
        attr[1].id = HGAD_LAUNCH_ATTRIBUTE_YIELD_MULTIPROCESSOR;
        attr[1].value.yieldMultiprocessor = env_cache.disperse ?
                                        HGAD_YIELD_MULTIPROCESSOR_DISPERSE : HGAD_YIELD_MULTIPROCESSOR_NONE;
        attr[2].id = HGAD_LAUNCH_ATTRIBUTE_SCHED_PREFERENCE;
        attr[2].value.schedPreference.blocksPerMultiprocessor = 1;
        attr[2].value.schedPreference.gridStepX = 1;
        attr[2].value.schedPreference.gridStepY = 1;
        attr[2].value.schedPreference.flags = env_cache.disable_sub_dispatch ?
                                        HGAD_SCHED_PREFER_NONE : HGAD_SCHED_PREFER_SYMM;
        config.attrs = attr;
        config.numAttrs = 3;

        // Pack kernel arguments matching dispatch<kNumRanks, kNumThreads, kScaleType> signature
        // Kernel signature: (int4* recv_x, void* recv_x_scales, int* recv_src_idx,
        //   int64_t* recv_topk_idx, float* recv_topk_weights, int* recv_channel_offset,
        //   int* send_head, const int4* x, const void* x_scales, const int64_t* topk_idx,
        //   const float* topk_weights, const bool* is_token_in_rank, const int* channel_prefix_matrix,
        //   int num_tokens, int num_worst_tokens, int hidden_int4, int num_topk, int num_experts,
        //   int num_scales, int scale_token_stride, int scale_hidden_stride,
        //   void** buffer_ptrs, int rank,
        //   int num_max_send_tokens, int num_recv_buffer_tokens, int num_sms, uint64_t timeout_cycles,
        //   int recv_scale_token_stride, int recv_scale_hidden_stride)
        void* kernel_args[] = {
            (void*)&args.recv_x,
            (void*)&args.recv_x_scales,
            (void*)&args.recv_src_idx,
            (void*)&args.recv_topk_idx,
            (void*)&args.recv_topk_weights,
            (void*)&args.recv_channel_offset,
            (void*)&args.send_head,
            (void*)&args.x,
            (void*)&args.x_scales,
            (void*)&args.topk_idx,
            (void*)&args.topk_weights,
            (void*)&args.is_token_in_rank,
            (void*)&args.channel_prefix_matrix,
            (void*)&args.num_tokens,
            (void*)&args.num_worst_tokens,
            (void*)&args.hidden_int4,
            (void*)&args.num_topk,
            (void*)&args.num_experts,
            (void*)&args.num_scales,
            (void*)&args.scale_token_stride,
            (void*)&args.scale_hidden_stride,
            (void*)&args.buffer_ptrs,
            (void*)&args.rank,
            (void*)&args.num_max_send_tokens,
            (void*)&args.num_recv_buffer_tokens,
            (void*)&args.num_sms,
            (void*)&args.timeout_cycles,
            (void*)&args.recv_scale_token_stride,
            (void*)&args.recv_scale_hidden_stride
        };

        auto launch_ret = hgLaunchKernelExAD(&config, kernel, kernel_args, nullptr);
        if (launch_ret != 0) {
            fprintf(stderr, "[JIT LAUNCH] hgLaunchKernelExAD intranode dispatch failed: %d, grid=%d block=%d\n",
                    launch_ret, la.grid_dim.first, la.num_threads);
        }
        HGGC_DRIVER_CHECK(launch_ret);
    }
};

// ============================================================================
// Legacy Intranode Combine JIT Runtime
// ============================================================================
class LegacyIntranodeCombineRuntime final : public jit::LaunchRuntime<LegacyIntranodeCombineRuntime> {
public:
    struct Args {
        // Template parameters (compile-time specialization)
        int num_ranks;
        bool has_bias;

        // Runtime kernel parameters
        void* recv_x;
        float* recv_topk_weights;
        const void* x;
        const float* topk_weights;
        const void* bias_0;
        const void* bias_1;
        const int* src_idx;
        const int* rank_prefix_matrix;
        const int* channel_prefix_matrix;
        int* send_head;
        int num_tokens;
        int num_recv_tokens;
        int hidden;
        int num_topk;
        void** buffer_ptrs;
        int rank;
        int num_sms;
        int num_max_send_tokens;
        int num_recv_buffer_tokens;
        uint64_t timeout_cycles;

        // Stream to launch on (passed from caller, not getCurrentCUDAStream)
        hggcStream_t stream;

        // Dispatch strategy config
        int dispatch_policy;
        int num_sms_for_config;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/legacy/impls/intranode_combine.cuh>

using namespace deep_ep::legacy::intranode;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&combine<ppu_bfloat16, {}, 1024, {}>);
}}
)",
            args.num_ranks,
            args.has_bias ? "true" : "false");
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

        // Build PPU-specific launch config (HGlaunchConfigAD) with cooperative + yield + sched_preference
        auto& env_cache = getKernelEnvCache();
        HGlaunchConfigAD config = {
            static_cast<unsigned>(la.grid_dim.first), 1, 1,  // grid dims
            static_cast<unsigned>(la.num_threads), 1, 1,      // block dims
            0,                                                 // shared mem
            stream,                                            // stream
            nullptr, 0                                         // attrs (set below)
        };
        HGlaunchAttributeAD attr[3];
        attr[0].id = HGAD_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attr[0].value.cooperative = 1;
        attr[1].id = HGAD_LAUNCH_ATTRIBUTE_YIELD_MULTIPROCESSOR;
        attr[1].value.yieldMultiprocessor = env_cache.disperse ?
                                        HGAD_YIELD_MULTIPROCESSOR_DISPERSE : HGAD_YIELD_MULTIPROCESSOR_NONE;
        attr[2].id = HGAD_LAUNCH_ATTRIBUTE_SCHED_PREFERENCE;
        attr[2].value.schedPreference.blocksPerMultiprocessor = 1;
        attr[2].value.schedPreference.gridStepX = 1;
        attr[2].value.schedPreference.gridStepY = 1;
        attr[2].value.schedPreference.flags = env_cache.disable_sub_dispatch ?
                                        HGAD_SCHED_PREFER_NONE : HGAD_SCHED_PREFER_SYMM;
        config.attrs = attr;
        config.numAttrs = 3;

        // Pack kernel arguments matching combine<dtype_t, kNumRanks, kNumThreads, kHasBias> signature
        // Kernel signature: (dtype_t* recv_x, float* recv_topk_weights,
        //   const dtype_t* x, const float* topk_weights,
        //   const dtype_t* bias_0, const dtype_t* bias_1,
        //   const int* src_idx, const int* rank_prefix_matrix, const int* channel_prefix_matrix,
        //   int* send_head, int num_tokens, int num_recv_tokens, int hidden, int num_topk,
        //   void** buffer_ptrs, int rank,
        //   int num_max_send_tokens, int num_recv_buffer_tokens, int num_sms, uint64_t timeout_cycles)
        void* kernel_args[] = {
            (void*)&args.recv_x,
            (void*)&args.recv_topk_weights,
            (void*)&args.x,
            (void*)&args.topk_weights,
            (void*)&args.bias_0,
            (void*)&args.bias_1,
            (void*)&args.src_idx,
            (void*)&args.rank_prefix_matrix,
            (void*)&args.channel_prefix_matrix,
            (void*)&args.send_head,
            (void*)&args.num_tokens,
            (void*)&args.num_recv_tokens,
            (void*)&args.hidden,
            (void*)&args.num_topk,
            (void*)&args.buffer_ptrs,
            (void*)&args.rank,
            (void*)&args.num_max_send_tokens,
            (void*)&args.num_recv_buffer_tokens,
            (void*)&args.num_sms,
            (void*)&args.timeout_cycles
        };

        auto launch_ret = hgLaunchKernelExAD(&config, kernel, kernel_args, nullptr);
        if (launch_ret != 0) {
            fprintf(stderr, "[JIT LAUNCH] hgLaunchKernelExAD intranode combine failed: %d, grid=%d block=%d\n",
                    launch_ret, la.grid_dim.first, la.num_threads);
        }
        HGGC_DRIVER_CHECK(launch_ret);
    }
};

// ============================================================================
// Legacy Intranode Barrier JIT Runtime
// Kernel: barrier<kNumRanks>(int** barrier_signal_ptrs, int rank, uint64_t timeout_cycles)
// Launch: grid=1, block=32
// ============================================================================
class LegacyBarrierRuntime final : public jit::LaunchRuntime<LegacyBarrierRuntime> {
public:
    struct Args {
        int num_ranks;

        int** barrier_signal_ptrs;
        int rank;
        uint64_t timeout_cycles;

        hggcStream_t stream;
        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/legacy/impls/intranode_barrier.cuh>

using namespace deep_ep::legacy::intranode;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&barrier<{}>);
}}
)",
            args.num_ranks);
    }

    static void launch_impl(const jit::KernelHandle& kernel_handle,
                            const jit::LaunchConfigHandle& /*config_unused*/,
                            const Args& args) {
        const auto kernel = jit::get_driver_function(kernel_handle);
        const auto& la = args.launch_args;
        HGlaunchAttributeAD attr[2];
        HGlaunchConfigAD config = make_helper_launch_config(attr, la.grid_dim.first, la.num_threads, args.stream);

        void* kernel_args[] = {
            (void*)&args.barrier_signal_ptrs,
            (void*)&args.rank,
            (void*)&args.timeout_cycles
        };
        auto launch_ret = hgLaunchKernelExAD(&config, kernel, kernel_args, nullptr);
        if (launch_ret != 0) {
            fprintf(stderr, "[JIT LAUNCH] hgLaunchKernelExAD intranode barrier failed: %d, grid=%d block=%d\n",
                    launch_ret, la.grid_dim.first, la.num_threads);
        }
        HGGC_DRIVER_CHECK(launch_ret);
    }
};

// ============================================================================
// Legacy Intranode Notify-Dispatch JIT Runtime
// Kernel: notify_dispatch<kNumRanks>(num_tokens_per_rank, moe_recv_counter_mapped,
//   num_tokens_per_expert, moe_recv_expert_counter_mapped, num_experts,
//   num_tokens, num_channels, is_token_in_rank, channel_prefix_matrix,
//   rank_prefix_matrix_copy, num_memset_int, expert_alignment,
//   buffer_ptrs, barrier_signal_ptrs, rank, timeout_cycles)
// Launch: grid=1+num_ranks, block=128
// ============================================================================
class LegacyNotifyDispatchRuntime final : public jit::LaunchRuntime<LegacyNotifyDispatchRuntime> {
public:
    struct Args {
        int num_ranks;

        const int* num_tokens_per_rank;
        int* moe_recv_counter_mapped;
        const int* num_tokens_per_expert;
        int* moe_recv_expert_counter_mapped;
        int num_experts;
        int num_tokens;
        int num_channels;
        const bool* is_token_in_rank;
        int* channel_prefix_matrix;
        int* rank_prefix_matrix_copy;
        int num_memset_int;
        int expert_alignment;
        void** buffer_ptrs;
        int** barrier_signal_ptrs;
        int rank;
        uint64_t timeout_cycles;

        hggcStream_t stream;
        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/legacy/impls/intranode_notify.cuh>

using namespace deep_ep::legacy::intranode;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&notify_dispatch<{}>);
}}
)",
            args.num_ranks);
    }

    static void launch_impl(const jit::KernelHandle& kernel_handle,
                            const jit::LaunchConfigHandle& /*config_unused*/,
                            const Args& args) {
        const auto kernel = jit::get_driver_function(kernel_handle);
        const auto& la = args.launch_args;
        HGlaunchAttributeAD attr[2];
        HGlaunchConfigAD config = make_helper_launch_config(attr, la.grid_dim.first, la.num_threads, args.stream);

        void* kernel_args[] = {
            (void*)&args.num_tokens_per_rank,
            (void*)&args.moe_recv_counter_mapped,
            (void*)&args.num_tokens_per_expert,
            (void*)&args.moe_recv_expert_counter_mapped,
            (void*)&args.num_experts,
            (void*)&args.num_tokens,
            (void*)&args.num_channels,
            (void*)&args.is_token_in_rank,
            (void*)&args.channel_prefix_matrix,
            (void*)&args.rank_prefix_matrix_copy,
            (void*)&args.num_memset_int,
            (void*)&args.expert_alignment,
            (void*)&args.buffer_ptrs,
            (void*)&args.barrier_signal_ptrs,
            (void*)&args.rank,
            (void*)&args.timeout_cycles
        };
        auto launch_ret = hgLaunchKernelExAD(&config, kernel, kernel_args, nullptr);
        if (launch_ret != 0) {
            fprintf(stderr, "[JIT LAUNCH] hgLaunchKernelExAD intranode notify_dispatch failed: %d, grid=%d block=%d\n",
                    launch_ret, la.grid_dim.first, la.num_threads);
        }
        HGGC_DRIVER_CHECK(launch_ret);
    }
};

// ============================================================================
// Legacy Intranode Cached-Notify-Dispatch JIT Runtime
// Kernel: cached_notify_dispatch<kNumRanks>(rank_prefix_matrix, num_memset_int,
//   buffer_ptrs, barrier_signal_ptrs, rank, timeout_cycles)
// Launch: grid=1, block=128
// ============================================================================
class LegacyCachedNotifyDispatchRuntime final : public jit::LaunchRuntime<LegacyCachedNotifyDispatchRuntime> {
public:
    struct Args {
        int num_ranks;

        const int* rank_prefix_matrix;
        int num_memset_int;
        void** buffer_ptrs;
        int** barrier_signal_ptrs;
        int rank;
        uint64_t timeout_cycles;

        hggcStream_t stream;
        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/legacy/impls/intranode_notify.cuh>

using namespace deep_ep::legacy::intranode;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&cached_notify_dispatch<{}>);
}}
)",
            args.num_ranks);
    }

    static void launch_impl(const jit::KernelHandle& kernel_handle,
                            const jit::LaunchConfigHandle& /*config_unused*/,
                            const Args& args) {
        const auto kernel = jit::get_driver_function(kernel_handle);
        const auto& la = args.launch_args;
        HGlaunchAttributeAD attr[2];
        HGlaunchConfigAD config = make_helper_launch_config(attr, la.grid_dim.first, la.num_threads, args.stream);

        void* kernel_args[] = {
            (void*)&args.rank_prefix_matrix,
            (void*)&args.num_memset_int,
            (void*)&args.buffer_ptrs,
            (void*)&args.barrier_signal_ptrs,
            (void*)&args.rank,
            (void*)&args.timeout_cycles
        };
        auto launch_ret = hgLaunchKernelExAD(&config, kernel, kernel_args, nullptr);
        if (launch_ret != 0) {
            fprintf(stderr, "[JIT LAUNCH] hgLaunchKernelExAD intranode cached_notify_dispatch failed: %d, grid=%d block=%d\n",
                    launch_ret, la.grid_dim.first, la.num_threads);
        }
        HGGC_DRIVER_CHECK(launch_ret);
    }
};

// ============================================================================
// Legacy Intranode Cached-Notify-Combine JIT Runtime
// Kernel: cached_notify_combine<kNumRanks>(buffer_ptrs, send_head, num_channels,
//   num_recv_tokens, num_memset_int, barrier_signal_ptrs, rank, timeout_cycles)
// Launch: grid=1+num_channels, block=max(128, 32*num_ranks)
// ============================================================================
class LegacyCachedNotifyCombineRuntime final : public jit::LaunchRuntime<LegacyCachedNotifyCombineRuntime> {
public:
    struct Args {
        int num_ranks;

        void** buffer_ptrs;
        int* send_head;
        int num_channels;
        int num_recv_tokens;
        int num_memset_int;
        int** barrier_signal_ptrs;
        int rank;
        uint64_t timeout_cycles;

        hggcStream_t stream;
        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/legacy/impls/intranode_notify.cuh>

using namespace deep_ep::legacy::intranode;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&cached_notify_combine<{}>);
}}
)",
            args.num_ranks);
    }

    static void launch_impl(const jit::KernelHandle& kernel_handle,
                            const jit::LaunchConfigHandle& /*config_unused*/,
                            const Args& args) {
        const auto kernel = jit::get_driver_function(kernel_handle);
        const auto& la = args.launch_args;
        HGlaunchAttributeAD attr[2];
        HGlaunchConfigAD config = make_helper_launch_config(attr, la.grid_dim.first, la.num_threads, args.stream);

        void* kernel_args[] = {
            (void*)&args.buffer_ptrs,
            (void*)&args.send_head,
            (void*)&args.num_channels,
            (void*)&args.num_recv_tokens,
            (void*)&args.num_memset_int,
            (void*)&args.barrier_signal_ptrs,
            (void*)&args.rank,
            (void*)&args.timeout_cycles
        };
        auto launch_ret = hgLaunchKernelExAD(&config, kernel, kernel_args, nullptr);
        if (launch_ret != 0) {
            fprintf(stderr, "[JIT LAUNCH] hgLaunchKernelExAD intranode cached_notify_combine failed: %d, grid=%d block=%d\n",
                    launch_ret, la.grid_dim.first, la.num_threads);
        }
        HGGC_DRIVER_CHECK(launch_ret);
    }
};

} // namespace deep_ep::legacy::intranode
