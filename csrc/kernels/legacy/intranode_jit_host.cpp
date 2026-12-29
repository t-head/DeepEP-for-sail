// JIT host launchers for legacy intranode dispatch and combine kernels.
// This file is compiled by the host compiler (not HGCC device compilation)
// to avoid conflicts between ATen/PyTorch headers and sailSHMEM device headers.

#include <string>

#include "hgtx3.hpp"
#include "../../jit/compiler.hpp"
#include "../../jit/launch_runtime.hpp"
#include "launch.cuh"
#include <deep_ep/legacy/common/configs.cuh>
#include "intranode_jit.hpp"

namespace deep_ep::legacy {
namespace intranode {

void dispatch_jit(void* recv_x, void* recv_x_scales, int* recv_src_idx, int64_t* recv_topk_idx, float* recv_topk_weights, int* recv_channel_offset,
              int* send_head, const void* x, const void* x_scales, const int64_t* topk_idx, const float* topk_weights,
              const bool* is_token_in_rank, const int* channel_prefix_matrix,
              int num_tokens, int num_worst_tokens, int hidden_int4, int num_topk, int num_experts, int num_scales,
              int scale_token_stride, int scale_hidden_stride,
              void** buffer_ptrs, int rank, int num_ranks,
              hggcStream_t stream, int num_sms, int num_max_send_tokens, int num_recv_buffer_tokens, uint64_t timeout_cycles,
              uint8_t scale_layout, int recv_scale_token_stride, int recv_scale_hidden_stride) {
    auto& env = getKernelEnvCache();
    if (!env.disable_hgtx) {
        std::string profiler_name = "[deepep]t:" + std::to_string(num_tokens) + " k:" + std::to_string(num_topk) +
        " e:" + std::to_string(num_experts) + " r:" + std::to_string(rank) + " w:" + std::to_string(num_ranks) +
        " q:" + std::to_string(num_scales) + " g:" + std::to_string(num_worst_tokens) + " h:" + std::to_string(hidden_int4) +
        " s:" + std::to_string(num_max_send_tokens) + " c:" + std::to_string(num_recv_buffer_tokens);
        hgtxRangePushA(profiler_name.c_str());
    }

    // EP16+ uses 1024 threads; below that 512 is enough (and keeps more warps per
    // rank without tripping RankWarpTiling's named-barrier bound, whose legal barrier
    // id requires rank_groups <= 16 when warps_per_rank > 1).
    const int kNumThreads = num_ranks >= 16 ? 1024 : 512;
    // Make sure never OOB
    EP_HOST_ASSERT(static_cast<int64_t>(num_scales) * scale_hidden_stride < std::numeric_limits<int>::max());
    // Even-numbered blocks for sending, odd-numbered blocks for receiving.
    EP_HOST_ASSERT(num_sms % 2 == 0);

    // JIT generate, build, and launch
    LegacyIntranodeDispatchRuntime::Args args = {
        .num_ranks = num_ranks,
        .scale_layout = scale_layout,
        .recv_x = recv_x, .recv_x_scales = recv_x_scales,
        .recv_src_idx = recv_src_idx, .recv_topk_idx = recv_topk_idx,
        .recv_topk_weights = recv_topk_weights, .recv_channel_offset = recv_channel_offset,
        .send_head = send_head,
        .x = x, .x_scales = x_scales, .topk_idx = topk_idx, .topk_weights = topk_weights,
        .is_token_in_rank = is_token_in_rank, .channel_prefix_matrix = channel_prefix_matrix,
        .num_tokens = num_tokens, .num_worst_tokens = num_worst_tokens,
        .hidden_int4 = hidden_int4, .num_topk = num_topk, .num_experts = num_experts,
        .num_scales = num_scales, .scale_token_stride = scale_token_stride,
        .scale_hidden_stride = scale_hidden_stride,
        .buffer_ptrs = buffer_ptrs, .rank = rank,
        .num_sms = num_sms,
        .num_max_send_tokens = num_max_send_tokens, .num_recv_buffer_tokens = num_recv_buffer_tokens,
        .timeout_cycles = timeout_cycles,
        .recv_scale_token_stride = recv_scale_token_stride, .recv_scale_hidden_stride = recv_scale_hidden_stride,
        .stream = stream,
        .dispatch_policy = LEGACY_DISPATCH_MASK_ADAPTIVE,
        .num_sms_for_config = num_sms,
        .launch_args = jit::LaunchArgs(num_sms, kNumThreads, 0, 1, true)
    };

    const auto code = LegacyIntranodeDispatchRuntime::generate(args);

    const auto runtime = jit::compiler->build("legacy_intranode_dispatch", code, /*init_sailshmem=*/false, /*skip_rdc=*/true);

    LegacyIntranodeDispatchRuntime::launch(runtime, args);

    if (!env.disable_hgtx) {
        hgtxRangePop();
    }
}

void combine_jit(hggcDataType_t type,
             void* recv_x, float* recv_topk_weights,
             const void* x, const float* topk_weights,
             const void* bias_0, const void* bias_1,
             const int* src_idx, const int* rank_prefix_matrix, const int* channel_prefix_matrix,
             int* send_head, int num_tokens, int num_recv_tokens, int hidden, int num_topk,
             void** buffer_ptrs, int rank, int num_ranks,
             hggcStream_t stream, int num_sms,
             int num_max_send_tokens, int num_recv_buffer_tokens, uint64_t timeout_cycles) {
    auto& env = getKernelEnvCache();
    if (!env.disable_hgtx) {
        std::string profiler_name = "[deepep]t:" + std::to_string(num_tokens) + " k:" + std::to_string(num_topk) +
        " r:" + std::to_string(rank) + " w:" + std::to_string(num_ranks) + " s:" + std::to_string(num_max_send_tokens) +
        " c:" + std::to_string(num_recv_buffer_tokens) +  " h:" + std::to_string(hidden);
        hgtxRangePushA(profiler_name.c_str());
    }

    // NOTES: `kNumThreads / 32` warps get partitioned over `num_ranks` peers by
    // `RankWarpTiling`; either side of the division must divide the other, and
    // beyond 32 ranks one warp serves several peers (see intranode_combine.cuh).
    constexpr int kNumThreads = 1024;
    // Even-numbered blocks for sending, odd-numbered blocks for receiving
    EP_HOST_ASSERT(num_sms % 2 == 0);
    EP_HOST_ASSERT(kNumThreads / 32 >= num_ranks or num_ranks % (kNumThreads / 32) == 0);
    EP_HOST_ASSERT(type == HGGC_R_16BF && "Only BF16 is supported for intranode combine");

    bool has_bias = (bias_0 != nullptr) || (bias_1 != nullptr);

    // JIT generate, build, and launch
    LegacyIntranodeCombineRuntime::Args args = {
        .num_ranks = num_ranks,
        .has_bias = has_bias,
        .recv_x = recv_x, .recv_topk_weights = recv_topk_weights,
        .x = x, .topk_weights = topk_weights,
        .bias_0 = bias_0, .bias_1 = bias_1,
        .src_idx = src_idx, .rank_prefix_matrix = rank_prefix_matrix,
        .channel_prefix_matrix = channel_prefix_matrix,
        .send_head = send_head, .num_tokens = num_tokens, .num_recv_tokens = num_recv_tokens,
        .hidden = hidden, .num_topk = num_topk,
        .buffer_ptrs = buffer_ptrs, .rank = rank,
        .num_sms = num_sms,
        .num_max_send_tokens = num_max_send_tokens, .num_recv_buffer_tokens = num_recv_buffer_tokens,
        .timeout_cycles = timeout_cycles,
        .stream = stream,
        .dispatch_policy = LEGACY_DISPATCH_MASK_ADAPTIVE,
        .num_sms_for_config = num_sms,
        .launch_args = jit::LaunchArgs(num_sms, kNumThreads, 0, 1, true)
    };

    const auto code = LegacyIntranodeCombineRuntime::generate(args);

    const auto runtime = jit::compiler->build("legacy_intranode_combine", code, /*init_sailshmem=*/false, /*skip_rdc=*/true);
    LegacyIntranodeCombineRuntime::launch(runtime, args);

    if (!env.disable_hgtx) {
        hgtxRangePop();
    }
}

void dispatch(void* recv_x, void* recv_x_scales, int* recv_src_idx, int64_t* recv_topk_idx, float* recv_topk_weights, int* recv_channel_offset,
              int* send_head, const void* x, const void* x_scales, const int64_t* topk_idx, const float* topk_weights,
              const bool* is_token_in_rank, const int* channel_prefix_matrix,
              int num_tokens, int num_worst_tokens, int hidden_int4, int num_topk, int num_experts, int num_scales,
              int scale_token_stride, int scale_hidden_stride,
              void** buffer_ptrs, int rank, int num_ranks,
              hggcStream_t stream, int num_sms, int num_max_send_tokens, int num_recv_buffer_tokens, uint64_t timeout_cycles,
              uint8_t scale_layout, int recv_scale_token_stride, int recv_scale_hidden_stride) {
    dispatch_jit(recv_x, recv_x_scales, recv_src_idx, recv_topk_idx, recv_topk_weights, recv_channel_offset,
                 send_head, x, x_scales, topk_idx, topk_weights,
                 is_token_in_rank, channel_prefix_matrix,
                 num_tokens, num_worst_tokens, hidden_int4, num_topk, num_experts, num_scales,
                 scale_token_stride, scale_hidden_stride,
                 buffer_ptrs, rank, num_ranks,
                 stream, num_sms, num_max_send_tokens, num_recv_buffer_tokens, timeout_cycles,
                 scale_layout, recv_scale_token_stride, recv_scale_hidden_stride);
}

void combine(hggcDataType_t type,
             void* recv_x, float* recv_topk_weights,
             const void* x, const float* topk_weights,
             const void* bias_0, const void* bias_1,
             const int* src_idx, const int* rank_prefix_matrix, const int* channel_prefix_matrix,
             int* send_head, int num_tokens, int num_recv_tokens, int hidden, int num_topk,
             void** buffer_ptrs, int rank, int num_ranks,
             hggcStream_t stream, int num_sms,
             int num_max_send_tokens, int num_recv_buffer_tokens, uint64_t timeout_cycles) {
    combine_jit(type, recv_x, recv_topk_weights,
                x, topk_weights, bias_0, bias_1,
                src_idx, rank_prefix_matrix, channel_prefix_matrix,
                send_head, num_tokens, num_recv_tokens, hidden, num_topk,
                buffer_ptrs, rank, num_ranks,
                stream, num_sms,
                num_max_send_tokens, num_recv_buffer_tokens, timeout_cycles);
}

// ============================================================================
// Helper JIT wrappers (barrier / notify_dispatch / cached_notify_dispatch /
// cached_notify_combine). These helpers do NOT use sailSHMEM device APIs, so
// we pass init_sailshmem=false and skip_rdc=true to jit::Compiler::build().
// ============================================================================

void barrier_jit(int** barrier_signal_ptrs, int rank, int num_ranks,
                 hggcStream_t stream, uint64_t timeout_cycles) {
    // `barrier_block` maps rank -> thread, so the block must cover every rank
    // (rounded up to a whole warp, since the wait uses `__all_sync`).
    const int num_threads = std::max(32, ((num_ranks + 31) / 32) * 32);
    LegacyBarrierRuntime::Args args = {
        .num_ranks = num_ranks,
        .barrier_signal_ptrs = barrier_signal_ptrs,
        .rank = rank,
        .timeout_cycles = timeout_cycles,
        .stream = stream,
        .launch_args = jit::LaunchArgs(1, num_threads, 0, 1, true)
    };
    const auto code = LegacyBarrierRuntime::generate(args);

    const auto runtime = jit::compiler->build("legacy_intranode_barrier", code,
                                              /*init_sailshmem=*/false, /*skip_rdc=*/true);
    LegacyBarrierRuntime::launch(runtime, args);
}

void notify_dispatch_jit(const int* num_tokens_per_rank, int* moe_recv_counter_mapped, int num_ranks,
                         const int* num_tokens_per_expert, int* moe_recv_expert_counter_mapped, int num_experts,
                         int num_tokens, const bool* is_token_in_rank, int* channel_prefix_matrix,
                         int* rank_prefix_matrix_copy, int num_memset_int, int expert_alignment,
                         void** buffer_ptrs, int** barrier_signal_ptrs, int rank,
                         hggcStream_t stream, int num_channels, uint64_t timeout_cycles) {
    constexpr int kNumThreads = 128;
    EP_HOST_ASSERT(num_experts % num_ranks == 0);
    EP_HOST_ASSERT(num_experts / num_ranks <= kNumThreads and num_ranks <= kNumThreads);

    LegacyNotifyDispatchRuntime::Args args = {
        .num_ranks = num_ranks,
        .num_tokens_per_rank = num_tokens_per_rank,
        .moe_recv_counter_mapped = moe_recv_counter_mapped,
        .num_tokens_per_expert = num_tokens_per_expert,
        .moe_recv_expert_counter_mapped = moe_recv_expert_counter_mapped,
        .num_experts = num_experts,
        .num_tokens = num_tokens,
        .num_channels = num_channels,
        .is_token_in_rank = is_token_in_rank,
        .channel_prefix_matrix = channel_prefix_matrix,
        .rank_prefix_matrix_copy = rank_prefix_matrix_copy,
        .num_memset_int = num_memset_int,
        .expert_alignment = expert_alignment,
        .buffer_ptrs = buffer_ptrs,
        .barrier_signal_ptrs = barrier_signal_ptrs,
        .rank = rank,
        .timeout_cycles = timeout_cycles,
        .stream = stream,
        .launch_args = jit::LaunchArgs(1 + num_ranks, kNumThreads, 0, 1, true)
    };
    const auto code = LegacyNotifyDispatchRuntime::generate(args);

    const auto runtime = jit::compiler->build("legacy_intranode_notify_dispatch", code,
                                              /*init_sailshmem=*/false, /*skip_rdc=*/true);
    LegacyNotifyDispatchRuntime::launch(runtime, args);
}

void cached_notify_dispatch_jit(const int* rank_prefix_matrix, int num_memset_int,
                                void** buffer_ptrs, int** barrier_signal_ptrs,
                                int rank, int num_ranks, hggcStream_t stream, uint64_t timeout_cycles) {
    LegacyCachedNotifyDispatchRuntime::Args args = {
        .num_ranks = num_ranks,
        .rank_prefix_matrix = rank_prefix_matrix,
        .num_memset_int = num_memset_int,
        .buffer_ptrs = buffer_ptrs,
        .barrier_signal_ptrs = barrier_signal_ptrs,
        .rank = rank,
        .timeout_cycles = timeout_cycles,
        .stream = stream,
        .launch_args = jit::LaunchArgs(1, 128, 0, 1, true)
    };
    const auto code = LegacyCachedNotifyDispatchRuntime::generate(args);

    const auto runtime = jit::compiler->build("legacy_intranode_cached_notify_dispatch", code,
                                              /*init_sailshmem=*/false, /*skip_rdc=*/true);
    LegacyCachedNotifyDispatchRuntime::launch(runtime, args);
}

void cached_notify_combine_jit(void** buffer_ptrs, int* send_head, int num_channels,
                               int num_recv_tokens, int num_memset_int,
                               int** barrier_signal_ptrs, int rank, int num_ranks,
                               hggcStream_t stream, uint64_t timeout_cycles) {
    // One warp per rank, but never past the 1024-thread block limit: beyond 32
    // ranks the kernel loops a warp over several ranks instead.
    const int num_threads = std::min(1024, std::max(128, 32 * num_ranks));
    EP_HOST_ASSERT(num_threads <= 1024);
    EP_HOST_ASSERT(1 + num_channels <= num_channels * 2);

    LegacyCachedNotifyCombineRuntime::Args args = {
        .num_ranks = num_ranks,
        .buffer_ptrs = buffer_ptrs,
        .send_head = send_head,
        .num_channels = num_channels,
        .num_recv_tokens = num_recv_tokens,
        .num_memset_int = num_memset_int,
        .barrier_signal_ptrs = barrier_signal_ptrs,
        .rank = rank,
        .timeout_cycles = timeout_cycles,
        .stream = stream,
        .launch_args = jit::LaunchArgs(1 + num_channels, num_threads, 0, 1, true)
    };
    const auto code = LegacyCachedNotifyCombineRuntime::generate(args);

    const auto runtime = jit::compiler->build("legacy_intranode_cached_notify_combine", code,
                                              /*init_sailshmem=*/false, /*skip_rdc=*/true);
    LegacyCachedNotifyCombineRuntime::launch(runtime, args);
}

void barrier(int** barrier_signal_ptrs, int rank, int num_ranks,
             hggcStream_t stream, uint64_t timeout_cycles) {
    barrier_jit(barrier_signal_ptrs, rank, num_ranks, stream, timeout_cycles);
}

void notify_dispatch(const int* num_tokens_per_rank, int* moe_recv_counter_mapped, int num_ranks,
                     const int* num_tokens_per_expert, int* moe_recv_expert_counter_mapped, int num_experts,
                     int num_tokens, const bool* is_token_in_rank, int* channel_prefix_matrix,
                     int* rank_prefix_matrix_copy, int num_memset_int, int expert_alignment,
                     void** buffer_ptrs, int** barrier_signal_ptrs, int rank,
                     hggcStream_t stream, int num_channels, uint64_t timeout_cycles) {
    notify_dispatch_jit(num_tokens_per_rank, moe_recv_counter_mapped, num_ranks,
                        num_tokens_per_expert, moe_recv_expert_counter_mapped, num_experts,
                        num_tokens, is_token_in_rank, channel_prefix_matrix,
                        rank_prefix_matrix_copy, num_memset_int, expert_alignment,
                        buffer_ptrs, barrier_signal_ptrs, rank,
                        stream, num_channels, timeout_cycles);
}

void cached_notify_dispatch(const int* rank_prefix_matrix, int num_memset_int,
                            void** buffer_ptrs, int** barrier_signal_ptrs,
                            int rank, int num_ranks, hggcStream_t stream, uint64_t timeout_cycles) {
    cached_notify_dispatch_jit(rank_prefix_matrix, num_memset_int,
                               buffer_ptrs, barrier_signal_ptrs,
                               rank, num_ranks, stream, timeout_cycles);
}

void cached_notify_combine(void** buffer_ptrs, int* send_head, int num_channels,
                           int num_recv_tokens, int num_memset_int,
                           int** barrier_signal_ptrs, int rank, int num_ranks,
                           hggcStream_t stream, uint64_t timeout_cycles) {
    cached_notify_combine_jit(buffer_ptrs, send_head, num_channels,
                              num_recv_tokens, num_memset_int,
                              barrier_signal_ptrs, rank, num_ranks,
                              stream, timeout_cycles);
}

} // namespace intranode
} // namespace deep_ep::legacy
