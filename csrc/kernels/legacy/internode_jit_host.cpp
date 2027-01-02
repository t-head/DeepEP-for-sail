// JIT host launchers for legacy internode dispatch and combine kernels.
// This file is compiled by the host compiler (not HGCC device compilation)
// to avoid conflicts between ATen/PyTorch headers and sailSHMEM device headers.

#include <string>

#include "hgtx3.hpp"
#include "../../jit/compiler.hpp"
#include "../../jit/launch_runtime.hpp"
#include "launch.cuh"
#include <deep_ep/legacy/common/configs.cuh>
#include <deep_ep/legacy/common/internode_meta.cuh>
#include "internode_jit.hpp"

#ifndef DEEPEP_LEGACY_BACKEND_GIN
namespace deep_ep {
namespace sailshmem {
extern int32_t cpu_rdma_team;
}
}
#define EP_LEGACY_RDMA_TEAM() (::deep_ep::sailshmem::cpu_rdma_team)
#else
// GIN addresses peers through the device comm / window, so there is no team to carry;
// `active_backend_handle()` ignores the argument. Use the "invalid team" sentinel.
#define EP_LEGACY_RDMA_TEAM() (-1)
#endif

namespace deep_ep::legacy {

#ifdef DEEPEP_LEGACY_BACKEND_GIN
LegacyBackendState& legacy_backend_state() {
    static LegacyBackendState state;
    return state;
}
#endif

namespace internode {

int get_source_meta_bytes() {
    return static_cast<int>(sizeof(SourceMeta));
}

// ============================================================================
// JIT path: dispatch
// ============================================================================
void dispatch_jit(void* recv_x, void* recv_x_scales, int64_t* recv_topk_idx, float* recv_topk_weights, void* recv_src_meta,
                  const void* x, const void* x_scales, const int64_t* topk_idx, const float* topk_weights,
                  int* send_rdma_head, int* send_nvl_head,
                  int* recv_rdma_channel_prefix_matrix, int* recv_gbl_channel_prefix_matrix,
                  const int* rdma_channel_prefix_matrix, const int* recv_rdma_rank_prefix_sum,
                  const int* gbl_channel_prefix_matrix, const int* recv_gbl_rank_prefix_sum,
                  const bool* is_token_in_rank,
                  int num_tokens, int num_worst_tokens, int hidden_int4, int num_scales, int num_topk, int num_experts,
                  int scale_token_stride, int scale_hidden_stride,
                  void* rdma_buffer_ptr, int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens,
                  void** buffer_ptrs, int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
                  int rank, int num_ranks, bool is_cached_dispatch,
                  hggcStream_t stream, int num_channels, bool low_latency_mode, int num_local_ranks, uint64_t timeout_cycles,
                  uint8_t scale_layout, int recv_scale_token_stride, int recv_scale_hidden_stride) {
    auto& env = getKernelEnvCache();
    if (!env.disable_hgtx) {
        std::string profiler_name = "[deepep]t:" + std::to_string(num_tokens) + " k:" + std::to_string(num_topk) +
        " e:" + std::to_string(num_experts) + " r:" + std::to_string(rank) + " w:" + std::to_string(num_ranks) +
        " q:" + std::to_string(num_scales) + " g:" + std::to_string(num_worst_tokens) + " h:" + std::to_string(hidden_int4) +
        " rs:" + std::to_string(num_max_rdma_chunked_send_tokens) + " rc:" + std::to_string(num_max_rdma_chunked_recv_tokens) +
        " ns:" + std::to_string(num_max_nvl_chunked_send_tokens) + " nc:" + std::to_string(num_max_nvl_chunked_recv_tokens);
        hgtxRangePushA(profiler_name.c_str());
    }

    constexpr int kNumDispatchRDMASenderWarps = 7;

    EP_HOST_ASSERT(static_cast<int64_t>(num_scales) * scale_hidden_stride < std::numeric_limits<int>::max());
    EP_HOST_ASSERT((topk_idx == nullptr) == (topk_weights == nullptr));
    EP_HOST_ASSERT((recv_topk_idx == nullptr) == (recv_topk_weights == nullptr));

    const int num_rdma_ranks = num_ranks / num_local_ranks;
    const int grid_dim = num_channels * 2;
    const int block_dim = (kNumDispatchRDMASenderWarps + 1 + num_local_ranks) * 32;

    LegacyInternodeDispatchRuntime::Args args = {
        .num_rdma_ranks = num_rdma_ranks,
        .num_local_ranks = num_local_ranks,
        .low_latency_mode = low_latency_mode,
        .is_cached_dispatch = is_cached_dispatch,
        .scale_layout = scale_layout,
        .recv_x = recv_x,
        .recv_x_scales = recv_x_scales,
        .recv_topk_idx = recv_topk_idx,
        .recv_topk_weights = recv_topk_weights,
        .recv_src_meta = recv_src_meta,
        .x = x,
        .x_scales = x_scales,
        .topk_idx = topk_idx,
        .topk_weights = topk_weights,
        .send_rdma_head = send_rdma_head,
        .send_nvl_head = send_nvl_head,
        .recv_rdma_channel_prefix_matrix = recv_rdma_channel_prefix_matrix,
        .recv_gbl_channel_prefix_matrix = recv_gbl_channel_prefix_matrix,
        .rdma_channel_prefix_matrix = rdma_channel_prefix_matrix,
        .recv_rdma_rank_prefix_sum = recv_rdma_rank_prefix_sum,
        .gbl_channel_prefix_matrix = gbl_channel_prefix_matrix,
        .recv_gbl_rank_prefix_sum = recv_gbl_rank_prefix_sum,
        .is_token_in_rank = is_token_in_rank,
        .num_tokens = num_tokens,
        .num_worst_tokens = num_worst_tokens,
        .hidden_int4 = hidden_int4,
        .num_scales = num_scales,
        .num_topk = num_topk,
        .num_experts = num_experts,
        .scale_token_stride = scale_token_stride,
        .scale_hidden_stride = scale_hidden_stride,
        .rdma_buffer_ptr = rdma_buffer_ptr,
        .num_max_rdma_chunked_send_tokens = num_max_rdma_chunked_send_tokens,
        .num_max_rdma_chunked_recv_tokens = num_max_rdma_chunked_recv_tokens,
        .buffer_ptrs = buffer_ptrs,
        .num_max_nvl_chunked_send_tokens = num_max_nvl_chunked_send_tokens,
        .num_max_nvl_chunked_recv_tokens = num_max_nvl_chunked_recv_tokens,
        .rank = rank,
        .num_ranks = num_ranks,
        .timeout_cycles = timeout_cycles,
        .recv_scale_token_stride = recv_scale_token_stride,
        .recv_scale_hidden_stride = recv_scale_hidden_stride,
        .stream = stream,
        .dispatch_policy = LEGACY_DISPATCH_MASK_ADAPTIVE,
        .num_sms_for_config = grid_dim,
        .launch_args = jit::LaunchArgs(grid_dim, block_dim, 0, 1, true)
    };

    const auto code = LegacyInternodeDispatchRuntime::generate(args);

    const auto runtime = jit::compiler->build("legacy_internode_dispatch", code, /*init_sailshmem=*/(kCompiledBackendKind == LEGACY_BACKEND_SAILSHMEM));

    LegacyInternodeDispatchRuntime::launch(runtime, args);

    if (!env.disable_hgtx) {
        hgtxRangePop();
    }
}

// ============================================================================
// JIT path: combine
// ============================================================================
void combine_jit(hggcDataType_t type,
                 void* combined_x, float* combined_topk_weights,
                 const bool* is_combined_token_in_rank,
                 const void* x, const float* topk_weights,
                 const void* bias_0, const void* bias_1,
                 const int* combined_rdma_head, const int* combined_nvl_head,
                 const void* src_meta, const int* rdma_channel_prefix_matrix, const int* rdma_rank_prefix_sum, const int* gbl_channel_prefix_matrix,
                 const int* gbl_rank_prefix_sum, int num_tokens, int num_combined_tokens, int hidden, int num_topk,
                 void* rdma_buffer_ptr, int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens,
                 void** buffer_ptrs, int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
                 int rank, int num_ranks, hggcStream_t stream, int num_channels, bool low_latency_mode,
                 int num_local_ranks, uint64_t timeout_cycles) {
    auto& env = getKernelEnvCache();
    if (!env.disable_hgtx) {
        std::string profiler_name = "[deepep]t:" + std::to_string(num_tokens) + " k:" + std::to_string(num_topk) +
        " r:" + std::to_string(rank) + " w:" + std::to_string(num_ranks) + " rs:" + std::to_string(num_max_rdma_chunked_send_tokens) +
        " rc:" + std::to_string(num_max_rdma_chunked_recv_tokens) + " ns:" + std::to_string(num_max_nvl_chunked_send_tokens) +
        " nc:" + std::to_string(num_max_nvl_chunked_recv_tokens);
        hgtxRangePushA(profiler_name.c_str());
    }

    constexpr int kNumCombineForwarderWarps = 22;

    const int num_rdma_ranks = num_ranks / num_local_ranks;
    const int num_warps_per_forwarder = std::max(kNumCombineForwarderWarps / num_rdma_ranks, 1);
    const int num_forwarder_warps = num_rdma_ranks * num_warps_per_forwarder;
    EP_HOST_ASSERT(num_rdma_ranks <= kNumCombineForwarderWarps);
    EP_HOST_ASSERT(num_forwarder_warps > num_local_ranks and num_forwarder_warps % num_rdma_ranks == 0);
    EP_HOST_ASSERT(num_max_nvl_chunked_recv_tokens % num_rdma_ranks == 0);
    EP_HOST_ASSERT(num_max_nvl_chunked_recv_tokens / num_rdma_ranks > std::max(num_max_rdma_chunked_send_tokens, num_max_nvl_chunked_send_tokens));
    EP_HOST_ASSERT(num_max_nvl_chunked_recv_tokens / num_rdma_ranks - num_warps_per_forwarder >= num_max_nvl_chunked_send_tokens);
    EP_HOST_ASSERT(num_max_rdma_chunked_send_tokens >= num_warps_per_forwarder);
    EP_HOST_ASSERT(type == HGGC_R_16BF);

    const int grid_dim = num_channels * 2;
    const int block_dim = (num_forwarder_warps + 1) * 32;

    LegacyInternodeCombineRuntime::Args args = {
        .num_rdma_ranks = num_rdma_ranks,
        .num_local_ranks = num_local_ranks,
        .low_latency_mode = low_latency_mode,
        .use_aiu = isAiuSupportedComputeCapability() && hidden % 256 == 0,
        .combined_x = combined_x,
        .combined_topk_weights = combined_topk_weights,
        .is_combined_token_in_rank = is_combined_token_in_rank,
        .x = x,
        .topk_weights = topk_weights,
        .bias_0 = bias_0,
        .bias_1 = bias_1,
        .combined_rdma_head = combined_rdma_head,
        .combined_nvl_head = combined_nvl_head,
        .src_meta = src_meta,
        .rdma_channel_prefix_matrix = rdma_channel_prefix_matrix,
        .rdma_rank_prefix_sum = rdma_rank_prefix_sum,
        .gbl_channel_prefix_matrix = gbl_channel_prefix_matrix,
        .gbl_rank_prefix_sum = gbl_rank_prefix_sum,
        .num_tokens = num_tokens,
        .num_combined_tokens = num_combined_tokens,
        .hidden = hidden,
        .num_topk = num_topk,
        .rdma_buffer_ptr = rdma_buffer_ptr,
        .num_max_rdma_chunked_send_tokens = num_max_rdma_chunked_send_tokens,
        .num_max_rdma_chunked_recv_tokens = num_max_rdma_chunked_recv_tokens,
        .buffer_ptrs = buffer_ptrs,
        .num_max_nvl_chunked_send_tokens = num_max_nvl_chunked_send_tokens,
        .num_max_nvl_chunked_recv_tokens = num_max_nvl_chunked_recv_tokens,
        .rank = rank,
        .num_ranks = num_ranks,
        .timeout_cycles = timeout_cycles,
        .stream = stream,
        .dispatch_policy = LEGACY_DISPATCH_MASK_ADAPTIVE,
        .num_sms_for_config = grid_dim,
        .launch_args = jit::LaunchArgs(grid_dim, block_dim, 0, 1, true)
    };

    const auto code = LegacyInternodeCombineRuntime::generate(args);

    const auto runtime = jit::compiler->build("legacy_internode_combine", code, /*init_sailshmem=*/(kCompiledBackendKind == LEGACY_BACKEND_SAILSHMEM));

    LegacyInternodeCombineRuntime::launch(runtime, args);

    if (!env.disable_hgtx) {
        hgtxRangePop();
    }
}

void dispatch(void* recv_x, void* recv_x_scales, int64_t* recv_topk_idx, float* recv_topk_weights, void* recv_src_meta,
              const void* x, const void* x_scales, const int64_t* topk_idx, const float* topk_weights,
              int* send_rdma_head, int* send_nvl_head,
              int* recv_rdma_channel_prefix_matrix, int* recv_gbl_channel_prefix_matrix,
              const int* rdma_channel_prefix_matrix, const int* recv_rdma_rank_prefix_sum,
              const int* gbl_channel_prefix_matrix, const int* recv_gbl_rank_prefix_sum,
              const bool* is_token_in_rank,
              int num_tokens, int num_worst_tokens, int hidden_int4, int num_scales, int num_topk, int num_experts,
              int scale_token_stride, int scale_hidden_stride,
              void* rdma_buffer_ptr, int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens,
              void** buffer_ptrs, int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
              int rank, int num_ranks, bool is_cached_dispatch,
              hggcStream_t stream, int num_channels, bool low_latency_mode, int num_local_ranks, uint64_t timeout_cycles,
              uint8_t scale_layout, int recv_scale_token_stride, int recv_scale_hidden_stride) {
    dispatch_jit(recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights, recv_src_meta,
                 x, x_scales, topk_idx, topk_weights,
                 send_rdma_head, send_nvl_head,
                 recv_rdma_channel_prefix_matrix, recv_gbl_channel_prefix_matrix,
                 rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum,
                 gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum,
                 is_token_in_rank,
                 num_tokens, num_worst_tokens, hidden_int4, num_scales, num_topk, num_experts,
                 scale_token_stride, scale_hidden_stride,
                 rdma_buffer_ptr, num_max_rdma_chunked_send_tokens, num_max_rdma_chunked_recv_tokens,
                 buffer_ptrs, num_max_nvl_chunked_send_tokens, num_max_nvl_chunked_recv_tokens,
                 rank, num_ranks, is_cached_dispatch,
                 stream, num_channels, low_latency_mode, num_local_ranks, timeout_cycles,
                 scale_layout, recv_scale_token_stride, recv_scale_hidden_stride);
}

void combine(hggcDataType_t type,
             void* combined_x, float* combined_topk_weights,
             const bool* is_combined_token_in_rank,
             const void* x, const float* topk_weights,
             const void* bias_0, const void* bias_1,
             const int* combined_rdma_head, const int* combined_nvl_head,
             const void* src_meta, const int* rdma_channel_prefix_matrix, const int* rdma_rank_prefix_sum, const int* gbl_channel_prefix_matrix,
             const int* gbl_rank_prefix_sum, int num_tokens, int num_combined_tokens, int hidden, int num_topk,
             void* rdma_buffer_ptr, int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens,
             void** buffer_ptrs, int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
             int rank, int num_ranks, hggcStream_t stream, int num_channels, bool low_latency_mode,
             int num_local_ranks, uint64_t timeout_cycles) {
    combine_jit(type, combined_x, combined_topk_weights, is_combined_token_in_rank,
                x, topk_weights, bias_0, bias_1,
                combined_rdma_head, combined_nvl_head,
                src_meta, rdma_channel_prefix_matrix, rdma_rank_prefix_sum, gbl_channel_prefix_matrix,
                gbl_rank_prefix_sum, num_tokens, num_combined_tokens, hidden, num_topk,
                rdma_buffer_ptr, num_max_rdma_chunked_send_tokens, num_max_rdma_chunked_recv_tokens,
                buffer_ptrs, num_max_nvl_chunked_send_tokens, num_max_nvl_chunked_recv_tokens,
                rank, num_ranks, stream, num_channels, low_latency_mode,
                num_local_ranks, timeout_cycles);
}

// ============================================================================
// Helper: get_dispatch_layout
// ============================================================================
void get_dispatch_layout_jit(const int64_t* topk_idx,
                             int* num_tokens_per_rank, int* num_tokens_per_rdma_rank,
                             int* num_tokens_per_expert, bool* is_token_in_rank,
                             int num_tokens, int num_topk, int num_ranks, int num_experts, int num_local_ranks,
                             hggcStream_t stream) {
    constexpr int kNumThreads = 256, kNumExpertsPerSM = 32, kNumRanksPerSM = 16;
    int num_sms = ((num_experts + kNumExpertsPerSM - 1) / kNumExpertsPerSM) + (num_ranks + kNumRanksPerSM - 1) / kNumRanksPerSM;
    // An SM's rank block must stay within a node. The second term allows
    // intranode-only 32/64 rank counts.
    EP_HOST_ASSERT(kNumExpertsPerSM % num_local_ranks == 0 or num_local_ranks % kNumRanksPerSM == 0);

    LegacyGetDispatchLayoutRuntime::Args args = {
        .num_local_ranks = num_local_ranks,
        .topk_idx = topk_idx,
        .num_tokens_per_rank = num_tokens_per_rank,
        .num_tokens_per_rdma_rank = num_tokens_per_rdma_rank,
        .num_tokens_per_expert = num_tokens_per_expert,
        .is_token_in_rank = is_token_in_rank,
        .num_tokens = num_tokens,
        .num_topk = num_topk,
        .num_ranks = num_ranks,
        .num_experts = num_experts,
        .stream = stream,
        .launch_args = jit::LaunchArgs(num_sms, kNumThreads, 0, 1, true)
    };

    const auto code = LegacyGetDispatchLayoutRuntime::generate(args);

    const auto runtime = jit::compiler->build("legacy_internode_get_dispatch_layout", code,
                                              /*init_sailshmem=*/false, /*skip_rdc=*/true);
    LegacyGetDispatchLayoutRuntime::launch(runtime, args);
}

void get_dispatch_layout(const int64_t* topk_idx,
                         int* num_tokens_per_rank, int* num_tokens_per_rdma_rank,
                         int* num_tokens_per_expert, bool* is_token_in_rank,
                         int num_tokens, int num_topk, int num_ranks, int num_experts, int num_local_ranks,
                         hggcStream_t stream) {
    get_dispatch_layout_jit(topk_idx, num_tokens_per_rank, num_tokens_per_rdma_rank,
                            num_tokens_per_expert, is_token_in_rank,
                            num_tokens, num_topk, num_ranks, num_experts, num_local_ranks, stream);
}

// ============================================================================
// Helper: notify_dispatch
// ============================================================================
void notify_dispatch_jit(const int* num_tokens_per_rank, int* moe_recv_counter_mapped, int num_ranks,
                         const int* num_tokens_per_rdma_rank, int* moe_recv_rdma_counter_mapped,
                         const int* num_tokens_per_expert, int* moe_recv_expert_counter_mapped, int num_experts,
                         const bool* is_token_in_rank, int num_tokens, int num_worst_tokens, int num_channels,
                         int hidden_int4, int num_scales, int num_topk, int expert_alignment,
                         int* rdma_channel_prefix_matrix, int* recv_rdma_rank_prefix_sum,
                         int* gbl_channel_prefix_matrix, int* recv_gbl_rank_prefix_sum,
                         void* rdma_buffer_ptr, int num_max_rdma_chunked_recv_tokens,
                         void** buffer_ptrs, int num_max_nvl_chunked_recv_tokens,
                         int** barrier_signal_ptrs, int rank,
                         hggcStream_t stream, int64_t num_rdma_bytes, int64_t num_nvl_bytes,
                         bool low_latency_mode, int num_local_ranks, uint64_t timeout_cycles) {
    constexpr int kNumThreads = 512;
    const auto num_rdma_ranks = num_ranks / num_local_ranks;

    auto rdma_clean_meta = get_rdma_clean_meta(hidden_int4, num_scales, num_topk, num_topk, num_rdma_ranks, num_max_rdma_chunked_recv_tokens, num_channels, num_local_ranks);
    auto nvl_clean_meta = get_nvl_clean_meta(hidden_int4, num_scales, num_topk, num_topk, num_rdma_ranks, num_local_ranks, num_max_nvl_chunked_recv_tokens, num_channels);
    EP_HOST_ASSERT((rdma_clean_meta.first + rdma_clean_meta.second) * sizeof(int) <= num_rdma_bytes);
    EP_HOST_ASSERT((nvl_clean_meta.first + nvl_clean_meta.second) * sizeof(int) <= num_nvl_bytes);
    EP_HOST_ASSERT(num_rdma_bytes < std::numeric_limits<int>::max());
    EP_HOST_ASSERT(num_nvl_bytes < std::numeric_limits<int>::max());

    LegacyInternodeNotifyDispatchRuntime::Args args = {
        .low_latency_mode = low_latency_mode,
        .num_rdma_ranks = num_rdma_ranks,
        .num_local_ranks = num_local_ranks,
        .num_tokens_per_rank = num_tokens_per_rank,
        .moe_recv_counter_mapped = moe_recv_counter_mapped,
        .num_ranks = num_ranks,
        .num_tokens_per_rdma_rank = num_tokens_per_rdma_rank,
        .moe_recv_rdma_counter_mapped = moe_recv_rdma_counter_mapped,
        .num_tokens_per_expert = num_tokens_per_expert,
        .moe_recv_expert_counter_mapped = moe_recv_expert_counter_mapped,
        .num_experts = num_experts,
        .is_token_in_rank = is_token_in_rank,
        .num_tokens = num_tokens,
        .num_worst_tokens = num_worst_tokens,
        .num_channels = num_channels,
        .expert_alignment = expert_alignment,
        .rdma_clean_offset = rdma_clean_meta.first,
        .rdma_num_int_clean = rdma_clean_meta.second,
        .nvl_clean_offset = nvl_clean_meta.first,
        .nvl_num_int_clean = nvl_clean_meta.second,
        .rdma_channel_prefix_matrix = rdma_channel_prefix_matrix,
        .recv_rdma_rank_prefix_sum = recv_rdma_rank_prefix_sum,
        .gbl_channel_prefix_matrix = gbl_channel_prefix_matrix,
        .recv_gbl_rank_prefix_sum = recv_gbl_rank_prefix_sum,
        .rdma_buffer_ptr = rdma_buffer_ptr,
        .buffer_ptrs = buffer_ptrs,
        .barrier_signal_ptrs = barrier_signal_ptrs,
        .rank = rank,
        .rdma_team = EP_LEGACY_RDMA_TEAM(),
        .timeout_cycles = timeout_cycles,
        .stream = stream,
        .launch_args = jit::LaunchArgs(1 + num_rdma_ranks, kNumThreads, 0, 1, true)
    };

    const auto code = LegacyInternodeNotifyDispatchRuntime::generate(args);

    const auto runtime = jit::compiler->build("legacy_internode_notify_dispatch", code,
                                              /*init_sailshmem=*/(kCompiledBackendKind == LEGACY_BACKEND_SAILSHMEM));
    LegacyInternodeNotifyDispatchRuntime::launch(runtime, args);
}

void notify_dispatch(const int* num_tokens_per_rank, int* moe_recv_counter_mapped, int num_ranks,
                     const int* num_tokens_per_rdma_rank, int* moe_recv_rdma_counter_mapped,
                     const int* num_tokens_per_expert, int* moe_recv_expert_counter_mapped, int num_experts,
                     const bool* is_token_in_rank, int num_tokens, int num_worst_tokens, int num_channels,
                     int hidden_int4, int num_scales, int num_topk, int expert_alignment,
                     int* rdma_channel_prefix_matrix, int* recv_rdma_rank_prefix_sum,
                     int* gbl_channel_prefix_matrix, int* recv_gbl_rank_prefix_sum,
                     void* rdma_buffer_ptr, int num_max_rdma_chunked_recv_tokens,
                     void** buffer_ptrs, int num_max_nvl_chunked_recv_tokens,
                     int** barrier_signal_ptrs, int rank,
                     hggcStream_t stream, int64_t num_rdma_bytes, int64_t num_nvl_bytes,
                     bool low_latency_mode, int num_local_ranks, uint64_t timeout_cycles) {
    notify_dispatch_jit(num_tokens_per_rank, moe_recv_counter_mapped, num_ranks,
                        num_tokens_per_rdma_rank, moe_recv_rdma_counter_mapped,
                        num_tokens_per_expert, moe_recv_expert_counter_mapped, num_experts,
                        is_token_in_rank, num_tokens, num_worst_tokens, num_channels,
                        hidden_int4, num_scales, num_topk, expert_alignment,
                        rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum,
                        gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum,
                        rdma_buffer_ptr, num_max_rdma_chunked_recv_tokens,
                        buffer_ptrs, num_max_nvl_chunked_recv_tokens,
                        barrier_signal_ptrs, rank,
                        stream, num_rdma_bytes, num_nvl_bytes,
                        low_latency_mode, num_local_ranks, timeout_cycles);
}

// ============================================================================
// Helper: cached_notify
// ============================================================================
void cached_notify_jit(int hidden_int4, int num_scales, int num_topk_idx, int num_topk_weights,
                       int num_ranks, int num_channels, int num_combined_tokens, int* combined_rdma_head,
                       const int* rdma_channel_prefix_matrix, const int* rdma_rank_prefix_sum, int* combined_nvl_head,
                       void* rdma_buffer_ptr, int num_max_rdma_chunked_recv_tokens,
                       void** buffer_ptrs, int num_max_nvl_chunked_recv_tokens,
                       int** barrier_signal_ptrs, int rank, hggcStream_t stream,
                       int64_t num_rdma_bytes, int64_t num_nvl_bytes,
                       bool is_cached_dispatch, bool low_latency_mode, int num_local_ranks, uint64_t timeout_cycles) {
    const int num_threads = std::max(128, 32 * num_channels);
    const auto num_rdma_ranks = num_ranks / num_local_ranks;

    auto rdma_clean_meta = get_rdma_clean_meta(hidden_int4, num_scales, num_topk_idx, num_topk_weights, num_rdma_ranks, num_max_rdma_chunked_recv_tokens, num_channels, num_local_ranks);
    auto nvl_clean_meta = get_nvl_clean_meta(hidden_int4, num_scales, num_topk_idx, num_topk_weights, num_rdma_ranks, num_local_ranks, num_max_nvl_chunked_recv_tokens, num_channels);
    EP_HOST_ASSERT((rdma_clean_meta.first + rdma_clean_meta.second) * sizeof(int) <= num_rdma_bytes);
    EP_HOST_ASSERT((nvl_clean_meta.first + nvl_clean_meta.second) * sizeof(int) <= num_nvl_bytes);
    EP_HOST_ASSERT(num_rdma_bytes < std::numeric_limits<int>::max());
    EP_HOST_ASSERT(num_nvl_bytes < std::numeric_limits<int>::max());
    EP_HOST_ASSERT(num_channels * 2 > 3);

    LegacyInternodeCachedNotifyRuntime::Args args = {
        .low_latency_mode = low_latency_mode,
        .num_local_ranks = num_local_ranks,
        .rdma_clean_offset = rdma_clean_meta.first,
        .rdma_num_int_clean = rdma_clean_meta.second,
        .nvl_clean_offset = nvl_clean_meta.first,
        .nvl_num_int_clean = nvl_clean_meta.second,
        .combined_rdma_head = combined_rdma_head,
        .num_combined_tokens = num_combined_tokens,
        .num_channels = num_channels,
        .rdma_channel_prefix_matrix = rdma_channel_prefix_matrix,
        .rdma_rank_prefix_sum = rdma_rank_prefix_sum,
        .combined_nvl_head = combined_nvl_head,
        .rdma_buffer_ptr = rdma_buffer_ptr,
        .buffer_ptrs = buffer_ptrs,
        .barrier_signal_ptrs = barrier_signal_ptrs,
        .rank = rank,
        .num_ranks = num_ranks,
        .is_cached_dispatch = is_cached_dispatch,
        .rdma_team = EP_LEGACY_RDMA_TEAM(),
        .timeout_cycles = timeout_cycles,
        .stream = stream,
        .launch_args = jit::LaunchArgs(num_channels * 2, num_threads, 0, 1, true)
    };

    const auto code = LegacyInternodeCachedNotifyRuntime::generate(args);

    const auto runtime = jit::compiler->build("legacy_internode_cached_notify", code,
                                              /*init_sailshmem=*/(kCompiledBackendKind == LEGACY_BACKEND_SAILSHMEM));
    LegacyInternodeCachedNotifyRuntime::launch(runtime, args);
}

void cached_notify(int hidden_int4, int num_scales, int num_topk_idx, int num_topk_weights,
                   int num_ranks, int num_channels, int num_combined_tokens, int* combined_rdma_head,
                   const int* rdma_channel_prefix_matrix, const int* rdma_rank_prefix_sum, int* combined_nvl_head,
                   void* rdma_buffer_ptr, int num_max_rdma_chunked_recv_tokens,
                   void** buffer_ptrs, int num_max_nvl_chunked_recv_tokens,
                   int** barrier_signal_ptrs, int rank, hggcStream_t stream,
                   int64_t num_rdma_bytes, int64_t num_nvl_bytes,
                   bool is_cached_dispatch, bool low_latency_mode, int num_local_ranks, uint64_t timeout_cycles) {
    cached_notify_jit(hidden_int4, num_scales, num_topk_idx, num_topk_weights,
                      num_ranks, num_channels, num_combined_tokens, combined_rdma_head,
                      rdma_channel_prefix_matrix, rdma_rank_prefix_sum, combined_nvl_head,
                      rdma_buffer_ptr, num_max_rdma_chunked_recv_tokens,
                      buffer_ptrs, num_max_nvl_chunked_recv_tokens,
                      barrier_signal_ptrs, rank, stream,
                      num_rdma_bytes, num_nvl_bytes,
                      is_cached_dispatch, low_latency_mode, num_local_ranks, timeout_cycles);
}

} // namespace internode
} // namespace deep_ep::legacy
