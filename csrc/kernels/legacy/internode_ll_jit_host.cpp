// JIT host launchers for legacy low-latency dispatch and combine kernels.
// This file is compiled by the host compiler (not HGCC device compilation)
// to avoid conflicts between ATen/PyTorch headers and sailSHMEM device headers.

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#include "hgtx3.hpp"
#include "../../jit/compiler.hpp"
#include "../../jit/launch_runtime.hpp"
#include "launch.cuh"
#include <deep_ep/legacy/common/configs.cuh>
#include "internode_ll_jit.hpp"
#include "api.cuh"
#include "internode_ll_dispatch_aot.cuh"

namespace deep_ep::legacy {
namespace internode_ll {

static inline int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

static constexpr const char* kUtilsHeader = "deep_ep/legacy/impls/internode_ll_utils.cuh";
static constexpr int kBarrierThreads = 256;

void clean_low_latency_buffer(int64_t* clean_0, int num_clean_count_0,
                              int64_t* clean_1, int num_clean_count_1, hggcStream_t stream) {
    const auto runtime = jit::build_kernel("legacy_clean_low_latency_buffer", kUtilsHeader,
        fmt::format("deep_ep::legacy::internode_ll::clean_low_latency_buffer<deep_ep::legacy::ActiveBackend, {}>",
                    kBarrierThreads), kCompiledBackendKind == LEGACY_BACKEND_SAILSHMEM);
    launch_cooperative(jit::get_driver_function(runtime->kernel), stream, 1, kBarrierThreads,
                       clean_0, num_clean_count_0, clean_1, num_clean_count_1, active_backend_handle());
}

#ifdef DEEPEP_LEGACY_BACKEND_GIN
void gin_world_barrier(hggcStream_t stream) {
    const auto runtime = jit::build_kernel("legacy_gin_world_barrier", kUtilsHeader,
        fmt::format("deep_ep::legacy::internode_ll::gin_world_barrier_kernel<deep_ep::legacy::ActiveBackend, {}>",
                    kBarrierThreads));
    launch_cooperative(jit::get_driver_function(runtime->kernel), stream, 1, kBarrierThreads,
                       active_backend_handle());
}
#endif

void sleep(int period_us, hggcStream_t stream) {
    // Preserve the original 1700 clock cycles per microsecond.
    const auto runtime = jit::build_kernel("legacy_sleep", kUtilsHeader,
                                           "deep_ep::legacy::internode_ll::kernel_sleep<1700>");
    jit::launch_simple(runtime->kernel, stream, 1, 1, 1, period_us);
}

static const char* direct_quant_type_name(bool use_fp8, bool use_int8, bool use_mxfp4,
                                          bool mxfp4_scale_row_major, int quant_size, int hidden) {
    if (use_fp8)
        return (quant_size == hidden) ? "QuantType::FP8_PERTOKEN" : "QuantType::FP8_BLOCK128";
    if (use_int8)
        return (quant_size == hidden) ? "QuantType::INT8_PERTOKEN" : "QuantType::INT8_BLOCK128";
    if (use_mxfp4)
        return mxfp4_scale_row_major ? "QuantType::MXFP4_BLOCK32_ROW" : "QuantType::MXFP4_BLOCK32_COL";
    return "QuantType::BF16";
}

void dispatch_direct(void* packed_recv_x, void* packed_recv_x_scales,
                     int64_t* packed_recv_src_info, int64_t* packed_recv_layout_range,
                     int* packed_recv_count,
                     int* cumulative_local_expert_recv_stats,
                     int64_t* dispatch_wait_recv_cost_stats,
                     int64_t* rdma_recv_count, int* rdma_recv_begin,
                     int* rdma_packed_recv_count, float* rdma_packed_recv_x_scales,
                     void* staging_buffer,
                     const void* x, const int64_t* topk_idx,
                     int64_t* next_clean, int num_next_clean_count,
                     int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
                     int num_topk, int num_experts, int rank, int num_ranks,
                     bool use_fp8, bool round_scale, bool use_ue8m0, bool use_int8, bool use_mxfp4,
                     bool mxfp4_scale_row_major, int quant_size,
                     void* workspace, int num_device_sms, hggcStream_t stream,
                     int phases, uintptr_t* profiler_info) {
    auto& env = getKernelEnvCache();
    if (!env.disable_hgtx) {
        std::string profiler_name = "[deepep]t:" + std::to_string(num_tokens) + " k:" + std::to_string(num_topk) +
        " e:" + std::to_string(num_experts) + " h:" + std::to_string(hidden) + " r:" + std::to_string(rank) +
        " w:" + std::to_string(num_ranks) + " q:" + std::to_string(quant_size) + " p:" + std::to_string(phases);
        hgtxRangePushA(profiler_name.c_str());
    }

    constexpr int kNumMaxWarps = 32;
    // Half warps: double effective SMs when warp groups exceed barrier limit (16).
    int maxWarps = kNumMaxWarps;
    int eff_sms = num_device_sms;
    if (ceil_div(num_experts, num_device_sms) > 16) {
        maxWarps /= 2;
        eff_sms *= 2;
    }

    const int num_warp_groups = ceil_div(num_experts, eff_sms);
    EP_HOST_ASSERT(num_warp_groups > 0 and num_warp_groups <= 16);

    // Auto-enable all_warps_send when send budget < num_topk.
    const bool all_warps_send = env.all_warps_send
                                or (maxWarps - num_warp_groups) < num_topk;
    const int send_slack = all_warps_send ? maxWarps : (maxWarps - num_warp_groups);
    EP_HOST_ASSERT(send_slack >= num_topk);

    const int tokens_per_wave = send_slack / num_topk;
    const int num_send_warps  = tokens_per_wave * num_topk;
    const int num_warps = all_warps_send ? num_send_warps : (num_warp_groups + num_send_warps);

    const int num_warps_per_group = num_warps / num_warp_groups;
    EP_HOST_ASSERT(num_warps_per_group >= 1);

    const auto num_sms = ceil_div(num_experts, num_warp_groups);

    // 3 * num_experts ints: [counter | finish_counter (reserved) | begin_cache (begin+1)].
    auto atomic_counter_per_expert        = static_cast<int*>(workspace);
    auto atomic_finish_counter_per_expert = atomic_counter_per_expert + num_experts;
    auto begin_cache_per_expert           = atomic_finish_counter_per_expert + num_experts;
    EP_HOST_ASSERT(num_experts * sizeof(int) * 3 <= NUM_WORKSPACE_BYTES);
    EP_HOST_ASSERT(quant_size == 32 or quant_size == 128 or quant_size == hidden);
    (void)use_ue8m0;

    LegacyDispatchDirectLLRuntime::Args args = {
        .quant_type = direct_quant_type_name(use_fp8, use_int8, use_mxfp4, mxfp4_scale_row_major, quant_size, hidden),
        .hidden = hidden,
        .enable_profiler = env.enable_profiler,
        .packed_recv_x = packed_recv_x,
        .packed_recv_x_scales = packed_recv_x_scales,
        .packed_recv_src_info = packed_recv_src_info,
        .packed_recv_layout_range = packed_recv_layout_range,
        .packed_recv_count = packed_recv_count,
        .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats,
        .dispatch_wait_recv_cost_stats = dispatch_wait_recv_cost_stats,
        .rdma_recv_count = rdma_recv_count,
        .rdma_recv_begin = rdma_recv_begin,
        .rdma_packed_recv_count = rdma_packed_recv_count,
        .rdma_packed_recv_x_scales = rdma_packed_recv_x_scales,
        .staging_buffer = staging_buffer,
        .x = x,
        .topk_idx = topk_idx,
        .atomic_counter_per_expert = atomic_counter_per_expert,
        .atomic_finish_counter_per_expert = atomic_finish_counter_per_expert,
        .begin_cache_per_expert = begin_cache_per_expert,
        .next_clean = next_clean,
        .num_next_clean_count = num_next_clean_count,
        .num_tokens = num_tokens,
        .num_max_dispatch_tokens_per_rank = num_max_dispatch_tokens_per_rank,
        .num_topk = num_topk,
        .num_experts = num_experts,
        .rank = rank,
        .num_ranks = num_ranks,
        .num_warp_groups = num_warp_groups,
        .round_scale = round_scale,
        .all_warps_send = all_warps_send,
        .phases = phases,
        .profiler_info = profiler_info,
        .stream = stream,
        .launch_args = jit::LaunchArgs(num_sms, num_warps * 32, 0, 1, true)
    };

    const auto code = LegacyDispatchDirectLLRuntime::generate(args);
    const auto runtime = jit::compiler->build("legacy_dispatch_direct_ll", code, /*init_sailshmem=*/(kCompiledBackendKind == LEGACY_BACKEND_SAILSHMEM));
    LegacyDispatchDirectLLRuntime::launch(runtime, args);

    if (!env.disable_hgtx) {
        hgtxRangePop();
    }
}

void dispatch_jit(void* packed_recv_x, void* packed_recv_x_scales,
              int64_t* packed_recv_src_info, int64_t* packed_recv_layout_range,
              int* packed_recv_count,
              int* cumulative_local_expert_recv_stats,
              int64_t* dispatch_wait_recv_cost_stats,
              void* rdma_recv_x, int64_t* rdma_recv_count, void* rdma_x,
              const void* x, const int64_t* topk_idx,
              int64_t* next_clean, int num_next_clean_count,
              int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
              int num_topk, int num_experts, int rank, int num_ranks,
              bool use_fp8, bool round_scale, bool use_ue8m0, bool use_mxfp4,
              void* workspace, int num_device_sms, hggcStream_t stream,
              int phases, bool use_int8, int quant_size,
              int device_capability, uintptr_t* profiler_info, int icn_use, bool mxfp4_scale_row_major) {
    auto& env = getKernelEnvCache();
    if (!env.disable_hgtx) {
        std::string profiler_name = "[deepep]t:" + std::to_string(num_tokens) + " k:" + std::to_string(num_topk) +
        " e:" + std::to_string(num_experts) + " h:" + std::to_string(hidden) + " r:" + std::to_string(rank) +
        " w:" + std::to_string(num_ranks) + " q:" + std::to_string(quant_size) + " p:" + std::to_string(phases) +
        " i:" + std::to_string(icn_use);
        hgtxRangePushA(profiler_name.c_str());
    }

    constexpr int kNumBlocksPerSm = 1;
    // Hard device cap: the combine kernel sizes its per-token register arrays
    // for at most 32 top-k slots. num_topk does NOT otherwise constrain the
    // launch shape: the dispatch send phase walks top-k slots with a warp-strided
    // loop (see internode_ll_dispatch.cuh), so a warp can serve several slots.
    // Keeping num_topk out of the sizing math is what lets num_topk = 16 run on
    // configurations where num_warps_per_group collapses to 1.
    constexpr int kNumMaxTopK = 32;
    const bool icn_only = is_icn_only(icn_use);
    const bool dispatch_token_balanced = env.use_dispatch_token_balanced(icn_only);
    const auto geo = dispatch_launch_geometry(num_experts, num_tokens, num_device_sms,
                                              device_capability, dispatch_token_balanced,
                                              num_topk, num_ranks, icn_only);
    num_device_sms = geo.num_device_sms;
    const int num_warp_groups = geo.num_warp_groups;
    const int num_warps_per_group = geo.num_warps_per_group;
    EP_HOST_ASSERT(num_warp_groups > 0 and num_warps_per_group > 0);

    const int num_warps = geo.num_warps;
    const int num_sms = geo.num_sms;
    EP_HOST_ASSERT(num_warps <= WARP_SIZE);
    EP_HOST_ASSERT(dispatch_token_balanced ? (num_warp_groups <= num_warps)
                                           : (num_warp_groups <= kNumMaxNamedBarrierGroups));
    EP_HOST_ASSERT(num_topk <= kNumMaxTopK);
    // Only when a warp has to serve more than one top-k slot do we need the
    // warp-strided send loop in the kernel. Passing this as a template argument
    // (instead of letting the kernel branch at runtime) keeps the generated code
    // byte-identical to the pre-num_topk-16 kernel for every geometry we
    // actually launch, num_topk = 16 included, because num_warps is 32 there.
    const bool multi_slot_topk = (num_topk > num_warps);
    EP_HOST_ASSERT(num_experts <= geo.max_supported_experts);
    EP_HOST_ASSERT(num_sms <= num_device_sms);
    // NOTE: deliberately no `num_experts / num_ranks <= kNumMaxLocalExperts` here.
    // That constant bounds a shared-memory array that exists only in the overlap
    // combine kernel; dispatch has no local-expert-indexed static array, and the
    // combine launchers enforce the bound on the branch where it applies.

    // Workspace checks
    auto atomic_counter_per_expert = static_cast<int*>(workspace);
    auto atomic_finish_counter_per_expert = atomic_counter_per_expert + num_experts;
    EP_HOST_ASSERT(num_experts * sizeof(int) * 2 <= NUM_WORKSPACE_BYTES);
    EP_HOST_ASSERT(quant_size == 32 or quant_size == 128 or quant_size == hidden);

    bool use_quant = use_fp8 or use_int8 or use_ue8m0 or use_mxfp4;

    if (use_ue8m0)
        EP_HOST_ASSERT(use_mxfp4 or round_scale and "UE8M0 SF requires `round_scale=True`");

    // MXFP4 with column-major scales (non-row-major) requires UE8M0 scale format.
    // Without this, the kernel hits static_assert(sizeof(packed_t) % sizeof(scale_t) == 0)
    // because packed_t=uint16_t(2B) and scale_t=float(4B) when use_ue8m0=false.
    if (use_mxfp4 and not mxfp4_scale_row_major)
        EP_HOST_ASSERT(use_ue8m0 and "MXFP4 with column-major scales requires use_ue8m0=True");

    // Determine num_blocks_per_sm based on disperse env (old arch < SM89)
    int num_blocks_per_sm = kNumBlocksPerSm;
    if (device_capability < 89 && env.disperse)
        num_blocks_per_sm = kNumBlocksPerSm * LL_LAUNCH_BOUNDS_HALF_CU_SCALE_FACTOR;

    // Determine effective quant_size for template
    int effective_quant_size = use_quant ? quant_size : 0;
    if (quant_size == hidden)
        effective_quant_size = 0;

    // JIT generate, build, and launch
    LegacyDispatchLLRuntime::Args args = {
        .use_fp8 = use_fp8, .use_ue8m0 = use_ue8m0, .use_int8 = use_int8, .use_mxfp4 = use_mxfp4,
        .hidden = hidden, .quant_size = effective_quant_size,
        .num_blocks_per_sm = num_blocks_per_sm,
        .icn_only = icn_only, .mxfp4_scale_row_major = mxfp4_scale_row_major,
        .dispatch_token_balanced = dispatch_token_balanced,
        .enable_profiler = env.enable_profiler,
        .multi_slot_topk = multi_slot_topk,
        .packed_recv_x = packed_recv_x, .packed_recv_x_scales = packed_recv_x_scales,
        .packed_recv_src_info = packed_recv_src_info, .packed_recv_layout_range = packed_recv_layout_range,
        .packed_recv_count = packed_recv_count,
        .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats,
        .dispatch_wait_recv_cost_stats = dispatch_wait_recv_cost_stats,
        .rdma_recv_x = rdma_recv_x, .rdma_recv_count = rdma_recv_count, .rdma_x = rdma_x,
        .x = x, .topk_idx = topk_idx,
        .atomic_counter_per_expert = atomic_counter_per_expert,
        .atomic_finish_counter_per_expert = atomic_finish_counter_per_expert,
        .next_clean = next_clean, .num_next_clean_count = num_next_clean_count,
        .num_tokens = num_tokens, .num_max_dispatch_tokens_per_rank = num_max_dispatch_tokens_per_rank,
        .num_topk = num_topk, .num_experts = num_experts, .rank = rank, .num_ranks = num_ranks,
        .num_warp_groups = num_warp_groups, .num_warps_per_group = num_warps_per_group,
        .round_scale = round_scale, .phases = phases,
        .profiler_info = reinterpret_cast<volatile uintptr_t*>(profiler_info),
        // why: forward caller's stream so CUDA-graph capture / side-stream overlap
        // are honored (see comment in LegacyDispatchLLRuntime::Args::stream).
        .stream = stream,
        .dispatch_policy = LEGACY_DISPATCH_MASK_ADAPTIVE,
        .num_sms_for_config = num_sms,
        .launch_args = jit::LaunchArgs(num_sms, num_warps * 32, 0, 1, true)
    };

    const auto code = LegacyDispatchLLRuntime::generate(args);

    const auto runtime = jit::compiler->build("legacy_dispatch_ll", code, /*init_sailshmem=*/(kCompiledBackendKind == LEGACY_BACKEND_SAILSHMEM));

    LegacyDispatchLLRuntime::launch(runtime, args);

    if (!env.disable_hgtx) {
        hgtxRangePop();
    }
}

void combine_jit(void* combined_x,
             void* rdma_recv_x, int64_t* rdma_recv_flag, void* rdma_send_x,
             const void* x, const int64_t* topk_idx, const float* topk_weights,
             const int64_t* src_info, const int64_t* layout_range,
             bool overlap, int* packed_recv_count, int* comp_signal, int block_m, int threshold,
             int64_t* combine_wait_recv_cost_stats,
             int64_t* next_clean, int num_next_clean_count,
             int num_combined_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
             int num_topk, int num_experts, int rank, int num_ranks,
             void* workspace, int num_device_sms, int num_sms, hggcStream_t stream,
             int phases, bool zero_copy, bool use_fp8, bool round_scale, bool use_int8,
             int quant_size, int device_capability, uintptr_t* profiler_info, int icn_use) {
    auto& env = getKernelEnvCache();

    if (!env.disable_hgtx) {
        std::string profiler_name = "[deepep]t:" + std::to_string(num_combined_tokens) + " k:" + std::to_string(num_topk) +
        " e:" + std::to_string(num_experts) + " h:" + std::to_string(hidden) + " r:" + std::to_string(rank) +
        " w:" + std::to_string(num_ranks) + " z:" + std::to_string(zero_copy) + " p:" + std::to_string(phases) +
        " o:" + std::to_string(overlap) + " i:" + std::to_string(icn_use);
        hgtxRangePushA(profiler_name.c_str());
    }

    constexpr int kNumBlocksPerSm = 1;
    // Bound of the shared, local-expert-indexed prefix-sum array in the overlap
    // combine kernel; must match the twin definition in the AOT launcher
    // (internode_ll_combine_aot_impl.cuh), which passes it as the kernel's `kSmemMaxLocalExperts`
    // template argument. It is NOT a cap on `num_experts`, and only the overlap
    // branch below turns it into a capacity (`* num_ranks`); the kernel re-checks
    // it with EP_DEVICE_ASSERT. Deliberately local to this function so dispatch
    // cannot pick it up by accident.
    constexpr int kNumMaxLocalExperts = 512;
    int num_warp_groups, num_warps_per_group, num_recv_per_sm, num_warps;
    // Expert capacity is branch-specific: the three launch configurations below
    // map experts onto blocks in three different ways, so each one sets its own
    // limit and the shared assert after the branch just enforces it. Seeded with
    // an impossible capacity so that a future branch which forgets to assign it
    // trips the assert instead of reading an indeterminate value.
    int max_supported_experts = -1;

    int dispatch_policy = LEGACY_DISPATCH_MASK_ADAPTIVE;

    // PTX named barriers only expose IDs 0..15 per CTA and id 0 is reserved for
    // `__syncthreads()`, so a block can host at most 15 warp groups
    // (`bar.sync warp_group_id + 1`). Only the baseline send/wait path derives a
    // barrier ID from `warp_group_id`; the other two branches below are unrelated
    // to it and must not borrow it as an expert capacity.
    constexpr int kNumMaxWarpGroups = 15;
    int maxWarps = 32;

    auto fits_experts = [&](int eff_sms, int warps) {
        int g = ceil_div(num_experts, eff_sms);
        if (g > kNumMaxWarpGroups) return false;
        const int wpg = warps / g;
        if (wpg < 1) return false;
        return ceil_div(num_experts, g) <= eff_sms;
    };

    if (overlap == true and phases == LOW_LATENCY_SEND_PHASE) {
        num_warp_groups = 1;
        num_warps_per_group = 32;
        num_recv_per_sm = ceil_div(num_combined_tokens, num_device_sms);
        EP_HOST_ASSERT(num_warp_groups > 0 and num_warps_per_group > 0 and num_recv_per_sm >= 0);
        num_warps = num_warp_groups * num_warps_per_group;
        dispatch_policy = LEGACY_DISPATCH_MASK_FULL;
        // This branch does NOT map one expert onto one warp group: the kernel walks
        // `valid_signal_idx` strided by the grid size (see the kOverlap send path in
        // internode_ll_combine.cuh), so a single block can serve arbitrarily many
        // experts and `num_experts <= num_device_sms * kNumMaxWarpGroups` is simply
        // the wrong invariant here. The real bound is the per-expert prefix-sum array
        // in shared memory, which is indexed by *local* expert id.
        max_supported_experts = kNumMaxLocalExperts * num_ranks;
    } else if (env.combine_token_balanced && !overlap) {
        // Token-balanced combine: control plane (wait/flag) decoupled from data plane.
        // Use full num_device_sms and blockDim=1024 (32 warps) so token-parallel sends
        // and the combine reduction use all SMs. Only the first
        // num_warp_groups warps participate in the wait phase; the rest are pure data warps.
        num_sms = num_device_sms;
        num_warp_groups = ceil_div(num_experts, num_sms);
        num_warp_groups = std::min(num_warp_groups, kNumMaxWarpGroups);
        num_warps_per_group = 1;  // control-plane uses 1 warp per expert slot
        num_warps = maxWarps;      // data plane uses full 32 warps
        // Optional overrides (only honored under combine_token_balanced=1).
        // Motivation: default grid=num_device_sms over-provisions for small
        // num_experts (e.g. 128exp on 39-SM leaves 7 idle blocks doing ctrl-plane
        // overhead only). Env-driven pinning lets us reclaim occupancy without
        // adding a new kernel path.
        if (env.combine_num_sms > 0) {
            num_sms = env.combine_num_sms;
            num_warp_groups = ceil_div(num_experts, num_sms);
            num_warp_groups = std::min(num_warp_groups, kNumMaxWarpGroups);
            EP_HOST_ASSERT(num_warp_groups > 0 && num_warp_groups <= 32 &&
                "DEEPEP_COMBINE_NUM_SMS override yields invalid num_warp_groups");
        }
        if (env.combine_num_warps > 0) {
            EP_HOST_ASSERT(env.combine_num_warps >= 1 && env.combine_num_warps <= 32 &&
                "DEEPEP_COMBINE_NUM_WARPS must be within [1, 32]");
            // The control plane sends one completion flag per task, with one warp
            // per task, so the block needs at least tasks_per_block warps. Assert
            // against the unclamped ceil_div(num_experts, num_sms) rather than
            // num_warp_groups, which is capped at kNumMaxWarpGroups and would be a
            // too-weak lower bound when experts far exceed num_sms.
            const int tasks_per_block = ceil_div(num_experts, num_sms);
            EP_HOST_ASSERT(env.combine_num_warps >= tasks_per_block &&
                "DEEPEP_COMBINE_NUM_WARPS must cover tasks_per_block=ceil(num_experts/num_sms) (one warp sends each task's completion flag)");
            num_warps = env.combine_num_warps;
        }
        num_recv_per_sm = ceil_div(num_combined_tokens, num_sms);
        EP_HOST_ASSERT(num_warp_groups > 0 and num_recv_per_sm >= 0);
        // Token-balanced requires tasks_per_block = ceil(num_experts/num_sms) <= WARP_SIZE
        // because each lane reads the layout of one task. Check the UNCLAMPED
        // ceil_div here: num_warp_groups was capped at kNumMaxWarpGroups above, so
        // asserting on it would silently pass whenever tasks_per_block exceeds the cap.
        EP_HOST_ASSERT(ceil_div(num_experts, num_sms) <= WARP_SIZE &&
            "Token-balanced combine: ceil(num_experts/num_sms) exceeds WARP_SIZE");
        // kNumMaxWarpGroups does not apply here. It is the count of usable PTX named
        // barrier IDs, and only the baseline send/wait paths derive a barrier ID from
        // warp_group_id; the token-balanced kernel never reads num_warp_groups.
        // Its backend-selected receive grid barrier needs no warp-group barrier ID. The real
        // bound is the per-block task fan-out asserted just above: one lane per task
        // in a WARP_SIZE-wide smem array, i.e. num_experts <= num_sms * WARP_SIZE.
        // Expressing it in the shared assert's terms makes that assert a no-op for
        // this branch, which is intentional -- the tighter check owns the constraint
        // and, unlike a num_device_sms-based bound, it stays correct when
        // DEEPEP_COMBINE_NUM_SMS overrides the grid.
        max_supported_experts = num_sms * WARP_SIZE;
    } else {
        const bool need_half = not fits_experts(num_device_sms, maxWarps);
        const bool half_warps = need_half and fits_experts(num_device_sms * 2, maxWarps / 2);
        if (half_warps) {
            maxWarps /= 2;
            num_device_sms *= 2;
        }
        num_warp_groups = ceil_div(num_experts, num_device_sms);
        num_warp_groups = std::min(num_warp_groups, kNumMaxWarpGroups);
        num_warps_per_group = maxWarps / num_warp_groups;
        num_recv_per_sm = ceil_div(num_combined_tokens, num_device_sms);
        EP_HOST_ASSERT(num_warp_groups > 0 and num_warps_per_group > 0 and num_recv_per_sm >= 0);

        num_warps = num_warp_groups * num_warps_per_group;
        if (overlap)
            num_sms = std::max(ceil_div(num_experts, num_warp_groups),
                    num_recv_per_sm == 0 ? 1 : ceil_div(num_combined_tokens, num_recv_per_sm));
        else
            num_sms = ceil_div(num_experts, num_warp_groups);
        // One expert per warp group, `num_sms` co-resident cooperative blocks: this is
        // the branch the device-derived capacity was written for. `num_device_sms` here
        // is already doubled when the half-warps path fired.
        max_supported_experts = num_device_sms * kNumMaxWarpGroups;
    }

    // Check workspace
    auto atomic_clean_flag = static_cast<int*>(workspace);
    auto atomic_finish_counter_per_expert = atomic_clean_flag + 1;
    EP_HOST_ASSERT((1 + num_experts) * sizeof(int) <= NUM_WORKSPACE_BYTES);
    // See dispatch_jit: capacity is derived from the device, not hard-coded. Unlike
    // dispatch there is no single formula, because combine has three launch shapes.
    // For the overlap branch the value is `kNumMaxLocalExperts * num_ranks`, which
    // (integer division) already implies `num_experts / num_ranks <= kNumMaxLocalExperts`,
    // i.e. the shared prefix-sum array is in range; the kernel re-checks that with
    // EP_DEVICE_ASSERT. The other two branches never touch that array, so they must
    // not be constrained by it.
    EP_HOST_ASSERT(num_experts <= max_supported_experts &&
        "num_experts exceeds this combine launch configuration's capacity");

    bool use_quant = use_fp8 or use_int8;
    bool icn_only = is_icn_only(icn_use);

    EP_HOST_ASSERT(!(use_quant && (!icn_only) && zero_copy) && "quant is unsupported when input tensor is in RDMA buffer(zero_copy under rdma)");

    // Determine num_blocks_per_sm based on disperse env (old arch < SM89)
    int num_blocks_per_sm = kNumBlocksPerSm;
    if (device_capability < 89 && env.disperse)
        num_blocks_per_sm = kNumBlocksPerSm * LL_LAUNCH_BOUNDS_HALF_CU_SCALE_FACTOR;

    // Determine effective quant_size for template
    int effective_quant_size = use_quant ? quant_size : 0;
    if (quant_size == hidden)
        effective_quant_size = 0;

    // JIT generate, build, and launch
    // The template num_topk is the sentinel 0 when the fallback is forced, which
    // makes the kernel read num_topk_rt at runtime instead. JIT can specialize any
    // num_topk, so this only exists to A/B the fallback receive path under
    // DEEPEP_USE_JIT=1 as well.
    LegacyCombineLLRuntime::Args args = {
        .use_fp8 = use_fp8, .use_int8 = use_int8,
        .hidden = hidden, .quant_size = effective_quant_size,
        .num_topk = env.combine_topk_fallback ? 0 : num_topk, .num_blocks_per_sm = num_blocks_per_sm,
        .num_max_local_experts = kNumMaxLocalExperts,
        .overlap = overlap, .icn_only = icn_only,
        .combine_token_balanced = env.combine_token_balanced,
        .enable_profiler = env.enable_profiler,
        .combined_x = combined_x, .rdma_recv_x = rdma_recv_x,
        .rdma_recv_flag = rdma_recv_flag, .rdma_send_x = rdma_send_x,
        .x = x, .topk_idx = topk_idx, .topk_weights = topk_weights,
        .src_info = src_info, .layout_range = layout_range,
        .packed_recv_count = packed_recv_count, .comp_signal = comp_signal,
        .block_m = block_m, .threshold = threshold,
        .combine_wait_recv_cost_stats = combine_wait_recv_cost_stats,
        .next_clean = next_clean, .num_next_clean_count = num_next_clean_count,
        .atomic_clean_flag = atomic_clean_flag,
        .atomic_finish_counter_per_expert = atomic_finish_counter_per_expert,
        .num_combined_tokens = num_combined_tokens, .hidden_rt = hidden,
        .num_max_dispatch_tokens_per_rank = num_max_dispatch_tokens_per_rank,
        .num_topk_rt = num_topk,
        .num_experts = num_experts, .rank = rank, .num_ranks = num_ranks,
        .num_warp_groups = num_warp_groups, .num_warps_per_group = num_warps_per_group,
        .phases = phases, .zero_copy = zero_copy, .round_scale = round_scale,
        .profiler_info = reinterpret_cast<volatile uintptr_t*>(profiler_info),
        // why: forward caller's stream so CUDA-graph capture / side-stream overlap
        // are honored (see comment in LegacyCombineLLRuntime::Args::stream).
        .stream = stream,
        .dispatch_policy = dispatch_policy,
        .num_sms_for_config = num_sms,
        .launch_args = jit::LaunchArgs(num_sms, num_warps * 32, 0, 1, true)
    };

    const auto code = LegacyCombineLLRuntime::generate(args);

    const auto runtime = jit::compiler->build("legacy_combine_ll", code, /*init_sailshmem=*/(kCompiledBackendKind == LEGACY_BACKEND_SAILSHMEM));
    LegacyCombineLLRuntime::launch(runtime, args);

    if (!env.disable_hgtx) {
        hgtxRangePop();
    }
}

// ============================================================================
// Top-level dispatcher: route between AOT and JIT implementations.
// AOT counterparts (dispatch_aot / combine_aot) live in internode_ll.cu and
// are linked into the same .so when enabled. JIT is the default;
// DEEPEP_USE_JIT=0 selects AOT when the build includes it.
// ============================================================================

#ifndef DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE
// Forward declarations for the AOT host launchers compiled into the same .so
// from internode_ll.cu. They are present whenever DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE
// is NOT defined at build time.
void dispatch_aot(void* packed_recv_x, void* packed_recv_x_scales,
                  int64_t* packed_recv_src_info, int64_t* packed_recv_layout_range,
                  int* packed_recv_count,
                  int* cumulative_local_expert_recv_stats,
                  int64_t* dispatch_wait_recv_cost_stats,
                  void* rdma_recv_x, int64_t* rdma_recv_count, void* rdma_x,
                  const void* x, const int64_t* topk_idx,
                  int64_t* next_clean, int num_next_clean_count,
                  int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
                  int num_topk, int num_experts, int rank, int num_ranks,
                  bool use_fp8, bool round_scale, bool use_ue8m0, bool use_mxfp4,
                  void* workspace, int num_device_sms, hggcStream_t stream,
                  int phases, bool use_int8, int quant_size,
                  int device_capability, uintptr_t* profiler_info, int icn_use, bool mxfp4_scale_row_major);

void combine_aot(void* combined_x,
                 void* rdma_recv_x, int64_t* rdma_recv_flag, void* rdma_send_x,
                 const void* x, const int64_t* topk_idx, const float* topk_weights,
                 const int64_t* src_info, const int64_t* layout_range,
                 bool overlap, int* packed_recv_count, int* comp_signal, int block_m, int threshold,
                 int64_t* combine_wait_recv_cost_stats,
                 int64_t* next_clean, int num_next_clean_count,
                 int num_combined_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
                 int num_topk, int num_experts, int rank, int num_ranks,
                 void* workspace, int num_device_sms, int num_sms, hggcStream_t stream,
                 int phases, bool zero_copy, bool use_fp8, bool round_scale, bool use_int8,
                 int quant_size, int device_capability, uintptr_t* profiler_info, int icn_use);
#endif // DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE

// Defaults to JIT when DEEPEP_USE_JIT is unset or empty.
// The result is cached on first call; toggling the env var at runtime has no effect.
// When DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE is defined at build time, the AOT
// host launchers for dispatch/combine are not linked, so we must always take the
// JIT path regardless of the env var.
static bool legacy_ll_use_jit() {
#ifdef DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE
    return true;
#else
    static const bool cached = []() {
        const char* v = std::getenv("DEEPEP_USE_JIT");
        if (v == nullptr || v[0] == '\0') return true;
        // Accept "1", "true", "yes", "on" (case-insensitive); anything else (incl. "0") is false.
        std::string s(v);
        for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s == "1" || s == "true" || s == "yes" || s == "on";
    }();
    return cached;
#endif
}

void dispatch(void* packed_recv_x, void* packed_recv_x_scales,
              int64_t* packed_recv_src_info, int64_t* packed_recv_layout_range,
              int* packed_recv_count,
              int* cumulative_local_expert_recv_stats,
              int64_t* dispatch_wait_recv_cost_stats,
              void* rdma_recv_x, int64_t* rdma_recv_count, void* rdma_x,
              const void* x, const int64_t* topk_idx,
              int64_t* next_clean, int num_next_clean_count,
              int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
              int num_topk, int num_experts, int rank, int num_ranks,
              bool use_fp8, bool round_scale, bool use_ue8m0, bool use_mxfp4,
              void* workspace, int num_device_sms, hggcStream_t stream,
              int phases, bool use_int8, int quant_size,
              int device_capability, uintptr_t* profiler_info, int icn_use, bool mxfp4_scale_row_major) {
    if (legacy_ll_use_jit()) {
        dispatch_jit(packed_recv_x, packed_recv_x_scales,
                     packed_recv_src_info, packed_recv_layout_range, packed_recv_count,
                     cumulative_local_expert_recv_stats, dispatch_wait_recv_cost_stats,
                     rdma_recv_x, rdma_recv_count, rdma_x,
                     x, topk_idx, next_clean, num_next_clean_count,
                     num_tokens, hidden, num_max_dispatch_tokens_per_rank,
                     num_topk, num_experts, rank, num_ranks,
                     use_fp8, round_scale, use_ue8m0, use_mxfp4,
                     workspace, num_device_sms, stream,
                     phases, use_int8, quant_size,
                     device_capability, profiler_info, icn_use, mxfp4_scale_row_major);
    }
#ifndef DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE
    else {
        dispatch_aot(packed_recv_x, packed_recv_x_scales,
                     packed_recv_src_info, packed_recv_layout_range, packed_recv_count,
                     cumulative_local_expert_recv_stats, dispatch_wait_recv_cost_stats,
                     rdma_recv_x, rdma_recv_count, rdma_x,
                     x, topk_idx, next_clean, num_next_clean_count,
                     num_tokens, hidden, num_max_dispatch_tokens_per_rank,
                     num_topk, num_experts, rank, num_ranks,
                     use_fp8, round_scale, use_ue8m0, use_mxfp4,
                     workspace, num_device_sms, stream,
                     phases, use_int8, quant_size,
                     device_capability, profiler_info, icn_use, mxfp4_scale_row_major);
    }
#endif // DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE
}

void combine(void* combined_x,
             void* rdma_recv_x, int64_t* rdma_recv_flag, void* rdma_send_x,
             const void* x, const int64_t* topk_idx, const float* topk_weights,
             const int64_t* src_info, const int64_t* layout_range,
             bool overlap, int* packed_recv_count, int* comp_signal, int block_m, int threshold,
             int64_t* combine_wait_recv_cost_stats,
             int64_t* next_clean, int num_next_clean_count,
             int num_combined_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
             int num_topk, int num_experts, int rank, int num_ranks,
             void* workspace, int num_device_sms, int num_sms, hggcStream_t stream,
             int phases, bool zero_copy, bool use_fp8, bool round_scale, bool use_int8,
             int quant_size, int device_capability, uintptr_t* profiler_info, int icn_use) {
    if (legacy_ll_use_jit()) {
        combine_jit(combined_x, rdma_recv_x, rdma_recv_flag, rdma_send_x,
                    x, topk_idx, topk_weights, src_info, layout_range,
                    overlap, packed_recv_count, comp_signal, block_m, threshold,
                    combine_wait_recv_cost_stats,
                    next_clean, num_next_clean_count,
                    num_combined_tokens, hidden, num_max_dispatch_tokens_per_rank,
                    num_topk, num_experts, rank, num_ranks,
                    workspace, num_device_sms, num_sms, stream,
                    phases, zero_copy, use_fp8, round_scale, use_int8,
                    quant_size, device_capability, profiler_info, icn_use);
    }
#ifndef DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE
    else {
        combine_aot(combined_x, rdma_recv_x, rdma_recv_flag, rdma_send_x,
                    x, topk_idx, topk_weights, src_info, layout_range,
                    overlap, packed_recv_count, comp_signal, block_m, threshold,
                    combine_wait_recv_cost_stats,
                    next_clean, num_next_clean_count,
                    num_combined_tokens, hidden, num_max_dispatch_tokens_per_rank,
                    num_topk, num_experts, rank, num_ranks,
                    workspace, num_device_sms, num_sms, stream,
                    phases, zero_copy, use_fp8, round_scale, use_int8,
                    quant_size, device_capability, profiler_info, icn_use);
    }
#endif // DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE
}

} // namespace internode_ll
} // namespace deep_ep::legacy
