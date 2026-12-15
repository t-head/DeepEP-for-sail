#pragma once

// ============================================================================
// internode_ll dispatch AOT: declarations only.
//
// dispatch_aot() (see internode_ll_aot.cu) is a thin runtime switch on the
// launch geometry that forwards into one of the two entry points below. Each
// one is defined in its own translation unit so that the heavy `dispatch<...>`
// template instantiations compile in parallel:
//
//   kMultiSlotTopK = false -> internode_ll_dispatch_aot.cu
//   kMultiSlotTopK = true  -> internode_ll_dispatch_aot_multislot.cu
//
// The shared host-side launcher lives in internode_ll_dispatch_aot_impl.cuh.
// This mirrors what combine already does over its num_topk dimension; see
// internode_ll_combine_aot.cuh for the compile-time rationale.
//
// Why two objects instead of one kernel with a runtime branch: the warp-strided
// top-k send loop costs stack frame and object size even when it executes a
// single iteration, and the frame is sized for the worst path, so a runtime `if`
// cannot recover it. See internode_ll_dispatch.cuh.
//
// This header is deliberately cheap to parse so that the dispatcher TU does not
// pay for internode_ll_dispatch.cuh.
// ============================================================================

#include <deep_ep/legacy/common/configs.cuh>

#include <algorithm>

// The parameter list is long and must stay byte-identical across the shared
// implementation, the two entry points and the thin runtime dispatcher in
// internode_ll_aot.cu. Keep it in one place.
#define DEEPEP_LL_DISPATCH_AOT_PARAMS \
    void* packed_recv_x, void* packed_recv_x_scales, \
    int64_t* packed_recv_src_info, int64_t* packed_recv_layout_range, \
    int* packed_recv_count, \
    int* cumulative_local_expert_recv_stats, \
    int64_t* dispatch_wait_recv_cost_stats, \
    void* rdma_recv_x, int64_t* rdma_recv_count, void* rdma_x, \
    const void* x, const int64_t* topk_idx, \
    int64_t* next_clean, int num_next_clean_count, \
    int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank, \
    int num_topk, int num_experts, int rank, int num_ranks, \
    bool use_fp8, bool round_scale, bool use_ue8m0, bool use_mxfp4, \
    void* workspace, int num_device_sms, hggcStream_t stream, \
    int phases, bool use_int8, int quant_size, \
    int device_capability, uintptr_t* profiler_info, int icn_use, bool mxfp4_scale_row_major

#define DEEPEP_LL_DISPATCH_AOT_ARGS \
    packed_recv_x, packed_recv_x_scales, \
    packed_recv_src_info, packed_recv_layout_range, \
    packed_recv_count, \
    cumulative_local_expert_recv_stats, \
    dispatch_wait_recv_cost_stats, \
    rdma_recv_x, rdma_recv_count, rdma_x, \
    x, topk_idx, \
    next_clean, num_next_clean_count, \
    num_tokens, hidden, num_max_dispatch_tokens_per_rank, \
    num_topk, num_experts, rank, num_ranks, \
    use_fp8, round_scale, use_ue8m0, use_mxfp4, \
    workspace, num_device_sms, stream, \
    phases, use_int8, quant_size, \
    device_capability, profiler_info, icn_use, mxfp4_scale_row_major

namespace deep_ep::legacy {

namespace internode_ll {

// Count of usable PTX named barriers: barrier 0 is reserved for
// __syncthreads(), leaving ids 1..15 for per-warp-group syncs in non-TB mode.
constexpr int kNumMaxNamedBarrierGroups = 15;

// Integer ceil division. Spelled out locally rather than using utils.cuh's
// ceil_div so this header stays free of that header's device intrinsics; see the
// note in configs.cuh about keeping host translation units cheap.
inline int dispatch_ceil_div(int a, int b) { return (a + b - 1) / b; }

// Launch geometry of the dispatch kernel. Computed identically by the runtime
// dispatcher (which needs num_warps to pick an entry point) and by the shared
// launcher (which needs the whole thing), so it lives here rather than being
// derived twice.
struct DispatchLaunchGeometry {
    int num_device_sms;       // effective count; doubled when the warp budget is halved
    int num_warp_groups;
    int num_warps_per_group;
    int num_warps;
    int num_sms;
    // Expert capacity is a property of the device, not a hard-coded constant: the
    // kernel is launched cooperatively with num_sms co-resident blocks, each of
    // which can host at most one warp group per usable named barrier.
    int max_supported_experts;
};

inline DispatchLaunchGeometry dispatch_launch_geometry(int num_experts, int num_tokens,
                                                      int num_device_sms, int device_capability,
                                                      bool token_balanced, int num_topk,
                                                      int num_ranks, bool icn_only) {
    if (token_balanced) {
        // Token-balanced receive uses CTA barriers rather than per-group named barriers,
        // so one CTA can serve up to WARP_SIZE (32) tasks on any architecture.
        // On architectures supporting 2 co-resident 16-warp CTAs/SM (device_capability >= 89),
        // split each SM into 2 CTAs when concurrency benefits (more tokens or ranks than SMs,
        // or multi-node RDMA where smaller per-CTA wait sets reduce head-of-line blocking),
        // provided each CTA fits its tasks and single-slot top-k warps (leaving at least one
        // spare warp for next-token quantization overlap when a CTA handles multiple tokens).
        constexpr int kNumWarps = 32;
        constexpr int kHalfWarps = kNumWarps / 2;
        if (device_capability >= 89) {
            const int half_eff_sms = num_device_sms * 2;
            const int half_groups = dispatch_ceil_div(num_experts, half_eff_sms);
            // Split each SM into 2 x 16-warp CTAs when there are multiple tokens per SM,
            // when num_ranks exceeds 2x SMs (num_ranks > half_eff_sms),
            // or on multi-node RDMA where smaller per-CTA QP wait sets reduce arrival skew.
            const bool want_more_ctas = (num_tokens > num_device_sms) or
                                        (num_ranks > half_eff_sms) or
                                        (not icn_only);
            const bool needs_spare_quant_warp = (num_tokens > half_eff_sms);
            const bool topk_fits = needs_spare_quant_warp ? (num_topk < kHalfWarps)
                                                          : (num_topk <= kHalfWarps);
            if (want_more_ctas and topk_fits and half_groups <= kHalfWarps) {
                return {half_eff_sms, half_groups, 1, kHalfWarps, half_eff_sms, half_eff_sms * kHalfWarps};
            }
        }
        return {num_device_sms, dispatch_ceil_div(num_experts, num_device_sms),
                1, kNumWarps, num_device_sms, num_device_sms * kNumWarps};
    }
    // Count of usable PTX named barriers: barrier 0 is reserved for
    // __syncthreads(), leaving ids 1..15 for the per-warp-group syncs.
    constexpr int kNumMaxWarpGroups = kNumMaxNamedBarrierGroups;

    int max_warps = 32;
    auto fits_experts = [&](int eff_sms, int warps) {
        const int g = dispatch_ceil_div(num_experts, eff_sms);
        if (g > kNumMaxWarpGroups) return false;
        if (warps / g < 1) return false;
        return dispatch_ceil_div(num_experts, g) <= eff_sms;
    };
    const bool want_half = (num_tokens > num_device_sms and device_capability >= 89);
    const bool need_half = not fits_experts(num_device_sms, max_warps);
    const bool half_warps = ((want_half or need_half)
                          and device_capability >= 89
                          and fits_experts(num_device_sms * 2, max_warps / 2));
    if (half_warps) {
        max_warps /= 2;
        num_device_sms *= 2;
    }

    DispatchLaunchGeometry geo{};
    geo.num_device_sms = num_device_sms;
    geo.num_warp_groups = std::min(dispatch_ceil_div(num_experts, num_device_sms), kNumMaxWarpGroups);
    geo.num_warps_per_group = geo.num_warp_groups > 0 ? max_warps / geo.num_warp_groups : 0;
    geo.num_warps = geo.num_warp_groups * geo.num_warps_per_group;
    geo.num_sms = geo.num_warp_groups > 0 ? dispatch_ceil_div(num_experts, geo.num_warp_groups) : 0;
    geo.max_supported_experts = num_device_sms * kNumMaxWarpGroups;
    return geo;
}

#if !defined(DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE)

// Entry points, one translation unit each. `single_slot` maps exactly one warp
// to one top-k slot and requires num_topk <= num_warps; `multi_slot` walks the
// slots with a warp-strided loop and has no such requirement.
void dispatch_aot_single_slot(DEEPEP_LL_DISPATCH_AOT_PARAMS);
void dispatch_aot_multi_slot(DEEPEP_LL_DISPATCH_AOT_PARAMS);

#endif // !DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE

} // namespace internode_ll

} // namespace deep_ep::legacy
