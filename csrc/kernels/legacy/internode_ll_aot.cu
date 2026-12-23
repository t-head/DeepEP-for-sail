// ============================================================================
// internode_ll AOT: dispatch and combine selection.
//
// The heavy AOT template families used to live here, which made this single
// object the critical path of the whole wheel build (391.7s of a 428s build,
// with 27 of 32 CI cores idle). They now compile as independent objects:
//   - dispatch_aot single slot -> internode_ll_dispatch_aot.cu
//   - dispatch_aot multi slot  -> internode_ll_dispatch_aot_multislot.cu
//   - combine_aot per num_topk -> internode_ll_combine_aot_topk{4,6,7,8,10,11,16}.cu
//   - combine_aot fallback     -> internode_ll_combine_aot_topk_dynamic.cu
// The num_topk switch that combine_aot used to perform inside its own launcher
// body now happens here, before dispatching into the per-num_topk entry point,
// and so does the dispatch send-mapping choice between the two dispatch objects.
// A num_topk with no static entry point lands in the fallback object, which
// takes num_topk at runtime.
// ============================================================================

#include <deep_ep/legacy/common/configs.cuh>
#include "launch.cuh"

#include "internode_ll_combine_aot.cuh"
#include "internode_ll_dispatch_aot.cuh"
#include "backend.cuh"

namespace deep_ep::legacy {

namespace internode_ll {

// ============================================================================
// dispatch_aot / combine_aot: route to the specialized translation units
// ============================================================================
#if !defined(DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE)
void dispatch_aot(DEEPEP_LL_DISPATCH_AOT_PARAMS) {
    // The send phase maps top-k slots onto warps. One warp per slot is both
    // cheaper and the only mapping the pre-num_topk-16 kernel had, but it needs
    // at least num_topk warps; when the geometry cannot provide them a warp has
    // to serve several slots, which is a different instantiation because the
    // warp-strided loop costs stack frame and object size unconditionally (see
    // internode_ll_dispatch.cuh).
    //
    // Architectures with device_capability < 89 keep the 32-warp budget (num_warps in
    // 22..32), so num_topk <= 22 always picks the single-slot object. On device_capability >= 89
    // with the halved 16-warp budget, num_warps = g * (16 / g) can drop below num_topk,
    // routing to the multi-slot object.
    const bool icn_only = is_icn_only(icn_use);
    const bool dispatch_token_balanced = getKernelEnvCache().use_dispatch_token_balanced(icn_only);
    const auto geo = dispatch_launch_geometry(num_experts, num_tokens, num_device_sms,
                                              device_capability, dispatch_token_balanced,
                                              num_topk, num_ranks, icn_only);
    if (num_topk <= geo.num_warps)
        dispatch_aot_single_slot(DEEPEP_LL_DISPATCH_AOT_ARGS);
    else
        dispatch_aot_multi_slot(DEEPEP_LL_DISPATCH_AOT_ARGS);
}

void combine_aot(DEEPEP_LL_COMBINE_AOT_PARAMS) {
    // DEEPEP_COMBINE_TOPK_FALLBACK=1 forces the runtime-num_topk kernel even when a
    // static entry point exists, so the fallback can be compared against the static
    // path at the same num_topk. Off by default.
    if (getKernelEnvCache().combine_topk_fallback) {
        combine_aot_topk_dynamic(DEEPEP_LL_COMBINE_AOT_ARGS);
        return;
    }
    switch (num_topk) {
        case 4:  combine_aot_topk4(DEEPEP_LL_COMBINE_AOT_ARGS);  break;
        case 6:  combine_aot_topk6(DEEPEP_LL_COMBINE_AOT_ARGS);  break;
        case 7:  combine_aot_topk7(DEEPEP_LL_COMBINE_AOT_ARGS);  break;
        case 8:  combine_aot_topk8(DEEPEP_LL_COMBINE_AOT_ARGS);  break;
        case 10: combine_aot_topk10(DEEPEP_LL_COMBINE_AOT_ARGS); break;
        case 11: combine_aot_topk11(DEEPEP_LL_COMBINE_AOT_ARGS); break;
        case 16: combine_aot_topk16(DEEPEP_LL_COMBINE_AOT_ARGS); break;
        // Any other num_topk: the runtime-num_topk kernel rather than a hard
        // failure. Slower than a static instantiation, but functional, so a new
        // model shape no longer needs a rebuild with an added case above.
        default: combine_aot_topk_dynamic(DEEPEP_LL_COMBINE_AOT_ARGS); break;
    }
}
#endif // !DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE

} // namespace internode_ll

} // namespace deep_ep::legacy
