// ============================================================================
// internode_ll dispatch AOT instantiation for the single-slot send mapping
// (kMultiSlotTopK = false), i.e. exactly one warp per top-k slot.
//
// This is the hot path: every geometry with num_topk <= num_warps lands here
// (all 32-warp geometries for num_topk <= 22, plus halved 16-warp geometries
// whenever num_topk fits). Keeping the warp-strided loop out of this instantiation
// avoids register spills on the common single-slot path; see internode_ll_dispatch.cuh.
//
// The shared host-side launcher lives in internode_ll_dispatch_aot_impl.cuh,
// and the runtime choice between this object and the multi-slot one is made in
// internode_ll_aot.cu.
// ============================================================================

#include "internode_ll_dispatch_aot_impl.cuh"

#if !defined(DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE)

namespace deep_ep::legacy {

namespace internode_ll {

void dispatch_aot_single_slot(DEEPEP_LL_DISPATCH_AOT_PARAMS) {
    dispatch_aot_impl<false>(DEEPEP_LL_DISPATCH_AOT_ARGS);
}

} // namespace internode_ll

} // namespace deep_ep::legacy

#endif // !DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE
