// ============================================================================
// internode_ll dispatch AOT instantiation for the multi-slot send mapping
// (kMultiSlotTopK = true), i.e. a warp serves slots {warp_id, warp_id +
// num_warps, ...} with a warp-strided loop.
//
// Only geometries with num_topk > num_warps need this, e.g. under the halved
// 16-warp budget (device_capability >= 89) where num_warps = g * (16 / g) can
// drop below num_topk. Without this object such a launch would have to be
// rejected outright.
//
// It is a separate translation unit rather than a second branch inside
// internode_ll_dispatch_aot.cu because the two instantiate the whole
// `dispatch<...>` hidden x quant_size family each, and that object is already
// the slowest of the build; separate objects let ninja compile them
// concurrently. The shared host-side launcher lives in
// internode_ll_dispatch_aot_impl.cuh.
// ============================================================================

#include "internode_ll_dispatch_aot_impl.cuh"

#if !defined(DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE)

namespace deep_ep::legacy {

namespace internode_ll {

void dispatch_aot_multi_slot(DEEPEP_LL_DISPATCH_AOT_PARAMS) {
    dispatch_aot_impl<true>(DEEPEP_LL_DISPATCH_AOT_ARGS);
}

} // namespace internode_ll

} // namespace deep_ep::legacy

#endif // !DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE
