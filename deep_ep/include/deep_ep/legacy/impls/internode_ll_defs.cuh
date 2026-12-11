#pragma once

#include <deep_ep/legacy/common/configs.cuh>
#ifndef DEEPEP_LEGACY_BACKEND_GIN
#include <deep_ep/legacy/common/ibgda_device.cuh>
#endif
#include <deep_ep/legacy/common/profiler.cuh>

#if defined(DEEPEP_USE_SDK_2V3)
#include <sail/cooperative_groups.h>
namespace cg = sail::cooperative_groups;
#else
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#endif
#include <hggc_fp8.h>

namespace deep_ep::legacy {

namespace internode_ll {

#define QUANT_SIZE_CHANNEL   0
#define QUANT_SIZE_GROUP_32  32
#define QUANT_SIZE_GROUP_128 128
#define QUANT_SIZE_GROUP_512 512

// Maximum top-k the legacy low-latency combine supports. Both the static
// per-num_topk kernels (their register-resident reg_topk arrays) and the
// runtime-num_topk fallback are bounded by this; the host asserts num_topk
// against it before launch. Use this instead of a bare literal 32.
constexpr int kNumMaxTopK = 32;

template <bool kUseFP8, bool kUseINT8>
struct SelectType;

template <>
struct SelectType<false, false> {
    using type = ppu_bfloat16;
};

template <>
struct SelectType<true, false> {
    using type = __hg_fp8_e4m3;
};

template <>
struct SelectType<false, true> {
    using type = int8_t;
};

inline __device__ void sync_warps(int nthreads, int id) {
    if (nthreads == blockDim.x) {
        __syncthreads();
    } else if (nthreads == 32) {
        __syncwarp();
    } else {
        asm volatile ("ppu.bar.sync %0, %1;" :: "r"(id), "r"(nthreads));
    }
}


#if defined(HGGC_VERSION) && HGGC_VERSION >= 12080
__device__ __forceinline__ __hg_fp8_storage_t cvt_float2_to_fp4x2(float2 val) {
        unsigned short storage;
        asm("{ .reg .b8 __$temp1;                                 \n"
            " ppu.cvt.rtte.satfinite.e2m1x2.f32 __$temp1, %2, %1; \n"
            " ppu.mov.b16 %0, {__$temp1, 0};}\n"
            : "=h"(storage)
            : "f"(val.x), "f"(val.y));
        return (__hg_fp8_storage_t)storage;
}
#endif


} // namespace internode_ll

} // namespace deep_ep::legacy
