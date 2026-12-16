#pragma once

// Make CLion HGGC indexing work
#ifdef __CLION_IDE__
#define __HGGC_ARCH__ 150
#define __HGGCCC_RDC__
#define __HGGCCC__
#endif

// Remove Torch restrictions
#ifdef __HGGC_NO_HALF_CONVERSIONS__
#undef __HGGC_NO_HALF_CONVERSIONS__
#endif
#ifdef __HGGC_NO_HALF_OPERATORS__
#undef __HGGC_NO_HALF_OPERATORS__
#endif
#ifdef __HGGC_NO_HALF2_OPERATORS__
#undef __HGGC_NO_HALF2_OPERATORS__
#endif
#ifdef __HGGC_NO_BFLOAT16_CONVERSIONS__
#undef __HGGC_NO_BFLOAT16_CONVERSIONS__
#endif
#ifdef __HGGC_NO_BFLOAT162_OPERATORS__
#undef __HGGC_NO_BFLOAT162_OPERATORS__
#endif

#include <cstdint>
#include <deep_ep/common/backend_capabilities.cuh>
#include <hggc_bf16.h>
#include <hggc_runtime.h>

#if 1
#include <hggc_fp8.h>
#else
// Fallback FP8 storage types
#define __HG_E4M3 0
#define __HG_E5M2 1
typedef int __hg_fp8_interpretation_t;
typedef int __hg_fp8x4_e4m3;
typedef uint8_t __hg_fp8_storage_t;
#endif

// Compatibility: 256 bits LD/ST instructions
#if defined(HGGCRT_VERSION) and HGGCRT_VERSION >= 13000
using longlong4_t = longlong4_32a;
#define make_longlong4_t make_longlong4_32a
#else
struct alignas(32) longlong4_t { long long x, y, z, w; };
__device__ __forceinline__ longlong4_t make_longlong4_t(
    const long long& x, const long long& y, const long long& z, const long long& w) {
    return {x, y, z, w};
}
#endif

#ifndef EP_NUM_TOPK_IDX_BITS
#define EP_NUM_TOPK_IDX_BITS 64
#endif

namespace deep_ep {


template <int kNumBits> struct int_with_bits;
template <> struct int_with_bits<8>  { using type = int8_t;  };
template <> struct int_with_bits<16> { using type = int16_t; };
template <> struct int_with_bits<32> { using type = int32_t; };
template <> struct int_with_bits<64> { using type = int64_t; };

using topk_idx_t = int_with_bits<EP_NUM_TOPK_IDX_BITS>::type;

union sf_pack_t {
    float fp32;
    int ue8m0x4;
};

constexpr int kNumTMAAlignedBytes = 16;
constexpr int kNumAlignedSFPacks = 16 / sizeof(sf_pack_t);

// Shared alignment and capacity constraints; each layout separately satisfies
// the PPU bulk 512-byte constraint.
constexpr int kNumTMAAlignmentBytes = 32;
constexpr int kNumRDMAAlignmentBytes = 64;
constexpr int kNumAllocationAlignmentBytes = 2 * 1024 * 1024;
static_assert(kNumRDMAAlignmentBytes % kNumTMAAlignmentBytes == 0);
static_assert(kNumAllocationAlignmentBytes % kNumRDMAAlignmentBytes == 0);
constexpr int kNumMaxRanks = 1024;
constexpr int kNumMaxRDMARanks = kNumMaxRanks;
constexpr int kNumMaxNVLRanks = kNumMaxRanks;
constexpr int kNumMaxScaleoutRanks = kNumMaxRanks;
constexpr int kNumMaxScaleupRanks = kNumMaxRanks;
constexpr int kNumMaxContexts = 8;
constexpr int kNumMaxQPs = 1024;
constexpr int kDefaultQPDepth = 1024;
constexpr int kNumMaxSignalBytes = 16 * 1024 * 1024;
constexpr int kNumMaxChannels = 1280;

} // namespace deep_ep
