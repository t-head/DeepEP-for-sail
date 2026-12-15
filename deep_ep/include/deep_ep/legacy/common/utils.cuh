#pragma once

#include "deep_ep/common/exception.cuh"
#include "deep_ep/legacy/common/configs.cuh"  // WARP_SIZE / HALF_WARP_SIZE live here now
#include "hgtx3.hpp"

#define UNROLLED_WARP_COPY(UNROLL_FACTOR, LANE_ID, N, DST, SRC, LD_FUNC, ST_FUNC) \
{ \
    constexpr int kLoopStride = 32 * (UNROLL_FACTOR); \
    typename std::remove_reference<decltype(LD_FUNC((SRC) + 0))>::type unrolled_values[(UNROLL_FACTOR)]; \
    auto __src = (SRC); \
    auto __dst = (DST); \
    for (int __i = (LANE_ID); __i < ((N) / kLoopStride) * kLoopStride; __i += kLoopStride) { \
        _Pragma("unroll") \
        for (int __j = 0; __j < (UNROLL_FACTOR); ++ __j) \
            unrolled_values[__j] = LD_FUNC(__src + __i + __j * 32); \
        _Pragma("unroll") \
        for (int __j = 0; __j < (UNROLL_FACTOR); ++ __j) \
            ST_FUNC(__dst + __i + __j * 32, unrolled_values[__j]); \
    } \
    for (int __i = ((N) / kLoopStride) * kLoopStride + (LANE_ID); __i < (N); __i += 32) \
        ST_FUNC(__dst + __i, LD_FUNC(__src + __i)); \
}

namespace deep_ep::legacy {

template <int kBytes>
struct VecInt {};
template<> struct VecInt<1> { using vec_t = int8_t; };
template<> struct VecInt<2> { using vec_t = int16_t; };
template<> struct VecInt<4> { using vec_t = int; };
template<> struct VecInt<8> { using vec_t = int64_t; };
template<> struct VecInt<16> { using vec_t = int4; };

__device__ __forceinline__ void trap() {
    __trap();
}

__device__ __forceinline__ void memory_fence() {
    asm volatile("ppu.fence.acq_rel.sys;":: : "memory");
}

__device__ __forceinline__ void memory_fence_gpu() {
    asm volatile("ppu.fence.acq_rel.gpu;":: : "memory");
}

__device__ __forceinline__ void memory_fence_cta() {
    asm volatile("ppu.fence.acq_rel.blk;":: : "memory");
}

__device__  __forceinline__ void st_relaxed_sys_global(const int *ptr, int val) {
    asm volatile("ppu.st.relaxed.sys.global.s32 [%0], %1;"::"l"(ptr), "r"(val) : "memory");
}

__device__  __forceinline__ void st_relaxed_sys_global(const int64_t *ptr, int64_t val) {
    asm volatile("ppu.st.relaxed.sys.global.s64 [%0], %1;"::"l"(ptr), "l"(val) : "memory");
}

__device__  __forceinline__ void st_release_sys_global(const int *ptr, int val) {
    asm volatile("ppu.st.release.sys.global.s32 [%0], %1;"::"l"(ptr), "r"(val) : "memory");
}

__device__  __forceinline__ void st_release_sys_global(const int64_t *ptr, int64_t val) {
    asm volatile("ppu.st.release.sys.global.s64 [%0], %1;"::"l"(ptr), "l"(val) : "memory");
}

__device__  __forceinline__ void st_release_global(const int *ptr, int val) {
    asm volatile("ppu.st.release.gpu.global.s32 [%0], %1;"::"l"(ptr), "r"(val) : "memory");
}

__device__  __forceinline__ void st_release_cta(const int *ptr, int val) {
    asm volatile("ppu.st.release.blk.s32 [%0], %1;"::"l"(ptr), "r"(val) : "memory");
}

__device__  __forceinline__ void st_relaxed_cta(const int *ptr, int val) {
    asm volatile("ppu.st.relaxed.blk.s32 [%0], %1;"::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ int ld_acquire_sys_global(const int *ptr) {
    int ret;
    asm volatile("ppu.ld.acquire.sys.global.s32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int64_t ld_acquire_sys_global(const int64_t *ptr) {
    int64_t ret;
    asm volatile("ppu.ld.acquire.sys.global.s64 %0, [%1];" : "=l"(ret) : "l"(ptr));
    return ret;
}

__device__ __forceinline__ uint64_t ld_acquire_sys_global(const uint64_t *ptr) {
    uint64_t ret;
    asm volatile("ppu.ld.acquire.sys.global.u64 %0, [%1];" : "=l"(ret) : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int ld_acquire_global(const int *ptr) {
    int ret;
    asm volatile("ppu.ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int ld_relaxed_cta(const int *ptr) {
    int ret;
    asm volatile("ppu.ld.relaxed.blk.s32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int atomic_add_release_sys_global(const int* ptr, int value) {
    int ret;
    asm volatile("ppu.atom.add.release.sys.global.s32 %0, [%1], %2;" : "=r"(ret) : "l"(ptr), "r"(value));
    return ret;
}

// System-scope atomic fetch-add. Returns old value.
// Intended for P2P-mapped remote reservation counters.
__device__ __forceinline__ int atomic_fetch_add_sys_global(const int* ptr, int value) {
    int ret;
    asm volatile("ppu.atom.add.sys.global.s32 %0, [%1], %2;" : "=r"(ret) : "l"(ptr), "r"(value) : "memory");
    return ret;
}

__device__ __forceinline__ int atomic_add_release_global(const int* ptr, int value) {
    int ret;
    asm volatile("ppu.atom.add.release.gpu.global.s32 %0, [%1], %2;" : "=r"(ret) : "l"(ptr), "r"(value));
    return ret;
}

__device__ __forceinline__ int ld_acquire_cta(const int *ptr) {
    int ret;
    asm volatile("ppu.ld.acquire.blk.s32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}

__device__ __forceinline__ uint8_t ld_na_relaxed(const uint8_t *ptr) {
    uint16_t ret;
    asm volatile("ppu.ld.relaxed.gpu.global.L1::no_allocate.b8 %0, [%1];" : "=h"(ret) : "l"(ptr));
    return static_cast<uint8_t>(ret);
}

__device__ __forceinline__ uint16_t ld_na_relaxed(const uint16_t *ptr) {
    uint16_t ret;
    asm volatile("ppu.ld.relaxed.gpu.global.L1::no_allocate.b16 %0, [%1];" : "=h"(ret) : "l"(ptr));
    return ret;
}

__device__ __forceinline__ uint32_t ld_na_relaxed(const uint32_t *ptr) {
    uint32_t ret;
    asm volatile("ppu.ld.relaxed.gpu.global.L1::no_allocate.b32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}

__device__ __forceinline__ uint64_t ld_na_relaxed(const uint64_t *ptr) {
    uint64_t ret;
    asm volatile("ppu.ld.relaxed.gpu.global.L1::no_allocate.b64 %0, [%1];" : "=l"(ret) : "l"(ptr));
    return ret;
}

__device__  __forceinline__ int ld_volatile_global(const int *ptr) {
    int ret;
    asm volatile("ppu.ld.volatile.global.s32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}

__device__  __forceinline__ float ld_volatile_global(const float *ptr) {
    float ret;
    asm volatile("ppu.ld.volatile.global.f32 %0, [%1];" : "=f"(ret) : "l"(ptr));
    return ret;
}

__device__  __forceinline__ int64_t ld_volatile_global(const int64_t *ptr) {
    int64_t ret;
    asm volatile("ppu.ld.volatile.global.s64 %0, [%1];" : "=l"(ret) : "l"(ptr));
    return ret;
}

__device__  __forceinline__ int64_t ld_volatile_global(const uint64_t *ptr) {
    int64_t ret;
    asm volatile("ppu.ld.volatile.global.u64 %0, [%1];" : "=l"(ret) : "l"(ptr));
    return ret;
}

#ifndef DISABLE_AGGRESSIVE_PTX_INSTRS
#define LD_NC_FUNC "ppu.ld.global.nc.L1::no_allocate.LLC::256B"
#else
#define LD_NC_FUNC "ppu.ld.volatile.global"
#endif

// `ld.global.nc.L1::no_allocate` will be translated into `LDG.E.NA.[width].CONSTANT` in SASS
template <typename dtype_t>
__device__  __forceinline__ dtype_t ld_nc_global(const dtype_t *ptr) {
    auto ret = ld_nc_global(reinterpret_cast<const typename VecInt<sizeof(dtype_t)>::vec_t*>(ptr));
    return *reinterpret_cast<dtype_t*>(&ret);
}

template <>
__device__  __forceinline__ uint8_t ld_nc_global(const uint8_t *ptr) {
    uint16_t ret;
    // NOTES: we must use `uint16_t` as inline ASM does not support 8-bit constraint letter (`h` below means unsigned 16-bit)
    asm volatile(LD_NC_FUNC ".u8 %0, [%1];" : "=h"(ret) : "l"(ptr));
    return static_cast<uint8_t>(ret);
}

template <>
__device__  __forceinline__ uint16_t ld_nc_global(const uint16_t *ptr) {
    uint16_t ret;
    asm volatile(LD_NC_FUNC ".u16 %0, [%1];" : "=h"(ret) : "l"(ptr));
    return ret;
}

template <>
__device__  __forceinline__ int ld_nc_global(const int *ptr) {
    int ret;
    asm volatile(LD_NC_FUNC ".s32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}

template <>
__device__  __forceinline__ int64_t ld_nc_global(const int64_t *ptr) {
    int64_t ret;
    asm volatile(LD_NC_FUNC ".s64 %0, [%1];" : "=l"(ret) : "l"(ptr));
    return ret;
}

template <>
__device__  __forceinline__ float ld_nc_global(const float *ptr) {
    float ret;
    asm volatile(LD_NC_FUNC ".f32 %0, [%1];" : "=f"(ret) : "l"(ptr));
    return ret;
}

template <>
__device__  __forceinline__ int2 ld_nc_global(const int2 *ptr) {
    int2 ret;
    asm volatile(LD_NC_FUNC ".v2.s32 {%0, %1}, [%2];" : "=r"(ret.x), "=r"(ret.y) : "l"(ptr));
    return ret;
}

template <>
__device__  __forceinline__ int4 ld_nc_global(const int4 *ptr) {
    int4 ret;
    asm volatile(LD_NC_FUNC ".v4.s32 {%0, %1, %2, %3}, [%4];"
            : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w) : "l"(ptr));
    return ret;
}

__device__  __forceinline__ int4 ld_nc_global_bulk(const int4 *ptr) {
    union Pack128 {
        int4 i4;
        uint4 u4;
    };
    Pack128 pack128 = {};
    pack128.u4 = __ppu_global_load_bulk_volatile_b32x4((const void *)ptr);
    return pack128.i4;
}

__device__ __forceinline__ void st_na_relaxed(const uint8_t *ptr, uint8_t val) {
    asm volatile("ppu.st.relaxed.gpu.global.L1::no_allocate.b8 [%0], %1;" : : "l"(ptr), "h"(static_cast<uint16_t>(val)));
}

__device__ __forceinline__ void st_na_relaxed(const uint16_t *ptr, uint16_t val) {
    asm volatile("ppu.st.relaxed.gpu.global.L1::no_allocate.b16 [%0], %1;" : : "l"(ptr), "h"(val));
}

__device__ __forceinline__ void st_na_relaxed(const uint32_t *ptr, uint32_t val) {
    asm volatile("ppu.st.relaxed.gpu.global.L1::no_allocate.b32 [%0], %1;" : : "l"(ptr), "r"(val));
}

__device__ __forceinline__ void st_na_relaxed(const int *ptr, int val) {
    asm volatile("ppu.st.relaxed.gpu.global.L1::no_allocate.b32 [%0], %1;" : : "l"(ptr), "r"(val));
}

__device__ __forceinline__ void st_na_relaxed(const int4 *ptr, int4 val) {
    asm volatile("ppu.st.relaxed.gpu.global.L1::no_allocate.v4.s32 [%0], {%1, %2, %3, %4};"
            : : "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w));
}

__device__ __forceinline__ void st_na_release(const int *ptr, int val) {
    asm volatile("ppu.st.release.gpu.global.L1::no_allocate.b32 [%0], %1;" : : "l"(ptr), "r"(val));
}

__device__ __forceinline__ void st_na_release(const uint32_t *ptr, uint32_t val) {
    asm volatile("ppu.st.release.gpu.global.L1::no_allocate.b32 [%0], %1;" : : "l"(ptr), "r"(val));
}

__device__ __forceinline__ void st_na_release(const uint64_t *ptr, uint64_t val) {
    asm volatile("ppu.st.release.gpu.global.L1::no_allocate.b64 [%0], %1;" : : "l"(ptr), "l"(val));
}

// `st.global.L1::no_allocate` will be translated into `ST.E.NA.[width]` in SASS
#ifndef DISABLE_AGGRESSIVE_PTX_INSTRS
#define ST_NA_FUNC "ppu.st.global.L1::no_allocate"
#else
#define ST_NA_FUNC "ppu.st.global"
#endif

template <typename dtype_t>
__device__  __forceinline__ void st_na_global(const dtype_t *ptr, const dtype_t& value) {
    st_na_global(reinterpret_cast<const typename VecInt<sizeof(dtype_t)>::vec_t*>(ptr),
                 *reinterpret_cast<const typename VecInt<sizeof(dtype_t)>::vec_t*>(&value));
}

template <>
__device__  __forceinline__ void st_na_global(const uint16_t *ptr, const uint16_t& value) {
    asm volatile(ST_NA_FUNC ".u16 [%0], %1;" ::"l"(ptr), "h"(value));
}


template <>
__device__  __forceinline__ void st_na_global(const int *ptr, const int& value) {
    asm volatile(ST_NA_FUNC ".s32 [%0], %1;" ::"l"(ptr), "r"(value));
}

template <>
__device__  __forceinline__ void st_na_global(const int64_t *ptr, const int64_t& value) {
    asm volatile(ST_NA_FUNC ".s64 [%0], %1;" ::"l"(ptr), "l"(value));
}

template <>
__device__  __forceinline__ void st_na_global(const float *ptr, const float& value) {
    asm volatile(ST_NA_FUNC ".f32 [%0], %1;" ::"l"(ptr), "f"(value));
}

template <>
__device__  __forceinline__ void st_na_global(const int4 *ptr, const int4& value) {
    asm volatile(ST_NA_FUNC ".v4.s32 [%0], {%1, %2, %3, %4};"
            ::"l"(ptr), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w));
}

#define ST_CG_FUNC "ppu.st.volatile.global"

template <typename dtype_t>
__device__  __forceinline__ void st_cg_global(const dtype_t *ptr, const dtype_t& value) {
    st_cg_global(reinterpret_cast<const typename VecInt<sizeof(dtype_t)>::vec_t*>(ptr),
                 *reinterpret_cast<const typename VecInt<sizeof(dtype_t)>::vec_t*>(&value));
}

template <>
__device__  __forceinline__ void st_cg_global(const int *ptr, const int& value) {
    asm volatile(ST_CG_FUNC ".s32 [%0], %1;" ::"l"(ptr), "r"(value));
}

template <>
__device__  __forceinline__ void st_cg_global(const int64_t *ptr, const int64_t& value) {
    asm volatile(ST_CG_FUNC ".s64 [%0], %1;" ::"l"(ptr), "l"(value));
}

template <>
__device__  __forceinline__ void st_cg_global(const float *ptr, const float& value) {
    asm volatile(ST_CG_FUNC ".f32 [%0], %1;" ::"l"(ptr), "f"(value));
}

template <>
__device__  __forceinline__ void st_cg_global(const int4 *ptr, const int4& value) {
    asm volatile(ST_CG_FUNC ".v4.s32 [%0], {%1, %2, %3, %4};"
            ::"l"(ptr), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w));
}

__device__  __forceinline__ void st_na_global_rmt(const int4 *ptr, const int4& value) {
    union Pack128 {
        int4 i4;
        uint4 u4;
    };
    Pack128 pack128 = {value};
    __ppu_remote_store_bulk_volatile_b32x4((volatile void*)ptr, pack128.u4);
}

__device__  __forceinline__ void st_na_global_bulk(const int4 *ptr, const int4& value) {
    union Pack128 {
        int4 i4;
        uint4 u4;
    };
    Pack128 pack128 = {value};
    __ppu_global_store_bulk_volatile_b32x4((volatile void*)ptr, pack128.u4);
}

// todo: unroll
__device__  __forceinline__ void warp_copy_bulk(int lane_id, int N, int4* dst, const int4* src, bool rmt) {
    int __i = 0;
    // bulk32x4, 16byte per lane, 512byte per warp, 32 lane * sizeof(int4)
    int kLoopStride = 512 / sizeof(int4);
    for (__i = 0; __i < ((N) / kLoopStride) * kLoopStride; __i += kLoopStride) {
        if (rmt) {
            __ppu_remote_store_bulk_volatile_b32x4((volatile void*)(dst + __i), __ppu_global_load_bulk_volatile_b32x4((const void *)(src + __i)));
        } else {
            __ppu_global_store_bulk_volatile_b32x4((volatile void*)(dst + __i), __ppu_global_load_bulk_volatile_b32x4((const void *)(src + __i)));
        }
    }
    // bulk32x2, 8byte per lane, 256byte per warp
    kLoopStride = 256 / sizeof(int4);
    for (; __i < ((N) / kLoopStride) * kLoopStride; __i += kLoopStride) {
        if (rmt) {
            __ppu_remote_store_bulk_volatile_b32x2((volatile void*)(dst + __i), __ppu_global_load_bulk_volatile_b32x2((const void *)(src + __i)));
        } else {
            __ppu_global_store_bulk_volatile_b32x2((volatile void*)(dst + __i), __ppu_global_load_bulk_volatile_b32x2((const void *)(src + __i)));
        }
    }
    // bulk32, 4byte per lane, 128byte per warp
    kLoopStride = 128 / sizeof(int4);
    for (; __i + lane_id / 4 < (N); __i += kLoopStride) {
        if (rmt) {
            __ppu_remote_store_bulk_volatile_b32((volatile void*)(dst + __i), __ppu_global_load_bulk_volatile_b32((const void *)(src + __i)));
        } else {
            __ppu_global_store_bulk_volatile_b32((volatile void*)(dst + __i), __ppu_global_load_bulk_volatile_b32((const void *)(src + __i)));
        }
    }
}

template <typename dtype_t>
__host__ __device__ dtype_t ceil_div(dtype_t a, dtype_t b) {
    return (a + b - 1) / b;
}

template <typename dtype_t>
__host__ __device__ dtype_t align(dtype_t a, dtype_t b) {
    return ceil_div<dtype_t>(a, b) * b;
}

__forceinline__ __device__ void get_channel_task_range(int num_tokens, int num_sms, int sm_id,
                                                       int& token_start_idx, int& token_end_idx) {
    int num_tokens_per_sm = ceil_div(num_tokens, num_sms);
    token_start_idx = min(num_tokens_per_sm * sm_id, num_tokens);
    token_end_idx = min(token_start_idx + num_tokens_per_sm, num_tokens);
}

// ---------------------------------------------------------------------------
// Compile-time warp<->rank tiling, shared by the intranode dispatch/combine
// kernels (a channel's block always has to serve ALL `kNumRanks` peers, so the
// warps of one block must be partitioned over the ranks).
//
// The old code hard-bound threads to ranks via `num_threads_per_rank =
// kNumThreads / kNumRanks`, which (a) needed >=1 warp per rank -> capped ranks
// at kNumThreads/32, and (b) used `bar.sync(rank_slot)` (only 16 named barriers).
//
// Instead we compute, at compile time from kNumRanks:
//   - warps_per_rank : how many warps cooperate on one rank
//   - ranks_per_warp : how many ranks one warp is responsible for
// Two regimes fall out automatically:
//   * Small ranks (num_warps >= kNumRanks): warps_per_rank > 1, ranks_per_warp ==
//     1, each warp serves a single rank -> identical codegen to the original
//     (full multi-warp-per-rank parallelism, no regression for 2/4/8/16).
//   * Large ranks (num_warps <  kNumRanks): warps_per_rank == 1, each warp polls
//     the ranks assigned to it -> rank count decoupled from thread count.
// The named barrier is only used when warps_per_rank > 1, which implies
// kNumRanks <= num_warps <= 16 in that case, so the barrier id is always legal.
// ---------------------------------------------------------------------------
template <int kNumRanks, int kNumThreads>
struct RankWarpTiling {
    static constexpr int num_warps      = kNumThreads / 32;
    static constexpr int warps_per_rank = (num_warps >= kNumRanks) ? (num_warps / kNumRanks) : 1;
    static constexpr int rank_groups    = num_warps / warps_per_rank;  // ranks handled concurrently
    static constexpr int ranks_per_warp = kNumRanks / rank_groups;     // > 1 only in the large-rank regime
    static constexpr int threads_per_rank = warps_per_rank * 32;
    EP_STATIC_ASSERT(kNumThreads % 32 == 0, "kNumThreads must be a multiple of the warp size");
    EP_STATIC_ASSERT((num_warps >= kNumRanks) ? (num_warps % kNumRanks == 0) : (kNumRanks % num_warps == 0),
                     "kNumRanks and warp count must divide each other");
    EP_STATIC_ASSERT(warps_per_rank == 1 || kNumRanks <= 16,
                     "named barrier id (== rank slot) must be < 16 when >1 warp per rank");
};

// ---------------------------------------------------------------------------
// Compile-time lane<->rank tiling, used where a SINGLE warp has to hold one
// value per rank in its lanes (the intranode combine receiver keeps the queue
// head/tail of every source rank that way). Beyond 32 ranks a lane owns several
// ranks, `{lane, lane + 32, ...}`.
// ---------------------------------------------------------------------------
template <int kNumRanks>
struct RankLaneTiling {
    static constexpr int  ranks_per_lane  = (kNumRanks + 31) / 32;
    // Past 32 ranks a per-thread `int[kNumRanks]` slot table costs more registers
    // than the reduction itself, so it moves to shared memory (one row per warp).
    static constexpr bool slots_in_shared = kNumRanks > 8;
};

template <typename dtype_a_t, typename dtype_b_t>
__device__ __forceinline__ dtype_b_t pack2(const dtype_a_t& x, const dtype_a_t& y) {
    EP_STATIC_ASSERT(sizeof(dtype_a_t) * 2 == sizeof(dtype_b_t), "Invalid dtypes");
    dtype_b_t packed;
    auto unpacked_ptr = reinterpret_cast<dtype_a_t*>(&packed);
    unpacked_ptr[0] = x, unpacked_ptr[1] = y;
    return packed;
}

template <typename dtype_a_t, typename dtype_b_t>
__device__ __forceinline__ void unpack2(const dtype_b_t& packed, dtype_a_t& x, dtype_a_t& y) {
    EP_STATIC_ASSERT(sizeof(dtype_a_t) * 2 == sizeof(dtype_b_t), "Invalid dtypes");
    auto unpacked_ptr = reinterpret_cast<const dtype_a_t*>(&packed);
    x = unpacked_ptr[0], y = unpacked_ptr[1];
}

__forceinline__ __device__ int warp_reduce_sum(int value) {
    value += __shfl_xor_sync(0xffffffff, value, 16);
    value += __shfl_xor_sync(0xffffffff, value, 8);
    value += __shfl_xor_sync(0xffffffff, value, 4);
    value += __shfl_xor_sync(0xffffffff, value, 2);
    value += __shfl_xor_sync(0xffffffff, value, 1);
    return value;
}

__forceinline__ __device__ float warp_reduce_max(float value) {
    auto mask = 0xffffffff;
    value = max(value, __shfl_xor_sync(mask, value, 16));
    value = max(value, __shfl_xor_sync(mask, value, 8));
    value = max(value, __shfl_xor_sync(mask, value, 4));
    value = max(value, __shfl_xor_sync(mask, value, 2));
    value = max(value, __shfl_xor_sync(mask, value, 1));
    return value;
}

__forceinline__ __device__ float half_warp_reduce_max(float value) {
    auto mask = __activemask();
    // The mask be in `{0xffffffff, 0xffff}`
    value = max(value, __shfl_xor_sync(mask, value, 8));
    value = max(value, __shfl_xor_sync(mask, value, 4));
    value = max(value, __shfl_xor_sync(mask, value, 2));
    value = max(value, __shfl_xor_sync(mask, value, 1));
    return value;
}

__forceinline__ __device__ int get_lane_id() {
    int lane_id;
    asm("ppu.mov.s32 %0, %laneid;" : "=r"(lane_id));
    return lane_id;
}

// Full-warp (mask = 0xffffffff) warp sync / ballot primitives.
// Precondition: all 32 lanes of the warp must be converged at the call site.
// On HGCC, standard __syncwarp() / __ballot_sync() in large kernels may lower to
// v.mov.pqchk2s plus a non-inlined <__ppukernel_*> stub (making the kernel non-leaf
// and inflating stack/VGPR usage). Emitting the full-mask PPU instructions directly
// keeps the call site inline with zero stubs.
__device__ __forceinline__ void syncwarp_full() {
#ifdef __HGGCCC__
    asm volatile("ppu.bar.warp.sync 0xffffffff;" ::: "memory");
#else
    __syncwarp();
#endif
}

__device__ __forceinline__ uint32_t ballot_sync_full(int pred) {
#ifdef __HGGCCC__
    uint32_t mask;
    asm volatile("{\n\t"
        ".reg .pred p;\n\t"
        "ppu.cmpp.ne.s32 p, %1, 0;\n\t"
        "ppu.vote.ballot.sync.b32 %0, p, 0xffffffff;\n\t"
        "}" : "=r"(mask) : "r"(pred));
    return mask;
#else
    return __ballot_sync(0xffffffff, pred);
#endif
}

// Post-grid.sync() P2P notification store.
// On PPU (__HGGCCC__), cooperative_groups::this_grid().sync() in RDC/sys-fence builds
// already emits smem.fence.sys + vmem/smem.wbinv.kp0 on every SM before releasing CTAs,
// so st_relaxed_sys_global avoids redundant full-cache flushes. On standard CUDA,
// grid.sync() is device-scope only, so cross-GPU P2P requires st_release_sys_global.
__device__ __forceinline__ void st_p2p_notify_post_grid_sync(int64_t* ptr, int64_t val) {
#ifdef __HGGCCC__
    st_relaxed_sys_global(ptr, val);
#else
    st_release_sys_global(ptr, val);
#endif
}

// Acquire visibility for a non-zero P2P payload after observing its notification via
// ld_volatile_global. On PPU (__HGGCCC__), subsequent Phase-2 loads use L1-bypassing
// (.kp2) reads from L2-coherent P2P memory, so no post-poll acquire flush is needed;
// on standard CUDA, issue ld_acquire_sys_global to pair with st_release_sys_global.
__device__ __forceinline__ int64_t acquire_p2p_notify_if_needed(
        const int64_t* ptr, int64_t val, bool has_payload) {
#ifdef __HGGCCC__
    (void)ptr;
    (void)has_payload;
    return val;
#else
    return has_payload ? ld_acquire_sys_global(ptr) : val;
#endif
}

constexpr float kFP8Margin = 1e-4;
constexpr float kFinfoAmaxE4M3 = 448.0f;
constexpr float kFinfoAmaxInvE4M3 = 1 / 448.0f;
constexpr float kFinfoAmaxInvMXFP4 = 0.16666667f;

__forceinline__ __device__ float fast_pow2(int x) {
    // We can ensure `-126 <= x and x <= 127`
    uint32_t bits_x = (x + 127) << 23;
    return *reinterpret_cast<float*>(&bits_x);
}

__forceinline__ __device__ __ppu_bfloat16 fast_pow2_bf16(int x) {
    // We can ensure `-126 <= x and x <= 127`
    uint32_t bits_x = (x + 127) << 7;
    return *reinterpret_cast<__ppu_bfloat16*>(&bits_x);
}

__forceinline__ __device__ int fast_log2_ceil(float x) {
    auto bits_x = *reinterpret_cast<uint32_t*>(&x);
    auto exp_x = (bits_x >> 23) & 0xff;
    auto man_bits = bits_x & ((1 << 23) - 1);
    return exp_x - 127 + (man_bits != 0);
}

__forceinline__ __device__ int fast_log2_ceil_bf16(__ppu_bfloat16 x) {
    auto bits_x = *reinterpret_cast<uint16_t*>(&x);
    auto exp_x = (bits_x >> 7) & 0xff;
    auto man_bits = bits_x & ((1 << 7) - 1);
    return exp_x - 127 + (man_bits != 0);
}

__forceinline__ __device__ void calculate_fp8_scales(float amax, float& scale, float& scale_inv, bool round_scale) {
    if (round_scale) {
        auto exp_scale_inv = fast_log2_ceil(amax * kFinfoAmaxInvE4M3);
        scale = fast_pow2(-exp_scale_inv);
        scale_inv = fast_pow2(exp_scale_inv);
    } else {
        scale_inv = amax * kFinfoAmaxInvE4M3;
        scale = kFinfoAmaxE4M3 / amax;
    }
}

__forceinline__ __device__ void calculate_mxfp4_scales(float amax, float& scale, float& scale_inv, bool round_scale) {
    scale_inv = amax / 6.0f;
    auto exp_scale_inv = fast_log2_ceil(scale_inv);
    scale = fast_pow2(-exp_scale_inv);
    scale_inv = fast_pow2(exp_scale_inv);
}

__forceinline__ __device__ void calculate_mxfp4_scales_bf16(__ppu_bfloat16 amax, __ppu_bfloat16& scale, uint8_t& scale_inv, bool round_scale) {
#if defined(DEEPEP_USE_SDK_2V3)
    auto scale_inv_bf16 = amax * __hg_float2bfloat16(kFinfoAmaxInvMXFP4);
#else
    auto scale_inv_bf16 = amax * __float2bfloat16(kFinfoAmaxInvMXFP4);
#endif
    auto exp_scale_inv = fast_log2_ceil_bf16(scale_inv_bf16);
    scale = fast_pow2_bf16(-exp_scale_inv);
    scale_inv_bf16 = fast_pow2_bf16(exp_scale_inv);
    scale_inv = static_cast<uint8_t>((*reinterpret_cast<uint16_t*>(&scale_inv_bf16)) >> 7);
}

template <bool kIsUE8M0, typename out_dtype_t = std::conditional_t<kIsUE8M0, uint8_t, float>>
__forceinline__ __device__ out_dtype_t extract_required_scale_format(float value) {
    if constexpr (kIsUE8M0) {
        return static_cast<uint8_t>((*reinterpret_cast<uint32_t*>(&value)) >> 23);
    } else {
        return value;
    }
}

template <int kNumRanks, bool kSyncOnly = false>
__forceinline__ __device__ void
barrier_block(int** barrier_signal_ptrs, int rank, uint64_t timeout_cycles) {
    auto thread_id = static_cast<int>(threadIdx.x);

    // For non-sync-only cases, the memory operations by other threads in the block must be visible to the `sys` scope
    if constexpr (not kSyncOnly) {
        memory_fence();
        __syncthreads();
    }

    // NOTES: checked BEFORE signalling, otherwise a too-small block would already have
    // skipped the atomics for the ranks it cannot cover and left the peers hanging.
    // Lanes beyond `kNumRanks` read 0 below, so a warp whose ranks are all done exits
    // immediately; the trailing `__syncthreads()` still makes the block wait for the
    // warps that do own ranks, which is what keeps >32 ranks correct.
    EP_DEVICE_ASSERT(kNumRanks <= blockDim.x);

    // Add self-ranks, sub other ranks
    if (thread_id < kNumRanks) {
        atomicAdd_system(barrier_signal_ptrs[rank] + thread_id, FINISHED_SUM_TAG);
        atomicSub_system(barrier_signal_ptrs[thread_id] + rank, FINISHED_SUM_TAG);
    }

    // Check timeout
    auto start_time = clock64();
    while (true) {
        auto value = thread_id < kNumRanks ? ld_volatile_global(barrier_signal_ptrs[rank] + thread_id) : 0;
        if (__all_sync(0xffffffff, value <= 0))
            break;

        if (clock64() - start_time > timeout_cycles and get_lane_id() == 0) {
            printf("DeepEP timeout check failed: rank = %d, thread = %d)\n", rank, thread_id);
            trap();
        }
    }
    __syncthreads();
}

#define RMT_BULK_V4_ELEMS (512/ sizeof(T))

__device__ __forceinline__ void BulkFetch128CV(uint4& v, const void* p) {
  v = __ppu_global_ldcv_bulk_b32x4(p);
}

__device__ __forceinline__ void BulkFetch128CG(uint4& v, const void* p) {
  v = __ppu_global_ldcg_bulk_b32x4(p);
}

__device__ __forceinline__ void RemoteStore128NCP(void* p, uint4& v) {
  __ppu_remote_store_bulk_ncp_b32x4(p, v);
}

__device__ __forceinline__ void RemoteStore128CG(void* p, uint4& v) {
  __ppu_remote_store_bulk_volatile_b32x4(p, v);
}

__device__ __forceinline__ void LocalStore128CG(void* p, uint4& v) {
  __ppu_global_store_bulk_volatile_b32x4(p, v);
}

template<typename T, int UNROLL, int REMOTE = 1>
__device__ __forceinline__ void Bulk512BCopyPerWarp(const T *srcAddr, T *dstAddr, const int offset, const int Npack) {
    T *src = const_cast<T *>(srcAddr) + offset;
    T *dst = dstAddr + offset;

    const int inc = UNROLL * RMT_BULK_V4_ELEMS;
    int w = 0;
    int nMainLoops = Npack - 1;
    int nOptLoops = nMainLoops / 2 * 2;

    // Start phase: preload current round of data
    uint4 vals[2][UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
        BulkFetch128CG(vals[0][u], src+u*RMT_BULK_V4_ELEMS);
    }

    // Main loop: next round of Load and current round of Load->Store
    while (w < nOptLoops) {
        // Double registers main opt loop
        #pragma unroll
        for (int phase0=0; phase0 < 2; ++phase0) {
            int phase1 = (phase0+1) & 0x1;
            // next round of Load
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                BulkFetch128CG(vals[phase1][u], src+inc+u*RMT_BULK_V4_ELEMS);
            }

            // Local Store and remote store
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                if constexpr(REMOTE == 1) {
                    RemoteStore128CG((dst+u*RMT_BULK_V4_ELEMS), vals[phase0][u]);
                }else{
                    LocalStore128CG((dst+u*RMT_BULK_V4_ELEMS), vals[phase0][u]);
                }
            }

            // calculate next of next round load
            src += inc;
            dst += inc;
            w += 1;
        }
    }

    // End phase: last border loop we only do store to avoid redundant loads
    while  (w < Npack) {
        #pragma unroll
        for (int u=0; u<UNROLL; ++u) {
            if constexpr(REMOTE == 1) {
                RemoteStore128CG((dst+u*RMT_BULK_V4_ELEMS), vals[0][u]);
            }else{
                LocalStore128CG((dst+u*RMT_BULK_V4_ELEMS), vals[0][u]);
            }
        }

        w += 1;
        // calculate last round of load
        src += inc;
        dst += inc;

        if (w < Npack) {
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                BulkFetch128CG(vals[0][u], src+u*RMT_BULK_V4_ELEMS);
            }
        }
    }
}

template <typename T>
__device__ int ptrAlign4B(T* ptr) { return (uint64_t)ptr % 4; }

template <typename T, int UNROLL, bool RMT = true>
__device__ __forceinline__ void RemoteBulkCopy(const T *src, T *dst, int N, int lane_id) {
  int Nrem = N;
  if (Nrem <= 0) return;

  // Check that all is 512B aligned. If not don't use 512B load/stores.
  int align4B = 0;
  align4B |= ptrAlign4B(src);
  align4B |= ptrAlign4B(dst);

  int offset = 0;
  if (align4B == 0) {
      // fast path: use 512B loads/stores to do the bulk of the work,
      // assuming the pointers we have are all 512-byte aligned.

      // main loop
      int Npack = Nrem / (RMT_BULK_V4_ELEMS*UNROLL); // round down
      int Nelem = Npack * (RMT_BULK_V4_ELEMS*UNROLL);

      if (Npack > 0) {
          Bulk512BCopyPerWarp<T, UNROLL, RMT>(src, dst, offset, Npack);
      }

      Nrem -= Nelem;
      if (Nrem == 0) return;
      offset += Nelem;

      // slightly less optimized for section when we don't have full unrolling
      Npack = Nrem / (RMT_BULK_V4_ELEMS);
      Nelem = Npack * RMT_BULK_V4_ELEMS;

      if (Npack > 0) {
          Bulk512BCopyPerWarp<T, 1, RMT>(src, dst, offset, Npack);
      }

      Nrem -= Nelem;
      if (Nrem == 0) return;
      offset += Nelem;
  }

  // per thread copy for left unaligned bytes
  for (int i = lane_id; i < Nrem; i+=32) {
    st_cg_global<T>(dst + offset + i, __ldcg(src + offset + i));
  }
}

// The destination's locality is a runtime value, not a template argument.
// Keep both specialized implementations and inline the selection at the caller.
template <typename T, int UNROLL>
__device__ __forceinline__ void RemoteBulkCopy(const T* src, T* dst, int N, int lane_id, bool remote) {
    if (remote) {
        RemoteBulkCopy<T, UNROLL, true>(src, dst, N, lane_id);
    } else {
        RemoteBulkCopy<T, UNROLL, false>(src, dst, N, lane_id);
    }
}

template<typename T_OUT, typename T_IN>
__device__ inline T_OUT type_cast(T_IN val) {
    return (T_OUT)val;
}

template<>
__device__ inline int8_t type_cast<int8_t, float>(float val) {
    int8_t int8;
    asm volatile ("ppu.cvt.irtte.sat.s8.f32 %0, %1;" : "=h"(int8) : "f"(val));
    return int8;
}

template<>
__device__ inline ppu_bfloat16 type_cast<ppu_bfloat16, float>(float val) {
#if defined(DEEPEP_USE_SDK_2V3)
    return __hg_float2bfloat16(val);
#else
    return __float2bfloat16(val);
#endif
}

template<>
__device__ inline float type_cast<float, ppu_bfloat16>(ppu_bfloat16 val) {
#if defined(DEEPEP_USE_SDK_2V3)
    return __hg_bfloat162float(val);
#else
    return __bfloat162float(val);
#endif
}

} // namespace deep_ep::legacy
