#pragma once

#include <deep_ep/legacy/impls/internode_ll_defs.cuh>
#include <deep_ep/legacy/common/backend_traits.cuh>
#include <deep_ep/legacy/common/utils.cuh>
#include <deep_ep/legacy/impls/dispatch_shared_copy.cuh>

namespace deep_ep::legacy {

namespace internode_ll {

// ============================================================================
// Send-side quantization helpers
// ============================================================================

__device__ __forceinline__ float bf16_to_float(__ppu_bfloat16 val) {
#if defined(DEEPEP_USE_SDK_2V3)
    return __hg_bfloat162float(val);
#else
    return __bfloat162float(val);
#endif
}

__device__ __forceinline__ float2 bf162_to_float2(__ppu_bfloat162 val) {
#if defined(DEEPEP_USE_SDK_2V3)
    return __hg_bfloat1622float2(val);
#else
    return __bfloat1622float2(val);
#endif
}

__device__ __forceinline__ __ppu_bfloat162 float_to_bf162_rn(float val) {
#if defined(DEEPEP_USE_SDK_2V3)
    return __hg_float2bfloat162_rn(val);
#else
    return __float2bfloat162_rn(val);
#endif
}

__device__ __forceinline__ __ppu_bfloat162 halves_to_bf162(__ppu_bfloat16 a, __ppu_bfloat16 b) {
#if defined(DEEPEP_USE_SDK_2V3)
    return __hg_halves2bfloat162(a, b);
#else
    return __halves2bfloat162(a, b);
#endif
}

template <int kHiddenInt4, bool kEnablePrefetch, typename Fn>
__device__ __forceinline__ void for_each_hidden_vec(
        const int4* x_int4, int thread_id, int stride, Fn&& fn) {
    // Software-pipeline __ldg across iterations when a 16-warp CTA (512 threads)
    // requires multiple passes and per-thread VGPR budget allows (kEnablePrefetch);
    // single-pass shapes and half-CU disperse launches (kNumBlocksPerSm > 1) keep
    // minimal live registers and zero prefetch branch overhead.
    constexpr int kHalfBlockThreads = 16 * WARP_SIZE;
    if constexpr (kEnablePrefetch and kHiddenInt4 > kHalfBlockThreads) {
        if (thread_id < kHiddenInt4) {
            int4 cur = __ldg(x_int4 + thread_id);
            for (int i = thread_id; i < kHiddenInt4; i += stride) {
                // Keep the clamped next-iteration prefetch unconditional in the same basic block
                // so HGCC emits `s.wait vldcnt(1)` (waiting only on `cur` while `next` stays in
                // flight across `fn`), and keep a single `fn` call site so shuffles stay inlined.
                const int4 next = __ldg(x_int4 + min(i + stride, kHiddenInt4 - 1));
                fn(i, cur);
                cur = next;
            }
        }
    } else {
        for (int i = thread_id; i < kHiddenInt4; i += stride)
            fn(i, __ldg(x_int4 + i));
    }
}

template <int kHidden, bool kEnablePrefetch>
__device__ __forceinline__ void quant_bf16(
        const int4* x_int4, int4* rdma_x_vec, int thread_id, int num_warps) {
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
    constexpr int kHiddenInt4 = kHidden / kNumElemsPerRead;
    for_each_hidden_vec<kHiddenInt4, kEnablePrefetch>(x_int4, thread_id, num_warps * WARP_SIZE,
            [&](int i, const int4& val) { rdma_x_vec[i] = val; });
}

template <int kHidden, bool kEnablePrefetch>
__device__ __forceinline__ void quant_fp8_group128(
        const int4* x_int4, int2* rdma_x_vec, float* rdma_x_scales,
        int thread_id, int num_warps, bool round_scale) {
#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
    constexpr int kNumPerChannels = 128;
    constexpr int kHiddenInt4 = kHidden / kNumElemsPerRead;
    const auto lane_id = get_lane_id();
    EP_STATIC_ASSERT(kNumElemsPerRead * WARP_SIZE % kNumPerChannels == 0, "Invalid vectorization");
    EP_STATIC_ASSERT(kNumElemsPerRead * WARP_SIZE / kNumPerChannels == 2, "Invalid vectorization");

    for_each_hidden_vec<kHiddenInt4, kEnablePrefetch>(x_int4, thread_id, num_warps * WARP_SIZE,
            [&](int i, const int4& int4_value) {
        const auto* bf16x2_values = reinterpret_cast<const __ppu_bfloat162*>(&int4_value);
        __ppu_bfloat162 amax2 = __habs2(bf16x2_values[0]);
        #pragma unroll
        for (int j = 1; j < kNumElemsPerRead / 2; ++j)
            amax2 = __hmax2(amax2, __habs2(bf16x2_values[j]));

        float amax = fmaxf(kFP8Margin, bf16_to_float(__hmax(amax2.x, amax2.y)));
        float scale, scale_inv;
        amax = half_warp_reduce_max(amax);
        calculate_fp8_scales(amax, scale, scale_inv, round_scale);
        if (lane_id == 0 or lane_id == 16)
            rdma_x_scales[i * kNumElemsPerRead / kNumPerChannels] = scale_inv;

        int2 int2_value;
        auto* fp8x2_values = reinterpret_cast<__hg_fp8x2_storage_t*>(&int2_value);
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead / 2; ++j) {
            float2 f2 = bf162_to_float2(bf16x2_values[j]);
            float2 fp32x2 = {f2.x * scale, f2.y * scale};
            fp8x2_values[j] = __hg_cvt_float2_to_fp8x2(fp32x2, __HG_SATFINITE, __HG_E4M3);
        }
        rdma_x_vec[i] = int2_value;
    });
#endif
}

template <int kHidden, bool kEnablePrefetch>
__device__ __forceinline__ void quant_fp8_channel(
        const int4* x_int4, int2* rdma_x_vec, float* rdma_x_scales,
        int thread_id, int num_warps, bool round_scale) {
#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
    constexpr int kHiddenInt4 = kHidden / kNumElemsPerRead;
    const auto warp_id = thread_id / WARP_SIZE;
    const auto lane_id = get_lane_id();
    const int stride = num_warps * WARP_SIZE;

    __ppu_bfloat162 amax2 = float_to_bf162_rn(0.0f);
    static __shared__ float block_max[WARP_SIZE];

    for_each_hidden_vec<kHiddenInt4, kEnablePrefetch>(x_int4, thread_id, stride,
            [&](int, const int4& int4_value) {
        const auto* bf16x2_values = reinterpret_cast<const __ppu_bfloat162*>(&int4_value);
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead / 2; ++j)
            amax2 = __hmax2(amax2, __habs2(bf16x2_values[j]));
    });
    float amax = fmaxf(1e-6f, bf16_to_float(__hmax(amax2.x, amax2.y)));
    amax = warp_reduce_max(amax);
    if (lane_id == 0)
        block_max[warp_id] = amax;
    __syncthreads();

    amax = (lane_id < num_warps) ? block_max[lane_id] : 1e-6f;
    amax = warp_reduce_max(amax);
    float scale, scale_inv;
    calculate_fp8_scales(amax, scale, scale_inv, round_scale);
    if (thread_id == 0)
        rdma_x_scales[0] = scale_inv;

    for_each_hidden_vec<kHiddenInt4, kEnablePrefetch>(x_int4, thread_id, stride,
            [&](int i, const int4& int4_value) {
        int2 int2_value;
        auto* fp8x2_values = reinterpret_cast<__hg_fp8x2_storage_t*>(&int2_value);
        const auto* bf16x2_values = reinterpret_cast<const __ppu_bfloat162*>(&int4_value);
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead / 2; ++j) {
            float2 f2 = bf162_to_float2(bf16x2_values[j]);
            float2 fp32x2 = {f2.x * scale, f2.y * scale};
            fp8x2_values[j] = __hg_cvt_float2_to_fp8x2(fp32x2, __HG_SATFINITE, __HG_E4M3);
        }
        rdma_x_vec[i] = int2_value;
    });
#endif
}

#if defined(HGGC_VERSION) && HGGC_VERSION >= 12080
template <int kHidden, bool kEnablePrefetch>
__device__ __forceinline__ void quant_mxfp4_group32(
        const int4* x_int4, int* rdma_x_vec, uint8_t* rdma_x_scales,
        int thread_id, int num_warps, bool round_scale) {
#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
    constexpr int kNumPerChannels = 32;
    constexpr int kHiddenInt4 = kHidden / kNumElemsPerRead;
    const auto lane_id = get_lane_id();
    EP_STATIC_ASSERT(kNumElemsPerRead * WARP_SIZE % kNumPerChannels == 0, "Invalid vectorization");
    EP_STATIC_ASSERT(kNumElemsPerRead * WARP_SIZE / kNumPerChannels == 8, "Invalid vectorization");

    for_each_hidden_vec<kHiddenInt4, kEnablePrefetch>(x_int4, thread_id, num_warps * WARP_SIZE,
            [&](int i, const int4& int4_value) {
        __ppu_bfloat162 local_v2[kNumElemsPerRead / 2];
        __ppu_bfloat162 amax2 = float_to_bf162_rn(0.0f);
        __ppu_bfloat16 scale;
        uint8_t scale_inv;
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead / 2; ++j) {
            local_v2[j] = reinterpret_cast<const __ppu_bfloat162*>(&int4_value)[j];
            amax2 = __hmax2(amax2, __habs2(local_v2[j]));
        }
        __ppu_bfloat16 amax = __hmax(amax2.x, amax2.y);

        amax = __hmax(amax, __shfl_xor_sync(0xffffffff, amax, 2, 4));
        amax = __hmax(amax, __shfl_xor_sync(0xffffffff, amax, 1, 4));
        calculate_mxfp4_scales_bf16(amax, scale, scale_inv, round_scale);
        if ((lane_id & 3) == 0)
            rdma_x_scales[i >> 2] = scale_inv;

        int int_value;
        auto* fp4x2_values = reinterpret_cast<__hg_fp8_storage_t*>(&int_value);
        __ppu_bfloat162 scale2 = halves_to_bf162(scale, scale);
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead / 2; ++j) {
            __ppu_bfloat162 bf16x2 = __hmul2(local_v2[j], scale2);
            fp4x2_values[j] = cvt_float2_to_fp4x2(bf162_to_float2(bf16x2));
        }
        rdma_x_vec[i] = int_value;
    });
#endif
}
#endif

template <int kHidden, bool kEnablePrefetch>
__device__ __forceinline__ void quant_int8_group128(
        const int4* x_int4, int2* rdma_x_vec, float* rdma_x_scales,
        int thread_id, int num_warps) {
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
    constexpr int kNumPerChannels = 128;
    constexpr int kHiddenInt4 = kHidden / kNumElemsPerRead;
    constexpr float kINT8Amax = 127.0f, kINT8AmaxInv = 1.0f / kINT8Amax;
    const auto lane_id = get_lane_id();
    EP_STATIC_ASSERT(kNumElemsPerRead * WARP_SIZE % kNumPerChannels == 0, "Invalid vectorization");
    EP_STATIC_ASSERT(kNumElemsPerRead * WARP_SIZE / kNumPerChannels == 2, "Invalid vectorization");

    for_each_hidden_vec<kHiddenInt4, kEnablePrefetch>(x_int4, thread_id, num_warps * WARP_SIZE,
            [&](int i, const int4& int4_value) {
        const auto* bf16x2_values = reinterpret_cast<const __ppu_bfloat162*>(&int4_value);
        __ppu_bfloat162 amax2 = __habs2(bf16x2_values[0]);
        #pragma unroll
        for (int j = 1; j < kNumElemsPerRead / 2; ++j)
            amax2 = __hmax2(amax2, __habs2(bf16x2_values[j]));

        float amax = fmaxf(1e-6f, bf16_to_float(__hmax(amax2.x, amax2.y)));
        amax = half_warp_reduce_max(amax);
        const float scale = kINT8Amax / amax;
        const float scale_inv = amax * kINT8AmaxInv;
        if (lane_id == 0 or lane_id == 16)
            rdma_x_scales[i * kNumElemsPerRead / kNumPerChannels] = scale_inv;

        int2 int2_value;
        auto* int8_values = reinterpret_cast<int8_t*>(&int2_value);
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead / 2; ++j) {
            float2 f2 = bf162_to_float2(bf16x2_values[j]);
            int8_values[2 * j] = type_cast<int8_t, float>(f2.x * scale);
            int8_values[2 * j + 1] = type_cast<int8_t, float>(f2.y * scale);
        }
        rdma_x_vec[i] = int2_value;
    });
}

template <int kHidden, bool kEnablePrefetch>
__device__ __forceinline__ void quant_int8_channel(
        const int4* x_int4, int2* rdma_x_vec, float* rdma_x_scales,
        int thread_id, int num_warps) {
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
    constexpr int kHiddenInt4 = kHidden / kNumElemsPerRead;
    constexpr float kINT8Amax = 127.0f, kINT8AmaxInv = 1.0f / kINT8Amax;
    const auto warp_id = thread_id / WARP_SIZE;
    const auto lane_id = get_lane_id();
    const int stride = num_warps * WARP_SIZE;

    __ppu_bfloat162 amax2 = float_to_bf162_rn(0.0f);
    static __shared__ float block_max[WARP_SIZE];

    for_each_hidden_vec<kHiddenInt4, kEnablePrefetch>(x_int4, thread_id, stride,
            [&](int, const int4& int4_value) {
        const auto* bf16x2_values = reinterpret_cast<const __ppu_bfloat162*>(&int4_value);
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead / 2; ++j)
            amax2 = __hmax2(amax2, __habs2(bf16x2_values[j]));
    });
    float amax = fmaxf(1e-6f, bf16_to_float(__hmax(amax2.x, amax2.y)));
    amax = warp_reduce_max(amax);
    if (lane_id == 0)
        block_max[warp_id] = amax;
    __syncthreads();

    amax = (lane_id < num_warps) ? block_max[lane_id] : 1e-6f;
    amax = warp_reduce_max(amax);
    const float scale = kINT8Amax / amax;
    const float scale_inv = amax * kINT8AmaxInv;
    if (thread_id == 0)
        rdma_x_scales[0] = scale_inv;

    for_each_hidden_vec<kHiddenInt4, kEnablePrefetch>(x_int4, thread_id, stride,
            [&](int i, const int4& int4_value) {
        int2 int2_value;
        auto* int8_values = reinterpret_cast<int8_t*>(&int2_value);
        const auto* bf16x2_values = reinterpret_cast<const __ppu_bfloat162*>(&int4_value);
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead / 2; ++j) {
            float2 f2 = bf162_to_float2(bf16x2_values[j]);
            int8_values[2 * j] = type_cast<int8_t, float>(f2.x * scale);
            int8_values[2 * j + 1] = type_cast<int8_t, float>(f2.y * scale);
        }
        rdma_x_vec[i] = int2_value;
    });
}

template <bool kUseFP8, bool kUseINT8, bool kUseMXFP4, int kQuantSize, int kHidden, bool kEnablePrefetch, typename T, typename ScalesType>
__device__ __forceinline__ void quant_process(
        const int4* x_int4, T* rdma_x_vec, ScalesType* rdma_x_scales,
        int thread_id, int num_warps, bool round_scale) {
    if constexpr (not kUseFP8 and not kUseINT8 and not kUseMXFP4 and kQuantSize == QUANT_SIZE_CHANNEL) {
        quant_bf16<kHidden, kEnablePrefetch>(x_int4, rdma_x_vec, thread_id, num_warps);
    } else if constexpr (kUseFP8 and not kUseINT8 and not kUseMXFP4 and kQuantSize == QUANT_SIZE_GROUP_128) {
        quant_fp8_group128<kHidden, kEnablePrefetch>(x_int4, rdma_x_vec, rdma_x_scales, thread_id, num_warps, round_scale);
    } else if constexpr (kUseFP8 and not kUseINT8 and not kUseMXFP4 and kQuantSize == QUANT_SIZE_CHANNEL) {
        quant_fp8_channel<kHidden, kEnablePrefetch>(x_int4, rdma_x_vec, rdma_x_scales, thread_id, num_warps, round_scale);
#if defined(HGGC_VERSION) && HGGC_VERSION >= 12080
    } else if constexpr (not kUseFP8 and not kUseINT8 and kUseMXFP4 and kQuantSize == QUANT_SIZE_GROUP_32) {
        quant_mxfp4_group32<kHidden, kEnablePrefetch>(x_int4, rdma_x_vec, rdma_x_scales, thread_id, num_warps, round_scale);
#endif
    } else if constexpr (not kUseFP8 and kUseINT8 and not kUseMXFP4 and kQuantSize == QUANT_SIZE_GROUP_128) {
        quant_int8_group128<kHidden, kEnablePrefetch>(x_int4, rdma_x_vec, rdma_x_scales, thread_id, num_warps);
    } else if constexpr (not kUseFP8 and kUseINT8 and not kUseMXFP4 and kQuantSize == QUANT_SIZE_CHANNEL) {
        quant_int8_channel<kHidden, kEnablePrefetch>(x_int4, rdma_x_vec, rdma_x_scales, thread_id, num_warps);
    } else {
        EP_DEVICE_ASSERT(false);
    }
}

// ============================================================================
// Send / Recv / Profiler helpers
// ============================================================================

template <bool kSharedSend, int kSharedSendInt4, int kSharedSendBatch, int kP2pBulkSendInt4, int kNumInt4PerMsg, int kWarpSendUnroll>
__device__ __forceinline__ void send_p2p_payload(
        const int4* src_int4_ptr, int4* dst_int4_ptr, int lane_id, bool is_remote) {
    if constexpr (kSharedSend) {
        copy_dispatch_shared<kSharedSendInt4, kSharedSendBatch>(src_int4_ptr, dst_int4_ptr, lane_id, is_remote);
    } else if (is_remote) {
        RemoteBulkCopy<int4, 2>(src_int4_ptr, dst_int4_ptr, kP2pBulkSendInt4, lane_id);
    } else {
        UNROLLED_WARP_COPY(kWarpSendUnroll, lane_id, kNumInt4PerMsg, dst_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
    }
}

__device__ __forceinline__ bool dispatch_use_expert_major(int phases) {
    // Split RECV (hook mode): peers have already finished sending, so grouping tasks by
    // local_expert improves output HBM locality and enables CTA-level atomic aggregation.
    // Fused SEND+RECV: keep src_rank-major order so fast-arriving ranks overlap RECV
    // with slow ranks' SEND without cross-rank head-of-line blocking.
    return (phases & LOW_LATENCY_SEND_PHASE) == 0;
}

__device__ __forceinline__ void decode_recv_task(
        int task_expert_idx, int num_ranks, int num_local_experts, bool use_expert_major,
        int& local_expert_idx, int& src_rank) {
    const uint32_t u_task = static_cast<uint32_t>(task_expert_idx);
    const uint32_t divisor = static_cast<uint32_t>(use_expert_major ? num_ranks : num_local_experts);
    const int q = static_cast<int>(u_task / divisor);
    const int r = static_cast<int>(u_task % divisor);
    local_expert_idx = use_expert_major ? q : r;
    src_rank = use_expert_major ? r : q;
}

template <typename Backend, bool kIcnOnly>
__device__ __forceinline__ int wait_recv_count(
        typename Backend::Handle comm_handle, const int64_t* rdma_recv_count,
        int rank, int src_rank, int local_expert_idx, int num_ranks) {
    const int64_t* count_ptr = rdma_recv_count + local_expert_idx * num_ranks + src_rank;
    int64_t val = 0;
    if constexpr (kIcnOnly) {
        while ((val = ld_volatile_global(count_ptr)) == 0);
        val = acquire_p2p_notify_if_needed(count_ptr, val, val != -1);
    } else {
        const auto src_p2p_ptr = Backend::p2p_ptr(
                comm_handle, reinterpret_cast<uint64_t>(count_ptr), rank, src_rank);
        if constexpr (Backend::kind == BackendKind::Sailshmem) {
            if (src_p2p_ptr == 0)
                val = Backend::consume_notify(comm_handle, src_rank, local_expert_idx, count_ptr);
        }
        if (val == 0) {
            while ((val = ld_volatile_global(count_ptr)) == 0);
            constexpr int64_t kRdmaZeroCount = (Backend::kind == BackendKind::PcclGin) ? 1 : -1;
            // Issue acquire only when a remote peer delivered at least one token;
            // skips post-poll L1/scalar cache invalidation for zero-token notifications
            // (and P2P peers on PPU via acquire_p2p_notify_if_needed).
            if (src_p2p_ptr == 0) {
                if (val != kRdmaZeroCount)
                    val = ld_acquire_sys_global(count_ptr);
            } else {
                val = acquire_p2p_notify_if_needed(count_ptr, val, val != -1);
            }
            if constexpr (Backend::kind == BackendKind::PcclGin) {
                if (src_p2p_ptr == 0)
                    val = -val;
            }
        }
    }
    return -static_cast<int>(val) - 1;
}

struct RecvWavePlan {
    int full_tokens;
    int tail_wpt;
    int tail_sub_warp;
    int tail_slice_begin_int4;
    int tail_slice_len_int4;
    int tail_warp_offset;
};

template <int kHiddenInt4, int kPayloadChunks>
__device__ __forceinline__ RecvWavePlan make_recv_wave_plan(
        int total_tokens, int num_warps, int warp_id) {
    constexpr int kChunkInt4 = SIZE_512B / sizeof(int4);
    const bool is_pow2_warps = (num_warps & (num_warps - 1)) == 0;
    const int full_tokens = is_pow2_warps ? (total_tokens & ~(num_warps - 1)) : 0;
    const int tail_tokens = total_tokens - full_tokens;

    // Activate multi-warp token splitting only when the tail wave leaves >= 75% of
    // the CTA's warps idle (tail_tokens * 4 <= num_warps); above 25% warp occupancy
    // an SM already saturates HBM with 1-warp compile-time full-token bursts.
    int shift = 0;
    if (tail_tokens > 0 and tail_tokens * 4 <= num_warps) {
        #pragma unroll
        for (int s = 1; s <= 3; ++s) {
            const int wpt = 1 << s;
            if (tail_tokens * wpt <= num_warps and kPayloadChunks >= wpt)
                shift = s;
        }
    }

    // When shift == 0 (1 warp/token), keep all tokens on the compile-time full-token path.
    const int effective_full_tokens = (shift == 0) ? total_tokens : full_tokens;
    const int tail_wpt = 1 << shift;
    const int tail_sub_warp = warp_id & (tail_wpt - 1);
    const int chunks_per_warp = (kPayloadChunks + tail_wpt - 1) >> shift;
    const int slice_begin = (tail_sub_warp * chunks_per_warp) * kChunkInt4;
    const int slice_end = min(kHiddenInt4, slice_begin + chunks_per_warp * kChunkInt4);
    return {
        effective_full_tokens,
        tail_wpt,
        tail_sub_warp,
        slice_begin,
        max(0, slice_end - slice_begin),
        warp_id >> shift
    };
}

template <bool kUse8Bits, bool kUseUE8M0, bool kUseMXFP4, bool kMXFP4ScaleRowMajor,
          size_t kHiddenBytes, int kNumScales, bool kEnablePrefetch,
          typename scale_t, typename send_scale_t, typename packed_t>
struct RecvScaleTransfer {
    static constexpr bool kPrefetchMxfp4 = kEnablePrefetch and kUseMXFP4 and not kMXFP4ScaleRowMajor and
            (kHiddenBytes % sizeof(int2) == 0) and (kNumScales % sizeof(int2) == 0);
    static constexpr int kMxfp4Vecs = kPrefetchMxfp4 ? static_cast<int>(kNumScales / sizeof(int2)) : 0;
    static constexpr int kMxfp4Rounds = (kMxfp4Vecs + WARP_SIZE - 1) / WARP_SIZE;

    static constexpr bool kPrefetchMxfp4Row = kEnablePrefetch and kUseMXFP4 and kMXFP4ScaleRowMajor and
            (kHiddenBytes % sizeof(int4) == 0) and (kNumScales % sizeof(int4) == 0) and
            (static_cast<int>(kNumScales / sizeof(int4)) <= WARP_SIZE);
    static constexpr int kMxfp4RowVecs = kPrefetchMxfp4Row ? static_cast<int>(kNumScales / sizeof(int4)) : 0;

    static constexpr bool kPrefetch8Bit = kEnablePrefetch and kUse8Bits and (kNumScales <= 2 * WARP_SIZE);
    static constexpr int k8BitRounds = kPrefetch8Bit ? ((kNumScales + WARP_SIZE - 1) / WARP_SIZE) : 0;

    int2 mxfp4_cache[kMxfp4Rounds > 0 ? kMxfp4Rounds : 1];
    int4 mxfp4_row_cache{};
    send_scale_t scale8_cache[k8BitRounds > 0 ? k8BitRounds : 1];

    __device__ __forceinline__ void prefetch(const int4* src_data, int lane_id, bool active) {
        if constexpr (kPrefetchMxfp4) {
            if (active) {
                const auto* src_scales = reinterpret_cast<const int2*>(
                        reinterpret_cast<const uint8_t*>(src_data) + kHiddenBytes);
                #pragma unroll
                for (int round = 0; round < kMxfp4Rounds; ++round) {
                    const int idx = min(lane_id + round * WARP_SIZE, kMxfp4Vecs - 1);
                    mxfp4_cache[round] = ld_nc_global(src_scales + idx);
                }
            }
        }
        if constexpr (kPrefetchMxfp4Row) {
            if (active) {
                const auto* src_scales = reinterpret_cast<const int4*>(
                        reinterpret_cast<const uint8_t*>(src_data) + kHiddenBytes);
                mxfp4_row_cache = ld_nc_global(src_scales + min(lane_id, kMxfp4RowVecs - 1));
            }
        }
        if constexpr (kPrefetch8Bit) {
            if (active) {
                const auto* src_scales = reinterpret_cast<const send_scale_t*>(
                        reinterpret_cast<const uint8_t*>(src_data) + kHiddenBytes);
                #pragma unroll
                for (int round = 0; round < k8BitRounds; ++round) {
                    const int idx = min(lane_id + round * WARP_SIZE, kNumScales - 1);
                    scale8_cache[round] = ld_nc_global(src_scales + idx);
                }
            }
        }
    }

    __device__ __forceinline__ void store(
            const int4* src_data, scale_t* recv_x_scales, int token_idx_out,
            int num_ranks, int num_max_dispatch_tokens_per_rank, int lane_id) const {
        if constexpr (kUse8Bits) {
            // Equivalent CuTe layout:
            //   (num_tokens, (num_packed, num_elems_per_pack)):(num_elems_per_pack, (num_tokens * num_elems_per_pack, 1))
            constexpr size_t kNumElemsPerPack = sizeof(packed_t) / sizeof(scale_t);
            const size_t pack_stride = static_cast<size_t>(num_ranks) * num_max_dispatch_tokens_per_rank * kNumElemsPerPack;
            if constexpr (kPrefetch8Bit) {
                #pragma unroll
                for (int round = 0; round < k8BitRounds; ++round) {
                    const int idx = lane_id + round * WARP_SIZE;
                    if (idx < kNumScales) {
                        const size_t pack_idx = static_cast<size_t>(idx) / kNumElemsPerPack;
                        const size_t elem_idx = static_cast<size_t>(idx) % kNumElemsPerPack;
                        recv_x_scales[static_cast<size_t>(token_idx_out) * kNumElemsPerPack + pack_idx * pack_stride + elem_idx] =
                                extract_required_scale_format<kUseUE8M0>(scale8_cache[round]);
                    }
                }
            } else {
                const auto* src_scales = reinterpret_cast<const send_scale_t*>(
                        reinterpret_cast<const uint8_t*>(src_data) + kHiddenBytes);
                constexpr int kRounds = (kNumScales + WARP_SIZE - 1) / WARP_SIZE;
                #pragma unroll
                for (int round = 0; round < kRounds; ++round) {
                    const int idx = lane_id + round * WARP_SIZE;
                    if (kNumScales % WARP_SIZE == 0 or idx < kNumScales) {
                        const size_t pack_idx = static_cast<size_t>(idx) / kNumElemsPerPack;
                        const size_t elem_idx = static_cast<size_t>(idx) % kNumElemsPerPack;
                        recv_x_scales[static_cast<size_t>(token_idx_out) * kNumElemsPerPack + pack_idx * pack_stride + elem_idx] =
                                extract_required_scale_format<kUseUE8M0>(ld_nc_global(src_scales + idx));
                    }
                }
            }
        } else if constexpr (kUseMXFP4) {
            if constexpr (kMXFP4ScaleRowMajor) {
                auto* recv_x_scales_int4 = reinterpret_cast<int4*>(recv_x_scales);
                constexpr size_t kNumInt4 = kNumScales / sizeof(int4);
                if constexpr (kPrefetchMxfp4Row) {
                    if (kMxfp4RowVecs % WARP_SIZE == 0 or lane_id < kMxfp4RowVecs)
                        recv_x_scales_int4[static_cast<size_t>(token_idx_out) * kNumInt4 + lane_id] = mxfp4_row_cache;
                } else {
                    const auto* src_scales_int4 = reinterpret_cast<const int4*>(
                            reinterpret_cast<const uint8_t*>(src_data) + kHiddenBytes);
                    constexpr int kRounds = static_cast<int>((kNumInt4 + WARP_SIZE - 1) / WARP_SIZE);
                    #pragma unroll
                    for (int round = 0; round < kRounds; ++round) {
                        const int j = lane_id + round * WARP_SIZE;
                        if (kNumInt4 % WARP_SIZE == 0 or static_cast<size_t>(j) < kNumInt4)
                            recv_x_scales_int4[static_cast<size_t>(token_idx_out) * kNumInt4 + j] = ld_nc_global(src_scales_int4 + j);
                    }
                }
            } else {
                const auto* src_scales = reinterpret_cast<const uint16_t*>(
                        reinterpret_cast<const uint8_t*>(src_data) + kHiddenBytes);
                const size_t pack_stride = static_cast<size_t>(num_ranks) * num_max_dispatch_tokens_per_rank;
                constexpr int kNumPack = kNumScales / sizeof(uint16_t);
                auto* recv_x_scales_int16 = reinterpret_cast<uint16_t*>(recv_x_scales);
                if constexpr (kPrefetchMxfp4) {
                    #pragma unroll
                    for (int round = 0; round < kMxfp4Rounds; ++round) {
                        const int j = lane_id + round * WARP_SIZE;
                        if (kMxfp4Vecs % WARP_SIZE == 0 or j < kMxfp4Vecs) {
                            const int2 word = mxfp4_cache[round];
                            const size_t base_off = static_cast<size_t>(token_idx_out) + static_cast<size_t>(4 * j) * pack_stride;
                            recv_x_scales_int16[base_off] = static_cast<uint16_t>(word.x);
                            recv_x_scales_int16[base_off + pack_stride] = static_cast<uint16_t>(static_cast<uint32_t>(word.x) >> 16);
                            recv_x_scales_int16[base_off + 2 * pack_stride] = static_cast<uint16_t>(word.y);
                            recv_x_scales_int16[base_off + 3 * pack_stride] = static_cast<uint16_t>(static_cast<uint32_t>(word.y) >> 16);
                        }
                    }
                } else {
                    const auto* source_words = reinterpret_cast<const int*>(src_scales);
                    constexpr int kHalfPacks = kNumPack / 2;
                    constexpr int kRounds = (kHalfPacks + WARP_SIZE - 1) / WARP_SIZE;
                    #pragma unroll
                    for (int round = 0; round < kRounds; ++round) {
                        const int j = lane_id + round * WARP_SIZE;
                        if (kHalfPacks % WARP_SIZE == 0 or j < kHalfPacks) {
                            const uint32_t word = static_cast<uint32_t>(ld_nc_global(source_words + j));
                            recv_x_scales_int16[static_cast<size_t>(token_idx_out) + static_cast<size_t>(2 * j) * pack_stride] = static_cast<uint16_t>(word);
                            recv_x_scales_int16[static_cast<size_t>(token_idx_out) + static_cast<size_t>(2 * j + 1) * pack_stride] = static_cast<uint16_t>(word >> 16);
                        }
                    }
                    if constexpr (kNumPack % 2 != 0) {
                        if (lane_id == 0)
                            recv_x_scales_int16[static_cast<size_t>(token_idx_out) + static_cast<size_t>(kNumPack - 1) * pack_stride] = ld_nc_global(src_scales + kNumPack - 1);
                    }
                }
            }
        }
    }
};

__device__ __forceinline__ void write_dispatch_send_token_count(
        clock64_t* dump, int sm_id, int num_sms, int thread_id, int num_warps,
        int num_tokens, int num_topk, const int64_t* topk_idx,
        int* shared_block_send_tokens) {
    if (thread_id == 0)
        *shared_block_send_tokens = 0;
    __syncthreads();
    const int warp_id = thread_id / WARP_SIZE;
    const int lane_id = get_lane_id();
    int send_tokens = 0;
    // Match the sender's token assignment: token_idx % num_sms == sm_id.
    for (int64_t token_idx = sm_id + static_cast<int64_t>(warp_id) * num_sms;
         token_idx < num_tokens; token_idx += static_cast<int64_t>(num_sms) * num_warps) {
        for (int i = lane_id; i < num_topk; i += WARP_SIZE)
            send_tokens += __ldg(topk_idx + token_idx * num_topk + i) >= 0;
    }
    if (send_tokens)
        atomicAdd_block(shared_block_send_tokens, send_tokens);
    __syncthreads();
    if (thread_id == 0)
        WRITE_PROFILER_TOKEN_COUNT(dump, sm_id, DISPATCH_SEND_TOKENS, (int64_t)*shared_block_send_tokens);
}

__device__ __forceinline__ void write_dispatch_recv_token_count(
        clock64_t* dump, int sm_id, int num_warp_groups, int num_experts,
        int num_local_experts, int num_ranks, const int64_t* packed_recv_layout_range,
        bool use_expert_major = false) {
    int64_t recv_tokens = 0;
    const int num_tasks = max(0, min(num_warp_groups, num_experts - sm_id * num_warp_groups));
    for (int g = 0; g < num_tasks; ++g) {
        int local_expert_idx, src_rank;
        decode_recv_task(sm_id * num_warp_groups + g, num_ranks, num_local_experts,
                         use_expert_major, local_expert_idx, src_rank);
        int num_recv_tokens, recv_token_begin_idx;
        unpack2(ld_nc_global(packed_recv_layout_range + local_expert_idx * num_ranks + src_rank),
                num_recv_tokens, recv_token_begin_idx);
        recv_tokens += num_recv_tokens;
    }
    WRITE_PROFILER_TOKEN_COUNT(dump, sm_id, DISPATCH_RECV_TOKENS, recv_tokens);
}

// ============================================================================
// Low-latency dispatch kernel
// ============================================================================

template <typename Backend, bool kUseFP8, bool kUseUE8M0, bool kUseINT8, bool kUseMXFP4, int kHidden, int kQuantSize, int kNumBlocksPerSm, bool kIcnOnly, bool kMXFP4ScaleRowMajor, bool kDispatchTokenBalanced = false, bool kMultiSlotTopK = false, bool kEnableProfiler = false>
__global__ __launch_bounds__(1024, kNumBlocksPerSm) void
dispatch(void* packed_recv_x, void* packed_recv_x_scales,
         int64_t* packed_recv_src_info, int64_t* packed_recv_layout_range,
         int* packed_recv_count,
         int* cumulative_local_expert_recv_stats,
         int64_t* dispatch_wait_recv_cost_stats,
         void* rdma_recv_x, int64_t* rdma_recv_count, void* rdma_x,
         const void* x, const int64_t* topk_idx,
         int* atomic_counter_per_expert, int* atomic_finish_counter_per_expert,
         int64_t* next_clean, int num_next_clean_count,
         int num_tokens, int num_max_dispatch_tokens_per_rank,
         int num_topk, int num_experts, int rank, int num_ranks,
         int num_warp_groups, int num_warps_per_group,
         bool round_scale, int phases, volatile uintptr_t* profiler_info,
         typename Backend::Handle comm_handle) {
#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
constexpr bool kSkipCompile = (kNumBlocksPerSm == LL_NUM_BLOCKS_PER_SM * LL_LAUNCH_BOUNDS_HALF_CU_SCALE_FACTOR);
#else
constexpr bool kSkipCompile = false;
#endif
if constexpr (!kSkipCompile) {
    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto thread_id = static_cast<int>(threadIdx.x);
    const auto warp_id = thread_id / WARP_SIZE, lane_id = get_lane_id();
    const auto num_sms = static_cast<int>(gridDim.x);
    const auto num_warps = static_cast<int>(blockDim.x) / WARP_SIZE;
    const int num_local_experts = num_experts / num_ranks;
    const auto dispatch_put_flags = Backend::ll_dispatch_put_flags(num_tokens);
    const auto warp_group_id = warp_id / num_warps_per_group;
    const auto sub_warp_id = warp_id % num_warps_per_group;
    const auto responsible_expert_idx = warp_group_id < num_warp_groups ? sm_id * num_warp_groups + warp_group_id : num_experts;
    // Profiler-local variables must be at function scope so INSPECT can name them
    // even when kEnableProfiler=false (the branch is discarded but names are still
    // looked up). Unused values are DCE'd; no runtime cost when disabled.
    [[maybe_unused]] clock64_t* dump = kEnableProfiler ? reinterpret_cast<clock64_t*>(profiler_info[0]) : nullptr;
    [[maybe_unused]] clock64_t start_time = 0ll;
    [[maybe_unused]] auto work_threads = num_warps * WARP_SIZE;
    if constexpr (kEnableProfiler) {
        if ((not kDispatchTokenBalanced) and (sm_id == num_sms - 1) and (num_experts % num_warp_groups != 0)) {
            work_threads = (num_experts % num_warp_groups) * num_warps_per_group * WARP_SIZE;
        }
        EP_DEVICE_ASSERT(kDispatchTokenBalanced or num_warp_groups < kNumMaxGroupsWithProfiler);
    }

    // Payload & scale geometry
    constexpr bool kUse8Bits = kUseFP8 or kUseINT8;
    constexpr int num_scales = (kQuantSize == 0) ? 1 : kHidden / kQuantSize;
    constexpr size_t hidden_bytes = (kHidden * (kUse8Bits ? sizeof(int8_t) : sizeof(ppu_bfloat16))) >> (kUseMXFP4 ? 2 : 0);
    constexpr int kHiddenInt4 = static_cast<int>(hidden_bytes / sizeof(int4));
    constexpr size_t hidden_int4 = hidden_bytes / sizeof(int4);

    INSPECT(DISPATCH_ENTER, false);

    using scale_t = std::conditional_t<kUseUE8M0, uint8_t, float>;
    using send_scale_t = std::conditional_t<kUseMXFP4, uint8_t, float>;
    using packed_t = std::conditional_t<(kUseMXFP4 and not kMXFP4ScaleRowMajor), uint16_t, typename std::conditional_t<kUseUE8M0, uint32_t, float>>;
    EP_STATIC_ASSERT(sizeof(packed_t) % sizeof(scale_t) == 0, "Invalid vector length");

    // Message package: [int4 header (token_idx + 3 reserved ints)] + [payload] + [aligned scales]
    using vec_t = std::conditional_t<kUseMXFP4, int, typename std::conditional_t<kUse8Bits, int2, int4>>;
    constexpr size_t scales_size = ((num_scales * sizeof(send_scale_t) + sizeof(int4) - 1) / sizeof(int4)) * sizeof(int4);
    constexpr size_t num_bytes_per_msg = sizeof(int4) + (kUse8Bits ? (kHidden + scales_size) : (kUseMXFP4 ? (kHidden >> 1) + scales_size : kHidden * sizeof(ppu_bfloat16)));
    constexpr size_t num_int4_per_msg = num_bytes_per_msg / sizeof(int4);
    EP_STATIC_ASSERT(num_bytes_per_msg % sizeof(int4) == 0, "Invalid message alignment");
    constexpr size_t num_bytes_per_msg_align = ((num_bytes_per_msg + SIZE_512B - 1) / SIZE_512B) * SIZE_512B;
    constexpr int kSharedSendInt4 = ((static_cast<int>(num_int4_per_msg) + 7) / 8) * 8;
    constexpr int kP2pBulkSendInt4 = static_cast<int>(num_bytes_per_msg_align / sizeof(int4));
    EP_STATIC_ASSERT(kSharedSendInt4 <= kP2pBulkSendInt4, "Shared send padding exceeds 512B slot");

    // Warp / chunk unroll & batch parameters derived from payload chunks and per-SM CTA occupancy
    constexpr int kDispatchMaxNumWarps = 1024 / WARP_SIZE;  // from __launch_bounds__(1024, ...)
    constexpr bool kTightRegBudget = (kNumBlocksPerSm > 1);
    constexpr int kSharedSendBatch = kTightRegBudget ? 1 : 4;
    constexpr int kWarpSendUnroll = kUseMXFP4
            ? ((kHidden >= 4096) ? 4 : (kHidden >= 1024 ? kHidden / 1024 : 1))
            : 4;
    constexpr int kPayloadChunks = static_cast<int>((hidden_bytes + SIZE_512B - 1) / SIZE_512B);
    constexpr int kFullChunks = static_cast<int>(hidden_bytes / SIZE_512B);
    // Full-wave copy unroll: under tight half-CU VGPR budget (kNumBlocksPerSm > 1) keep
    // unroll <= 2 for < 16 chunks and 4 for >= 16 chunks to avoid register spills; otherwise
    // <= 8 chunks fit in a single burst (Npack == 1, no double-buffer VGPR overhead).
    // Tail-wave sub-warps always copy <= half a token, so UNROLL <= 2 avoids runtime-Npack spills.
    constexpr int kWarpRecvUnroll = kTightRegBudget
            ? ((kFullChunks < 16) ? (kFullChunks < 2 ? 1 : 2) : 4)
            : ((kFullChunks <= 8) ? (kFullChunks < 1 ? 1 : kFullChunks) : ((kFullChunks < 16) ? 2 : 4));
    constexpr int kWarpRecvTailUnroll = (kFullChunks >= 4 and not kTightRegBudget) ? 2 : 1;

    [[maybe_unused]] __shared__ int shared_block_send_tokens;

    // Sending phase
    if ((phases & LOW_LATENCY_SEND_PHASE) == 0)
        goto LOW_LATENCY_DISPATCH_RECV;

    if (sm_id == num_sms - 1) {
        for (int i = thread_id; i < num_next_clean_count; i += WARP_SIZE * num_warps)
            next_clean[i] = 0;

        for (int i = thread_id; i < num_local_experts; i += WARP_SIZE * num_warps)
            packed_recv_count[i] = 0;
    }

    {
        constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
        EP_STATIC_ASSERT(kHidden % kNumElemsPerRead == 0, "Invalid hidden alignment");
        constexpr size_t hidden_bf16_int4 = kHidden / kNumElemsPerRead;

        // Cap two-bank SMEM staging to leave headroom for co-resident CTAs/SM (including
        // PPU 1.0 64KB CU disperse mode where kNumBlocksPerSm == 2 -> 32KB/CTA ceiling,
        // leaving ~4KB for auxiliary SMEM arrays) and fall back oversized hidden dims to rdma_x.
        constexpr size_t kMaxSharedSendBytes = kTightRegBudget ? (28 * 1024) : (36 * 1024);
        constexpr bool kSharedSendFits = (2 * static_cast<size_t>(kSharedSendInt4) * sizeof(int4)) <= kMaxSharedSendBytes;
        // Enable two-bank SMEM staging on ICN-only paths when it fits in SMEM
        // (legacy non-TB 8-bit keeps its original global-buffer path).
        constexpr bool kSharedSend = kIcnOnly and kSharedSendFits and (not kUse8Bits or kDispatchTokenBalanced);
        constexpr size_t kSharedMessageInt4 = kSharedSend ? static_cast<size_t>(kSharedSendInt4) : 1;
        // Two banks prevent the next token's quantization from overwriting an in-flight send.
        __shared__ int4 shared_message[kSharedSend ? 2 : 1][kSharedMessageInt4];

        // Per-warp SMEM broadcast slots so lane 0 resolves slot/P2P before __syncthreads()
        // without calling __shfl_sync (keeps MXFP4 quant shuffles inlined, zero live VGPRs across sync).
        // Under tight half-CU VGPR budgets (kTightRegBudget), use the lighter direct __shfl_sync path
        // to save both SMEM and live registers across the SEND loop.
        constexpr bool kUseSmemSendResolve = (not kMultiSlotTopK) and (not kTightRegBudget);
        __shared__ uint64_t s_send_p2p[kUseSmemSendResolve ? kDispatchMaxNumWarps : 1];
        __shared__ int s_send_rank[kUseSmemSendResolve ? kDispatchMaxNumWarps : 1];
        __shared__ uint64_t s_send_dst_ptr[(kUseSmemSendResolve and not kIcnOnly) ? kDispatchMaxNumWarps : 1];
        __shared__ int s_send_slot[(kUseSmemSendResolve and not kIcnOnly) ? kDispatchMaxNumWarps : 1];
        __shared__ int s_send_local_exp[(kUseSmemSendResolve and not kIcnOnly) ? kDispatchMaxNumWarps : 1];

        // Map single-slot send warps to upper warps so lower warps (which run quant_process)
        // can overlap next-token quantization with current-token sends.
        const int send_warp_slot = (kDispatchTokenBalanced and not kMultiSlotTopK)
                ? (num_warps - 1 - warp_id)
                : warp_id;

        for (int token_idx = sm_id, send_bank = 0; token_idx < num_tokens; token_idx += num_sms, send_bank ^= 1) {
            const auto* x_int4 = static_cast<const int4*>(x) + token_idx * hidden_bf16_int4;
            int* rdma_x_src_idx = nullptr;
            if constexpr (kSharedSend) {
                rdma_x_src_idx = reinterpret_cast<int*>(shared_message[send_bank]);
            } else {
                rdma_x_src_idx = reinterpret_cast<int*>(static_cast<uint8_t*>(rdma_x) + token_idx * num_bytes_per_msg_align);
            }
            auto* rdma_x_vec = reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(rdma_x_src_idx) + sizeof(int4));
            auto* rdma_x_scales = reinterpret_cast<send_scale_t*>(reinterpret_cast<uint8_t*>(rdma_x_vec) + hidden_bytes);

            // Overlap top-k index read and source token index writes.
            // `send_warp_slot` is this warp's FIRST top-k slot; when num_topk exceeds
            // num_warps (kMultiSlotTopK), the warp walks strided slots below.
            auto dst_expert_idx = send_warp_slot < num_topk
                    ? static_cast<int>(__ldg(topk_idx + static_cast<size_t>(token_idx) * num_topk + send_warp_slot))
                    : -1;
            if (thread_id == 0)
                *reinterpret_cast<int4*>(rdma_x_src_idx) = {token_idx, 0, 0, 0};

            // Quantize / copy hidden vector into staging buffer
            quant_process<kUseFP8, kUseINT8, kUseMXFP4, kQuantSize, kHidden, not kTightRegBudget>(
                    x_int4, rdma_x_vec, rdma_x_scales, thread_id, num_warps, round_scale);

            auto resolve_send_to_smem = [&](int expert_idx) {
                const int slot_idx = atomicAdd(atomic_counter_per_expert + expert_idx, 1);
                const uint32_t u_exp = static_cast<uint32_t>(expert_idx);
                const uint32_t u_local = static_cast<uint32_t>(num_local_experts);
                const int dst_rank = static_cast<int>(u_exp / u_local);
                const int dst_expert_local_idx = static_cast<int>(u_exp % u_local);
                const uint64_t dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_x) +
                                         (static_cast<size_t>(dst_expert_local_idx) * num_ranks + rank) * num_max_dispatch_tokens_per_rank * num_bytes_per_msg_align +
                                         static_cast<size_t>(slot_idx) * num_bytes_per_msg_align;
                s_send_p2p[warp_id] = Backend::p2p_ptr(comm_handle, dst_ptr, rank, dst_rank);
                s_send_rank[warp_id] = dst_rank;
                if constexpr (not kIcnOnly) {
                    s_send_dst_ptr[warp_id] = dst_ptr;
                    s_send_slot[warp_id] = slot_idx;
                    s_send_local_exp[warp_id] = dst_expert_local_idx;
                }
            };

            // On the first token, all warps enter quant_process together so upper warps can
            // hide slot reservation + P2P lookup before __syncthreads(). On subsequent tokens,
            // lower warps already ran ahead during the prior send; deferring resolution past
            // __syncthreads() releases lower warps immediately for the next bank's quant and
            // decouples per-warp contended atomics from blocking sibling send warps at the sync.
            const bool pre_resolve_send = (token_idx == sm_id);
            if constexpr (kUseSmemSendResolve) {
                if (pre_resolve_send and dst_expert_idx >= 0 and lane_id == 0)
                    resolve_send_to_smem(dst_expert_idx);
            }
            __syncthreads();
            INSPECT(DISPATCH_QUANT, true)

            // Issue sends, one warp per top-k slot (`kMultiSlotTopK` stays a compile-time
            // branch so the common single-slot path avoids loop back-edge register spills).
            auto send_slot_resolved = [&](int slot_idx, int dst_rank, int dst_expert_local_idx, uint64_t dst_ptr, uint64_t dst_p2p_ptr) {
                const auto src_ptr = reinterpret_cast<uint64_t>(rdma_x_src_idx);
                if constexpr (kIcnOnly) {
                    send_p2p_payload<kSharedSend, kSharedSendInt4, kSharedSendBatch, kP2pBulkSendInt4, static_cast<int>(num_int4_per_msg), kWarpSendUnroll>(
                            reinterpret_cast<const int4*>(src_ptr), reinterpret_cast<int4*>(dst_p2p_ptr), lane_id, dst_rank != rank);
                } else {
                    if (dst_p2p_ptr == 0) {
                        typename Backend::template Comm<false, 1, TeamKind::World> comm(comm_handle, dst_expert_local_idx, rank);
                        comm.put_data_warp(reinterpret_cast<void*>(dst_ptr), reinterpret_cast<void*>(src_ptr), num_bytes_per_msg, dst_rank, lane_id, slot_idx, dispatch_put_flags);
                    } else {
                        send_p2p_payload<false, kSharedSendInt4, kSharedSendBatch, kP2pBulkSendInt4, static_cast<int>(num_int4_per_msg), kWarpSendUnroll>(
                                reinterpret_cast<const int4*>(src_ptr), reinterpret_cast<int4*>(dst_p2p_ptr), lane_id, dst_rank != rank);
                    }
                }
            };
            auto send_slot_direct = [&](int expert_idx) {
                int slot_idx = lane_id == 0 ? atomicAdd(atomic_counter_per_expert + expert_idx, 1) : 0;
                slot_idx = __shfl_sync(0xffffffff, slot_idx, 0);
                const uint32_t u_exp = static_cast<uint32_t>(expert_idx);
                const uint32_t u_local = static_cast<uint32_t>(num_local_experts);
                const auto dst_rank = static_cast<int>(u_exp / u_local);
                const auto dst_expert_local_idx = static_cast<int>(u_exp % u_local);
                const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_x) +
                                     (static_cast<size_t>(dst_expert_local_idx) * num_ranks + rank) * num_max_dispatch_tokens_per_rank * num_bytes_per_msg_align +
                                     static_cast<size_t>(slot_idx) * num_bytes_per_msg_align;
                const auto dst_p2p_ptr = Backend::p2p_ptr(comm_handle, dst_ptr, rank, dst_rank);
                send_slot_resolved(slot_idx, dst_rank, dst_expert_local_idx, dst_ptr, dst_p2p_ptr);
            };

            if constexpr (not kMultiSlotTopK) {
                if (dst_expert_idx >= 0) {
                    if constexpr (kUseSmemSendResolve) {
                        if (not pre_resolve_send) {
                            if (lane_id == 0)
                                resolve_send_to_smem(dst_expert_idx);
                            syncwarp_full();
                        }
                        const uint64_t dst_p2p_ptr = s_send_p2p[warp_id];
                        const int dst_rank = s_send_rank[warp_id];
                        const uint64_t dst_ptr = kIcnOnly ? 0 : s_send_dst_ptr[warp_id];
                        const int slot_idx = kIcnOnly ? 0 : s_send_slot[warp_id];
                        const int dst_expert_local_idx = kIcnOnly ? 0 : s_send_local_exp[warp_id];
                        send_slot_resolved(slot_idx, dst_rank, dst_expert_local_idx, dst_ptr, dst_p2p_ptr);
                    } else {
                        send_slot_direct(dst_expert_idx);
                    }
                }
            } else {
                // A warp serves slots {warp_id, warp_id + num_warps, ...}.
                for (int slot_id = warp_id; slot_id < num_topk; slot_id += num_warps) {
                    const int expert_idx = slot_id == warp_id
                            ? dst_expert_idx
                            : static_cast<int>(__ldg(topk_idx + static_cast<size_t>(token_idx) * num_topk + slot_id));
                    if (expert_idx < 0)
                        continue;
                    send_slot_direct(expert_idx);
                }
            }
            INSPECT(DISPATCH_SEND_DATA, true);
        }
    }
    cg::this_grid().sync();
    INSPECT(DISPATCH_SEND_DATA, true);

    {
        // ICN stores support lane-parallel notifications; RDMA callbacks require warp leaders.
        const int count_expert_idx = kIcnOnly
                ? (thread_id < num_warp_groups ? sm_id * num_warp_groups + thread_id : num_experts)
                : (sub_warp_id == 0 and lane_id == 0 ? responsible_expert_idx : num_experts);
        if (count_expert_idx < num_experts) {
            const uint32_t u_exp = static_cast<uint32_t>(count_expert_idx);
            const uint32_t u_local = static_cast<uint32_t>(num_local_experts);
            const auto dst_rank = static_cast<int>(u_exp / u_local);
            const auto dst_expert_local_idx = static_cast<int>(u_exp % u_local);
            const auto num_tokens_sent = ld_volatile_global(atomic_counter_per_expert + count_expert_idx);
            const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_count + dst_expert_local_idx * num_ranks + rank);
            const auto dst_p2p_ptr = Backend::p2p_ptr(comm_handle, dst_ptr, rank, dst_rank);
            if constexpr (kIcnOnly) {
                st_p2p_notify_post_grid_sync(reinterpret_cast<int64_t*>(dst_p2p_ptr), static_cast<int64_t>(-num_tokens_sent - 1));
            } else {
                if (dst_p2p_ptr == 0) {
                    if constexpr (Backend::kind == BackendKind::Sailshmem) {
                        Backend::notify_set(comm_handle, reinterpret_cast<void*>(dst_ptr),
                                            static_cast<int64_t>(-num_tokens_sent - 1),
                                            dst_rank, dst_expert_local_idx);
                    } else {
                        // Preserve GIN's existing positive fetch-and-add wire value;
                        // the receive side converts it to the common negative count.
                        Backend::notify_set(comm_handle, reinterpret_cast<void*>(dst_ptr),
                                            static_cast<int64_t>(num_tokens_sent + 1),
                                            dst_rank, dst_expert_local_idx);
                    }
                } else {
                    st_p2p_notify_post_grid_sync(reinterpret_cast<int64_t*>(dst_p2p_ptr), static_cast<int64_t>(-num_tokens_sent - 1));
                }
            }

            // Clean workspace for next use
            atomic_counter_per_expert[count_expert_idx] = 0;
        }
    }
    if constexpr (not kIcnOnly)
        __syncwarp();
    INSPECT(DISPATCH_SEND_COUNT, false);

    // Receiving phase
    LOW_LATENCY_DISPATCH_RECV:
    if ((phases & LOW_LATENCY_RECV_PHASE) == 0)
        goto LOW_LATENCY_DISPATCH_FINALIZE;

    // `packed_recv_count` zeroing is visible through the first grid barrier (or SEND kernel completion).
    INSPECT(DISPATCH_SYNC, false);

    // Receiving and packing
    if constexpr (not kDispatchTokenBalanced) {
        if (responsible_expert_idx < num_experts) {
            const uint32_t u_resp = static_cast<uint32_t>(responsible_expert_idx);
            const uint32_t u_local = static_cast<uint32_t>(num_local_experts);
            const auto src_rank = static_cast<int>(u_resp / u_local);
            const auto local_expert_idx = static_cast<int>(u_resp % u_local);
            const size_t expert_token_base = static_cast<size_t>(local_expert_idx) * num_ranks * num_max_dispatch_tokens_per_rank;
            const auto* rdma_recv_x_uint8 = static_cast<const uint8_t*>(rdma_recv_x) +
                    (expert_token_base + static_cast<size_t>(src_rank) * num_max_dispatch_tokens_per_rank) * num_bytes_per_msg_align;
            auto* recv_x_int4 = static_cast<int4*>(packed_recv_x) + expert_token_base * hidden_int4;
            auto* recv_src_info = packed_recv_src_info + expert_token_base;
            auto* recv_range = packed_recv_layout_range + static_cast<size_t>(local_expert_idx) * num_ranks;
            constexpr size_t kScaleAlign = sizeof(float) / sizeof(scale_t);
            constexpr size_t num_aligned_scales = ((static_cast<size_t>(num_scales) + kScaleAlign - 1) / kScaleAlign) * kScaleAlign;
            auto* recv_x_scales = reinterpret_cast<scale_t*>(packed_recv_x_scales) + expert_token_base * num_aligned_scales;

            // Shared between sub-warps in warp groups
            __shared__ int shared_num_recv_tokens[kDispatchMaxNumWarps], shared_recv_token_begin_idx[kDispatchMaxNumWarps];

            // Wait tokens to arrive
            int num_recv_tokens, recv_token_begin_idx;
            if (sub_warp_id == 0 and lane_id == 0) {
                auto wait_start = clock64();
                int64_t recv_value = 0;
                auto src_p2p_ptr = Backend::p2p_ptr(comm_handle, reinterpret_cast<uint64_t>(rdma_recv_count + local_expert_idx * num_ranks + src_rank), rank, src_rank);
                if constexpr (Backend::kind == BackendKind::Sailshmem && !kIcnOnly)
                    if (src_p2p_ptr == 0)
                        recv_value = Backend::consume_notify(
                                comm_handle, src_rank, local_expert_idx,
                                rdma_recv_count + local_expert_idx * num_ranks + src_rank);
                if (recv_value == 0)
                    while ((recv_value = ld_acquire_sys_global(rdma_recv_count + local_expert_idx * num_ranks + src_rank)) == 0);
                auto wait_recv_cost = clock64() - wait_start;
                if constexpr (Backend::kind == BackendKind::PcclGin)
                    if (src_p2p_ptr == 0) recv_value = -recv_value;
                num_recv_tokens = -static_cast<int>(recv_value) - 1;
                recv_token_begin_idx = num_recv_tokens > 0 ? atomicAdd(packed_recv_count + local_expert_idx, num_recv_tokens) : 0;
                shared_num_recv_tokens[warp_group_id] = num_recv_tokens;
                shared_recv_token_begin_idx[warp_group_id] = recv_token_begin_idx;
                recv_range[src_rank] = pack2<int, int64_t>(num_recv_tokens, recv_token_begin_idx);
                if (cumulative_local_expert_recv_stats != nullptr and num_recv_tokens > 0)
                    atomicAdd(cumulative_local_expert_recv_stats + local_expert_idx, num_recv_tokens);
                if (dispatch_wait_recv_cost_stats != nullptr)
                    atomicAdd(reinterpret_cast<unsigned long long*>(dispatch_wait_recv_cost_stats + src_rank),
                              wait_recv_cost);
            }
            asm volatile("ppu.bar.sync %0, %1;" :: "r"(warp_group_id + 1), "r"(num_warps_per_group * WARP_SIZE));
            num_recv_tokens = shared_num_recv_tokens[warp_group_id];
            recv_token_begin_idx = shared_recv_token_begin_idx[warp_group_id];
            INSPECT_PARTIAL(DISPATCH_WAIT, false);

            if constexpr (kUseMXFP4) {
                EP_STATIC_ASSERT(num_scales <= 256, "MXFP4 num_scales exceeds layout limit");
            } else if constexpr (kUse8Bits) {
                EP_STATIC_ASSERT(num_scales <= 128, "8-bit num_scales exceeds layout limit");
            }

            RecvScaleTransfer<kUse8Bits, kUseUE8M0, kUseMXFP4, kMXFP4ScaleRowMajor,
                              hidden_bytes, num_scales, false, scale_t, send_scale_t, packed_t> scale_xfer;
            for (int i = sub_warp_id; i < num_recv_tokens; i += num_warps_per_group) {
                const auto* src_src_idx = reinterpret_cast<const int*>(rdma_recv_x_uint8 + i * num_bytes_per_msg_align);
                if (lane_id == 0)
                    recv_src_info[recv_token_begin_idx + i] = pack2<int, int64_t>(ld_nc_global(src_src_idx), src_rank);
                __syncwarp();

                const auto* src_data = reinterpret_cast<const int4*>(reinterpret_cast<const uint8_t*>(src_src_idx) + sizeof(int4));
                auto* dst_data = recv_x_int4 + (recv_token_begin_idx + i) * hidden_int4;
                RemoteBulkCopy<int4, kWarpRecvUnroll, false>(src_data, dst_data, kHiddenInt4, lane_id);

                if constexpr (kUse8Bits or kUseMXFP4) {
                    scale_xfer.store(src_data, recv_x_scales, recv_token_begin_idx + i,
                                     num_ranks, num_max_dispatch_tokens_per_rank, lane_id);
                }
            }
        }
    } else {
        // Token-balanced recv: Phase 1 polls all tasks owned by this CTA in parallel,
        // Warp 0 builds a prefix sum (plus CTA-level atomicAdd aggregation whenever all
        // tasks in this CTA share one local expert), and Phase 2 distributes flattened
        // tokens evenly across all warps in the CTA.
        const int first_task_idx = sm_id * num_warp_groups;
        const int num_tasks_this_block = max(0, min(num_warp_groups, num_experts - first_task_idx));
        constexpr size_t kScaleAlign = sizeof(float) / sizeof(scale_t);
        constexpr size_t num_aligned_scales = ((static_cast<size_t>(num_scales) + kScaleAlign - 1) / kScaleAlign) * kScaleAlign;
        const bool use_expert_major = dispatch_use_expert_major(phases);
        // When every task in this CTA maps to the same local expert (always true when
        // num_local_experts == 1, and in split-RECV expert-major mode whenever the CTA
        // stays within one expert), aggregate packed_recv_count into a single CTA atomicAdd.
        bool all_same_expert = false;
        int shared_local_expert = 0;
        if (num_tasks_this_block > 1) {
            if (num_local_experts == 1) {
                all_same_expert = true;
            } else if (use_expert_major) {
                const uint32_t u_ranks = static_cast<uint32_t>(num_ranks);
                const uint32_t first_exp = static_cast<uint32_t>(first_task_idx) / u_ranks;
                const uint32_t last_exp = static_cast<uint32_t>(first_task_idx + num_tasks_this_block - 1) / u_ranks;
                if (first_exp == last_exp) {
                    all_same_expert = true;
                    shared_local_expert = static_cast<int>(first_exp);
                }
            }
        }

        __shared__ int s_num_recv_tokens[kDispatchMaxNumWarps];
        __shared__ int s_recv_token_begin_idx[kDispatchMaxNumWarps];
        __shared__ int s_src_rank[kDispatchMaxNumWarps];
        __shared__ int s_local_expert[kDispatchMaxNumWarps];
        __shared__ int s_prefix_sum[kDispatchMaxNumWarps + 1];
        __shared__ int s_cta_atomic_base;

        // Phase 1: Parallel-warp wait across this CTA's tasks.
        if (warp_id < num_tasks_this_block) {
            int local_expert_idx_t, src_rank_t;
            decode_recv_task(first_task_idx + warp_id, num_ranks, num_local_experts,
                             use_expert_major, local_expert_idx_t, src_rank_t);
            if (lane_id == 0) {
                const auto wait_start = (dispatch_wait_recv_cost_stats != nullptr) ? clock64() : 0ll;
                const int nrt = wait_recv_count<Backend, kIcnOnly>(
                        comm_handle, rdma_recv_count, rank, src_rank_t, local_expert_idx_t, num_ranks);
                const auto wait_recv_cost = (dispatch_wait_recv_cost_stats != nullptr) ? (clock64() - wait_start) : 0ll;
                s_num_recv_tokens[warp_id] = nrt;
                s_src_rank[warp_id] = src_rank_t;
                s_local_expert[warp_id] = local_expert_idx_t;
                if (not all_same_expert) {
                    const int begin = nrt > 0 ? atomicAdd(packed_recv_count + local_expert_idx_t, nrt) : 0;
                    s_recv_token_begin_idx[warp_id] = begin;
                    packed_recv_layout_range[local_expert_idx_t * num_ranks + src_rank_t] = pack2<int, int64_t>(nrt, begin);
                    if (cumulative_local_expert_recv_stats != nullptr and nrt > 0)
                        atomicAdd(cumulative_local_expert_recv_stats + local_expert_idx_t, nrt);
                }
                if (dispatch_wait_recv_cost_stats != nullptr)
                    atomicAdd(reinterpret_cast<unsigned long long*>(dispatch_wait_recv_cost_stats + src_rank_t),
                              wait_recv_cost);
            }
        }
        __syncthreads();
        INSPECT(DISPATCH_WAIT, false);

        if (warp_id == 0) {
            const int count = lane_id < num_tasks_this_block ? s_num_recv_tokens[lane_id] : 0;
            int prefix = count;
            #pragma unroll
            for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
                const int previous = __shfl_up_sync(0xffffffff, prefix, offset);
                if (lane_id >= offset)
                    prefix += previous;
            }
            s_prefix_sum[lane_id] = prefix - count;
            if (lane_id == WARP_SIZE - 1)
                s_prefix_sum[WARP_SIZE] = prefix;
            if (all_same_expert) {
                syncwarp_full();
                const int tot = s_prefix_sum[WARP_SIZE];
                if (tot > 0) {
                    if (lane_id == 0) {
                        s_cta_atomic_base = atomicAdd(packed_recv_count + shared_local_expert, tot);
                        if (cumulative_local_expert_recv_stats != nullptr)
                            atomicAdd(cumulative_local_expert_recv_stats + shared_local_expert, tot);
                    }
                    syncwarp_full();
                }
                if (lane_id < num_tasks_this_block) {
                    const int begin = count > 0 ? (s_cta_atomic_base + (prefix - count)) : 0;
                    s_recv_token_begin_idx[lane_id] = begin;
                    packed_recv_layout_range[shared_local_expert * num_ranks + s_src_rank[lane_id]] =
                            pack2<int, int64_t>(count, begin);
                }
            }
        }
        __syncthreads();

        // Phase 2: All warps collaborate to copy flattened tokens.
        const int total_tokens_this_block = s_prefix_sum[WARP_SIZE];
        if (total_tokens_this_block > 0) {
            const auto plan = make_recv_wave_plan<kHiddenInt4, kPayloadChunks>(
                    total_tokens_this_block, num_warps, warp_id);
            RecvScaleTransfer<kUse8Bits, kUseUE8M0, kUseMXFP4, kMXFP4ScaleRowMajor,
                              hidden_bytes, num_scales, true, scale_t, send_scale_t, packed_t> scale_xfer;

            for (int wave_base = 0; wave_base < total_tokens_this_block; wave_base += num_warps) {
                const bool is_tail_wave = (wave_base >= plan.full_tokens);
                const int flat_idx = wave_base + (is_tail_wave ? plan.tail_warp_offset : warp_id);
                if (flat_idx >= total_tokens_this_block)
                    break;
                const int wpt = is_tail_wave ? plan.tail_wpt : 1;
                const int sub_warp = is_tail_wave ? plan.tail_sub_warp : 0;
                const int slice_begin_int4 = is_tail_wave ? plan.tail_slice_begin_int4 : 0;
                const int slice_len_int4 = is_tail_wave ? plan.tail_slice_len_int4 : kHiddenInt4;

                const int task = __popc(ballot_sync_full(
                        lane_id + 1 < num_tasks_this_block and flat_idx >= s_prefix_sum[lane_id + 1]));
                const int local_token_idx = flat_idx - s_prefix_sum[task];

                const auto src_rank_t = s_src_rank[task];
                const auto local_expert_idx_t = s_local_expert[task];
                const int token_idx_out = s_recv_token_begin_idx[task] + local_token_idx;

                const size_t expert_token_base = static_cast<size_t>(local_expert_idx_t) * num_ranks * num_max_dispatch_tokens_per_rank;
                const auto* rdma_recv_x_uint8 = static_cast<const uint8_t*>(rdma_recv_x) +
                        (expert_token_base + static_cast<size_t>(src_rank_t) * num_max_dispatch_tokens_per_rank) * num_bytes_per_msg_align;
                auto* recv_x_int4 = static_cast<int4*>(packed_recv_x) + expert_token_base * hidden_int4;
                auto* recv_src_info = packed_recv_src_info + expert_token_base;
                auto* recv_x_scales = reinterpret_cast<scale_t*>(packed_recv_x_scales) + expert_token_base * num_aligned_scales;

                // Prefetch source token index across all 32 lanes (warp-uniform sub_warp == 0,
                // zero lane divergence -> no syncwarp before RemoteBulkCopy) to overlap HBM latency.
                const auto* src_src_idx = reinterpret_cast<const int*>(rdma_recv_x_uint8 + local_token_idx * num_bytes_per_msg_align);
                int src_idx_val = 0;
                if (sub_warp == 0)
                    src_idx_val = ld_nc_global(src_src_idx);

                const auto* src_data = reinterpret_cast<const int4*>(reinterpret_cast<const uint8_t*>(src_src_idx) + sizeof(int4));
                scale_xfer.prefetch(src_data, lane_id, sub_warp == wpt - 1);

                auto* dst_data = recv_x_int4 + token_idx_out * hidden_int4;
                if (not is_tail_wave) {
                    RemoteBulkCopy<int4, kWarpRecvUnroll, false>(src_data, dst_data, kHiddenInt4, lane_id);
                } else if (slice_len_int4 > 0) {
                    RemoteBulkCopy<int4, kWarpRecvTailUnroll, false>(
                            src_data + slice_begin_int4, dst_data + slice_begin_int4, slice_len_int4, lane_id);
                }

                if (sub_warp == 0 and lane_id == 0)
                    recv_src_info[token_idx_out] = pack2<int, int64_t>(src_idx_val, src_rank_t);

                if constexpr (kUse8Bits or kUseMXFP4) {
                    if (sub_warp == wpt - 1)
                        scale_xfer.store(src_data, recv_x_scales, token_idx_out,
                                         num_ranks, num_max_dispatch_tokens_per_rank, lane_id);
                }
            }
        }
    }
    INSPECT(DISPATCH_RECV, false);

    LOW_LATENCY_DISPATCH_FINALIZE:
    if constexpr (kEnableProfiler) {
        if (phases & LOW_LATENCY_SEND_PHASE) {
            if (dump)
                write_dispatch_send_token_count(dump, sm_id, num_sms, thread_id, num_warps,
                    num_tokens, num_topk, topk_idx, &shared_block_send_tokens);
        }
        if (phases & LOW_LATENCY_RECV_PHASE) {
            if (dump and thread_id == 0)
                write_dispatch_recv_token_count(dump, sm_id, num_warp_groups, num_experts,
                    num_local_experts, num_ranks, packed_recv_layout_range,
                    kDispatchTokenBalanced and dispatch_use_expert_major(phases));
            start_time = 0ll;
            INSPECT(DISPATCH_EXIT, false);
        }
    }
}
}

} // namespace internode_ll

} // namespace deep_ep::legacy
