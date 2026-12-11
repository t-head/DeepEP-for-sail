#pragma once

#include <deep_ep/legacy/impls/internode_ll_defs.cuh>
#include <deep_ep/legacy/common/backend_traits.cuh>
#include <deep_ep/legacy/common/utils.cuh>

namespace deep_ep::legacy {

namespace internode_ll {

template<bool kUseFP8, bool kUseINT8, bool kUseMXFP4, int kQuantSize, typename T, typename ScalesType>
__device__ __forceinline__ void quant_process(const int4* x_int4, T *rdma_x_vec, ScalesType *rdma_x_scales, const int thread_id, int num_warps_per_group, int warp_group_id, int hidden, bool round_scale) {
    EP_DEVICE_ASSERT(false);
}

template<>
__device__ __forceinline__ void quant_process<false, false, false, QUANT_SIZE_CHANNEL, int4, float>(const int4* x_int4, int4 *rdma_x_vec, float *rdma_x_scales, const int thread_id, int num_warps_per_group, int warp_group_id, int hidden, bool round_scale) {
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
    const size_t hidden_bf16_int4 = hidden / kNumElemsPerRead;
    #pragma unroll
    for (int i = thread_id; i < hidden_bf16_int4; i += num_warps_per_group * 32) {
        // Read
        auto int4_value = __ldg(x_int4 + i);
        rdma_x_vec[i] = int4_value;
    }
}

template<>
__device__ __forceinline__ void quant_process<true, false, false, QUANT_SIZE_GROUP_128, int2, float>(const int4* x_int4, int2 *rdma_x_vec, float *rdma_x_scales, const int thread_id, int num_warps_per_group, int warp_group_id, int hidden, bool round_scale) {
#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
    constexpr int kNumPerChannels = 128;
    const auto lane_id = get_lane_id();
    const size_t hidden_bf16_int4 = hidden / kNumElemsPerRead;
    EP_STATIC_ASSERT(kNumElemsPerRead * 32 % kNumPerChannels == 0, "Invalid vectorization");
    EP_STATIC_ASSERT(kNumElemsPerRead * 32 / kNumPerChannels == 2, "Invalid vectorization");
    #pragma unroll
    for (int i = thread_id; i < hidden_bf16_int4; i += num_warps_per_group * 32) {
        // Read
        auto int4_value = __ldg(x_int4 + i);

        // Calculate local amax
        auto bf16_values = reinterpret_cast<ppu_bfloat16*>(&int4_value);
        float fp32_values[kNumElemsPerRead];
        float amax = kFP8Margin, scale, scale_inv;
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead; ++ j) {
            fp32_values[j] = static_cast<float>(bf16_values[j]);
            amax = fmaxf(amax, fabsf(fp32_values[j]));
        }

        // Reduce amax and scale
        amax = half_warp_reduce_max(amax);
        calculate_fp8_scales(amax, scale, scale_inv, round_scale);
        if (lane_id == 0 or lane_id == 16)
            rdma_x_scales[i * kNumElemsPerRead / 128] = scale_inv;

        // Cast into send buffer
        int2 int2_value;
        auto fp8x2_values = reinterpret_cast<__hg_fp8x2_storage_t*>(&int2_value);
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead; j += 2) {
            float2 fp32x2 = {fp32_values[j] * scale, fp32_values[j + 1] * scale};
            fp8x2_values[j / 2] = __hg_cvt_float2_to_fp8x2(fp32x2, __HG_SATFINITE, __HG_E4M3);
        }
        rdma_x_vec[i] = int2_value;
    }
#endif
}

template<>
__device__ __forceinline__ void quant_process<true, false, false, QUANT_SIZE_CHANNEL, int2, float>(const int4* x_int4, int2 *rdma_x_vec, float *rdma_x_scales, const int thread_id, int num_warps_per_group, int warp_group_id, int hidden, bool round_scale) {
#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
    const auto warp_id = thread_id / 32, lane_id = get_lane_id();
    const size_t hidden_bf16_int4 = hidden / kNumElemsPerRead;

    float amax = 1e-6, scale, scale_inv;
    static __shared__ float blockMax[32];

    EP_DEVICE_ASSERT(warp_id < 32);

    #pragma unroll
    for (int i = thread_id; i < hidden_bf16_int4; i += num_warps_per_group * 32) {
        // Read
        auto int4_value = __ldg(x_int4 + i);

        // Calculate local amax
        auto bf16_values = reinterpret_cast<ppu_bfloat16*>(&int4_value);
        float fp32_values[kNumElemsPerRead];
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead; ++ j) {
            fp32_values[j] = type_cast<float, ppu_bfloat16>(bf16_values[j]);
            amax = fmaxf(amax, fabsf(fp32_values[j]));
        }
    }
    // reduce warp amax and store it
    amax = warp_reduce_max(amax);
    if (lane_id == 0) blockMax[warp_id] = amax;

    // worker threads sync
    sync_warps(num_warps_per_group * 32, warp_group_id+1);

    // reduce final block max
    amax = (lane_id < num_warps_per_group) ? blockMax[lane_id]: 1e-6;
    amax = warp_reduce_max(amax);
    calculate_fp8_scales(amax, scale, scale_inv, round_scale);
    if (thread_id == 0)
        rdma_x_scales[0] = scale_inv;

    // Cast into send buffer
    #pragma unroll
    for (int i = thread_id; i < hidden_bf16_int4; i += num_warps_per_group * 32) {
        // Read
        auto int4_value = __ldg(x_int4 + i);

        int2 int2_value;
        auto fp8x2_values = reinterpret_cast<__hg_fp8x2_storage_t*>(&int2_value);
        auto bf16_values = reinterpret_cast<ppu_bfloat16*>(&int4_value);
        float fp32_values[kNumElemsPerRead];
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead; j += 2) {
            fp32_values[j] = type_cast<float, ppu_bfloat16>(bf16_values[j]);
            fp32_values[j+1] = type_cast<float, ppu_bfloat16>(bf16_values[j+1]);
            float2 fp32x2 = {fp32_values[j] * scale, fp32_values[j+1] * scale};
            fp8x2_values[j / 2] = __hg_cvt_float2_to_fp8x2(fp32x2, __HG_SATFINITE, __HG_E4M3);
        }
        rdma_x_vec[i] = int2_value;
    }
#endif
}


#if defined(HGGC_VERSION) && HGGC_VERSION >= 12080
template<>
__device__ __forceinline__ void quant_process<false, false, true, QUANT_SIZE_GROUP_32, int, uint8_t>(const int4* x_int4, int *rdma_x_vec, uint8_t *rdma_x_scales, const int thread_id, int num_warps_per_group, int warp_group_id, int hidden, bool round_scale) {
#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
    constexpr int kNumPerChannels = 32;
    const auto lane_id = get_lane_id();
    const size_t hidden_bf16_int4 = hidden / kNumElemsPerRead;
    EP_STATIC_ASSERT(kNumElemsPerRead * 32 % kNumPerChannels == 0, "Invalid vectorization");
    EP_STATIC_ASSERT(kNumElemsPerRead * 32 / kNumPerChannels == 8, "Invalid vectorization");
    #pragma unroll
    for (int i = thread_id; i < hidden_bf16_int4; i += num_warps_per_group * 32) {
        // Read
        auto int4_value = __ldg(x_int4 + i);
        // Calculate local amax
        __ppu_bfloat162 local_v2[kNumElemsPerRead / 2];
#if defined(DEEPEP_USE_SDK_2V3)
        __ppu_bfloat162 amax2 = __hg_float2bfloat162_rn(0.0f);
#else
        __ppu_bfloat162 amax2 = __float2bfloat162_rn(0.0f);
#endif
        __ppu_bfloat16 scale;
        uint8_t scale_inv;
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead / 2; j++) {
            local_v2[j] = reinterpret_cast<const __ppu_bfloat162*>(&int4_value)[j];
            amax2 = __hmax2(amax2, __habs2(local_v2[j]));
        }
        __ppu_bfloat16 amax = __hmax(amax2.x, amax2.y);

        // Reduce amax and scale
        amax = __hmax(amax, __shfl_xor_sync(0xffffffff, amax, 2, 4));
        amax = __hmax(amax, __shfl_xor_sync(0xffffffff, amax, 1, 4));
        calculate_mxfp4_scales_bf16(amax, scale, scale_inv, round_scale);
        uint32_t v = (uint32_t)scale_inv;
        uint32_t b0 = v;
        uint32_t b1 = __shfl_sync(0xffffffff, v, 4);
        uint32_t b2 = __shfl_sync(0xffffffff, v, 8);
        uint32_t b3 = __shfl_sync(0xffffffff, v, 12);
        uint32_t b4 = __shfl_sync(0xffffffff, v, 16);
        uint32_t b5 = __shfl_sync(0xffffffff, v, 20);
        uint32_t b6 = __shfl_sync(0xffffffff, v, 24);
        uint32_t b7 = __shfl_sync(0xffffffff, v, 28);
        if (lane_id == 0) {
            uint64_t pack = ((uint64_t)b0 << 0)  | ((uint64_t)b1 << 8)  |
                            ((uint64_t)b2 << 16) | ((uint64_t)b3 << 24) |
                            ((uint64_t)b4 << 32) | ((uint64_t)b5 << 40) |
                            ((uint64_t)b6 << 48) | ((uint64_t)b7 << 56);
            ((uint64_t*)rdma_x_scales)[i / 32] = pack;
        }
        // Cast into send buffer
        int int_value;
        auto fp4x2_values = reinterpret_cast<__hg_fp8_storage_t*>(&int_value);
#if defined(DEEPEP_USE_SDK_2V3)
        __ppu_bfloat162 scale2 = __hg_halves2bfloat162(scale, scale);
#else
        __ppu_bfloat162 scale2 = __halves2bfloat162(scale, scale);
#endif
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead / 2; j++) {
            __ppu_bfloat162 bf16x2 =__hmul2(local_v2[j], scale2);
#if defined(DEEPEP_USE_SDK_2V3)
            fp4x2_values[j] = cvt_float2_to_fp4x2(__hg_bfloat1622float2(bf16x2));
#else
            fp4x2_values[j] = cvt_float2_to_fp4x2(__bfloat1622float2(bf16x2));
#endif
        }
        rdma_x_vec[i] = int_value;
    }
#endif
}
#endif

template<>
__device__ __forceinline__ void quant_process<false, true, false, QUANT_SIZE_GROUP_128, int2, float>(const int4* x_int4, int2 *rdma_x_vec, float *rdma_x_scales, const int thread_id, int num_warps_per_group, int warp_group_id, int hidden, bool round_scale) {
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
    constexpr int kNumPerChannels = 128;
    constexpr float kINT8Amax = 127.0f, kINT8AmaxInv = 1.0f / kINT8Amax;
    const auto lane_id = get_lane_id();
    const size_t hidden_bf16_int4 = hidden / kNumElemsPerRead;
    EP_STATIC_ASSERT(kNumElemsPerRead * 32 % kNumPerChannels == 0, "Invalid vectorization");
    EP_STATIC_ASSERT(kNumElemsPerRead * 32 / kNumPerChannels == 2, "Invalid vectorization");

    #pragma unroll
    for (int i = thread_id; i < hidden_bf16_int4; i += num_warps_per_group * 32) {
        // Read
        auto int4_value = __ldg(x_int4 + i);

        // Calculate local amax
        auto bf16_values = reinterpret_cast<ppu_bfloat16*>(&int4_value);
        float fp32_values[kNumElemsPerRead];
        float amax = 1e-6, scale, scale_inv;
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead; ++ j) {
            fp32_values[j] = type_cast<float, ppu_bfloat16>(bf16_values[j]);
            amax = fmaxf(amax, fabsf(fp32_values[j]));
        }

        // Reduce amax and scale
        amax = half_warp_reduce_max(amax), scale = kINT8Amax / amax, scale_inv = amax * kINT8AmaxInv;
        if (lane_id == 0 or lane_id == 16)
            rdma_x_scales[i * kNumElemsPerRead / kNumPerChannels] = scale_inv;

        // Cast into send buffer
        int2 int2_value;
        auto int8_values = reinterpret_cast<int8_t*>(&int2_value);
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead; j += 1) {
            int8_values[j] = type_cast<int8_t, float>(fp32_values[j] * scale);
        }
        rdma_x_vec[i] = int2_value;
    }
}

template<>
__device__ __forceinline__ void quant_process<false, true, false, QUANT_SIZE_CHANNEL, int2, float>(const int4* x_int4, int2 *rdma_x_vec, float *rdma_x_scales, const int thread_id, int num_warps_per_group, int warp_group_id, int hidden, bool round_scale) {
    constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
    constexpr float kINT8Amax = 127.0f, kINT8AmaxInv = 1.0f / kINT8Amax;
    const auto warp_id = thread_id / 32, lane_id = get_lane_id();
    const size_t hidden_bf16_int4 = hidden / kNumElemsPerRead;

    float amax = 1e-6, scale, scale_inv;
    static __shared__ float blockMax[32];

    EP_DEVICE_ASSERT(warp_id < 32);

    #pragma unroll
    for (int i = thread_id; i < hidden_bf16_int4; i += num_warps_per_group * 32) {
        // Read
        auto int4_value = __ldg(x_int4 + i);

        // Calculate local amax
        auto bf16_values = reinterpret_cast<ppu_bfloat16*>(&int4_value);
        float fp32_values[kNumElemsPerRead];
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead; ++ j) {
            fp32_values[j] = type_cast<float, ppu_bfloat16>(bf16_values[j]);
            amax = fmaxf(amax, fabsf(fp32_values[j]));
        }
    }
    // reduce warp amax and store it
    amax = warp_reduce_max(amax);
    if (lane_id == 0) blockMax[warp_id] = amax;

    // worker threads sync
    sync_warps(num_warps_per_group * 32, warp_group_id+1);

    // reduce final block max
    amax = (lane_id < num_warps_per_group) ?  blockMax[lane_id]: 1e-6;
    amax = warp_reduce_max(amax);
    scale = kINT8Amax / amax, scale_inv = amax * kINT8AmaxInv;
    if (thread_id == 0)
        rdma_x_scales[0] = scale_inv;

    // Cast into send buffer
    #pragma unroll
    for (int i = thread_id; i < hidden_bf16_int4; i += num_warps_per_group * 32) {
        // Read
        auto int4_value = __ldg(x_int4 + i);

        int2 int2_value;
        auto int8_values = reinterpret_cast<int8_t*>(&int2_value);
        auto bf16_values = reinterpret_cast<ppu_bfloat16*>(&int4_value);
        float fp32_values[kNumElemsPerRead];
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead; ++ j) {
            fp32_values[j] = type_cast<float, ppu_bfloat16>(bf16_values[j]);
            int8_values[j] = type_cast<int8_t, float>(fp32_values[j] * scale);
        }
        rdma_x_vec[i] = int2_value;
    }
}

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
        int num_local_experts, int num_ranks, const int64_t* packed_recv_layout_range) {
    int64_t recv_tokens = 0;
    const int num_tasks = min(num_warp_groups, num_experts - sm_id * num_warp_groups);
    for (int g = 0; g < num_tasks; ++g) {
        const int expert_idx = sm_id * num_warp_groups + g;
        const int src_rank = expert_idx / num_local_experts;
        const int local_expert_idx = expert_idx % num_local_experts;
        int num_recv_tokens, recv_token_begin_idx;
        unpack2(ld_nc_global(packed_recv_layout_range + local_expert_idx * num_ranks + src_rank),
                num_recv_tokens, recv_token_begin_idx);
        recv_tokens += num_recv_tokens;
    }
    WRITE_PROFILER_TOKEN_COUNT(dump, sm_id, DISPATCH_RECV_TOKENS, recv_tokens);
}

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
    const auto warp_id = thread_id / 32, lane_id = get_lane_id();
    const auto num_sms = static_cast<int>(gridDim.x);
    const auto num_warps = num_warp_groups * num_warps_per_group;
    const auto num_local_experts = num_experts / num_ranks;
    const auto dispatch_put_flags = Backend::ll_dispatch_put_flags(num_tokens);
    const auto warp_group_id = warp_id / num_warps_per_group;
    const auto sub_warp_id = warp_id % num_warps_per_group;
    const auto responsible_expert_idx = sm_id * num_warp_groups + warp_group_id;
    // Profiler-local variables must be at function scope so INSPECT can name them
    // even when kEnableProfiler=false (the branch is discarded but names are still
    // looked up). Unused values are DCE'd; no runtime cost when disabled.
    [[maybe_unused]] clock64_t *dump = kEnableProfiler ? reinterpret_cast<clock64_t *>(profiler_info[0]) : nullptr;
    [[maybe_unused]] clock64_t start_time = 0ll;
    [[maybe_unused]] auto work_threads = num_warps * 32;
    if constexpr (kEnableProfiler) {
        if ((sm_id == num_sms - 1) and (num_experts % num_warp_groups != 0)) {
            work_threads = (num_experts % num_warp_groups) * num_warps_per_group * 32;
        }
        EP_DEVICE_ASSERT(num_warp_groups < kNumMaxGroupsWithProfiler);
    }

    // FP8/INT8 staffs
    constexpr bool kUse8Bits = kUseFP8 or kUseINT8;
    const int num_scales = (kQuantSize == 0) ? 1 : kHidden / kQuantSize;
    constexpr size_t hidden_bytes = (kHidden * (kUse8Bits ? sizeof(int8_t) : sizeof(ppu_bfloat16))) >> (kUseMXFP4 ? 2 : 0);

    INSPECT(DISPATCH_ENTER, false);

    // May extract UE8M0 from the scales
    using scale_t = std::conditional_t<kUseUE8M0, uint8_t, float>;
    // support MXFP4
    using send_scale_t = std::conditional_t<kUseMXFP4, uint8_t, float>;
    using packed_t = std::conditional_t<(kUseMXFP4 and not kMXFP4ScaleRowMajor), uint16_t, typename std::conditional_t<kUseUE8M0, uint32_t, float> >;
    EP_STATIC_ASSERT(sizeof(packed_t) % sizeof(scale_t) == 0, "Invalid vector length");

    const size_t hidden_int4 = hidden_bytes / sizeof(int4);
    // for channel wise quant block reduce
    EP_DEVICE_ASSERT(num_warps <= 32);

    // Message package: hidden data, FP8 scales, index at source
    // NOTES: currently we have 3 reserved int fields for future use
    using vec_t = std::conditional_t<kUseMXFP4, int, typename std::conditional_t<kUse8Bits, int2, int4> >;
    const size_t scales_size = align<size_t>(num_scales * sizeof(send_scale_t), sizeof(int4));
    const size_t num_bytes_per_msg = sizeof(int4) + (kUse8Bits ? (kHidden + scales_size) : (kUseMXFP4 ? (kHidden >> 1) + scales_size : kHidden * sizeof(ppu_bfloat16)));
    const size_t num_int4_per_msg = num_bytes_per_msg / sizeof(int4);
    EP_DEVICE_ASSERT(num_bytes_per_msg % sizeof(int4) == 0);
    const size_t num_bytes_per_msg_align = align<size_t>(num_bytes_per_msg, SIZE_512B);

    // Expert counts
    constexpr int kNumMaxWarpGroups = 32;
    constexpr int WPAR_UNROLL_COPY_FACTOR = kUseMXFP4 ? kHidden / 1024 : 8;
    constexpr int WPAR_RECV_UNROLL_COPY_FACTOR = (hidden_bytes < 8192) ? 2 : 4;

    [[maybe_unused]] __shared__ int shared_block_send_tokens;

    // Sending phase
    if ((phases & LOW_LATENCY_SEND_PHASE) == 0)
        goto LOW_LATENCY_DISPATCH_RECV;

    if (sm_id == 0) {
        // The first SM is also responsible for checking QPs
        // if (warp_id == num_warps - 1) EP_DEVICE_ASSERT(ibgda_get_state()->num_rc_per_pe >= num_local_experts);

        #pragma unroll
        for (int i = thread_id; i < num_next_clean_count; i += 32 * num_warps)
            next_clean[i] = 0;

        for (int i = thread_id; i < num_local_experts; i += 32 * num_warps)
            packed_recv_count[i] = 0;

        // Notify before executing `int_p`
        __syncthreads();
        if (thread_id == 0)
            __threadfence();
    }

    {
        constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
        EP_DEVICE_ASSERT(kHidden % kNumElemsPerRead == 0);
        const auto num_threads = num_warps * 32;
        const size_t hidden_bf16_int4 = kHidden / kNumElemsPerRead;

        for (int token_idx = sm_id; token_idx < num_tokens; token_idx += num_sms) {
            const auto x_int4 = static_cast<const int4*>(x) + token_idx * hidden_bf16_int4;
            const auto rdma_x_src_idx = reinterpret_cast<int*>(static_cast<uint8_t*>(rdma_x) + token_idx * num_bytes_per_msg_align);
            const auto rdma_x_vec = reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(rdma_x_src_idx) + sizeof(int4));
            const auto rdma_x_scales = reinterpret_cast<send_scale_t*>(reinterpret_cast<uint8_t*>(rdma_x_vec) + hidden_bytes);

            // Overlap top-k index read and source token index writes.
            // NOTE: `warp_id` is this warp's FIRST top-k slot; when num_topk exceeds
            // num_warps a warp serves several slots (see the strided loop below), so
            // the launch config no longer has to guarantee num_topk <= num_warps.
            auto dst_expert_idx = warp_id < num_topk ? static_cast<int>(__ldg(topk_idx + token_idx * num_topk + warp_id)) : -1;
            thread_id == 0 ? (*rdma_x_src_idx = token_idx) : 0;

            // FP8 or Int8 cast
            quant_process<kUseFP8, kUseINT8, kUseMXFP4, kQuantSize>(x_int4, rdma_x_vec, rdma_x_scales, thread_id, num_warps, warp_group_id, kHidden, round_scale);
            __syncthreads();
            INSPECT(DISPATCH_QUANT, true)

            // Issue IBGDA sends, one warp per top-k slot.
            //
            // `kMultiSlotTopK` is a *compile-time* flag the host sets to
            // (num_topk > num_warps). When it is false — which covers every
            // launch geometry we actually use, including num_topk=16, because
            // num_warps is 32 there — the warp-strided loop below is not
            // instantiated at all and codegen is identical to the kernel from
            // before num_topk=16 support landed.
            //
            // This matters on PPU: the loop is single-iteration when
            // num_topk <= num_warps, but the compiler does not collapse it —
            // both bounds are runtime values, so it emits a real loop whose live
            // ranges cross the back edge. Under half-CU launch bounds
            // (DEEPEP_DISPATCH_DISPERSE=1, 2 blocks/SM) __launch_bounds__(1024,
            // 2) halves the per-thread register budget, so those live ranges
            // spill instead: the INT8/quant128 kernel's stack frame grows
            // 228 -> 284 B, and that growth is entirely register spill — in both
            // arms the frame equals the 4-byte slots the spills occupy plus one
            // unused word at the frame base, 56 -> 70 slots against 38 -> 47
            // spill sites (the sites differ in width, 4 or 8 B), with 12 of the
            // added reloads landing inside the loop. It costs 16-23% dispatch
            // latency. A runtime `if` does not help: the frame is sized for the
            // worst path, so the loop must be gone at compile time.
            //
            // The two arms share `send_slot` rather than repeating the send
            // body. The lambda captures by reference and is called from exactly
            // one arm per instantiation, so it inlines into its single call
            // site; what has to stay out of the `kMultiSlotTopK == false`
            // codegen is the strided *loop*, not the body, which is why the
            // `if constexpr` remains.
            auto send_slot = [&](int expert_idx) {
                if (expert_idx < 0)
                    return;
                int slot_idx = lane_id == 0 ? atomicAdd(atomic_counter_per_expert + expert_idx, 1) : 0;
                slot_idx = __shfl_sync(0xffffffff, slot_idx, 0);
                const auto dst_rank = expert_idx / num_local_experts;
                const auto dst_expert_local_idx = expert_idx % num_local_experts;
                const auto src_ptr = reinterpret_cast<uint64_t>(rdma_x_src_idx);
                const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_x) +
                                     dst_expert_local_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_msg_align +
                                     rank * num_max_dispatch_tokens_per_rank * num_bytes_per_msg_align +
                                     slot_idx * num_bytes_per_msg_align;
                const auto dst_p2p_ptr = Backend::p2p_ptr(comm_handle, dst_ptr, rank, dst_rank);

                if constexpr (kIcnOnly) {
                    const auto* src_int4_ptr = reinterpret_cast<const int4*>(src_ptr);
                    const auto* dst_int4_ptr = reinterpret_cast<int4*>(dst_p2p_ptr);
                    if (dst_rank != rank) {
                        RemoteBulkCopy<int4, 2>(src_int4_ptr, const_cast<int4 *>(dst_int4_ptr), num_int4_per_msg, lane_id);
                    } else {
                        UNROLLED_WARP_COPY(WPAR_UNROLL_COPY_FACTOR, lane_id, num_int4_per_msg, dst_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
                    }
                } else {
                    if (dst_p2p_ptr == 0) {
                        typename Backend::template Comm<false, 1, TeamKind::World> comm(comm_handle, dst_expert_local_idx, rank);
                        comm.put_data_warp(reinterpret_cast<void*>(dst_ptr), reinterpret_cast<void*>(src_ptr), num_bytes_per_msg, dst_rank, lane_id, slot_idx, dispatch_put_flags);
                    } else {
                        // NOTES: only 2 load iterations for 7K hidden with 8 unrolls
                        const auto* src_int4_ptr = reinterpret_cast<const int4*>(src_ptr);
                        const auto* dst_int4_ptr = reinterpret_cast<int4*>(dst_p2p_ptr);
                        if (dst_rank != rank) {
                            if constexpr (kHidden % 2048 == 0)
                                RemoteBulkCopy<int4, 2>(src_int4_ptr, const_cast<int4 *>(dst_int4_ptr), num_int4_per_msg, lane_id);
                            else
                                warp_copy_bulk(lane_id, num_int4_per_msg, const_cast<int4 *>(dst_int4_ptr), src_int4_ptr, true);
                        } else {
                            UNROLLED_WARP_COPY(WPAR_UNROLL_COPY_FACTOR, lane_id, num_int4_per_msg, dst_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
                        }
                    }
                }
            };

            if constexpr (not kMultiSlotTopK) {
                send_slot(dst_expert_idx);
            } else {
                // A warp serves slots {warp_id, warp_id + num_warps, ...}.
                for (int slot_id = warp_id; slot_id < num_topk; slot_id += num_warps)
                    send_slot(slot_id == warp_id
                              ? dst_expert_idx
                              : static_cast<int>(__ldg(topk_idx + token_idx * num_topk + slot_id)));
            }
            INSPECT(DISPATCH_SEND_DATA, true);
        }
    }
    cg::this_grid().sync();
    INSPECT(DISPATCH_SEND_DATA, true);

    // Issue count sends
    if (responsible_expert_idx < num_experts and sub_warp_id == 0 and lane_id == 0) {
        const auto dst_rank = responsible_expert_idx / num_local_experts;
        const auto dst_expert_local_idx = responsible_expert_idx % num_local_experts;
        const auto num_tokens_sent = ld_acquire_global(atomic_counter_per_expert + responsible_expert_idx);

        auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_count + dst_expert_local_idx * num_ranks + rank);
        auto dst_p2p_ptr = Backend::p2p_ptr(comm_handle, dst_ptr, rank, dst_rank);
        if constexpr (kIcnOnly) {
            st_release_sys_global(reinterpret_cast<int64_t*>(dst_p2p_ptr), static_cast<int64_t>(-num_tokens_sent - 1));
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
                st_release_sys_global(reinterpret_cast<int64_t*>(dst_p2p_ptr), static_cast<int64_t>(-num_tokens_sent - 1));
            }
        }

        // Clean workspace for next use
        atomic_counter_per_expert[responsible_expert_idx] = 0;
    }
    __syncwarp();
    INSPECT(DISPATCH_SEND_COUNT, false);

    // Receiving phase
    LOW_LATENCY_DISPATCH_RECV:
    if ((phases & LOW_LATENCY_RECV_PHASE) == 0)
        goto LOW_LATENCY_DISPATCH_FINALIZE;

    // For send-and-recv kernels, we need a grid sync for making `packed_recv_count` visible
    // if (phases & LOW_LATENCY_SEND_PHASE)
    //     cg::this_grid().sync();
    // which is visible through the first grid barrier (or SEND kernel completion).
    INSPECT(DISPATCH_SYNC, false);

    // Receiving and packing
    if constexpr (not kDispatchTokenBalanced) {
        if (responsible_expert_idx < num_experts) {
            const auto src_rank = responsible_expert_idx / num_local_experts;
            const auto local_expert_idx = responsible_expert_idx % num_local_experts;
            const auto rdma_recv_x_uint8 = static_cast<uint8_t*>(rdma_recv_x) +
                    local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_msg_align +
                    src_rank * num_max_dispatch_tokens_per_rank * num_bytes_per_msg_align;
            const auto recv_x_int4 = static_cast<int4*>(packed_recv_x) +
                    local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * hidden_int4;
            const auto recv_src_info = packed_recv_src_info + local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank;
            const auto recv_range = packed_recv_layout_range + local_expert_idx * num_ranks;
            const auto num_aligned_scales = align<int>(num_scales, sizeof(float) / sizeof(scale_t));
            const auto recv_x_scales = reinterpret_cast<scale_t*>(packed_recv_x_scales) + local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_aligned_scales;

            // Shared between sub-warps in warp groups
            __shared__ int shared_num_recv_tokens[kNumMaxWarpGroups], shared_recv_token_begin_idx[kNumMaxWarpGroups];

            // Wait tokens to arrive
            // NOTES: using sub-warp 1 to overlap with sub-warp 0
            int num_recv_tokens, recv_token_begin_idx;
            EP_DEVICE_ASSERT(num_warps_per_group >= 1 and num_warp_groups <= 15);
            if (sub_warp_id == 0 and lane_id == 0) {
                auto start_time = clock64();
                int64_t recv_value = 0;
                auto src_p2p_ptr = Backend::p2p_ptr(comm_handle, reinterpret_cast<uint64_t>(rdma_recv_count + local_expert_idx * num_ranks + src_rank), rank, src_rank);
                if constexpr (Backend::kind == BackendKind::Sailshmem && !kIcnOnly)
                    if (src_p2p_ptr == 0)
                        recv_value = Backend::consume_notify(
                                comm_handle, src_rank, local_expert_idx,
                                rdma_recv_count + local_expert_idx * num_ranks + src_rank);
                if (recv_value == 0)
                    while ((recv_value = ld_acquire_sys_global(rdma_recv_count + local_expert_idx * num_ranks + src_rank)) == 0);
                auto wait_recv_cost = clock64() - start_time;
                if constexpr (Backend::kind == BackendKind::PcclGin)
                    if (src_p2p_ptr == 0) recv_value = -recv_value;
                num_recv_tokens = -static_cast<int>(recv_value) - 1;
                recv_token_begin_idx = atomicAdd(packed_recv_count + local_expert_idx, num_recv_tokens);
                shared_num_recv_tokens[warp_group_id] = num_recv_tokens;
                shared_recv_token_begin_idx[warp_group_id] = recv_token_begin_idx;
                recv_range[src_rank] = pack2<int, int64_t>(num_recv_tokens, recv_token_begin_idx);
                if (cumulative_local_expert_recv_stats != nullptr)
                    atomicAdd(cumulative_local_expert_recv_stats + local_expert_idx, num_recv_tokens);

                if (dispatch_wait_recv_cost_stats != nullptr)
                    atomicAdd(reinterpret_cast<unsigned long long*>(dispatch_wait_recv_cost_stats + src_rank),
                                                                    wait_recv_cost);
            }
            asm volatile("ppu.bar.sync %0, %1;" :: "r"(warp_group_id + 1), "r"(num_warps_per_group * 32));
            num_recv_tokens = shared_num_recv_tokens[warp_group_id];
            recv_token_begin_idx = shared_recv_token_begin_idx[warp_group_id];
            INSPECT_PARTIAL(DISPATCH_WAIT, false);

            // Copy tokens
            if constexpr (kUseMXFP4) {
                EP_DEVICE_ASSERT(num_scales <= 256);
            } else {
                EP_DEVICE_ASSERT(num_scales <= 64);
            }

            for (int i = sub_warp_id; i < num_recv_tokens; i += num_warps_per_group) {
                // Copy source info
                const auto src_src_idx = reinterpret_cast<int*>(rdma_recv_x_uint8 + i * num_bytes_per_msg_align);
                if (lane_id == 0)
                    recv_src_info[recv_token_begin_idx + i] = pack2<int, int64_t>(ld_nc_global(src_src_idx), src_rank);
                __syncwarp();

                // Copy data
                // NOTES: only 2 load iterations for 8K hidden with 8 unrolls
                const auto src_data = reinterpret_cast<int4*>(reinterpret_cast<uint8_t*>(src_src_idx) + sizeof(int4));
                const auto dst_data = recv_x_int4 + (recv_token_begin_idx + i) * hidden_int4;
                RemoteBulkCopy<int4, WPAR_RECV_UNROLL_COPY_FACTOR, false>(src_data, dst_data, hidden_int4, lane_id);

                // Copy scales
                if constexpr (kUse8Bits or kUseMXFP4) {
                    const auto token_idx = recv_token_begin_idx + i;
                    if constexpr (kUse8Bits) {
                        // Equivalent CuTe layout:
                        //   (num_tokens, (num_packed, num_elems_per_pack)):(num_elems_per_pack, (num_tokens * num_elems_per_pack, 1))
                        const auto src_scales = reinterpret_cast<send_scale_t*>(reinterpret_cast<uint8_t*>(src_data) + hidden_bytes);
                        const auto num_elems_per_pack = static_cast<int>(sizeof(packed_t) / sizeof(scale_t));
                        const auto token_stride = num_elems_per_pack;
                        const auto pack_stride = num_ranks * num_max_dispatch_tokens_per_rank * num_elems_per_pack;
                        if (lane_id < num_scales) {
                            const auto pack_idx = lane_id / num_elems_per_pack;
                            const auto elem_idx = lane_id % num_elems_per_pack;
                            auto scale = extract_required_scale_format<kUseUE8M0>(ld_nc_global(src_scales + lane_id));
                            recv_x_scales[token_idx * token_stride + pack_idx * pack_stride + elem_idx] = scale;
                        }
                        if (lane_id + 32 < num_scales) {
                            const auto pack_idx = (lane_id + 32) / num_elems_per_pack;
                            const auto elem_idx = (lane_id + 32) % num_elems_per_pack;
                            auto scale = extract_required_scale_format<kUseUE8M0>(ld_nc_global(src_scales + lane_id + 32));
                            recv_x_scales[token_idx * token_stride + pack_idx * pack_stride + elem_idx] = scale;
                        }
                    } else {
                        if constexpr(kMXFP4ScaleRowMajor) {
                            const int4* src_scales_int4 = reinterpret_cast<const int4*>(reinterpret_cast<uint8_t*>(src_data) + hidden_bytes);
                            int4* recv_x_scales_int4 = reinterpret_cast<int4*>(recv_x_scales);
                            constexpr int num_int4  = num_scales / sizeof(int4);
                            #pragma unroll
                            for (int j = lane_id; j < num_int4; j += 32) {
                                recv_x_scales_int4[token_idx * num_int4 + j] = ld_nc_global(src_scales_int4 + j);
                            }
                        } else {
                            const auto src_scales = reinterpret_cast<const uint16_t*>(reinterpret_cast<uint8_t*>(src_data) + hidden_bytes);
                            const auto pack_stride = num_ranks * num_max_dispatch_tokens_per_rank;
                            constexpr int num_pack  = num_scales / sizeof(uint16_t);
                            uint16_t* recv_x_scales_int16 = reinterpret_cast<uint16_t*>(recv_x_scales);
                            #pragma unroll
                            for (int j = lane_id; j < num_pack; j += 32) {
                                recv_x_scales_int16[token_idx  + j * pack_stride] = ld_nc_global(src_scales + j);
                            }
                        }
                    }
                }
            }
        }
    } else {
        // Token-balanced recv: all warps in block collaborate via flattened token list
        constexpr int kDispatchMaxNumWarps = 1024 / WARP_SIZE;  // from __launch_bounds__(1024, ...)
        const int num_tasks_this_block = min(num_warp_groups, num_experts - sm_id * num_warp_groups);
        EP_DEVICE_ASSERT(num_tasks_this_block <= num_warps);
        const auto num_aligned_scales = align<int>(num_scales, sizeof(float) / sizeof(scale_t));

        // Shared memory for per-task metadata and prefix sum
        __shared__ int s_num_recv_tokens[kDispatchMaxNumWarps];
        __shared__ int s_recv_token_begin_idx[kDispatchMaxNumWarps];
        __shared__ int s_prefix_sum[kDispatchMaxNumWarps + 1];

        // Phase 1: Each warp waits for one task's flag (one warp per task)
        if (warp_id < num_tasks_this_block) {
            const auto task_expert_idx = sm_id * num_warp_groups + warp_id;
            const auto src_rank_t = task_expert_idx / num_local_experts;
            const auto local_expert_idx_t = task_expert_idx % num_local_experts;
            const auto recv_range_t = packed_recv_layout_range + local_expert_idx_t * num_ranks;

            if (lane_id == 0) {
                auto start_time = clock64();
                int64_t val = 0;
                auto src_p2p_ptr = Backend::p2p_ptr(comm_handle, reinterpret_cast<uint64_t>(rdma_recv_count + local_expert_idx_t * num_ranks + src_rank_t), rank, src_rank_t);
                if constexpr (Backend::kind == BackendKind::Sailshmem && !kIcnOnly)
                    if (src_p2p_ptr == 0)
                        val = Backend::consume_notify(
                                comm_handle, src_rank_t, local_expert_idx_t,
                                rdma_recv_count + local_expert_idx_t * num_ranks + src_rank_t);
                if (val == 0)
                    while ((val = ld_acquire_sys_global(rdma_recv_count + local_expert_idx_t * num_ranks + src_rank_t)) == 0);
                auto wait_recv_cost = clock64() - start_time;
                if constexpr (Backend::kind == BackendKind::PcclGin)
                    if (src_p2p_ptr == 0) val = -val;
                int nrt = -static_cast<int>(val) - 1;
                int begin = atomicAdd(packed_recv_count + local_expert_idx_t, nrt);
                s_num_recv_tokens[warp_id] = nrt;
                s_recv_token_begin_idx[warp_id] = begin;
                recv_range_t[src_rank_t] = pack2<int, int64_t>(nrt, begin);
                if (cumulative_local_expert_recv_stats != nullptr)
                    atomicAdd(cumulative_local_expert_recv_stats + local_expert_idx_t, nrt);
                if (dispatch_wait_recv_cost_stats != nullptr)
                    atomicAdd(reinterpret_cast<unsigned long long*>(dispatch_wait_recv_cost_stats + src_rank_t),
                              wait_recv_cost);
            }
        }
        __syncthreads();

        // Compute exclusive prefix sum (single thread, num_tasks is small <= 15)
        if (thread_id == 0) {
            s_prefix_sum[0] = 0;
            for (int t = 0; t < num_tasks_this_block; t++)
                s_prefix_sum[t + 1] = s_prefix_sum[t] + s_num_recv_tokens[t];
        }
        __syncthreads();

        const int total_tokens_this_block = s_prefix_sum[num_tasks_this_block];
        INSPECT(DISPATCH_WAIT, false);

        int task = 0;
        // Phase 2: All warps process flattened token list
        for (int flat_idx = warp_id; flat_idx < total_tokens_this_block; flat_idx += num_warps) {
            // Find which task this flat_idx belongs to (linear scan, num_tasks <= 15)
            while (task < num_tasks_this_block - 1 && flat_idx >= s_prefix_sum[task + 1])
                task++;
            const int local_token_idx = flat_idx - s_prefix_sum[task];

            // Compute task metadata
            const auto task_expert_idx = sm_id * num_warp_groups + task;
            const auto src_rank_t = task_expert_idx / num_local_experts;
            const auto local_expert_idx_t = task_expert_idx % num_local_experts;
            const int recv_token_begin_idx = s_recv_token_begin_idx[task];

            // Compute source and destination pointers
            const auto rdma_recv_x_uint8 = static_cast<uint8_t*>(rdma_recv_x) +
                    local_expert_idx_t * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_msg_align +
                    src_rank_t * num_max_dispatch_tokens_per_rank * num_bytes_per_msg_align;
            const auto recv_x_int4 = static_cast<int4*>(packed_recv_x) +
                    local_expert_idx_t * num_ranks * num_max_dispatch_tokens_per_rank * hidden_int4;
            const auto recv_src_info = packed_recv_src_info + local_expert_idx_t * num_ranks * num_max_dispatch_tokens_per_rank;
            const auto recv_x_scales = reinterpret_cast<scale_t*>(packed_recv_x_scales) +
                    local_expert_idx_t * num_ranks * num_max_dispatch_tokens_per_rank * num_aligned_scales;

            const int i = local_token_idx;

            // Copy source info
            const auto src_src_idx = reinterpret_cast<int*>(rdma_recv_x_uint8 + i * num_bytes_per_msg_align);
            if (lane_id == 0)
                recv_src_info[recv_token_begin_idx + i] = pack2<int, int64_t>(ld_nc_global(src_src_idx), src_rank_t);
            __syncwarp();

            // Copy data (hidden vector)
            const auto src_data = reinterpret_cast<int4*>(reinterpret_cast<uint8_t*>(src_src_idx) + sizeof(int4));
            const auto dst_data = recv_x_int4 + (recv_token_begin_idx + i) * hidden_int4;
            RemoteBulkCopy<int4, WPAR_RECV_UNROLL_COPY_FACTOR, false>(src_data, dst_data, hidden_int4, lane_id);

            // Copy scales (FP8/INT8/MXFP4)
            if constexpr (kUse8Bits or kUseMXFP4) {
                const auto token_idx_out = recv_token_begin_idx + i;
                if constexpr (kUse8Bits) {
                    const auto src_scales = reinterpret_cast<send_scale_t*>(reinterpret_cast<uint8_t*>(src_data) + hidden_bytes);
                    const auto num_elems_per_pack = static_cast<int>(sizeof(packed_t) / sizeof(scale_t));
                    const auto token_stride = num_elems_per_pack;
                    const auto pack_stride = num_ranks * num_max_dispatch_tokens_per_rank * num_elems_per_pack;
                    if (lane_id < num_scales) {
                        const auto pack_idx = lane_id / num_elems_per_pack;
                        const auto elem_idx = lane_id % num_elems_per_pack;
                        auto scale = extract_required_scale_format<kUseUE8M0>(ld_nc_global(src_scales + lane_id));
                        recv_x_scales[token_idx_out * token_stride + pack_idx * pack_stride + elem_idx] = scale;
                    }
                    if (lane_id + 32 < num_scales) {
                        const auto pack_idx = (lane_id + 32) / num_elems_per_pack;
                        const auto elem_idx = (lane_id + 32) % num_elems_per_pack;
                        auto scale = extract_required_scale_format<kUseUE8M0>(ld_nc_global(src_scales + lane_id + 32));
                        recv_x_scales[token_idx_out * token_stride + pack_idx * pack_stride + elem_idx] = scale;
                    }
                } else {
                    if constexpr(kMXFP4ScaleRowMajor) {
                        const int4* src_scales_int4 = reinterpret_cast<const int4*>(reinterpret_cast<uint8_t*>(src_data) + hidden_bytes);
                        int4* recv_x_scales_int4 = reinterpret_cast<int4*>(recv_x_scales);
                        constexpr int num_int4 = num_scales / sizeof(int4);
                        #pragma unroll
                        for (int j = lane_id; j < num_int4; j += 32) {
                            recv_x_scales_int4[token_idx_out * num_int4 + j] = ld_nc_global(src_scales_int4 + j);
                        }
                    } else {
                        const auto src_scales = reinterpret_cast<const uint16_t*>(reinterpret_cast<uint8_t*>(src_data) + hidden_bytes);
                        const auto pack_stride = num_ranks * num_max_dispatch_tokens_per_rank;
                        constexpr int num_pack = num_scales / sizeof(uint16_t);
                        uint16_t* recv_x_scales_int16 = reinterpret_cast<uint16_t*>(recv_x_scales);
                        #pragma unroll
                        for (int j = lane_id; j < num_pack; j += 32) {
                            recv_x_scales_int16[token_idx_out + j * pack_stride] = ld_nc_global(src_scales + j);
                        }
                    }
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
                    num_local_experts, num_ranks, packed_recv_layout_range);
            start_time = 0ll;
            INSPECT(DISPATCH_EXIT, false);
        }
    }
}
}

} // namespace internode_ll

} // namespace deep_ep::legacy
