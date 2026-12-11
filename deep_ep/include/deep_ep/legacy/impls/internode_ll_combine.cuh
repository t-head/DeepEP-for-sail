#pragma once

#include <deep_ep/legacy/impls/internode_ll_defs.cuh>
#include <deep_ep/legacy/common/backend_traits.cuh>
#include <deep_ep/legacy/common/utils.cuh>

namespace deep_ep::legacy {

namespace internode_ll {

// Helper struct for partial specialization
template<bool kUseFP8, bool kUseINT8, int kHidden, int kQuantSize>
struct QuantProcessFuseImpl {
    static __device__ void execute(
        bool rmt, const int4* x_int4, int4 *rdma_x_vec, float *rdma_x_scales, bool round_scale) {
        // Default implementation
        EP_DEVICE_ASSERT(false);
    }
};

template<bool kUseFP8, bool kUseINT8, int kHidden>
struct QuantProcessFuseImpl<kUseFP8, kUseINT8, kHidden, QUANT_SIZE_GROUP_128> {
    static __device__ void execute(
    bool rmt, const int4* x_int4, int4 *rdma_x_vec, float *rdma_x_scales, bool round_scale) {
        using quant_t = typename SelectType<kUseFP8, kUseINT8>::type;

        constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
        constexpr int kNumPerChannels = QUANT_SIZE_GROUP_128;
        constexpr float kINT8Amax = 127.0f, kINT8AmaxInv = 1.0f / kINT8Amax;
        const auto lane_id = get_lane_id();
        const size_t hidden_bf16_int4 = kHidden / kNumElemsPerRead;
        EP_STATIC_ASSERT(kNumElemsPerRead * 32 % kNumPerChannels == 0, "Invalid vectorization");
        EP_STATIC_ASSERT(kNumElemsPerRead * 32 / kNumPerChannels == 2, "Invalid vectorization");
        // when store 512bytes 8bit quant data to dst memory, 1024 bytes bf16 data should be loaded.
        const size_t kLdStNumRatio = sizeof(ppu_bfloat16);

        #define QUANT_UNROLL 2

        EP_DEVICE_ASSERT(kHidden % (QUANT_SIZE_GROUP_128*kLdStNumRatio*QUANT_UNROLL) == 0);

        int4 int4_values_i[QUANT_UNROLL][kLdStNumRatio];
        float scales_f;
        int4 int4_value_o[QUANT_UNROLL];


        const int kNumScalesPerIter = WARP_SIZE*kLdStNumRatio*QUANT_UNROLL*kNumElemsPerRead/kNumPerChannels;
        const int kNumPerIter = WARP_SIZE*kLdStNumRatio*QUANT_UNROLL;
        const int kNumIterPerScaleSt = WARP_SIZE / kNumScalesPerIter;

        int i = 0;
        #pragma unroll
        for (i = lane_id; i < hidden_bf16_int4; i += kNumPerIter) {
            // Read
            #pragma unroll
            for (int u = 0; u < QUANT_UNROLL; u++) {
                #pragma unroll
                for (int jj = 0; jj < kLdStNumRatio; jj++) {
                    int4_values_i[u][jj] = __ldg(x_int4 + i + jj*WARP_SIZE + kLdStNumRatio*WARP_SIZE*u);
                }
            }
            #pragma unroll
            for (int u = 0; u < QUANT_UNROLL; u++) {
                auto int8_values = reinterpret_cast<quant_t*>(&(int4_value_o[u]));

                for (int jj = 0; jj < kLdStNumRatio; jj++) {
                    // Calculate local amax
                    auto bf16_values = reinterpret_cast<ppu_bfloat16*>(&(int4_values_i[u][jj]));
                    float amax = 1e-6, scale, scale_inv;
                    #pragma unroll
                    for (int j = 0; j < kNumElemsPerRead; ++ j) {
                        amax = fmaxf(amax, fabsf(type_cast<float, ppu_bfloat16>(bf16_values[j])));
                    }

                    // Reduce amax and scale
                    amax = half_warp_reduce_max(amax), scale = kINT8Amax / amax;
                    scale_inv = amax * kINT8AmaxInv;

                    // After 'half_warp_reduce_max/, the first 16 lanes have their corresponding 'scale_inv' values,
                    // and the last 16 lanes also have their corresponding 'scale' values. Each of the first 16 and
                    // last 16 lanes selects one lane (tar_lane) from the remaining 16 lanes to temporarily store the
                    // 'scale_inv' values ​​in 'scales_f' (a register). This ensures that after all 32 lanes'
                    // corresponding 'scales_f' values ​​are stored, a single `__ppu_remote_store_bulk_volatile_b32` or
                    // `__ppu_global_store_bulk_volatile_b32` function is used to save the `scale_inv` values ​​to the
                    // target address all at once.
                    uint8_t tar_lane = (i + u*kLdStNumRatio*WARP_SIZE)/(kLdStNumRatio*WARP_SIZE)*kLdStNumRatio%HALF_WARP_SIZE +
                        jj + (i%WARP_SIZE)/HALF_WARP_SIZE*HALF_WARP_SIZE;
                    if (lane_id == tar_lane) {
                        scales_f = scale_inv;
                    }

                    // Cast into send buffer
                    #pragma unroll
                    for (int k = 0; k < kNumElemsPerRead; k += 1) {
                        int8_values[k + jj * kNumElemsPerRead] = type_cast<quant_t, float>(type_cast<float, ppu_bfloat16>(bf16_values[k]) * scale);
                    }
                }

                if (rmt) {
                    st_na_global_rmt(reinterpret_cast<int4*>(rdma_x_vec) + i/(kLdStNumRatio*WARP_SIZE*QUANT_UNROLL)*(WARP_SIZE*QUANT_UNROLL) + u*WARP_SIZE, int4_value_o[u]);
                } else {
                    st_na_global_bulk(reinterpret_cast<int4*>(rdma_x_vec) + i/(kLdStNumRatio*WARP_SIZE*QUANT_UNROLL)*(WARP_SIZE*QUANT_UNROLL) + u*WARP_SIZE, int4_value_o[u]);
                }
            }
            if ((i%(kNumIterPerScaleSt*kNumPerIter)) >= (kNumIterPerScaleSt-1)*kNumPerIter) {
                if (rmt) {
                    __ppu_remote_store_bulk_volatile_b32((volatile void*)(rdma_x_scales + WARP_SIZE*(i/(kNumIterPerScaleSt*kNumPerIter))), *reinterpret_cast<uint*>(&scales_f));
                } else {
                    __ppu_global_store_bulk_volatile_b32((volatile void*)(rdma_x_scales + WARP_SIZE*(i/(kNumIterPerScaleSt*kNumPerIter))), *reinterpret_cast<uint*>(&scales_f));
                }
            }
        }

        if (kHidden % (WARP_SIZE*QUANT_SIZE_GROUP_128) != 0) {
            if (rmt) {
                __ppu_remote_store_bulk_volatile_b32((volatile void*)(rdma_x_scales + WARP_SIZE*(i/(kNumIterPerScaleSt*kNumPerIter))), *reinterpret_cast<uint*>(&scales_f));
            } else {
                __ppu_global_store_bulk_volatile_b32((volatile void*)(rdma_x_scales + WARP_SIZE*(i/(kNumIterPerScaleSt*kNumPerIter))), *reinterpret_cast<uint*>(&scales_f));
            }
        }

        #undef QUANT_UNROLL
    }
};

template<bool kUseFP8, bool kUseINT8, int kHidden>
struct QuantProcessFuseImpl<kUseFP8, kUseINT8, kHidden, QUANT_SIZE_GROUP_512> {
    static __device__ void execute(
    bool rmt, const int4* x_int4, int4 *rdma_x_vec, float *rdma_x_scales, bool round_scale) {
        EP_DEVICE_ASSERT(kHidden % QUANT_SIZE_GROUP_512 == 0);
        // We use one float per lane to save scale.
        EP_STATIC_ASSERT(kHidden <= QUANT_SIZE_GROUP_512 * WARP_SIZE, "Invalid hidden size");

        using quant_t = typename SelectType<kUseFP8, kUseINT8>::type;

        constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(ppu_bfloat16);
        constexpr int kNumPerChannels = QUANT_SIZE_GROUP_512;
        constexpr float kINT8Amax = 127.0f, kINT8AmaxInv = 1.0f / kINT8Amax;
        const auto lane_id = get_lane_id();
        const size_t hidden_bf16_int4 = kHidden / kNumElemsPerRead;

        // when store 512bytes 8bit quant data to dst memory, 1024 bytes bf16 data should be loaded.
        const size_t kLdStNumRatio = sizeof(ppu_bfloat16);

        #define QUANT_UNROLL 2

        int4 int4_values_i[QUANT_UNROLL][kLdStNumRatio];

        float scales = 0;

        int4 int4_value_o[QUANT_UNROLL];

        #pragma unroll
        for (int i = lane_id; i < hidden_bf16_int4; i += WARP_SIZE*kLdStNumRatio*QUANT_UNROLL) {

            // Read
            #pragma unroll
            for (int u = 0; u < QUANT_UNROLL; u++) {
                #pragma unroll
                for (int jj = 0; jj < kLdStNumRatio; jj++) {
                    int4_values_i[u][jj] = __ldg(x_int4 + i + jj*WARP_SIZE + kLdStNumRatio*WARP_SIZE*u);
                }
            }
            #pragma unroll
            for (int u = 0; u < QUANT_UNROLL; u++) {
                auto int8_values = reinterpret_cast<quant_t*>(&(int4_value_o[u]));

                float amax = 1e-6, scale, scale_inv;

                for (int jj = 0; jj < kLdStNumRatio; jj++) {
                    // Calculate local amax
                    auto bf16_values = reinterpret_cast<ppu_bfloat16*>(&(int4_values_i[u][jj]));

                    #pragma unroll
                    for (int j = 0; j < kNumElemsPerRead; ++ j) {
                        float fp32_values = type_cast<float, ppu_bfloat16>(bf16_values[j]);
                        amax = fmaxf(amax, fabsf(fp32_values));
                    }
                }
                // Reduce amax and scale
                amax = warp_reduce_max(amax);
                scale = kINT8Amax / amax, scale_inv = amax * kINT8AmaxInv;

                // First, the maximum value of 16 data points within a lane is calculated using the 512 data points.
                // Then, 'warp_reduce_max' is called to calculate the maximum value of the 32 lanes within a warp. All
                // lanes then obtain the 'scale_inv' corresponding to the 512 data points. At this point, a 'tar_lane'
                // is selected to temporarily store the 'scale_inv' in registers ('scales'). Finally,
                // '__ppu_remote_store_bulk_volatile_b32'/'__ppu_global_store_bulk_volatile_b32' is called once to save
                // the 'scale_inv' corresponding to this token to the target address in one go.
                uint8_t tar_lane = i/(WARP_SIZE * kLdStNumRatio * QUANT_UNROLL)*QUANT_UNROLL + u;
                if (lane_id == tar_lane) {
                    scales = scale_inv;
                }

                #pragma unroll
                for (int jj = 0; jj < kLdStNumRatio; jj++) {
                    auto bf16_values = reinterpret_cast<ppu_bfloat16*>(&(int4_values_i[u][jj]));

                    // Cast into send buffer
                    #pragma unroll
                    for (int k = 0; k < kNumElemsPerRead; k += 1) {
                        int8_values[k + jj * kNumElemsPerRead] = type_cast<quant_t, float>(type_cast<float, ppu_bfloat16>(bf16_values[k]) * scale);
                    }
                }

                if (rmt) {
                    st_na_global_rmt(reinterpret_cast<int4*>(rdma_x_vec) + i/(kLdStNumRatio*WARP_SIZE*QUANT_UNROLL)*(WARP_SIZE*QUANT_UNROLL) + u*WARP_SIZE, int4_value_o[u]);
                } else {
                    st_na_global_bulk(reinterpret_cast<int4*>(rdma_x_vec) + i/(kLdStNumRatio*WARP_SIZE*QUANT_UNROLL)*(WARP_SIZE*QUANT_UNROLL) + u*WARP_SIZE, int4_value_o[u]);
                }
            }
        }
        if (rmt) {
            __ppu_remote_store_bulk_volatile_b32(reinterpret_cast<int*>(rdma_x_scales), *reinterpret_cast<int*>(&scales));
        } else {
            __ppu_global_store_bulk_volatile_b32(reinterpret_cast<int*>(rdma_x_scales), *reinterpret_cast<int*>(&scales));
        }

        #undef QUANT_UNROLL
    }
};

// Function template that delegates to the helper struct
template<bool kUseFP8, bool kUseINT8, int kHidden, int kQuantSize>
__device__ void quant_process_fuse(
    bool rmt, const int4* x_int4, int4 *rdma_x_vec, float *rdma_x_scales, bool round_scale) {
    QuantProcessFuseImpl<kUseFP8, kUseINT8, kHidden, kQuantSize>::execute(
        rmt, x_int4, rdma_x_vec, rdma_x_scales, round_scale);
}

// ---------------------------------------------------------------------------
// Combine recv reduce: tile the top-k dimension
//
// The recv reduce builds one output vector by walking the top-k dimension. The
// stock shape issues all kNumTopk loads into `x_vec[kNumTopk]` and only then
// reduces them, so the live set grows by 4 vector registers (one int4) per
// selected expert, plus the per-expert index / weight / scale arrays. This
// kernel already sits right at the per-thread ceiling of 128 vector registers
// (the k=10 variants measure 120-128 vregs in the JIT `.s`), so each extra
// staged int4 pushes the live set past the ceiling and the staging arrays are
// spilled to local memory. The untiled combine bandwidth shows it directly:
// 193 GB/s at k <= 16 but 167 / 147 / 134 GB/s at k = 20 / 24 / 32.
//
// Tiling stages and reduces kTile experts at a time, which bounds the live set at
// 4 * kTile registers independent of kNumTopk while still keeping kTile loads in
// flight -- the in-flight loads *are* this path's only source of memory-level
// parallelism; this path loads directly into registers without a producer warp
// or a shared-memory pipeline. Collapsing all the way to one
// expert at a time (the pre-merge shape of 29176bb^) removes that parallelism and
// costs 11% on bf16, so the useful width is in between.
//
// Accumulation stays in ascending `i` order and the scale is still applied as
// `scale_inv * weight`, so the output is bit-identical and the harness sha256
// must not move.
//
// The tile target and the enable threshold are per recv path, because the two
// paths measure differently. Since the driver evens the split, `target` only
// selects the tile count (ceil(k / target)); the sweep axis is really tile
// count. Measured combine bandwidth vs the untiled shape (e896, ZW-M890P 39 SM,
// bf16, 8-rank mean, same-arm spread <= 0.6%), % gain by target:
//
//          k=12   k=13   k=14   k=16   k=20   k=24   k=32
//  bf16 T4  +1.8   +0.3   +1.5   +8.7  +28.1  +40.5  +48.5
//       T6  +3.1   +1.7   +2.6   +9.9  +29.1  +39.8  +46.5
//
// bf16 favours the wider tile (target 6, fewer tiles) up to k=20, where it beats
// target 4 by ~1pp; only at k>=24 does the heavier spill pressure prefer more
// tiles (target 4), by ~0.5-1.4pp. k=16 is the production configuration and lives
// in the target-6 win region, so bf16 defaults to 6. Below k=12 tiling is a net
// loss on bf16 (k=10 -1.3%, k=11 -0.9% at either target), hence the threshold 12.
//
// q512 stages an extra scale_inv per expert, so it profits earlier (from k=10)
// and peaks at the *narrowest* tile count: at k=16 target 8 (2 tiles) gives
// +15.9% vs +8.5% for target 6, so q512 defaults to 8. (At k=32 q512 would rather
// have target 4, +43.8 vs +32.9, but k=16 is production; revisit if k=32 ships.)
//
// Override any of these at build time; a target >= kNumTopk, or a kNumTopk below
// the threshold, keeps the stock untiled shape.
#ifndef DEEPEP_COMBINE_TOPK_TILE_BF16
#define DEEPEP_COMBINE_TOPK_TILE_BF16 6
#endif
#ifndef DEEPEP_COMBINE_TOPK_MIN_BF16
#define DEEPEP_COMBINE_TOPK_MIN_BF16 12
#endif
#ifndef DEEPEP_COMBINE_TOPK_TILE_Q512
#define DEEPEP_COMBINE_TOPK_TILE_Q512 8
#endif
#ifndef DEEPEP_COMBINE_TOPK_MIN_Q512
#define DEEPEP_COMBINE_TOPK_MIN_Q512 10
#endif

template <int kNumTopk, int kTarget, int kMinTopk>
__host__ __device__ constexpr bool tile_combine_topk() {
    // kNumTopk == 0 is the runtime-topk sentinel: the trip count is dynamic, so
    // tiles cannot be peeled at compile time. Keep it on the stock shape.
    return kNumTopk > 0 and kNumTopk >= kMinTopk and kNumTopk > kTarget;
}

// Number of tiles the top-k dimension is split into; 1 means the stock shape.
//
// The per-tile widths are deliberately not fixed at kTarget: the driver derives
// each width from the elements and tiles still outstanding, which spreads the
// remainder across the leading tiles instead of dumping it into a narrow tail.
// k=13 at target 4 becomes 4+3+3+3 rather than 4+4+4+1, and k=20 at target 8
// becomes 7+7+6. A 1-wide tail is measurably bad: at k=13 the q512 path scored
// only +0.1% with 4+4+4+1 while its k=12 (4+4+4) and k=14 (4+4+4+2) neighbours
// scored +3.9% and +5.0%, because such a tile issues a quarter of the loads of a
// full one. Values that already divide evenly (k=16 at 8, k=32 at 4) are
// unaffected, so evening out the widths can only help.
template <int kNumTopk, int kTarget, int kMinTopk>
__host__ __device__ constexpr int combine_topk_num_tiles() {
    // A zero target would divide by zero below; catch an out-of-range build knob
    // here instead of emitting an unreadable compile error deep in the recursion.
    static_assert(kTarget >= 1, "DEEPEP_COMBINE_TOPK_TILE_* must be >= 1");
    if (not tile_combine_topk<kNumTopk, kTarget, kMinTopk>())
        return 1;
    return (kNumTopk + kTarget - 1) / kTarget;
}

// Per-path shorthands so the call sites stay readable.
template <int kNumTopk>
__host__ __device__ constexpr int combine_topk_num_tiles_bf16() {
    return combine_topk_num_tiles<kNumTopk, DEEPEP_COMBINE_TOPK_TILE_BF16, DEEPEP_COMBINE_TOPK_MIN_BF16>();
}

template <int kNumTopk>
__host__ __device__ constexpr int combine_topk_num_tiles_q512() {
    return combine_topk_num_tiles<kNumTopk, DEEPEP_COMBINE_TOPK_TILE_Q512, DEEPEP_COMBINE_TOPK_MIN_Q512>();
}

// Helper struct for partial specialization
template<bool kUseFP8, bool kUseINT8, int kQuantSize, int kNumTopk>
struct QuantFuseCombineRecvImpl {
    static __device__ void execute(
        void* combined_x, void* rdma_recv_x, const int64_t* topk_idx, const float* topk_weights,
        int num_combined_tokens, int kHidden, int num_max_dispatch_tokens_per_rank, int sm_id, int num_sms,
        int thread_id, int num_threads, const size_t num_bytes_per_slot_align) {

        // Default implementation
        EP_DEVICE_ASSERT(false);
    }
};

// Specialization for kQuantSize = 128
template<bool kUseFP8, bool kUseINT8, int kNumTopk>
struct QuantFuseCombineRecvImpl<kUseFP8, kUseINT8, QUANT_SIZE_GROUP_128, kNumTopk> {
    static __device__ void execute(
        void* combined_x, void* rdma_recv_x, const int64_t* topk_idx, const float* topk_weights,
        int num_combined_tokens, int kHidden, int num_max_dispatch_tokens_per_rank, int sm_id, int num_sms,
        int thread_id, int num_threads, const size_t num_bytes_per_slot_align) {
        // Implementation for kQuantSize = 128
        EP_DEVICE_ASSERT(kHidden % 512 == 0);

        constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(ppu_bfloat16);
        const size_t hidden_bf16_int4 = kHidden / kNumElemsPerInt4;
        constexpr bool kUse8Bits = kUseFP8 or kUseINT8;
        using vec_t = typename std::conditional<kUse8Bits, int2, int4>::type;
        const size_t hidden_bytes = kHidden * (kUse8Bits ? sizeof(int8_t) : sizeof(ppu_bfloat16));

        using quant_t = typename SelectType<kUseFP8, kUseINT8>::type;

        const int num_combine_group = 2;
        int num_warps = num_threads / WARP_SIZE;
        int warp_id = thread_id / WARP_SIZE;

        int warps_group0 = (num_warps + 1) / 2;
        int combine_group_id = (warp_id < warps_group0) ? 0 : 1;
        int group_start_warp = (combine_group_id == 0) ? 0 : warps_group0;
        int num_sub_group_warps = (combine_group_id == 0) ? warps_group0 : (num_warps - warps_group0);
        int num_sub_group_threads = num_sub_group_warps * WARP_SIZE;
        int combine_subgroup_thread_id = thread_id - group_start_warp * WARP_SIZE;

        for (int token_idx = sm_id + combine_group_id * num_sms; token_idx < num_combined_tokens; token_idx += num_sms * num_combine_group) {
            // Read top-k indices and weights
            int reg_topk_idx[kNumTopk];
            #pragma unroll
            for (int i = 0; i < kNumTopk; ++ i) {
                reg_topk_idx[i] = static_cast<int>(__ldg(topk_idx + token_idx * kNumTopk + i));
            }

            for (int k = combine_subgroup_thread_id; k < hidden_bf16_int4/2; k += num_sub_group_threads) {
                float combined_values[kNumElemsPerInt4*2] = {0.0f};
                #pragma unroll
                for (int i = 0; i < kNumTopk; ++ i) if (reg_topk_idx[i] >= 0) {
                    // Todo: reg spill
                    float reg_topk_weights = __ldg(topk_weights + token_idx * kNumTopk + i);
                    // Read from sources
                    auto rdma_buffer_type = reinterpret_cast<const int*>(static_cast<uint8_t*>(rdma_recv_x) +
                        (reg_topk_idx[i] * num_max_dispatch_tokens_per_rank + token_idx) * num_bytes_per_slot_align);
                    auto rdma_buffer_row = reinterpret_cast<const uint8_t*>(rdma_buffer_type);
                    auto rdma_buffer_row_scale_inv = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(
                        rdma_buffer_row) + hidden_bytes);

                    // Reduce
                    auto x_vec = ld_nc_global_bulk(reinterpret_cast<const int4*>(rdma_buffer_row) + k/WARP_SIZE*WARP_SIZE);
                    const auto x_type = reinterpret_cast<quant_t*>(&x_vec);

                    float scale_inv[2] = {1.0, 1.0};
                    int pos = ((k/WARP_SIZE)*2)/HALF_WARP_SIZE*WARP_SIZE +
                        ((k/WARP_SIZE)*2)%HALF_WARP_SIZE +
                        (k%WARP_SIZE)/HALF_WARP_SIZE*HALF_WARP_SIZE;
                    scale_inv[0] = ld_nc_global(reinterpret_cast<const float*>(rdma_buffer_row_scale_inv + pos));
                    scale_inv[1] = ld_nc_global(reinterpret_cast<const float*>(rdma_buffer_row_scale_inv + pos + 1));
                    scale_inv[0] *= reg_topk_weights;
                    scale_inv[1] *= reg_topk_weights;

                    #pragma unroll
                    for (int j = 0; j < kNumElemsPerInt4*2; ++ j) {
                        combined_values[j] += (float)(x_type[j]) * scale_inv[j/kNumElemsPerInt4];
                    }
                }

                // Write results
                int4* combined_int4 = reinterpret_cast<int4*>(combined_values);
                auto combined_bf16 = reinterpret_cast<ppu_bfloat16*>(combined_values);
                #pragma unroll
                for (int j = 0; j < kNumElemsPerInt4*2; ++ j) {
                    combined_bf16[j] = static_cast<ppu_bfloat16>(combined_values[j]);
                }
                (static_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4)[k/32*32*2 + (k%32)] = combined_int4[0];
                (static_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4)[k/32*32*2+32 + (k%32)] = combined_int4[1];
            }
        }
    }
};

// Specialization for kQuantSize = 512
template<bool kUseFP8, bool kUseINT8, int kNumTopk>
struct QuantFuseCombineRecvImpl<kUseFP8, kUseINT8, QUANT_SIZE_GROUP_512, kNumTopk> {
    // Stage `kTile` experts starting at compile-time offset `kBase`, then reduce
    // them. Both bounds are compile-time so `reg_topk_idx` stays register-resident
    // -- a runtime index would demote it to local memory and give back exactly
    // what the tiling saves -- and the loops carry no data-dependent early exit,
    // which is what preserves the load batching the staging exists for.
    //
    // The hoisted index and weight arrays are shared with the stock shape, so
    // tiling introduces no extra loads; only the 4-registers-per-expert payload
    // (`x_vec`) and its `scale_inv` are bounded by the tile.
    template <int kTile, int kBase, int kNumValues>
    static __device__ __forceinline__ void reduce_topk_tile(
        float (&combined_values)[kNumValues], const int (&reg_topk_idx)[kNumTopk],
        const float (&reg_topk_weights)[kNumTopk], void* rdma_recv_x, int token_idx,
        int num_max_dispatch_tokens_per_rank, const size_t num_bytes_per_slot_align,
        const size_t hidden_bytes, int k) {
        using quant_t = typename SelectType<kUseFP8, kUseINT8>::type;
        constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(ppu_bfloat16);
        // Guards the staging arrays below: kTile == 0 would declare them zero-length.
        // Only reachable if kNumTopk == 0 (the runtime-topk sentinel) were ever routed
        // to this static path, which the callers must not do.
        static_assert(kTile > 0, "combine recv tile width must be positive");

        int4 x_vec[kTile];
        float scale_inv[kTile];

        #pragma unroll
        for (int t = 0; t < kTile; ++ t) {
            const uint8_t* rdma_buffer_row;
            if (reg_topk_idx[kBase + t] >= 0) {
                // Read from sources
                auto rdma_buffer_type = reinterpret_cast<const int*>(static_cast<uint8_t*>(rdma_recv_x) +
                    (reg_topk_idx[kBase + t] * num_max_dispatch_tokens_per_rank + token_idx) * num_bytes_per_slot_align);
                rdma_buffer_row = reinterpret_cast<const uint8_t*>(rdma_buffer_type);
            } else {
                rdma_buffer_row = static_cast<uint8_t*>(rdma_recv_x);
            }

            x_vec[t] = ld_nc_global_bulk(reinterpret_cast<const int4*>(rdma_buffer_row) + k/WARP_SIZE*WARP_SIZE);

            auto rdma_buffer_row_scale_inv = reinterpret_cast<const float*>(
                reinterpret_cast<const uint8_t*>(rdma_buffer_row) + hidden_bytes);
            scale_inv[t] = ld_nc_global(reinterpret_cast<const float*>(rdma_buffer_row_scale_inv + k/WARP_SIZE));
        }

        #pragma unroll
        for (int t = 0; t < kTile; ++ t) if (reg_topk_idx[kBase + t] >= 0) {
            const auto x_type = reinterpret_cast<quant_t*>(&(x_vec[t]));
            float scale = scale_inv[t] * reg_topk_weights[kBase + t];

            #pragma unroll
            for (int j = 0; j < kNumElemsPerInt4*2; ++ j)
                combined_values[j] += (float)(x_type[j]) * scale;
        }
    }

    // Walk the tiles. Each width is `ceil(remaining / tiles_left)`, so the
    // remainder lands on the leading tiles and the split is even; every width and
    // base is still a compile-time constant. kTilesLeft == 1 emits the final tile,
    // which is how the untiled shape (num_tiles == 1) also flows through here.
    template <int kBase, int kRemaining, int kTilesLeft, int kNumValues>
    static __device__ __forceinline__ void reduce_topk_all(
        float (&combined_values)[kNumValues], const int (&reg_topk_idx)[kNumTopk],
        const float (&reg_topk_weights)[kNumTopk], void* rdma_recv_x, int token_idx,
        int num_max_dispatch_tokens_per_rank, const size_t num_bytes_per_slot_align,
        const size_t hidden_bytes, int k) {
        constexpr int kTile = (kRemaining + kTilesLeft - 1) / kTilesLeft;
        reduce_topk_tile<kTile, kBase>(combined_values, reg_topk_idx, reg_topk_weights,
            rdma_recv_x, token_idx, num_max_dispatch_tokens_per_rank,
            num_bytes_per_slot_align, hidden_bytes, k);
        if constexpr (kTilesLeft > 1)
            reduce_topk_all<kBase + kTile, kRemaining - kTile, kTilesLeft - 1>(combined_values,
                reg_topk_idx, reg_topk_weights, rdma_recv_x, token_idx,
                num_max_dispatch_tokens_per_rank, num_bytes_per_slot_align, hidden_bytes, k);
    }

    static __device__ void execute(
        void* combined_x, void* rdma_recv_x, const int64_t* topk_idx, const float* topk_weights,
        int num_combined_tokens, int kHidden, int num_max_dispatch_tokens_per_rank, int sm_id, int num_sms,
        int thread_id, int num_threads, const size_t num_bytes_per_slot_align) {
        // Implementation for kQuantSize = 512
        EP_DEVICE_ASSERT(kHidden % 512 == 0);

        constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(ppu_bfloat16);
        const size_t hidden_bf16_int4 = kHidden / kNumElemsPerInt4;
        constexpr bool kUse8Bits = kUseFP8 or kUseINT8;
        using vec_t = typename std::conditional<kUse8Bits, int2, int4>::type;
        const size_t hidden_bytes = kHidden * (kUse8Bits ? sizeof(int8_t) : sizeof(ppu_bfloat16));

        const int num_combine_group = 2;
        int num_warps = num_threads / WARP_SIZE;
        int warp_id = thread_id / WARP_SIZE;

        int warps_group0 = (num_warps + 1) / 2;
        int combine_group_id = (warp_id < warps_group0) ? 0 : 1;
        int group_start_warp = (combine_group_id == 0) ? 0 : warps_group0;
        int num_sub_group_warps = (combine_group_id == 0) ? warps_group0 : (num_warps - warps_group0);
        int num_sub_group_threads = num_sub_group_warps * WARP_SIZE;
        int combine_subgroup_thread_id = thread_id - group_start_warp * WARP_SIZE;

        for (int token_idx = sm_id + combine_group_id * num_sms; token_idx < num_combined_tokens; token_idx += num_sms * num_combine_group) {
            // Read top-k indices and weights
            int reg_topk_idx[kNumTopk];
            float reg_topk_weights[kNumTopk];
            #pragma unroll
            for (int i = 0; i < kNumTopk; ++ i) {
                reg_topk_idx[i] = static_cast<int>(__ldg(topk_idx + token_idx * kNumTopk + i));
                reg_topk_weights[i] = __ldg(topk_weights + token_idx * kNumTopk + i);
            }

            for (int k = combine_subgroup_thread_id; k < hidden_bf16_int4/2; k += num_sub_group_threads) {
                float combined_values[kNumElemsPerInt4*2] = {0.0f};

                reduce_topk_all<0, kNumTopk, combine_topk_num_tiles_q512<kNumTopk>()>(
                    combined_values, reg_topk_idx, reg_topk_weights, rdma_recv_x, token_idx,
                    num_max_dispatch_tokens_per_rank, num_bytes_per_slot_align, hidden_bytes, k);

                // Write results
                int4* combined_int4 = reinterpret_cast<int4*>(combined_values);
                auto combined_bf16 = reinterpret_cast<ppu_bfloat16*>(&combined_values);
                #pragma unroll
                for (int j = 0; j < kNumElemsPerInt4*2; ++ j)
                    combined_bf16[j] = static_cast<ppu_bfloat16>(combined_values[j]);
                (static_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4)[k/32*32*2 + (k%32)] = combined_int4[0];
                (static_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4)[k/32*32*2 + (k%32)+32] = combined_int4[1];
            }
        }
    }
};

// Function template that delegates to the helper struct
template<bool kUseFP8, bool kUseINT8, int kQuantSize, int kNumTopk>
__device__ void quant_fuse_combine_recv(
    void* combined_x, void* rdma_recv_x, const int64_t* topk_idx, const float* topk_weights,
    int num_combined_tokens, int kHidden, int num_max_dispatch_tokens_per_rank, int sm_id, int num_sms,
    int thread_id, int num_threads, const size_t num_bytes_per_slot_align) {
    QuantFuseCombineRecvImpl<kUseFP8, kUseINT8, kQuantSize, kNumTopk>::execute(
        combined_x, rdma_recv_x, topk_idx, topk_weights,
        num_combined_tokens, kHidden, num_max_dispatch_tokens_per_rank, sm_id, num_sms, thread_id,
        num_threads, num_bytes_per_slot_align);
}

// BF16 counterparts of the q512 tile helpers above; same contract, no scale_inv.
template <int kNumTopk, int kTile, int kBase, int kNumValues>
__device__ __forceinline__ void combine_recv_reduce_tile(
    float (&combined_values)[kNumValues], const int (&reg_topk_idx)[kNumTopk],
    const float (&reg_topk_weights)[kNumTopk], void* rdma_recv_x, int token_idx,
    int num_max_dispatch_tokens_per_rank, const size_t num_bytes_per_slot_align, int k) {
    // See the q512 twin: kTile == 0 would declare a zero-length staging array.
    static_assert(kTile > 0, "combine recv tile width must be positive");

    int4 x_vec[kTile];

    #pragma unroll
    for (int t = 0; t < kTile; ++ t) {
        const uint8_t* rdma_buffer_row;
        if (reg_topk_idx[kBase + t] >= 0) {
            // Read from sources
            auto rdma_buffer_type = reinterpret_cast<const int*>(static_cast<uint8_t*>(rdma_recv_x) + (reg_topk_idx[kBase + t] * num_max_dispatch_tokens_per_rank + token_idx) * num_bytes_per_slot_align);
            rdma_buffer_row = reinterpret_cast<const uint8_t*>(rdma_buffer_type);
        } else {
            rdma_buffer_row = static_cast<uint8_t*>(rdma_recv_x);
        }

        x_vec[t] = ld_nc_global_bulk(reinterpret_cast<const int4*>(rdma_buffer_row) + k / WARP_SIZE * WARP_SIZE);
    }
    #pragma unroll
    for (int t = 0; t < kTile; ++ t) if (reg_topk_idx[kBase + t] >= 0) {
        // Reduce
        const auto x_type = reinterpret_cast<ppu_bfloat16*>(&(x_vec[t]));

        #pragma unroll
        for (int j = 0; j < kNumValues; ++ j)
            combined_values[j] += (float)(x_type[j]) * reg_topk_weights[kBase + t];
    }
}

template <int kNumTopk, int kBase, int kRemaining, int kTilesLeft, int kNumValues>
__device__ __forceinline__ void combine_recv_reduce_all(
    float (&combined_values)[kNumValues], const int (&reg_topk_idx)[kNumTopk],
    const float (&reg_topk_weights)[kNumTopk], void* rdma_recv_x, int token_idx,
    int num_max_dispatch_tokens_per_rank, const size_t num_bytes_per_slot_align, int k) {
    constexpr int kTile = (kRemaining + kTilesLeft - 1) / kTilesLeft;
    combine_recv_reduce_tile<kNumTopk, kTile, kBase>(combined_values, reg_topk_idx,
        reg_topk_weights, rdma_recv_x, token_idx, num_max_dispatch_tokens_per_rank,
        num_bytes_per_slot_align, k);
    if constexpr (kTilesLeft > 1)
        combine_recv_reduce_all<kNumTopk, kBase + kTile, kRemaining - kTile, kTilesLeft - 1>(
            combined_values, reg_topk_idx, reg_topk_weights, rdma_recv_x, token_idx,
            num_max_dispatch_tokens_per_rank, num_bytes_per_slot_align, k);
}

template<int kNumTopk>
__device__ __forceinline__ void load_combine_routes(
        int token_idx, const int64_t* topk_idx, const float* topk_weights,
        int (&reg_topk_idx)[kNumTopk], float (&reg_topk_weights)[kNumTopk]) {
    #pragma unroll
    for (int i = 0; i < kNumTopk; ++ i) {
        reg_topk_idx[i] = static_cast<int>(__ldg(topk_idx + token_idx * kNumTopk + i));
        reg_topk_weights[i] = __ldg(topk_weights + token_idx * kNumTopk + i);
    }
}

template<int kNumTopk>
__device__ __forceinline__ void reduce_combine_row(
        void* combined_x, void* rdma_recv_x, int token_idx, size_t hidden_bf16_int4,
        int num_max_dispatch_tokens_per_rank, int thread_id, int num_threads,
        size_t num_bytes_per_slot_align, const int (&reg_topk_idx)[kNumTopk],
        const float (&reg_topk_weights)[kNumTopk]) {
    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(ppu_bfloat16);
    for (int k = thread_id; k < hidden_bf16_int4; k += num_threads) {
        float combined_values[kNumElemsPerInt4] = {0.0f};

        combine_recv_reduce_all<kNumTopk, 0, kNumTopk, combine_topk_num_tiles_bf16<kNumTopk>()>(
            combined_values, reg_topk_idx, reg_topk_weights, rdma_recv_x, token_idx,
            num_max_dispatch_tokens_per_rank, num_bytes_per_slot_align, k);

        // Write results
        int4& combined_int4 = *reinterpret_cast<int4*>(combined_values);
        auto combined_bf16 = reinterpret_cast<ppu_bfloat16*>(&combined_values);
        #pragma unroll
        for (int j = 0; j < kNumElemsPerInt4; ++ j)
            combined_bf16[j] = static_cast<ppu_bfloat16>(combined_values[j]);
        // Pair the bulk load's lane/register layout with a bulk store;
        // top-k weights are uniform across hidden elements.
        st_na_global_bulk(static_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4 + k / WARP_SIZE * WARP_SIZE, combined_int4);
    }
}

template<int kNumTopk>
__device__ void combine_recv(void* combined_x, void* rdma_recv_x, const int64_t* topk_idx, const float* topk_weights,
    int num_combined_tokens, int kHidden, int num_max_dispatch_tokens_per_rank, int sm_id, int num_sms,
    int thread_id, int num_threads, const size_t num_bytes_per_slot_align) {

    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(ppu_bfloat16);
    const size_t hidden_bf16_int4 = kHidden / kNumElemsPerInt4;

    for (int token_idx = sm_id; token_idx < num_combined_tokens; token_idx += num_sms) {
        int experts[kNumTopk];
        float weights[kNumTopk];
        load_combine_routes(token_idx, topk_idx, topk_weights, experts, weights);
        reduce_combine_row(combined_x, rdma_recv_x, token_idx, hidden_bf16_int4,
                           num_max_dispatch_tokens_per_rank, thread_id, num_threads,
                           num_bytes_per_slot_align, experts, weights);
    }
}

// ============================================================================
// num_topk fallback: runtime-num_topk receive paths.
//
// These mirror `combine_recv` / `quant_fuse_combine_recv` above but take
// num_topk as a runtime argument, so a single instantiation covers any num_topk
// in [1, 32] without a dedicated template specialization. They are deliberately
// *separate* functions rather than a generalization of the static ones: the
// static paths are the shipped, performance-critical ones and must keep their
// exact codegen (fully unrolled top-k loops, register-resident top-k arrays),
// which a runtime trip count cannot provide.
//
// The only structural difference is how the top-k slots are staged. A runtime
// num_topk cannot size a register array, so the prefetching variants walk the
// slots in fixed-size tiles of `kNumTopkFallbackTileBf16` and the tail slots of the
// last tile (i >= num_topk) are handled exactly like a masked-out expert
// (topk_idx < 0): they read the rdma_recv_x base and are dropped from the
// reduction. That keeps every load warp-collective, which the bulk loads
// require -- num_topk, token_idx and the tile bound are all warp-uniform, so no
// lane of a warp ever skips a load its peers execute.
// ============================================================================

// Slots staged per iteration by the prefetching fallback paths, per recv path.
//
// Unlike the static paths, the fallback cannot even out the split: num_topk is a
// runtime value, so the last tile is padded with masked slots that still issue
// their warp-collective load (that uniformity is what the bulk loads require).
// A wider tile therefore buys fewer tiles but wastes ceil(k/T)*T - k loads --
// e.g. at num_topk=16, T=4 wastes none while T=6 wastes 2. That tradeoff does
// not exist on the static side, so these widths are tuned separately and must
// not simply be copied from DEEPEP_COMBINE_TOPK_TILE_{BF16,Q512}.
//
// 4 keeps the staged x_vec/scale_inv registers at or below what the common static
// num_topk=8 path already uses, so the fallback does not regress occupancy.
#ifndef DEEPEP_COMBINE_TOPK_FALLBACK_TILE_BF16
#define DEEPEP_COMBINE_TOPK_FALLBACK_TILE_BF16 4
#endif
#ifndef DEEPEP_COMBINE_TOPK_FALLBACK_TILE_Q512
#define DEEPEP_COMBINE_TOPK_FALLBACK_TILE_Q512 4
#endif
constexpr int kNumTopkFallbackTileBf16 = DEEPEP_COMBINE_TOPK_FALLBACK_TILE_BF16;
constexpr int kNumTopkFallbackTileQ512 = DEEPEP_COMBINE_TOPK_FALLBACK_TILE_Q512;
EP_STATIC_ASSERT(kNumTopkFallbackTileBf16 >= 1 and kNumTopkFallbackTileQ512 >= 1,
                 "fallback tile width must be positive");

// `inline` matters here: unlike the static `combine_recv` above this is not a
// template, and this header is included by every per-num_topk translation unit,
// so external linkage would be a duplicate symbol at device link time.
inline __device__ void combine_recv_dynamic(void* combined_x, void* rdma_recv_x, const int64_t* topk_idx, const float* topk_weights,
    int num_combined_tokens, int kHidden, int num_max_dispatch_tokens_per_rank, int sm_id, int num_sms,
    int thread_id, int num_threads, const size_t num_bytes_per_slot_align, int num_topk) {

    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(ppu_bfloat16);
    const size_t hidden_bf16_int4 = kHidden / kNumElemsPerInt4;

    for (int token_idx = sm_id; token_idx < num_combined_tokens; token_idx += num_sms) {
        const auto token_topk_idx = topk_idx + static_cast<int64_t>(token_idx) * num_topk;
        const auto token_topk_weights = topk_weights + static_cast<int64_t>(token_idx) * num_topk;

        for (int k = thread_id; k < hidden_bf16_int4; k += num_threads) {
            float combined_values[kNumElemsPerInt4] = {0.0f};

            for (int i_base = 0; i_base < num_topk; i_base += kNumTopkFallbackTileBf16) {
                int reg_topk_idx[kNumTopkFallbackTileBf16];
                float reg_topk_weights[kNumTopkFallbackTileBf16];
                int4 x_vec[kNumTopkFallbackTileBf16];

                #pragma unroll
                for (int t = 0; t < kNumTopkFallbackTileBf16; ++ t) {
                    const int i = i_base + t;
                    // Tail slots of the last tile are indistinguishable from a
                    // masked-out expert, so they take the same path.
                    reg_topk_idx[t] = (i < num_topk) ? static_cast<int>(__ldg(token_topk_idx + i)) : -1;
                    reg_topk_weights[t] = (i < num_topk) ? __ldg(token_topk_weights + i) : 0.0f;

                    const uint8_t* rdma_buffer_row;
                    if (reg_topk_idx[t] >= 0) {
                        // Read from sources
                        auto rdma_buffer_type = reinterpret_cast<const int*>(static_cast<uint8_t*>(rdma_recv_x) + (reg_topk_idx[t] * num_max_dispatch_tokens_per_rank + token_idx) * num_bytes_per_slot_align);
                        rdma_buffer_row = reinterpret_cast<const uint8_t*>(rdma_buffer_type);
                    } else {
                        rdma_buffer_row = static_cast<uint8_t*>(rdma_recv_x);
                    }

                    x_vec[t] = ld_nc_global(reinterpret_cast<const int4*>(rdma_buffer_row) + k);
                }

                #pragma unroll
                for (int t = 0; t < kNumTopkFallbackTileBf16; ++ t) if (reg_topk_idx[t] >= 0) {
                    // Reduce
                    const auto x_type = reinterpret_cast<ppu_bfloat16*>(&(x_vec[t]));

                    #pragma unroll
                    for (int j = 0; j < kNumElemsPerInt4; ++ j)
                        combined_values[j] += (float)(x_type[j]) * reg_topk_weights[t];
                }
            }

            // Write results
            int4& combined_int4 = *reinterpret_cast<int4*>(combined_values);
            auto combined_bf16 = reinterpret_cast<ppu_bfloat16*>(&combined_values);
            #pragma unroll
            for (int j = 0; j < kNumElemsPerInt4; ++ j)
                combined_bf16[j] = static_cast<ppu_bfloat16>(combined_values[j]);
            (static_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4)[k] = combined_int4;
        }
    }
}

// Helper struct for partial specialization, runtime-num_topk twin of
// QuantFuseCombineRecvImpl. kNumTopk is gone from the parameter list; every
// other template argument and the whole memory layout are unchanged.
template<bool kUseFP8, bool kUseINT8, int kQuantSize>
struct QuantFuseCombineRecvDynamicImpl {
    static __device__ void execute(
        void* combined_x, void* rdma_recv_x, const int64_t* topk_idx, const float* topk_weights,
        int num_combined_tokens, int kHidden, int num_max_dispatch_tokens_per_rank, int sm_id, int num_sms,
        int thread_id, int num_threads, const size_t num_bytes_per_slot_align, int num_topk) {

        // Default implementation
        EP_DEVICE_ASSERT(false);
    }
};

// Specialization for kQuantSize = 128
template<bool kUseFP8, bool kUseINT8>
struct QuantFuseCombineRecvDynamicImpl<kUseFP8, kUseINT8, QUANT_SIZE_GROUP_128> {
    static __device__ void execute(
        void* combined_x, void* rdma_recv_x, const int64_t* topk_idx, const float* topk_weights,
        int num_combined_tokens, int kHidden, int num_max_dispatch_tokens_per_rank, int sm_id, int num_sms,
        int thread_id, int num_threads, const size_t num_bytes_per_slot_align, int num_topk) {
        // Implementation for kQuantSize = 128
        EP_DEVICE_ASSERT(kHidden % 512 == 0);

        constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(ppu_bfloat16);
        const size_t hidden_bf16_int4 = kHidden / kNumElemsPerInt4;
        constexpr bool kUse8Bits = kUseFP8 or kUseINT8;
        const size_t hidden_bytes = kHidden * (kUse8Bits ? sizeof(int8_t) : sizeof(ppu_bfloat16));

        using quant_t = typename SelectType<kUseFP8, kUseINT8>::type;

        const int num_combine_group = 2;
        int num_warps = num_threads / WARP_SIZE;
        int warp_id = thread_id / WARP_SIZE;

        int warps_group0 = (num_warps + 1) / 2;
        int combine_group_id = (warp_id < warps_group0) ? 0 : 1;
        int group_start_warp = (combine_group_id == 0) ? 0 : warps_group0;
        int num_sub_group_warps = (combine_group_id == 0) ? warps_group0 : (num_warps - warps_group0);
        int num_sub_group_threads = num_sub_group_warps * WARP_SIZE;
        int combine_subgroup_thread_id = thread_id - group_start_warp * WARP_SIZE;

        for (int token_idx = sm_id + combine_group_id * num_sms; token_idx < num_combined_tokens; token_idx += num_sms * num_combine_group) {
            const auto token_topk_idx = topk_idx + static_cast<int64_t>(token_idx) * num_topk;
            const auto token_topk_weights = topk_weights + static_cast<int64_t>(token_idx) * num_topk;

            for (int k = combine_subgroup_thread_id; k < hidden_bf16_int4/2; k += num_sub_group_threads) {
                float combined_values[kNumElemsPerInt4*2] = {0.0f};
                // This path loads inside the reduction anyway (the static twin only
                // hoists the index array), so no tiling is needed: reading the index
                // here costs one extra cached __ldg and keeps the register file flat.
                for (int i = 0; i < num_topk; ++ i) {
                    const int reg_topk_idx = static_cast<int>(__ldg(token_topk_idx + i));
                    if (reg_topk_idx < 0)
                        continue;
                    float reg_topk_weights = __ldg(token_topk_weights + i);
                    // Read from sources
                    auto rdma_buffer_type = reinterpret_cast<const int*>(static_cast<uint8_t*>(rdma_recv_x) +
                        (reg_topk_idx * num_max_dispatch_tokens_per_rank + token_idx) * num_bytes_per_slot_align);
                    auto rdma_buffer_row = reinterpret_cast<const uint8_t*>(rdma_buffer_type);
                    auto rdma_buffer_row_scale_inv = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(
                        rdma_buffer_row) + hidden_bytes);

                    // Reduce
                    auto x_vec = ld_nc_global_bulk(reinterpret_cast<const int4*>(rdma_buffer_row) + k/WARP_SIZE*WARP_SIZE);
                    const auto x_type = reinterpret_cast<quant_t*>(&x_vec);

                    float scale_inv[2] = {1.0, 1.0};
                    int pos = ((k/WARP_SIZE)*2)/HALF_WARP_SIZE*WARP_SIZE +
                        ((k/WARP_SIZE)*2)%HALF_WARP_SIZE +
                        (k%WARP_SIZE)/HALF_WARP_SIZE*HALF_WARP_SIZE;
                    scale_inv[0] = ld_nc_global(reinterpret_cast<const float*>(rdma_buffer_row_scale_inv + pos));
                    scale_inv[1] = ld_nc_global(reinterpret_cast<const float*>(rdma_buffer_row_scale_inv + pos + 1));
                    scale_inv[0] *= reg_topk_weights;
                    scale_inv[1] *= reg_topk_weights;

                    #pragma unroll
                    for (int j = 0; j < kNumElemsPerInt4*2; ++ j) {
                        combined_values[j] += (float)(x_type[j]) * scale_inv[j/kNumElemsPerInt4];
                    }
                }

                // Write results
                int4* combined_int4 = reinterpret_cast<int4*>(combined_values);
                auto combined_bf16 = reinterpret_cast<ppu_bfloat16*>(combined_values);
                #pragma unroll
                for (int j = 0; j < kNumElemsPerInt4*2; ++ j) {
                    combined_bf16[j] = static_cast<ppu_bfloat16>(combined_values[j]);
                }
                (static_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4)[k/32*32*2 + (k%32)] = combined_int4[0];
                (static_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4)[k/32*32*2+32 + (k%32)] = combined_int4[1];
            }
        }
    }
};

// Specialization for kQuantSize = 512
template<bool kUseFP8, bool kUseINT8>
struct QuantFuseCombineRecvDynamicImpl<kUseFP8, kUseINT8, QUANT_SIZE_GROUP_512> {
    static __device__ void execute(
        void* combined_x, void* rdma_recv_x, const int64_t* topk_idx, const float* topk_weights,
        int num_combined_tokens, int kHidden, int num_max_dispatch_tokens_per_rank, int sm_id, int num_sms,
        int thread_id, int num_threads, const size_t num_bytes_per_slot_align, int num_topk) {
        // Implementation for kQuantSize = 512
        EP_DEVICE_ASSERT(kHidden % 512 == 0);

        constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(ppu_bfloat16);
        const size_t hidden_bf16_int4 = kHidden / kNumElemsPerInt4;
        constexpr bool kUse8Bits = kUseFP8 or kUseINT8;
        const size_t hidden_bytes = kHidden * (kUse8Bits ? sizeof(int8_t) : sizeof(ppu_bfloat16));

        using quant_t = typename SelectType<kUseFP8, kUseINT8>::type;

        const int num_combine_group = 2;
        int num_warps = num_threads / WARP_SIZE;
        int warp_id = thread_id / WARP_SIZE;

        int warps_group0 = (num_warps + 1) / 2;
        int combine_group_id = (warp_id < warps_group0) ? 0 : 1;
        int group_start_warp = (combine_group_id == 0) ? 0 : warps_group0;
        int num_sub_group_warps = (combine_group_id == 0) ? warps_group0 : (num_warps - warps_group0);
        int num_sub_group_threads = num_sub_group_warps * WARP_SIZE;
        int combine_subgroup_thread_id = thread_id - group_start_warp * WARP_SIZE;

        for (int token_idx = sm_id + combine_group_id * num_sms; token_idx < num_combined_tokens; token_idx += num_sms * num_combine_group) {
            const auto token_topk_idx = topk_idx + static_cast<int64_t>(token_idx) * num_topk;
            const auto token_topk_weights = topk_weights + static_cast<int64_t>(token_idx) * num_topk;

            for (int k = combine_subgroup_thread_id; k < hidden_bf16_int4/2; k += num_sub_group_threads) {
                float combined_values[kNumElemsPerInt4*2] = {0.0f};

                for (int i_base = 0; i_base < num_topk; i_base += kNumTopkFallbackTileQ512) {
                    int reg_topk_idx[kNumTopkFallbackTileQ512];
                    float reg_topk_weights[kNumTopkFallbackTileQ512];
                    int4 x_vec[kNumTopkFallbackTileQ512];
                    float scale_inv[kNumTopkFallbackTileQ512];

                    #pragma unroll
                    for (int t = 0; t < kNumTopkFallbackTileQ512; ++ t) {
                        const int i = i_base + t;
                        // Tail slots of the last tile are indistinguishable from a
                        // masked-out expert, so they take the same path. The bulk load
                        // below is warp-collective and i_base/num_topk are warp-uniform,
                        // so every lane still issues it.
                        reg_topk_idx[t] = (i < num_topk) ? static_cast<int>(__ldg(token_topk_idx + i)) : -1;
                        reg_topk_weights[t] = (i < num_topk) ? __ldg(token_topk_weights + i) : 0.0f;

                        const uint8_t* rdma_buffer_row;
                        if (reg_topk_idx[t] >= 0) {
                            // Read from sources
                            auto rdma_buffer_type = reinterpret_cast<const int*>(static_cast<uint8_t*>(rdma_recv_x) +
                                (reg_topk_idx[t] * num_max_dispatch_tokens_per_rank + token_idx) * num_bytes_per_slot_align);
                            rdma_buffer_row = reinterpret_cast<const uint8_t*>(rdma_buffer_type);
                        } else {
                            rdma_buffer_row = static_cast<uint8_t*>(rdma_recv_x);
                        }

                        x_vec[t] = ld_nc_global_bulk(reinterpret_cast<const int4*>(rdma_buffer_row) + k/WARP_SIZE*WARP_SIZE);

                        auto rdma_buffer_row_scale_inv = reinterpret_cast<const float*>(
                            reinterpret_cast<const uint8_t*>(rdma_buffer_row) + hidden_bytes);
                        scale_inv[t] = ld_nc_global(reinterpret_cast<const float*>(rdma_buffer_row_scale_inv + k/WARP_SIZE));
                    }

                    #pragma unroll
                    for (int t = 0; t < kNumTopkFallbackTileQ512; ++ t) if (reg_topk_idx[t] >= 0) {
                        const auto x_type = reinterpret_cast<quant_t*>(&(x_vec[t]));
                        float scale = scale_inv[t] * reg_topk_weights[t];

                        #pragma unroll
                        for (int j = 0; j < kNumElemsPerInt4*2; ++ j)
                            combined_values[j] += (float)(x_type[j]) * scale;
                    }
                }

                // Write results
                int4* combined_int4 = reinterpret_cast<int4*>(combined_values);
                auto combined_bf16 = reinterpret_cast<ppu_bfloat16*>(&combined_values);
                #pragma unroll
                for (int j = 0; j < kNumElemsPerInt4*2; ++ j)
                    combined_bf16[j] = static_cast<ppu_bfloat16>(combined_values[j]);
                (static_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4)[k/32*32*2 + (k%32)] = combined_int4[0];
                (static_cast<int4*>(combined_x) + token_idx * hidden_bf16_int4)[k/32*32*2 + (k%32)+32] = combined_int4[1];
            }
        }
    }
};

// Function template that delegates to the helper struct
template<bool kUseFP8, bool kUseINT8, int kQuantSize>
__device__ void quant_fuse_combine_recv_dynamic(
    void* combined_x, void* rdma_recv_x, const int64_t* topk_idx, const float* topk_weights,
    int num_combined_tokens, int kHidden, int num_max_dispatch_tokens_per_rank, int sm_id, int num_sms,
    int thread_id, int num_threads, const size_t num_bytes_per_slot_align, int num_topk) {
    QuantFuseCombineRecvDynamicImpl<kUseFP8, kUseINT8, kQuantSize>::execute(
        combined_x, rdma_recv_x, topk_idx, topk_weights,
        num_combined_tokens, kHidden, num_max_dispatch_tokens_per_rank, sm_id, num_sms, thread_id,
        num_threads, num_bytes_per_slot_align, num_topk);
}

template <bool kOverlap>
__device__ __forceinline__ void write_combine_send_token_count(
        clock64_t* dump, int sm_id, int num_sms, int num_experts, int num_local_experts,
        int num_ranks, int num_warp_groups, int block_m,
        const int64_t* layout_range, const int* packed_recv_count) {
    int64_t send_tokens = 0;
    if constexpr (not kOverlap) {
        const int num_tasks = min(num_warp_groups, num_experts - sm_id * num_warp_groups);
        for (int g = 0; g < num_tasks; ++g) {
            const int expert_idx = sm_id * num_warp_groups + g;
            const int dst_rank = expert_idx / num_local_experts;
            const int local_expert_idx = expert_idx % num_local_experts;
            int offset, num_tokens_to_send;
            unpack2(__ldg(layout_range + local_expert_idx * num_ranks + dst_rank), num_tokens_to_send, offset);
            send_tokens += num_tokens_to_send;
        }
    } else {
        int valid_signal_idx = 0;
        for (int local_expert_idx = 0; local_expert_idx < num_local_experts; ++local_expert_idx) {
            const int num_tokens_per_expert = packed_recv_count[local_expert_idx];
            const int num_signals = num_tokens_per_expert == 0 ? 1 : ceil_div(num_tokens_per_expert, block_m);
            for (int signal_idx = 0; signal_idx < num_signals; ++signal_idx, ++valid_signal_idx) {
                if (valid_signal_idx % num_sms == sm_id) {
                    const int token_begin_idx = signal_idx * block_m;
                    send_tokens += min(token_begin_idx + block_m, num_tokens_per_expert) - token_begin_idx;
                }
            }
        }
    }
    WRITE_PROFILER_TOKEN_COUNT(dump, sm_id, COMBINE_SEND_TOKENS, send_tokens);
}

template <int kNumTopk>
__device__ __forceinline__ void write_combine_recv_token_count(
        clock64_t* dump, int sm_id, int num_sms, int thread_id, int num_threads,
        int num_combined_tokens, int num_topk, const int64_t* topk_idx,
        int* shared_num_tokens_received, int first_token) {
    const int warp_id = thread_id / WARP_SIZE;
    const int lane_id = get_lane_id();
    const int num_recv_warps = num_threads / WARP_SIZE;
    const int recv_topk = kNumTopk ? kNumTopk : num_topk;
    int recv_tokens = 0;
    for (int64_t token_idx = first_token + static_cast<int64_t>(warp_id) * num_sms;
         token_idx < num_combined_tokens; token_idx += static_cast<int64_t>(num_sms) * num_recv_warps) {
        for (int i = lane_id; i < recv_topk; i += WARP_SIZE)
            recv_tokens += __ldg(topk_idx + token_idx * recv_topk + i) >= 0;
    }
    recv_tokens = warp_reduce_sum(recv_tokens);
    if (lane_id == 0)
        shared_num_tokens_received[warp_id] = recv_tokens;
    __syncthreads();
    if (thread_id == 0) {
        int64_t block_recv_tokens = 0;
        for (int w = 0; w < num_recv_warps; ++w)
            block_recv_tokens += shared_num_tokens_received[w];
        WRITE_PROFILER_TOKEN_COUNT(dump, sm_id, COMBINE_RECV_TOKENS, block_recv_tokens);
    }
}

// The caller partitions each row into jobs of exactly kTileVectors warp stripes.
constexpr int kCombineGroupVectorsPerWarp = 8;

template <int kTileVectors>
__device__ __forceinline__ void combine_group_send_tile(const int4* src, int4* dst, int begin, bool remote) {
    uint4 values[kTileVectors];
    #pragma unroll
    for (int i = 0; i < kTileVectors; ++i) {
        const int column = begin + i * WARP_SIZE;
        values[i] = __ppu_global_ldg_bulk_b32x4(src + column);
    }
    #pragma unroll
    for (int i = 0; i < kTileVectors; ++i) {
        const int column = begin + i * WARP_SIZE;
        if (remote) RemoteStore128NCP(dst + column, values[i]);
        else LocalStore128CG(dst + column, values[i]);
    }
}

// `kSmemMaxLocalExperts` sizes one thing only: the shared, *local*-expert-indexed
// prefix-sum array of the overlap send branch below. It is not a cap on
// `num_experts`. Callers pass their own `kNumMaxLocalExperts` (declared locally in
// the AOT and JIT combine launchers), which the host also turns into the overlap
// branch's capacity.
template <typename Backend, bool kUseFP8, bool kUseINT8, int kHidden, int kQuantSize, int kNumTopk, int kNumBlocksPerSm, int kSmemMaxLocalExperts, bool kOverlap, bool kIcnOnly, bool kCombineTokenBalanced = false, bool kEnableProfiler = false>
__global__ __launch_bounds__(1024, kNumBlocksPerSm) void
combine(void* combined_x,
        void* rdma_recv_x, int64_t* rdma_recv_flag, void* rdma_send_x,
        const void* x, const int64_t* topk_idx, const float* topk_weights,
        const int64_t* src_info, const int64_t* layout_range,
        int* packed_recv_count, int* comp_signal, int block_m, int threshold,
        int64_t* combine_wait_recv_cost_stats,
        int64_t* next_clean, int num_next_clean_count,
        int* atomic_clean_flag, int* atomic_finish_counter_per_expert,
        int num_combined_tokens, int hidden,
        int num_max_dispatch_tokens_per_rank,
        // Runtime twin of the kNumTopk template argument, in the same spirit as
        // `hidden` above. Only the fallback instantiation (kNumTopk == 0) reads
        // it; for a static kNumTopk it is redundant and gets dropped.
        int num_topk,
        int num_experts, int rank, int num_ranks,
        int num_warp_groups, int num_warps_per_group, int group_width,
        int phases, bool zero_copy, bool round_scale,
        volatile uintptr_t* profiler_info,
        typename Backend::Handle comm_handle) {
#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ >= 150)
constexpr bool kSkipCompile = (kNumBlocksPerSm == LL_NUM_BLOCKS_PER_SM * LL_LAUNCH_BOUNDS_HALF_CU_SCALE_FACTOR);
#else
constexpr bool kSkipCompile = false;
#endif
if constexpr (!kSkipCompile) {
    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto num_sms = static_cast<int>(gridDim.x);
    const auto thread_id = static_cast<int>(threadIdx.x);
    const auto num_threads = static_cast<int>(blockDim.x);
    const auto warp_id = thread_id / 32, lane_id = get_lane_id();
    const auto num_local_experts = num_experts / num_ranks;
    const auto warp_group_id = warp_id / num_warps_per_group;
    const auto sub_warp_id = warp_id % num_warps_per_group;
    const auto responsible_expert_idx = sm_id * num_warp_groups + warp_group_id;
    // Profiler-local variables must stay at function scope for INSPECT lookup;
    // when kEnableProfiler=false, the constexpr branches DCE the writes entirely.
    [[maybe_unused]] clock64_t *dump = kEnableProfiler ? reinterpret_cast<clock64_t *>(profiler_info[0]) : nullptr;
    [[maybe_unused]] clock64_t start_time = 0ll;
    [[maybe_unused]] auto work_threads = num_threads;
    if constexpr (kEnableProfiler) {
        if ((sm_id == num_sms - 1) and (num_experts % num_warp_groups != 0)) {
            work_threads = (num_experts % num_warp_groups) * num_warps_per_group * 32;
        }
        EP_DEVICE_ASSERT(num_warp_groups < kNumMaxGroupsWithProfiler);
    }

    constexpr int kNumMaxRecvWarps = 1024 / WARP_SIZE;
    [[maybe_unused]] __shared__ int shared_num_tokens_received[kNumMaxRecvWarps];

    INSPECT(COMBINE_ENTER, false);

    // FP8/INT8 staffs
    constexpr bool kUse8Bits = kUseFP8 or kUseINT8;
    const int num_scales = (kQuantSize == 0) ? 1 : kHidden / kQuantSize;
    const size_t hidden_bytes = kHidden * (kUse8Bits ? sizeof(int8_t) : sizeof(ppu_bfloat16));

    // Data type staffs
    constexpr int kNumElemsPerInt4 = sizeof(int4) / sizeof(ppu_bfloat16);
    const size_t hidden_bf16_int4 = kHidden / kNumElemsPerInt4;

    // Message package
    using vec_t = typename std::conditional<kUse8Bits, int2, int4>::type;
    const size_t scales_size = align<size_t>(num_scales * sizeof(float), sizeof(int4));
    const size_t num_bytes_per_slot = kUse8Bits ? (kHidden + scales_size) : (kHidden * sizeof(ppu_bfloat16));
    const size_t num_int4_per_slot = num_bytes_per_slot / sizeof(int4);
    EP_DEVICE_ASSERT(num_bytes_per_slot % sizeof(int4) == 0);
    const size_t num_bytes_per_slot_align = align<size_t>(num_bytes_per_slot, SIZE_512B);
    bool fuseQuant = kUse8Bits and (not zero_copy) and kIcnOnly and (kQuantSize);

    constexpr bool kGrouped = kCombineTokenBalanced && !kOverlap && kIcnOnly && !kUse8Bits;
    // The host passes the same partition it used to size the launch. This also
    // fixes the completion-flag layout, independently of local tokens/grid size.
    EP_DEVICE_ASSERT(!kGrouped || (group_width > 0 && group_width <= WARP_SIZE));
    const int peer_groups = ceil_div(num_local_experts, group_width);
    const int send_groups = peer_groups * num_ranks;
    // Start reduction on CTAs with fewer sends. Two CTAs can share a wide
    // row when there are enough blocks to process all tokens concurrently.
    const int worker = kGrouped ? (sm_id + num_sms - send_groups % num_sms) % num_sms : sm_id;
    const bool split = kGrouped && num_sms % 2 == 0 && num_combined_tokens <= num_sms / 2 &&
                       hidden_bf16_int4 > num_threads;
    const int recv_block = split ? worker / 2 : worker;
    const int recv_blocks = split ? num_sms / 2 : num_sms;
    const int recv_column = split ? thread_id + worker % 2 * num_threads : thread_id;
    const int recv_stride = split ? 2 * num_threads : num_threads;

    auto wait_groups = [&]() {
        for (int g = thread_id; g < send_groups; g += num_threads) {
            const int src = g / peer_groups;
            const int head = src * num_local_experts + (g % peer_groups) * group_width;
            const auto start = clock64();
            while (!ld_acquire_sys_global(rdma_recv_flag + head)) {}
            if (worker == num_sms - 1 && combine_wait_recv_cost_stats)
                atomicAdd(reinterpret_cast<unsigned long long*>(combine_wait_recv_cost_stats + src), clock64() - start);
        }
    };

    // Sending phase
    if ((phases & LOW_LATENCY_SEND_PHASE) == 0)
        goto LOW_LATENCY_COMBINE_RECV;

    // Clean up next buffer
    if constexpr (kGrouped) {
        if (sm_id == 0) {
            for (int i = thread_id; i < num_next_clean_count; i += num_threads) next_clean[i] = 0;
            __syncthreads();
        }
    } else if (sm_id == 0 and warp_group_id == 0 and sub_warp_id == 0) {
        #pragma unroll
        for (int i = lane_id; i < num_next_clean_count; i += 32)
            next_clean[i] = 0;

        // Notify before executing `int_p`
        __syncwarp();
        if (lane_id == 0)
            atomic_add_release_global(atomic_clean_flag, num_experts);
    }

    if constexpr (not kOverlap) {
        if constexpr (not kCombineTokenBalanced) {
            // Issue IBGDA sends
            if (responsible_expert_idx < num_experts) {
                const auto dst_rank = responsible_expert_idx / num_local_experts;
                const auto local_expert_idx = responsible_expert_idx % num_local_experts;
                const auto global_expert_idx = rank * num_local_experts + local_expert_idx;
                const auto layout = __ldg(layout_range + local_expert_idx * num_ranks + dst_rank);
                const auto local_x = static_cast<const int4*>(x) +
                        local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * hidden_bf16_int4;
                const auto local_src_info = src_info + local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank;
                const auto rdma_send_x_vec = static_cast<uint8_t*>(rdma_send_x) +
                        local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_slot_align;
                const auto rdma_send_x_vec_src = static_cast<uint8_t*>(rdma_send_x) +
                        local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * hidden_bf16_int4 * sizeof(int4);

                // Unpack layout
                int offset, num_tokens_to_send;
                unpack2(layout, num_tokens_to_send, offset);

                // Issue IBGDA send
                for (int token_idx = offset + sub_warp_id; token_idx < offset + num_tokens_to_send; token_idx += num_warps_per_group) {
                    const auto x_int4 = local_x + token_idx * hidden_bf16_int4;
                    const auto rdma_send_type_src_row = reinterpret_cast<int*>(reinterpret_cast<int4*>(rdma_send_x_vec_src) + token_idx * hidden_bf16_int4);
                    const auto rdma_send_type_row = reinterpret_cast<int*>(rdma_send_x_vec + token_idx * num_bytes_per_slot_align);
                    const auto rdma_send_x_vec_row = reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(rdma_send_type_row));
                    const auto rdma_send_x_vec_row_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rdma_send_x_vec_row) + hidden_bytes);

                    // Copy directly to local rank, or copy to buffer and issue RDMA
                    // auto src_idx = __ldg(local_src_info + token_idx);
                    const auto src_idx = __shfl_sync(0xffffffff, static_cast<int>(__ldg(local_src_info + token_idx) & 0xffffffff), 0);
                    const auto buf_ptr = reinterpret_cast<int64_t>(rdma_send_x_vec_row);
                    const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_x) + (global_expert_idx * num_max_dispatch_tokens_per_rank + src_idx) * num_bytes_per_slot_align;
                    const auto dst_p2p_ptr = Backend::p2p_ptr(comm_handle, dst_ptr, rank, dst_rank);
                    const auto* src_int4_ptr = zero_copy ? reinterpret_cast<const int4*>(rdma_send_type_src_row) : x_int4;
                    if constexpr (kIcnOnly) {
                        const auto dst_int4_ptr = reinterpret_cast<int4*>(dst_p2p_ptr);
                        if (kUse8Bits) {
                            const auto dst_int4_ptr_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dst_int4_ptr) + hidden_bytes);
                            quant_process_fuse<kUseFP8, kUseINT8, kHidden, kQuantSize>(dst_rank != rank, src_int4_ptr, dst_int4_ptr, dst_int4_ptr_scales, round_scale);
                        } else {
                            if (dst_rank != rank) {
                                RemoteBulkCopy<int4, 4>(src_int4_ptr, const_cast<int4 *>(dst_int4_ptr), num_int4_per_slot, lane_id);
                            } else {
                                UNROLLED_WARP_COPY(8, lane_id, num_int4_per_slot, dst_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
                            }
                        }
                    } else {
                        if (dst_p2p_ptr == 0) {
                            const auto buf_int4_ptr = reinterpret_cast<int4*>(buf_ptr);
                            const auto buf_int4_ptr_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(buf_int4_ptr) + hidden_bytes);
                            if (kUse8Bits) {
                                quant_process_fuse<kUseFP8, kUseINT8, kHidden, kQuantSize>(false, src_int4_ptr, buf_int4_ptr, buf_int4_ptr_scales, round_scale);
                            } else if (not zero_copy) {
                                UNROLLED_WARP_COPY(8, lane_id, hidden_bf16_int4, buf_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
                            }
                            { typename Backend::template Comm<false, 1, TeamKind::World> _c(comm_handle, local_expert_idx, rank); _c.put_data_warp(reinterpret_cast<void*>(dst_ptr), reinterpret_cast<void*>(buf_ptr), num_bytes_per_slot_align, dst_rank, lane_id, token_idx - offset, Backend::kLLCombinePutFlags); }
                        } else {
                            const auto dst_int4_ptr = reinterpret_cast<int4*>(dst_p2p_ptr);
                            if (kUse8Bits) {
                                const auto dst_int4_ptr_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dst_int4_ptr) + hidden_bytes);
                                quant_process_fuse<kUseFP8, kUseINT8, kHidden, kQuantSize>(dst_rank != rank, src_int4_ptr, dst_int4_ptr, dst_int4_ptr_scales, round_scale);
                            } else {
                                if (dst_rank != rank) {
                                    RemoteBulkCopy<int4, 4>(src_int4_ptr, const_cast<int4 *>(dst_int4_ptr), num_int4_per_slot, lane_id);
                                } else {
                                    UNROLLED_WARP_COPY(8, lane_id, num_int4_per_slot, dst_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
                                }
                            }
                        }
                    }
                }
                INSPECT_PARTIAL(COMBINE_SEND_DATA, false);

                // Put the finishing flag
                EP_DEVICE_ASSERT(num_warps_per_group > 0 and num_warp_groups < 16);
                asm volatile("ppu.bar.sync %0, %1;" :: "r"(warp_group_id + 1), "r"(num_warps_per_group * 32));
                if (sub_warp_id == 0 and lane_id == 0) {
                    while (ld_acquire_global(atomic_clean_flag) == 0);
                    auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_flag + global_expert_idx);
                    auto dst_p2p_ptr = Backend::p2p_ptr(comm_handle, dst_ptr, rank, dst_rank);
                    if constexpr (kIcnOnly) {
                        st_release_sys_global(reinterpret_cast<int64_t*>(dst_p2p_ptr), static_cast<int64_t>(1));
                    } else {
                        if (dst_p2p_ptr == 0) {
                            Backend::notify_set(comm_handle, reinterpret_cast<void*>(dst_ptr), 1,
                                                dst_rank, local_expert_idx);
                        } else {
                            st_release_sys_global(reinterpret_cast<int64_t*>(dst_p2p_ptr), static_cast<int64_t>(1));
                        }
                    }
                    atomic_add_release_global(atomic_clean_flag, -1);
                }
                __syncwarp();
                INSPECT_PARTIAL(COMBINE_SEND_NOTIFY, false);
            }
        } else if constexpr (kGrouped) {
            [[maybe_unused]] int64_t sent = 0;
            const size_t pitch = size_t(num_ranks) * num_max_dispatch_tokens_per_rank;
            const auto* rows = static_cast<const int4*>(zero_copy ? rdma_send_x : x);
            for (int task = sm_id; task < send_groups; task += num_sms) {
                // The first CTA handles our own first group, publishing cleanup
                // before any peer receives its first group flag from this rank.
                const int peer = task / peer_groups;
                const int dst = (rank + peer) % num_ranks;
                const int first = (task % peer_groups) * group_width;
                const int count = min(group_width, num_local_experts - first);
                const auto base = Backend::p2p_ptr(comm_handle, reinterpret_cast<uint64_t>(rdma_recv_x), rank, dst);
                // Each lane owns one expert. Inclusive ends let a ballot locate
                // the expert for any packed row, including runs of empty experts.
                int length = 0, offset = 0;
                if (lane_id < count)
                    unpack2(__ldg(layout_range + (first + lane_id) * num_ranks + dst), length, offset);
                int end = length;
                #pragma unroll
                for (int d = 1; d < WARP_SIZE; d *= 2) {
                    const int left = __shfl_up_sync(0xffffffff, end, d);
                    if (lane_id >= d) end += left;
                }
                const int total = __shfl_sync(0xffffffff, end, WARP_SIZE - 1);
                if constexpr (kEnableProfiler) sent += total;
                // A warp pushes up to 4 KiB of a row directly to its destination.
                constexpr int vectors = kHidden / kNumElemsPerInt4;
                constexpr int tile_words = kCombineGroupVectorsPerWarp * WARP_SIZE;
                constexpr int parts = (vectors + tile_words - 1) / tile_words;
                // Spread the 512-byte vectors evenly over the row's send jobs.
                constexpr int stripes = (vectors + WARP_SIZE - 1) / WARP_SIZE;
                constexpr int stripes_per_part = stripes / parts;
                constexpr int wider_parts = stripes % parts;
                for (int job = warp_id; job < total * parts; job += num_threads / WARP_SIZE) {
                    const int row = job / parts;
                    const int part = job % parts;
                    const int begin = (part * stripes_per_part + min(part, wider_parts)) * WARP_SIZE;
                    const int owner = __ffs(__ballot_sync(0xffffffff, end > row)) - 1;
                    const int expert = first + owner;
                    const size_t packed = size_t(expert) * pitch + row +
                            __shfl_sync(0xffffffff, offset + length - end, owner);
                    const int token = static_cast<int>(__ldg(src_info + packed));
                    const size_t slot = size_t(rank * num_local_experts + expert) * num_max_dispatch_tokens_per_rank + token;
                    auto* inbox = reinterpret_cast<int4*>(base + slot * num_bytes_per_slot_align);
                    if (wider_parts != 0 && part < wider_parts) {
                        combine_group_send_tile<stripes_per_part + 1>(rows + packed * vectors, inbox, begin, dst != rank);
                    } else {
                        combine_group_send_tile<stripes_per_part>(rows + packed * vectors, inbox, begin, dst != rank);
                    }
                }
                __syncthreads();
                if (thread_id == 0) {
                    // Each peer waits for all groups, so ordering its first
                    // flag after our local cleanup suffices for buffer reuse.
                    if (dst != rank && first == 0) {
                        while (!ld_acquire_sys_global(rdma_recv_flag + rank * num_local_experts)) {}
                    }
                    auto* flag = rdma_recv_flag + rank * num_local_experts + first;
                    const auto remote = Backend::p2p_ptr(comm_handle, reinterpret_cast<uint64_t>(flag), rank, dst);
                    st_release_sys_global(reinterpret_cast<int64_t*>(remote), int64_t(1));
                }
            }
            if constexpr (kEnableProfiler) {
                if (dump && thread_id == 0) WRITE_PROFILER_TOKEN_COUNT(dump, sm_id, COMBINE_SEND_TOKENS, sent);
            }
            INSPECT(COMBINE_SEND_NOTIFY, false);
        } else {
            // Token-balanced: block-level token-parallel combine send
            // Each block handles tasks_per_block tasks; all warps share token processing
            const int num_tasks = num_local_experts * num_ranks;
            const int tasks_per_block = (num_tasks + num_sms - 1) / num_sms;
            const int block_task_start = sm_id * tasks_per_block;
            const int block_task_end = min(block_task_start + tasks_per_block, num_tasks);
            // Token-balanced combine may launch num_sms * num_warp_groups > num_experts; guard against
            // the tail SM having task_start > num_tasks (block_num_tasks becomes 0, all
            // downstream loops correctly become no-ops).
            const int block_num_tasks = max(0, block_task_end - block_task_start);
            assert(block_num_tasks <= WARP_SIZE);

            __shared__ int smem_counts[WARP_SIZE];
            __shared__ int smem_offsets[WARP_SIZE];
            __shared__ int smem_prefix[WARP_SIZE + 1];

            const int block_warps = num_threads / WARP_SIZE;
            // Each warp reads the same immutable dispatch layout, one task per lane.
            // For quantized or cross-node sends, probe only on short batches.
            // The per-task counts below remain authoritative for skewed routes.
            const bool probe_layout = (kIcnOnly && !kUse8Bits) || num_combined_tokens < num_sms;
            int count = 0, layout_offset = 0;
            if ((warp_id == 0 || probe_layout) && lane_id < block_num_tasks) {
                const int task = block_task_start + lane_id;
                const auto layout = __ldg(layout_range + (task % num_local_experts) * num_ranks + task / num_local_experts);
                unpack2(layout, count, layout_offset);
            }
            // Interleave tasks on warp IDs with a power-of-two pitch. Select
            // direct assignment only if every task fits in one wave of warps.
            const int shift = 32 - __clz(static_cast<unsigned>(max(1, block_num_tasks) - 1));
            const int pitch = 1 << shift;
            bool small_batch = false;
            if (probe_layout) {
                const int available = (block_warps + pitch - 1 - min(lane_id, pitch - 1)) >> shift;
                small_batch = __all_sync(0xffffffff, count <= available);
            }

            int first, limit, stride;
            int task_local = 0, offset = 0;
            if (small_batch) {
                if constexpr (kUse8Bits && kIcnOnly) {
                    // Keep one warp per token, in the same task order as the prefix-sum path.
                    // The existing one-wave test guarantees at most block_warps tokens.
                    int prefix_end = count;
                    for (int step = 1; step < WARP_SIZE; step *= 2) {
                        int prev = __shfl_up_sync(0xffffffff, prefix_end, step);
                        if (lane_id >= step) prefix_end += prev;
                    }
                    unsigned finished = __ballot_sync(0xffffffff, prefix_end <= warp_id);
                    task_local = min(WARP_SIZE - 1, __popc(finished));
                    first = warp_id - __shfl_sync(0xffffffff, prefix_end - count, task_local);
                    limit = __shfl_sync(0xffffffff, count, task_local);
                    offset = __shfl_sync(0xffffffff, layout_offset, task_local);
                    stride = block_warps;
                } else {
                    task_local = warp_id & (pitch - 1);
                    first = warp_id >> shift;
                    limit = __shfl_sync(0xffffffff, count, task_local);
                    offset = __shfl_sync(0xffffffff, layout_offset, task_local);
                    stride = block_warps;
                }
            } else {
                if (warp_id == 0 && lane_id < block_num_tasks) {
                    smem_counts[lane_id] = count;
                    smem_offsets[lane_id] = layout_offset;
                }
                __syncthreads();

                if (thread_id == 0) {
                    smem_prefix[0] = 0;
                    for (int i = 0; i < block_num_tasks; i++)
                        smem_prefix[i + 1] = smem_prefix[i] + smem_counts[i];
                }
                __syncthreads();

                const int block_total_tokens = smem_prefix[block_num_tasks];
                const int tokens_per_warp = (block_total_tokens + block_warps - 1) / block_warps;
                first = warp_id * tokens_per_warp;
                limit = min(first + tokens_per_warp, block_total_tokens);
                stride = 1;
            }

            for (int index = first; index < limit; index += stride) {
                int token_in_task = index;
                if (!small_batch) {
                    for (int t = task_local + 1; t < block_num_tasks; ++t) {
                        if (smem_prefix[t] > index) break;
                        task_local = t;
                    }
                    token_in_task -= smem_prefix[task_local];
                    offset = smem_offsets[task_local];
                }
                const int task_id = block_task_start + task_local;
                const int local_expert_idx = task_id % num_local_experts;
                const int dst_rank = task_id / num_local_experts;
                const int global_expert_idx = rank * num_local_experts + local_expert_idx;
                const int token_idx = offset + token_in_task;

                const auto local_x = static_cast<const int4*>(x) +
                        local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * hidden_bf16_int4;
                const auto local_src_info = src_info + local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank;
                const auto rdma_send_x_vec_src = static_cast<uint8_t*>(rdma_send_x) +
                        local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * hidden_bf16_int4 * sizeof(int4);

                const auto x_int4 = local_x + token_idx * hidden_bf16_int4;
                const auto rdma_send_type_src_row = reinterpret_cast<int*>(reinterpret_cast<int4*>(rdma_send_x_vec_src) + token_idx * hidden_bf16_int4);
                const auto src_idx = __shfl_sync(0xffffffff, static_cast<int>(__ldg(local_src_info + token_idx) & 0xffffffff), 0);
                const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_x) + (global_expert_idx * num_max_dispatch_tokens_per_rank + src_idx) * num_bytes_per_slot_align;
                const auto dst_p2p_ptr = Backend::p2p_ptr(comm_handle, dst_ptr, rank, dst_rank);
                const auto* src_int4_ptr = zero_copy ? reinterpret_cast<const int4*>(rdma_send_type_src_row) : x_int4;

                if constexpr (kIcnOnly) {
                    const auto dst_int4_ptr = reinterpret_cast<int4*>(dst_p2p_ptr);
                    if (kUse8Bits) {
                        const auto dst_int4_ptr_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dst_int4_ptr) + hidden_bytes);
                        quant_process_fuse<kUseFP8, kUseINT8, kHidden, kQuantSize>(dst_rank != rank, src_int4_ptr, dst_int4_ptr, dst_int4_ptr_scales, round_scale);
                    } else {
                        if (dst_rank != rank) {
                            RemoteBulkCopy<int4, 4>(src_int4_ptr, const_cast<int4 *>(dst_int4_ptr), num_int4_per_slot, lane_id);
                        } else {
                            UNROLLED_WARP_COPY(8, lane_id, num_int4_per_slot, dst_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
                        }
                    }
                } else {
                    const auto rdma_send_x_vec = static_cast<uint8_t*>(rdma_send_x) +
                            local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_slot_align;
                    const auto rdma_send_type_row = reinterpret_cast<int*>(rdma_send_x_vec + token_idx * num_bytes_per_slot_align);
                    const auto rdma_send_x_vec_row = reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(rdma_send_type_row));
                    const auto rdma_send_x_vec_row_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rdma_send_x_vec_row) + hidden_bytes);
                    const auto buf_ptr = reinterpret_cast<int64_t>(rdma_send_x_vec_row);
                    if (dst_p2p_ptr == 0) {
                        const auto buf_int4_ptr = reinterpret_cast<int4*>(buf_ptr);
                        const auto buf_int4_ptr_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(buf_int4_ptr) + hidden_bytes);
                        if (kUse8Bits) {
                            quant_process_fuse<kUseFP8, kUseINT8, kHidden, kQuantSize>(false, src_int4_ptr, buf_int4_ptr, buf_int4_ptr_scales, round_scale);
                        } else if (not zero_copy) {
                            UNROLLED_WARP_COPY(8, lane_id, hidden_bf16_int4, buf_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
                        }
                        // The terminal notification uses the same QP as this payload.
                        // EIC maps it to WRITE_IMM, preserving payload-before-flag
                        // ordering and providing the receive CQE used for RQ recycling.
                        { typename Backend::template Comm<false, 1, TeamKind::World> _c(comm_handle, local_expert_idx, rank); _c.put_data_warp(reinterpret_cast<void*>(dst_ptr), reinterpret_cast<void*>(buf_ptr), num_bytes_per_slot_align, dst_rank, lane_id, token_idx - offset); }
                    } else {
                        const auto dst_int4_ptr = reinterpret_cast<int4*>(dst_p2p_ptr);
                        if (kUse8Bits) {
                            const auto dst_int4_ptr_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dst_int4_ptr) + hidden_bytes);
                            quant_process_fuse<kUseFP8, kUseINT8, kHidden, kQuantSize>(dst_rank != rank, src_int4_ptr, dst_int4_ptr, dst_int4_ptr_scales, round_scale);
                        } else {
                            if (dst_rank != rank) {
                                RemoteBulkCopy<int4, 4>(src_int4_ptr, const_cast<int4 *>(dst_int4_ptr), num_int4_per_slot, lane_id);
                            } else {
                                UNROLLED_WARP_COPY(8, lane_id, num_int4_per_slot, dst_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
                            }
                        }
                    }
                }
            }
            INSPECT(COMBINE_SEND_DATA, false);

            // Synchronize the block before publishing completion flags.
            __syncthreads();

            // The first block_num_tasks warps each send one completion flag.
            if (warp_id < block_num_tasks && lane_id == 0) {
                const int task_id = block_task_start + warp_id;
                const int local_expert_idx_f = task_id % num_local_experts;
                const int dst_rank_f = task_id / num_local_experts;
                const int global_expert_for_flag = rank * num_local_experts + local_expert_idx_f;

                while (ld_acquire_global(atomic_clean_flag) == 0);
                auto flag_dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_flag + global_expert_for_flag);
                auto flag_dst_p2p_ptr = Backend::p2p_ptr(comm_handle, flag_dst_ptr, rank, dst_rank_f);
                if constexpr (kIcnOnly) {
                    st_release_sys_global(reinterpret_cast<int64_t*>(flag_dst_p2p_ptr), static_cast<int64_t>(1));
                } else {
                    if (flag_dst_p2p_ptr == 0) {
                        Backend::notify_set(comm_handle, reinterpret_cast<void*>(flag_dst_ptr), 1,
                                            dst_rank_f, local_expert_idx_f);
                    } else {
                        st_release_sys_global(reinterpret_cast<int64_t*>(flag_dst_p2p_ptr), static_cast<int64_t>(1));
                    }
                }
                atomic_add_release_global(atomic_clean_flag, -1);
            }
            __syncwarp();
            INSPECT(COMBINE_SEND_NOTIFY, false);
        }
    } else {
        // Shared between warps in sms for overlap mode, where each sm only has one warp group.
        // NOTE: indexed by *local* expert id, so it is bounded by num_local_experts
        // (= num_experts / num_ranks), not by the global expert count.
        __shared__ int shared_valid_signal_prefix_sum[kSmemMaxLocalExperts];
        __shared__ int shared_valid_signal_sum, shared_local_expert_idx, shared_put_finish_flag;

        EP_DEVICE_ASSERT(num_warp_groups == 1);
        EP_DEVICE_ASSERT(num_local_experts <= kSmemMaxLocalExperts);

        // Compute prefix sums of valid signal counts per local expert
        if (sub_warp_id == 0 and lane_id == 0) {
            shared_valid_signal_prefix_sum[0] = (packed_recv_count[0] == 0 ? 1 : ceil_div(packed_recv_count[0], block_m));
            shared_local_expert_idx = 0;
            #pragma unroll
            for (int i = 1; i < num_local_experts; i++) {
                shared_valid_signal_prefix_sum[i] = shared_valid_signal_prefix_sum[i-1] +
                                                    (packed_recv_count[i] == 0 ? 1 : ceil_div(packed_recv_count[i], block_m));
            }
            shared_valid_signal_sum = shared_valid_signal_prefix_sum[num_local_experts-1];
        }
        __syncthreads();

        // Issue IBGDA sends
        for (int valid_signal_idx = sm_id; valid_signal_idx < shared_valid_signal_sum; valid_signal_idx += num_sms) {
            // Find the owning shared_local_expert_idx by scanning the prefix-sum array
            if (sub_warp_id == 0 and lane_id == 0) {
                while (valid_signal_idx >= shared_valid_signal_prefix_sum[shared_local_expert_idx])
                    shared_local_expert_idx++;
            }
            __syncthreads();

            const auto global_expert_idx = rank * num_local_experts + shared_local_expert_idx;
            const auto layout = __ldg(layout_range + shared_local_expert_idx * num_ranks + responsible_expert_idx / num_local_experts);
            const auto local_x = static_cast<const int4*>(x) + shared_local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * hidden_bf16_int4;
            const auto local_src_info = src_info + shared_local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank;
            const auto rdma_send_x_vec = static_cast<uint8_t*>(rdma_send_x) + shared_local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * num_bytes_per_slot_align;
            const auto rdma_send_x_vec_src = static_cast<uint8_t*>(rdma_send_x) + shared_local_expert_idx * num_ranks * num_max_dispatch_tokens_per_rank * hidden_bf16_int4 * sizeof(int4);

            // Unpack layout
            int offset, num_tokens_to_send;
            unpack2(layout, num_tokens_to_send, offset);

            // Wait the corresponding comp_signal to reach the threshold
            int num_tokens_per_expert = packed_recv_count[shared_local_expert_idx];
            int num_signal_per_expert = ceil_div(num_ranks * num_max_dispatch_tokens_per_rank, block_m);
            int local_expert_signal_idx = (shared_local_expert_idx == 0) ? valid_signal_idx :
                                          valid_signal_idx - shared_valid_signal_prefix_sum[shared_local_expert_idx - 1];
            const int* gemm_comp_signal = comp_signal + num_signal_per_expert * shared_local_expert_idx + local_expert_signal_idx;
            if (sub_warp_id == 0 and lane_id == 0 and num_tokens_per_expert != 0) {
                while (ld_acquire_global(gemm_comp_signal) != threshold);
            }
            __syncthreads();

            // Issue IBGDA send
            const auto token_start_idx = local_expert_signal_idx * block_m;
            const auto token_end_idx = min((local_expert_signal_idx + 1) * block_m, num_tokens_per_expert);

            for (int token_idx = sub_warp_id + token_start_idx; token_idx < token_end_idx; token_idx += num_warps_per_group) {
                const auto x_int4 = local_x + token_idx * hidden_bf16_int4;
                const auto rdma_send_type_src_row = reinterpret_cast<int*>(reinterpret_cast<int4*>(rdma_send_x_vec_src) + token_idx * hidden_bf16_int4);
                const auto rdma_send_type_row = reinterpret_cast<int*>(rdma_send_x_vec + token_idx * num_bytes_per_slot_align);
                const auto rdma_send_x_vec_row = reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(rdma_send_type_row));
                const auto rdma_send_x_vec_row_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rdma_send_x_vec_row) + hidden_bytes);

                // Copy directly to local rank, or copy to buffer and issue RDMA
                const auto dst_rank = __shfl_sync(0xffffffff, static_cast<int>(__ldg(local_src_info + token_idx) >> 32), 0);
                const auto src_idx = __shfl_sync(0xffffffff, static_cast<int>(__ldg(local_src_info + token_idx) & 0xffffffff), 0);
                const auto buf_ptr = reinterpret_cast<int64_t>(rdma_send_x_vec_row);
                const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_x) + (global_expert_idx * num_max_dispatch_tokens_per_rank + src_idx) * num_bytes_per_slot_align;
                const auto dst_p2p_ptr = Backend::p2p_ptr(comm_handle, dst_ptr, rank, dst_rank);
                const auto* src_int4_ptr = zero_copy ? reinterpret_cast<const int4*>(rdma_send_type_src_row) : x_int4;
                if constexpr (kIcnOnly) {
                    const auto dst_int4_ptr = reinterpret_cast<int4*>(dst_p2p_ptr);
                    if (kUse8Bits) {
                        const auto dst_int4_ptr_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dst_int4_ptr) + hidden_bytes);
                        quant_process_fuse<kUseFP8, kUseINT8, kHidden, kQuantSize>(dst_rank != rank, src_int4_ptr, dst_int4_ptr, dst_int4_ptr_scales, round_scale);
                    } else {
                        if (dst_rank != rank) {
                            RemoteBulkCopy<int4, 4>(src_int4_ptr, const_cast<int4 *>(dst_int4_ptr), num_int4_per_slot, lane_id);
                        } else {
                            UNROLLED_WARP_COPY(8, lane_id, num_int4_per_slot, dst_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
                        }
                    }
                } else {
                    if (dst_p2p_ptr == 0) {
                        const auto buf_int4_ptr = reinterpret_cast<int4*>(buf_ptr);
                        const auto buf_int4_ptr_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(buf_int4_ptr) + hidden_bytes);
                        if (kUse8Bits) {
                            quant_process_fuse<kUseFP8, kUseINT8, kHidden, kQuantSize>(false, src_int4_ptr, buf_int4_ptr, buf_int4_ptr_scales, round_scale);
                        } else if (not zero_copy) {
                            UNROLLED_WARP_COPY(8, lane_id, hidden_bf16_int4, buf_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
                        }
                        { typename Backend::template Comm<false, 1, TeamKind::World> _c(comm_handle, shared_local_expert_idx, rank); _c.put_data_warp(reinterpret_cast<void*>(dst_ptr), reinterpret_cast<void*>(buf_ptr), num_bytes_per_slot_align, dst_rank, lane_id, token_idx, Backend::kLLCombinePutFlags); }
                    } else {
                        const auto dst_int4_ptr = reinterpret_cast<int4*>(dst_p2p_ptr);
                        if (kUse8Bits) {
                            const auto dst_int4_ptr_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dst_int4_ptr) + hidden_bytes);
                            quant_process_fuse<kUseFP8, kUseINT8, kHidden, kQuantSize>(dst_rank != rank, src_int4_ptr, dst_int4_ptr, dst_int4_ptr_scales, round_scale);
                        } else {
                            if (dst_rank != rank) {
                                RemoteBulkCopy<int4, 4>(src_int4_ptr, const_cast<int4 *>(dst_int4_ptr), num_int4_per_slot, lane_id);
                            } else {
                                UNROLLED_WARP_COPY(8, lane_id, num_int4_per_slot, dst_int4_ptr, src_int4_ptr, ld_nc_global, st_na_global);
                            }
                        }
                    }
                }
            }

            // Put the finishing flag
            asm volatile("ppu.bar.sync %0, %1;" :: "r"(warp_group_id + 1), "r"(num_warps_per_group * 32));

            // Put the finishing flag for overlap mode
            bool put_finish_flag = false;
            if (sub_warp_id == 0) {
                if (lane_id == 0) {
                    const auto finish_counter = (num_tokens_per_expert == 0 ? 1 : ceil_div(num_tokens_per_expert, block_m));
                    if ((atomicAdd(atomic_finish_counter_per_expert + shared_local_expert_idx, 1) + 1) == finish_counter)
                        put_finish_flag = true;
                    shared_put_finish_flag = put_finish_flag;
                }
            }
            __syncthreads();
            put_finish_flag = shared_put_finish_flag;

            if (lane_id == 0 and put_finish_flag) {
                for (int dst_rank = sub_warp_id; dst_rank < num_ranks; dst_rank += num_warps_per_group) {
                    while (ld_acquire_global(atomic_clean_flag) == 0);
                    auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_flag + global_expert_idx);
                    auto dst_p2p_ptr = Backend::p2p_ptr(comm_handle, dst_ptr, rank, dst_rank);
                    if constexpr (kIcnOnly) {
                        st_release_sys_global(reinterpret_cast<int64_t*>(dst_p2p_ptr), static_cast<int64_t>(1));
                    } else {
                        if (dst_p2p_ptr == 0) {
                            Backend::notify_set(comm_handle, reinterpret_cast<void*>(dst_ptr), 1,
                                                dst_rank, shared_local_expert_idx);
                        } else {
                            st_release_sys_global(reinterpret_cast<int64_t*>(dst_p2p_ptr), static_cast<int64_t>(1));
                        }
                    }
                    atomic_add_release_global(atomic_clean_flag, -1);
                }
                if (sub_warp_id == 0)
                    atomic_finish_counter_per_expert[shared_local_expert_idx] = 0;
            }
            __syncthreads();
        }
    }

    // Receiving phase
    LOW_LATENCY_COMBINE_RECV:
    if ((phases & LOW_LATENCY_RECV_PHASE) == 0)
        goto LOW_LATENCY_COMBINE_FINALIZE;

    // Static BF16 ICN waits per row inside combine_recv. Dynamic top-k
    // needs all groups ready before entering its existing reduction loop.
    if constexpr (kGrouped) {
        if constexpr (kNumTopk == 0) {
            wait_groups();
            __syncthreads();
        }
    } else if constexpr (kCombineTokenBalanced and (not kOverlap)) {
        // EIC drains receive CQEs on block 0 before the grid barrier.
        const bool recv_grid_sync = !kIcnOnly && Backend::use_ll_combine_recv_grid_sync(comm_handle);
        if (!recv_grid_sync || sm_id == 0) {
            const int tid = threadIdx.x;
            for (int eidx = tid; eidx < num_experts; eidx += num_threads) {
                auto start_time = clock64();
                bool notification_complete = false;
                if constexpr (Backend::kind == BackendKind::Sailshmem && !kIcnOnly) {
                    // Exactly one block drains the provider notification. EIC needs
                    // one receive CQE consumed per WRITE_IMM; MLX5 is a no-op here.
                    if (sm_id == 0) {
                        const auto src_rank = eidx / num_local_experts;
                        const auto src_local_expert = eidx % num_local_experts;
                        const auto src_p2p_ptr = Backend::p2p_ptr(
                                comm_handle, reinterpret_cast<uint64_t>(rdma_recv_flag + eidx),
                                rank, src_rank);
                        if (src_p2p_ptr == 0)
                            notification_complete = Backend::consume_notify(
                                    comm_handle, src_rank, src_local_expert,
                                    rdma_recv_flag + eidx);
                    }
                }
                if (!notification_complete)
                    while (ld_acquire_sys_global(rdma_recv_flag + eidx) == 0);
                auto wait_recv_cost = clock64() - start_time;
                // Record each expert's wait only once, even for per-block flag waits.
                if (sm_id == 0 and combine_wait_recv_cost_stats != nullptr)
                    atomicAdd(reinterpret_cast<unsigned long long*>(combine_wait_recv_cost_stats
                              + eidx / num_local_experts), wait_recv_cost);
            }
        }
        INSPECT(COMBINE_WAIT, false);
        if (recv_grid_sync)
            cg::this_grid().sync();
        else
            __syncthreads();
    } else {
        // Baseline / overlap launch (any config other than token-balanced non-overlap):
        // one responsible expert per warp-group; only lane 0 of each group's first
        // sub-warp polls its single flag, then a device-wide grid sync guarantees all
        // recv data is visible before the reduce phase.
        if (responsible_expert_idx < num_experts) {
            EP_DEVICE_ASSERT(num_warps_per_group > 0);
            if (sub_warp_id == 0 and lane_id == 0) {
                auto start_time = clock64();
                const auto src_rank = responsible_expert_idx / num_local_experts;
                const auto src_local_expert = responsible_expert_idx % num_local_experts;
                bool notification_complete = false;
                if constexpr (Backend::kind == BackendKind::Sailshmem && !kIcnOnly) {
                    const auto src_p2p_ptr = Backend::p2p_ptr(
                            comm_handle, reinterpret_cast<uint64_t>(rdma_recv_flag + responsible_expert_idx),
                            rank, src_rank);
                    if (src_p2p_ptr == 0)
                        notification_complete = Backend::consume_notify(
                                comm_handle, src_rank, src_local_expert,
                                rdma_recv_flag + responsible_expert_idx);
                }
                if (!notification_complete)
                    while (ld_acquire_sys_global(rdma_recv_flag + responsible_expert_idx) == 0);
                auto wait_recv_cost = clock64() - start_time;
                if (combine_wait_recv_cost_stats != nullptr)
                    atomicAdd(reinterpret_cast<unsigned long long*>(combine_wait_recv_cost_stats
                              + responsible_expert_idx / num_local_experts), wait_recv_cost);
            }
        }
        INSPECT(COMBINE_WAIT, false);
        cg::this_grid().sync();
    }
    INSPECT(COMBINE_SYNC, false);

    // Reduce tokens
    EP_DEVICE_ASSERT(kNumTopk <= kNumMaxTopK and hidden_bf16_int4 <= 1024);
    EP_STATIC_ASSERT(kHidden % (32 * kNumElemsPerInt4) == 0, "Invalid vectorization");

    // kNumTopk == 0 is the num_topk fallback sentinel: this instantiation takes
    // num_topk from the argument list instead of the template argument, so one
    // kernel serves every num_topk without a static specialization. `if
    // constexpr` keeps the static branch below untouched -- the fallback code is
    // not even instantiated for a static kNumTopk, so its codegen is unchanged.
    if constexpr (kNumTopk == 0) {
        EP_DEVICE_ASSERT(num_topk >= 1 and num_topk <= kNumMaxTopK);
        if (kUse8Bits) {
            quant_fuse_combine_recv_dynamic<kUseFP8, kUseINT8, kQuantSize>(combined_x, rdma_recv_x, topk_idx, topk_weights,
                num_combined_tokens, kHidden, num_max_dispatch_tokens_per_rank, sm_id, num_sms, thread_id,
                num_threads, num_bytes_per_slot_align, num_topk);
        } else {
            combine_recv_dynamic(combined_x, rdma_recv_x, topk_idx, topk_weights,
                num_combined_tokens, kHidden, num_max_dispatch_tokens_per_rank, recv_block, recv_blocks, recv_column,
                recv_stride, num_bytes_per_slot_align, num_topk);
        }
    } else if constexpr (kGrouped) {
        for (int token = recv_block; token < num_combined_tokens; token += recv_blocks) {
            int experts[kNumTopk];
            float weights[kNumTopk];
            load_combine_routes(token, topk_idx, topk_weights, experts, weights);

            // Use physical thread IDs even when two CTAs share the row.
            for (int i = thread_id; i < kNumTopk; i += num_threads) {
                const int e = static_cast<int>(__ldg(topk_idx + size_t(token) * kNumTopk + i));
                if (e < 0) continue;
                const int head = e - (e % num_local_experts) % group_width;
                while (!ld_acquire_sys_global(rdma_recv_flag + head)) {}
            }
            __syncthreads();
            reduce_combine_row(combined_x, rdma_recv_x, token, hidden_bf16_int4,
                               num_max_dispatch_tokens_per_rank, recv_column, recv_stride,
                               num_bytes_per_slot_align, experts, weights);
        }
        // Drain even unreferenced groups before the buffer can be reused.
        if (worker == num_sms - 1) wait_groups();
    } else if (kUse8Bits) {
        quant_fuse_combine_recv<kUseFP8, kUseINT8, kQuantSize, kNumTopk>(combined_x, rdma_recv_x, topk_idx, topk_weights,
            num_combined_tokens, kHidden, num_max_dispatch_tokens_per_rank, sm_id, num_sms, thread_id,
            num_threads, num_bytes_per_slot_align);
    } else {
        combine_recv<kNumTopk>(combined_x, rdma_recv_x, topk_idx, topk_weights,
            num_combined_tokens, kHidden, num_max_dispatch_tokens_per_rank, sm_id, num_sms, thread_id,
            num_threads, num_bytes_per_slot_align);
    }

    INSPECT(COMBINE_RECV, false);

    LOW_LATENCY_COMBINE_FINALIZE:
    if constexpr (kEnableProfiler) {
        if (phases & LOW_LATENCY_SEND_PHASE) {
            if (!kGrouped && dump && thread_id == 0)
                write_combine_send_token_count<kOverlap>(
                    dump, sm_id, num_sms, num_experts, num_local_experts,
                    num_ranks, num_warp_groups, block_m, layout_range, packed_recv_count);
        }
        if (phases & LOW_LATENCY_RECV_PHASE) {
            if (dump) {
                // Count a split row only once.
                write_combine_recv_token_count<kNumTopk>(dump, sm_id, recv_blocks, thread_id,
                    num_threads, recv_column == thread_id ? num_combined_tokens : 0,
                    num_topk, topk_idx, shared_num_tokens_received, recv_block);
            }
            start_time = 0ll;
            INSPECT(COMBINE_EXIT, false);
            if (dump and sm_id == 0 and thread_id == 0) {
                profiler_info[0] += profiler_info[1];
                profiler_info[2] += 1;
            }
        }
    }
}
}

} // namespace internode_ll

} // namespace deep_ep::legacy
