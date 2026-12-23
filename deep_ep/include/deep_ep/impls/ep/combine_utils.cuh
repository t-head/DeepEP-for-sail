#pragma once

#include <stdexcept>


namespace deep_ep::ep {

template <bool kAllowMultipleReduction, int kNumRanks, int kNumTopk>
constexpr bool use_rank_layout() {
    if constexpr (not kAllowMultipleReduction)
        return false;
    return kNumRanks <= kNumTopk;
}

template <bool kAllowMultipleReduction, int kNumRanks, int kNumTopk>
constexpr int get_num_tokens_in_layout() {
    return use_rank_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>() ? kNumRanks : kNumTopk;
}

template <int kLength, int kMaxUnrollFactor, int kWarpSize = 32>
constexpr int get_max_unroll_factor() {
    // Small hidden sizes or partial-warp vector counts use the predicated tail path;
    // full blocks keep the original unroll factor.
    if constexpr (kLength > 0 and kLength % kWarpSize != 0)
        return 1;
    for (int i = kMaxUnrollFactor; i >= 1; -- i)
        if (kLength % (kWarpSize * i) == 0)
            return i;
    throw std::logic_error("Invalid length, cannot find unrolling factor");
}

// Vector type for combine loads/stores
template <int kHiddenBytes>
struct CombineVecTraits {
    using vec_t = int4;
};

template <int kNumValidTopk, typename fetch_func_t>
__device__ __forceinline__
void compute_topk_slots(int (&topk_slot_idx)[kNumValidTopk], uint32_t mask,
                        const fetch_func_t& fetch_func) {
    #pragma unroll
    for (int k = 0; k < kNumValidTopk; ++ k) {
        const int lowest_idx = __ffs(mask) - 1;
        // Here we perform the exchange unconditionally to avoid `BRA.DIV`
        const auto fetched = fetch_func(lowest_idx);
        mask &= mask - 1;
        topk_slot_idx[k] = lowest_idx >= 0 ? fetched : -1;
    }
}

// Below one bulk block, reads and writes use plain lane-linear vector
// access. All lanes execute the wait to avoid __syncwarp divergence with few active
// lanes; large hidden sizes do not take this branch.
template <int kHiddenVec, int kNumValidTopk, typename vec_t,
          typename get_src_buffer_ptr_func_t, typename wait_buffer_func_t>
__device__ __forceinline__ void combine_reduce_tail(
    const int& lane_idx, int (&topk_slot_idx)[kNumValidTopk], vec_t* dst_buffer_ptr,
    const get_src_buffer_ptr_func_t& get_src_buffer_ptr_func, const wait_buffer_func_t& wait_buffer_func,
    vec_t* bias_0 = nullptr, vec_t* bias_1 = nullptr) {
    constexpr int kNumPairs = sizeof(vec_t) / sizeof(ppu_bfloat162);
    EP_STATIC_ASSERT(kHiddenVec > 0 and kNumValidTopk > 0, "Invalid tail reduction");
    bool has_third_slot = false;
    if constexpr (kNumValidTopk > 2)
        has_third_slot = topk_slot_idx[2] >= 0;
    const bool hadd_bypass = bias_0 == nullptr and bias_1 == nullptr and not has_third_slot;
    for (int base = 0; base < kHiddenVec; base += 32) {
        const int index = base + lane_idx;
        vec_t result = {};
        if (index < kHiddenVec) {
            if (hadd_bypass) {
                vec_t first = {}, second = {};
                if (topk_slot_idx[0] >= 0)
                    first = ptx::ldg(get_src_buffer_ptr_func(topk_slot_idx[0]) + index);
                if constexpr (kNumValidTopk > 1) {
                    if (topk_slot_idx[1] >= 0)
                        second = ptx::ldg(get_src_buffer_ptr_func(topk_slot_idx[1]) + index);
                }
                auto* a = reinterpret_cast<ppu_bfloat162*>(&first);
                const auto* b = reinterpret_cast<const ppu_bfloat162*>(&second);
                #pragma unroll
                for (int pair = 0; pair < kNumPairs; ++pair)
                    a[pair] += b[pair];
                result = first;
            } else {
                float2 reduced[kNumPairs] = {};
                const auto accumulate_value = [&](const vec_t& value) {
                    const auto* pairs = reinterpret_cast<const ppu_bfloat162*>(&value);
                    #pragma unroll
                    for (int pair = 0; pair < kNumPairs; ++pair)
                        ptx::accumulate(reduced[pair], pairs[pair]);
                };
                if (bias_0 != nullptr)
                    accumulate_value(ptx::ldg(bias_0 + index));
                if (bias_1 != nullptr)
                    accumulate_value(ptx::ldg(bias_1 + index));
                #pragma unroll
                for (int slot = 0; slot < kNumValidTopk; ++slot) {
                    if (topk_slot_idx[slot] >= 0)
                        accumulate_value(ptx::ldg(get_src_buffer_ptr_func(topk_slot_idx[slot]) + index));
                }
                auto* pairs = reinterpret_cast<ppu_bfloat162*>(&result);
                #pragma unroll
                for (int pair = 0; pair < kNumPairs; ++pair)
#if defined(DEEPEP_USE_SDK_2V3)
                    pairs[pair] = __hg_float22bfloat162_rn(reduced[pair]);
#else
                    pairs[pair] = __float22bfloat162_rn(reduced[pair]);
#endif
            }
        }
        if (base == 0)
            wait_buffer_func();
        if (index < kHiddenVec)
            dst_buffer_ptr[index] = result;
    }
}

template <int kHiddenVec, int kUnrollFactor, int kNumExpectedTopk, int kNumValidTopk,
          typename vec_t, typename get_src_buffer_ptr_func_t, typename wait_buffer_func_t>
__device__ __forceinline__
void combine_reduce(const int& lane_idx, int (&topk_slot_idx)[kNumValidTopk],
                    vec_t* dst_buffer_ptr,
                    const get_src_buffer_ptr_func_t& get_src_buffer_ptr_func,
                    const wait_buffer_func_t& wait_buffer_func,
                    vec_t* bias_0 = nullptr, vec_t* bias_1 = nullptr) {
    if constexpr (kHiddenVec % (kUnrollFactor * 32) != 0) {
        combine_reduce_tail<kHiddenVec>(lane_idx, topk_slot_idx, dst_buffer_ptr,
                                        get_src_buffer_ptr_func, wait_buffer_func, bias_0, bias_1);
    } else {
    constexpr int kNumElemsPerVec = sizeof(vec_t) / sizeof(ppu_bfloat16);
    EP_STATIC_ASSERT(kNumElemsPerVec % 2 == 0, "Invalid number of elements");
    EP_STATIC_ASSERT(kHiddenVec % (kUnrollFactor * 32) == 0, "Invalid unrolling");

    // We use BF16 add as much as possible, as casting is slow
    const bool enable_hadd_bypass =
        (bias_0 == nullptr and bias_1 == nullptr) and
        (kNumValidTopk <= 2 or topk_slot_idx[2] < 0);
    EP_STATIC_ASSERT(kNumValidTopk > 0, "Invalid top-k");

    if (enable_hadd_bypass) {
        #pragma unroll 1
        for (int i = 0; i < kHiddenVec / (kUnrollFactor * 32); ++ i) {
            // Read values 0
            const auto slot_0 = topk_slot_idx[0];
            const auto src_base_ptr_0 = get_src_buffer_ptr_func(slot_0);
            vec_t values_0[kUnrollFactor] = {};
            #pragma unroll
            for (int j = 0; j < kUnrollFactor; ++ j) {
                values_0[j] = ptx::ldg_with_gez_pred(
                    src_base_ptr_0 + (i * (kUnrollFactor * 32) + j * 32 + lane_idx), slot_0);
            }

            // Read values 1
            vec_t values_1[kUnrollFactor] = {};
            const auto slot_1 = kNumValidTopk == 1 ? -1 : topk_slot_idx[1];
            const auto src_base_ptr_1 = get_src_buffer_ptr_func(slot_1);
            #pragma unroll
            for (int j = 0; j < kUnrollFactor; ++ j) {
                values_1[j] = ptx::ldg_with_gez_pred(
                    src_base_ptr_1 + (i * (kUnrollFactor * 32) + j * 32 + lane_idx), slot_1);
            }

            // Wait buffer releases for the first write
            if (i == 0)
                wait_buffer_func();

            // Reduce into shared memory
            const auto bf162_view_0 = reinterpret_cast<ppu_bfloat162*>(values_0);
            const auto bf162_view_1 = reinterpret_cast<ppu_bfloat162*>(values_1);
            #pragma unroll
            for (int j = 0; j < kUnrollFactor; ++ j) {
                #pragma unroll
                for (int l = 0; l < kNumElemsPerVec / 2; ++ l)
                    bf162_view_0[j * (kNumElemsPerVec / 2) + l] += bf162_view_1[j * (kNumElemsPerVec / 2) + l];
                dst_buffer_ptr[i * (kUnrollFactor * 32) + j * 32 + lane_idx] = values_0[j];
            }
        }
    } else {
        #pragma unroll 1
        for (int i = 0; i < kHiddenVec / (kUnrollFactor * 32); ++ i) {
            // Add bias
            float2 reduced[kUnrollFactor * kNumElemsPerVec / 2] = {};
            const auto add_bias = [&](const vec_t* base_ptr) {
                // Read
                vec_t values[kUnrollFactor];
                #pragma unroll
                for (int j = 0; j < kUnrollFactor; ++ j)
                    values[j] = ptx::ldg(base_ptr + i * (kUnrollFactor * 32) + j * 32 + lane_idx);

                // Reduce
                const auto bf162_view = reinterpret_cast<ppu_bfloat162*>(values);
                #pragma unroll
                for (int j = 0; j < kUnrollFactor * kNumElemsPerVec / 2; ++ j)
                    ptx::accumulate(reduced[j], bf162_view[j]);
            };
            bias_0 != nullptr ? add_bias(bias_0) : void();
            bias_1 != nullptr ? add_bias(bias_1) : void();

            #pragma unroll
            for (int k = 0; k < kNumValidTopk; ++ k) {
                // We have a limitation on `k` to reduce the branch instruction count
                if (k >= kNumExpectedTopk and topk_slot_idx[k] < 0)
                    break;

                // Read values
                const auto src_base_ptr = get_src_buffer_ptr_func(topk_slot_idx[k]);
                vec_t values[kUnrollFactor] = {};
                #pragma unroll
                for (int j = 0; j < kUnrollFactor; ++ j) {
                    values[j] = ptx::ldg_with_gez_pred(
                        src_base_ptr + (i * (kUnrollFactor * 32) + j * 32 + lane_idx), topk_slot_idx[k]);
                }

                // Reduce
                const auto bf162_view = reinterpret_cast<ppu_bfloat162*>(values);
                #pragma unroll
                for (int j = 0; j < kUnrollFactor * kNumElemsPerVec / 2; ++ j)
                    ptx::accumulate(reduced[j], bf162_view[j]);
            }

            // Wait buffer releases for the first write
            if (i == 0)
                wait_buffer_func();

            // Cast into shared memory
            #pragma unroll
            for (int j = 0; j < kUnrollFactor; ++ j) {
                vec_t casted_value;
                auto bf162_view = reinterpret_cast<ppu_bfloat162*>(&casted_value);
                #pragma unroll
                for (int l = 0; l < kNumElemsPerVec / 2; ++ l)
#if defined(DEEPEP_USE_SDK_2V3)
                    bf162_view[l] = __hg_float22bfloat162_rn(reduced[j * (kNumElemsPerVec / 2) + l]);
#else
                    bf162_view[l] = __float22bfloat162_rn(reduced[j * (kNumElemsPerVec / 2) + l]);
#endif
                dst_buffer_ptr[i * (kUnrollFactor * 32) + j * 32 + lane_idx] = casted_value;
            }
        }
    }
    }
}

// Bulk (PPU) counterpart of `combine_reduce`: every source is read and the reduced result is
// written with 512-byte bulk warp instructions, so the reduction result goes straight into the
// destination (a peer's buffer over ICNLink, or local memory) without a shared memory round-trip.
// NOTES: the lane -> byte mapping inside a 512-byte block is opaque for bulk instructions, but it
// is the very same mapping for loads and stores. An elementwise reduction over blocks taken at
// identical offsets is therefore correct whatever that mapping is — which is also exactly why the
// sources must NOT be read with plain `ldg` (lane-linear) while the result is stored in bulk.
// NOTES: this is deliberately kept separate from `combine_reduce` rather than folded in behind a
// template flag: the shared-memory variant addresses vectors per lane, and merging the two
// would put the addressing mode of every load and store behind a compile-time switch in code
// that is instantiated by four other kernels.
// NOTES: `kStoreRemote` is a template parameter so the destination kind never becomes a runtime
// branch around a store, which breaks back-to-back bulk store issuing on PPU.
template <int kHiddenVec, int kUnrollFactor, int kNumExpectedTopk, bool kStoreRemote,
          int kNumValidTopk, typename vec_t, typename get_src_buffer_ptr_func_t, bool kPrefetchNext = false>
__device__ __forceinline__
void combine_reduce_bulk(int (&topk_slot_idx)[kNumValidTopk], vec_t* dst_buffer_ptr,
                         const get_src_buffer_ptr_func_t& get_src_buffer_ptr_func) {
    if constexpr (kHiddenVec % (kUnrollFactor * 32) != 0) {
        combine_reduce_tail<kHiddenVec>(ptx::get_lane_idx(), topk_slot_idx, dst_buffer_ptr,
                                        get_src_buffer_ptr_func, []() {});
    } else {
    constexpr int kNumElemsPerVec = sizeof(vec_t) / sizeof(ppu_bfloat16);
    constexpr int kNumVecsPerBlock = ptx::kNumBulkAlignBytes / static_cast<int>(sizeof(vec_t));
    EP_STATIC_ASSERT(kNumVecsPerBlock == 32, "Bulk instructions need 16-byte lanes");
    EP_STATIC_ASSERT(kNumElemsPerVec % 2 == 0, "Invalid number of elements");
    EP_STATIC_ASSERT(kHiddenVec % (kUnrollFactor * 32) == 0, "Invalid unrolling");
    EP_STATIC_ASSERT(kNumValidTopk > 0, "Invalid top-k");

    const auto bulk_load = [](const vec_t* ptr) {
        vec_t value;
        ptx::bulk_load_cg(reinterpret_cast<uint4&>(value), ptr);
        return value;
    };
    const auto bulk_store = [](vec_t* ptr, vec_t& value) {
        if constexpr (kStoreRemote)
            ptx::bulk_store_remote_cg(ptr, reinterpret_cast<uint4&>(value));
        else
            ptx::bulk_store_local_cg(ptr, reinterpret_cast<uint4&>(value));
    };

    // We use BF16 add as much as possible, as casting is slow
    // A single-slot layout uses the general reduction path below.
    const bool enable_hadd_bypass =
        kNumValidTopk > 1 and topk_slot_idx[1] >= 0 and
        (kNumValidTopk <= 2 or topk_slot_idx[2] < 0);

    if (enable_hadd_bypass) {
        const auto src_base_ptr_0 = get_src_buffer_ptr_func(topk_slot_idx[0]);
        const auto src_base_ptr_1 = get_src_buffer_ptr_func(topk_slot_idx[1]);
        #pragma unroll 1
        for (int i = 0; i < kHiddenVec / (kUnrollFactor * 32); ++ i) {
            const int base = i * (kUnrollFactor * 32);

            // Read both sources, then reduce and store from the same registers
            vec_t values_0[kUnrollFactor], values_1[kUnrollFactor];
            #pragma unroll
            for (int j = 0; j < kUnrollFactor; ++ j)
                values_0[j] = bulk_load(src_base_ptr_0 + base + j * 32);
            #pragma unroll
            for (int j = 0; j < kUnrollFactor; ++ j)
                values_1[j] = bulk_load(src_base_ptr_1 + base + j * 32);

            const auto bf162_view_0 = reinterpret_cast<ppu_bfloat162*>(values_0);
            const auto bf162_view_1 = reinterpret_cast<ppu_bfloat162*>(values_1);
            #pragma unroll
            for (int j = 0; j < kUnrollFactor; ++ j) {
                #pragma unroll
                for (int l = 0; l < kNumElemsPerVec / 2; ++ l)
                    bf162_view_0[j * (kNumElemsPerVec / 2) + l] += bf162_view_1[j * (kNumElemsPerVec / 2) + l];
                bulk_store(dst_buffer_ptr + base + j * 32, values_0[j]);
            }
        }
    } else {
        #pragma unroll 1
        for (int i = 0; i < kHiddenVec / (kUnrollFactor * 32); ++ i) {
            const int base = i * (kUnrollFactor * 32);
            float2 reduced[kUnrollFactor * kNumElemsPerVec / 2] = {};

            if constexpr (kPrefetchNext) {
                vec_t values[kUnrollFactor] = {};
                if (topk_slot_idx[0] >= 0) {
                    const auto src_base_ptr = get_src_buffer_ptr_func(topk_slot_idx[0]);
                    #pragma unroll
                    for (int j = 0; j < kUnrollFactor; ++ j)
                        values[j] = bulk_load(src_base_ptr + base + j * 32);
                }

                // Prefetch only the next source, then consume the current source
                // in the original FP32 order. Invalid sources still add zeros.
                #pragma unroll
                for (int k = 0; k < kNumValidTopk; ++ k) {
                    if (k >= kNumExpectedTopk and topk_slot_idx[k] < 0)
                        break;

                    vec_t next_values[kUnrollFactor] = {};
                    if (k + 1 < kNumValidTopk and topk_slot_idx[k + 1] >= 0) {
                        const auto src_base_ptr = get_src_buffer_ptr_func(topk_slot_idx[k + 1]);
                        #pragma unroll
                        for (int j = 0; j < kUnrollFactor; ++ j)
                            next_values[j] = bulk_load(src_base_ptr + base + j * 32);
                    }

                    const auto bf162_view = reinterpret_cast<ppu_bfloat162*>(values);
                    #pragma unroll
                    for (int j = 0; j < kUnrollFactor * kNumElemsPerVec / 2; ++ j)
                        ptx::accumulate(reduced[j], bf162_view[j]);

                    #pragma unroll
                    for (int j = 0; j < kUnrollFactor; ++ j)
                        values[j] = next_values[j];
                }
            } else {
                #pragma unroll
                for (int k = 0; k < kNumValidTopk; ++ k) {
                    // We have a limitation on `k` to reduce the branch instruction count
                    if (k >= kNumExpectedTopk and topk_slot_idx[k] < 0)
                        break;

                    // Read values
                    // NOTES: bulk loads cannot be predicated, so invalid slots contribute zeros
                    const auto src_base_ptr = get_src_buffer_ptr_func(topk_slot_idx[k]);
                    vec_t values[kUnrollFactor] = {};
                    if (topk_slot_idx[k] >= 0) {
                        #pragma unroll
                        for (int j = 0; j < kUnrollFactor; ++ j)
                            values[j] = bulk_load(src_base_ptr + base + j * 32);
                    }

                    // Reduce
                    const auto bf162_view = reinterpret_cast<ppu_bfloat162*>(values);
                    #pragma unroll
                    for (int j = 0; j < kUnrollFactor * kNumElemsPerVec / 2; ++ j)
                        ptx::accumulate(reduced[j], bf162_view[j]);
                }
            }

            // Cast into the destination
            #pragma unroll
            for (int j = 0; j < kUnrollFactor; ++ j) {
                vec_t casted_value;
                auto bf162_view = reinterpret_cast<ppu_bfloat162*>(&casted_value);
                #pragma unroll
                for (int l = 0; l < kNumElemsPerVec / 2; ++ l)
#if defined(DEEPEP_USE_SDK_2V3)
                    bf162_view[l] = __hg_float22bfloat162_rn(reduced[j * (kNumElemsPerVec / 2) + l]);
#else
                    bf162_view[l] = __float22bfloat162_rn(reduced[j * (kNumElemsPerVec / 2) + l]);
#endif
                bulk_store(dst_buffer_ptr + base + j * 32, casted_value);
            }
        }
    }
    }
}

}  // namespace deep_ep::ep
