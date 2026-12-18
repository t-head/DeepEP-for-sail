#pragma once

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/common/layout.cuh>

#include <deep_ep/impls/combine_utils.cuh>


namespace deep_ep::elastic {

// The JIT launch copies exactly this many bytes out of the handle's host
// prefix table. The SM specialization only needs a dummy argument.
template <int kSize>
struct CombineOffsets {
    int rows[kSize];
};

template <bool kUseExpandedLayout, bool kAllowMultipleReduction, bool kHasTopkWeights, bool kUseCompactLayout,
          int kNumSMs, int kNumWarps,
          // TODO: merge these two variables into one (ensure the whole file does not contain "scaleup")
          int kNumScaleoutRanks, int kNumScaleupRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * sizeof(ppu_bfloat16),
          int kNumRanks = kNumScaleoutRanks == 1 ? kNumScaleupRanks : kNumScaleoutRanks,
          bool kUseRankLayout = use_rank_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>(),
          int kNumTokensInLayout = get_num_tokens_in_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>()>
__global__ void __launch_bounds__(kNumThreads, 1)
combine_reduce_epilogue_impl(ppu_bfloat16* combined_x,
                             float* combined_topk_weights,
                             topk_idx_t* combined_topk_idx,
                             void* recv_buffer,
                             void* bias_0, void* bias_1,
                             const int num_combined_tokens,
                             const int scaleout_rank_idx, const int scaleup_rank_idx,
                             const int* dst_buffer_slot_idx,
                             const CombineOffsets<kUseCompactLayout ? kNumScaleupRanks + 1 : 1> ce_recv_offsets) {
    constexpr int kNumExpertsPerScaleout = kNumExperts / kNumScaleoutRanks;
    constexpr int kNumExpertsPerRank = kNumExperts / (kNumScaleupRanks * kNumScaleoutRanks);
    EP_STATIC_ASSERT(kNumExperts % (kNumScaleupRanks * kNumScaleoutRanks) == 0, "Invalid number of experts or ranks");
    EP_STATIC_ASSERT(not kUseCompactLayout or (kNumScaleoutRanks == 1 and not kUseExpandedLayout),
                     "Compact CE returns require non-expanded inputs within one scale-up domain");
    EP_STATIC_ASSERT(not kUseCompactLayout or kNumHiddenBytes % ptx::kNumBulkAlignBytes == 0,
                     "Compact rows must have no token padding");
    EP_STATIC_ASSERT(not kUseCompactLayout or static_cast<int64_t>(kNumScaleupRanks) * kNumMaxTokensPerRank <= 0x7fffffff,
                     "Compact return indices must fit in int32");
    constexpr int kNumCompactRankSlots = kNumRanks < kNumTopk ? kNumRanks : kNumTopk;
    constexpr int64_t kMaxCompactRows = static_cast<int64_t>(kNumCompactRankSlots) * kNumMaxTokensPerRank;
    if constexpr (kUseCompactLayout) {
        EP_DEVICE_ASSERT(num_combined_tokens == 0 or dst_buffer_slot_idx != nullptr);
    }

    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();
    const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;   // NOTES: Here we prioritize distributing tasks to different SMs to ensure that the last wave is evenly concentrated on each SM.

    // Load buffers from scale-out or scale-up ranks
    extern __shared__ __align__(ptx::kNumVectorAlignBytes) int8_t smem[];
    const auto comm_token_layout = layout::TokenLayout::for_combine(
        kNumHiddenBytes, kNumTopk, not kUseCompactLayout and not kUseExpandedLayout and kHasTopkWeights);
    const auto comm_buffer = layout::BufferLayout<false>(
        comm_token_layout, kUseCompactLayout ? kNumCompactRankSlots : kNumTokensInLayout, kNumMaxTokensPerRank, recv_buffer);

    // Store buffers
    const auto output_token_layout = layout::TokenLayout(kNumHiddenBytes, 0, 0, false);
    const auto output_buffer = layout::BufferLayout<false>(output_token_layout, 1, num_combined_tokens, combined_x);
    const auto smem_buffer = layout::BufferLayout<false>(output_token_layout, kNumWarps, 1, smem)
        .get_rank_buffer(warp_idx).get_token_buffer(0);

    // Bias layout
    const auto bias_0_buffer = layout::BufferLayout<false>(output_token_layout, 1, num_combined_tokens, bias_0);
    const auto bias_1_buffer = layout::BufferLayout<false>(output_token_layout, 1, num_combined_tokens, bias_1);

    // Read from buffers and do reduction
    for (int token_idx = global_warp_idx; token_idx < num_combined_tokens; token_idx += kNumWarps * kNumSMs) {
        // Preprocess all indices
        int stored_dst_rank_idx = -1, stored_dst_expert_idx = -1;
        EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
        if (lane_idx < kNumTopk) {
            stored_dst_expert_idx = static_cast<int>(combined_topk_idx[token_idx * kNumTopk + lane_idx]);
            stored_dst_rank_idx = stored_dst_expert_idx >= 0 ?
                stored_dst_expert_idx / (kNumScaleoutRanks == 1 ? kNumExpertsPerRank : kNumExpertsPerScaleout) : -1;
        }
        __syncwarp();

        // Sort valid top-k indices to front
        const auto [should_deduplicate, deduplicate_key] = [&]() -> std::pair<bool, int> {
            if constexpr (kUseExpandedLayout and not kAllowMultipleReduction) {
                // Activations are never reduced before
                return {false, 0};
            } else if constexpr (kNumScaleoutRanks != 1 and not kUseExpandedLayout and not kAllowMultipleReduction) {
                // Hybrid mode without expanded layout and multiple reduction. Should deduplicate on a per-rank basis
                return {true, stored_dst_expert_idx >= 0 ? stored_dst_expert_idx / kNumExpertsPerRank : -1};
            } else {
                // Should deduplicate on a per-rank (for non-hybrid mode) or a per-scale-rank (for hybrid mode) basis
                return {true, stored_dst_rank_idx};
            }
        }();
        auto reduce_valid_mask = should_deduplicate ?
            ptx::gather(ptx::deduplicate(deduplicate_key, lane_idx) and stored_dst_rank_idx >= 0) :
            ptx::gather(stored_dst_rank_idx >= 0);
        int stored_compact_slot = -1;
        if constexpr (kUseCompactLayout) {
            // Dispatch records a slot only at the highest top-k lane for each rank.
            // Keep the original representative mask and its ascending-lane reduction order.
            if ((reduce_valid_mask & (1u << lane_idx)) != 0) {
                const auto encoded_slot = __ldg(dst_buffer_slot_idx + static_cast<int64_t>(token_idx) * kNumTopk + lane_idx);
                const auto compact_slot = encoded_slot - scaleup_rank_idx * kNumMaxTokensPerRank;
                EP_DEVICE_ASSERT(stored_dst_rank_idx < kNumRanks);
                EP_DEVICE_ASSERT(compact_slot >= 0 and compact_slot < kNumMaxTokensPerRank);
                const auto peer_begin = ce_recv_offsets.rows[stored_dst_rank_idx];
                const auto peer_end = ce_recv_offsets.rows[stored_dst_rank_idx + 1];
                EP_DEVICE_ASSERT(peer_begin >= 0 and peer_end >= peer_begin and peer_end <= kMaxCompactRows);
                EP_DEVICE_ASSERT(compact_slot < peer_end - peer_begin);
                stored_compact_slot = peer_begin + compact_slot;
            }
            __syncwarp();
        }
        // Preserve the original template length and arithmetic branches even though
        // compact receive storage has variable-length segments in rank order.
        int topk_slot_idx[kNumTokensInLayout];
        compute_topk_slots(
            topk_slot_idx, reduce_valid_mask,
            [=](const int& idx) {
                if constexpr (kUseCompactLayout)
                    return ptx::exchange(stored_compact_slot, idx >= 0 ? idx : 0);
                else
                    return kUseRankLayout ? ptx::exchange(stored_dst_rank_idx, idx) : idx;
            }
        );

        // Iterate over per-hidden-chunk stage
        using combine_vec_t = typename CombineVecTraits<kHidden * sizeof(ppu_bfloat16)>::vec_t;
        constexpr int kHiddenVec = kHidden * sizeof(ppu_bfloat16) / sizeof(combine_vec_t);
        constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
        const auto get_src_base = [=](const int& slot_idx) {
            if constexpr (kUseCompactLayout) {
                // Reduction helpers may request a pointer for an invalid slot before
                // predicating the load; use a safe address without reading metadata.
                return static_cast<combine_vec_t*>(
                    comm_buffer.get_token_buffer(slot_idx >= 0 ? slot_idx : 0, true).get_base_ptr());
            } else {
                return static_cast<combine_vec_t*>(
                    comm_buffer.get_rank_buffer(slot_idx).get_token_buffer(token_idx).get_base_ptr());
            }
        };

        constexpr bool kCanBulkReduce =
            // Bulk instructions need a 512-byte aligned destination; the token stride is
            // `kNumHiddenBytes` and `combined_x` comes from the caching allocator, which is
            // 512-byte aligned. `dispatch_copy_epilogue` already bulk-stores into a torch
            // tensor the same way.
            (kNumTokensInLayout >= 2) and (kNumHiddenBytes % ptx::kNumBulkAlignBytes == 0);

        bool reduced_in_registers = false;
        if constexpr (kCanBulkReduce) {
            if (bias_0 == nullptr and bias_1 == nullptr) {
                combine_reduce_bulk<kHiddenVec, kUnrollFactor, kNumTokensInLayout,
                                    /* kStoreRemote = */ false, kNumTokensInLayout,
                                    combine_vec_t, decltype(get_src_base), (kNumScaleoutRanks == 1)>(
                    topk_slot_idx,
                    static_cast<combine_vec_t*>(output_buffer.get_token_buffer(token_idx).get_base_ptr()),
                    get_src_base);
                reduced_in_registers = true;
            }
        }

        if (not reduced_in_registers) {
            combine_reduce<kHiddenVec, kUnrollFactor, kNumTokensInLayout>(
                lane_idx, topk_slot_idx, static_cast<combine_vec_t*>(smem_buffer.get_base_ptr()),
                get_src_base,
                /* Wait buffer release */ [=]() {
                    ptx::tma_store_wait();
                    __syncwarp();
                },
                /* Bias 0 */ bias_0 == nullptr ?
                    nullptr : static_cast<combine_vec_t*>(bias_0_buffer.get_token_buffer(token_idx).get_base_ptr()),
                /* Bias 1 */ bias_1 == nullptr ?
                    nullptr : static_cast<combine_vec_t*>(bias_1_buffer.get_token_buffer(token_idx).get_base_ptr())
            );
            ptx::tma_store_fence();
            __syncwarp();

            // Copy reduced data from shared memory to output
            ptx::store_smem_warp(output_buffer.get_token_buffer(token_idx).get_base_ptr(),
                              smem_buffer.get_base_ptr(), kNumHiddenBytes);
        }
        __syncwarp();

        // Write top-k weights
        if (combined_topk_weights != nullptr) {
            const auto master_lane_idx = ptx::get_master_lane_idx(ptx::match(stored_dst_rank_idx));
            int weight_slot = -1;
            if constexpr (kUseCompactLayout)
                weight_slot = ptx::exchange(stored_compact_slot, master_lane_idx);
            if (lane_idx < kNumTopk) {
                float value = 0;
                if (stored_dst_rank_idx >= 0) {
                    const float* dst_ptr;
                    if constexpr (kUseCompactLayout) {
                        const auto* weights = reinterpret_cast<const float*>(
                            static_cast<const uint8_t*>(recv_buffer) +
                            kMaxCompactRows * kNumHiddenBytes);
                        dst_ptr = weights + static_cast<int64_t>(weight_slot) * kNumTopk + lane_idx;
                    } else {
                        dst_ptr = comm_buffer
                            .get_rank_buffer(kUseRankLayout ? stored_dst_rank_idx : master_lane_idx)
                            .get_token_buffer(token_idx).get_topk_weights_ptr() + lane_idx;
                    }
                    value = *dst_ptr;
                }
                combined_topk_weights[token_idx * kNumTopk + lane_idx] = value;
            }
            __syncwarp();
        }
    }
}

}  // deep_ep::elastic
