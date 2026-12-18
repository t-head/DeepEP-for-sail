#pragma once

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/layout/ep/token.cuh>
#include <deep_ep/layout/ep/workspace.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>


namespace deep_ep::ep {

template <bool kDoExpand, bool kCachedMode, bool kDoZeroPadding,
          // NOTES: this channel concept only applies for scale-out ranks
          int kNumSMs, int kNumChannels, int kNumWarps,
          int kNumScaleoutRanks, int kNumScaleupRanks,
          int kNumHiddenBytes, int kNumSFPacks,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk, int kExpertAlignment,
          int kNumRanks = kNumScaleoutRanks * kNumScaleupRanks,
          int kNumThreads = kNumWarps * 32,
          int kNumMaxTokensPerChannel = math::constexpr_ceil_div(kNumMaxTokensPerRank, kNumChannels),
          bool kDoCreateLinkedList = (kNumScaleoutRanks > 1 and not kCachedMode)>
__global__ void __launch_bounds__(kNumThreads, 1)
dispatch_copy_epilogue_impl(void* buffer, void* workspace,
                            int* psum_num_recv_tokens_per_scaleup_rank,
                            int* psum_num_recv_tokens_per_expert,
                            void* recv_x, sf_pack_t* recv_sf,
                            topk_idx_t* recv_topk_idx, float* recv_topk_weights,
                            int* recv_src_metadata,
                            int* channel_linked_list,
                            int* num_unaligned_recv_tokens_per_expert,
                            int num_recv_tokens,
                            const int recv_sf_token_stride, const int recv_sf_hidden_stride,
                            const int scaleout_rank_idx, const int scaleup_rank_idx) {
    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x), thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx(), lane_idx = ptx::get_lane_idx();
    const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;

    // For top-k index transformations
    constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
    const auto rank_idx = scaleout_rank_idx * kNumScaleupRanks + scaleup_rank_idx;
    const auto expert_start_idx = kNumExpertsPerRank * rank_idx, expert_end_idx = kNumExpertsPerRank * (rank_idx + 1);

    // Buffer layouts
    const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
    const auto scaleup_buffer = layout::BufferLayout<false>(token_layout, kNumScaleupRanks,
        static_cast<int64_t>(kNumScaleoutRanks) * kNumMaxTokensPerRank, buffer);

    // For no CPU sync case, the number of received tokens should be read from the GPU tensor
    if (num_recv_tokens == kNumMaxTokensPerRank * kNumRanks)
        num_recv_tokens = psum_num_recv_tokens_per_scaleup_rank[kNumScaleupRanks - 1];

    // Current rank indices should be maintained
    int current_rank_idx = -1, stored_psum_num_recv_tokens;
    int current_rank_start = 0, current_rank_end = 0;
    #pragma unroll
    for (int i = global_warp_idx; i < num_recv_tokens; i += kNumWarps * kNumSMs) {
        // Calculate token index in the buffer
        while (i >= current_rank_end) {
            current_rank_idx += 1;
            EP_DEVICE_ASSERT(current_rank_idx < kNumScaleupRanks);
            const auto stored_lane_idx = current_rank_idx % 32;
            if (stored_lane_idx == 0 and current_rank_idx + lane_idx < kNumScaleupRanks)
                stored_psum_num_recv_tokens = psum_num_recv_tokens_per_scaleup_rank[current_rank_idx + lane_idx];
            current_rank_start = current_rank_end;
            current_rank_end = ptx::exchange(stored_psum_num_recv_tokens, stored_lane_idx);
        }
        const auto buffer_token = scaleup_buffer.get_rank_buffer(current_rank_idx).get_token_buffer(i - current_rank_start);

        // Load target expert indices
        EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
        int dst_expert_idx = -1;
        if (lane_idx < kNumTopk)
            dst_expert_idx = buffer_token.get_topk_idx_ptr()[lane_idx];
        __syncwarp();

        // Validate target expert indices and store for non-expand mode
        const auto in_range = expert_start_idx <= dst_expert_idx and dst_expert_idx < expert_end_idx;
        const auto master_src_topk_idx = ptx::get_master_lane_idx(ptx::gather(in_range));
        dst_expert_idx = in_range ? dst_expert_idx - expert_start_idx : -1;
        EP_DEVICE_ASSERT(ptx::deduplicate(dst_expert_idx, lane_idx) or dst_expert_idx == -1);
        if (not kDoExpand and lane_idx < kNumTopk)
            recv_topk_idx[i * kNumTopk + lane_idx] = static_cast<topk_idx_t>(dst_expert_idx);
        __syncwarp();

        // Cached expand reuses existing slots and does not touch expert counters or
        // metadata again.
        constexpr int kMetadataStride = 2 + kNumTopk;
        int dst_tensor_idx = -1;
        if (not kDoExpand and ptx::elect_one_sync()) {
            dst_tensor_idx = i;
        } else if (kDoExpand and kCachedMode and lane_idx < kNumTopk) {
            dst_tensor_idx = recv_src_metadata[i * kMetadataStride + 2 + lane_idx];
        } else if (kDoExpand and not kCachedMode and dst_expert_idx >= 0) {
            dst_tensor_idx = atomicAdd(psum_num_recv_tokens_per_expert + dst_expert_idx, 1);
        }
        __syncwarp();

        // Maintain linked list
        if constexpr (kDoCreateLinkedList) {
            if (ptx::elect_one_sync())
                channel_linked_list[buffer_token.get_linked_list_idx_ptr()[master_src_topk_idx]] = i;
            __syncwarp();
        }

        // Issue stores for data
        EP_STATIC_ASSERT(kNumHiddenBytes % static_cast<int>(sizeof(int4)) == 0, "Unaligned hidden bytes");
        // SM80: direct global-to-global bulk warp copy, bypassing SMEM staging (same
        // technique as internode-ll's `RemoteBulkCopy` with RMT=false); expanded copies
        // broadcast each loaded chunk to all destinations so the source is read once
        constexpr int kNumHiddenInt4 = kNumHiddenBytes / static_cast<int>(sizeof(int4));
        // Same factor as internode-ll's `WPAR_RECV_UNROLL_COPY_FACTOR` for large hidden
        constexpr int kUnrollFactor = 4;
        if constexpr (kDoExpand) {
            const void* expand_dst = (dst_tensor_idx >= 0) ?
                math::advance_ptr(recv_x, static_cast<int64_t>(dst_tensor_idx) * kNumHiddenBytes) : nullptr;
            ptx::bulk_copy_warp_iter_local_broadcast<int4, kUnrollFactor>(
                expand_dst, buffer_token.get_hidden_ptr(), kNumHiddenBytes, lane_idx);
        } else {
            ptx::bulk_copy_warp<int4, kUnrollFactor, false>(
                static_cast<const int4*>(buffer_token.get_hidden_ptr()),
                static_cast<int4*>(math::advance_ptr(recv_x, static_cast<int64_t>(i) * kNumHiddenBytes)),
                kNumHiddenInt4, lane_idx);
        }
        __syncwarp();

        // Store SF
        if constexpr (kNumSFPacks > 0) {
            constexpr auto kNumFullIters = kNumSFPacks / 32;
            const bool do_last_iter = (kNumSFPacks % 32 != 0) and (kNumFullIters * 32 + lane_idx < kNumSFPacks);
            EP_STATIC_ASSERT(sizeof(sf_pack_t) % 4 == 0, "Unaligned SF element type");

            // Load into registers
            const auto sf_src_ptr = buffer_token.get_sf_ptr();
            sf_pack_t reg_src[kNumFullIters + 1];
            #pragma unroll
            for (int k = 0; k < kNumFullIters; ++ k)
                reg_src[k] = sf_src_ptr[k * 32 + lane_idx];
            if (do_last_iter)
                reg_src[kNumFullIters] = sf_src_ptr[kNumFullIters * 32 + lane_idx];

            // Prepare strides
            const auto recv_sf_token_stride_i64 = static_cast<int64_t>(recv_sf_token_stride);
            const auto recv_sf_hidden_stride_i64 = static_cast<int64_t>(recv_sf_hidden_stride);

            // Iterate through all valid indices and store into output buffer
            auto mask = kDoExpand ? ptx::gather(dst_tensor_idx >= 0) : 1;
            while (mask) {
                const int valid_lane_idx = __ffs(mask) - 1;
                const auto gmem_dst = math::advance_ptr<sf_pack_t>(recv_sf,
                    ptx::exchange(dst_tensor_idx, valid_lane_idx) * (recv_sf_token_stride_i64 * sizeof(sf_pack_t)));
                #pragma unroll
                for (int k = 0; k < kNumFullIters; ++ k)
                    gmem_dst[(k * 32 + lane_idx) * recv_sf_hidden_stride_i64] = reg_src[k];
                if (do_last_iter)
                    gmem_dst[(kNumFullIters * 32 + lane_idx) * recv_sf_hidden_stride_i64] = reg_src[kNumFullIters];
                mask ^= 1 << valid_lane_idx;
            }
        }

        // Store the top-k weights
        if (kDoExpand and recv_topk_weights != nullptr and dst_tensor_idx >= 0) {
            recv_topk_weights[dst_tensor_idx] = buffer_token.get_topk_weights_ptr()[lane_idx];
        } else if (not kDoExpand and recv_topk_weights != nullptr and lane_idx < kNumTopk) {
            // For backward, weights are optional
            recv_topk_weights[i * kNumTopk + lane_idx] = buffer_token.get_topk_weights_ptr()[lane_idx];
        }
        __syncwarp();

        // Write source token index
        // And:
        //   - Non-hybrid mode: the source scaleup peer rank index and master top-k lane index
        //   - Hybrid mode: the slot index and master top-k lane index
        if (not kCachedMode and ptx::elect_one_sync()) {
            recv_src_metadata[i * kMetadataStride + 0] = *buffer_token.get_src_token_global_idx_ptr();
            if constexpr (kNumScaleoutRanks == 1) {
                recv_src_metadata[i * kMetadataStride + 1] = current_rank_idx * kNumTopk + master_src_topk_idx;
            } else {
                recv_src_metadata[i * kMetadataStride + 1] = (i - current_rank_start) * kNumTopk + master_src_topk_idx;
            }
        }
        __syncwarp();

        // Write reduction source indices
        if (kDoExpand and not kCachedMode and lane_idx < kNumTopk)
            recv_src_metadata[i * kMetadataStride + 2 + lane_idx] = dst_tensor_idx;
        __syncwarp();
    }

    // Maintain linked list's ending
    // Or you can understand it as writing the tail at once
    if constexpr (kDoCreateLinkedList) {
        constexpr int kNumScaleupRanksPerLane = math::constexpr_ceil_div(kNumScaleupRanks, 32);
        const auto workspace_layout = layout::EPWorkspaceLayout(workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);
        for (int i = global_warp_idx; i < kNumChannels; i += kNumSMs * kNumWarps) {
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                if (const auto k = j * 32 + lane_idx; j < (kNumScaleupRanksPerLane - 1) or k < kNumScaleupRanks) {
                    channel_linked_list[
                        *workspace_layout.get_channel_scaleup_tail_ptr(i, k)
                    ] = -1;

                    // Clean for combine usages
                    *workspace_layout.get_channel_scaleup_tail_ptr(i, k) = 0;
                }
            }
            __syncwarp();
        }
    }

    if constexpr (kDoZeroPadding and kDoExpand) {
        // Derive the gap from the immutable actual expert count; avoid reading a prefix
        // counter another warp may still be updating.
        for (int expert_idx = global_warp_idx; expert_idx < kNumExpertsPerRank;
             expert_idx += kNumSMs * kNumWarps) {
            int expert_start = 0;
            if (lane_idx == 0) {
                for (int e = 0; e < expert_idx; ++e)
                    expert_start += math::align(num_unaligned_recv_tokens_per_expert[e], kExpertAlignment);
            }
            expert_start = ptx::exchange(expert_start, 0);
            const int count = num_unaligned_recv_tokens_per_expert[expert_idx];
            const int aligned_count = math::align(count, kExpertAlignment);
            for (int pad = count; pad < aligned_count; ++pad) {
                const int dst_idx = expert_start + pad;
                auto* hidden_dst = math::advance_ptr<int4>(recv_x, static_cast<int64_t>(dst_idx) * kNumHiddenBytes);
                for (int v = lane_idx; v < kNumHiddenBytes / sizeof(int4); v += 32)
                    hidden_dst[v] = make_int4(0, 0, 0, 0);
                if (recv_topk_weights != nullptr and lane_idx == 0)
                    recv_topk_weights[dst_idx] = 0.0f;
                if constexpr (kNumSFPacks > 0) {
                    for (int sf_idx = lane_idx; sf_idx < kNumSFPacks; sf_idx += 32)
                        recv_sf[static_cast<int64_t>(dst_idx) * recv_sf_token_stride +
                                static_cast<int64_t>(sf_idx) * recv_sf_hidden_stride] = sf_pack_t{0};
                }
            }
        }
    }
}

}  // namespace deep_ep::ep
