#pragma once

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/layout/ep/token.cuh>
#include <deep_ep/layout/ep/workspace.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/impls/ep/combine_utils.cuh>

namespace deep_ep::ep {

template <bool kUseExpandedLayout, bool kAllowMultipleReduction, bool kHasTopkWeights,
          int kNumSMs,
          int kNumScaleupWarps, int kNumForwardWarps,
          int kNumScaleoutRanks, int kNumScaleupRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk,
          int kNumQPs, int64_t kNumTimeoutCycles,
          int kNumScaleupRanksPerLane = math::constexpr_ceil_div(kNumScaleupRanks, 32),
          int kNumScaleupUpdateInterval = 3,
          int kNumChannelsPerSM = kNumForwardWarps,
          int kNumChannels = kNumChannelsPerSM * kNumSMs,
          int kNumMaxTokensPerChannel = math::constexpr_ceil_div(kNumMaxTokensPerRank, kNumChannels),
          int kNumRanks = kNumScaleoutRanks * kNumScaleupRanks,
          int kNumWarps = kNumScaleupWarps + kNumForwardWarps,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * sizeof(ppu_bfloat16),
          bool kUseScaleoutRankLayout = use_rank_layout<kAllowMultipleReduction, kNumScaleoutRanks, kNumTopk>(),
          bool kUseScaleupRankLayout = use_rank_layout<kAllowMultipleReduction, kNumScaleupRanks, kNumTopk>(),
          int kNumTokensInScaleoutLayout = get_num_tokens_in_layout<kAllowMultipleReduction, kNumScaleoutRanks, kNumTopk>(),
          int kNumTokensInScaleupLayout = get_num_tokens_in_layout<kAllowMultipleReduction, kNumScaleupRanks, kNumTopk>()>
__global__ void __launch_bounds__(kNumThreads, 1)
hybrid_combine_impl(ppu_bfloat16* x,
                    float* topk_weights,
                    int* src_metadata,
                    int* psum_num_recv_tokens_per_scaleup_rank,
                    int* token_metadata_at_forward,
                    int* channel_linked_list,
                    const pcclDevComm_t pccl_dev_comm, const pcclWindow_t pccl_window,
                    void* buffer, void* workspace,
                    const int scaleout_rank_idx, const int scaleup_rank_idx,
                    int num_reduced_tokens) {
    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = ptx::get_warp_idx();
    const auto lane_idx = ptx::get_lane_idx();
    constexpr bool kDoExpandedSend = not kAllowMultipleReduction and kUseExpandedLayout;

    // Combine vector type selection
    using combine_vec_t = typename CombineVecTraits<kNumHiddenBytes>::vec_t;
    constexpr int kHiddenVec = kNumHiddenBytes / sizeof(combine_vec_t);

    // Workspaces
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);

    // We should assign the real number of received tokens if without CPU sync
    if (num_reduced_tokens == kNumMaxTokensPerRank * kNumRanks)
        num_reduced_tokens = __ldg(psum_num_recv_tokens_per_scaleup_rank + kNumScaleupRanks - 1);

    // Token layouts
    const auto token_layout = layout::TokenLayout::for_combine(
        kNumHiddenBytes, kNumTopk,
        layout::combine_has_topk_weights(kUseExpandedLayout, kAllowMultipleReduction, kHasTopkWeights));

    // All the buffer layouts
    auto scaleup_buffer = layout::BufferLayout<false>(
        token_layout, kNumTokensInScaleupLayout, static_cast<int64_t>(kNumScaleoutRanks) * kNumMaxTokensPerRank,
        buffer);
    auto scaleout_recv_buffer = layout::BufferLayout<false>(
        token_layout, kNumTokensInScaleoutLayout, kNumMaxTokensPerRank,
        scaleup_buffer.get_buffer_end_ptr());
    auto scaleout_send_buffer = layout::BufferLayout<false>(
        token_layout, kAllowMultipleReduction ? 1 : kNumTopk,
        static_cast<int64_t>(kNumChannels) * kNumScaleoutRanks * kNumMaxTokensPerChannel,
        scaleout_recv_buffer.get_buffer_end_ptr());

    __syncwarp();

    // PCCL Gin handle
    // Each warp is a channel
    const auto [qp_idx, sharing_mode] =
        comm::get_qp_mode<kNumSMs, kNumQPs, kNumChannelsPerSM>(sm_idx, warp_idx % kNumChannelsPerSM);
    const auto gin = comm::PCCLGin(pccl_dev_comm, pccl_window, qp_idx, sharing_mode);

    // Global parallel barriers for scale-out subteam and scale-up subteam
    // NOTES: this barrier needs a grid sync, as there are channel scale-up tail cleaning before
    comm::gpu_barrier<true, kNumScaleoutRanks, kNumScaleupRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kHybridCombineTag0, false, true, true>(
        gin, workspace_layout.get_barrier_signals(), scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx);

    // Select the reduction unroll limit
    const bool kAdjustRegisters = (kNumChannelsPerSM == 4 or kNumChannelsPerSM == 8) and not kUseExpandedLayout;

    // Different warp roles
    if (warp_idx < kNumScaleupWarps) {
        const auto channel_idx = sm_idx * kNumChannelsPerSM + warp_idx;

        // Shift into the right buffer if using rank layout
        if constexpr (kUseScaleupRankLayout)
            scaleup_buffer = scaleup_buffer.get_rank_buffer(scaleup_rank_idx);

        // Expanded send without local reduction does not carry top-k gradients.
        if constexpr (kDoExpandedSend)
            EP_DEVICE_ASSERT(topk_weights == nullptr);

        // Tail issuer
        // `st.release.sys` is pretty slow, so do it by an interval
        int update_counter = 0;
        int stored_num_tokens_sent[kNumScaleupRanksPerLane] = {};
        int stored_old_num_tokens_sent[kNumScaleupRanksPerLane] = {};
        const auto tail_ptr = workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, scaleup_rank_idx);
        const auto update_tails = [&](const bool& finish = false) {
            ++ update_counter;
            if (finish or update_counter == kNumScaleupUpdateInterval) {
                // Synchronize payload and weight writers before release-tail publication.
                __syncwarp();

                // Issue
                #pragma unroll
                for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
                    if (const auto j = i * 32 + lane_idx; i < (kNumScaleupRanksPerLane - 1) or j < kNumScaleupRanks) {
                        // NOTES: save some traffic with `stored_old_num_tokens_sent`
                        // Also, we cannot rewrite a finished slot, if the peer is going to clean it
                        if (stored_num_tokens_sent[i] != stored_old_num_tokens_sent[i])
                            ptx::st_release_sys(gin.get_sym_ptr<pcclTeamTagLsa>(tail_ptr, j), stored_num_tokens_sent[i]);
                        stored_old_num_tokens_sent[i] = stored_num_tokens_sent[i];
                    }
                }
                update_counter = 0;
            }
            __syncwarp();
        };

        // Shape of `channel_linked_list`: `[kNumChannels, kNumMaxTokensPerChannel + 1, kNumScaleupRanks]`
        // Iterate until all scale-up peers finish
        int dst_scaleup_rank_idx = channel_idx;
        int stored_ll_idx[kNumScaleupRanksPerLane] = {}, stored_token_idx[kNumScaleupRanksPerLane] = {};
        #pragma unroll
        for (int i = 0; i < kNumScaleupRanksPerLane; ++ i)
            stored_token_idx[i] = -1;
        while (true) {
            // Load token indices in the list
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i) {
                const auto j = i * 32 + lane_idx;
                stored_token_idx[i] = i < (kNumScaleupRanksPerLane - 1) or j < kNumScaleupRanks ?
                    __ldg(channel_linked_list +
                          channel_idx * (kNumScaleoutRanks * kNumMaxTokensPerChannel + 1) * kNumScaleupRanks +
                          stored_ll_idx[i] * kNumScaleupRanks + j) : -1;
            }
            __syncwarp();

            // Check whether all ranks are finished
            bool exited = true;
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i)
                exited &= ptx::all(stored_token_idx[i] < 0);
            if (exited)
                break;

            // Process tokens for all ranks together using bitmask to skip inactive ranks
            EP_STATIC_ASSERT(kNumScaleupRanks <= 64, "Too many scale-up ranks for 64-bit mask");
            using mask_t = std::conditional_t<(kNumScaleupRanks <= 32), uint32_t, uint64_t>;
            mask_t wip_mask = 0;
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                wip_mask |= static_cast<mask_t>(ptx::gather(stored_token_idx[j] >= 0)) << (j * 32);
            while (wip_mask) {
                // Find next active rank after `dst_scaleup_rank_idx` (round-robin)
                const auto start = (dst_scaleup_rank_idx + 1) % kNumScaleupRanks;
                const auto hi_mask = (wip_mask >> start) << start;
                dst_scaleup_rank_idx = hi_mask ? ptx::ffs(hi_mask) : ptx::ffs(wip_mask);
                wip_mask ^= static_cast<mask_t>(1) << dst_scaleup_rank_idx;

                // Exchange token index from the owning lane using static partition iteration
                int token_idx = -1;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto src_lane_idx = dst_scaleup_rank_idx - j * 32;
                    token_idx = src_lane_idx == lane_idx ? stored_token_idx[j] : token_idx;
                }
                token_idx = ptx::exchange(token_idx, dst_scaleup_rank_idx % 32);

                // Get source metadata and decide the destination buffer
                constexpr int kMetadataStride = 2 + kNumTopk;
                const auto src_global_token_idx = __ldg(src_metadata + token_idx * kMetadataStride + 0);
                const auto src_token_idx = src_global_token_idx % kNumMaxTokensPerRank;
                const auto src_scaleout_rank_idx = src_global_token_idx / (kNumMaxTokensPerRank * kNumScaleupRanks);
                auto token_buffer = [&]() {
                    if constexpr (kUseScaleupRankLayout) {
                        const auto src_slot_idx = __ldg(src_metadata + token_idx * kMetadataStride + 1) / kNumTopk;
                        return scaleup_buffer.get_token_buffer(src_slot_idx);
                    } else {
                        const auto master_topk_idx = __ldg(src_metadata + token_idx * kMetadataStride + 1) % kNumTopk;
                        return scaleup_buffer
                            .get_rank_buffer(master_topk_idx)
                            .get_token_buffer(src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx);
                    }
                }();
                token_buffer.set_base_ptr(gin.get_sym_ptr<pcclTeamTagLsa>(token_buffer.get_base_ptr(), dst_scaleup_rank_idx));

                // Some checks
                EP_STATIC_ASSERT(kNumHiddenBytes % sizeof(int4) == 0, "Invalid hidden vector alignment");

                // Read source indices for expand mode
                int stored_topk_slot_idx = -1;
                if constexpr (kUseExpandedLayout) {
                    if (lane_idx < kNumTopk)
                        stored_topk_slot_idx = __ldg(src_metadata + token_idx * kMetadataStride + (2 + lane_idx));
                    __syncwarp();
                }

                // Cases selected below:
                //  - non-expanded input, or one expanded contribution with multiple reduction enabled
                //  - multiple expanded contributions with multiple reduction enabled
                //  - expanded input with multiple reduction disabled: send each contribution
                auto reduce_valid_mask = ptx::gather(stored_topk_slot_idx >= 0);
                auto no_local_reduce = not kUseExpandedLayout or (kAllowMultipleReduction and __popc(reduce_valid_mask) == 1);
                if (no_local_reduce) {
                    int token_idx_in_tensor = token_idx;
                    if constexpr (kUseExpandedLayout)
                        token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));

                    // Directly load
                    const auto load_ptr =
                        math::advance_ptr(x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes);
                    // A single local contribution needs neither reduction nor
                    // expanded fan-out. Move hidden bytes straight from x into
                    // the final LSA slot and bypass the shared-memory round trip.
                    // This also covers reduced combine's common ICN16+ case,
                    // where a token normally has just one local top-k source.
                    // Full blocks in bulk_copy_warp keep the bulk mapping;
                    // tail reads/writes use plain lane-linear access.
                    EP_STATIC_ASSERT(kNumHiddenBytes % sizeof(int4) == 0, "Invalid direct-copy vector alignment");
                    // Preserve bulk-copy unroll=4 while validating direct SU writes.
                    constexpr int kBulkCopyUnroll = 4;
                    if (dst_scaleup_rank_idx == scaleup_rank_idx) {
                        ptx::bulk_copy_warp<ppu_bfloat16, kBulkCopyUnroll, false>(
                            static_cast<const ppu_bfloat16*>(load_ptr),
                            static_cast<ppu_bfloat16*>(token_buffer.get_hidden_ptr()),
                            kHidden, lane_idx);
                    } else {
                        ptx::bulk_copy_warp<ppu_bfloat16, kBulkCopyUnroll, true>(
                            static_cast<const ppu_bfloat16*>(load_ptr),
                            static_cast<ppu_bfloat16*>(token_buffer.get_hidden_ptr()),
                            kHidden, lane_idx);
                    }
                    __syncwarp();
                } else if constexpr (kAllowMultipleReduction) {
                    // Do local reduction
                    // Sort valid top-k indices to front
                    int topk_slot_idx[kNumTopk];
                    compute_topk_slots(
                        topk_slot_idx, reduce_valid_mask,
                        [=](const int& idx) {
                            return ptx::exchange(stored_topk_slot_idx, idx);
                        }
                    );

                    // Reduce into shared memory
                    constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
                    constexpr int kNumExpectedTopk =
                        math::constexpr_ceil_div(kNumTopk, kNumRanks);
                    const auto get_src_base = [=](const int& slot_idx) {
                        return math::advance_ptr<combine_vec_t>(
                            x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
                    };
                    // Keep the reduction result in registers and write each
                    // 512-byte block directly into its final LSA slot.
                    auto reduce_dst = static_cast<combine_vec_t*>(
                        token_buffer.get_hidden_ptr());
                    if (dst_scaleup_rank_idx == scaleup_rank_idx)
                        combine_reduce_bulk<kHiddenVec, kUnrollFactor,
                                            kNumExpectedTopk, false>(
                            topk_slot_idx, reduce_dst, get_src_base);
                    else
                        combine_reduce_bulk<kHiddenVec, kUnrollFactor,
                                            kNumExpectedTopk, true>(
                            topk_slot_idx, reduce_dst, get_src_base);
                    __syncwarp();
                } else {
                    // No local reduction, send all data (expanded send)
                    #pragma unroll
                    for (int k = 0; k < kNumTopk; ++ k) {
                        int topk_slot_idx = ptx::exchange(stored_topk_slot_idx, k);
                        if (topk_slot_idx < 0)
                            continue;

                        {
                            const auto load_ptr = math::advance_ptr(x, static_cast<int64_t>(kDoExpandedSend ? topk_slot_idx : token_idx) * kNumHiddenBytes);
                            // Keep each expert contribution in its original top-k
                            // slot. update_tails() orders these writes before publishing the tail.
                            const auto dst_token_buffer = scaleup_buffer
                                .get_rank_buffer(k)
                                .get_token_buffer(src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx);
                            auto dst = static_cast<ppu_bfloat16*>(gin.get_sym_ptr<pcclTeamTagLsa>(
                                dst_token_buffer.get_hidden_ptr(), dst_scaleup_rank_idx));
                            if (dst_scaleup_rank_idx == scaleup_rank_idx)
                                ptx::bulk_copy_warp<ppu_bfloat16, 4, false>(
                                    static_cast<const ppu_bfloat16*>(load_ptr), dst, kHidden, lane_idx);
                            else
                                ptx::bulk_copy_warp<ppu_bfloat16, 4, true>(
                                    static_cast<const ppu_bfloat16*>(load_ptr), dst, kHidden, lane_idx);
                        }
                        __syncwarp();
                    }
                }

                // Resolve expanded weights through each selection's dispatch slot.
                if constexpr (layout::combine_has_topk_weights(kUseExpandedLayout, kAllowMultipleReduction, kHasTopkWeights)) {
                    if (lane_idx < kNumTopk) {
                        float value = 0;
                        if constexpr (kUseExpandedLayout) {
                            if (stored_topk_slot_idx >= 0)
                                value = __ldg(topk_weights + stored_topk_slot_idx);
                        } else {
                            value = __ldg(topk_weights + (token_idx * kNumTopk + lane_idx));
                        }
                        // Hidden bytes already went directly to this final token slot.
                        // Write exactly one float through its translated LSA pointer.
                        // Explicit KP2 matches the bulk hidden stores without widening
                        // the write into adjacent metadata fields.
                        auto dst_weight_ptr = token_buffer.get_topk_weights_ptr() + lane_idx;
                        __ppu_global_store_volatile_b32(dst_weight_ptr, __float_as_uint(value));
                    }
                }
                __syncwarp();

                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                    stored_num_tokens_sent[j] += (j * 32 + lane_idx) == dst_scaleup_rank_idx;
                __syncwarp();
            }

            // Update the tails together
            update_tails();

            // Move linked list
            #pragma unroll
            for (int i = 0; i < kNumScaleupRanksPerLane; ++ i)
                stored_ll_idx[i] += (stored_token_idx[i] >= 0);
        }

        // Update for the unissued ones
        update_tails(true);
    } else {
        const auto forward_warp_idx = warp_idx - kNumScaleupWarps;
        const auto channel_idx = sm_idx * kNumChannelsPerSM + forward_warp_idx;

        // Shift into the right buffer
        scaleout_send_buffer = scaleout_send_buffer.get_channel_buffer<kNumScaleoutRanks * kNumMaxTokensPerChannel>(channel_idx);

        // Shape of `token_metadata_at_forward`: `[kNumChannels, kNumScaleoutRanks * kNumMaxTokensPerChannel + 1, kNumForwardMetadataDims]`
        constexpr int kNumForwardMetadataDims = 2 + kNumTopk * 2;
        token_metadata_at_forward += channel_idx * ((kNumScaleoutRanks * kNumMaxTokensPerChannel + 1) * kNumForwardMetadataDims);

        // Track the previous token until its payload can be submitted.
        // The staging path flushes before the next shared-buffer overwrite.
        int last_src_scaleout_rank_idx = -1;
        int last_is_token_last_in_chunk = 0;
        void* last_recv_token_buffer_ptr = nullptr;
        void* last_send_token_buffer_ptr = nullptr;
        const auto flush_previous_token = [&]() {
            if (last_src_scaleout_rank_idx >= 0) {
                // All payload writers synchronized before recording last_*.
                // put() provides device release before the remote transfer is submitted.
                // GDAKI/DOCA does this in mark_wqes_ready (GPU sharing) or before
                // submit notifies the NIC/proxy (CTA sharing).
                // Local bypass writes are ordered before the channel completion notification.

                // Issue only if not local rank
                if (ptx::elect_one_sync() and last_src_scaleout_rank_idx != scaleout_rank_idx) {
                    gin.put<pcclTeamTagRail>(
                        last_recv_token_buffer_ptr,
                        last_send_token_buffer_ptr,
                        token_layout.get_num_bytes<false>(),
                        last_src_scaleout_rank_idx,
                        last_is_token_last_in_chunk ? 0 : pcclGinOptFlagsAggregateRequests
                    );
                }
            }
            __syncwarp();
        };

        // Replay the dispatch
        int stored_num_tokens_recv[kNumScaleupRanksPerLane] = {}, stored_cached_scaleup_tail[kNumScaleupRanksPerLane] = {};
        for (int i = 0; ; ++ i) {
            const auto src_token_global_idx = __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims);
            const auto is_token_last_in_chunk = __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims + 1);
            const auto src_rank_idx = src_token_global_idx / kNumMaxTokensPerRank;
            const auto src_scaleout_rank_idx = src_rank_idx / kNumScaleupRanks;
            const auto src_token_idx = src_token_global_idx % kNumMaxTokensPerRank;
            auto stored_src_scaleup_rank_idx = lane_idx < kNumTopk ?
                __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims + 2 + lane_idx) : -1;
            auto stored_src_slot_idx = lane_idx < kNumTopk ?
                __ldg(token_metadata_at_forward + i * kNumForwardMetadataDims + 2 + kNumTopk + lane_idx) : -1;
            if (src_token_global_idx < 0)
                break;

            // Scaleup rank mask
            EP_STATIC_ASSERT(kNumScaleupRanks <= 64, "Too many scale-up peers");
            using mask_t = std::conditional_t<kNumScaleupRanks <= 32, unsigned, unsigned long long>;
            const auto scaleup_mask = ptx::reduce_or(
                stored_src_scaleup_rank_idx >= 0 ?
                (mask_t(1) << stored_src_scaleup_rank_idx) : mask_t(0));
            bool stored_is_scaleup_rank_needed[kNumScaleupRanksPerLane];
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                stored_is_scaleup_rank_needed[j] = (scaleup_mask >> (j * 32 + lane_idx)) & 1;

            // Wait all tails to arrive
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                bool arrived = true;
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                    arrived &= not stored_is_scaleup_rank_needed[j] or stored_num_tokens_recv[j] < stored_cached_scaleup_tail[j];
                if (ptx::all(arrived))
                    return true;

                // Reload cached
                #pragma unroll
                for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                    const auto k = j * 32 + lane_idx;
                    stored_cached_scaleup_tail[j] = j < (kNumScaleupRanksPerLane - 1) or k < kNumScaleupRanks ?
                        ptx::ld_acquire_sys(workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, k)) : -1;
                }

                // Timeout
                if (is_last_check) {
                    #pragma unroll
                    for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
                        printf("DeepEP combine (scale-up wait) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                               "channel: %d, lane: %d, recv: %d, tail: %d (wait=%d)\n",
                               scaleout_rank_idx, kNumScaleoutRanks, scaleup_rank_idx, kNumScaleupRanks,
                               channel_idx, j * 32 + lane_idx,
                               stored_num_tokens_recv[j],
                               stored_cached_scaleup_tail[j],
                               stored_is_scaleup_rank_needed[j]);
                    }
                }
                return false;
            });

            // Increase received count
            #pragma unroll
            for (int j = 0; j < kNumScaleupRanksPerLane; ++ j)
                stored_num_tokens_recv[j] += static_cast<int>(stored_is_scaleup_rank_needed[j]);
            
            if constexpr (not kAllowMultipleReduction) {
                // Cases where multiple reduction is disabled. We need to forward all data from scaleup peers to scaleout peers
                // TODO: Let scale-up warps directly put data into `send_buffer`?
                const auto src_slot_idx = src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx;
                auto topk_valid_mask = kUseExpandedLayout ?
                    ptx::gather(stored_src_scaleup_rank_idx >= 0) :
                    ptx::gather(ptx::deduplicate(stored_src_scaleup_rank_idx, lane_idx) and stored_src_scaleup_rank_idx >= 0);  // Deduplicate w.r.t. scaleup rank index if expanded mode is disabled
                {
                    #pragma unroll
                    for (int k = 0; k < kNumTopk; ++ k) {
                        if ((topk_valid_mask & (1u << k)) == 0u)
                            continue;

                        const auto recv_buffer_ptr = scaleout_recv_buffer.get_rank_buffer(k).get_token_buffer(src_token_idx).get_base_ptr();
                        const auto send_buffer_ptr = src_scaleout_rank_idx == scaleout_rank_idx ?
                            recv_buffer_ptr : scaleout_send_buffer.get_rank_buffer(k).get_token_buffer(i).get_base_ptr();
                        // Both layouts forward hidden directly to the final local slot.
                        // Only ordinary combine consumes weights; epilogue indices come
                        // from combined_topk_idx, so the payload contains no routing indices.
                        const auto src_token = scaleup_buffer.get_rank_buffer(k).get_token_buffer(src_slot_idx);
                        ptx::bulk_copy_warp<ppu_bfloat16, 4, false>(
                            static_cast<const ppu_bfloat16*>(src_token.get_hidden_ptr()),
                            static_cast<ppu_bfloat16*>(send_buffer_ptr), kHidden, lane_idx);
                        if constexpr (kHasTopkWeights) {
                            if (lane_idx < kNumTopk) {
                                auto dst_token = token_layout;
                                dst_token.set_base_ptr(send_buffer_ptr);
                                const float value = src_token.get_topk_weights_ptr()[lane_idx];
                                __ppu_global_store_volatile_b32(
                                    dst_token.get_topk_weights_ptr() + lane_idx, __float_as_uint(value));
                            }
                        }
                        // Join all hidden and weight writers before the elected lane
                        // submits the remote transfer or publishes local completion.
                        __syncwarp();

                        // Issue IBGDA (only lane 0)
                        topk_valid_mask ^= 1u << k;
                        if (ptx::elect_one_sync() and src_scaleout_rank_idx != scaleout_rank_idx) {
                            gin.put<pcclTeamTagRail>(
                                recv_buffer_ptr,
                                send_buffer_ptr,
                                token_layout.get_num_bytes<false>(),
                                src_scaleout_rank_idx,
                                topk_valid_mask == 0 and is_token_last_in_chunk ? 0 : pcclGinOptFlagsAggregateRequests
                            );
                        }
                    }
                }
                __syncwarp();
            } else {
                // The receive buffer is rank-indexed only while the number of
                // scale-out ranks fits in top-k. Larger topologies reuse the
                // compact top-k layout, so the local-bypass destination must
                // follow the highest valid top-k lane instead of scaleout rank.
                const int scaleout_recv_buffer_rank_idx = [&]() {
                    if constexpr (kUseScaleoutRankLayout)
                        return scaleout_rank_idx;
                    else
                        return ptx::get_master_lane_idx(
                            ptx::gather(stored_src_scaleup_rank_idx >= 0));
                }();
                const auto recv_token_buffer = scaleout_recv_buffer.get_rank_buffer(scaleout_recv_buffer_rank_idx).get_token_buffer(src_token_idx);
                // Hidden and weights share one destination; local transfers bypass RDMA.
                const auto send_token_buffer = src_scaleout_rank_idx == scaleout_rank_idx ?
                    recv_token_buffer : scaleout_send_buffer.get_token_buffer(i);

                // NOTES: we must do deduplicate and only add once from one rank
                auto reduce_valid_mask = ptx::gather(
                    ptx::deduplicate(stored_src_scaleup_rank_idx, lane_idx) and stored_src_scaleup_rank_idx >= 0);

                // Calculate the source buffer index
                int stored_src_buffer_idx = 0;
                if constexpr (kUseScaleupRankLayout) {
                    stored_src_buffer_idx =
                        stored_src_scaleup_rank_idx * scaleup_buffer.num_max_tokens_per_rank + stored_src_slot_idx;
                } else {
                    const auto src_slot_idx = src_scaleout_rank_idx * kNumMaxTokensPerRank + src_token_idx;
                    stored_src_buffer_idx = stored_src_slot_idx == -1 ? -1 :
                        lane_idx * scaleup_buffer.num_max_tokens_per_rank + src_slot_idx;
                }
                
                // Preprocess top-k indices
                int topk_slot_idx[kNumTokensInScaleupLayout];
                compute_topk_slots(
                    topk_slot_idx, reduce_valid_mask,
                    [=](const int& idx) {
                        return ptx::exchange(stored_src_buffer_idx, idx);
                    }
                );

                // Use a larger unroll limit for expanded forward with reduction.
                constexpr bool kUseWideExpandedForward =
                    kUseExpandedLayout and kAllowMultipleReduction;
                constexpr int kUnrollFactor =
                    get_max_unroll_factor<kHiddenVec,
                                         (kAdjustRegisters or kUseWideExpandedForward) ? 8 : 4>();
                // Both alternatives are local: either the final receive buffer or
                // this rank's RDMA send buffer. Weights are copied separately.
                flush_previous_token();
                auto dst = static_cast<combine_vec_t*>(send_token_buffer.get_hidden_ptr());
                combine_reduce_bulk<
                    kHiddenVec, kUnrollFactor,
                    math::constexpr_ceil_div(kNumTopk, kNumScaleoutRanks), false>(
                    topk_slot_idx, dst,
                    [=](const int& slot_idx) {
                        return static_cast<combine_vec_t*>(
                            scaleup_buffer.get_token_buffer(slot_idx, true).get_hidden_ptr());
                    });

                // Select the scale-up slot for each lane's top-k weight; no weight reduction.
                // All lanes participate in match/exchange before per-lane validity checks.
                // Ordinary and locally reduced expanded inputs share the same per-selection weight fields.
                if constexpr (layout::combine_has_topk_weights(kUseExpandedLayout, kAllowMultipleReduction, kHasTopkWeights)) {
                    stored_src_buffer_idx = ptx::exchange(
                        stored_src_buffer_idx, ptx::get_master_lane_idx(ptx::match(stored_src_scaleup_rank_idx)));
                    if (stored_src_scaleup_rank_idx >= 0) {
                        const float value = scaleup_buffer.get_token_buffer(stored_src_buffer_idx, true)
                                                          .get_topk_weights_ptr()[lane_idx];
                        // This lane owns the same weight in source and destination.
                        __ppu_global_store_volatile_b32(
                            send_token_buffer.get_topk_weights_ptr() + lane_idx,
                            __float_as_uint(value));
                    }
                }
                // Synchronize payload writers before marking this token
                // pending for submission by flush_previous_token().
                __syncwarp();

                // Record RDMA info to issue later
                last_src_scaleout_rank_idx = src_scaleout_rank_idx;
                last_is_token_last_in_chunk = is_token_last_in_chunk;
                last_recv_token_buffer_ptr = recv_token_buffer.get_base_ptr();
                last_send_token_buffer_ptr = send_token_buffer.get_base_ptr();
            }
        }

        // Issue the last RDMA
        if constexpr (kAllowMultipleReduction)
            flush_previous_token();

        // Clean scaleup tails
        #pragma unroll
        for (int j = 0; j < kNumScaleupRanksPerLane; ++ j) {
            const auto k = j * 32 + lane_idx;
            if (j < (kNumScaleupRanksPerLane - 1) or k < kNumScaleupRanks)
                *workspace_layout.get_channel_scaleup_tail_ptr(channel_idx, k) = 0;
        }
        __syncwarp();

        // Update, wait and clean
        EP_STATIC_ASSERT(kNumScaleoutRanks <= 32, "Invalid ranks");
        if (lane_idx < kNumScaleoutRanks) {
            // Update remote tails
            const auto expected_signal = math::pack2<int, int64_t>(1, 0);
            gin.notify_progress<pcclTeamTagRail>(
                workspace_layout.get_scaleout_channel_signaled_tail_ptr(channel_idx, scaleout_rank_idx),
                expected_signal, expected_signal, lane_idx);

            // Wait tail arrival
            const auto wait_ptr = workspace_layout.get_scaleout_channel_signaled_tail_ptr(channel_idx, lane_idx);
            comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                const auto signal = ptx::ld_acquire_sys<int64_t>(wait_ptr);
                if (signal == expected_signal) {
                    // Clean for next usages
                    *wait_ptr = 0;
                    return true;
                }

                if (is_last_check) {
                    printf("DeepEP combine (scale-out wait all) timeout, scale-out: %d/%d, scale-up: %d/%d, "
                           "channel: %d, lane: %d, signal: %lld, expected: %lld\n",
                           scaleout_rank_idx, kNumScaleoutRanks, scaleup_rank_idx, kNumScaleupRanks,
                           channel_idx, lane_idx,
                           signal, expected_signal);
                }
                return false;
            });
        }
        __syncwarp();
    }

    // No barrier at epilogue
}

}  // namespace deep_ep::ep
