#pragma once

#include <pccl_device.h>

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/layout/ep/token.cuh>
#include <deep_ep/layout/ep/workspace.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>

#include <deep_ep/impls/ep/combine_utils.cuh>


namespace deep_ep::ep {

template <bool kIsScaleupNVLink,
          bool kUseExpandedLayout, bool kAllowMultipleReduction, bool kHasTopkWeights,
          int kNumSMs, int kNumWarps,
          int kNumRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts, int kNumTopk,
          int kNumQPs, int64_t kNumTimeoutCycles,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * sizeof(ppu_bfloat16),
          bool kUseRankLayout = use_rank_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>(),
          int kNumTokensInLayout = get_num_tokens_in_layout<kAllowMultipleReduction, kNumRanks, kNumTopk>(),
          typename team_t = std::conditional_t<kIsScaleupNVLink, pcclTeamTagLsa, pcclTeamTagWorld>>
__global__ void __launch_bounds__(kNumThreads, 1)
combine_impl(ppu_bfloat16* x,
             float* topk_weights,
             int* src_metadata, int* psum_num_recv_tokens_per_scaleup_rank,
             const pcclDevComm_t pccl_dev_comm, const pcclWindow_t pccl_window,
             void* buffer, void* workspace,
             const int rank_idx,
             int num_reduced_tokens) {
    // Utils
    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto warp_idx = (ptx::get_warp_idx() + rank_idx) % kNumWarps;
    const auto lane_idx = ptx::get_lane_idx();
    const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;
    constexpr bool kDoExpandedSend = not kAllowMultipleReduction and kUseExpandedLayout;

    // We should assign the real number of received tokens if without CPU sync
    if (num_reduced_tokens == kNumMaxTokensPerRank * kNumRanks)
        num_reduced_tokens = __ldg(psum_num_recv_tokens_per_scaleup_rank + kNumRanks - 1);

    // Buffer layouts
    const auto token_layout = layout::TokenLayout::for_combine(
        kNumHiddenBytes, kNumTopk,
        layout::combine_has_topk_weights(kUseExpandedLayout, kAllowMultipleReduction, kHasTopkWeights));
    const auto recv_buffer = layout::BufferLayout<false>(
        token_layout, kNumTokensInLayout, kNumMaxTokensPerRank, buffer);
    const auto send_buffer = layout::BufferLayout<false>(
        token_layout, kNumRanks,
        static_cast<int64_t>(kNumMaxTokensPerRank) * (kDoExpandedSend ? kNumTopk : 1),
        recv_buffer.get_buffer_end_ptr());

    __syncwarp();

    // Expanded send without local reduction does not carry top-k gradients.
    if constexpr (kDoExpandedSend)
        EP_DEVICE_ASSERT(topk_weights == nullptr);

    // Gin handle
    // We treat each warp as a "channel"
    const auto [qp_idx, sharing_mode] = comm::get_qp_mode<kNumSMs, kNumQPs, kNumWarps>(sm_idx, warp_idx);
    const auto gin = comm::PCCLGin(pccl_dev_comm, pccl_window, qp_idx, sharing_mode);

    constexpr int kNumWorkerWarps = kNumSMs * kNumWarps;
    constexpr bool kCanInterleaveSourcePeers = kIsScaleupNVLink and kNumMaxTokensPerRank >= 1024;
    // Full barrier to ensure the remote buffer is available
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);
    // The all-ICN path does not use the notify send staging area. Its first
    // rank slots serve as a per-invocation inbox, one disjoint slot per sender.
    // The same CTA/lane publishes to a peer before signaling its entry barrier.
    auto* rank_loads = workspace_layout.template get_scaleup_rank_count_ptr<true>();
    if constexpr (kCanInterleaveSourcePeers) {
        if (sm_idx == 0 and thread_idx < kNumRanks) {
            auto* remote_load = gin.template get_sym_ptr<team_t>(rank_loads + rank_idx, thread_idx);
            ptx::st_release_sys(remote_load, static_cast<int64_t>(num_reduced_tokens));
        }
    }
    comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag0, false, false, true>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

    const auto process_tokens = [&]<bool kInterleaveSourcePeers>() {
        const int num_tokens_per_warp = math::ceil_div(num_reduced_tokens, kNumWorkerWarps);
        const int token_start_idx = num_tokens_per_warp * global_warp_idx;
        const int token_end_idx = min(token_start_idx + num_tokens_per_warp, num_reduced_tokens);
        int max_peer_tokens = 0;
        if constexpr (kInterleaveSourcePeers) {
            int previous_end = 0;
            #pragma unroll 1
            for (int peer = 0; peer < kNumRanks; ++ peer) {
                const int peer_end = __ldg(psum_num_recv_tokens_per_scaleup_rank + peer);
                max_peer_tokens = max(max_peer_tokens, peer_end - previous_end);
                previous_end = peer_end;
            }
        }
        const int num_peer_iterations = math::ceil_div(max_peer_tokens, kNumWorkerWarps) * kNumRanks;
        const int peer_phase = (sm_idx * kNumWarps + warp_idx + rank_idx) % kNumRanks;
        for (int i = token_start_idx, iteration = 0;
             kInterleaveSourcePeers ? iteration < num_peer_iterations : i < token_end_idx;
             ++ iteration, ++ i) {
            if constexpr (kInterleaveSourcePeers) {
                const int peer = (iteration + peer_phase) % kNumRanks;
                const int peer_start = peer == 0 ? 0 : __ldg(psum_num_recv_tokens_per_scaleup_rank + peer - 1);
                const int peer_end = __ldg(psum_num_recv_tokens_per_scaleup_rank + peer);
                // Offset each peer so segment tails preserve global strided ownership.
                int peer_token_idx = global_warp_idx + kNumWorkerWarps - peer_start % kNumWorkerWarps;
                if (peer_token_idx >= kNumWorkerWarps)
                    peer_token_idx -= kNumWorkerWarps;
                peer_token_idx += (iteration / kNumRanks) * kNumWorkerWarps;
                if (peer_token_idx >= peer_end - peer_start)
                    continue;
                i = peer_start + peer_token_idx;
            }
            // The master slot index during dispatch
            constexpr int kMetadataStride = 2 + kNumTopk;
            const int src_token_idx = __ldg(src_metadata + i * kMetadataStride) % kNumMaxTokensPerRank;
            const int src_rank_topk_idx = __ldg(src_metadata + i * kMetadataStride + 1);
            const int src_rank_idx = src_rank_topk_idx / kNumTopk;
            const int src_topk_idx = src_rank_topk_idx % kNumTopk;

            // Directly to the remote or via RDMA
            const bool nvlink_bypass = gin.is_nvlink_accessible<team_t>(src_rank_idx);
            layout::TokenLayout master_token_buffer = [=]() {
                // NVLink bypass
                if (nvlink_bypass) {
                    auto token_buffer = recv_buffer.get_rank_buffer(kUseRankLayout ? rank_idx : src_topk_idx).get_token_buffer(src_token_idx);
                    token_buffer.set_base_ptr(gin.get_sym_ptr<team_t>(token_buffer.get_base_ptr(), src_rank_idx));
                    return token_buffer;
                }

                // Use RDMA
                return send_buffer.get_rank_buffer(src_rank_idx).get_token_buffer(src_token_idx);
            }();

            // Hidden requirements
            // Full blocks use the original bulk path; vector tails of partial warps go
            // through plain copy/reduction.
            EP_STATIC_ASSERT(kNumHiddenBytes % sizeof(int4) == 0, "Invalid hidden vector alignment");
            using combine_vec_t = typename CombineVecTraits<kHidden * sizeof(ppu_bfloat16)>::vec_t;
            constexpr int kHiddenVec = kHidden * sizeof(ppu_bfloat16) / sizeof(combine_vec_t);

            // Unrolling factor for the PPU bulk copies: take the largest factor that
            // still divides the payload, so the copy never degrades into the scalar remainder path
            constexpr int kBulkUnroll = (kNumHiddenBytes % (4 * ptx::kNumBulkAlignBytes) == 0) ? 4 :
                                        ((kNumHiddenBytes % (2 * ptx::kNumBulkAlignBytes) == 0) ? 2 : 1);
            constexpr int kNumHiddenInt4 = kNumHiddenBytes / static_cast<int>(sizeof(int4));

            // Read source indices for expand mode
            int stored_topk_slot_idx = -1;
            if constexpr (kUseExpandedLayout) {
                if (lane_idx < kNumTopk)
                    stored_topk_slot_idx = __ldg(src_metadata + i * kMetadataStride + (2 + lane_idx));
                __syncwarp();
            }

            // 3 cases:
            //  - no expand + no reduce, or expand + no reduce
            //  - expand + reduce
            //  - expand + send all
            auto reduce_valid_mask = ptx::gather(stored_topk_slot_idx >= 0);
            auto no_local_reduce = not kUseExpandedLayout or (kAllowMultipleReduction and __popc(reduce_valid_mask) == 1);
            if (no_local_reduce) {
                int token_idx_in_tensor = i;
                if constexpr (kUseExpandedLayout)
                    token_idx_in_tensor = ptx::exchange(stored_topk_slot_idx, ptx::get_master_lane_idx(reduce_valid_mask));

                // No reduce
                {
                    // PPU: copy the hidden payload global-to-global with 512-byte bulk warp copies,
                    // bypassing the SMEM staging entirely — one read, one write, and no
                    // `tma_store_wait` (a `__threadfence` on SM80) to protect the staging buffer
                    const auto load_ptr = math::advance_ptr<int4>(
                        x, static_cast<int64_t>(token_idx_in_tensor) * kNumHiddenBytes);
                    const auto store_ptr = static_cast<int4*>(master_token_buffer.get_base_ptr());

                    // NOTES: the destination is warp-uniform, and the local/remote choice is hoisted
                    // out of the copy so its bulk store stream stays branch-free (a runtime branch
                    // around each store breaks back-to-back issuing on PPU)
                    if (nvlink_bypass and src_rank_idx != rank_idx)
                        ptx::bulk_copy_warp<int4, kBulkUnroll, true>(load_ptr, store_ptr, kNumHiddenInt4, lane_idx);
                    else
                        ptx::bulk_copy_warp<int4, kBulkUnroll, false>(load_ptr, store_ptr, kNumHiddenInt4, lane_idx);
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

                constexpr int kUnrollFactor = get_max_unroll_factor<kHiddenVec, 4>();
                constexpr int kNumExpectedTopk = math::constexpr_ceil_div(kNumTopk, kNumRanks);
                const auto get_src_base = [=](const int& slot_idx) {
                    return math::advance_ptr<combine_vec_t>(
                        x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
                };

                // PPU: reduce in registers and bulk-store each 512-byte block straight into the
                // destination, so the reduction result never round-trips through shared memory.
                // The local/remote choice is a template parameter, hoisted out of the store stream
                const auto reduce_dst_ptr = static_cast<combine_vec_t*>(master_token_buffer.get_base_ptr());
                if (nvlink_bypass and src_rank_idx != rank_idx)
                    combine_reduce_bulk<kHiddenVec, kUnrollFactor, kNumExpectedTopk, true>(
                        topk_slot_idx, reduce_dst_ptr, get_src_base);
                else
                    combine_reduce_bulk<kHiddenVec, kUnrollFactor, kNumExpectedTopk, false>(
                        topk_slot_idx, reduce_dst_ptr, get_src_base);
                __syncwarp();
            } else {
                // No local reduction, send all data (expanded send)
                #pragma unroll
                for (int k = 0; k < kNumTopk; ++ k) {
                    const auto slot_idx = ptx::exchange(stored_topk_slot_idx, k);
                    if (slot_idx >= 0) {
                        const auto src_token_ptr = math::advance_ptr<int4>(x, slot_idx * static_cast<int64_t>(kNumHiddenBytes));
                        const auto token_buffer = recv_buffer.get_rank_buffer(k).get_token_buffer(src_token_idx);
                        {
                            // PPU: bulk copy the payload global-to-global, no SMEM staging.
                            // Every top-k slot has its own source token, so there is nothing to
                            // broadcast here — just one read and one write per destination
                            if (nvlink_bypass) {
                                const auto dst_ptr = static_cast<int4*>(
                                    gin.get_sym_ptr<team_t>(token_buffer.get_base_ptr(), src_rank_idx));
                                if (src_rank_idx != rank_idx)
                                    ptx::bulk_copy_warp<int4, kBulkUnroll, true>(src_token_ptr, dst_ptr, kNumHiddenInt4, lane_idx);
                                else
                                    ptx::bulk_copy_warp<int4, kBulkUnroll, false>(src_token_ptr, dst_ptr, kNumHiddenInt4, lane_idx);
                            } else {
                                const auto send_token_buffer =
                                    send_buffer.get_rank_buffer(src_rank_idx).get_token_buffer(src_token_idx * kNumTopk + k);
                                ptx::bulk_copy_warp<int4, kBulkUnroll, false>(
                                    src_token_ptr, static_cast<int4*>(send_token_buffer.get_base_ptr()),
                                    kNumHiddenInt4, lane_idx);

                                // Make the send buffer globally visible before the RDMA read
                                ptx::tma_store_wait();
                                __syncwarp();

                                // Issue RDMA (only lane 0)
                                if (ptx::elect_one_sync())
                                    gin.put<team_t>(token_buffer.get_base_ptr(), send_token_buffer.get_base_ptr(),
                                                    kNumHiddenBytes, src_rank_idx);
                            }
                        }
                        __syncwarp();
                    }
                }
            }

            // Expanded inputs carry one weight per dispatch slot, ordinary inputs carry a row of top-k weights.
            if constexpr (layout::combine_has_topk_weights(kUseExpandedLayout, kAllowMultipleReduction, kHasTopkWeights)) {
                if constexpr (kIsScaleupNVLink and not kUseExpandedLayout and
                              kNumTopk > 0 and kNumTopk <= 32 and
                              kNumHiddenBytes % ptx::kNumBulkAlignBytes == 0) {
                    // Aligned hidden data leaves a separate padded tail slot for the 128B weight plane.
                    const uint32_t value = lane_idx < kNumTopk ?
                        __float_as_uint(__ldg(topk_weights + (i * kNumTopk + lane_idx))) : 0u;
                    auto* dst = reinterpret_cast<uint32_t*>(master_token_buffer.get_topk_weights_ptr());
                    if (nvlink_bypass and src_rank_idx != rank_idx)
                        __ppu_remote_store_bulk_volatile_b32(dst, value);
                    else
                        __ppu_global_store_bulk_volatile_b32(dst, value);
                } else if (topk_weights != nullptr and lane_idx < kNumTopk) {
                    float value = 0;
                    if constexpr (kUseExpandedLayout) {
                        if (stored_topk_slot_idx >= 0)
                            value = __ldg(topk_weights + stored_topk_slot_idx);
                    } else {
                        value = __ldg(topk_weights + (i * kNumTopk + lane_idx));
                    }
                    master_token_buffer.get_topk_weights_ptr()[lane_idx] = value;
                }
            }
            __syncwarp();

            // Issue RDMA send
            // NOTES: `kDoExpandedSend` mode has already issued
            if (not kDoExpandedSend and not nvlink_bypass) {
                ptx::tma_store_wait();
                __syncwarp();
                if (ptx::elect_one_sync()) {
                    const auto dst_ptr = recv_buffer.get_rank_buffer(kUseRankLayout ? rank_idx : src_topk_idx)
                        .get_token_buffer(src_token_idx).get_base_ptr();
                    gin.put<team_t>(dst_ptr, master_token_buffer.get_base_ptr(),
                                    master_token_buffer.get_num_bytes<false>(), src_rank_idx);
                }
            }
        }
    };
    if constexpr (kCanInterleaveSourcePeers) {
        // Use the same decision on every rank. Exactly twice the mean (or no work) falls back.
        int64_t total = 0;
        int max_rank_tokens = 0;
        for (int peer = lane_idx; peer < kNumRanks; peer += 32) {
            const int tokens = static_cast<int>(ptx::ld_volatile<int64_t>(rank_loads + peer));
            total += tokens;
            max_rank_tokens = max(max_rank_tokens, tokens);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            total += __shfl_xor_sync(0xffffffff, static_cast<long long>(total), offset);
            max_rank_tokens = max(max_rank_tokens, __shfl_xor_sync(0xffffffff, max_rank_tokens, offset));
        }
        // Make the warp-uniform decision explicit to keep both token loops in uniform control flow.
        const bool interleave = __all_sync(0xffffffff, static_cast<int64_t>(max_rank_tokens) * kNumRanks < 2 * total);
        if (interleave)
            process_tokens.template operator()<true>();
        else
            process_tokens.template operator()<false>();
    } else {
        process_tokens.template operator()<false>();
    }

    // Final barrier to ensure data arrival
    comm::gpu_barrier<kIsScaleupNVLink, 1, kNumRanks,
                      kNumSMs, kNumThreads, kNumQPs, kNumTimeoutCycles, comm::kCombineTag1, true, true, false>(
        gin, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);
}

}  // deep_ep::ep
