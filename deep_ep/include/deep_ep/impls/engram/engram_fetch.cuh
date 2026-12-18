#pragma once

#include <hggc/atomic>
#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/engram/workspace.cuh>


namespace deep_ep::engram {

using layout::EngramIssueWarpLayout;

template <int kNumSMs, int kNumQPs,
          int kNumSFWarpsPerSM, int kNumIssueWarpsPerSM,
          bool kUseCtaExclusive,
          bool kFastGroupOnly,
          int kTokensPerTile,
          typename engram_layout_t,
          int kNumSFPacks,
          int kNumMaxTokens,
          int kNumRDMAPeers,
          int kNumRanksPerRDMAPeer,
          int kFlushDepth,
          int64_t kNumTimeoutCycles,
          int kNumSFWarps = kNumSMs * kNumSFWarpsPerSM,
          int kNumThreads = (kNumSFWarpsPerSM + kNumIssueWarpsPerSM) * 32,
          int kMinBlocksPerSM = (kNumThreads <= 256) ? 2 : 1>
__global__ void __launch_bounds__(kNumThreads, kMinBlocksPerSM)
engram_fetch_impl(
    const pcclDevComm_t pccl_dev_comm,
    const pcclWindow_t pccl_window,
    const pcclWindow_t* storage_windows,
    void* fetched,
    void* workspace_ptr,
    int* indices,
    pcclGinRequest_t* last_gin_requests,
    const sf_pack_t* sf_shards,
    sf_pack_t* fetched_sf,
    const int64_t sf_token_stride,
    const int64_t sf_hidden_stride,
    const int64_t sf_layer_stride,
    const int num_tokens
) {
    constexpr int kWarpSize = 32;
    constexpr int kNumLayers = engram_layout_t::kNumLayers;
    constexpr int kNumEntriesPerToken = engram_layout_t::kNumEntriesPerToken;
    constexpr int kEntriesPerTile = kTokensPerTile * kNumEntriesPerToken;
    constexpr int kNumRoundsPerTile = math::constexpr_ceil_div(kEntriesPerTile, kWarpSize);
    constexpr int kPrimeDoorbellThreshold = kWarpSize;
    constexpr int kSteadyDoorbellBatchCap = 256 * kWarpSize;

    // Keep per-SM pending-ring SMEM <= 32 KB across all cluster scales (8..1024+ peers)
    // while giving low/medium warp-per-SM regimes enough headroom for multi-strip groups
    // (up to 256 WQEs) plus one 128-entry `int4` scan round without overflow.
#ifdef PCCL_GIN_HAS_GET_GROUP_WARP
    constexpr int kPendingCap = (kNumIssueWarpsPerSM <= 8) ? 512
                              : ((kNumIssueWarpsPerSM <= 16) ? 256 : 128);
    constexpr int kDrainBatchCap = 8 * kWarpSize;
#else
    constexpr int kPendingCap = (kNumIssueWarpsPerSM <= 16) ? 256 : 128;
    constexpr int kDrainBatchCap = kWarpSize;
#endif
    // Vectorize index scanning with 128-bit `int4` loads (4 entries/lane = up to 128 entries/round)
    // whenever a tile exceeds one warp and is 4-entry aligned, and the ring can absorb a round.
    constexpr bool kUseInt4Scan =
        (kEntriesPerTile > kWarpSize) and ((kEntriesPerTile % 4) == 0) and (kPendingCap >= 256);
    constexpr int kMaxScanAdd = kUseInt4Scan ? (4 * kWarpSize) : kWarpSize;

    EP_STATIC_ASSERT(layout::is_valid_engram_tokens_per_tile(kTokensPerTile), "Invalid token tile");
    EP_STATIC_ASSERT((kPendingCap & (kPendingCap - 1)) == 0 and kPendingCap >= 2 * kWarpSize,
                     "Pending ring capacity must be a power of two >= 64");
    EP_STATIC_ASSERT(static_cast<int64_t>(kTokensPerTile) * kNumEntriesPerToken <=
                     std::numeric_limits<int>::max(), "Engram tile entry index overflow");
    EP_STATIC_ASSERT(static_cast<int64_t>(kNumMaxTokens) * kNumEntriesPerToken <=
                     std::numeric_limits<int>::max(), "Engram request entry index overflow");

    const auto sm_idx = static_cast<int>(blockIdx.x);
    const auto warp_idx = static_cast<int>(threadIdx.x >> 5);
    const auto lane_idx = ptx::get_lane_idx();

    constexpr int kNumPeerContexts = kNumRDMAPeers * kNumQPs;
    EP_STATIC_ASSERT(not kUseCtaExclusive or kNumIssueWarpsPerSM >= 1,
                     "CTA-exclusive mode requires >= 1 issue warp per CTA");

    // Size per-warp pending-request SMEM dynamically to the tile footprint while keeping
    // total SMEM per SM <= 48 KB across all cluster scales (1x8, 2x8, 4x8, 8x8..1024+).
    constexpr int kCtasPerSM = math::constexpr_ceil_div(kNumPeerContexts, kNumSMs);
    constexpr int kMaxWarpEntriesBudget = (6144 / kCtasPerSM) / kNumIssueWarpsPerSM;
    constexpr int kDesiredCtaWarpCap =
        kEntriesPerTile < (4 * kWarpSize) ? (4 * kWarpSize) : kEntriesPerTile;
    constexpr int kCtaWarpCap = kUseCtaExclusive
        ? (kDesiredCtaWarpCap < kMaxWarpEntriesBudget ? kDesiredCtaWarpCap : kMaxWarpEntriesBudget)
        : kPendingCap;
    __shared__ uint64_t pending_requests[kNumIssueWarpsPerSM][kCtaWarpCap];

    if (warp_idx < kNumIssueWarpsPerSM) {
    if constexpr (kUseCtaExclusive) {
            if (sm_idx >= kNumPeerContexts)
                return;

            const int peer_context_idx = sm_idx;
            const int rdma_peer_idx = peer_context_idx % kNumRDMAPeers;
            const int gin_context_idx = peer_context_idx / kNumRDMAPeers;
            const int num_token_tiles = math::constexpr_ceil_div(num_tokens, kTokensPerTile);
            if (gin_context_idx >= num_token_tiles)
                return;

            const int num_qp_tiles = math::constexpr_ceil_div(num_token_tiles - gin_context_idx, kNumQPs);
            const int rdma_peer_rank = rdma_peer_idx * kNumRanksPerRDMAPeer;
            const int tid = static_cast<int>(threadIdx.x);

            constexpr int kWaveRoundStep = kUseInt4Scan ? 4 : 1;
            constexpr int kWaveMaxAddPerRound = kUseInt4Scan ? (4 * kWarpSize) : kWarpSize;
            constexpr bool kTileFitsInWarpBuf = (kEntriesPerTile <= kCtaWarpCap);
            constexpr int kWavesPerDrain = kTileFitsInWarpBuf
                ? ((kCtaWarpCap / kEntriesPerTile) >= 1 ? (kCtaWarpCap / kEntriesPerTile) : 1)
                : 1;
            constexpr int kRoundsPerSubCheck = kTileFitsInWarpBuf
                ? kNumRoundsPerTile
                : ((kCtaWarpCap >= 3 * kWaveMaxAddPerRound)
                    ? (2 * kWaveRoundStep)
                    : kWaveRoundStep);
            constexpr int kSubMaxAdd = (kRoundsPerSubCheck / kWaveRoundStep) * kWaveMaxAddPerRound;
            constexpr int kSubDrainThreshold = kCtaWarpCap - kSubMaxAdd;
            EP_STATIC_ASSERT(kTileFitsInWarpBuf or kSubDrainThreshold >= 0,
                             "CTA per-warp buffer must hold at least one scan check block");

            constexpr int kCtaMaxChunk = (kFlushDepth / 2) < 2048
                ? ((kFlushDepth / 2) >= kWarpSize ? (kFlushDepth / 2) : kWarpSize)
                : 2048;
            constexpr int kCtaSafeFlushThreshold =
                kFlushDepth > kCtaMaxChunk ? (kFlushDepth - kCtaMaxChunk) : 1;
            constexpr int kCtaDoorbellThreshold =
                kSteadyDoorbellBatchCap < kCtaSafeFlushThreshold
                    ? kSteadyDoorbellBatchCap : kCtaSafeFlushThreshold;
            constexpr int kCtaPrimeDoorbellThreshold =
                kPrimeDoorbellThreshold < kCtaDoorbellThreshold
                    ? kPrimeDoorbellThreshold : kCtaDoorbellThreshold;

            const auto sync_issue_cta = []() {
                if constexpr (kNumIssueWarpsPerSM == 1) {
                    __syncwarp();
                } else if constexpr (kNumSFWarpsPerSM == 0) {
                    __syncthreads();
                } else {
                    ptx::named_barrier_unaligned<kNumIssueWarpsPerSM * kWarpSize>(1);
                }
            };

#ifdef PCCL_GIN_HAS_GET_GROUP_EXCLUSIVE
            constexpr bool kEffectiveFastGroupOnly = kFastGroupOnly;
            __shared__ pcclGinGetGroupWarpState smem_group_state;
#else
            constexpr bool kEffectiveFastGroupOnly = false;
#endif
            __shared__ int smem_warp_counts[kNumIssueWarpsPerSM];
            __shared__ int smem_warp_offsets[kNumIssueWarpsPerSM];
            __shared__ int smem_total_count;
            __shared__ uint32_t smem_need_drain;
            __shared__ uint64_t smem_fetched_base_sym_offset;

            auto* warp_pending_requests = pending_requests[warp_idx];
            pcclWindow_t single_storage_window{};
            if constexpr (kNumRanksPerRDMAPeer == 1)
                single_storage_window = storage_windows[0];

            // On the host-verified fast exclusive path, only tid 0 constructs PCCLGin
            // (freeing ~20+ VRegs/thread across all other warps in the CTA), and folds
            // `fetched_base_sym_offset` directly into `smem_group_state.localBaseOff`.
            if (tid == 0) {
                smem_need_drain = 0u;
                const auto gin0 = comm::PCCLGin(
                    pccl_dev_comm, pccl_window, gin_context_idx, PCCL_GIN_RESOURCE_SHARING_CTA);
                const uint64_t fetched_off = gin0.get_sym_offset(fetched);
                smem_fetched_base_sym_offset = fetched_off;
#ifdef PCCL_GIN_HAS_GET_GROUP_EXCLUSIVE
                const pcclWindow_t* remote_wnds =
                    (kNumRanksPerRDMAPeer == 1) ? &single_storage_window : storage_windows;
                const bool ok = gin0.get_group_warp_init<pcclTeamTagWorld>(
                    remote_wnds, kNumRanksPerRDMAPeer, pccl_window,
                    engram_layout_t::kNumHiddenBytes, rdma_peer_rank, &smem_group_state);
                if constexpr (kEffectiveFastGroupOnly) {
                    EP_DEVICE_ASSERT(ok);
                    smem_group_state.localBaseOff += fetched_off;
                }
#endif
            }
            sync_issue_cta();
            const uint64_t fetched_base_sym_offset =
                kEffectiveFastGroupOnly ? 0ull : smem_fetched_base_sym_offset;
#ifdef PCCL_GIN_HAS_GET_GROUP_EXCLUSIVE
            const bool use_group_fast_path = kEffectiveFastGroupOnly ? true : smem_group_state.fastPath;
#else
            constexpr bool use_group_fast_path = false;
#endif

            const auto num_entries = static_cast<int64_t>(num_tokens) * kNumEntriesPerToken;
            const uint32_t lower_lanes_mask = (1u << lane_idx) - 1u;

            #pragma unroll 1
            for (int layer_idx = 0; layer_idx < kNumLayers; ++layer_idx) {
                int num_unrung_requests = 0;
                bool rang_first_db = false;
                int my_count = 0;
                bool any_invalid_idx = false;

                const auto num_entries_per_rank = engram_layout_t::get_num_entries(layer_idx);
                const auto total_layer_entries =
                    static_cast<int64_t>(engram_layout_t::kNumRanksTotal) * num_entries_per_rank;
                const uint32_t valid_idx_limit =
                    (total_layer_entries > std::numeric_limits<int>::max())
                    ? 0x80000001u
                    : (static_cast<uint32_t>(total_layer_entries) + 1u);
                const auto peer_global_idx_begin =
                    static_cast<int64_t>(rdma_peer_idx) * kNumRanksPerRDMAPeer * num_entries_per_rank;
                const auto peer_global_idx_end =
                    static_cast<int64_t>(rdma_peer_idx + 1) * kNumRanksPerRDMAPeer * num_entries_per_rank;
                constexpr int64_t kInt32UpperBound =
                    static_cast<int64_t>(std::numeric_limits<int>::max()) + 1;
                const int64_t peer_begin_clamped =
                    peer_global_idx_begin < kInt32UpperBound ? peer_global_idx_begin : kInt32UpperBound;
                const int64_t peer_end_clamped =
                    peer_global_idx_end < kInt32UpperBound ? peer_global_idx_end : kInt32UpperBound;
                const uint32_t peer_begin_u32 = static_cast<uint32_t>(peer_begin_clamped);
                const uint32_t peer_len_u32 = static_cast<uint32_t>(peer_end_clamped - peer_begin_clamped);
                const auto layer_storage_base_bytes = engram_layout_t::get_storage_byte_offset(layer_idx, 0);
                const auto layer_recv_sym_base =
                    fetched_base_sym_offset + engram_layout_t::get_recv_byte_offset(layer_idx, 0, kNumMaxTokens);
                const int* layer_indices = indices + layer_idx * num_entries;
                const auto request_ptr = last_gin_requests + layer_idx * kNumPeerContexts + peer_context_idx;

                const auto decode_cta_req = [&](const int slot_idx,
                                                pcclWindow_t& src_window,
                                                int64_t& src_byte_offset,
                                                int64_t& dst_sym_offset) {
                    const uint64_t request = warp_pending_requests[slot_idx];
                    const uint32_t req_entry_idx = static_cast<uint32_t>(request);
                    const int64_t peer_local_idx = static_cast<int64_t>(request >> 32);
                    int64_t local_entry_idx;
                    if constexpr (kNumRanksPerRDMAPeer == 1) {
                        src_window = single_storage_window;
                        local_entry_idx = peer_local_idx;
                    } else {
                        const auto intra_peer_rank_idx = peer_local_idx / num_entries_per_rank;
                        local_entry_idx = peer_local_idx % num_entries_per_rank;
                        src_window = storage_windows[intra_peer_rank_idx];
                    }
                    src_byte_offset =
                        layer_storage_base_bytes + local_entry_idx * engram_layout_t::kNumHiddenBytes;
                    dst_sym_offset =
                        layer_recv_sym_base + static_cast<int64_t>(req_entry_idx) * engram_layout_t::kNumHiddenBytes;
                };

                // Drain all warps' SMEM pending requests into the exclusive QP.
                // When `counts_already_synced` is true, `smem_warp_counts` was already published
                // before the caller's barrier (fusing adaptive overflow check with Barrier #1).
                const auto cta_drain = [&](const bool is_layer_final, const bool counts_already_synced) {
                    if (not counts_already_synced) {
                        if (lane_idx == 0)
                            smem_warp_counts[warp_idx] = my_count;
                        sync_issue_cta();
                    }

                    if (tid == 0) {
                        int acc = 0;
                        #pragma unroll
                        for (int w = 0; w < kNumIssueWarpsPerSM; ++w) {
                            smem_warp_offsets[w] = acc;
                            acc += smem_warp_counts[w];
                        }
                        smem_total_count = acc;
#ifdef PCCL_GIN_HAS_GET_GROUP_EXCLUSIVE
                        if constexpr (kEffectiveFastGroupOnly) {
                            if (acc <= kCtaMaxChunk and (acc > 0 or is_layer_final)) {
                                comm::PCCLGin::get_group_exclusive_reserve(
                                    &smem_group_state, acc, is_layer_final);
                            }
                        }
#endif
                    }
                    sync_issue_cta();
                    if (tid == 0)
                        smem_need_drain = 0u;

                    const int total_count = smem_total_count;
                    const int warp_off = smem_warp_offsets[warp_idx];
                    if (total_count == 0 and not is_layer_final)
                        return;

#ifdef PCCL_GIN_HAS_GET_GROUP_EXCLUSIVE
                    if constexpr (kEffectiveFastGroupOnly) {
                        // Unified single-site prepare loop: handles both normal single-chunk
                        // drains (already reserved before Barrier #2) and extreme-skew multi-chunk
                        // drains with zero duplicated WQE-prep code and zero PCCLGin VRegs on non-0 threads.
                        int chunk_begin = 0;
                        #pragma unroll 1
                        while (chunk_begin < total_count or (is_layer_final and chunk_begin == 0)) {
                            const int rem = total_count - chunk_begin;
                            const int chunk_size = rem > kCtaMaxChunk ? kCtaMaxChunk : rem;
                            const int chunk_end = chunk_begin + chunk_size;
                            const bool chunk_final = is_layer_final and (chunk_end >= total_count);
                            if (total_count > kCtaMaxChunk) {
                                if (tid == 0) {
                                    comm::PCCLGin::get_group_exclusive_reserve(
                                        &smem_group_state, chunk_size, chunk_final);
                                }
                                sync_issue_cta();
                            }

                            const int lo = warp_off < chunk_begin ? (chunk_begin - warp_off) : 0;
                            const int hi = (warp_off + my_count) > chunk_end ? (chunk_end - warp_off) : my_count;
                            #pragma unroll 1
                            for (int i = lo + lane_idx; i < hi; i += kWarpSize) {
                                pcclWindow_t src_window{};
                                int64_t src_byte_offset = 0;
                                int64_t dst_sym_offset = 0;
                                decode_cta_req(i, src_window, src_byte_offset, dst_sym_offset);
                                comm::PCCLGin::get_group_prepare_fast(
                                    &smem_group_state, (warp_off + i) - chunk_begin,
                                    src_window, src_byte_offset, dst_sym_offset);
                            }
                            if (chunk_final and tid == 0)
                                comm::PCCLGin::get_group_exclusive_prepare_dump(&smem_group_state);

                            num_unrung_requests += chunk_size;
                            const int active_db_threshold =
                                (not rang_first_db) ? kCtaPrimeDoorbellThreshold : kCtaDoorbellThreshold;
                            const bool rings_doorbell =
                                (not chunk_final) and (num_unrung_requests >= active_db_threshold);
                            if (rings_doorbell) {
                                num_unrung_requests = 0;
                                rang_first_db = true;
                            }
                            if (rings_doorbell or chunk_final or chunk_end < total_count) {
                                sync_issue_cta();
                                if (tid == 0 and (rings_doorbell or chunk_final)) {
                                    comm::PCCLGin::get_group_exclusive_commit(
                                        &smem_group_state, rings_doorbell, chunk_final, request_ptr);
                                }
                            }
                            if (chunk_final)
                                break;
                            chunk_begin = chunk_end;
                        }
                    } else
#endif
                    {
                        const auto gin = comm::PCCLGin(
                            pccl_dev_comm, pccl_window, gin_context_idx, PCCL_GIN_RESOURCE_SHARING_CTA);
                        // Single-site fallback for stock PCCL, non-GDAKI backends, or multi-segment windows.
                        int chunk_begin = 0;
                        #pragma unroll 1
                        while (chunk_begin < total_count or (is_layer_final and chunk_begin == 0)) {
                            const int rem = total_count - chunk_begin;
                            const int chunk_size = rem > kCtaMaxChunk ? kCtaMaxChunk : rem;
                            const int chunk_end = chunk_begin + chunk_size;
                            const bool chunk_final = is_layer_final and (chunk_end >= total_count);
                            num_unrung_requests += chunk_size;
                            const int active_db_threshold =
                                (not rang_first_db) ? kCtaPrimeDoorbellThreshold : kCtaDoorbellThreshold;
                            const bool rings_doorbell =
                                (not chunk_final) and (chunk_size > 0) and (num_unrung_requests >= active_db_threshold);
                            if (rings_doorbell) {
                                num_unrung_requests = 0;
                                rang_first_db = true;
                            }
                            const int num_phases = (chunk_size == 0) ? 0 : (rings_doorbell ? 2 : 1);
                            #pragma unroll 1
                            for (int phase = 0; phase < num_phases; ++phase) {
                                const bool is_db_phase = rings_doorbell and (phase == 1);
                                const int p_begin = is_db_phase ? (chunk_end - 1) : chunk_begin;
                                const int p_end = is_db_phase ? chunk_end : (rings_doorbell ? (chunk_end - 1) : chunk_end);
                                if (is_db_phase)
                                    sync_issue_cta();
                                const int lo = warp_off < p_begin ? (p_begin - warp_off) : 0;
                                const int hi = (warp_off + my_count) > p_end ? (p_end - warp_off) : my_count;
                                #pragma unroll 1
                                for (int i = lo + lane_idx; i < hi; i += kWarpSize) {
                                    pcclWindow_t src_window{};
                                    int64_t src_byte_offset = 0;
                                    int64_t dst_sym_offset = 0;
                                    decode_cta_req(i, src_window, src_byte_offset, dst_sym_offset);
                                    const auto step_opts = is_db_phase
                                        ? pcclGinOptFlagsDefault : pcclGinOptFlagsAggregateRequests;
                                    gin.get<pcclTeamTagWorld, pcclCoopThread, pcclGin_SegmentMixed>(
                                        src_window, src_byte_offset,
                                        pccl_window, dst_sym_offset,
                                        engram_layout_t::kNumHiddenBytes,
                                        rdma_peer_rank,
                                        step_opts);
                                }
                            }
                            if (chunk_final) {
                                sync_issue_cta();
                                if (tid == 0)
                                    gin.flush_async<pcclTeamTagWorld, pcclCoopThread>(rdma_peer_rank, request_ptr);
                                break;
                            }
                            chunk_begin = chunk_end;
                        }
                    }
                    my_count = 0;
                };

                const auto scan_scalar_cta = [&](const int64_t first_entry_idx, const int round_idx) {
                    const auto entry_idx = first_entry_idx + static_cast<int64_t>(round_idx) * kWarpSize + lane_idx;
                    const bool in_tile = (kEntriesPerTile % kWarpSize == 0) or
                        round_idx * kWarpSize + lane_idx < kEntriesPerTile;
                    const int global_idx = (in_tile and entry_idx < num_entries)
                        ? __ldg(layer_indices + entry_idx)
                        : -1;
                    any_invalid_idx |= (static_cast<uint32_t>(global_idx) + 1u >= valid_idx_limit);
                    const uint32_t local_idx = static_cast<uint32_t>(global_idx) - peer_begin_u32;
                    const bool belongs_to_peer = (local_idx < peer_len_u32);
                    const auto peer_mask = __ballot_sync(0xffffffffu, belongs_to_peer);
                    if (belongs_to_peer) {
                        warp_pending_requests[my_count + __popc(peer_mask & lower_lanes_mask)] =
                            (static_cast<uint64_t>(local_idx) << 32) | static_cast<uint32_t>(entry_idx);
                    }
                    my_count += __popc(peer_mask);
                };

                int waves_since_drain = 0;
                for (int wave_base = 0; wave_base < num_qp_tiles; wave_base += kNumIssueWarpsPerSM) {
                    const int qp_tile = wave_base + warp_idx;
                    const bool warp_has_tile = (qp_tile < num_qp_tiles);
                    const bool is_last_wave = (wave_base + kNumIssueWarpsPerSM >= num_qp_tiles);
                    const int token_tile_idx = gin_context_idx + qp_tile * kNumQPs;
                    const int64_t first_entry_idx = static_cast<int64_t>(token_tile_idx) * kEntriesPerTile;

                    if constexpr (kTileFitsInWarpBuf) {
                        if (warp_has_tile) {
                            const bool aligned_tile = kUseInt4Scan and
                                (first_entry_idx + kEntriesPerTile <= num_entries) and
                                ((reinterpret_cast<uintptr_t>(layer_indices + first_entry_idx) & 15) == 0);
                            if constexpr (kUseInt4Scan) {
                                if (aligned_tile) {
                                    const auto load_int4_cta = [&](const int r_idx) -> int4 {
                                        const int t_off = r_idx * kWarpSize + lane_idx * 4;
                                        const bool active =
                                            (kEntriesPerTile % (4 * kWarpSize) == 0) or (t_off < kEntriesPerTile);
                                        const uint32_t base_e =
                                            static_cast<uint32_t>(first_entry_idx) + static_cast<uint32_t>(t_off);
                                        return active
                                            ? __ldg(reinterpret_cast<const int4*>(layer_indices + base_e))
                                            : make_int4(-1, -1, -1, -1);
                                    };
                                    int4 cur_vec = load_int4_cta(0);
                                    for (int round_idx = 0; round_idx < kNumRoundsPerTile; round_idx += 4) {
                                        const bool has_next = (round_idx + 4 < kNumRoundsPerTile);
                                        int4 next_vec{};
                                        if (has_next)
                                            next_vec = load_int4_cta(round_idx + 4);
                                        const uint32_t base_e =
                                            static_cast<uint32_t>(first_entry_idx) +
                                            static_cast<uint32_t>(round_idx * kWarpSize + lane_idx * 4);
                                        any_invalid_idx |= (
                                            (static_cast<uint32_t>(cur_vec.x) + 1u >= valid_idx_limit) |
                                            (static_cast<uint32_t>(cur_vec.y) + 1u >= valid_idx_limit) |
                                            (static_cast<uint32_t>(cur_vec.z) + 1u >= valid_idx_limit) |
                                            (static_cast<uint32_t>(cur_vec.w) + 1u >= valid_idx_limit));
                                        const uint32_t l0 = static_cast<uint32_t>(cur_vec.x) - peer_begin_u32;
                                        const uint32_t l1 = static_cast<uint32_t>(cur_vec.y) - peer_begin_u32;
                                        const uint32_t l2 = static_cast<uint32_t>(cur_vec.z) - peer_begin_u32;
                                        const uint32_t l3 = static_cast<uint32_t>(cur_vec.w) - peer_begin_u32;
                                        const bool m0 = (l0 < peer_len_u32);
                                        const bool m1 = (l1 < peer_len_u32);
                                        const bool m2 = (l2 < peer_len_u32);
                                        const bool m3 = (l3 < peer_len_u32);
                                        const uint32_t mask0 = __ballot_sync(0xffffffffu, m0);
                                        const uint32_t mask1 = __ballot_sync(0xffffffffu, m1);
                                        const uint32_t mask2 = __ballot_sync(0xffffffffu, m2);
                                        const uint32_t mask3 = __ballot_sync(0xffffffffu, m3);
                                        if ((mask0 | mask1 | mask2 | mask3) != 0u) {
                                            int write_base = my_count;
                                            if (mask0 != 0u) {
                                                if (m0)
                                                    warp_pending_requests[write_base + __popc(mask0 & lower_lanes_mask)] =
                                                        (static_cast<uint64_t>(l0) << 32) | base_e;
                                                write_base += __popc(mask0);
                                            }
                                            if (mask1 != 0u) {
                                                if (m1)
                                                    warp_pending_requests[write_base + __popc(mask1 & lower_lanes_mask)] =
                                                        (static_cast<uint64_t>(l1) << 32) | (base_e + 1u);
                                                write_base += __popc(mask1);
                                            }
                                            if (mask2 != 0u) {
                                                if (m2)
                                                    warp_pending_requests[write_base + __popc(mask2 & lower_lanes_mask)] =
                                                        (static_cast<uint64_t>(l2) << 32) | (base_e + 2u);
                                                write_base += __popc(mask2);
                                            }
                                            if (mask3 != 0u) {
                                                if (m3)
                                                    warp_pending_requests[write_base + __popc(mask3 & lower_lanes_mask)] =
                                                        (static_cast<uint64_t>(l3) << 32) | (base_e + 3u);
                                                write_base += __popc(mask3);
                                            }
                                            my_count = write_base;
                                        }
                                        cur_vec = next_vec;
                                    }
                                } else {
                                    for (int round_idx = 0; round_idx < kNumRoundsPerTile; ++round_idx)
                                        scan_scalar_cta(first_entry_idx, round_idx);
                                }
                            } else {
                                for (int round_idx = 0; round_idx < kNumRoundsPerTile; ++round_idx)
                                    scan_scalar_cta(first_entry_idx, round_idx);
                            }
                        }
                        ++waves_since_drain;
                        if (is_last_wave or waves_since_drain >= kWavesPerDrain) {
                            cta_drain(is_last_wave, false);
                            waves_since_drain = 0;
                        }
                    } else {
                        // Tile exceeds per-warp buffer cap (e.g. W=16 with tile=32):
                        // scan in sub-blocks and only trigger a full drain when any warp
                        // approaches `kCtaWarpCap` (or for the wave-0 prime doorbell / final layer flush).
                        for (int r_blk = 0; r_blk < kNumRoundsPerTile; r_blk += kRoundsPerSubCheck) {
                            const int r_end = (r_blk + kRoundsPerSubCheck < kNumRoundsPerTile)
                                ? (r_blk + kRoundsPerSubCheck) : kNumRoundsPerTile;
                            if (warp_has_tile) {
                                const bool aligned_tile = kUseInt4Scan and
                                    (first_entry_idx + kEntriesPerTile <= num_entries) and
                                    ((reinterpret_cast<uintptr_t>(layer_indices + first_entry_idx) & 15) == 0);
                                if constexpr (kUseInt4Scan) {
                                    if (aligned_tile) {
                                        const auto load_int4_sub = [&](const int r_idx) -> int4 {
                                            const int t_off = r_idx * kWarpSize + lane_idx * 4;
                                            const bool active =
                                                (kEntriesPerTile % (4 * kWarpSize) == 0) or (t_off < kEntriesPerTile);
                                            const uint32_t base_e =
                                                static_cast<uint32_t>(first_entry_idx) + static_cast<uint32_t>(t_off);
                                            return active
                                                ? __ldg(reinterpret_cast<const int4*>(layer_indices + base_e))
                                                : make_int4(-1, -1, -1, -1);
                                        };
                                        int4 cur_vec = load_int4_sub(r_blk);
                                        for (int round_idx = r_blk; round_idx < r_end; round_idx += 4) {
                                            const bool has_next = (round_idx + 4 < r_end);
                                            int4 next_vec{};
                                            if (has_next)
                                                next_vec = load_int4_sub(round_idx + 4);
                                            const uint32_t base_e =
                                                static_cast<uint32_t>(first_entry_idx) +
                                                static_cast<uint32_t>(round_idx * kWarpSize + lane_idx * 4);
                                            any_invalid_idx |= (
                                                (static_cast<uint32_t>(cur_vec.x) + 1u >= valid_idx_limit) |
                                                (static_cast<uint32_t>(cur_vec.y) + 1u >= valid_idx_limit) |
                                                (static_cast<uint32_t>(cur_vec.z) + 1u >= valid_idx_limit) |
                                                (static_cast<uint32_t>(cur_vec.w) + 1u >= valid_idx_limit));
                                            const uint32_t l0 = static_cast<uint32_t>(cur_vec.x) - peer_begin_u32;
                                            const uint32_t l1 = static_cast<uint32_t>(cur_vec.y) - peer_begin_u32;
                                            const uint32_t l2 = static_cast<uint32_t>(cur_vec.z) - peer_begin_u32;
                                            const uint32_t l3 = static_cast<uint32_t>(cur_vec.w) - peer_begin_u32;
                                            const bool m0 = (l0 < peer_len_u32);
                                            const bool m1 = (l1 < peer_len_u32);
                                            const bool m2 = (l2 < peer_len_u32);
                                            const bool m3 = (l3 < peer_len_u32);
                                            const uint32_t mask0 = __ballot_sync(0xffffffffu, m0);
                                            const uint32_t mask1 = __ballot_sync(0xffffffffu, m1);
                                            const uint32_t mask2 = __ballot_sync(0xffffffffu, m2);
                                            const uint32_t mask3 = __ballot_sync(0xffffffffu, m3);
                                            if ((mask0 | mask1 | mask2 | mask3) != 0u) {
                                                int write_base = my_count;
                                                if (mask0 != 0u) {
                                                    if (m0)
                                                        warp_pending_requests[write_base + __popc(mask0 & lower_lanes_mask)] =
                                                            (static_cast<uint64_t>(l0) << 32) | base_e;
                                                    write_base += __popc(mask0);
                                                }
                                                if (mask1 != 0u) {
                                                    if (m1)
                                                        warp_pending_requests[write_base + __popc(mask1 & lower_lanes_mask)] =
                                                            (static_cast<uint64_t>(l1) << 32) | (base_e + 1u);
                                                    write_base += __popc(mask1);
                                                }
                                                if (mask2 != 0u) {
                                                    if (m2)
                                                        warp_pending_requests[write_base + __popc(mask2 & lower_lanes_mask)] =
                                                            (static_cast<uint64_t>(l2) << 32) | (base_e + 2u);
                                                    write_base += __popc(mask2);
                                                }
                                                if (mask3 != 0u) {
                                                    if (m3)
                                                        warp_pending_requests[write_base + __popc(mask3 & lower_lanes_mask)] =
                                                            (static_cast<uint64_t>(l3) << 32) | (base_e + 3u);
                                                    write_base += __popc(mask3);
                                                }
                                                my_count = write_base;
                                            }
                                            cur_vec = next_vec;
                                        }
                                    } else {
                                        for (int round_idx = r_blk; round_idx < r_end; ++round_idx)
                                            scan_scalar_cta(first_entry_idx, round_idx);
                                    }
                                } else {
                                    for (int round_idx = r_blk; round_idx < r_end; ++round_idx)
                                        scan_scalar_cta(first_entry_idx, round_idx);
                                }
                            }
                            const bool sub_final = is_last_wave and (r_end >= kNumRoundsPerTile);
                            const bool prime_wave_end = (not rang_first_db) and (r_end >= kNumRoundsPerTile);
                            if (lane_idx == 0) {
                                smem_warp_counts[warp_idx] = my_count;
                                if (my_count > kSubDrainThreshold)
                                    smem_need_drain = 1u;
                            }
                            sync_issue_cta();
                            if (sub_final or prime_wave_end or smem_need_drain != 0u) {
                                cta_drain(sub_final, true);
                            }
                        }
                    }
                }

                EP_DEVICE_ASSERT(not any_invalid_idx);
            }
    } else {
        // Multi-SM shared-QP fallback (stock PCCL / TROCE / multi-segment) or large-cluster
        // multi-QP-per-CTA path (warps_per_peer_context == 1).
        constexpr auto kFallbackConfig = layout::get_engram_issue_warp_config(
            kNumSMs, kNumPeerContexts, kNumSFWarpsPerSM,
            kNumQPs, layout::EngramIssueWarpConfig::kMaxCtaExclusiveWarpsPerPeerContext,
            kFastGroupOnly);
        EP_STATIC_ASSERT(kNumIssueWarpsPerSM == kFallbackConfig.num_issue_warps_per_sm,
                         "Mismatched fallback issue warps per SM");
        constexpr int kWarpsPerPeerContext = kFallbackConfig.warps_per_peer_context;
        constexpr int kNumActiveIssueWarps = kWarpsPerPeerContext * kNumPeerContexts;
        constexpr int kMaxFlushThreshold = kFlushDepth >= kWarpsPerPeerContext
            ? kFlushDepth / kWarpsPerPeerContext : 1;

        // Derive deadlock-safe multi-warp-strip drain batch size:
        //   1) kDrainBatchSize + kMaxScanAdd <= kPendingCap (ring never overflows)
        //   2) kDrainBatchSize <= kMaxFlushThreshold / 2 (so unrung + batch <= kMaxFlushThreshold
        //      across all warps sharing a QP even under 100% single-peer skew)
        constexpr int kMaxRingDrainBatch = ((kPendingCap - kMaxScanAdd) / kWarpSize) * kWarpSize;
        constexpr int kMaxQpDrainBatch = (kMaxFlushThreshold >= 2 * kWarpSize)
            ? (((kMaxFlushThreshold / 2) / kWarpSize) * kWarpSize)
            : kWarpSize;
        constexpr int kMinRingQpBatch =
            kMaxRingDrainBatch < kMaxQpDrainBatch ? kMaxRingDrainBatch : kMaxQpDrainBatch;
        constexpr int kDrainBatchSize =
            kDrainBatchCap < kMinRingQpBatch ? kDrainBatchCap : kMinRingQpBatch;
        EP_STATIC_ASSERT(kDrainBatchSize >= kWarpSize and (kDrainBatchSize % kWarpSize) == 0,
                         "Drain batch size must be a positive multiple of warp size");
        EP_STATIC_ASSERT(kDrainBatchSize + kMaxScanAdd <= kPendingCap,
                         "Pending ring must absorb one scan round on top of carried entries");

        constexpr int kSafeFlushThreshold =
            kMaxFlushThreshold > kDrainBatchSize ? (kMaxFlushThreshold - kDrainBatchSize) : 1;
        constexpr int kFallbackDoorbellCap = 32 * kWarpSize;
        constexpr int kDoorbellThreshold =
            kFallbackDoorbellCap < kSafeFlushThreshold ? kFallbackDoorbellCap : kSafeFlushThreshold;
        constexpr int kEffectivePrimeDoorbellThreshold =
            kPrimeDoorbellThreshold < kDoorbellThreshold ? kPrimeDoorbellThreshold : kDoorbellThreshold;

        // Spread warps evenly across SMs while avoiding same-SM QP collisions when
        // gcd(kNumSMs, kNumPeerContexts) > 1.
        const auto issue_warp_idx = layout::map_engram_issue_warp_idx<kNumSMs, kNumPeerContexts>(
            sm_idx, warp_idx, kNumActiveIssueWarps);
        if (issue_warp_idx >= kNumActiveIssueWarps)
            return;

        const auto num_token_tiles = math::constexpr_ceil_div(num_tokens, kTokensPerTile);
        const auto issue_layout = EngramIssueWarpLayout<
            kNumRDMAPeers, kNumQPs, kNumActiveIssueWarps>(issue_warp_idx);
        if (issue_layout.peer_warp_idx >= num_token_tiles)
            return;

        const auto num_active_peer_context_warps =
            issue_layout.get_num_active_peer_context_warps(num_token_tiles);
        const auto rdma_peer_rank = issue_layout.rdma_peer_idx * kNumRanksPerRDMAPeer;
#if defined(PCCL_GIN_HAS_GET_GROUP_WARP) || defined(PCCL_GIN_HAS_GET_BATCH_WARP)
        constexpr auto kSharingMode = (kWarpsPerPeerContext == 1)
            ? PCCL_GIN_RESOURCE_SHARING_THREAD : PCCL_GIN_RESOURCE_SHARING_GPU;
#else
        constexpr auto kSharingMode = PCCL_GIN_RESOURCE_SHARING_GPU;
#endif
        const auto gin = comm::PCCLGin(
            pccl_dev_comm, pccl_window, issue_layout.gin_context_idx, kSharingMode);
        auto& workspace = *static_cast<layout::EngramWorkspace*>(workspace_ptr);
        auto* warp_pending_requests = pending_requests[warp_idx];
        const auto fetched_base_sym_offset = gin.get_sym_offset(fetched);
        pcclWindow_t single_storage_window{};
        if constexpr (kNumRanksPerRDMAPeer == 1)
            single_storage_window = storage_windows[0];

#ifdef PCCL_GIN_HAS_GET_GROUP_WARP
        constexpr bool kMultiQpFastGroupOnly = kFastGroupOnly;
        // Hoist kernel-invariant QP/window/key metadata once before the layer loop.
        pcclGinGetGroupWarpState group_state;
        const pcclWindow_t* remote_wnds =
            (kNumRanksPerRDMAPeer == 1) ? &single_storage_window : storage_windows;
        const bool use_group_fast_path = gin.get_group_warp_init<pcclTeamTagWorld>(
            remote_wnds, kNumRanksPerRDMAPeer, pccl_window,
            engram_layout_t::kNumHiddenBytes, rdma_peer_rank, &group_state);
        if constexpr (kMultiQpFastGroupOnly)
            EP_DEVICE_ASSERT(use_group_fast_path);
#endif

        // Defer waiting on the previous layer's barrier reset until this warp needs to touch
        // the shared QP in the next layer, overlapping Layer L+1 index scanning with Layer L's
        // `flush_async` submission.
        uint32_t* pending_prev_layer_counter = nullptr;
        const auto wait_prev_layer_if_needed = [&]() {
            if constexpr (kWarpsPerPeerContext > 1) {
                if (pending_prev_layer_counter != nullptr) {
                    if (ptx::elect_one_sync()) {
                        comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                            if (ptx::ld_volatile<uint32_t>(pending_prev_layer_counter) == 0)
                                return true;

                            if (is_last_check) {
                                printf("DeepEP Engram issue barrier timeout, peer: %d, "
                                       "gin context: %d\n",
                                       issue_layout.rdma_peer_idx, issue_layout.gin_context_idx);
                            }
                            return false;
                        });
                    }
                    __syncwarp();
                    pending_prev_layer_counter = nullptr;
                }
            }
        };

        const auto num_entries = static_cast<int64_t>(num_tokens) * kNumEntriesPerToken;
        #pragma unroll 1
        for (int layer_idx = 0; layer_idx < kNumLayers; ++ layer_idx) {
            int num_unrung_requests = 0;
            bool rang_first_db = false;
            int num_pending_requests = 0;
            int pending_head = 0;
            bool any_invalid_idx = false;
            const auto num_entries_per_rank = engram_layout_t::get_num_entries(layer_idx);
            const auto total_layer_entries =
                static_cast<int64_t>(engram_layout_t::kNumRanksTotal) * num_entries_per_rank;
            const uint32_t valid_idx_limit =
                (total_layer_entries > std::numeric_limits<int>::max())
                ? 0x80000001u
                : (static_cast<uint32_t>(total_layer_entries) + 1u);
            const auto peer_global_idx_begin =
                static_cast<int64_t>(issue_layout.rdma_peer_idx) * kNumRanksPerRDMAPeer * num_entries_per_rank;
            const auto peer_global_idx_end =
                static_cast<int64_t>(issue_layout.rdma_peer_idx + 1) * kNumRanksPerRDMAPeer * num_entries_per_rank;
            constexpr int64_t kInt32UpperBound = static_cast<int64_t>(std::numeric_limits<int>::max()) + 1;
            const int64_t peer_begin_clamped =
                peer_global_idx_begin < kInt32UpperBound ? peer_global_idx_begin : kInt32UpperBound;
            const int64_t peer_end_clamped =
                peer_global_idx_end < kInt32UpperBound ? peer_global_idx_end : kInt32UpperBound;
            const uint32_t peer_begin_u32 = static_cast<uint32_t>(peer_begin_clamped);
            const uint32_t peer_len_u32 = static_cast<uint32_t>(peer_end_clamped - peer_begin_clamped);
            const auto layer_storage_base_bytes = engram_layout_t::get_storage_byte_offset(layer_idx, 0);
            const auto layer_recv_sym_base =
                fetched_base_sym_offset + engram_layout_t::get_recv_byte_offset(layer_idx, 0, kNumMaxTokens);
            const int* layer_indices = indices + layer_idx * num_entries;

            const auto drain_pending = [&](const bool is_last_round) {
                if (not (num_pending_requests >= kDrainBatchSize or
                         (is_last_round and num_pending_requests > 0)))
                    return;

                // Ensure all lanes' prior SMEM writes into `warp_pending_requests` are visible
                // and previous layer's `flush_async` has completed before touching this QP.
                __syncwarp();
                wait_prev_layer_if_needed();

                #pragma unroll 1
                while (num_pending_requests >= kDrainBatchSize or
                       (is_last_round and num_pending_requests > 0)) {
                    const int batch_size =
                        num_pending_requests >= kDrainBatchSize ? kDrainBatchSize : num_pending_requests;
                    const bool is_last_batch = is_last_round and (num_pending_requests <= kDrainBatchSize);
                    num_unrung_requests += batch_size;
                    // Every layer ends with `gin.flush_async` which submits the QP doorbell
                    // on all backends, so omit the redundant `is_last_batch` doorbell. Prime
                    // the NIC early on the first warp of each QP once a full batch is ready,
                    // then use the coarse steady-state doorbell cadence.
                    const int active_db_threshold =
                        (not rang_first_db and issue_layout.peer_warp_idx < kNumQPs)
                        ? kEffectivePrimeDoorbellThreshold : kDoorbellThreshold;
                    const bool rings_doorbell =
                        (not is_last_batch) and (num_unrung_requests >= active_db_threshold);
                    if (rings_doorbell) {
                        num_unrung_requests = 0;
                        rang_first_db = true;
                    }

                    const auto decode_request = [&](const int ordinal,
                                                    pcclWindow_t& src_window,
                                                    int64_t& src_byte_offset,
                                                    int64_t& dst_sym_offset) {
                        const int slot_idx = (pending_head + ordinal) & (kPendingCap - 1);
                        const uint64_t request = warp_pending_requests[slot_idx];
                        const uint32_t req_entry_idx = static_cast<uint32_t>(request);
                        const int64_t peer_local_idx = static_cast<int64_t>(request >> 32);
                        int64_t local_entry_idx;
                        if constexpr (kNumRanksPerRDMAPeer == 1) {
                            src_window = single_storage_window;
                            local_entry_idx = peer_local_idx;
                        } else {
                            const auto intra_peer_rank_idx = peer_local_idx / num_entries_per_rank;
                            local_entry_idx = peer_local_idx % num_entries_per_rank;
                            src_window = storage_windows[intra_peer_rank_idx];
                        }
                        src_byte_offset =
                            layer_storage_base_bytes + local_entry_idx * engram_layout_t::kNumHiddenBytes;
                        dst_sym_offset =
                            layer_recv_sym_base + static_cast<int64_t>(req_entry_idx) * engram_layout_t::kNumHiddenBytes;
                    };

#ifdef PCCL_GIN_HAS_GET_GROUP_WARP
                    const auto options = rings_doorbell
                        ? pcclGinOptFlagsDefault : pcclGinOptFlagsAggregateRequests;
                    if constexpr (kMultiQpFastGroupOnly) {
                        gin.get_group_warp_begin(&group_state, batch_size, options);
                        #pragma unroll 1
                        for (int off = 0; off < batch_size; off += kWarpSize) {
                            const int ordinal = off + lane_idx;
                            if (ordinal < batch_size) {
                                pcclWindow_t src_window{};
                                int64_t src_byte_offset = 0;
                                int64_t dst_sym_offset = 0;
                                decode_request(ordinal, src_window, src_byte_offset, dst_sym_offset);
                                gin.get_group_warp_prepare(
                                    &group_state, ordinal,
                                    src_window, src_byte_offset,
                                    pccl_window, dst_sym_offset,
                                    engram_layout_t::kNumHiddenBytes);
                            }
                        }
                        gin.get_group_warp_commit(&group_state);
                    } else if (use_group_fast_path) {
                        gin.get_group_warp_begin(&group_state, batch_size, options);
                        #pragma unroll 1
                        for (int off = 0; off < batch_size; off += kWarpSize) {
                            const int ordinal = off + lane_idx;
                            if (ordinal < batch_size) {
                                pcclWindow_t src_window{};
                                int64_t src_byte_offset = 0;
                                int64_t dst_sym_offset = 0;
                                decode_request(ordinal, src_window, src_byte_offset, dst_sym_offset);
                                gin.get_group_warp_prepare(
                                    &group_state, ordinal,
                                    src_window, src_byte_offset,
                                    pccl_window, dst_sym_offset,
                                    engram_layout_t::kNumHiddenBytes);
                            }
                        }
                        gin.get_group_warp_commit(&group_state);
                    } else {
                        // Fallback for non-GDAKI backends or multi-segment windows.
                        const int num_aggregated = rings_doorbell ? batch_size - 1 : batch_size;
                        int step_begin = 0;
                        #pragma unroll 1
                        while (step_begin < batch_size) {
                            const bool is_doorbell_step = rings_doorbell and (step_begin == num_aggregated);
                            const int step_end = is_doorbell_step
                                ? batch_size
                                : ((step_begin + kWarpSize < num_aggregated) ? (step_begin + kWarpSize) : num_aggregated);
                            const int ordinal = step_begin + lane_idx;
                            if (ordinal < step_end) {
                                pcclWindow_t src_window{};
                                int64_t src_byte_offset = 0;
                                int64_t dst_sym_offset = 0;
                                decode_request(ordinal, src_window, src_byte_offset, dst_sym_offset);
                                const auto step_opts = is_doorbell_step
                                    ? pcclGinOptFlagsDefault : pcclGinOptFlagsAggregateRequests;
                                gin.get<pcclTeamTagWorld, pcclCoopThread, pcclGin_SegmentMixed>(
                                    src_window, src_byte_offset,
                                    pccl_window, dst_sym_offset,
                                    engram_layout_t::kNumHiddenBytes,
                                    rdma_peer_rank,
                                    step_opts);
                            }
                            __syncwarp();
                            step_begin = step_end;
                        }
                    }
#elif defined(PCCL_GIN_HAS_GET_BATCH_WARP)
                    pcclWindow_t src_window{};
                    int64_t src_byte_offset = 0;
                    int64_t dst_sym_offset = 0;
                    if (lane_idx < batch_size)
                        decode_request(lane_idx, src_window, src_byte_offset, dst_sym_offset);
                    const auto options = rings_doorbell
                        ? pcclGinOptFlagsDefault : pcclGinOptFlagsAggregateRequests;
                    gin.get_batch_warp<pcclTeamTagWorld, pcclGin_SegmentMixed>(
                        batch_size,
                        src_window, src_byte_offset,
                        pccl_window, dst_sym_offset,
                        engram_layout_t::kNumHiddenBytes,
                        rdma_peer_rank,
                        options);
#else
                    // Keep a single gin.get call site inside this <=2-step loop (do not
                    // split into two sites) to prevent double-inlining register spills:
                    //   1) lanes [0, batch_size - 1) post with AggregateRequests in parallel
                    //   2) lane 0 posts the final request with Default to ring MMIO once
                    const int num_aggregated = rings_doorbell ? batch_size - 1 : batch_size;
                    int step_begin = 0;
                    #pragma unroll 1
                    while (step_begin < batch_size) {
                        const bool is_doorbell_step = rings_doorbell and (step_begin == num_aggregated);
                        const int step_end = is_doorbell_step ? batch_size : num_aggregated;
                        const int ordinal = step_begin + lane_idx;
                        if (ordinal < step_end) {
                            pcclWindow_t src_window{};
                            int64_t src_byte_offset = 0;
                            int64_t dst_sym_offset = 0;
                            decode_request(ordinal, src_window, src_byte_offset, dst_sym_offset);
                            const auto options = is_doorbell_step
                                ? pcclGinOptFlagsDefault : pcclGinOptFlagsAggregateRequests;
                            gin.get<pcclTeamTagWorld, pcclCoopThread, pcclGin_SegmentMixed>(
                                src_window, src_byte_offset,
                                pccl_window, dst_sym_offset,
                                engram_layout_t::kNumHiddenBytes,
                                rdma_peer_rank,
                                options);
                        }
                        __syncwarp();
                        step_begin = step_end;
                    }
#endif

                    pending_head = (pending_head + batch_size) & (kPendingCap - 1);
                    num_pending_requests -= batch_size;
                }
            };

            const uint32_t lower_lanes_mask = (1u << lane_idx) - 1u;
            const auto scan_scalar_round = [&](const int64_t first_entry_idx, const int round_idx) {
                const auto entry_idx = first_entry_idx + static_cast<int64_t>(round_idx) * kWarpSize + lane_idx;
                const bool in_tile = (kEntriesPerTile % kWarpSize == 0) or
                    round_idx * kWarpSize + lane_idx < kEntriesPerTile;
                const int global_idx = (in_tile and entry_idx < num_entries)
                    ? __ldg(layer_indices + entry_idx)
                    : -1;
                any_invalid_idx |= (static_cast<uint32_t>(global_idx) + 1u >= valid_idx_limit);
                const uint32_t local_idx = static_cast<uint32_t>(global_idx) - peer_begin_u32;
                const bool belongs_to_peer = (local_idx < peer_len_u32);
                const auto peer_mask = __ballot_sync(0xffffffffu, belongs_to_peer);
                if (belongs_to_peer) {
                    const auto pending_idx =
                        (pending_head + num_pending_requests +
                         __popc(peer_mask & lower_lanes_mask)) &
                        (kPendingCap - 1);
                    warp_pending_requests[pending_idx] =
                        (static_cast<uint64_t>(local_idx) << 32) | static_cast<uint32_t>(entry_idx);
                }
                num_pending_requests += __popc(peer_mask);
            };

            for (int token_tile_idx = issue_layout.peer_warp_idx;
                 token_tile_idx < num_token_tiles;
                 token_tile_idx += issue_layout.num_peer_warps) {
                const auto first_entry_idx = static_cast<int64_t>(token_tile_idx) * kEntriesPerTile;
                const bool is_last_tile = token_tile_idx + issue_layout.num_peer_warps >= num_token_tiles;
                const bool aligned_tile = kUseInt4Scan and
                    (first_entry_idx + kEntriesPerTile <= num_entries) and
                    ((reinterpret_cast<uintptr_t>(layer_indices + first_entry_idx) & 15) == 0);
                const int round_step = kUseInt4Scan ? (aligned_tile ? 4 : 1) : 1;

                // Software-pipeline the next `int4` load ahead of ballot compaction so L2
                // load latency overlaps with ALU and SMEM stores without warp-shuffle stalls.
                const auto load_int4_round = [&](const int r_idx) -> int4 {
                    const int t_off = r_idx * kWarpSize + lane_idx * 4;
                    const bool active =
                        (kEntriesPerTile % (4 * kWarpSize) == 0) or (t_off < kEntriesPerTile);
                    const uint32_t base_e =
                        static_cast<uint32_t>(first_entry_idx) + static_cast<uint32_t>(t_off);
                    return active
                        ? __ldg(reinterpret_cast<const int4*>(layer_indices + base_e))
                        : make_int4(-1, -1, -1, -1);
                };

                int4 cur_vec{};
                if constexpr (kUseInt4Scan) {
                    if (aligned_tile)
                        cur_vec = load_int4_round(0);
                }

                for (int round_idx = 0; round_idx < kNumRoundsPerTile; round_idx += round_step) {
                    const bool is_last_round = is_last_tile and (round_idx + round_step >= kNumRoundsPerTile);
                    if constexpr (kUseInt4Scan) {
                        if (aligned_tile) {
                            const bool has_next_vec = (round_idx + 4 < kNumRoundsPerTile);
                            int4 next_vec{};
                            if (has_next_vec)
                                next_vec = load_int4_round(round_idx + 4);

                            const uint32_t base_e =
                                static_cast<uint32_t>(first_entry_idx) +
                                static_cast<uint32_t>(round_idx * kWarpSize + lane_idx * 4);
                            any_invalid_idx |= (
                                (static_cast<uint32_t>(cur_vec.x) + 1u >= valid_idx_limit) |
                                (static_cast<uint32_t>(cur_vec.y) + 1u >= valid_idx_limit) |
                                (static_cast<uint32_t>(cur_vec.z) + 1u >= valid_idx_limit) |
                                (static_cast<uint32_t>(cur_vec.w) + 1u >= valid_idx_limit));
                            const uint32_t l0 = static_cast<uint32_t>(cur_vec.x) - peer_begin_u32;
                            const uint32_t l1 = static_cast<uint32_t>(cur_vec.y) - peer_begin_u32;
                            const uint32_t l2 = static_cast<uint32_t>(cur_vec.z) - peer_begin_u32;
                            const uint32_t l3 = static_cast<uint32_t>(cur_vec.w) - peer_begin_u32;
                            const bool m0 = (l0 < peer_len_u32);
                            const bool m1 = (l1 < peer_len_u32);
                            const bool m2 = (l2 < peer_len_u32);
                            const bool m3 = (l3 < peer_len_u32);
                            const uint32_t mask0 = __ballot_sync(0xffffffffu, m0);
                            const uint32_t mask1 = __ballot_sync(0xffffffffu, m1);
                            const uint32_t mask2 = __ballot_sync(0xffffffffu, m2);
                            const uint32_t mask3 = __ballot_sync(0xffffffffu, m3);
                            if ((mask0 | mask1 | mask2 | mask3) != 0u) {
                                int write_base = pending_head + num_pending_requests;
                                if (mask0 != 0u) {
                                    if (m0) {
                                        warp_pending_requests[(write_base + __popc(mask0 & lower_lanes_mask)) & (kPendingCap - 1)] =
                                            (static_cast<uint64_t>(l0) << 32) | base_e;
                                    }
                                    write_base += __popc(mask0);
                                }
                                if (mask1 != 0u) {
                                    if (m1) {
                                        warp_pending_requests[(write_base + __popc(mask1 & lower_lanes_mask)) & (kPendingCap - 1)] =
                                            (static_cast<uint64_t>(l1) << 32) | (base_e + 1u);
                                    }
                                    write_base += __popc(mask1);
                                }
                                if (mask2 != 0u) {
                                    if (m2) {
                                        warp_pending_requests[(write_base + __popc(mask2 & lower_lanes_mask)) & (kPendingCap - 1)] =
                                            (static_cast<uint64_t>(l2) << 32) | (base_e + 2u);
                                    }
                                    write_base += __popc(mask2);
                                }
                                if (mask3 != 0u) {
                                    if (m3) {
                                        warp_pending_requests[(write_base + __popc(mask3 & lower_lanes_mask)) & (kPendingCap - 1)] =
                                            (static_cast<uint64_t>(l3) << 32) | (base_e + 3u);
                                    }
                                    write_base += __popc(mask3);
                                }
                                num_pending_requests = write_base - pending_head;
                            }
                            cur_vec = next_vec;
                        } else {
                            scan_scalar_round(first_entry_idx, round_idx);
                        }
                    } else {
                        scan_scalar_round(first_entry_idx, round_idx);
                    }

                    drain_pending(is_last_round);
                }
            }

            EP_DEVICE_ASSERT(not any_invalid_idx);

            // Handle 0-match layers where this warp never entered `drain_pending`.
            wait_prev_layer_if_needed();

            uint32_t* next_pending_counter = nullptr;
            if (ptx::elect_one_sync()) {
                const auto request_ptr =
                    last_gin_requests + layer_idx * kNumPeerContexts + issue_layout.peer_context_idx;
#ifdef PCCL_GIN_HAS_OPT_EXCLUSIVE
                constexpr int kExclusiveFlushOpt = pcclGinOptFlagsExclusive;
#else
                constexpr int kExclusiveFlushOpt = 0;
#endif
                // Keep `if constexpr` separate from the runtime check so single-warp-per-QP
                // large-scale builds compile away the barrier and timeout printf stack frame.
                if constexpr (kWarpsPerPeerContext == 1) {
                    gin.flush_async<pcclTeamTagWorld, pcclCoopThread>(rdma_peer_rank, request_ptr);
                } else if (num_active_peer_context_warps == 1) {
                    gin.flush_async<pcclTeamTagWorld, pcclCoopThread>(
                        rdma_peer_rank, request_ptr, kExclusiveFlushOpt);
                } else {
                    auto* issue_counter = workspace.get_issue_counter_ptr(
                        layer_idx, issue_layout.peer_context_idx);
                    hggc::atomic_ref<uint32_t, hggc::thread_scope_device> num_arrivals(*issue_counter);

                    // Publish this issue warp's QP state updates within this PPU. The last warp
                    // alone acquires all earlier arrivals at device scope, holds exclusive QP
                    // ownership across `gin.flush_async`, and then releases the counter.
                    const auto arrival_idx = num_arrivals.fetch_add(1, hggc::memory_order_release);
                    if (arrival_idx + 1 == num_active_peer_context_warps) {
                        hggc::atomic_thread_fence(hggc::memory_order_acquire, hggc::thread_scope_device);
                        gin.flush_async<pcclTeamTagWorld, pcclCoopThread>(
                            rdma_peer_rank, request_ptr, kExclusiveFlushOpt);
                        ptx::st_relaxed_sys(issue_counter, 0u);
                    } else if (layer_idx + 1 < kNumLayers) {
                        next_pending_counter = issue_counter;
                    }
                }
            }
            if constexpr (kWarpsPerPeerContext > 1) {
                if (layer_idx + 1 < kNumLayers) {
                    const uintptr_t ctr_bits = __shfl_sync(
                        0xffffffffu, reinterpret_cast<uintptr_t>(next_pending_counter), 0);
                    pending_prev_layer_counter = reinterpret_cast<uint32_t*>(ctr_bits);
                }
            }
        }
    }
    } else if constexpr (kNumSFPacks > 0) {
        if (sm_idx >= kNumSMs)
            return;
        constexpr int kNumPacksPerVec = sizeof(uint64_t) / sizeof(sf_pack_t);
        constexpr int kNumVecs = kNumSFPacks / kNumPacksPerVec;

        const auto sf_warp_idx = sm_idx * kNumSFWarpsPerSM + warp_idx - kNumIssueWarpsPerSM;
        const auto num_entries = static_cast<int64_t>(num_tokens) * kNumEntriesPerToken;
        const auto gin = comm::PCCLGin(pccl_dev_comm, pccl_window);

        const auto copy_sf_entry = [&](const int layer_idx, const int64_t entry_idx) {
            const auto global_idx = __ldg(indices + layer_idx * num_entries + entry_idx);
            EP_DEVICE_ASSERT(engram_layout_t::is_valid_global_idx(layer_idx, global_idx));
            if (global_idx < 0)
                return;

            const auto sf_row_idx = engram_layout_t::get_sf_row_idx(layer_idx, global_idx);
            const auto sf_shard_idx = engram_layout_t::get_sf_shard_idx(layer_idx, global_idx);
            const auto* sf_shard = gin.get_sym_ptr<pcclTeamTagLsa>(const_cast<sf_pack_t*>(sf_shards), sf_shard_idx);
            const auto* src = sf_shard + sf_row_idx * kNumSFPacks;
            auto* dst = fetched_sf + static_cast<int64_t>(layer_idx) * sf_layer_stride +
                static_cast<int64_t>(entry_idx / kNumEntriesPerToken) * sf_token_stride +
                static_cast<int64_t>(entry_idx % kNumEntriesPerToken) * kNumSFPacks * sf_hidden_stride;
            if constexpr (kNumSFPacks % kNumPacksPerVec == 0) {
                uint64_t values[kNumVecs];
                #pragma unroll
                for (int i = 0; i < kNumVecs; ++ i)
                    values[i] = __ldg(reinterpret_cast<const uint64_t*>(src) + i);
                #pragma unroll
                for (int i = 0; i < kNumVecs; ++ i) {
                    #pragma unroll
                    for (int j = 0; j < kNumPacksPerVec; ++ j)
                        dst[(i * kNumPacksPerVec + j) * sf_hidden_stride] = reinterpret_cast<const sf_pack_t*>(&values[i])[j];
                }
            } else {
                sf_pack_t values[kNumSFPacks];
                #pragma unroll
                for (int i = 0; i < kNumSFPacks; ++ i)
                    values[i].ue8m0x4 = __ldg(&src[i].ue8m0x4);
                #pragma unroll
                for (int i = 0; i < kNumSFPacks; ++ i)
                    dst[i * sf_hidden_stride] = values[i];
            }
        };

        #pragma unroll
        for (int layer_idx = 0; layer_idx < kNumLayers; ++layer_idx) {
            const auto num_token_tiles = math::constexpr_ceil_div(num_tokens, kWarpSize);
            for (int64_t i = sf_warp_idx; i < static_cast<int64_t>(kNumEntriesPerToken) * num_token_tiles; i += kNumSFWarps) {
                const auto entry_slot_idx = i / num_token_tiles;
                const auto token_tile_idx = i % num_token_tiles;
                const auto token_idx = token_tile_idx * kWarpSize + lane_idx;
                if (token_idx < num_tokens)
                    copy_sf_entry(layer_idx, token_idx * kNumEntriesPerToken + entry_slot_idx);
            }
        }
    }
}

}  // namespace deep_ep::engram
