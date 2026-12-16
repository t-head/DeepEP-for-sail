#pragma once

#include <cstdint>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/layout/common/barrier.cuh>

namespace deep_ep::layout {

struct alignas(kNumRDMAAlignmentBytes) EngramWorkspace {
    static constexpr int kNumMaxLayers = 128;
    static constexpr int kNumMaxPeerContexts = 2048;

    BarrierSignals barrier;
    uint32_t issue_counters[kNumMaxLayers][kNumMaxPeerContexts];

    __forceinline__ __device__ __host__
    uint32_t* get_issue_counter_ptr(const int layer_idx, const int peer_context_idx) {
        return &issue_counters[layer_idx][peer_context_idx];
    }
};
EP_STATIC_ASSERT(sizeof(EngramWorkspace) <= kNumMaxSignalBytes, "Too many signals");

__forceinline__ __device__ __host__ constexpr int get_engram_tokens_per_tile(int tokens) {
    EP_UNIFIED_ASSERT(tokens >= 0);
    // Scale tile granularity smoothly so small and medium batches keep enough active
    // tiles across QPs and peer warps without a 32 -> 64 token parallelism cliff.
    if (tokens <= 32)
        return 1;
    if (tokens <= 128)
        return 4;
    if (tokens <= 512)
        return 16;
    return 32;
}

__forceinline__ __device__ __host__ constexpr bool is_valid_engram_tokens_per_tile(int tokens_per_tile) {
    return tokens_per_tile == 1 or tokens_per_tile == 4 or
           tokens_per_tile == 16 or tokens_per_tile == 32;
}

__forceinline__ __device__ __host__ constexpr int get_engram_token_tiles(int tokens) {
    EP_UNIFIED_ASSERT(tokens >= 0);
    const auto tile = get_engram_tokens_per_tile(tokens);
    return tokens / tile + (tokens % tile != 0);
}

__forceinline__ __device__ __host__ constexpr int get_engram_active_gin_contexts(int qps, int tokens) {
    EP_UNIFIED_ASSERT(qps > 0);
    const int tiles = get_engram_token_tiles(tokens);
    return qps < tiles ? qps : tiles;
}

struct EngramStorageSizes {
    int64_t recv_bytes, rdma_bytes, sf_bytes, gpu_bytes;
};

__forceinline__ __device__ __host__ constexpr EngramStorageSizes get_engram_storage_sizes(
    int layers, int64_t total_entries, int64_t hidden_bytes, int max_tokens,
    int entries_per_token, int rdma_ranks, int sf_packs) {
    EP_UNIFIED_ASSERT(layers > 0 and layers <= EngramWorkspace::kNumMaxLayers and total_entries > 0);
    EP_UNIFIED_ASSERT(hidden_bytes > 0 and hidden_bytes <= std::numeric_limits<int>::max() and
                      hidden_bytes % kNumRDMAAlignmentBytes == 0);
    EP_UNIFIED_ASSERT(max_tokens > 0 and entries_per_token > 0 and rdma_ranks > 0 and sf_packs >= 0);
    const auto entries_per_layer = math::checked_mul(max_tokens, entries_per_token);
    EP_UNIFIED_ASSERT(entries_per_layer <= std::numeric_limits<int>::max() and
                      "Engram request entry indices use a 32-bit field");
    const auto recv = math::checked_align(math::checked_mul(layers,
        math::checked_mul(entries_per_layer, hidden_bytes)), kNumAllocationAlignmentBytes);
    const auto rdma = math::checked_align(math::checked_mul(total_entries, hidden_bytes), kNumAllocationAlignmentBytes);
    const auto sf = math::checked_align(math::checked_mul(math::checked_mul(total_entries, rdma_ranks),
        math::checked_mul(sf_packs, sizeof(sf_pack_t))), kNumAllocationAlignmentBytes);
    return {recv, rdma, sf, math::checked_add(recv, sf)};
}

struct EngramSFLayout {
    int64_t token_stride, hidden_stride, layer_stride, num_columns;
};

__forceinline__ __device__ __host__ constexpr EngramSFLayout get_engram_sf_layout(
    int tokens, int entries_per_token, int sf_packs, bool column_major) {
    EP_UNIFIED_ASSERT(tokens >= 0 and entries_per_token > 0 and sf_packs > 0);
    const auto columns = math::checked_mul(entries_per_token, sf_packs);
    const auto hidden_stride = column_major ? math::checked_align(tokens, kNumAlignedSFPacks) : 1;
    return {column_major ? 1 : columns, hidden_stride,
            math::checked_mul(columns, column_major ? hidden_stride : tokens), columns};
}

struct EngramIssueWarpConfig {
    static constexpr int kMaxWarpsPerBlock = 32;
    static constexpr int kMaxCtaExclusiveWarpsPerPeerContext = 16;
    static constexpr int kMaxSharedWarpsPerPeerContext = 4;
    // Fast CTA-exclusive path targets up to 16 issue warps/SM (512 threads/SM) with 1 CTA/QP;
    // generic thread-level fallback (stock PCCL / TROCE / multi-segment) keeps <= 8 issue
    // warps/SM and <= 4 warps/QP across distinct SMs to avoid intra-CTA atomicCAS livelock.
    static constexpr int kPreferredCtaExclusiveWarpsPerSM = 16;
    static constexpr int kPreferredSharedWarpsPerSM = 8;

    int num_blocks;
    int num_issue_warps_per_sm;
    int warps_per_peer_context;
    bool cta_exclusive;
};

__forceinline__ __device__ __host__ constexpr int floor_pow2(int x) {
    int p = 1;
    while (p * 2 <= x)
        p *= 2;
    return p;
}

__forceinline__ __device__ __host__ constexpr EngramIssueWarpConfig get_engram_issue_warp_config(
    int num_sms, int num_peer_contexts, int num_sf_warps_per_sm,
    int num_qps = 1, int num_token_tiles = EngramIssueWarpConfig::kMaxCtaExclusiveWarpsPerPeerContext,
    bool allow_cta_exclusive = false) {
    EP_UNIFIED_ASSERT(num_sms > 0 and num_peer_contexts > 0 and
                      num_peer_contexts <= EngramWorkspace::kNumMaxPeerContexts);
    EP_UNIFIED_ASSERT(num_sf_warps_per_sm >= 0 and
                      num_sf_warps_per_sm < EngramIssueWarpConfig::kMaxWarpsPerBlock);
    EP_UNIFIED_ASSERT(num_qps > 0 and num_token_tiles >= 0);
    const int max_issue_warps_per_sm = EngramIssueWarpConfig::kMaxWarpsPerBlock - num_sf_warps_per_sm;
    const int min_issue_warps_per_sm = math::constexpr_ceil_div(num_peer_contexts, num_sms);
    EP_UNIFIED_ASSERT(min_issue_warps_per_sm <= max_issue_warps_per_sm);

    if (allow_cta_exclusive) {
        const int preferred_warps_per_sm =
            EngramIssueWarpConfig::kPreferredCtaExclusiveWarpsPerSM < max_issue_warps_per_sm
            ? EngramIssueWarpConfig::kPreferredCtaExclusiveWarpsPerSM : max_issue_warps_per_sm;
        const int preferred_total_issue_warps = num_sms * preferred_warps_per_sm;
        const int max_warps_per_qp =
            EngramIssueWarpConfig::kMaxCtaExclusiveWarpsPerPeerContext < max_issue_warps_per_sm
            ? EngramIssueWarpConfig::kMaxCtaExclusiveWarpsPerPeerContext : max_issue_warps_per_sm;
        const int hw_warps_per_qp = preferred_total_issue_warps / num_peer_contexts;
        const int max_tiles_per_qp = num_token_tiles > 0
            ? math::constexpr_ceil_div(num_token_tiles, num_qps) : 1;

        int raw_warps_per_qp = hw_warps_per_qp < max_tiles_per_qp ? hw_warps_per_qp : max_tiles_per_qp;
        if (raw_warps_per_qp < 1)
            raw_warps_per_qp = 1;
        else if (raw_warps_per_qp > max_warps_per_qp)
            raw_warps_per_qp = max_warps_per_qp;
        // Quantize to a power of two (1, 2, 4, 8, 16) to bound JIT specialization count.
        const int warps_per_peer_context = floor_pow2(raw_warps_per_qp);

        if (warps_per_peer_context >= 2 or num_peer_contexts <= num_sms) {
            const int num_blocks =
                (num_sf_warps_per_sm > 0 and num_peer_contexts < num_sms) ? num_sms : num_peer_contexts;
            return {num_blocks, warps_per_peer_context, warps_per_peer_context, true};
        }
        return {num_sms, min_issue_warps_per_sm, 1, false};
    }

    const int preferred_warps_per_sm =
        EngramIssueWarpConfig::kPreferredSharedWarpsPerSM < max_issue_warps_per_sm
        ? EngramIssueWarpConfig::kPreferredSharedWarpsPerSM : max_issue_warps_per_sm;
    const int preferred_total_issue_warps = num_sms * preferred_warps_per_sm;
    int warps_per_peer_context = preferred_total_issue_warps / num_peer_contexts;
    if (warps_per_peer_context < 1)
        warps_per_peer_context = 1;
    else if (warps_per_peer_context > EngramIssueWarpConfig::kMaxSharedWarpsPerPeerContext)
        warps_per_peer_context = EngramIssueWarpConfig::kMaxSharedWarpsPerPeerContext;

    const int num_issue_warps_per_sm = math::constexpr_ceil_div(
        num_peer_contexts * warps_per_peer_context, num_sms);
    EP_UNIFIED_ASSERT(num_issue_warps_per_sm >= min_issue_warps_per_sm and
                      num_issue_warps_per_sm <= max_issue_warps_per_sm);
    return {num_sms, num_issue_warps_per_sm, warps_per_peer_context, false};
}

__forceinline__ __device__ __host__ constexpr int constexpr_gcd(int a, int b) {
    while (b != 0) {
        const int r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// Map (sm_idx, warp_idx) to a global issue warp index in [0, num_active_issue_warps).
// When gcd(kNumSMs, kNumPeerContexts) > 1 (e.g. power-of-two SM counts), striding by
// kNumSMs alone aliases multiple warps on the same SM onto the same QP; rotating each
// QP-warp wave by its wave index is an exact bijection that spreads warps on every SM
// across distinct QPs with zero extra arithmetic when kNumSMs and kNumPeerContexts are coprime.
template <int kNumSMs, int kNumPeerContexts>
__forceinline__ __device__ __host__ constexpr int map_engram_issue_warp_idx(
    int sm_idx, int warp_idx, int num_active_issue_warps) {
    const int raw_idx = warp_idx * kNumSMs + sm_idx;
    if (raw_idx >= num_active_issue_warps)
        return raw_idx;
    if constexpr (constexpr_gcd(kNumSMs, kNumPeerContexts) > 1) {
        const int qp_warp = raw_idx / kNumPeerContexts;
        const int peer_ctx = (raw_idx % kNumPeerContexts + qp_warp) % kNumPeerContexts;
        return qp_warp * kNumPeerContexts + peer_ctx;
    }
    return raw_idx;
}

// Choose the smallest power-of-two warp-aligned block size covering all active QPs
// (clamped to max_threads_per_block) to minimize SM occupancy during wait polling
// while keeping the JIT specialization count bounded.
__forceinline__ __device__ __host__ constexpr int get_engram_wait_threads(
    int num_active_peer_contexts, int max_threads_per_block) {
    EP_UNIFIED_ASSERT(num_active_peer_contexts > 0 and max_threads_per_block >= 32);
    int threads = 32;
    while (threads < num_active_peer_contexts and threads * 2 <= max_threads_per_block)
        threads *= 2;
    return threads;
}

// Issue warps interleave contexts within each peer's round-robin token-tile assignment.
template <int kNumRDMAPeers, int kNumGinContexts, int kNumIssueWarps>
struct EngramIssueWarpLayout {
    int rdma_peer_idx, gin_context_idx, peer_context_idx;
    int num_peer_context_warps, peer_warp_idx, num_peer_warps;

    __forceinline__ __device__ __host__ constexpr explicit EngramIssueWarpLayout(int issue_warp_idx) {
        EP_STATIC_ASSERT(kNumRDMAPeers > 0 and kNumGinContexts > 0, "Invalid peer/context counts");
        constexpr int kNumPeerContexts = kNumRDMAPeers * kNumGinContexts;
        EP_STATIC_ASSERT(kNumIssueWarps >= kNumPeerContexts, "Every peer/context needs an issue warp");
        EP_UNIFIED_ASSERT(issue_warp_idx >= 0 and issue_warp_idx < kNumIssueWarps);
        peer_context_idx = issue_warp_idx % kNumPeerContexts;
        rdma_peer_idx = peer_context_idx % kNumRDMAPeers;
        gin_context_idx = peer_context_idx / kNumRDMAPeers;
        num_peer_context_warps = math::constexpr_ceil_div(kNumIssueWarps - peer_context_idx, kNumPeerContexts);
        peer_warp_idx = issue_warp_idx / kNumRDMAPeers;
        num_peer_warps = math::constexpr_ceil_div(kNumIssueWarps - rdma_peer_idx, kNumRDMAPeers);
    }

    __forceinline__ __device__ __host__ constexpr int get_num_active_peer_context_warps(int token_tiles) const {
        const auto token_warps = gin_context_idx < token_tiles ?
            math::constexpr_ceil_div(token_tiles - gin_context_idx, kNumGinContexts) : 0;
        return token_warps < num_peer_context_warps ? token_warps : num_peer_context_warps;
    }
};

// The Engram buffer layout.
// The PPU segment gives each layer a fixed-size region in one receive buffer:
//   [layer 0: num_max_tokens * num_entries_per_token entries] ... [layer (L - 1): ...]
// Each rank's CPU/PPU RDMA storage shard packs the per-layer storages back-to-back:
//   [layer 0: entries of layer 0] ... [layer (L - 1): entries of layer (L - 1)]
template <int kNumRanks, int kNumSFShards, int kHiddenBytes, int kEntriesPerToken, int... kEntriesPack>
struct EngramLayout {
    EP_STATIC_ASSERT(kNumRanks > 0 and kNumSFShards > 0 and kNumRanks % kNumSFShards == 0, "Invalid SF shards");
    EP_STATIC_ASSERT(kEntriesPerToken > 0 and sizeof...(kEntriesPack) > 0, "Invalid Engram dimensions");
    static constexpr int kNumRanksTotal = kNumRanks;
    static constexpr int kNumLayers = sizeof...(kEntriesPack);
    static constexpr int kNumSFOwnersPerShard = kNumRanks / kNumSFShards;
    static constexpr int kNumHiddenBytes = kHiddenBytes;
    static constexpr int kNumEntriesPerToken = kEntriesPerToken;

    __forceinline__ __device__ __host__ static constexpr bool is_valid_global_idx(int layer_idx, int global_idx) {
        return global_idx >= -1 and static_cast<int64_t>(global_idx) <
               static_cast<int64_t>(kNumRanks) * get_num_entries(layer_idx);
    }

    __forceinline__ __device__ __host__
    static constexpr int get_num_entries(const int& layer_idx) {
        constexpr int kNumEntriesPerLayer[kNumLayers] = {kEntriesPack...};
        return kNumEntriesPerLayer[layer_idx];
    }

    __forceinline__ __device__ __host__
    static constexpr int64_t get_num_prefix_entries(const int& layer_idx) {
        int64_t num_prefix_entries = 0;
        for (int i = 0; i < layer_idx; ++ i)
            num_prefix_entries += get_num_entries(i);
        return num_prefix_entries;
    }

    __forceinline__ __device__ __host__
    static constexpr int64_t get_storage_byte_offset(const int& layer_idx, const int& entry_idx) {
        return (get_num_prefix_entries(layer_idx) + entry_idx) * kNumHiddenBytes;
    }

    __forceinline__ __device__ __host__
    static constexpr int64_t get_recv_byte_offset(const int& layer_idx, const int& entry_idx, const int& num_max_tokens) {
        return (static_cast<int64_t>(layer_idx) * kNumEntriesPerToken * num_max_tokens + entry_idx) * kNumHiddenBytes;
    }

    __forceinline__ __device__ __host__
    static constexpr int64_t get_num_sf_rows_per_shard(const int& layer_idx) {
        return static_cast<int64_t>(kNumSFOwnersPerShard) * get_num_entries(layer_idx);
    }

    __forceinline__ __device__ __host__
    static constexpr int64_t get_sf_row_idx(const int& layer_idx, const int& global_idx) {
        return kNumSFOwnersPerShard * get_num_prefix_entries(layer_idx) +
               global_idx % get_num_sf_rows_per_shard(layer_idx);
    }

    __forceinline__ __device__ __host__
    static constexpr int get_sf_shard_idx(const int& layer_idx, const int& global_idx) {
        return static_cast<int>(global_idx / get_num_sf_rows_per_shard(layer_idx));
    }
};

}  // namespace deep_ep::layout
