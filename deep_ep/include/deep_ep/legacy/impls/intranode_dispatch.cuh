#pragma once

// Pure device kernel: intranode dispatch

#include <deep_ep/legacy/common/configs.cuh>
#include <deep_ep/legacy/common/buffer.cuh>
#include <deep_ep/legacy/common/utils.cuh>
#include <cstdint>
#include <limits>

namespace deep_ep::legacy::intranode {

// ---------------------------------------------------------------------------
// Compile-time warp<->rank tiling lives in `common/utils.cuh` as
// `RankWarpTiling<kNumRanks, kNumThreads>` because the combine kernel needs the
// exact same partitioning. See the comment there for the two regimes; in short:
//   * num_warps >= kNumRanks -> warps_per_rank > 1, ranks_per_warp == 1
//   * num_warps <  kNumRanks -> warps_per_rank == 1, ranks_per_warp  > 1
// ---------------------------------------------------------------------------

// Pair senders only for supported configurations below 32 ranks; EP2/4/8/16 use
// 16/8/4/4 warps per pair. Ranks 32 and above send independently. Receivers and
// combine keep using RankWarpTiling.
template <int kNumRanks, int kNumThreads>
struct DispatchPairTiling {
    static constexpr bool enabled = kNumRanks >= 2 and kNumRanks < 32 and
            (kNumRanks & (kNumRanks - 1)) == 0 and kNumThreads == (kNumRanks >= 16 ? 1024 : 512);
    static constexpr int num_pairs = kNumRanks / 2;
    static constexpr int warps_per_pair = num_pairs > 0 ? (kNumThreads / 32) / num_pairs : 0;
    static constexpr int threads_per_pair = 32 * warps_per_pair;
    static constexpr bool cooperative = enabled and warps_per_pair > 1;
    EP_STATIC_ASSERT(not enabled or num_pairs * threads_per_pair == kNumThreads,
                     "Pairs must partition the block");
    EP_STATIC_ASSERT(not cooperative or num_pairs <= 16,
                     "Cooperative pairs must fit the named barriers");
};

// ---------------------------------------------------------------------------
// Grouped view of one (channel, rank-slot) queue inside a peer buffer, shared
// by both regimes. Built with the EXACT same pointer chain as the original
// in-loop code, so the layouts always match.
// ---------------------------------------------------------------------------
template <typename scale_t>
struct ChannelQueue {
    Buffer<int> start_offset, end_offset, head_idx, tail_idx;
    Buffer<int4> x;
    Buffer<int> src_idx;
    Buffer<int64_t> topk_idx;
    Buffer<float> topk_weights;
    Buffer<scale_t> x_scales;
};

template <int kNumRanks, typename scale_t>
__device__ __forceinline__ ChannelQueue<scale_t>
make_channel_queue(void* base_ptr, int num_channels_total, int channel_rank_offset,
                   int num_recv_buffer_tokens, int hidden_int4, int num_topk, int num_scales) {
    ChannelQueue<scale_t> q;
    auto ptr = reinterpret_cast<void*>(static_cast<int8_t*>(base_ptr) + kNumRanks * kNumRanks * sizeof(int));
    q.start_offset = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
    q.end_offset = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
    q.head_idx = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
    q.tail_idx = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
    ALIGN_PTR_512B(ptr);
    // NOTES: `Buffer` counts elements and bytes in 64-bit, but the products below are
    // formed BEFORE the call, so they need 64-bit operands too. The `x` element count
    // still fits an `int` today (226M at 64 ranks), only its byte count did not -- these
    // casts keep that true as `hidden` / `num_recv_buffer_tokens` grow.
    const int64_t total = num_channels_total, slot = channel_rank_offset;
    q.x = Buffer<int4>(ptr, total * num_recv_buffer_tokens * hidden_int4, slot * num_recv_buffer_tokens * hidden_int4);
    q.src_idx = Buffer<int>(ptr, total * num_recv_buffer_tokens, slot * num_recv_buffer_tokens);
    q.topk_idx = Buffer<int64_t>(ptr, total * num_recv_buffer_tokens * num_topk, slot * num_recv_buffer_tokens * num_topk);
    q.topk_weights = Buffer<float>(ptr, total * num_recv_buffer_tokens * num_topk, slot * num_recv_buffer_tokens * num_topk);
    q.x_scales = Buffer<scale_t>(ptr, total * num_recv_buffer_tokens * num_scales, slot * num_recv_buffer_tokens * num_scales);
    return q;
}

// ---------------------------------------------------------------------------
// Kernel-wide invariants, collected ONCE at kernel entry and passed to the
// shared helpers below (used by both the blocking and the non-blocking regimes).
// ---------------------------------------------------------------------------
template <typename scale_t>
struct DispatchContext {
    // Sender-side views
    const int4* x;
    const int64_t* topk_idx;
    const float* topk_weights;
    const scale_t* x_scales;
    const bool* is_token_in_rank;
    int* send_head;
    // Receiver-side views
    int4* recv_x;
    int* recv_src_idx;
    int64_t* recv_topk_idx;
    float* recv_topk_weights;
    scale_t* recv_x_scales;
    // Shapes and strides
    int rank;
    int hidden_int4, num_topk, num_scales, num_experts_per_rank;
    int scale_token_stride, scale_hidden_stride;
    int recv_scale_token_stride, recv_scale_hidden_stride;
    int num_max_send_tokens, num_recv_buffer_tokens;
};

// Send offset by `-value - 1`, e.g. 0 -> -1, 1 -> -2
// NOTES: this is for distinguishing zero tokens
template <typename kScaleType>
__device__ __forceinline__ void send_channel_offsets(ChannelQueue<kScaleType>& queue, const int* channel_prefix_matrix,
                                                     int responsible_rank, int num_channels, int responsible_channel) {
    int value = responsible_channel > 0 ? channel_prefix_matrix[responsible_rank * num_channels + responsible_channel - 1] : 0;
    st_relaxed_sys_global(queue.start_offset.buffer(), -value - 1);
    value = channel_prefix_matrix[responsible_rank * num_channels + responsible_channel];
    st_relaxed_sys_global(queue.end_offset.buffer(), -value - 1);
}

// Capacity and performance policy of the ordered route lists lives here; the capacity
// is a shared-memory budget, not the ring capacity. Shapes beyond the capacity or with
// unproven benefit fall back to the original scan path without changing the protocol.
struct DispatchRouteListPolicy {
    using Mask = unsigned;
    using TokenOffset = uint16_t;
    static constexpr int kTokensPerMask = WARP_SIZE;
    static constexpr int kMaxChannelTokens = 512;
    static constexpr int kMaxTokensPerPeer = 128;
    static constexpr int kMaxWindows = kMaxChannelTokens / kTokensPerMask;
    // Preprocessing no longer pays off once EP32 BF16 rows reach 16 KiB; EP64 BF16 does not use the list.
    static constexpr int kBf16RowBytesLimit = 16 * 1024;

    static_assert(kTokensPerMask == std::numeric_limits<Mask>::digits, "A mask must cover one warp of tokens");
    static_assert(kMaxChannelTokens % kTokensPerMask == 0, "Route windows must cover the channel capacity");
    static_assert(kMaxChannelTokens - 1 <= std::numeric_limits<TokenOffset>::max(), "Token offsets must fit the list");

    template <int kNumRanks, int kNumThreads, int kBatchScales>
    static constexpr bool supports() {
        // kBatchScales: -1 selects generic metadata, 0 no scale, and 1 a single scale per token.
        return RankWarpTiling<kNumRanks, kNumThreads>::warps_per_rank == 1 and
                ((kNumRanks == 32 and kBatchScales >= 0) or (kNumRanks == 64 and kBatchScales == 1));
    }

    template <int kBatchScales>
    __device__ __forceinline__ static bool accepts(int channel_tokens, int hidden_int4) {
        return channel_tokens <= kMaxChannelTokens and
                (kBatchScales != 0 or hidden_int4 < kBf16RowBytesLimit / static_cast<int>(sizeof(int4)));
    }
};

// Read-only list view of an entire channel; `token_base` maps list offsets back to source token ids.
// A null `tokens` means fallback, so callers never pass around interdependent pointers, counts, and base.
struct DispatchRouteLists {
    const DispatchRouteListPolicy::TokenOffset* tokens = nullptr;
    const int* counts = nullptr;
    int token_base = 0;
};

// Build only while all sender threads participate; never call it after sending or waiting on credits.
// If any destination exceeds the list capacity, the whole sender block falls back together so no
// thread can skip a barrier.
template <int kNumRanks, int kNumThreads, int kBatchScales, typename kScaleType>
__device__ __forceinline__ DispatchRouteLists build_dispatch_route_lists(
        const DispatchContext<kScaleType>& ctx, int token_begin, int token_end) {
    using Policy = DispatchRouteListPolicy;
    DispatchRouteLists lists;
    if constexpr (Policy::supports<kNumRanks, kNumThreads, kBatchScales>()) {
        __shared__ Policy::Mask route_masks[Policy::kMaxWindows * kNumRanks];
        __shared__ int window_prefix[Policy::kMaxWindows * kNumRanks];
        __shared__ Policy::TokenOffset ordered_tokens[Policy::kMaxTokensPerPeer * kNumRanks];
        __shared__ int peer_counts[kNumRanks];
        __shared__ int all_peers_fit;
        // The counts address and the token base are channel invariants; a non-null `tokens` marks a successful build.
        lists.counts = peer_counts;
        lists.token_base = token_begin;
        if (Policy::accepts<kBatchScales>(token_end - token_begin, ctx.hidden_int4)) {
            const int thread_id = static_cast<int>(threadIdx.x);
            const int lane_id = get_lane_id(), warp_id = thread_id / WARP_SIZE;
            const int windows = ceil_div(token_end - token_begin, Policy::kTokensPerMask);

            // 1. Lanes map to consecutive destination ranks; read routing per source-token row and build the window bitmaps.
            if (thread_id == 0)
                all_peers_fit = 1;
            for (int window = warp_id; window < windows; window += kNumThreads / WARP_SIZE) {
                #pragma unroll
                for (int group = 0; group < kNumRanks / WARP_SIZE; ++group) {
                    const int peer = group * WARP_SIZE + lane_id;
                    Policy::Mask mask = 0;
                    #pragma unroll 1
                    for (int offset = 0; offset < Policy::kTokensPerMask; ++offset) {
                        const int token = token_begin + window * Policy::kTokensPerMask + offset;
                        if (token < token_end)
                            mask |= static_cast<Policy::Mask>(ctx.is_token_in_rank[static_cast<int64_t>(token) * kNumRanks + peer]) << offset;
                    }
                    route_masks[window * kNumRanks + peer] = mask;
                }
            }
            __syncthreads();

            // 2. Accumulate window counts per destination to obtain absolute queue ordinals and validate the list capacity.
            if (thread_id < kNumRanks) {
                int count = 0;
                for (int window = 0; window < windows; ++window) {
                    const int index = window * kNumRanks + thread_id;
                    window_prefix[index] = count;
                    count += __popc(route_masks[index]);
                }
                peer_counts[thread_id] = count;
                if (count > Policy::kMaxTokensPerPeer)
                    atomicExch(&all_peers_fit, 0);
            }
            __syncthreads();
            if (all_peers_fit != 0) {
                // 3. Write send_head in one merged pass and build the ordered list by queue ordinal; src_idx is still written at send time.
                const int entries = (token_end - token_begin) * kNumRanks;
                for (int index = thread_id; index < entries; index += kNumThreads) {
                    const int relative = index / kNumRanks, peer = index % kNumRanks;
                    const int window = relative / Policy::kTokensPerMask;
                    // Token offsets are non-negative; the unsigned remainder avoids sign-correction modulo instructions.
                    const int offset = static_cast<unsigned>(relative) % Policy::kTokensPerMask;
                    const int window_index = window * kNumRanks + peer;
                    const Policy::Mask mask = route_masks[window_index];
                    const bool selected = (mask & (Policy::Mask{1} << offset)) != 0;
                    const Policy::Mask earlier_tokens = mask & ((Policy::Mask{1} << offset) - 1);
                    const int head = selected ? window_prefix[window_index] + __popc(earlier_tokens) : -1;
                    ctx.send_head[static_cast<int64_t>(token_begin + relative) * kNumRanks + peer] = head;
                    if (selected)
                        ordered_tokens[peer * Policy::kMaxTokensPerPeer + head] = static_cast<Policy::TokenOffset>(relative);
                }
                __syncthreads();
                lists.tokens = ordered_tokens;
            }
        }
    }
    return lists;
}

// The list only replaces the route scan; the original copy primitives, physical slot arithmetic,
// and full chunk publication protocol stay unchanged.
template <typename kScaleType, int kBatchScales>
__device__ __forceinline__ void send_route_list_chunk(
        const DispatchContext<kScaleType>& ctx, ChannelQueue<kScaleType>& queue,
        int responsible_rank, int lane_id, bool use_unroll_2, const DispatchRouteLists& lists,
        int64_t token_end_idx, int64_t& token_idx, int& cached_channel_tail_idx) {
    const auto rows = lists.tokens + responsible_rank * DispatchRouteListPolicy::kMaxTokensPerPeer;
    const int row_count = lists.counts[responsible_rank];
    const int count = min(ctx.num_max_send_tokens, row_count - cached_channel_tail_idx);
    for (int i = lane_id; i < count; i += WARP_SIZE) {
        const int src_token = lists.token_base + rows[cached_channel_tail_idx + i];
        const int slot = (cached_channel_tail_idx + i) % ctx.num_recv_buffer_tokens;
        queue.src_idx[slot] = src_token;
        if constexpr (kBatchScales == 1)
            queue.x_scales[slot] = __ldg(ctx.x_scales + static_cast<int64_t>(src_token) * ctx.scale_token_stride);
    }
    for (int i = 0; i < count; ++i) {
        const int src_token = lists.token_base + rows[cached_channel_tail_idx + i];
        const int slot = (cached_channel_tail_idx + i) % ctx.num_recv_buffer_tokens;
        auto dst = queue.x.buffer() + slot * ctx.hidden_int4;
        auto src = ctx.x + static_cast<int64_t>(src_token) * ctx.hidden_int4;
        if (responsible_rank == ctx.rank) {
            if (ctx.hidden_int4 >= 32 * 7) {
                UNROLLED_WARP_COPY(7, lane_id, ctx.hidden_int4, dst, src, __ldcg, st_cg_global);
            } else {
                UNROLLED_WARP_COPY(4, lane_id, ctx.hidden_int4, dst, src, __ldcg, st_cg_global);
            }
        } else if (use_unroll_2) {
            RemoteBulkCopy<int4, 2>(src, dst, ctx.hidden_int4, lane_id);
        } else {
            RemoteBulkCopy<int4, 4>(src, dst, ctx.hidden_int4, lane_id);
        }
    }
    cached_channel_tail_idx += count;
    token_idx = cached_channel_tail_idx < row_count
                ? lists.token_base + rows[cached_channel_tail_idx] : token_end_idx;
}

// ---------------------------------------------------------------------------
// Send one chunk of tokens into `queue` (up to `num_max_send_tokens` selected
// tokens), advancing `token_idx` and `cached_channel_tail_idx` in place.
// `warps_per_rank` is a compile-time constant: the `%` gating folds away in the
// single-warp (large-rank) regime, keeping codegen identical to the old bodies.
// ---------------------------------------------------------------------------
template <int kNumRanks, int kNumThreads, typename kScaleType, int kBatchScales,
          int kNumSendWarps = RankWarpTiling<kNumRanks, kNumThreads>::warps_per_rank>
__device__ __forceinline__ void send_one_chunk(const DispatchContext<kScaleType>& ctx, ChannelQueue<kScaleType>& queue,
                                               int responsible_rank, int lane_id, int warp_in_rank, bool use_unroll_2,
                                               int64_t token_end_idx, int64_t& token_idx, int& cached_channel_tail_idx,
                                               DispatchRouteLists route_lists = {}) {
    constexpr int warps_per_rank = kNumSendWarps;
    int chunk_token_idx = 0;
    if constexpr (kBatchScales >= 0 and kNumRanks >= 32 and warps_per_rank == 1) {
        // Scan routes and write metadata in warp-sized batches: each lane handles one token,
        // producing contiguous slot addresses instead of single-lane per-token stores.
        // kBatchScales == 0 selects BF16; kBatchScales == 1 selects the channel-wise quantized
        // path with one scale per token. Each round accepts only tokens that fit in the chunk.
        if (route_lists.tokens != nullptr) {
            send_route_list_chunk<kScaleType, kBatchScales>(ctx, queue, responsible_rank, lane_id, use_unroll_2,
                    route_lists, token_end_idx, token_idx, cached_channel_tail_idx);
            return;
        }
        while (chunk_token_idx < ctx.num_max_send_tokens and token_idx < token_end_idx) {
            const int scan_count = static_cast<int>(min(static_cast<int64_t>(32), token_end_idx - token_idx));
            const bool selected = lane_id < scan_count and
                    ctx.is_token_in_rank[(token_idx + lane_id) * kNumRanks + responsible_rank];
            const unsigned selected_mask = __ballot_sync(0xffffffff, selected);
            const int position = __popc(selected_mask & ((1u << lane_id) - 1));
            const int remaining = ctx.num_max_send_tokens - chunk_token_idx;
            const bool accepted = selected and position < remaining;
            const unsigned accepted_mask = __ballot_sync(0xffffffff, accepted);
            const int accepted_count = __popc(accepted_mask);
            const int consumed = __popc(selected_mask) > remaining ? 32 - __clz(accepted_mask) : scan_count;

            if (lane_id < consumed)
                ctx.send_head[(token_idx + lane_id) * kNumRanks + responsible_rank] =
                        accepted ? cached_channel_tail_idx + position : -1;
            if (accepted) {
                const int meta_slot = (cached_channel_tail_idx + position) % ctx.num_recv_buffer_tokens;
                queue.src_idx[meta_slot] = static_cast<int>(token_idx + lane_id);
                // num_scales is folded to one at kernel entry, so the destination index is the slot itself;
                // consecutive slots make these 4-byte stores coalesced across the warp.
                if constexpr (kBatchScales == 1)
                    queue.x_scales[meta_slot] =
                            __ldg(ctx.x_scales + (token_idx + lane_id) * ctx.scale_token_stride);
            }

            int slot_offset = 0;
            // Keep the original compilation path for list specializations so the new state of the scan
            // fallback cannot perturb register allocation of the proven list fast path.
            constexpr bool kMergeRuns = not DispatchRouteListPolicy::supports<kNumRanks, kNumThreads, kBatchScales>();
            unsigned pending = accepted_mask;
            while (pending != 0) {
                const int src_lane = __ffs(pending) - 1;
                const int dst_slot = (cached_channel_tail_idx + slot_offset) % ctx.num_recv_buffer_tokens;
                // Merge only truly consecutive source rows and never across the ring boundary; metadata is still emitted per token.
                const int rows = kMergeRuns and ((pending >> src_lane) & 3u) == 3u and
                        dst_slot + 1 < ctx.num_recv_buffer_tokens ? 2 : 1;
                const int elements = rows * ctx.hidden_int4;
                auto dst = queue.x.buffer() + dst_slot * ctx.hidden_int4;
                auto src = ctx.x + (token_idx + src_lane) * ctx.hidden_int4;
                if (responsible_rank == ctx.rank) {
                    if (ctx.hidden_int4 >= 32 * 7) {
                        UNROLLED_WARP_COPY(7, lane_id, elements, dst, src, __ldcg, st_cg_global);
                    } else {
                        UNROLLED_WARP_COPY(4, lane_id, elements, dst, src, __ldcg, st_cg_global);
                    }
                } else if (use_unroll_2) {
                    RemoteBulkCopy<int4, 2>(src, dst, elements, lane_id);
                } else {
                    RemoteBulkCopy<int4, 4>(src, dst, elements, lane_id);
                }
                slot_offset += rows;
                pending &= pending - 1;
                if (rows == 2)
                    pending &= pending - 1;
            }
            cached_channel_tail_idx += accepted_count;
            chunk_token_idx += accepted_count;
            token_idx += consumed;
        }
        return;
    }
    while (chunk_token_idx < ctx.num_max_send_tokens and token_idx < token_end_idx) {
        // NOTES: for the same token, the warp assigned to save `send_head` may be different from the warp assigned to send the following data
        if (lane_id == 0 and token_idx % warps_per_rank == warp_in_rank)
            ctx.send_head[token_idx * kNumRanks + responsible_rank] =
                    ctx.is_token_in_rank[token_idx * kNumRanks + responsible_rank] ? cached_channel_tail_idx : -1;

        // Skip if not selected
        if (not ctx.is_token_in_rank[token_idx * kNumRanks + responsible_rank]) {
            token_idx ++;
            continue;
        }

        // Get an empty slot
        int dst_slot_idx = (cached_channel_tail_idx ++) % ctx.num_recv_buffer_tokens;
        if (cached_channel_tail_idx % warps_per_rank == warp_in_rank) {
            // Copy data
            auto shifted_channel_x_buffers = queue.x.buffer() + dst_slot_idx * ctx.hidden_int4;
            auto shifted_x = ctx.x + token_idx * ctx.hidden_int4;
            if (responsible_rank == ctx.rank) {
                // Pick the largest unroll factor whose main-loop stride (32 * factor) fits hidden_int4.
                if (ctx.hidden_int4 >= 32 * 7) {
                    UNROLLED_WARP_COPY(7, lane_id, ctx.hidden_int4, shifted_channel_x_buffers, shifted_x, __ldcg, st_cg_global);
                } else {
                    UNROLLED_WARP_COPY(4, lane_id, ctx.hidden_int4, shifted_channel_x_buffers, shifted_x, __ldcg, st_cg_global);
                }
            } else {
                if (use_unroll_2) {
                    RemoteBulkCopy<int4, 2>(shifted_x, shifted_channel_x_buffers, ctx.hidden_int4, lane_id);
                } else {
                    RemoteBulkCopy<int4, 4>(shifted_x, shifted_channel_x_buffers, ctx.hidden_int4, lane_id);
                }
            }

            // Copy source index
            if (lane_id == 0)
                queue.src_idx[dst_slot_idx] = static_cast<int>(token_idx);

            // Copy `topk_idx` and `topk_weights` with transformed index
            if (lane_id < ctx.num_topk) {
                // Top-k index
                int recv_expert_begin = responsible_rank * ctx.num_experts_per_rank, recv_expert_end = (responsible_rank + 1) * ctx.num_experts_per_rank;
                auto idx_value = __ldg(ctx.topk_idx + token_idx * ctx.num_topk + lane_id);
                idx_value = (idx_value >= recv_expert_begin and idx_value < recv_expert_end) ? idx_value - recv_expert_begin : -1;
                queue.topk_idx[dst_slot_idx * ctx.num_topk + lane_id] = idx_value;

                // Top-k weights
                auto weight_value = __ldg(ctx.topk_weights + token_idx * ctx.num_topk + lane_id);
                weight_value = (idx_value >= 0) ? weight_value : 0.0f;
                queue.topk_weights[dst_slot_idx * ctx.num_topk + lane_id] = weight_value;
            }

            // Copy `x_scales`
            #pragma unroll
            for (int i = lane_id; i < ctx.num_scales; i += 32) {
                auto offset = token_idx * ctx.scale_token_stride + i * ctx.scale_hidden_stride;
                queue.x_scales[dst_slot_idx * ctx.num_scales + i] = __ldg(ctx.x_scales + offset);
            }
        }

        // Move token index
        chunk_token_idx ++, token_idx ++;
    }
}

// Store the same bulk register layout to both destinations, including the local peer.
__device__ __forceinline__ void dispatch_store_pair(int4* dst_0, int4* dst_1, uint4& payload,
                                                   bool local_0, bool local_1) {
    if (local_0)
        LocalStore128CG(dst_0, payload);
    else
        RemoteStore128CG(dst_0, payload);
    if (local_1)
        LocalStore128CG(dst_1, payload);
    else
        RemoteStore128CG(dst_1, payload);
}

// One source load feeds two stores. Keep the existing 512-byte bulk layout and
// double-buffered copy schedule; register storage is bounded by the unroll factor.
template <int kUnroll>
__device__ __forceinline__ void dispatch_copy_pair(const int4* src, int4* dst_0, int4* dst_1,
                                                  int hidden_int4, int lane_id, bool local_0, bool local_1) {
    constexpr int kBulkInt4 = 512 / sizeof(int4);
    constexpr int kStride = kBulkInt4 * kUnroll;
    const int bulk_end = hidden_int4 / kStride * kStride;
    int offset = 0;
    if (bulk_end > 0) {
        uint4 payload[2][kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u)
            BulkFetch128CG(payload[0][u], src + u * kBulkInt4);

        // Each pair of phases leaves the next batch in payload[0].
        for (; offset + 2 * kStride < bulk_end; ) {
            #pragma unroll
            for (int phase = 0; phase < 2; ++phase) {
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u)
                    BulkFetch128CG(payload[phase ^ 1][u], src + offset + kStride + u * kBulkInt4);
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u)
                    dispatch_store_pair(dst_0 + offset + u * kBulkInt4, dst_1 + offset + u * kBulkInt4,
                                        payload[phase][u], local_0, local_1);
                offset += kStride;
            }
        }
        for (; offset < bulk_end; offset += kStride) {
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u)
                dispatch_store_pair(dst_0 + offset + u * kBulkInt4, dst_1 + offset + u * kBulkInt4,
                                    payload[0][u], local_0, local_1);
            if (offset + kStride < bulk_end) {
                #pragma unroll
                for (int u = 0; u < kUnroll; ++u)
                    BulkFetch128CG(payload[0][u], src + offset + kStride + u * kBulkInt4);
            }
        }
    }
    for (; offset + kBulkInt4 <= hidden_int4; offset += kBulkInt4) {
        uint4 payload;
        BulkFetch128CG(payload, src + offset);
        dispatch_store_pair(dst_0 + offset, dst_1 + offset, payload, local_0, local_1);
    }
    // An incomplete bulk tile retains the ordinary per-lane int4 layout.
    for (int i = offset + lane_id; i < hidden_int4; i += 32) {
        const int4 payload = __ldcg(src + i);
        st_cg_global(dst_0 + i, payload);
        st_cg_global(dst_1 + i, payload);
    }
}

// Both queues have credit for a full chunk and start at the same token. Stop at
// the first full chunk (or the end of the channel), keeping both source cursors
// equal. Each destination still receives its own ascending token subsequence.
template <int kNumRanks, typename kScaleType, int kBatchScales, int kNumSendWarps = 1>
__device__ __forceinline__ void send_paired_chunk(
        const DispatchContext<kScaleType>& ctx, ChannelQueue<kScaleType>& queue_0, ChannelQueue<kScaleType>& queue_1,
        int rank_0, int rank_1, int lane_id, bool use_unroll_2,
        int64_t token_end_idx, int64_t& token_idx, int& tail_0, int& tail_1, int warp_in_pair = 0) {
    EP_STATIC_ASSERT(kNumSendWarps >= 1 and kNumSendWarps <= 16 and (kNumSendWarps & (kNumSendWarps - 1)) == 0,
                     "Send warp count must be a power of two between 1 and 16");
    const int num_topk = kBatchScales >= 0 ? 0 : ctx.num_topk;
    const int num_scales = kBatchScales >= 0 ? kBatchScales : ctx.num_scales;
    int sent_0 = 0, sent_1 = 0, token_work_idx = 0;
    while (sent_0 < ctx.num_max_send_tokens and sent_1 < ctx.num_max_send_tokens and token_idx < token_end_idx) {
        const int scan_count = static_cast<int>(min(static_cast<int64_t>(32), token_end_idx - token_idx));
        const bool selected_0 = lane_id < scan_count and ctx.is_token_in_rank[(token_idx + lane_id) * kNumRanks + rank_0];
        const bool selected_1 = lane_id < scan_count and ctx.is_token_in_rank[(token_idx + lane_id) * kNumRanks + rank_1];
        const unsigned mask_0 = __ballot_sync(0xffffffff, selected_0);
        const unsigned mask_1 = __ballot_sync(0xffffffff, selected_1);
        const unsigned lower_lanes = (1u << lane_id) - 1;
        const int pos_0 = __popc(mask_0 & lower_lanes), pos_1 = __popc(mask_1 & lower_lanes);
        const int remaining_0 = ctx.num_max_send_tokens - sent_0, remaining_1 = ctx.num_max_send_tokens - sent_1;
        unsigned accepted_0 = __ballot_sync(0xffffffff, selected_0 and pos_0 < remaining_0);
        unsigned accepted_1 = __ballot_sync(0xffffffff, selected_1 and pos_1 < remaining_1);
        // remaining is positive, so an overflowing mask always accepts at least one token.
        const int consumed_0 = __popc(mask_0) > remaining_0 ? 32 - __clz(accepted_0) : scan_count;
        const int consumed_1 = __popc(mask_1) > remaining_1 ? 32 - __clz(accepted_1) : scan_count;
        const int consumed = min(consumed_0, consumed_1);
        const unsigned consumed_mask = 0xffffffffu >> (32 - consumed);
        accepted_0 &= consumed_mask;
        accepted_1 &= consumed_mask;
        const bool take_0 = (accepted_0 & (1u << lane_id)) != 0;
        const bool take_1 = (accepted_1 & (1u << lane_id)) != 0;
        const int slot_0 = (tail_0 + pos_0) % ctx.num_recv_buffer_tokens;
        const int slot_1 = (tail_1 + pos_1) % ctx.num_recv_buffer_tokens;
        // All cooperating warps compute identical cursors and slots; only the lead warp writes
        // batched metadata. Payload work is split by selected token below.
        if (warp_in_pair == 0) {
            if (lane_id < consumed) {
                ctx.send_head[(token_idx + lane_id) * kNumRanks + rank_0] = take_0 ? tail_0 + pos_0 : -1;
                ctx.send_head[(token_idx + lane_id) * kNumRanks + rank_1] = take_1 ? tail_1 + pos_1 : -1;
            }
            if (take_0)
                queue_0.src_idx[slot_0] = static_cast<int>(token_idx + lane_id);
            if (take_1)
                queue_1.src_idx[slot_1] = static_cast<int>(token_idx + lane_id);
            // Channel-wise scales keep coalesced slot writes and share the source load.
            if (num_scales == 1 and (take_0 or take_1)) {
                const auto scale = __ldg(ctx.x_scales + (token_idx + lane_id) * ctx.scale_token_stride);
                if (take_0)
                    queue_0.x_scales[slot_0] = scale;
                if (take_1)
                    queue_1.x_scales[slot_1] = scale;
            }
        }

        int offset_0 = 0, offset_1 = 0;
        for (unsigned pending = accepted_0 | accepted_1; pending != 0; pending &= pending - 1) {
            const int src_lane = __ffs(pending) - 1;
            const bool hit_0 = (accepted_0 & (1u << src_lane)) != 0;
            const bool hit_1 = (accepted_1 & (1u << src_lane)) != 0;
            const int dst_slot_0 = (tail_0 + offset_0) % ctx.num_recv_buffer_tokens;
            const int dst_slot_1 = (tail_1 + offset_1) % ctx.num_recv_buffer_tokens;
            // Assign the whole token to one warp so a paired copy still loads its
            // source once. Round-robin the selected union, not the sparse token IDs.
            if (token_work_idx % kNumSendWarps == warp_in_pair) {
                const int64_t src_token = token_idx + src_lane;
                const auto src = ctx.x + src_token * ctx.hidden_int4;
                auto dst_0 = queue_0.x.buffer() + static_cast<int64_t>(dst_slot_0) * ctx.hidden_int4;
                auto dst_1 = queue_1.x.buffer() + static_cast<int64_t>(dst_slot_1) * ctx.hidden_int4;
                if (hit_0 and hit_1) {
                    if (use_unroll_2)
                        dispatch_copy_pair<2>(src, dst_0, dst_1, ctx.hidden_int4, lane_id, rank_0 == ctx.rank, rank_1 == ctx.rank);
                    else
                        dispatch_copy_pair<4>(src, dst_0, dst_1, ctx.hidden_int4, lane_id, rank_0 == ctx.rank, rank_1 == ctx.rank);
                } else {
                    auto dst = hit_0 ? dst_0 : dst_1;
                    const int dst_rank = hit_0 ? rank_0 : rank_1;
                    if (dst_rank == ctx.rank) {
                        if (ctx.hidden_int4 >= 32 * 7) {
                            UNROLLED_WARP_COPY(7, lane_id, ctx.hidden_int4, dst, src, __ldcg, st_cg_global);
                        } else {
                            UNROLLED_WARP_COPY(4, lane_id, ctx.hidden_int4, dst, src, __ldcg, st_cg_global);
                        }
                    } else if (use_unroll_2) {
                        RemoteBulkCopy<int4, 2>(src, dst, ctx.hidden_int4, lane_id);
                    } else {
                        RemoteBulkCopy<int4, 4>(src, dst, ctx.hidden_int4, lane_id);
                    }
                }
                if (lane_id < num_topk) {
                    const auto expert = __ldg(ctx.topk_idx + src_token * num_topk + lane_id);
                    const float weight = __ldg(ctx.topk_weights + src_token * num_topk + lane_id);
                    if (hit_0) {
                        const int begin = rank_0 * ctx.num_experts_per_rank;
                        const bool valid = expert >= begin and expert < begin + ctx.num_experts_per_rank;
                        queue_0.topk_idx[dst_slot_0 * num_topk + lane_id] = valid ? expert - begin : -1;
                        queue_0.topk_weights[dst_slot_0 * num_topk + lane_id] = valid ? weight : 0.f;
                    }
                    if (hit_1) {
                        const int begin = rank_1 * ctx.num_experts_per_rank;
                        const bool valid = expert >= begin and expert < begin + ctx.num_experts_per_rank;
                        queue_1.topk_idx[dst_slot_1 * num_topk + lane_id] = valid ? expert - begin : -1;
                        queue_1.topk_weights[dst_slot_1 * num_topk + lane_id] = valid ? weight : 0.f;
                    }
                }
                if (num_scales > 1) {
                    for (int i = lane_id; i < num_scales; i += 32) {
                        const auto scale = __ldg(ctx.x_scales + src_token * ctx.scale_token_stride + i * ctx.scale_hidden_stride);
                        if (hit_0)
                            queue_0.x_scales[dst_slot_0 * num_scales + i] = scale;
                        if (hit_1)
                            queue_1.x_scales[dst_slot_1 * num_scales + i] = scale;
                    }
                }
            }
            if constexpr (kNumSendWarps > 1)
                ++token_work_idx;
            offset_0 += hit_0;
            offset_1 += hit_1;
        }
        tail_0 += offset_0;
        tail_1 += offset_1;
        sent_0 += offset_0;
        sent_1 += offset_1;
        token_idx += consumed;
    }
}

// Each cooperative group serves two peers and shares credit decisions. A group barrier
// covers all payload/metadata stores before the lead thread publishes either tail.
template <int kNumRanks, int kNumThreads, typename kScaleType, int kBatchScales>
__device__ __forceinline__ void send_cooperative_pair(
        const DispatchContext<kScaleType>& ctx, void** buffer_ptrs, const int* channel_prefix_matrix,
        int num_channels, int responsible_channel, int pair_id, int warp_in_pair, int lane_id,
        bool use_unroll_2, int64_t token_start_idx, int64_t token_end_idx,
        volatile int* shared_heads, uint64_t timeout_cycles) {
    using PairTiling = DispatchPairTiling<kNumRanks, kNumThreads>;
    EP_STATIC_ASSERT(PairTiling::cooperative, "Cooperative pairs require a supported multi-warp dispatch configuration");
    constexpr int kNumPairs = PairTiling::num_pairs;
    constexpr int kNumSendWarps = PairTiling::warps_per_pair;
    constexpr int kNumThreadsPerPair = PairTiling::threads_per_pair;
    const int rank_0 = (ctx.rank + pair_id) % kNumRanks;
    const int rank_1 = (rank_0 + kNumPairs) % kNumRanks;
    const int channel_rank_offset = responsible_channel * kNumRanks + ctx.rank;
    auto queue_0 = make_channel_queue<kNumRanks, kScaleType>(buffer_ptrs[rank_0], num_channels * kNumRanks, channel_rank_offset,
                                                          ctx.num_recv_buffer_tokens, ctx.hidden_int4, ctx.num_topk, ctx.num_scales);
    auto queue_1 = make_channel_queue<kNumRanks, kScaleType>(buffer_ptrs[rank_1], num_channels * kNumRanks, channel_rank_offset,
                                                          ctx.num_recv_buffer_tokens, ctx.hidden_int4, ctx.num_topk, ctx.num_scales);
    const bool is_leader = warp_in_pair == 0 and lane_id == 0;
    if (is_leader) {
        send_channel_offsets(queue_0, channel_prefix_matrix, rank_0, num_channels, responsible_channel);
        send_channel_offsets(queue_1, channel_prefix_matrix, rank_1, num_channels, responsible_channel);
    }

    int64_t token_idx[2] = {token_start_idx, token_start_idx};
    int tails[2] = {0, 0}, heads[2] = {0, 0};
    auto last_progress_time = clock64();
    while (token_idx[0] < token_end_idx or token_idx[1] < token_end_idx) {
        // Independent remote head reads could make the warps choose different
        // branches. Broadcast one cached/probed head per peer through shared memory.
        if (is_leader) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                auto& queue = i == 0 ? queue_0 : queue_1;
                if (token_idx[i] < token_end_idx and ctx.num_recv_buffer_tokens - (tails[i] - heads[i]) < ctx.num_max_send_tokens)
                    heads[i] = ld_volatile_global(queue.head_idx.buffer());
                shared_heads[i] = heads[i];
            }
        }
        asm volatile("ppu.bar.sync %0, %1;" :: "r"(pair_id), "r"(kNumThreadsPerPair) : "memory");
        bool ready[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            heads[i] = shared_heads[i];
            ready[i] = token_idx[i] < token_end_idx and ctx.num_recv_buffer_tokens - (tails[i] - heads[i]) >= ctx.num_max_send_tokens;
        }

        const int old_tail_0 = tails[0], old_tail_1 = tails[1];
        const bool progressed = ready[0] or ready[1];
        if (ready[0] and ready[1] and token_idx[0] == token_idx[1]) {
            send_paired_chunk<kNumRanks, kScaleType, kBatchScales, kNumSendWarps>(
                    ctx, queue_0, queue_1, rank_0, rank_1, lane_id, use_unroll_2,
                    token_end_idx, token_idx[0], tails[0], tails[1], warp_in_pair);
            token_idx[1] = token_idx[0];
        } else {
            // Skip a full peer. All group warps cooperate on each ready peer using the
            // existing per-rank token ordering and chunk limit.
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (ready[i]) {
                    auto& queue = i == 0 ? queue_0 : queue_1;
                    const int peer = i == 0 ? rank_0 : rank_1;
                    send_one_chunk<kNumRanks, kNumThreads, kScaleType, kBatchScales, kNumSendWarps>(
                            ctx, queue, peer, lane_id, warp_in_pair, use_unroll_2, token_end_idx, token_idx[i], tails[i]);
                }
            }
        }

        // Also protects shared_heads from the next iteration's writer, including
        // an iteration in which neither peer has credit and no copy was issued.
        asm volatile("ppu.bar.sync %0, %1;" :: "r"(pair_id), "r"(kNumThreadsPerPair) : "memory");
        if (is_leader) {
            if (tails[0] != old_tail_0)
                st_release_sys_global(queue_0.tail_idx.buffer(), tails[0]);
            if (tails[1] != old_tail_1)
                st_release_sys_global(queue_1.tail_idx.buffer(), tails[1]);
        }
        if (progressed) {
            last_progress_time = clock64();
        } else if (clock64() - last_progress_time > timeout_cycles) {
            if (is_leader)
                printf("DeepEP timeout for paired dispatch senders, rank %d, responsible_channel = %d, pair = %d\n",
                       ctx.rank, responsible_channel, pair_id);
            EP_DEVICE_ASSERT(false);
        }
    }
}

// ---------------------------------------------------------------------------
// Drain one batch of `num_recv_tokens` tokens `[head, head + n)` from `queue`
// into the packed output tensors. Same compile-time folding as above.
// ---------------------------------------------------------------------------
template <int kNumRanks, int kNumThreads, typename kScaleType, int kBatchScales>
__device__ __forceinline__ void recv_one_batch(const DispatchContext<kScaleType>& ctx, ChannelQueue<kScaleType>& queue,
                                               int lane_id, int recv_thread_id_in_rank, int recv_warp_id_in_rank,
                                               int cached_channel_head_idx, int num_recv_tokens, int total_offset) {
    constexpr int warps_per_rank = RankWarpTiling<kNumRanks, kNumThreads>::warps_per_rank;
    const int cached_channel_tail_idx = cached_channel_head_idx + num_recv_tokens;

    // Copy data
    for (int chunk_idx = recv_warp_id_in_rank; chunk_idx < num_recv_tokens; chunk_idx += warps_per_rank) {
        int token_idx_in_buffer = (cached_channel_head_idx + chunk_idx) % ctx.num_recv_buffer_tokens;
        auto shifted_buffer_x_int4 = queue.x.buffer() + token_idx_in_buffer * ctx.hidden_int4;
        auto shifted_recv_x_int4 = ctx.recv_x + static_cast<int64_t>(total_offset + chunk_idx) * ctx.hidden_int4;
        // Avoid the scalar tail of UNROLLED_WARP_COPY when common row widths divide
        // a larger vector exactly: 448/896 int4 use unroll 7, 256/512 use unroll 8.
        // Other shapes keep the proven unroll-5 path.
        if (ctx.hidden_int4 % (32 * 7) == 0) {
            UNROLLED_WARP_COPY(7, lane_id, ctx.hidden_int4, shifted_recv_x_int4, shifted_buffer_x_int4,
                               ld_nc_global, st_cg_global);
        } else if (ctx.hidden_int4 % (32 * 8) == 0) {
            UNROLLED_WARP_COPY(8, lane_id, ctx.hidden_int4, shifted_recv_x_int4, shifted_buffer_x_int4,
                               ld_nc_global, st_cg_global);
        } else {
            UNROLLED_WARP_COPY(5, lane_id, ctx.hidden_int4, shifted_recv_x_int4, shifted_buffer_x_int4,
                               ld_nc_global, st_cg_global);
        }
    }

    // Copy `src_idx`
    #pragma unroll 4
    for (int chunk_idx = cached_channel_head_idx + recv_thread_id_in_rank; chunk_idx < cached_channel_tail_idx; chunk_idx += 32 * warps_per_rank)
        ctx.recv_src_idx[total_offset + chunk_idx - cached_channel_head_idx] = ld_nc_global(queue.src_idx.buffer() + chunk_idx % ctx.num_recv_buffer_tokens);

    // Copy `topk_idx` and `topk_weights`
    #pragma unroll 4
    for (int idx = recv_thread_id_in_rank; idx < num_recv_tokens * ctx.num_topk; idx += 32 * warps_per_rank) {
        int chunk_idx = idx / ctx.num_topk, token_topk_idx = idx % ctx.num_topk;
        int token_idx_in_buffer = (cached_channel_head_idx + chunk_idx) % ctx.num_recv_buffer_tokens;
        auto recv_idx = static_cast<int64_t>(total_offset + chunk_idx) * ctx.num_topk + token_topk_idx;
        auto buffer_idx = token_idx_in_buffer * ctx.num_topk + token_topk_idx;
        ctx.recv_topk_idx[recv_idx] = ld_nc_global(queue.topk_idx.buffer() + buffer_idx);
        ctx.recv_topk_weights[recv_idx] = ld_nc_global(queue.topk_weights.buffer() + buffer_idx);
    }

    // Copy `x_scales`
    #pragma unroll 4
    for (int i = recv_thread_id_in_rank; i < num_recv_tokens * ctx.num_scales; i += 32 * warps_per_rank) {
        int chunk_idx = i / ctx.num_scales, scales_idx = i % ctx.num_scales;
        int token_idx_in_buffer = (cached_channel_head_idx + chunk_idx) % ctx.num_recv_buffer_tokens;
        ctx.recv_x_scales[static_cast<int64_t>(total_offset + chunk_idx) * ctx.recv_scale_token_stride + scales_idx * ctx.recv_scale_hidden_stride] =
                ld_nc_global(queue.x_scales.buffer() + token_idx_in_buffer * ctx.num_scales + scales_idx);
    }
}

template <int kNumRanks, int kNumThreads, typename kScaleType, int kBatchScales = -1,
          int kHiddenInt4 = 0>
__global__ void __launch_bounds__(kNumThreads, 1)
dispatch(int4* recv_x, void* recv_x_scales, int* recv_src_idx, int64_t* recv_topk_idx, float* recv_topk_weights, int* recv_channel_offset,
         int* send_head, const int4* x, const void* x_scales, const int64_t* topk_idx, const float* topk_weights,
         const bool* is_token_in_rank, const int* channel_prefix_matrix,
         int num_tokens, int num_worst_tokens, int hidden_int4, int num_topk, int num_experts, int num_scales,
         int scale_token_stride, int scale_hidden_stride,
         void** buffer_ptrs, int rank,
         int num_max_send_tokens, int num_recv_buffer_tokens, int num_sms, uint64_t timeout_cycles,
        int recv_scale_token_stride, int recv_scale_hidden_stride) {
    static_assert(kHiddenInt4 >= 0, "Zero selects the runtime dimension");
    if constexpr (kHiddenInt4 > 0) {
        EP_DEVICE_ASSERT(hidden_int4 == kHiddenInt4);
        hidden_int4 = kHiddenInt4;
    }
    // JIT emits the batched-metadata specialization only for calls without top-k metadata and
    // with zero or one scale. Assert that runtime arguments match the selected specialization.
    // Named constants are used below to fold the top-k and scale loops at compile time.
    if constexpr (kBatchScales >= 0)
        EP_DEVICE_ASSERT(num_topk == 0 and num_scales == kBatchScales);
    const int eff_num_topk = kBatchScales >= 0 ? 0 : num_topk;
    const int eff_num_scales = kBatchScales >= 0 ? kBatchScales : num_scales;
    // The multi-destination warp branch uses the validated specialization constants to simplify queue
    // address math; single-destination and paired branches keep the original codegen.
    if constexpr (kBatchScales >= 0 and RankWarpTiling<kNumRanks, kNumThreads>::ranks_per_warp > 1) {
        num_topk = eff_num_topk;
        num_scales = eff_num_scales;
    }
    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto thread_id = static_cast<int>(threadIdx.x), lane_id = get_lane_id();
    const bool is_sender = sm_id % 2 == 0;
    EP_DEVICE_ASSERT(num_sms % 2 == 0);

    const auto num_channels = num_sms / 2;
    // Even-numbered blocks for sending, odd-numbered blocks for receiving.
    const auto responsible_channel = sm_id / 2;

    // Compile-time warp<->rank tiling (see RankWarpTiling above).
    using Tiling = RankWarpTiling<kNumRanks, kNumThreads>;
    using PairTiling = DispatchPairTiling<kNumRanks, kNumThreads>;
    constexpr int warps_per_rank    = Tiling::warps_per_rank;
    constexpr int rank_groups       = Tiling::rank_groups;
    constexpr int num_threads_per_rank = Tiling::threads_per_rank;
    const int warp_id      = thread_id / 32;
    const int warp_in_rank = warp_id % warps_per_rank;   // which sub-warp within a rank group
    const int rank_base    = warp_id / warps_per_rank;   // first rank this warp serves (also barrier id)

    int num_experts_per_rank = num_experts / kNumRanks;
    EP_DEVICE_ASSERT(num_experts_per_rank > 0 or num_topk == 0);
    EP_DEVICE_ASSERT(num_topk <= 32);
    EP_DEVICE_ASSERT((topk_idx == nullptr)  == (topk_weights == nullptr));
    EP_DEVICE_ASSERT((recv_topk_idx == nullptr) == (recv_topk_weights == nullptr));

    // `rank_prefix_matrix`: kNumRanks * kNumRanks * sizeof(int)
    const auto num_channels_total = num_channels * kNumRanks;

    // Collect kernel-wide invariants once, shared by all paths below
    const DispatchContext<kScaleType> ctx = {
        x, topk_idx, topk_weights, reinterpret_cast<const kScaleType*>(x_scales), is_token_in_rank, send_head,
        recv_x, recv_src_idx, recv_topk_idx, recv_topk_weights, reinterpret_cast<kScaleType*>(recv_x_scales),
        rank, hidden_int4, eff_num_topk, eff_num_scales, num_experts_per_rank,
        scale_token_stride, scale_hidden_stride, recv_scale_token_stride, recv_scale_hidden_stride,
        num_max_send_tokens, num_recv_buffer_tokens};

    if (is_sender) {
        // Workers for sending. Rank-independent task range (shared by all ranks of this channel).
        int token_start_idx, token_end_idx;
        get_channel_task_range(num_tokens, num_channels, responsible_channel, token_start_idx, token_end_idx);

        const auto route_lists = build_dispatch_route_lists<kNumRanks, kNumThreads, kBatchScales>(
                ctx, token_start_idx, token_end_idx);

        // Copy unrolling trades off two factors: unroll 4 keeps 4 x 512B in flight per round for
        // higher memory parallelism, while unroll 2 provides deeper double-buffer overlap in
        // Bulk512BCopyPerWarp. Measurements show different optima: hidden_int4=256 (quantized
        // h4096) has too few packs and favors unroll 4 (forcing unroll 2 loses 3.2%), whereas
        // hidden_int4=448 (quantized h7168) has Npack=7 and favors unroll 2 (forcing unroll 4
        // loses 1-2%). Divisibility by 128 separates these cases: 256/512/896 use unroll 4,
        // while 448 keeps unroll 2. This preserves the intent of the old dtype-dependent check.
        bool use_unroll_2 = true;
        #if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
            if (hidden_int4 < 1024 and not (num_scales > 0 and hidden_int4 == 448)) {
                use_unroll_2 = false;
            }
        #endif

        if constexpr (PairTiling::cooperative) {
            // Each pair pools the warps previously assigned to its two peers.
            constexpr int kNumPairs = PairTiling::num_pairs;
            constexpr int kNumSendWarps = PairTiling::warps_per_pair;
            __shared__ volatile int shared_pair_heads[kNumPairs][2];
            const int pair_id = warp_id / kNumSendWarps, warp_in_pair = warp_id % kNumSendWarps;
            send_cooperative_pair<kNumRanks, kNumThreads, kScaleType, kBatchScales>(
                    ctx, buffer_ptrs, channel_prefix_matrix, num_channels, responsible_channel, pair_id, warp_in_pair, lane_id,
                    use_unroll_2, token_start_idx, token_end_idx, shared_pair_heads[pair_id], timeout_cycles);
        } else if constexpr (Tiling::ranks_per_warp > 1) {
            // Large ranks: non-blocking multi-rank polling. Each warp owns `ranks_per_warp`
            // destination ranks with independent cursors, and sends a chunk to whichever
            // destination currently has enough credits, instead of blocking on one rank
            // while the others starve (head-of-line blocking).
            constexpr int kRanksPerWarp = Tiling::ranks_per_warp;
            // Sender-side slot is invariant: it always writes into `rank`'s slot of each peer
            const int channel_rank_offset = responsible_channel * kNumRanks + rank;

            // Per-rank cursors (compile-time sized, kept in registers)
            int64_t token_idx_per_rank[kRanksPerWarp];
            int cached_tail_per_rank[kRanksPerWarp];
            int cached_head_per_rank[kRanksPerWarp];

            // Write start/end offsets for ALL owned ranks up-front, so that the peer
            // receivers are unblocked before we finish sending the earlier ranks
            #pragma unroll
            for (int i = 0; i < kRanksPerWarp; ++ i) {
                // Stagger each rank's destination order by `rank` so peers don't all
                // hammer the same target at once (spreads NVLink/target-side hotspots).
                const int responsible_rank = (rank + rank_base + i * rank_groups) % kNumRanks;
                token_idx_per_rank[i] = token_start_idx;
                cached_tail_per_rank[i] = 0;
                cached_head_per_rank[i] = 0;
                if (lane_id == 0) {
                    auto queue = make_channel_queue<kNumRanks, kScaleType>(buffer_ptrs[responsible_rank], num_channels_total, channel_rank_offset, num_recv_buffer_tokens, hidden_int4, num_topk, num_scales);
                    send_channel_offsets(queue, channel_prefix_matrix, responsible_rank, num_channels, responsible_channel);
                }
            }
            __syncwarp();

            int num_active_ranks = token_start_idx < token_end_idx ? kRanksPerWarp : 0;
            auto last_progress_time = clock64();
            while (num_active_ranks > 0) {
                bool progressed = false;
                // Each destination rank checks credit and sends by chunk independently; one congested queue must not block the others.
                #pragma unroll
                for (int i = 0; i < kRanksPerWarp; ++ i) {
                    if (token_idx_per_rank[i] >= token_end_idx)
                        continue;
                    const int responsible_rank = (rank + rank_base + i * rank_groups) % kNumRanks;
                    auto queue = make_channel_queue<kNumRanks, kScaleType>(buffer_ptrs[responsible_rank], num_channels_total, channel_rank_offset, num_recv_buffer_tokens, hidden_int4, num_topk, num_scales);

                    // Non-blocking credit probe: reuse the cached head first, only pay the
                    // remote volatile load when the cached view says we are out of credit.
                    int num_used_slots = cached_tail_per_rank[i] - cached_head_per_rank[i];
                    if (num_recv_buffer_tokens - num_used_slots < num_max_send_tokens) {
                        int head = 0;
                        if (lane_id == 0)
                            head = ld_volatile_global(queue.head_idx.buffer());
                        cached_head_per_rank[i] = __shfl_sync(0xffffffff, head, 0);
                        num_used_slots = cached_tail_per_rank[i] - cached_head_per_rank[i];
                    }
                    if (num_recv_buffer_tokens - num_used_slots < num_max_send_tokens)
                        continue;

                    // Send one chunk, same body as the blocking path (`warps_per_rank == 1` here)
                    int cached_channel_tail_idx = cached_tail_per_rank[i];
                    int64_t token_idx = token_idx_per_rank[i];
                    send_one_chunk<kNumRanks, kNumThreads, kScaleType, kBatchScales>(ctx, queue, responsible_rank, lane_id, warp_in_rank, use_unroll_2,
                                                                       token_end_idx, token_idx, cached_channel_tail_idx, route_lists);

                    // Move tail index
                    __syncwarp();
                    if (lane_id == 0)
                        st_release_sys_global(queue.tail_idx.buffer(), cached_channel_tail_idx);
                    cached_tail_per_rank[i] = cached_channel_tail_idx;
                    token_idx_per_rank[i] = token_idx;
                    num_active_ranks -= (token_idx >= token_end_idx) ? 1 : 0;
                    progressed = true;
                }

                // Timeout only when a whole sweep makes no progress on any owned rank
                if (progressed) {
                    last_progress_time = clock64();
                } else if (clock64() - last_progress_time > timeout_cycles) {
                    if (lane_id == 0)
                        printf("DeepEP timeout for dispatch senders, rank %d, responsible_channel = %d\n", rank, responsible_channel);
                    trap();
                }
            }
        } else {
            // Here `ranks_per_warp == 1` (i.e. `rank_groups == kNumRanks`), so every warp
            // serves exactly one destination rank and `warps_per_rank` warps cooperate on it.
            const int responsible_rank = rank_base;
            // Per-rank pointers into the destination rank's receive buffer;
            // the sender always writes into `rank`'s slot of each peer.
            auto channel_rank_offset = responsible_channel * kNumRanks + rank;
            auto queue = make_channel_queue<kNumRanks, kScaleType>(buffer_ptrs[responsible_rank], num_channels_total, channel_rank_offset, num_recv_buffer_tokens, hidden_int4, num_topk, num_scales);

            if (lane_id == 0 and warp_in_rank == 0)
                send_channel_offsets(queue, channel_prefix_matrix, responsible_rank, num_channels, responsible_channel);
            __syncwarp();

            // Iterate over all tokens and send by chunks
            int cached_channel_tail_idx = 0;
            int cached_channel_head_idx = 0;
            for (int64_t token_idx = token_start_idx; token_idx < token_end_idx; ) {
                // Check destination queue emptiness, or wait a buffer to be released (rare cases)
                // NOTES: the head index received by different warps may not be the same
                auto start_time = clock64();
                while (lane_id == 0) {
                    // Reuse the cached head first; only refresh from the peer when the cached
                    // view is out of credit (cuts the per-chunk remote volatile head load).
                    if constexpr (kNumRanks >= 16) {
                        if (num_recv_buffer_tokens - (cached_channel_tail_idx - cached_channel_head_idx) >= num_max_send_tokens)
                            break;
                    }
                    cached_channel_head_idx = ld_volatile_global(queue.head_idx.buffer());
                    int num_used_slots = cached_channel_tail_idx - cached_channel_head_idx;
                    if (num_recv_buffer_tokens - num_used_slots >= num_max_send_tokens)
                        break;

                    // Rare cases to loop again
                    if (clock64() - start_time > timeout_cycles) {
                        printf("DeepEP timeout for dispatch senders, rank %d, responsible_channel = %d\n", rank, responsible_channel);
                        trap();
                    }
                }
                __syncwarp();

                send_one_chunk<kNumRanks, kNumThreads, kScaleType, kBatchScales>(ctx, queue, responsible_rank, lane_id, warp_in_rank, use_unroll_2,
                                                                   token_end_idx, token_idx, cached_channel_tail_idx, route_lists);

                // Move tail index
                // NOTES: here all warps of the rank should share the same new tail
                if constexpr (warps_per_rank == 1) {
                    __syncwarp();
                } else {
                    asm volatile("ppu.bar.sync %0, %1;" :: "r"(rank_base), "r"(num_threads_per_rank));
                }
                if (warp_in_rank == 0 and lane_id == 0)
                    st_release_sys_global(queue.tail_idx.buffer(), cached_channel_tail_idx);
            }
        }
    } else {
        // Workers for receiving and copying into buffer
        // Shared tail indices, one slot per rank (written by the rank's lead thread).
        __shared__ volatile int shared_channel_tail_idx[kNumRanks];

        // Rank-independent: this rank's own base buffer holds the rank prefix matrix.
        auto rank_prefix_matrix = static_cast<int*>(buffer_ptrs[rank]);

        // Large ranks: non-blocking multi-rank polling (mirror of the sender side).
        // Each warp owns `ranks_per_warp` source ranks and drains whichever queue
        // currently has data, instead of waiting for one rank to fully finish.
        if constexpr (Tiling::ranks_per_warp > 1) {
            constexpr int kRanksPerWarp = Tiling::ranks_per_warp;

            // Per-rank cursors; `num_tokens_to_recv == -1` marks "start/end offsets pending"
            int total_offset_per_rank[kRanksPerWarp];
            int num_tokens_to_recv_per_rank[kRanksPerWarp];
            int cached_head_per_rank[kRanksPerWarp];
            #pragma unroll
            for (int i = 0; i < kRanksPerWarp; ++ i) {
                total_offset_per_rank[i] = 0;
                num_tokens_to_recv_per_rank[i] = -1;
                cached_head_per_rank[i] = 0;
            }

            int num_active_ranks = kRanksPerWarp;
            auto last_progress_time = clock64();
            while (num_active_ranks > 0) {
                bool progressed = false;
                #pragma unroll
                for (int i = 0; i < kRanksPerWarp; ++ i) {
                    if (num_tokens_to_recv_per_rank[i] == 0)
                        continue;
                    const int responsible_rank = rank_base + i * rank_groups;
                    const int channel_rank_offset = responsible_channel * kNumRanks + responsible_rank;
                    auto queue = make_channel_queue<kNumRanks, kScaleType>(buffer_ptrs[rank], num_channels_total, channel_rank_offset, num_recv_buffer_tokens, hidden_int4, num_topk, num_scales);

                    // Non-blocking probe for the start/end offsets, then decode once
                    if (num_tokens_to_recv_per_rank[i] < 0) {
                        int start_value = 0, end_value = 0;
                        if (lane_id == 0) {
                            start_value = ld_volatile_global(queue.start_offset.buffer());
                            end_value = ld_volatile_global(queue.end_offset.buffer());
                        }
                        start_value = __shfl_sync(0xffffffff, start_value, 0);
                        end_value = __shfl_sync(0xffffffff, end_value, 0);
                        if (start_value == 0 or end_value == 0)
                            continue;

                        int total_offset = -start_value - 1, num_tokens_to_recv = -end_value - 1;
                        if (lane_id == 0)
                            recv_channel_offset[responsible_rank * num_channels + responsible_channel] = total_offset;
                        num_tokens_to_recv -= total_offset;

                        int rank_offset = responsible_rank > 0 ? rank_prefix_matrix[(responsible_rank - 1) * kNumRanks + rank] : 0;
                        total_offset_per_rank[i] = total_offset + rank_offset;
                        num_tokens_to_recv_per_rank[i] = num_tokens_to_recv;
                        num_active_ranks -= (num_tokens_to_recv == 0) ? 1 : 0;
                        progressed = true;
                        if (num_tokens_to_recv == 0)
                            continue;
                    }

                    // Non-blocking probe for new tokens: check the tail once and move on if empty.
                    // NOTES: keep the original `shared + __syncwarp` pattern so the acquire
                    // ordering of lane 0 is propagated to the whole warp
                    if (lane_id == 0)
                        shared_channel_tail_idx[responsible_rank] = ld_acquire_sys_global(queue.tail_idx.buffer());
                    __syncwarp();
                    int cached_channel_head_idx = cached_head_per_rank[i];
                    int cached_channel_tail_idx = shared_channel_tail_idx[responsible_rank];
                    if (cached_channel_head_idx == cached_channel_tail_idx)
                        continue;
                    int total_offset = total_offset_per_rank[i];

                    // Drain the new tokens (single warp serves this rank here)
                    int num_recv_tokens = cached_channel_tail_idx - cached_channel_head_idx;
                    recv_one_batch<kNumRanks, kNumThreads, kScaleType, kBatchScales>(ctx, queue, lane_id, lane_id, 0,
                                                                                       cached_channel_head_idx, num_recv_tokens, total_offset);

                    // Move queue
                    __syncwarp();
                    if (lane_id == 0)
                        st_relaxed_sys_global(queue.head_idx.buffer(), cached_channel_head_idx + num_recv_tokens);
                    cached_head_per_rank[i] = cached_channel_head_idx + num_recv_tokens;
                    total_offset_per_rank[i] = total_offset + num_recv_tokens;
                    num_tokens_to_recv_per_rank[i] -= num_recv_tokens;
                    num_active_ranks -= (num_tokens_to_recv_per_rank[i] == 0) ? 1 : 0;
                    progressed = true;
                }

                // Timeout only when a whole sweep makes no progress on any owned rank
                if (progressed) {
                    last_progress_time = clock64();
                } else if (clock64() - last_progress_time > timeout_cycles) {
                    if (lane_id == 0) {
                        int tokens_remained = 0;
                        #pragma unroll
                        for (int i = 0; i < kRanksPerWarp; ++ i)
                            tokens_remained += num_tokens_to_recv_per_rank[i] > 0 ? num_tokens_to_recv_per_rank[i] : 0;
                        printf("DeepEP timeout for dispatch receivers, rank %d, responsible_channel = %d, tokens remained: %d\n", rank, responsible_channel, tokens_remained);
                    }
                    trap();
                }
            }
        } else {
            // Here `ranks_per_warp == 1` (i.e. `rank_groups == kNumRanks`), so every warp
            // serves exactly one source rank and `warps_per_rank` warps cooperate on it.
            const int responsible_rank = rank_base;
            const auto recv_thread_id_in_rank = warp_in_rank * 32 + lane_id;
            const auto recv_warp_id_in_rank = warp_in_rank;

            // Per-rank pointers into this rank's own receive buffer.
            auto channel_rank_offset = responsible_channel * kNumRanks + responsible_rank;
            auto queue = make_channel_queue<kNumRanks, kScaleType>(buffer_ptrs[rank], num_channels_total, channel_rank_offset, num_recv_buffer_tokens, hidden_int4, num_topk, num_scales);

            // Calculate offset first
            int rank_offset = responsible_rank > 0 ? rank_prefix_matrix[(responsible_rank - 1) * kNumRanks + rank] : 0;

            // Receive channel offset
            int total_offset, num_tokens_to_recv;
            while (lane_id == 0 and (total_offset = ld_volatile_global(queue.start_offset.buffer())) == 0);
            while (lane_id == 0 and (num_tokens_to_recv = ld_volatile_global(queue.end_offset.buffer())) == 0);
            if (lane_id == 0) {
                total_offset = -total_offset - 1, num_tokens_to_recv = -num_tokens_to_recv - 1;
                if (recv_warp_id_in_rank == 0)
                    recv_channel_offset[responsible_rank * num_channels + responsible_channel] = total_offset;
                num_tokens_to_recv -= total_offset;
            }
            total_offset = __shfl_sync(0xffffffff, total_offset, 0);
            total_offset += rank_offset;
            num_tokens_to_recv = __shfl_sync(0xffffffff, num_tokens_to_recv, 0);

            auto start_time = clock64();
            int cached_channel_head_idx = 0, cached_channel_tail_idx = 0;
            while (num_tokens_to_recv > 0) {
                // NOTES: unlike the sender, the receiver must ensure that the tail indices hold by different warps are the same
                while (recv_thread_id_in_rank == 0) {
                    cached_channel_tail_idx = ld_acquire_sys_global(queue.tail_idx.buffer());

                    // Ready to copy
                    if (cached_channel_head_idx != cached_channel_tail_idx) {
                        shared_channel_tail_idx[responsible_rank] = cached_channel_tail_idx;
                        break;
                    }

                    // Timeout check
                    if (clock64() - start_time > timeout_cycles) {
                        printf("DeepEP timeout for dispatch receivers, rank %d, responsible_channel = %d, tokens remained: %d\n", rank, responsible_channel, num_tokens_to_recv);
                        trap();
                    }
                }

                // Synchronize queue tail across the warps serving this rank
                if constexpr (warps_per_rank == 1) {
                    __syncwarp();
                } else {
                    asm volatile("ppu.bar.sync %0, %1;" :: "r"(rank_base), "r"(num_threads_per_rank));
                }
                cached_channel_tail_idx = shared_channel_tail_idx[responsible_rank];

                // Drain the new tokens
                int num_recv_tokens = cached_channel_tail_idx - cached_channel_head_idx;
                recv_one_batch<kNumRanks, kNumThreads, kScaleType, kBatchScales>(ctx, queue, lane_id, recv_thread_id_in_rank, recv_warp_id_in_rank,
                                                                   cached_channel_head_idx, num_recv_tokens, total_offset);

                // Move queue
                cached_channel_head_idx += num_recv_tokens;
                total_offset += num_recv_tokens;
                if constexpr (warps_per_rank == 1) {
                    __syncwarp();
                } else {
                    asm volatile("ppu.bar.sync %0, %1;" :: "r"(rank_base), "r"(num_threads_per_rank));
                }
                if (recv_warp_id_in_rank == warps_per_rank - 1 and lane_id == 0)
                    st_relaxed_sys_global(queue.head_idx.buffer(), cached_channel_head_idx);

                // Exit
                num_tokens_to_recv -= num_recv_tokens;
            }
        }
    }


    // Clean unused `recv_topk_idx` as -1
    if (num_worst_tokens > 0) {
        auto rank_prefix_matrix = static_cast<int*>(buffer_ptrs[rank]);
        const auto num_recv_tokens = rank_prefix_matrix[(kNumRanks - 1) * kNumRanks + rank];
        const auto clean_start = num_recv_tokens * num_topk + sm_id * kNumThreads;
        const auto clean_end = num_worst_tokens * num_topk;
        const auto clean_stride = num_sms * kNumThreads;
        #pragma unroll
        for (int i = clean_start + thread_id; i < clean_end; i += clean_stride)
            recv_topk_idx[i] = -1;
    }
}

} // namespace deep_ep::legacy::intranode
