#pragma once

// Pure device kernel: intranode combine (+ reduction helpers)
// No host code, no AOT launcher, no macro guards.

#include <deep_ep/legacy/common/configs.cuh>
#include <deep_ep/legacy/common/buffer.cuh>
#include <deep_ep/legacy/common/utils.cuh>

namespace deep_ep::legacy::intranode {

// ---------------------------------------------------------------------------
// Combine's view of one channel inside an NVL buffer. Layout (every index is
// `channel * kNumRanks + producer_rank`, i.e. channel-major / rank-minor):
//
//   head_idx      [num_channels][kNumRanks]                    int
//   tail_idx      [num_channels][kNumRanks]                    int
//   -- 512B aligned --
//   x             [num_channels][kNumRanks][T][hidden_int4]    int4
//   src_idx       [num_channels][kNumRanks][T]                 int
//   topk_weights  [num_channels][kNumRanks][T][num_topk]       float
//
// All base pointers already point at `[responsible_channel][0]`, so a producer
// rank is addressed by adding `producer * *_rank_stride`. The old code kept one
// `Buffer<>` per rank instead (`Buffer<int4> channel_x_buffers[kNumRanks]`),
// which costs kNumRanks * 12 bytes of registers per thread -- affordable at 16
// ranks, hopeless at 64. Offsets are computed in 64-bit so the data region may
// exceed 2 GiB, which `Buffer::total_bytes` (an `int`) cannot express.
//
// The src_idx region is reserved only to preserve the existing layout; combine no longer reads or writes it.
// ---------------------------------------------------------------------------
struct CombineView {
    int* head_base;
    int* tail_base;
    int4* x_base;
    int* src_idx_base;
    float* topk_weights_base;
    int x_rank_stride;             // T * hidden_int4, in int4
    int src_idx_rank_stride;       // T, in int
    int topk_weights_rank_stride;  // T * num_topk, in float

    __device__ __forceinline__ int* head(int producer) const { return head_base + producer; }
    __device__ __forceinline__ int* tail(int producer) const { return tail_base + producer; }

    __device__ __forceinline__ int4* x(int producer, int slot, int hidden_int4) const {
        return x_base + static_cast<int64_t>(producer) * x_rank_stride + static_cast<int64_t>(slot) * hidden_int4;
    }
    __device__ __forceinline__ int* src_idx(int producer, int slot) const {
        return src_idx_base + static_cast<int64_t>(producer) * src_idx_rank_stride + slot;
    }
    __device__ __forceinline__ float* topk_weights(int producer, int slot, int num_topk) const {
        return topk_weights_base + static_cast<int64_t>(producer) * topk_weights_rank_stride + static_cast<int64_t>(slot) * num_topk;
    }
};

template <int kNumRanks>
__device__ __forceinline__ CombineView
make_combine_view(void* base_ptr, int num_channels, int responsible_channel,
                  int num_recv_buffer_tokens, int hidden_int4, int num_topk) {
    const int num_channels_total = num_channels * kNumRanks;
    const int channel_base = responsible_channel * kNumRanks;

    CombineView view;
    auto ptr = base_ptr;

    // Channel metadata: `head_idx` then `tail_idx`, both [num_channels][kNumRanks]
    view.head_base = static_cast<int*>(ptr) + channel_base;
    view.tail_base = static_cast<int*>(ptr) + num_channels_total + channel_base;
    ptr = static_cast<void*>(static_cast<int*>(ptr) + 2 * num_channels_total);

    // align ptr for better performance
    ALIGN_PTR_512B(ptr);

    view.x_rank_stride = num_recv_buffer_tokens * hidden_int4;
    view.src_idx_rank_stride = num_recv_buffer_tokens;
    view.topk_weights_rank_stride = num_recv_buffer_tokens * num_topk;

    view.x_base = static_cast<int4*>(ptr) + static_cast<int64_t>(channel_base) * view.x_rank_stride;
    ptr = static_cast<void*>(static_cast<int4*>(ptr) + static_cast<int64_t>(num_channels_total) * view.x_rank_stride);

    view.src_idx_base = static_cast<int*>(ptr) + static_cast<int64_t>(channel_base) * view.src_idx_rank_stride;
    ptr = static_cast<void*>(static_cast<int*>(ptr) + static_cast<int64_t>(num_channels_total) * view.src_idx_rank_stride);

    view.topk_weights_base = static_cast<float*>(ptr) + static_cast<int64_t>(channel_base) * view.topk_weights_rank_stride;
    return view;
}

// Token range this (channel, destination rank) pair has to return, i.e. the
// slice of the local `x` that `send_rank_id` originally handed us in dispatch.
// NOTES: unlike dispatch's sender, the range DEPENDS on the destination rank.
template <int kNumRanks>
__device__ __forceinline__ void
get_combine_send_range(const int* rank_prefix_matrix, const int* channel_prefix_matrix,
                       int rank, int send_rank_id, int num_channels, int responsible_channel,
                       int& token_start_idx, int& token_end_idx) {
    // NOTES: `channel_offset` is already shifted
    int rank_offset = send_rank_id > 0 ? rank_prefix_matrix[(send_rank_id - 1) * kNumRanks + rank] : 0;
    int num_rank_tokens = rank_prefix_matrix[send_rank_id * kNumRanks + rank] - rank_offset;
    int channel_offset = channel_prefix_matrix[send_rank_id * num_channels + responsible_channel];
    int num_channel_tokens = (responsible_channel == num_channels - 1 ? num_rank_tokens
                              : channel_prefix_matrix[send_rank_id * num_channels + responsible_channel + 1]) - channel_offset;
    token_start_idx = rank_offset + channel_offset;
    token_end_idx = rank_offset + channel_offset + num_channel_tokens;
}

// ---------------------------------------------------------------------------
// Push `num_round_tokens` tokens starting at `token_idx` into the queue slots
// beginning at `current_channel_tail_idx`. `warps_per_rank` is a
// compile-time constant, so the strided loop folds to stride 1 in the
// single-warp (large-rank) regime, keeping codegen identical to the old body.
// ---------------------------------------------------------------------------
template <int kNumRanks, int kNumThreads>
__device__ __forceinline__ void
combine_send_one_chunk(const CombineView& view, int producer, bool is_local_peer,
                       const int4* x_int4, const float* topk_weights,
                       int hidden_int4, int num_topk, int num_recv_buffer_tokens,
                       int lane_id, int warp_in_rank,
                       int64_t token_idx, int num_round_tokens, int current_channel_tail_idx) {
    constexpr int warps_per_rank = RankWarpTiling<kNumRanks, kNumThreads>::warps_per_rank;
    for (int i = warp_in_rank; i < num_round_tokens; i += warps_per_rank) {
        // Get an empty slot
        int dst_slot_idx = (current_channel_tail_idx + i) % num_recv_buffer_tokens;

        // Copy data
        auto shifted_x_buffers = view.x(producer, dst_slot_idx, hidden_int4);
        auto shifted_x = x_int4 + (token_idx + i) * hidden_int4;
        if (is_local_peer) {
            UNROLLED_WARP_COPY(4, lane_id, hidden_int4, shifted_x_buffers, shifted_x, ld_nc_global, st_cg_global);
        } else {
            RemoteBulkCopy<int4, 2>(shifted_x, shifted_x_buffers, hidden_int4, lane_id);
        }

        // Combine locates slots through send_head and does not read queue src_idx; only its layout space is preserved.

        // Send `topk_weights`
        if (num_topk > 0 and lane_id < num_topk)
            view.topk_weights(producer, dst_slot_idx, num_topk)[lane_id] = __ldg(topk_weights + (token_idx + i) * num_topk + lane_id);
    }
}

// `slot_ptr_t` is either `const int*` (register table) or `volatile int*`
// (shared-memory table), see `RankLaneTiling::slots_in_shared`.
template <int kNumRanks, int kChunkSize, int kDtypePerInt4, bool kHasBias, typename dtype_t, typename slot_ptr_t>
__device__ __forceinline__ void combine_reduce_one_int4(
        const CombineView& view,
        slot_ptr_t slot_indices,
        int hidden_int4,
        int i,
        const float (&bias_acc)[kDtypePerInt4],
        int4& out_int4) {
    static_assert(kNumRanks % kChunkSize == 0, "kNumRanks must be a multiple of kChunkSize");

    float values[kDtypePerInt4];
    #pragma unroll
    for (int k = 0; k < kDtypePerInt4; ++k)
        values[k] = kHasBias ? bias_acc[k] : 0.f;

    // Process ranks in chunks: load chunk, then reduce chunk.
    #pragma unroll
    for (int base = 0; base < kNumRanks; base += kChunkSize) {
        int4 recv_chunk[kChunkSize];

        #pragma unroll
        for (int c = 0; c < kChunkSize; ++c) {
            int j = base + c;
            int slot = slot_indices[j];
            if (slot >= 0) {
                recv_chunk[c] = ld_nc_global(view.x(j, slot, hidden_int4) + i);
            } else {
                recv_chunk[c] = make_int4(0, 0, 0, 0);
            }
        }

        #pragma unroll
        for (int c = 0; c < kChunkSize; ++c) {
            auto recv_dtypes = reinterpret_cast<const dtype_t*>(&recv_chunk[c]);
            #pragma unroll
            for (int k = 0; k < kDtypePerInt4; ++k)
                values[k] += static_cast<float>(recv_dtypes[k]);
        }
    }

    // Cast back to dtype_t and pack into int4.
    auto out_dtypes = reinterpret_cast<dtype_t*>(&out_int4);
    #pragma unroll
    for (int k = 0; k < kDtypePerInt4; ++k)
        out_dtypes[k] = static_cast<dtype_t>(values[k]);
}

// Pick a reasonable default chunk size: 8 covers 8/16/32/64 ranks well and keeps
// register pressure bounded. Tune per-arch if needed.
template <int kNumRanks>
struct CombineChunk {
    static constexpr int value = (kNumRanks % 8 == 0) ? 8 : kNumRanks;
};

// ---------------------------------------------------------------------------
// Reduce every contribution of ONE token and write the result out. Factored out
// so that the register- and shared-memory slot tables share a single body.
// ---------------------------------------------------------------------------
template <int kNumRanks, int kDtypePerInt4, bool kHasBias, typename dtype_t, typename slot_ptr_t>
__device__ __forceinline__ void combine_reduce_one_token(
        const CombineView& view, slot_ptr_t slot_indices,
        const int4* bias_0_int4, const int4* bias_1_int4,
        int4* recv_int4, float* recv_topk_weights,
        int64_t token_idx, int hidden_int4, int num_topk, int lane_id) {
    // Reduce data (chunked load + reduce to bound register pressure).
    constexpr int kChunkSize = CombineChunk<kNumRanks>::value;
    #pragma unroll 1
    for (int i = lane_id; i < hidden_int4; i += 32) {
        float bias_acc[kDtypePerInt4] = {0.f};
        if constexpr (kHasBias) {
            int4 b0 = bias_0_int4 != nullptr ? __ldg(bias_0_int4 + token_idx * hidden_int4 + i) : make_int4(0, 0, 0, 0);
            int4 b1 = bias_1_int4 != nullptr ? __ldg(bias_1_int4 + token_idx * hidden_int4 + i) : make_int4(0, 0, 0, 0);
            auto b0v = reinterpret_cast<const dtype_t*>(&b0);
            auto b1v = reinterpret_cast<const dtype_t*>(&b1);
            #pragma unroll
            for (int j = 0; j < kDtypePerInt4; ++j)
                bias_acc[j] = static_cast<float>(b0v[j]) + static_cast<float>(b1v[j]);
        }

        int4 out_int4;
        combine_reduce_one_int4<kNumRanks, kChunkSize, kDtypePerInt4, kHasBias, dtype_t>(
                view, slot_indices, hidden_int4, i, bias_acc, out_int4);
        recv_int4[token_idx * hidden_int4 + i] = out_int4;
    }

    // Reduce `topk_weights`
    if (lane_id < num_topk) {
        float value = 0;
        #pragma unroll
        for (int i = 0; i < kNumRanks; ++ i) if (slot_indices[i] >= 0)
            value += ld_nc_global(view.topk_weights(i, slot_indices[i], num_topk) + lane_id);
        recv_topk_weights[token_idx * num_topk + lane_id] = value;
    }
}

// ---------------------------------------------------------------------------
// Compact reduce: identical result to `combine_reduce_one_token`, but driven by a
// dense list of the `num_valid` (<= num_topk) ranks that actually contributed to
// this token, instead of scanning all `kNumRanks` slots. A token only reaches the
// ranks hosting its top-k experts, so at >=16 ranks the scan is almost all misses.
// `pack_rank[c]` / `pack_slot[c]` are the participant rank and its queue slot, packed
// in ascending rank order so the accumulation order (and thus the bit result) matches
// the dense-scan version. The chunked prefetch is preserved so memory-level
// parallelism does NOT drop -- the win is purely fewer, all-useful iterations.
// ---------------------------------------------------------------------------
template <int kChunkSize, int kDtypePerInt4, bool kHasBias, typename dtype_t, bool kCachePointers>
__device__ __forceinline__ void combine_reduce_one_int4_compact(
        const CombineView& view,
        const volatile int* pack_rank, const volatile int* pack_slot, int num_valid,
        const int4* const* cached_x,
        int hidden_int4, int i, const float (&bias_acc)[kDtypePerInt4], int4& out_int4) {
    float values[kDtypePerInt4];
    #pragma unroll
    for (int k = 0; k < kDtypePerInt4; ++k)
        values[k] = kHasBias ? bias_acc[k] : 0.f;

    // Chunked over the compact participant list: prefetch up to kChunkSize real loads,
    // then reduce. `num_valid` is warp-uniform, so the trip count never diverges.
    for (int base = 0; base < (kCachePointers ? 1 : num_valid); base += kChunkSize) {
        int4 recv_chunk[kChunkSize];
        #pragma unroll
        for (int c = 0; c < kChunkSize; ++c) {
            if (base + c < num_valid) {
                if constexpr (kCachePointers) {
                    // Bulk loads use a warp-uniform base address; incomplete rows retain per-thread loads.
                    if (hidden_int4 % 32 == 0)
                        recv_chunk[c] = ld_nc_global_bulk(cached_x[c] + (i & ~31));
                    else
                        recv_chunk[c] = ld_nc_global(cached_x[c] + i);
                } else {
                    recv_chunk[c] = ld_nc_global(view.x(pack_rank[base + c], pack_slot[base + c], hidden_int4) + i);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < kChunkSize; ++c) {
            if (base + c < num_valid) {
                auto recv_dtypes = reinterpret_cast<const dtype_t*>(&recv_chunk[c]);
                #pragma unroll
                for (int k = 0; k < kDtypePerInt4; ++k)
                    values[k] += static_cast<float>(recv_dtypes[k]);
            }
        }
    }

    auto out_dtypes = reinterpret_cast<dtype_t*>(&out_int4);
    #pragma unroll
    for (int k = 0; k < kDtypePerInt4; ++k)
        out_dtypes[k] = static_cast<dtype_t>(values[k]);
}

// Keep BF16 unpacking and FP32 accumulation in one instruction group to prevent eager payload expansion.
__device__ __forceinline__ void combine_accumulate_bf16(const int4& payload, float (&values)[8]) {
    const int words[4] = {payload.x, payload.y, payload.z, payload.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        asm volatile("{ .reg .b32 tmp; "
                     "ppu.shl.b32 tmp, %2, 16; ppu.add.f32 %0, %0, tmp; "
                     "ppu.and.b32 tmp, %2, 0xffff0000; ppu.add.f32 %1, %1, tmp; }"
                     : "+f"(values[2 * k]), "+f"(values[2 * k + 1]) : "r"(words[k]));
    }
}

// Accumulate one int4 payload into FP32 values; BF16 uses fused assembly, while other types accumulate element-wise.
template <int kDtypePerInt4, typename dtype_t>
__device__ __forceinline__ void combine_accumulate_payload(const int4& payload, float (&values)[kDtypePerInt4]) {
    if constexpr (std::is_same_v<dtype_t, ppu_bfloat16>) {
        combine_accumulate_bf16(payload, values);
    } else {
        const auto data = reinterpret_cast<const dtype_t*>(&payload);
        #pragma unroll
        for (int k = 0; k < kDtypePerInt4; ++k)
            values[k] += static_cast<float>(data[k]);
    }
}

// Advance multiple hidden tiles while maintaining eight independent loads per batch. The first eight participants
// use cached pointers for eight-way concurrent bulk loads. When the routing fan-out exceeds eight (for example,
// num_topk=10 with enough ranks so one token reaches 9-10 distinct ranks), the remaining participants continue
// with bulk accumulation in pack order instead of falling back to the per-lane scalar path. Accumulation remains
// in pack order (= rank order), preserving bitwise equivalence with the full-scan implementation.
template <int kNumTiles, int kDtypePerInt4, typename dtype_t>
__device__ __forceinline__ void combine_reduce_tiled_int4_compact(
        const CombineView& view, const volatile int* pack_rank, const volatile int* pack_slot,
        const int4* const* cached_x, int num_valid, int hidden_int4, int offset, int4 (&out)[kNumTiles]) {
    static_assert(kNumTiles > 0 and 8 % kNumTiles == 0);
    constexpr int kRanksPerChunk = 8 / kNumTiles;
    const int num_head = num_valid < 8 ? num_valid : 8;
    float values[kNumTiles][kDtypePerInt4] = {};
    #pragma unroll
    for (int base = 0; base < 8; base += kRanksPerChunk) {
        int4 payload[kRanksPerChunk][kNumTiles];
        #pragma unroll
        for (int c = 0; c < kRanksPerChunk; ++c) {
            if (base + c < num_head) {
                #pragma unroll
                for (int tile = 0; tile < kNumTiles; ++tile)
                    payload[c][tile] = ld_nc_global_bulk(cached_x[base + c] + offset + tile * 32);
            }
        }
        #pragma unroll
        for (int c = 0; c < kRanksPerChunk; ++c) {
            if (base + c < num_head) {
                #pragma unroll
                for (int tile = 0; tile < kNumTiles; ++tile)
                    combine_accumulate_payload<kDtypePerInt4, dtype_t>(payload[c][tile], values[tile]);
            }
        }
    }
    // For the few participants beyond eight, recompute addresses from the packed list and keep using bulk loads.
    // num_valid is warp-uniform, so the loop does not diverge; for k<=8 the loop is empty and behavior is unchanged.
    for (int c = 8; c < num_valid; ++c) {
        const int4* tail_x = view.x(pack_rank[c], pack_slot[c], hidden_int4);
        #pragma unroll
        for (int tile = 0; tile < kNumTiles; ++tile)
            combine_accumulate_payload<kDtypePerInt4, dtype_t>(
                    ld_nc_global_bulk(tail_x + offset + tile * 32), values[tile]);
    }
    #pragma unroll
    for (int tile = 0; tile < kNumTiles; ++tile) {
        if constexpr (std::is_same_v<dtype_t, ppu_bfloat16>) {
            auto data = reinterpret_cast<ppu_bfloat162*>(&out[tile]);
            #pragma unroll
            for (int k = 0; k < 4; ++k)
#if defined(DEEPEP_USE_SDK_2V3)
                data[k] = __hg_floats2bfloat162_rn(values[tile][2 * k], values[tile][2 * k + 1]);
#else
                data[k] = __floats2bfloat162_rn(values[tile][2 * k], values[tile][2 * k + 1]);
#endif
        } else {
            auto data = reinterpret_cast<dtype_t*>(&out[tile]);
            #pragma unroll
            for (int k = 0; k < kDtypePerInt4; ++k)
                data[k] = static_cast<dtype_t>(values[tile][k]);
        }
    }
}

template <int kDtypePerInt4, bool kHasBias, typename dtype_t, bool kCachePointers>
__device__ __forceinline__ void combine_reduce_one_token_compact(
        const CombineView& view,
        const volatile int* pack_rank, const volatile int* pack_slot, int num_valid,
        const int4* bias_0_int4, const int4* bias_1_int4,
        int4* recv_int4, float* recv_topk_weights,
        int64_t token_idx, int hidden_int4, int num_topk, int lane_id) {
    // MLP depth. The participant count is bounded by num_topk, so one chunk usually
    // covers a whole token; kept at 8 to match the previous prefetch width.
    constexpr int kChunkSize = 8;
    const int4* cached_x[kCachePointers ? 8 : 1];
    if constexpr (kCachePointers) {
        #pragma unroll
        for (int c = 0; c < 8; ++c)
            cached_x[c] = c < num_valid ? view.x(pack_rank[c], pack_slot[c], hidden_int4) : nullptr;
    }
    constexpr int kNumTiles = 2;
    if (kCachePointers and not kHasBias and hidden_int4 % (32 * kNumTiles) == 0) {
        #pragma unroll 1
        for (int offset = 0; offset < hidden_int4; offset += 32 * kNumTiles) {
            int4 out[kNumTiles];
            combine_reduce_tiled_int4_compact<kNumTiles, kDtypePerInt4, dtype_t>(
                    view, pack_rank, pack_slot, cached_x, num_valid, hidden_int4, offset, out);
            #pragma unroll
            for (int tile = 0; tile < kNumTiles; ++tile) {
                auto packed = make_uint4(out[tile].x, out[tile].y, out[tile].z, out[tile].w);
                LocalStore128CG(recv_int4 + token_idx * hidden_int4 + offset + tile * 32, packed);
            }
        }
    } else {
        #pragma unroll 1
        for (int i = lane_id; i < hidden_int4; i += 32) {
            float bias_acc[kDtypePerInt4] = {0.f};
            if constexpr (kHasBias) {
                int4 b0 = bias_0_int4 != nullptr ? __ldg(bias_0_int4 + token_idx * hidden_int4 + i) : make_int4(0, 0, 0, 0);
                int4 b1 = bias_1_int4 != nullptr ? __ldg(bias_1_int4 + token_idx * hidden_int4 + i) : make_int4(0, 0, 0, 0);
                auto b0v = reinterpret_cast<const dtype_t*>(&b0);
                auto b1v = reinterpret_cast<const dtype_t*>(&b1);
                #pragma unroll
                for (int j = 0; j < kDtypePerInt4; ++j)
                    bias_acc[j] = static_cast<float>(b0v[j]) + static_cast<float>(b1v[j]);
            }

            int4 out_int4;
            combine_reduce_one_int4_compact<kChunkSize, kDtypePerInt4, kHasBias, dtype_t, kCachePointers>(
                    view, pack_rank, pack_slot, num_valid, cached_x, hidden_int4, i, bias_acc, out_int4);
            if (kCachePointers and hidden_int4 % 32 == 0) {
                // Bulk loads use a different lane/register layout and therefore require the matching bulk store.
                auto packed = make_uint4(out_int4.x, out_int4.y, out_int4.z, out_int4.w);
                LocalStore128CG(recv_int4 + token_idx * hidden_int4 + (i & ~31), packed);
            } else {
                recv_int4[token_idx * hidden_int4 + i] = out_int4;
            }
        }
    }

    // Reduce `topk_weights` over the same compact participant list.
    if (lane_id < num_topk) {
        float value = 0;
        for (int c = 0; c < num_valid; ++c)
            value += ld_nc_global(view.topk_weights(pack_rank[c], pack_slot[c], num_topk) + lane_id);
        recv_topk_weights[token_idx * num_topk + lane_id] = value;
    }
}

template<typename dtype_t, int kNumRanks, int kNumThreads, bool kHasBias>
__global__ void __launch_bounds__(kNumThreads, 1)
combine(dtype_t* recv_x, float* recv_topk_weights,
        const dtype_t* x, const float* topk_weights,
        const dtype_t* bias_0, const dtype_t* bias_1,
        const int* src_idx, const int* rank_prefix_matrix, const int* channel_prefix_matrix,
        int* send_head, int num_tokens, int num_recv_tokens, int hidden, int num_topk,
        void** buffer_ptrs, int rank,
        int num_max_send_tokens, int num_recv_buffer_tokens, int num_sms, uint64_t timeout_cycles) {
    const auto thread_id = static_cast<int>(threadIdx.x);
    const auto sm_id = static_cast<int>(blockIdx.x), lane_id = get_lane_id();
    const auto num_channels = num_sms / 2;
    const bool is_sender = sm_id % 2 == 0;
    const int responsible_channel = sm_id / 2;
    EP_DEVICE_ASSERT(num_topk <= 32);

    constexpr int kDtypePerInt4 = sizeof(int4) / sizeof(dtype_t);
    // Keep row width and ring-buffer capacity as runtime values for both JIT and AOT kernels.
    const int hidden_int4 = hidden * sizeof(dtype_t) / sizeof(int4);
    auto x_int4 = reinterpret_cast<const int4*>(x);
    auto bias_0_int4 = reinterpret_cast<const int4*>(bias_0);
    auto bias_1_int4 = reinterpret_cast<const int4*>(bias_1);
    auto recv_int4 = reinterpret_cast<int4*>(recv_x);

    // Compile-time warp<->rank tiling (see `RankWarpTiling` in common/utils.cuh)
    using Tiling = RankWarpTiling<kNumRanks, kNumThreads>;

    if (is_sender) {
        // Workers for sending. The block of one channel always has to serve ALL
        // `kNumRanks` destinations, so the warps get partitioned over the ranks.
        const auto send_warp_id = thread_id / 32;

        // Large ranks: fewer warps than ranks, so one warp owns `ranks_per_warp`
        // destinations with independent cursors and returns a chunk to whichever
        // destination currently has credits, instead of blocking on one of them
        // while the others starve (head-of-line blocking).
        if constexpr (Tiling::ranks_per_warp > 1) {
            constexpr int kRanksPerWarp = Tiling::ranks_per_warp;
            constexpr int kRankGroups = Tiling::rank_groups;  // == num_warps here

            // Per-rank cursors (compile-time sized, kept in registers). Unlike
            // dispatch, `token_end` is per-destination too.
            int64_t token_idx_per_rank[kRanksPerWarp];
            int token_end_per_rank[kRanksPerWarp];
            int cached_tail_per_rank[kRanksPerWarp];
            int cached_head_per_rank[kRanksPerWarp];

            int num_active_ranks = 0;
            #pragma unroll
            for (int j = 0; j < kRanksPerWarp; ++ j) {
                const int send_rank_id = (rank + responsible_channel + send_warp_id + j * kRankGroups) % kNumRanks;
                int token_start_idx, token_end_idx;
                get_combine_send_range<kNumRanks>(rank_prefix_matrix, channel_prefix_matrix, rank, send_rank_id,
                                                  num_channels, responsible_channel, token_start_idx, token_end_idx);
                token_idx_per_rank[j] = token_start_idx;
                token_end_per_rank[j] = token_end_idx;
                cached_tail_per_rank[j] = 0;
                cached_head_per_rank[j] = 0;
                num_active_ranks += (token_start_idx < token_end_idx) ? 1 : 0;
            }

            auto last_progress_time = clock64();
            while (num_active_ranks > 0) {
                // Each round takes up to one chunk for every owned destination with credit
                int round_tokens[kRanksPerWarp];
                int max_round_tokens = 0;
                #pragma unroll
                for (int j = 0; j < kRanksPerWarp; ++ j) {
                    round_tokens[j] = 0;
                    if (token_idx_per_rank[j] >= token_end_per_rank[j])
                        continue;
                    const int num_round_tokens = min(num_max_send_tokens,
                                                     static_cast<int>(token_end_per_rank[j] - token_idx_per_rank[j]));

                    // Non-blocking credit probe: on shortage this destination sits the round out
                    // NOTES: we only consider the worst case, because counting the real numbers are time-consuming
                    int num_used_slots = cached_tail_per_rank[j] - cached_head_per_rank[j];
                    if (num_recv_buffer_tokens - num_used_slots < num_round_tokens) {
                        const int send_rank_id = (rank + responsible_channel + send_warp_id + j * kRankGroups) % kNumRanks;
                        auto view = make_combine_view<kNumRanks>(buffer_ptrs[send_rank_id], num_channels, responsible_channel,
                                                                 num_recv_buffer_tokens, hidden_int4, num_topk);
                        int head = 0;
                        if (lane_id == 0)
                            head = ld_volatile_global(view.head(rank));
                        cached_head_per_rank[j] = __shfl_sync(0xffffffff, head, 0);
                        num_used_slots = cached_tail_per_rank[j] - cached_head_per_rank[j];
                    }
                    if (num_recv_buffer_tokens - num_used_slots >= num_round_tokens) {
                        round_tokens[j] = num_round_tokens;
                        max_round_tokens = max(max_round_tokens, num_round_tokens);
                    }
                }

                // Alternate whole rows between the destinations, so that none of them monopolizes
                // the warp; every row keeps its complete bulk-copy pipeline
                for (int i = 0; i < max_round_tokens; ++ i) {
                    #pragma unroll
                    for (int j = 0; j < kRanksPerWarp; ++ j) {
                        if (i >= round_tokens[j])
                            continue;
                        const int send_rank_id = (rank + responsible_channel + send_warp_id + j * kRankGroups) % kNumRanks;
                        auto view = make_combine_view<kNumRanks>(buffer_ptrs[send_rank_id], num_channels, responsible_channel,
                                                                 num_recv_buffer_tokens, hidden_int4, num_topk);
                        combine_send_one_chunk<kNumRanks, kNumThreads>(
                                view, rank, send_rank_id == rank, x_int4, topk_weights,
                                hidden_int4, num_topk, num_recv_buffer_tokens, lane_id, /*warp_in_rank=*/0,
                                token_idx_per_rank[j] + i, 1, cached_tail_per_rank[j] + i);
                    }
                }

                __syncwarp();
                #pragma unroll
                for (int j = 0; j < kRanksPerWarp; ++ j) {
                    if (round_tokens[j] == 0)
                        continue;
                    token_idx_per_rank[j] += round_tokens[j];
                    cached_tail_per_rank[j] += round_tokens[j];
                    const int send_rank_id = (rank + responsible_channel + send_warp_id + j * kRankGroups) % kNumRanks;
                    auto view = make_combine_view<kNumRanks>(buffer_ptrs[send_rank_id], num_channels, responsible_channel,
                            num_recv_buffer_tokens, hidden_int4, num_topk);
                    if (lane_id == 0)
                        st_release_sys_global(view.tail(rank), cached_tail_per_rank[j]);
                    num_active_ranks -= (token_idx_per_rank[j] >= token_end_per_rank[j]) ? 1 : 0;
                }

                // Timeout only when a whole round makes no progress on any owned rank
                if (max_round_tokens > 0) {
                    last_progress_time = clock64();
                } else if (clock64() - last_progress_time > timeout_cycles) {
                    if (lane_id == 0)
                        printf("DeepEP timeout for combine senders, rank %d, responsible_channel = %d\n", rank, responsible_channel);
                    trap();
                }
            }
        } else {
            // Small ranks: `warps_per_rank` warps cooperate on a single destination.
            constexpr int warps_per_rank = Tiling::warps_per_rank;
            const auto num_threads_per_rank = Tiling::threads_per_rank;
            // EP32 staggers the destination order of send ranks to keep single-warp ownership per queue.
            const auto send_rank_id = (responsible_channel + send_warp_id + (kNumRanks == 32 ? rank : 0)) % kNumRanks;
            const auto send_warp_id_in_rank = send_warp_id / kNumRanks;

            // Calculate pointers by the specific layout
            auto view = make_combine_view<kNumRanks>(buffer_ptrs[send_rank_id], num_channels, responsible_channel,
                                                     num_recv_buffer_tokens, hidden_int4, num_topk);

            // Get tasks
            int token_start_idx, token_end_idx;
            get_combine_send_range<kNumRanks>(rank_prefix_matrix, channel_prefix_matrix, rank, send_rank_id,
                                              num_channels, responsible_channel, token_start_idx, token_end_idx);

            // Iterate over all tokens and send by chunks
            int current_channel_tail_idx = 0;
            int cached_channel_head_idx = 0;
            for (int64_t token_idx = token_start_idx; token_idx < token_end_idx; ) {
                // Check destination queue emptiness, or wait a buffer to be released (rare cases)
                auto start_time = clock64();
                int num_round_tokens = min(num_max_send_tokens, static_cast<int>(token_end_idx - token_idx));
                while (lane_id == 0) {
                    // NOTES: we only consider the worst case, because counting the real numbers are time-consuming
                    if constexpr (kNumRanks >= 16) {
                        if (num_recv_buffer_tokens - (current_channel_tail_idx - cached_channel_head_idx) >= num_round_tokens)
                            break;
                    }
                    cached_channel_head_idx = ld_volatile_global(view.head(rank));
                    int num_used_slots = current_channel_tail_idx - cached_channel_head_idx;
                    if (num_recv_buffer_tokens - num_used_slots >= num_round_tokens)
                        break;

                    // Rare cases to loop again
                    if (clock64() - start_time > timeout_cycles) {
                        printf("DeepEP timeout for combine senders, rank %d, responsible_channel = %d\n", rank, responsible_channel);
                        trap();
                    }
                }
                __syncwarp();

                // Send by chunk
                combine_send_one_chunk<kNumRanks, kNumThreads>(
                        view, rank, send_rank_id == rank, x_int4, topk_weights,
                        hidden_int4, num_topk, num_recv_buffer_tokens, lane_id, send_warp_id_in_rank,
                        token_idx, num_round_tokens, current_channel_tail_idx);

                token_idx += num_round_tokens;
                current_channel_tail_idx += num_round_tokens;

                // Move tail index
                // NOTES: here all warps of the rank should share the same new tail
                if constexpr (warps_per_rank == 1) {
                    __syncwarp();
                } else {
                    asm volatile("ppu.bar.sync %0, %1;" :: "r"(send_rank_id), "r"(num_threads_per_rank));
                }
                if (lane_id == 0 and send_warp_id_in_rank == 0)
                    st_release_sys_global(view.tail(rank), current_channel_tail_idx);
            }
        }
    } else {
        // Workers for receiving
        // One warp for moving the queue head, others for reduction
        constexpr int num_recv_warps = kNumThreads / 32;
        constexpr int kRanksPerLane = RankLaneTiling<kNumRanks>::ranks_per_lane;
        constexpr bool kSlotsInShared = RankLaneTiling<kNumRanks>::slots_in_shared;
        // Compact reduce (ballot-packed participant list) from 16 ranks on, where the
        // rank-indexed scan is mostly misses: a token only reaches the ranks hosting its
        // top-k experts, so ~6.5 of 16 slots are valid (2.5x waste), 4.6x at 32, 9x at 64.
        // Packing makes the reduce trip count track the routing fan-out instead of the rank
        // count. NOTES: measured end-to-end throughput at 16 ranks is unchanged (the kernel is
        // bound by inter-rank transfer, not by the reduce) -- this only removes wasted work.
        constexpr bool kUseCompact = kNumRanks >= 16;
        const auto recv_warp_id = thread_id / 32;
        EP_STATIC_ASSERT(kNumThreads > 32, "Need at least one head updater plus one reducer warp");
        EP_DEVICE_ASSERT(thread_id >= 0 and kNumThreads % 32 == 0);

        // Shared head, tail and retired flags for receiver warps
        __shared__ volatile int warp_channel_head_idx[num_recv_warps][kNumRanks];
        __shared__ volatile int channel_tail_idx[kNumRanks];
        __shared__ volatile bool warp_retired[num_recv_warps];
        // Per-rank sparse slot table (9..31 ranks): rank-indexed heads, scanned in full.
        __shared__ volatile int shared_slot_indices[(kSlotsInShared and not kUseCompact) ? num_recv_warps : 1]
                                                   [(kSlotsInShared and not kUseCompact) ? kNumRanks : 1];
        // Compact participant list (>=32 ranks): only the ranks that actually sent this
        // token (<= num_topk of them), packed dense in ascending rank order, so the reduce
        // trip count tracks the routing fan-out instead of kNumRanks.
        __shared__ volatile int shared_pack_rank[kUseCompact ? num_recv_warps : 1]
                                                [kUseCompact ? kNumRanks : 1];
        __shared__ volatile int shared_pack_slot[kUseCompact ? num_recv_warps : 1]
                                                [kUseCompact ? kNumRanks : 1];

        if (thread_id < num_recv_warps)
            warp_retired[thread_id] = false;
        #pragma unroll
        for (int j = 0; j < kRanksPerLane; ++ j) {
            const int r = lane_id + j * 32;
            if (r < kNumRanks)
                warp_channel_head_idx[recv_warp_id][r] = 0;
        }
        if (thread_id < kNumRanks)
            channel_tail_idx[thread_id] = 0;
        asm volatile("ppu.bar.sync 0, %0;" :: "r"(kNumThreads));

        // Channel metadata of our OWN buffer; the producer index is the source rank
        const auto view = make_combine_view<kNumRanks>(buffer_ptrs[rank], num_channels, responsible_channel,
                                                       num_recv_buffer_tokens, hidden_int4, num_topk);

        if (thread_id < 32) {
            // Queue head updater. Lane `l` owns the ranks `{l, l + 32, ...}`, so a
            // single warp still covers more than 32 ranks.
            int last_head[kRanksPerLane];
            #pragma unroll
            for (int j = 0; j < kRanksPerLane; ++ j)
                last_head[j] = 0;

            while (lane_id < kNumRanks or kRanksPerLane > 1) {
                // Check retired
                bool retired = true;
                #pragma unroll
                for (int i = 1; i < num_recv_warps; ++ i)
                    retired = retired and warp_retired[i];
                if (retired)
                    break;

                #pragma unroll
                for (int j = 0; j < kRanksPerLane; ++ j) {
                    const int r = lane_id + j * 32;
                    if (r >= kNumRanks)
                        continue;

                    // Update queue tail
                    channel_tail_idx[r] = ld_acquire_sys_global(view.tail(r));

                    // Update minimum head
                    int min_head = std::numeric_limits<int>::max();
                    #pragma unroll
                    for (int i = 1; i < num_recv_warps; ++ i) if (not warp_retired[i])
                        min_head = min(min_head, warp_channel_head_idx[i][r]);
                    if (min_head != std::numeric_limits<int>::max() and min_head > last_head[j])
                        st_relaxed_sys_global(view.head(r), last_head[j] = min_head);
                }
            }
        } else {
            // Receivers
            // The same tokens as the dispatch process
            int token_start_idx, token_end_idx;
            get_channel_task_range(num_recv_tokens, num_channels, responsible_channel, token_start_idx, token_end_idx);

            // Iterate over all tokens and combine
            for (int64_t token_idx = token_start_idx + recv_warp_id - 1; token_idx < token_end_idx; token_idx += num_recv_warps - 1) {
                // Read expected head; lane `l` owns the ranks `{l, l + 32, ...}`
                int expected_head[kRanksPerLane];
                #pragma unroll
                for (int j = 0; j < kRanksPerLane; ++ j) {
                    const int r = lane_id + j * 32;
                    expected_head[j] = (r < kNumRanks) ? ld_nc_global(send_head + token_idx * kNumRanks + r) : -1;
                }

                // Wait until every CONTRIBUTING rank has published this token. Ranks
                // that skipped it carry a negative head (rewritten by
                // `cached_notify_combine`) and are not waited on.
                // NOTES: all 32 lanes take part, so the mask is always full -- the old
                // `(1 << kNumRanks) - 1` is undefined behaviour once kNumRanks == 32.
                auto start_time = clock64();
                while (true) {
                    bool waiting = false;
                    #pragma unroll
                    for (int j = 0; j < kRanksPerLane; ++ j) {
                        const int r = lane_id + j * 32;
                        waiting = waiting or (r < kNumRanks and expected_head[j] >= 0 and
                                              channel_tail_idx[r] <= expected_head[j]);
                    }
                    if (not __any_sync(0xffffffff, waiting))
                        break;

                    // Timeout check
                    if (clock64() - start_time > timeout_cycles) {
                        if (lane_id == 0)
                            printf("DeepEP timeout for combine receivers, rank %d, responsible_channel = %d, expect = %d\n", rank, responsible_channel, expected_head[0]);
                        trap();
                    }
                }

                __syncwarp();

                // Reduce this token. Three rank regimes: >=32 packs participants densely,
                // 9..31 scans a rank-indexed sparse table, <=8 keeps slots in registers.
                if constexpr (kSlotsInShared and kUseCompact) {
                    // Each lane owns ranks {lane, lane+32, ...}. A warp ballot marks which
                    // are valid for this token; a prefix popcount gives each valid rank its
                    // dense slot. Packed in ascending rank order, so the accumulation order
                    // (and the bit-exact result) matches the old full-width scan.
                    volatile int* pack_rank = shared_pack_rank[recv_warp_id];
                    volatile int* pack_slot = shared_pack_slot[recv_warp_id];
                    int num_valid = 0;
                    #pragma unroll
                    for (int j = 0; j < kRanksPerLane; ++ j) {
                        const int r = lane_id + j * 32;
                        const int slot = (r < kNumRanks and expected_head[j] >= 0)
                                       ? expected_head[j] % num_recv_buffer_tokens : -1;
                        const unsigned mask = __ballot_sync(0xffffffff, slot >= 0);
                        if (slot >= 0) {
                            const int pos = num_valid + __popc(mask & ((1u << lane_id) - 1));
                            pack_rank[pos] = r;
                            pack_slot[pos] = slot;
                        }
                        num_valid += __popc(mask);
                    }
                    __syncwarp();
                    // The bulk-tiled fast path also covers tokens with fan-out above eight: the first eight use
                    // cached pointers and the remainder are accumulated from the packed tail. Fan-out above eight
                    // requires hidden_int4 % 64 == 0 to enter the tiled branch; otherwise the non-tiled cached path
                    // would process only the first eight ranks and omit the tail.
                    if (not kHasBias and hidden_int4 >= 256 and num_valid >= 4 and
                        (num_valid <= 8 or hidden_int4 % (32 * 2) == 0)) {
                        combine_reduce_one_token_compact<kDtypePerInt4, kHasBias, dtype_t, true>(
                                view, pack_rank, pack_slot, num_valid, bias_0_int4, bias_1_int4,
                                recv_int4, recv_topk_weights, token_idx, hidden_int4, num_topk, lane_id);
                    } else {
                        combine_reduce_one_token_compact<kDtypePerInt4, kHasBias, dtype_t, false>(
                                view, pack_rank, pack_slot, num_valid, bias_0_int4, bias_1_int4,
                                recv_int4, recv_topk_weights, token_idx, hidden_int4, num_topk, lane_id);
                    }
                } else if constexpr (kSlotsInShared) {
                    // Every lane writes only the ranks it owns: no shuffles at all, and
                    // consecutive lanes touch consecutive words (no bank conflict).
                    volatile int* slot_indices = shared_slot_indices[recv_warp_id];
                    #pragma unroll
                    for (int j = 0; j < kRanksPerLane; ++ j) {
                        const int r = lane_id + j * 32;
                        if (r < kNumRanks)
                            slot_indices[r] = expected_head[j] >= 0 ? expected_head[j] % num_recv_buffer_tokens : -1;
                    }
                    __syncwarp();
                    combine_reduce_one_token<kNumRanks, kDtypePerInt4, kHasBias, dtype_t>(
                            view, slot_indices, bias_0_int4, bias_1_int4, recv_int4, recv_topk_weights,
                            token_idx, hidden_int4, num_topk, lane_id);
                } else {
                    int slot_indices[kNumRanks];
                    #pragma unroll
                    for (int i = 0; i < kNumRanks; ++ i) {
                        auto expected_head_i = __shfl_sync(0xffffffff, expected_head[i / 32], i % 32);
                        slot_indices[i] = expected_head_i >= 0 ? expected_head_i % num_recv_buffer_tokens : -1;
                    }
                    combine_reduce_one_token<kNumRanks, kDtypePerInt4, kHasBias, dtype_t>(
                            view, static_cast<const int*>(slot_indices), bias_0_int4, bias_1_int4,
                            recv_int4, recv_topk_weights, token_idx, hidden_int4, num_topk, lane_id);
                }

                // Update head
                // NOTES: a skipped token reports the head of the NEXT real one (not + 1),
                // because we have not consumed that slot yet.
                __syncwarp();
                #pragma unroll
                for (int j = 0; j < kRanksPerLane; ++ j) {
                    const int r = lane_id + j * 32;
                    if (r < kNumRanks)
                        warp_channel_head_idx[recv_warp_id][r] =
                                (expected_head[j] < 0) ? -expected_head[j] - 1 : expected_head[j] + 1;
                }
            }

            // Retired
            __syncwarp();
            if (lane_id == 0)
                warp_retired[recv_warp_id] = true;
        }
    }
}

} // namespace deep_ep::legacy::intranode
