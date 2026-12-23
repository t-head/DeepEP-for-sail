#pragma once

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/impls/bucket/lsa_reduce.cuh>
#include <deep_ep/layout/bucket/chunk.cuh>
#include <deep_ep/layout/bucket/workspace.cuh>

namespace deep_ep::bucket {

// L1-bypassing tail stores for sub-512B ragged tails so per-step ring sync needs zero L1 flush.
__device__ __forceinline__ void ring_store_tail_remote(void* ptr, const float4& val) {
    const auto* u = reinterpret_cast<const uint64_t*>(&val);
    auto* dst = static_cast<uint64_t*>(ptr);
    ptx::st_relaxed_sys(dst, u[0]);
    ptx::st_relaxed_sys(dst + 1, u[1]);
}

__device__ __forceinline__ void ring_store_tail_local(void* ptr, const float4& val) {
    __stcg(static_cast<float4*>(ptr), val);
}

// Double-buffered local bulk load -> posted remote bulk store (RS Step 0 & Direct AG forward).
// Aligns `remote_dst_ptr` to 512 bytes via a tiny head prologue (zero overhead when already aligned)
// so non-power-of-2 rank counts (e.g. 48) and arbitrary shard sizes never issue unaligned remote bulk stores.
template <int kNumWarps, int kUnroll = 4, bool kAlignDst = false, bool kDoubleBuf = true>
__device__ __forceinline__ void ring_copy_send(void* remote_dst_ptr, const void* local_src_ptr,
                                               const int& num_bytes, const int& warp_idx, const int& lane_idx) {
    auto* dst = static_cast<int8_t*>(remote_dst_ptr);
    const auto* src = static_cast<const int8_t*>(local_src_ptr);
    int rem_bytes = num_bytes;
    if constexpr (kAlignDst) {
        const int misalign = static_cast<int>(reinterpret_cast<uintptr_t>(dst) & (kNumBulkBytes - 1));
        const int head_bytes = misalign == 0 ? 0 : min(rem_bytes, kNumBulkBytes - misalign);
        if (head_bytes > 0) {
            const int head_vecs = head_bytes / static_cast<int>(sizeof(float4));
            if (warp_idx == 0) {
                if (lane_idx < head_vecs) {
                    const int off = lane_idx * static_cast<int>(sizeof(float4));
                    ring_store_tail_remote(dst + off, __ldcg(reinterpret_cast<const float4*>(src + off)));
                }
                __ppu_threadfence_system_uncache();
                __syncwarp();
            }
            dst += head_bytes;
            src += head_bytes;
            rem_bytes -= head_bytes;
        }
    }
    constexpr int kStepBytes = kUnroll * kNumBulkBytes;
    const int num_steps = kDoubleBuf ? (rem_bytes / kStepBytes) : 0;
    if constexpr (kDoubleBuf) {
        int s = warp_idx;
        if (s < num_steps) {
            uint4 v[2][kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u)
                ptx::bulk_load_cg(v[0][u], src + s * kStepBytes + u * kNumBulkBytes);
            for (; s + 2 * kNumWarps < num_steps; s += 2 * kNumWarps) {
                #pragma unroll
                for (int phase = 0; phase < 2; ++ phase) {
                    const int cur_off = (s + phase * kNumWarps) * kStepBytes;
                    const int nxt_off = (s + (phase + 1) * kNumWarps) * kStepBytes;
                    const int nxt = phase ^ 1;
                    #pragma unroll
                    for (int u = 0; u < kUnroll; ++ u)
                        ptx::bulk_load_cg(v[nxt][u], src + nxt_off + u * kNumBulkBytes);
                    #pragma unroll
                    for (int u = 0; u < kUnroll; ++ u)
                        lsa_bulk_store_remote(dst + cur_off + u * kNumBulkBytes, v[phase][u]);
                }
            }
            if (s + kNumWarps < num_steps) {
                const int cur_off = s * kStepBytes;
                const int nxt_off = (s + kNumWarps) * kStepBytes;
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u)
                    ptx::bulk_load_cg(v[1][u], src + nxt_off + u * kNumBulkBytes);
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u)
                    lsa_bulk_store_remote(dst + cur_off + u * kNumBulkBytes, v[0][u]);
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u)
                    lsa_bulk_store_remote(dst + nxt_off + u * kNumBulkBytes, v[1][u]);
            } else {
                const int cur_off = s * kStepBytes;
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u)
                    lsa_bulk_store_remote(dst + cur_off + u * kNumBulkBytes, v[0][u]);
            }
        }
    }
    const int step_end = num_steps * kStepBytes;
    const int num_rem_blocks = (rem_bytes - step_end) / kNumBulkBytes;
    for (int b = warp_idx; b < num_rem_blocks; b += kNumWarps) {
        const int off = step_end + b * kNumBulkBytes;
        uint4 v;
        ptx::bulk_load_cg(v, src + off);
        lsa_bulk_store_remote(dst + off, v);
    }
    const int tail_begin = step_end + num_rem_blocks * kNumBulkBytes;
    if (tail_begin < rem_bytes) {
        const int num_vecs = (rem_bytes - tail_begin) / static_cast<int>(sizeof(float4));
        if (warp_idx == 0) {
            if (lane_idx < num_vecs) {
                const int off = tail_begin + lane_idx * static_cast<int>(sizeof(float4));
                ring_store_tail_remote(dst + off, __ldcg(reinterpret_cast<const float4*>(src + off)));
            }
            __ppu_threadfence_system_uncache();
            __syncwarp();
        }
    }
}

// Double-buffered local recv slot + local input -> posted remote bulk store (intermediate RS steps).
template <int kNumWarps, int kUnroll = 2, bool kDoubleBuf = true>
__device__ __forceinline__ void ring_reduce_send(void* remote_dst_ptr, const void* local_recv_ptr,
                                                 const void* local_src_ptr, const int& num_bytes,
                                                 const int& warp_idx, const int& lane_idx) {
    auto* dst = static_cast<int8_t*>(remote_dst_ptr);
    const auto* recv = static_cast<const int8_t*>(local_recv_ptr);
    const auto* src = static_cast<const int8_t*>(local_src_ptr);
    constexpr int kStepBytes = kUnroll * kNumBulkBytes;
    const int num_steps = kDoubleBuf ? (num_bytes / kStepBytes) : 0;
    if constexpr (kDoubleBuf) {
        int s = warp_idx;
        if (s < num_steps) {
            uint4 a[2][kUnroll], b[2][kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u) {
                ptx::bulk_load_cg(a[0][u], recv + s * kStepBytes + u * kNumBulkBytes);
                ptx::bulk_load_cg(b[0][u], src + s * kStepBytes + u * kNumBulkBytes);
            }
            for (; s + 2 * kNumWarps < num_steps; s += 2 * kNumWarps) {
                #pragma unroll
                for (int phase = 0; phase < 2; ++ phase) {
                    const int cur_off = (s + phase * kNumWarps) * kStepBytes;
                    const int nxt_off = (s + (phase + 1) * kNumWarps) * kStepBytes;
                    const int nxt = phase ^ 1;
                    #pragma unroll
                    for (int u = 0; u < kUnroll; ++ u) {
                        ptx::bulk_load_cg(a[nxt][u], recv + nxt_off + u * kNumBulkBytes);
                        ptx::bulk_load_cg(b[nxt][u], src + nxt_off + u * kNumBulkBytes);
                    }
                    #pragma unroll
                    for (int u = 0; u < kUnroll; ++ u) {
                        auto sum = add_f32x4(a[phase][u], b[phase][u]);
                        lsa_bulk_store_remote(dst + cur_off + u * kNumBulkBytes, sum);
                    }
                }
            }
            if (s + kNumWarps < num_steps) {
                const int cur_off = s * kStepBytes;
                const int nxt_off = (s + kNumWarps) * kStepBytes;
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u) {
                    ptx::bulk_load_cg(a[1][u], recv + nxt_off + u * kNumBulkBytes);
                    ptx::bulk_load_cg(b[1][u], src + nxt_off + u * kNumBulkBytes);
                }
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u) {
                    auto sum = add_f32x4(a[0][u], b[0][u]);
                    lsa_bulk_store_remote(dst + cur_off + u * kNumBulkBytes, sum);
                }
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u) {
                    auto sum = add_f32x4(a[1][u], b[1][u]);
                    lsa_bulk_store_remote(dst + nxt_off + u * kNumBulkBytes, sum);
                }
            } else {
                const int cur_off = s * kStepBytes;
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u) {
                    auto sum = add_f32x4(a[0][u], b[0][u]);
                    lsa_bulk_store_remote(dst + cur_off + u * kNumBulkBytes, sum);
                }
            }
        }
    }
    const int step_end = num_steps * kStepBytes;
    const int num_rem_blocks = (num_bytes - step_end) / kNumBulkBytes;
    for (int b_idx = warp_idx; b_idx < num_rem_blocks; b_idx += kNumWarps) {
        const int off = step_end + b_idx * kNumBulkBytes;
        uint4 a, b;
        ptx::bulk_load_cg(a, recv + off);
        ptx::bulk_load_cg(b, src + off);
        auto sum = add_f32x4(a, b);
        lsa_bulk_store_remote(dst + off, sum);
    }
    const int tail_begin = step_end + num_rem_blocks * kNumBulkBytes;
    if (tail_begin < num_bytes) {
        const int num_vecs = (num_bytes - tail_begin) / static_cast<int>(sizeof(float4));
        if (warp_idx == 0) {
            if (lane_idx < num_vecs) {
                const int off = tail_begin + lane_idx * static_cast<int>(sizeof(float4));
                const auto sum = ptx::fadd4(__ldcg(reinterpret_cast<const float4*>(recv + off)),
                                            __ldcg(reinterpret_cast<const float4*>(src + off)));
                ring_store_tail_remote(dst + off, sum);
            }
            __ppu_threadfence_system_uncache();
            __syncwarp();
        }
    }
}

// Final step of Reduce-Scatter: local recv + local src (* scale) -> local output,
// and optionally (for All-Reduce) fused forward to remote_dst_ptr in the same register pass.
// Aligns `local_dst_ptr` (which shares 512B alignment with `remote_dst_ptr`) via a tiny head prologue.
template <int kNumWarps, bool kWithScale, bool kForwardRemote, int kUnroll = 2, bool kDoubleBuf = true>
__device__ __forceinline__ void ring_reduce_finish(void* local_dst_ptr, void* remote_dst_ptr,
                                                   const void* local_recv_ptr, const void* local_src_ptr,
                                                   const int& num_bytes, const float& scale,
                                                   const int& warp_idx, const int& lane_idx) {
    auto* local_dst = static_cast<int8_t*>(local_dst_ptr);
    auto* remote_dst = static_cast<int8_t*>(remote_dst_ptr);
    const auto* recv = static_cast<const int8_t*>(local_recv_ptr);
    const auto* src = static_cast<const int8_t*>(local_src_ptr);
    int rem_bytes = num_bytes;
    if constexpr (kForwardRemote) {
        const int misalign = static_cast<int>(reinterpret_cast<uintptr_t>(local_dst) & (kNumBulkBytes - 1));
        const int head_bytes = misalign == 0 ? 0 : min(rem_bytes, kNumBulkBytes - misalign);
        if (head_bytes > 0) {
            const int head_vecs = head_bytes / static_cast<int>(sizeof(float4));
            if (warp_idx == 0) {
                if (lane_idx < head_vecs) {
                    const int off = lane_idx * static_cast<int>(sizeof(float4));
                    auto sum = ptx::fadd4(__ldcg(reinterpret_cast<const float4*>(recv + off)),
                                          __ldcg(reinterpret_cast<const float4*>(src + off)));
                    if constexpr (kWithScale)
                        sum = ptx::fmul4(sum, scale);
                    ring_store_tail_remote(remote_dst + off, sum);
                    ring_store_tail_local(local_dst + off, sum);
                }
                __ppu_threadfence_system_uncache();
                __syncwarp();
            }
            local_dst += head_bytes;
            remote_dst += head_bytes;
            recv += head_bytes;
            src += head_bytes;
            rem_bytes -= head_bytes;
        }
    }
    constexpr int kStepBytes = kUnroll * kNumBulkBytes;
    const int num_steps = kDoubleBuf ? (rem_bytes / kStepBytes) : 0;
    if constexpr (kDoubleBuf) {
        int s = warp_idx;
        if (s < num_steps) {
            uint4 a[2][kUnroll], b[2][kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u) {
                ptx::bulk_load_cg(a[0][u], recv + s * kStepBytes + u * kNumBulkBytes);
                ptx::bulk_load_cg(b[0][u], src + s * kStepBytes + u * kNumBulkBytes);
            }
            for (; s + 2 * kNumWarps < num_steps; s += 2 * kNumWarps) {
                #pragma unroll
                for (int phase = 0; phase < 2; ++ phase) {
                    const int cur_off = (s + phase * kNumWarps) * kStepBytes;
                    const int nxt_off = (s + (phase + 1) * kNumWarps) * kStepBytes;
                    const int nxt = phase ^ 1;
                    #pragma unroll
                    for (int u = 0; u < kUnroll; ++ u) {
                        ptx::bulk_load_cg(a[nxt][u], recv + nxt_off + u * kNumBulkBytes);
                        ptx::bulk_load_cg(b[nxt][u], src + nxt_off + u * kNumBulkBytes);
                    }
                    #pragma unroll
                    for (int u = 0; u < kUnroll; ++ u) {
                        auto sum = add_f32x4(a[phase][u], b[phase][u]);
                        if constexpr (kWithScale)
                            sum = mul_f32x4(sum, scale);
                        if constexpr (kForwardRemote)
                            lsa_bulk_store_remote(remote_dst + cur_off + u * kNumBulkBytes, sum);
                        lsa_bulk_store_local(local_dst + cur_off + u * kNumBulkBytes, sum);
                    }
                }
            }
            if (s + kNumWarps < num_steps) {
                const int cur_off = s * kStepBytes;
                const int nxt_off = (s + kNumWarps) * kStepBytes;
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u) {
                    ptx::bulk_load_cg(a[1][u], recv + nxt_off + u * kNumBulkBytes);
                    ptx::bulk_load_cg(b[1][u], src + nxt_off + u * kNumBulkBytes);
                }
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u) {
                    auto sum = add_f32x4(a[0][u], b[0][u]);
                    if constexpr (kWithScale)
                        sum = mul_f32x4(sum, scale);
                    if constexpr (kForwardRemote)
                        lsa_bulk_store_remote(remote_dst + cur_off + u * kNumBulkBytes, sum);
                    lsa_bulk_store_local(local_dst + cur_off + u * kNumBulkBytes, sum);
                }
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u) {
                    auto sum = add_f32x4(a[1][u], b[1][u]);
                    if constexpr (kWithScale)
                        sum = mul_f32x4(sum, scale);
                    if constexpr (kForwardRemote)
                        lsa_bulk_store_remote(remote_dst + nxt_off + u * kNumBulkBytes, sum);
                    lsa_bulk_store_local(local_dst + nxt_off + u * kNumBulkBytes, sum);
                }
            } else {
                const int cur_off = s * kStepBytes;
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u) {
                    auto sum = add_f32x4(a[0][u], b[0][u]);
                    if constexpr (kWithScale)
                        sum = mul_f32x4(sum, scale);
                    if constexpr (kForwardRemote)
                        lsa_bulk_store_remote(remote_dst + cur_off + u * kNumBulkBytes, sum);
                    lsa_bulk_store_local(local_dst + cur_off + u * kNumBulkBytes, sum);
                }
            }
        }
    }
    const int step_end = num_steps * kStepBytes;
    const int num_rem_blocks = (rem_bytes - step_end) / kNumBulkBytes;
    for (int b_idx = warp_idx; b_idx < num_rem_blocks; b_idx += kNumWarps) {
        const int off = step_end + b_idx * kNumBulkBytes;
        uint4 a, b;
        ptx::bulk_load_cg(a, recv + off);
        ptx::bulk_load_cg(b, src + off);
        auto sum = add_f32x4(a, b);
        if constexpr (kWithScale)
            sum = mul_f32x4(sum, scale);
        if constexpr (kForwardRemote)
            lsa_bulk_store_remote(remote_dst + off, sum);
        lsa_bulk_store_local(local_dst + off, sum);
    }
    const int tail_begin = step_end + num_rem_blocks * kNumBulkBytes;
    if (tail_begin < rem_bytes) {
        const int num_vecs = (rem_bytes - tail_begin) / static_cast<int>(sizeof(float4));
        if (warp_idx == 0) {
            if (lane_idx < num_vecs) {
                const int off = tail_begin + lane_idx * static_cast<int>(sizeof(float4));
                auto sum = ptx::fadd4(__ldcg(reinterpret_cast<const float4*>(recv + off)),
                                      __ldcg(reinterpret_cast<const float4*>(src + off)));
                if constexpr (kWithScale)
                    sum = ptx::fmul4(sum, scale);
                if constexpr (kForwardRemote)
                    ring_store_tail_remote(remote_dst + off, sum);
                ring_store_tail_local(local_dst + off, sum);
            }
            if constexpr (kForwardRemote)
                __ppu_threadfence_system_uncache();
            __syncwarp();
        }
    }
}

// Unified Push-Only Multi-Channel-Per-SM Ring kernel for pure LSA Reduce-Scatter and All-Reduce.
// - 100% posted remote bulk writes (0 remote loads), 0 per-step L1/L2 wbinv flushes.
// - Multiple independent warp-group ring channels per SM (`kNumChannelsPerSM`) overlap fence/wait
//   bubbles across channels inside each SM, saturating full ICN bandwidth with minimal SMs.
// - Supports both full-bisection switches (`kMultiRing = false`, canonical `+1` ring with zero
//   table overhead) and direct-connect meshes (`kMultiRing = true`, per-channel edge-disjoint
//   Hamiltonian ring routing table).
// - All-Reduce uses Direct-to-Output All-Gather: AG steps write directly into `next_rank`'s output
//   buffer, eliminating `(N-1)` local output writes and the entire final AG copy step.
// - Overlaps slice `c`'s terminal step with slice `c+1`'s Step 0 remote send so ICN TX stays busy.
// - O(1) registers/smem/signals per channel: scales identically from 2 to 64+ LSA ranks.
template <int kNumRanks, int kNumSMs, int kNumThreads,
          int64_t kNumTimeoutCycles, bool kWithScale, int kContextIdx,
          bool kIsAllReduce, bool kSyncSlots, bool kMultiRing = false,
          int kSlotBytes = 512 * 1024, int kNumRingSlots = 4,
          int kNumChannelsPerSM = 8>
__device__ __forceinline__ void
lsa_ring_collective_impl(const pcclDevComm_t& pccl_dev_comm, const pcclWindow_t& window,
                            void* workspace_ptr,
                            void* buffer,
                            const float& scale,
                            const int& num_buckets,
                            const comm::BucketList& buckets,
                            const int& max_slice_bytes,
                            const layout::LsaRingTable* ring_table_ptr = nullptr) {
    constexpr int kNumWarps = kNumThreads / 32;
    constexpr int kTotalChannels = kNumSMs * kNumChannelsPerSM;
    constexpr int kWarpsPerChannel = kNumWarps / kNumChannelsPerSM;
    constexpr int kThreadsPerChannel = kWarpsPerChannel * 32;

    EP_STATIC_ASSERT(kNumRanks >= 2 and kNumRanks <= kNumMaxNVLRanks, "Invalid LSA rank count");
    EP_STATIC_ASSERT(kNumChannelsPerSM >= 1 and kNumChannelsPerSM <= 8 and kNumWarps % kNumChannelsPerSM == 0,
                     "Invalid channels per SM");
    EP_STATIC_ASSERT(kNumRingSlots >= 2, "Ring requires at least 2 slots");
    EP_STATIC_ASSERT(kTotalChannels <= layout::LsaSyncSignals::kNumMaxRingChannels,
                     "Ring channels exceed persistent signal capacity");
    EP_STATIC_ASSERT(static_cast<int64_t>(kTotalChannels) * kNumRingSlots * kSlotBytes <= layout::ChunkStorage::kNumBytes,
                     "Ring slots exceed chunk storage capacity");

    const int sm_idx = static_cast<int>(blockIdx.x);
    const int thread_idx = static_cast<int>(threadIdx.x);
    const int warp_idx = ptx::get_warp_idx();
    const int lane_idx = ptx::get_lane_idx();
    const int rank_idx = pcclTeamLsa(pccl_dev_comm).rank;

    const int local_chan_idx = warp_idx / kWarpsPerChannel;
    const int chan_warp_idx = warp_idx % kWarpsPerChannel;
    const int chan_thread_idx = thread_idx % kThreadsPerChannel;
    const int chan_idx = sm_idx * kNumChannelsPerSM + local_chan_idx;

    const comm::PCCLGin gin(pccl_dev_comm, window, 0);
    auto& workspace = *static_cast<layout::BucketWorkspace*>(workspace_ptr);
    auto& bucket_signals = workspace.signals[kContextIdx];
    auto& chan_state = bucket_signals.lsa_sync.ring_channels[chan_idx];

    // Synchronize per-CTA on entry/exit whenever ChunkStorage may be shared across contexts or
    // when the ring slot layout changed on this context. Steady-state single-context calls with a
    // fixed layout rely solely on persistent monotonic per-channel credits (zero grid barriers).
    if constexpr (kSyncSlots) {
        lsa_block_barrier<kNumRanks, kNumSMs, kNumThreads, kNumTimeoutCycles, /*kWaitWrites=*/false>(
            gin, bucket_signals.lsa_sync, rank_idx, sm_idx, thread_idx);
    }

    // Unidirectional ring neighbors: canonical `+1` on switches, per-channel edge-disjoint table on meshes.
    constexpr int kStride = 1;
    const int num_active_channels = kMultiRing ? ring_table_ptr->active_channels : kTotalChannels;
    const bool chan_active = (not kMultiRing) or (chan_idx < num_active_channels);
    // Interleave rings across SMs (`sm_idx % num_rings`) so consecutive CTAs cover all disjoint
    // physical links evenly and align 1-to-1 with round-robin CE dispatch when SMs >= num_rings.
    const int ring_idx = (kMultiRing and chan_active)
        ? ((kNumSMs >= ring_table_ptr->num_rings)
               ? (sm_idx % ring_table_ptr->num_rings)
               : (chan_idx % ring_table_ptr->num_rings))
        : 0;
    const int next_rank = (kMultiRing and chan_active)
        ? static_cast<int>(ring_table_ptr->next_rank[ring_idx])
        : ((rank_idx + kStride) % kNumRanks);
    const int prev_rank = (kMultiRing and chan_active)
        ? static_cast<int>(ring_table_ptr->prev_rank[ring_idx])
        : ((rank_idx - kStride + kNumRanks) % kNumRanks);

    // Keep per-channel constant pointers in shared memory so they are not held live in vector
    // registers across the double-buffered bulk inner loops (maintaining zero register spills
    // at 1024 threads across single- and multi-context 2..64+ rank builds).
    struct ChanPtrs {
        int8_t* next_buf;
        int8_t* my_slots_base;
        int8_t* next_slots_base;
        int64_t* my_tail_ptr;
        int64_t* my_head_ptr;
        int64_t* next_tail_ptr;
        int64_t* prev_head_ptr;
        int64_t send_seq;
        int64_t recv_seq;
    };
    __shared__ int64_t shard_offsets[comm::kNumMaxBuckets];
    __shared__ int64_t shard_sizes[comm::kNumMaxBuckets];
    __shared__ ChanPtrs s_chan[kNumChannelsPerSM];
    __shared__ uint8_t s_ring_shards[kMultiRing ? kNumChannelsPerSM : 1][kMultiRing ? kNumRanks : 1];
    for (int i = thread_idx; i < num_buckets; i += kNumThreads) {
        shard_offsets[i] = buckets[i].offset;
        shard_sizes[i] = kIsAllReduce ? (buckets[i].num_bytes / kNumRanks) : buckets[i].num_bytes;
    }
    int8_t* const local_buf = static_cast<int8_t*>(buffer);
    if constexpr (kMultiRing) {
        if (chan_active) {
            for (int s = chan_thread_idx; s < kNumRanks; s += kThreadsPerChannel)
                s_ring_shards[local_chan_idx][s] = ring_table_ptr->shards[ring_idx][s];
        }
    }
    if (chan_active and chan_thread_idx == 0) {
        int8_t* my_slots = workspace.chunk_storage.data +
            static_cast<int64_t>(chan_idx) * kNumRingSlots * kSlotBytes;
        s_chan[local_chan_idx].next_buf = kIsAllReduce ? gin.get_sym_ptr<pcclTeamTagLsa>(local_buf, next_rank) : nullptr;
        s_chan[local_chan_idx].my_slots_base = my_slots;
        s_chan[local_chan_idx].next_slots_base = gin.get_sym_ptr<pcclTeamTagLsa>(my_slots, next_rank);
        s_chan[local_chan_idx].my_tail_ptr = &chan_state.tail;
        s_chan[local_chan_idx].my_head_ptr = &chan_state.head;
        s_chan[local_chan_idx].next_tail_ptr = gin.get_sym_ptr<pcclTeamTagLsa>(&chan_state.tail, next_rank);
        s_chan[local_chan_idx].prev_head_ptr = gin.get_sym_ptr<pcclTeamTagLsa>(&chan_state.head, prev_rank);
        s_chan[local_chan_idx].send_seq = ptx::ld_volatile<int64_t>(&chan_state.send_seq);
        s_chan[local_chan_idx].recv_seq = ptx::ld_volatile<int64_t>(&chan_state.recv_seq);
    }
    __syncthreads();
    const auto& cp = s_chan[local_chan_idx];

    const auto chan_sync = [&]() {
        if constexpr (kNumChannelsPerSM == 1)
            __syncthreads();
        else
            ptx::named_barrier_unaligned<kThreadsPerChannel>(local_chan_idx + 1);
    };

    int64_t send_seq = cp.send_seq;
    int64_t recv_seq = cp.recv_seq;
    int64_t head_cache = send_seq - kNumRingSlots;
    int64_t tail_cache = recv_seq;

    const auto wait_send_slot = [&]() {
        const int64_t required_head = send_seq - kNumRingSlots + 1;
        if (required_head > 0) {
            if (chan_thread_idx == 0 and head_cache < required_head) {
                comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last) {
                    head_cache = ptx::ld_volatile<int64_t>(cp.my_head_ptr);
                    if (is_last and head_cache < required_head)
                        printf("LSA Ring send credit timeout r=%d ch=%d head=%lld req=%lld\n",
                               rank_idx, chan_idx, static_cast<long long>(head_cache), static_cast<long long>(required_head));
                    return head_cache >= required_head;
                });
            }
            chan_sync();
        }
    };

    // Every warp drains its own vector store queue (`vstcnt(0)`), then one thread issues a single
    // system fence before publishing `next_tail_ptr`, avoiding multi-warp `smem.fence.sys` contention.
    const auto commit_send = [&]() {
        __ppu_wait_vstcnt(0);
        chan_sync();
        ++ send_seq;
        if (chan_thread_idx == 0) {
            __ppu_wait_remote_vstcnt(0);
            ptx::st_relaxed_sys(cp.next_tail_ptr, send_seq);
        }
    };

    const auto commit_send_and_release_recv = [&]() {
        __ppu_wait_vstcnt(0);
        chan_sync();
        ++ send_seq;
        ++ recv_seq;
        if (chan_thread_idx == 0) {
            __ppu_wait_remote_vstcnt(0);
            ptx::st_relaxed_sys(cp.next_tail_ptr, send_seq);
            ptx::st_relaxed_sys(cp.prev_head_ptr, recv_seq);
        }
    };

    const auto wait_recv_and_send_slots = [&]() {
        const int64_t target_tail = recv_seq + 1;
        const int64_t required_head = send_seq - kNumRingSlots + 1;
        if (chan_thread_idx == 0 and
            (tail_cache < target_tail or (required_head > 0 and head_cache < required_head))) {
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last) {
                if (tail_cache < target_tail)
                    tail_cache = ptx::ld_volatile<int64_t>(cp.my_tail_ptr);
                if (required_head > 0 and head_cache < required_head)
                    head_cache = ptx::ld_volatile<int64_t>(cp.my_head_ptr);
                const bool recv_ok = tail_cache >= target_tail;
                const bool send_ok = required_head <= 0 or head_cache >= required_head;
                if (is_last and not (recv_ok and send_ok))
                    printf("LSA Ring wait timeout r=%d ch=%d tail=%lld/%lld head=%lld/%lld\n",
                           rank_idx, chan_idx, static_cast<long long>(tail_cache),
                           static_cast<long long>(target_tail), static_cast<long long>(head_cache),
                           static_cast<long long>(required_head));
                return recv_ok and send_ok;
            });
        }
        chan_sync();
    };

    const auto wait_recv_slot = [&]() {
        const int64_t target_tail = recv_seq + 1;
        if (chan_thread_idx == 0 and tail_cache < target_tail) {
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last) {
                tail_cache = ptx::ld_volatile<int64_t>(cp.my_tail_ptr);
                if (is_last and tail_cache < target_tail)
                    printf("LSA Ring recv timeout r=%d ch=%d tail=%lld target=%lld\n",
                           rank_idx, chan_idx, static_cast<long long>(tail_cache), static_cast<long long>(target_tail));
                return tail_cache >= target_tail;
            });
        }
        chan_sync();
    };

    const auto release_recv_slot = [&]() {
        chan_sync();
        ++ recv_seq;
        if (chan_thread_idx == 0)
            ptx::st_relaxed_sys(cp.prev_head_ptr, recv_seq);
    };

    if (chan_active) {
        // Evenly partition the flattened shard bytes across all active channels so non-power-of-2
        // SM/ring counts (e.g. 6, 12, 14) and arbitrary bucket sizes have near-zero (< 512B) imbalance.
        int64_t total_shard_bytes = 0;
        for (int i = 0; i < num_buckets; ++ i)
            total_shard_bytes += shard_sizes[i];

        const int64_t total_vecs = total_shard_bytes / static_cast<int64_t>(sizeof(float4));
        constexpr int64_t kBulkVecs = kNumBulkBytes / static_cast<int64_t>(sizeof(float4));
        const auto chan_bound = [&](const int& c) -> int64_t {
            if (c == 0)
                return 0;
            if (c == num_active_channels)
                return total_shard_bytes;
            int64_t v = (total_vecs * c) / num_active_channels;
            if (total_vecs >= static_cast<int64_t>(num_active_channels) * kBulkVecs)
                v = (v / kBulkVecs) * kBulkVecs;
            return v * static_cast<int64_t>(sizeof(float4));
        };
        const int64_t chan_begin = chan_bound(chan_idx);
        const int64_t chan_end = chan_bound(chan_idx + 1);

        struct RingSlice {
            int64_t base_off;
            int64_t shard_stride;
            int num_bytes;
        };
        int64_t slice_cursor = chan_begin;
        int slice_bucket_idx = 0;
        int64_t slice_bucket_flat_start = 0;
        const int64_t slice_limit = static_cast<int64_t>(min(max_slice_bytes, kSlotBytes));

        const auto next_slice = [&](RingSlice& out) -> bool {
            if (slice_cursor >= chan_end)
                return false;
            while (slice_bucket_idx < num_buckets and
                   slice_bucket_flat_start + shard_sizes[slice_bucket_idx] <= slice_cursor) {
                slice_bucket_flat_start += shard_sizes[slice_bucket_idx];
                ++ slice_bucket_idx;
            }
            if (slice_bucket_idx >= num_buckets)
                return false;
            const int64_t bucket_shard_bytes = shard_sizes[slice_bucket_idx];
            const int64_t end_in_bucket = min(chan_end, slice_bucket_flat_start + bucket_shard_bytes);
            const int take = static_cast<int>(min(end_in_bucket - slice_cursor, slice_limit));
            out.base_off = shard_offsets[slice_bucket_idx] + (slice_cursor - slice_bucket_flat_start);
            out.shard_stride = bucket_shard_bytes;
            out.num_bytes = take;
            slice_cursor += take;
            return true;
        };

        // When `kSyncSlots` is true (multi-context or layout-transition calls), `lsa_block_barrier`
        // adds live state across the kernel; lowering inner-loop unroll (and disabling double-buffering
        // above 32 ranks) keeps peak register usage strictly spill-free at 1024 threads/CTA.
        constexpr int kCopyUnroll = kSyncSlots ? 1 : 4;
        constexpr int kReduceUnroll = kSyncSlots ? 1 : 2;
        constexpr bool kDoubleBuf = not (kSyncSlots and kNumRanks > 32);
        const int step0_shard = kMultiRing
            ? static_cast<int>(s_ring_shards[local_chan_idx][0])
            : ((rank_idx - kStride + kNumRanks) % kNumRanks);
        RingSlice cur_slice{};
        bool has_chunk = next_slice(cur_slice);
        if (has_chunk) {
            // Prologue: RS Step 0 of slice 0
            wait_send_slot();
            {
                void* next_slot = cp.next_slots_base + (send_seq % kNumRingSlots) * static_cast<int64_t>(kSlotBytes);
                const void* src_ptr = local_buf + cur_slice.base_off + step0_shard * cur_slice.shard_stride;
                ring_copy_send<kWarpsPerChannel, kCopyUnroll, /*kAlignDst=*/false, kDoubleBuf>(next_slot, src_ptr, cur_slice.num_bytes, chan_warp_idx, lane_idx);
            }
            commit_send();
        }

        while (has_chunk) {
            const int64_t base_off = cur_slice.base_off;
            const int64_t shard_stride = cur_slice.shard_stride;
            const int chunk_bytes = cur_slice.num_bytes;
            int cur_shard = step0_shard;

            // RS Steps 1 .. kNumRanks - 2: recv + reduce with local input -> push to next rank
            #pragma unroll 1
            for (int step = 1; step < kNumRanks - 1; ++ step) {
                cur_shard = kMultiRing
                    ? static_cast<int>(s_ring_shards[local_chan_idx][step])
                    : ((cur_shard - kStride + kNumRanks) % kNumRanks);
                wait_recv_and_send_slots();
                {
                    const void* recv_slot = cp.my_slots_base + (recv_seq % kNumRingSlots) * static_cast<int64_t>(kSlotBytes);
                    void* next_slot = cp.next_slots_base + (send_seq % kNumRingSlots) * static_cast<int64_t>(kSlotBytes);
                    const void* src_ptr = local_buf + base_off + cur_shard * shard_stride;
                    ring_reduce_send<kWarpsPerChannel, kReduceUnroll, kDoubleBuf>(next_slot, recv_slot, src_ptr, chunk_bytes, chan_warp_idx, lane_idx);
                }
                commit_send_and_release_recv();
            }

            // Prefetch next slice descriptor so we can overlap cur_slice's local-only tail step
            // with nxt_slice's Step 0 remote send (eliminating the idle ICN TX step between slices).
            RingSlice nxt_slice{};
            const bool has_next = next_slice(nxt_slice);

            if constexpr (not kIsAllReduce) {
                // RS Step kNumRanks - 1 (local reduce+store) overlapped with nxt_slice RS Step 0 (remote push).
                // Commit nxt_slice Step 0 to next_rank BEFORE local reduce+store so next_rank starts
                // nxt_slice Step 1 immediately while we finish cur_slice locally.
                if (has_next) {
                    wait_send_slot();
                    {
                        void* next_slot = cp.next_slots_base + (send_seq % kNumRingSlots) * static_cast<int64_t>(kSlotBytes);
                        const void* nxt_src_ptr = local_buf + nxt_slice.base_off + step0_shard * nxt_slice.shard_stride;
                        ring_copy_send<kWarpsPerChannel, kCopyUnroll, /*kAlignDst=*/false, kDoubleBuf>(next_slot, nxt_src_ptr, nxt_slice.num_bytes, chan_warp_idx, lane_idx);
                    }
                    commit_send();
                }
                wait_recv_slot();
                {
                    const void* recv_slot = cp.my_slots_base + (recv_seq % kNumRingSlots) * static_cast<int64_t>(kSlotBytes);
                    void* self_ptr = local_buf + base_off + rank_idx * shard_stride;
                    ring_reduce_finish<kWarpsPerChannel, kWithScale, /*kForwardRemote=*/false, kReduceUnroll, kDoubleBuf>(
                        self_ptr, nullptr, recv_slot, self_ptr, chunk_bytes, scale, chan_warp_idx, lane_idx);
                }
                release_recv_slot();
            } else {
                // All-Reduce Direct-to-Output AG:
                // RS Step kNumRanks - 1 fuses AG Step 0: store reduced shard locally and push
                // directly to `next_buf` (bypassing staging slots). Safe because `next_rank`
                // finished reading `local_buf[rank_idx]` at RS Step 0, (kNumRanks - 1) hops ago.
                cur_shard = rank_idx;
                wait_recv_slot();
                {
                    const void* recv_slot = cp.my_slots_base + (recv_seq % kNumRingSlots) * static_cast<int64_t>(kSlotBytes);
                    const int64_t dst_off = base_off + cur_shard * shard_stride;
                    void* self_ptr = local_buf + dst_off;
                    void* next_out_ptr = cp.next_buf + dst_off;
                    ring_reduce_finish<kWarpsPerChannel, kWithScale, /*kForwardRemote=*/true, kReduceUnroll, kDoubleBuf>(
                        self_ptr, next_out_ptr, recv_slot, self_ptr, chunk_bytes, scale, chan_warp_idx, lane_idx);
                }
                commit_send_and_release_recv();

                // AG Steps 1 .. kNumRanks - 2: `prev_rank` already wrote `local_buf[cur_shard]`,
                // so forward directly to `next_buf[cur_shard]` with zero local write.
                #pragma unroll 1
                for (int step = 1; step < kNumRanks - 1; ++ step) {
                    cur_shard = kMultiRing
                        ? static_cast<int>(s_ring_shards[local_chan_idx][step - 1])
                        : ((cur_shard - kStride + kNumRanks) % kNumRanks);
                    wait_recv_slot();
                    {
                        const int64_t dst_off = base_off + cur_shard * shard_stride;
                        ring_copy_send<kWarpsPerChannel, kCopyUnroll, /*kAlignDst=*/true, kDoubleBuf>(
                            cp.next_buf + dst_off, local_buf + dst_off, chunk_bytes, chan_warp_idx, lane_idx);
                    }
                    commit_send_and_release_recv();
                }

                // Final AG step (kNumRanks - 1): `prev_rank` already wrote `local_buf[cur_shard]`
                // directly — zero local copy needed; overlap nxt_slice RS Step 0 when present and
                // commit it immediately before waiting for prev_rank's final AG completion.
                if (has_next) {
                    wait_send_slot();
                    {
                        void* next_slot = cp.next_slots_base + (send_seq % kNumRingSlots) * static_cast<int64_t>(kSlotBytes);
                        const void* nxt_src_ptr = local_buf + nxt_slice.base_off + step0_shard * nxt_slice.shard_stride;
                        ring_copy_send<kWarpsPerChannel, kCopyUnroll, /*kAlignDst=*/false, kDoubleBuf>(next_slot, nxt_src_ptr, nxt_slice.num_bytes, chan_warp_idx, lane_idx);
                    }
                    commit_send();
                }
                wait_recv_slot();
                ++ recv_seq;
                if (chan_thread_idx == 0)
                    ptx::st_relaxed_sys(cp.prev_head_ptr, recv_seq);
            }

            cur_slice = nxt_slice;
            has_chunk = has_next;
        }

        // Drain local outputs and persist channel sequence counters for the next call
        __ppu_wait_vstcnt(0);
        if (chan_thread_idx == 0) {
            ptx::st_relaxed_sys(&chan_state.send_seq, send_seq);
            ptx::st_relaxed_sys(&chan_state.recv_seq, recv_seq);
            __ppu_threadfence_system_uncache();
        }
    }

    if constexpr (kSyncSlots) {
        lsa_block_barrier<kNumRanks, kNumSMs, kNumThreads, kNumTimeoutCycles, /*kWaitWrites=*/true>(
            gin, bucket_signals.lsa_sync, rank_idx, sm_idx, thread_idx);
    }
}

template <int kNumRanks, int kNumSMs, int kNumThreads,
          int64_t kNumTimeoutCycles, bool kWithScale, int kContextIdx,
          bool kSyncSlots,
          int kSlotBytes = 512 * 1024, int kNumRingSlots = 4,
          int kNumChannelsPerSM = 8>
__global__ void __launch_bounds__(kNumThreads, 1)
lsa_ring_reduce_scatter(const pcclDevComm_t pccl_dev_comm, const pcclWindow_t window,
                        void* workspace_ptr,
                        void* buffer,
                        const float scale,
                        const int num_buckets,
                        const __grid_constant__ comm::BucketList buckets,
                        const int max_slice_bytes) {
    lsa_ring_collective_impl<kNumRanks, kNumSMs, kNumThreads,
                             kNumTimeoutCycles, kWithScale, kContextIdx,
                             /*kIsAllReduce=*/false, kSyncSlots, /*kMultiRing=*/false,
                             kSlotBytes, kNumRingSlots, kNumChannelsPerSM>(
        pccl_dev_comm, window, workspace_ptr, buffer, scale, num_buckets, buckets, max_slice_bytes);
}

template <int kNumRanks, int kNumSMs, int kNumThreads,
          int64_t kNumTimeoutCycles, bool kWithScale, int kContextIdx,
          bool kSyncSlots,
          int kSlotBytes = 512 * 1024, int kNumRingSlots = 4,
          int kNumChannelsPerSM = 8>
__global__ void __launch_bounds__(kNumThreads, 1)
lsa_ring_all_reduce(const pcclDevComm_t pccl_dev_comm, const pcclWindow_t window,
                    void* workspace_ptr,
                    void* buffer,
                    const float scale,
                    const int num_buckets,
                    const __grid_constant__ comm::BucketList buckets,
                    const int max_slice_bytes) {
    lsa_ring_collective_impl<kNumRanks, kNumSMs, kNumThreads,
                             kNumTimeoutCycles, kWithScale, kContextIdx,
                             /*kIsAllReduce=*/true, kSyncSlots, /*kMultiRing=*/false,
                             kSlotBytes, kNumRingSlots, kNumChannelsPerSM>(
        pccl_dev_comm, window, workspace_ptr, buffer, scale, num_buckets, buckets, max_slice_bytes);
}

template <int kNumRanks, int kNumSMs, int kNumThreads,
          int64_t kNumTimeoutCycles, bool kWithScale, int kContextIdx,
          bool kSyncSlots,
          int kSlotBytes = 512 * 1024, int kNumRingSlots = 4,
          int kNumChannelsPerSM = 8>
__global__ void __launch_bounds__(kNumThreads, 1)
lsa_multiring_reduce_scatter(const pcclDevComm_t pccl_dev_comm, const pcclWindow_t window,
                             void* workspace_ptr,
                             void* buffer,
                             const float scale,
                             const int num_buckets,
                             const __grid_constant__ comm::BucketList buckets,
                             const int max_slice_bytes,
                             const __grid_constant__ layout::LsaRingTable ring_table) {
    lsa_ring_collective_impl<kNumRanks, kNumSMs, kNumThreads,
                             kNumTimeoutCycles, kWithScale, kContextIdx,
                             /*kIsAllReduce=*/false, kSyncSlots, /*kMultiRing=*/true,
                             kSlotBytes, kNumRingSlots, kNumChannelsPerSM>(
        pccl_dev_comm, window, workspace_ptr, buffer, scale, num_buckets, buckets, max_slice_bytes, &ring_table);
}

template <int kNumRanks, int kNumSMs, int kNumThreads,
          int64_t kNumTimeoutCycles, bool kWithScale, int kContextIdx,
          bool kSyncSlots,
          int kSlotBytes = 512 * 1024, int kNumRingSlots = 4,
          int kNumChannelsPerSM = 8>
__global__ void __launch_bounds__(kNumThreads, 1)
lsa_multiring_all_reduce(const pcclDevComm_t pccl_dev_comm, const pcclWindow_t window,
                         void* workspace_ptr,
                         void* buffer,
                         const float scale,
                         const int num_buckets,
                         const __grid_constant__ comm::BucketList buckets,
                         const int max_slice_bytes,
                         const __grid_constant__ layout::LsaRingTable ring_table) {
    lsa_ring_collective_impl<kNumRanks, kNumSMs, kNumThreads,
                             kNumTimeoutCycles, kWithScale, kContextIdx,
                             /*kIsAllReduce=*/true, kSyncSlots, /*kMultiRing=*/true,
                             kSlotBytes, kNumRingSlots, kNumChannelsPerSM>(
        pccl_dev_comm, window, workspace_ptr, buffer, scale, num_buckets, buckets, max_slice_bytes, &ring_table);
}

}  // namespace deep_ep::bucket
