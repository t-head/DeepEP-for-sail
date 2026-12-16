#pragma once

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/comm/bucket.cuh>
#include <deep_ep/comm/handle.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/bucket/lsa_sync.cuh>

namespace deep_ep::bucket {

// Load every symmetric scale-up shard with bulk instructions and accumulate in registers.
// Each shard has one owner, which must finish reading every peer before overwriting its output.
// NOTES: a bulk instruction moves the 512 bytes at its warp-uniform address, lane `l` component `c` holding word
// `l + 32 c`, for any 16-byte-aligned address. Bytes below one window use lane-linear float4 accesses.
// Bulk instructions are not treated as convergent by the compiler, so a warp leaving lane-divergent code (e.g.
// a lane-linear tail) must be reconverged with `__syncwarp()` before its next bulk instruction.
static constexpr int kNumBulkBytes = 512;

// Symmetric views of `buffer` on every LSA rank, kept in shared memory
template <int kNumRanks>
__device__ __forceinline__ void get_lsa_buffers(const comm::PCCLGin& gin, void* buffer,
                                                int8_t** lsa_buffers, const int& thread_idx) {
    EP_STATIC_ASSERT(kNumRanks <= kNumMaxNVLRanks, "Too many LSA ranks");
    for (int i = thread_idx; i < kNumRanks; i += static_cast<int>(blockDim.x))
        lsa_buffers[i] = gin.get_sym_ptr<pcclTeamTagLsa>(static_cast<int8_t*>(buffer), i);
    __syncthreads();
}

// Doubled rotated remote-peer pointer table in shared memory:
// `lsa_peers[p]` and `lsa_peers[p + (kNumRanks - 1)]` both hold peer `(rank_idx + 1 + p) % kNumRanks`,
// so any warp with phase `phase in [0, kNumRanks - 1)` iterates `lsa_peers[phase + j]` without modulo.
template <int kNumRanks>
__device__ __forceinline__ void get_lsa_peer_ring(const comm::PCCLGin& gin, void* buffer,
                                                  const int& rank_idx,
                                                  int8_t*& local_buffer, int8_t** lsa_peers,
                                                  const int& thread_idx) {
    EP_STATIC_ASSERT(kNumRanks >= 2 and kNumRanks <= kNumMaxNVLRanks, "Unsupported LSA rank count");
    constexpr int kNumPeers = kNumRanks - 1;
    local_buffer = gin.get_sym_ptr<pcclTeamTagLsa>(static_cast<int8_t*>(buffer), rank_idx);
    for (int p = thread_idx; p < kNumPeers; p += static_cast<int>(blockDim.x)) {
        const int peer = (rank_idx + 1 + p) % kNumRanks;
        auto* ptr = gin.get_sym_ptr<pcclTeamTagLsa>(static_cast<int8_t*>(buffer), peer);
        lsa_peers[p] = ptr;
        lsa_peers[p + kNumPeers] = ptr;
    }
    __syncthreads();
}

__device__ __forceinline__ uint4 add_f32x4(const uint4& a, const uint4& b) {
    const auto value = ptx::fadd4(reinterpret_cast<const float4&>(a), reinterpret_cast<const float4&>(b));
    return reinterpret_cast<const uint4&>(value);
}

__device__ __forceinline__ uint4 mul_f32x4(const uint4& a, const float& b) {
    const auto value = ptx::fmul4(reinterpret_cast<const float4&>(a), b);
    return reinterpret_cast<const uint4&>(value);
}

__device__ __forceinline__ float4 ld_volatile_f32x4(const void* ptr) {
    const auto* p = static_cast<const volatile float*>(ptr);
    return make_float4(p[0], p[1], p[2], p[3]);
}

// Non-volatile bulk stores for LSA collectives (visibility is enforced by the exit system fence/barrier).
// Remote store uses rtmd=1 matching bulk_load_remote for optimal ICN routing.
__device__ __forceinline__ void lsa_bulk_store_remote(void* ptr, uint4& val) {
    __ppu_remote_store_bulk_b32x4(ptr, val, 1);
}

__device__ __forceinline__ void lsa_bulk_store_local(void* ptr, uint4& val) {
    __ppu_global_stcg_bulk_b32x4(ptr, val);
}

// Per-CTA 2-phase LSA barrier: CTA `sm_idx` synchronizes directly with CTA `sm_idx` on all
// LSA peers, eliminating full-grid cooperative barriers and `this_grid().sync()` overhead.
// Uses O(1) memory per SM independent of rank count (scales cleanly from 2 to 64+ LSA ranks)
// and restricts `ld_acquire_sys` polling to a single thread per CTA to minimize cache-flush traffic.
template <int kNumRanks, int kNumSMs, int kNumThreads, int64_t kNumTimeoutCycles, bool kWaitWrites>
__device__ __forceinline__ void lsa_block_barrier(
    const comm::PCCLGin& gin,
    layout::LsaSyncSignals& lsa_sync,
    const int& rank_idx, const int& sm_idx, const int& thread_idx) {
    EP_STATIC_ASSERT(kNumSMs <= layout::LsaSyncSignals::kNumMaxBlockBarriers,
                     "Too many SMs for per-CTA LSA barrier");
    if constexpr (kWaitWrites) {
        // Drain every warp's local and remote stores before signaling peers.
        __ppu_wait_vstcnt(0);
        __syncthreads();
    }

    auto& slot = lsa_sync.block_barriers[sm_idx];
    if constexpr (kNumRanks <= 32) {
        if (thread_idx < 32) {
            uint64_t counter = 0;
            if (thread_idx == 0)
                counter = ptx::ld_volatile<uint64_t>(&slot.counter);
            const int status = __shfl_sync(0xffffffff, static_cast<int>(counter & 3), 0);
            const int phase = status & 1;
            const int sign = status >> 1;
            int* const signal_ptr = slot.signals + phase;

            if (thread_idx < kNumRanks) {
                int* const dst_ptr = gin.get_sym_ptr<pcclTeamTagLsa>(signal_ptr, thread_idx);
                ptx::red_add_rel_sys(dst_ptr, sign ? -1 : 1);
            }
            __syncwarp();

            if (thread_idx == 0) {
                ptx::st_relaxed_sys(&slot.counter, counter + 1);
                const int target = sign ? 0 : kNumRanks;
                comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                    const int signal = ptx::ld_acquire_sys<int>(signal_ptr);
                    if (signal == target)
                        return true;
                    if (is_last_check) {
                        printf("DeepEP LSA block barrier timeout: rank=%d sm=%d signal=%d target=%d phase=%d\n",
                               rank_idx, sm_idx, signal, target, phase);
                    }
                    return false;
                });
            }
        }
        __syncthreads();
    } else {
        __shared__ uint64_t s_counter;
        if (thread_idx == 0)
            s_counter = ptx::ld_volatile<uint64_t>(&slot.counter);
        __syncthreads();

        const uint64_t counter = s_counter;
        const int status = static_cast<int>(counter & 3);
        const int phase = status & 1;
        const int sign = status >> 1;
        int* const signal_ptr = slot.signals + phase;

        for (int i = thread_idx; i < kNumRanks; i += kNumThreads) {
            int* const dst_ptr = gin.get_sym_ptr<pcclTeamTagLsa>(signal_ptr, i);
            ptx::red_add_rel_sys(dst_ptr, sign ? -1 : 1);
        }
        __syncthreads();

        if (thread_idx == 0) {
            ptx::st_relaxed_sys(&slot.counter, counter + 1);
            const int target = sign ? 0 : kNumRanks;
            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                const int signal = ptx::ld_acquire_sys<int>(signal_ptr);
                if (signal == target)
                    return true;
                if (is_last_check) {
                    printf("DeepEP LSA block barrier timeout: rank=%d sm=%d signal=%d target=%d phase=%d\n",
                           rank_idx, sm_idx, signal, target, phase);
                }
                return false;
            });
        }
        __syncthreads();
    }
}

template <int kBatchSize, int kNumBlocks, typename peer_ptr_func_t>
__device__ __forceinline__ void lsa_reduce_first_batch(uint4 (&acc)[kNumBlocks],
                                                       const int8_t* local_buffer,
                                                       const peer_ptr_func_t& get_peer,
                                                       const int64_t& offset) {
    uint4 pv[kBatchSize][kNumBlocks];
    #pragma unroll
    for (int k = 0; k < kBatchSize; ++ k) {
        const auto* peer_ptr = get_peer(k) + offset;
        #pragma unroll
        for (int i = 0; i < kNumBlocks; ++ i)
            ptx::bulk_load_remote(pv[k][i], peer_ptr + i * kNumBulkBytes);
    }
    #pragma unroll
    for (int i = 0; i < kNumBlocks; ++ i)
        ptx::bulk_load_cg(acc[i], local_buffer + offset + i * kNumBulkBytes);
    #pragma unroll
    for (int k = 0; k < kBatchSize; ++ k) {
        #pragma unroll
        for (int i = 0; i < kNumBlocks; ++ i)
            acc[i] = add_f32x4(acc[i], pv[k][i]);
    }
}

template <int kBatchSize, int kNumBlocks, typename peer_ptr_func_t>
__device__ __forceinline__ void lsa_reduce_peer_batch(uint4 (&acc)[kNumBlocks],
                                                      const peer_ptr_func_t& get_peer,
                                                      const int& peer_base, const int64_t& offset) {
    uint4 pv[kBatchSize][kNumBlocks];
    #pragma unroll
    for (int k = 0; k < kBatchSize; ++ k) {
        const auto* peer_ptr = get_peer(peer_base + k) + offset;
        #pragma unroll
        for (int i = 0; i < kNumBlocks; ++ i)
            ptx::bulk_load_remote(pv[k][i], peer_ptr + i * kNumBulkBytes);
    }
    #pragma unroll
    for (int k = 0; k < kBatchSize; ++ k) {
        #pragma unroll
        for (int i = 0; i < kNumBlocks; ++ i)
            acc[i] = add_f32x4(acc[i], pv[k][i]);
    }
}

// Branchless, sreg-friendly LSA block reduction scaling cleanly from 2 to 64+ LSA ranks.
// - For kNumRanks <= 16, unrolls the peer batches so all peer base pointers stay in scalar
//   registers (zero smem reloads, zero inner branches, zero compiler pipe_flush).
// - For kNumRanks > 16 (e.g. 32/64-rank LSA), processes full batches of `kNumPeersPerBatch`
//   with zero inner branches and handles the static remainder outside the loop.
// - Overlaps local HBM load with the first remote batch.
template <int kNumRanks, int kNumBlocks, int kNumPeersPerBatch, bool kWithScale,
          typename peer_ptr_func_t, typename st_func_t>
__device__ __forceinline__ void lsa_reduce_blocks_impl(const int8_t* local_buffer,
                                                       const peer_ptr_func_t& get_peer,
                                                       const int64_t& offset, const float& scale,
                                                       const st_func_t& st_func) {
    constexpr int kNumPeers = kNumRanks - 1;
    constexpr int kFullPeers = (kNumPeers / kNumPeersPerBatch) * kNumPeersPerBatch;
    constexpr int kRemPeers = kNumPeers - kFullPeers;

    uint4 acc[kNumBlocks];
    if constexpr (kFullPeers > 0) {
        lsa_reduce_first_batch<kNumPeersPerBatch, kNumBlocks>(acc, local_buffer, get_peer, offset);
        if constexpr (kNumRanks <= 16) {
            #pragma unroll
            for (int j = kNumPeersPerBatch; j < kFullPeers; j += kNumPeersPerBatch)
                lsa_reduce_peer_batch<kNumPeersPerBatch, kNumBlocks>(acc, get_peer, j, offset);
        } else {
            #pragma unroll 1
            for (int j = kNumPeersPerBatch; j < kFullPeers; j += kNumPeersPerBatch)
                lsa_reduce_peer_batch<kNumPeersPerBatch, kNumBlocks>(acc, get_peer, j, offset);
        }
        if constexpr (kRemPeers > 0)
            lsa_reduce_peer_batch<kRemPeers, kNumBlocks>(acc, get_peer, kFullPeers, offset);
    } else {
        lsa_reduce_first_batch<kNumPeers, kNumBlocks>(acc, local_buffer, get_peer, offset);
    }

    if constexpr (kWithScale) {
        #pragma unroll
        for (int i = 0; i < kNumBlocks; ++ i)
            acc[i] = mul_f32x4(acc[i], scale);
    }
    st_func(offset, acc);
}

template <int kNumRanks, int kNumBlocks, int kNumPeersPerBatch, bool kWithScale, typename st_func_t>
__device__ __forceinline__ void lsa_reduce_blocks_ring(const int8_t* local_buffer, int8_t* const* peers,
                                                       const int64_t& offset, const float& scale,
                                                       const st_func_t& st_func) {
    lsa_reduce_blocks_impl<kNumRanks, kNumBlocks, kNumPeersPerBatch, kWithScale>(
        local_buffer,
        [&](const int& p) -> const int8_t* { return peers[p]; },
        offset, scale, st_func);
}

// Branchless reduction of `kNumBlocks` consecutive blocks starting at byte `offset` using the
// rank-indexed `lsa_buffers` table (used by `lsa_reduce` in hybrid collectives).
template <int kNumRanks, int kNumBlocks, int kNumPeersPerBatch, bool kWithScale, typename st_func_t>
__device__ __forceinline__ void lsa_reduce_blocks(int8_t* const* lsa_buffers, const int& rank_idx,
                                                  const int64_t& offset, const float& scale,
                                                  const st_func_t& st_func) {
    lsa_reduce_blocks_impl<kNumRanks, kNumBlocks, kNumPeersPerBatch, kWithScale>(
        lsa_buffers[rank_idx],
        [&](const int& p) -> const int8_t* { return lsa_buffers[(rank_idx + 1 + p) % kNumRanks]; },
        offset, scale,
        [&](const int64_t& byte_off, uint4 (&acc)[kNumBlocks]) {
            #pragma unroll
            for (int i = 0; i < kNumBlocks; ++ i)
                st_func(byte_off + i * kNumBulkBytes, acc[i]);
        });
}

// Reduces `num_vecs` lane-linear float4 vectors starting at byte `offset` as warp `warp_idx` of `kNumWarps`
template <int kNumRanks, int kNumWarps, bool kWithScale, typename vec_st_func_t>
__device__ __forceinline__ void lsa_reduce_vecs(int8_t* const* lsa_buffers, const int& rank_idx,
                                                const int& warp_idx, const int& lane_idx,
                                                const int64_t& offset, const int& num_vecs, const float& scale,
                                                const vec_st_func_t& vec_st_func) {
    for (int i = warp_idx * 32 + lane_idx; i < num_vecs; i += kNumWarps * 32) {
        const auto vec_offset = offset + i * static_cast<int64_t>(sizeof(float4));
        auto value = __ldcg(reinterpret_cast<const float4*>(lsa_buffers[rank_idx] + vec_offset));
        #pragma unroll
        for (int j = 1; j < kNumRanks; ++ j)
            value = ptx::fadd4(value, ld_volatile_f32x4(lsa_buffers[(rank_idx + j) % kNumRanks] + vec_offset));
        if constexpr (kWithScale)
            value = ptx::fmul4(value, scale);
        vec_st_func(vec_offset, value);
    }
    // Bulk instructions may follow
    __syncwarp();
}

// Reduces `[offset, offset + num_bytes)` of the symmetric buffer as warp `warp_idx` of `kNumWarps`
// cooperating warps. `bulk_st_func(byte_offset, value)` stores one reduced block with bulk stores and
// `vec_st_func(byte_offset, value)` stores one lane-linear float4 of the head or the tail.
// NOTES: the range is 16-byte aligned (checked on the host). A lane-linear head reaches the first 512-byte
// boundary (all ranks share the alignment), as naturally aligned bulk blocks are much faster than unaligned ones.
template <int kNumRanks, int kNumWarps, int kNumBlocksPerStep, int kNumPeersPerBatch, bool kWithScale,
          typename bulk_st_func_t, typename vec_st_func_t>
__device__ __forceinline__ void lsa_reduce(int8_t* const* lsa_buffers, const int& rank_idx,
                                           const int& warp_idx, const int& lane_idx,
                                           const int64_t& offset, const int64_t& num_bytes, const float& scale,
                                           const bulk_st_func_t& bulk_st_func, const vec_st_func_t& vec_st_func) {
    EP_STATIC_ASSERT(kNumBlocksPerStep > 0 and kNumPeersPerBatch > 0 and kNumWarps > 0,
                     "Invalid reduction geometry");
    const auto misalignment = static_cast<int64_t>(
        reinterpret_cast<uintptr_t>(lsa_buffers[rank_idx] + offset) % kNumBulkBytes);
    const int64_t num_head_bytes = misalignment == 0 ? 0 : min(num_bytes, kNumBulkBytes - misalignment);
    __syncwarp();
    lsa_reduce_vecs<kNumRanks, kNumWarps, kWithScale>(
        lsa_buffers, rank_idx, warp_idx, lane_idx, offset,
        static_cast<int>(num_head_bytes / static_cast<int64_t>(sizeof(float4))), scale, vec_st_func);

    // Aligned steps
    const int64_t body_offset = offset + num_head_bytes;
    const int64_t num_body_bytes = num_bytes - num_head_bytes;
    constexpr int kNumStepBytes = kNumBlocksPerStep * kNumBulkBytes;
    const int64_t num_steps = num_body_bytes / kNumStepBytes;
    for (int64_t i = warp_idx; i < num_steps; i += kNumWarps) {
        lsa_reduce_blocks<kNumRanks, kNumBlocksPerStep, kNumPeersPerBatch, kWithScale>(
            lsa_buffers, rank_idx, body_offset + i * kNumStepBytes, scale, bulk_st_func);
    }

    // Remaining whole blocks
    const int64_t block_begin = num_steps * kNumStepBytes;
    const int num_blocks = static_cast<int>((num_body_bytes - block_begin) / kNumBulkBytes);
    for (int i = warp_idx; i < num_blocks; i += kNumWarps) {
        lsa_reduce_blocks<kNumRanks, 1, kNumPeersPerBatch, kWithScale>(
            lsa_buffers, rank_idx, body_offset + block_begin + i * kNumBulkBytes, scale, bulk_st_func);
    }

    // Lane-linear tail below one block
    const int64_t tail_begin = block_begin + num_blocks * kNumBulkBytes;
    lsa_reduce_vecs<kNumRanks, kNumWarps, kWithScale>(
        lsa_buffers, rank_idx, warp_idx, lane_idx, body_offset + tail_begin,
        static_cast<int>((num_body_bytes - tail_begin) / static_cast<int64_t>(sizeof(float4))), scale, vec_st_func);
}

// Assigns every worker a strided share of the concatenation of all buckets' items: item `g`
// goes to worker `g % kNumWorkers`, so small buckets cannot leave most workers idle.
// When `worker` is warp-uniform, every body call is warp-uniform as well.
template <typename count_func_t, typename body_func_t>
__device__ __forceinline__ void flattened_for_each(const int& num_buckets, const int& worker,
                                                   const int& num_workers, const count_func_t& count,
                                                   const body_func_t& body) {
    int64_t prefix = 0;
    for (int bucket = 0; bucket < num_buckets; ++ bucket) {
        const int64_t num_items = count(bucket);
        for (int64_t item = (worker - prefix % num_workers + num_workers) % num_workers;
             item < num_items; item += num_workers)
            body(bucket, item);
        prefix += num_items;
    }
}

// Pipelined, peer-staggered LSA bucket reduction (and optional fused one-shot broadcast).
// When `kBroadcastResult` is true (in-place all-reduce), each owner warp reduces its unique shard
// slice in registers and immediately broadcasts the reduced blocks to all peers + local memory:
// - Eliminates the middle global barrier and redundant local HBM write + read pass.
// - Overlaps full-duplex ICN remote loads (RX) with posted remote stores (TX) across iterations.
// - Safe with zero data races because only the shard owner reads any rank's input for that shard.
template <int kNumRanks, int kNumBlocksPerStep, int kNumPeersPerBatch, bool kWithScale,
          bool kFullTensor, bool kBroadcastResult>
__device__ __forceinline__ void lsa_reduce_buckets_ring(
    const comm::BucketList& buckets, const int& num_buckets,
    int8_t* local_buffer, int8_t* const* lsa_peers, const int& rank_idx,
    const int& warp_worker, const int& num_warp_workers,
    const int& thread_worker, const int& num_thread_workers, const float& scale) {
    EP_STATIC_ASSERT(kNumBlocksPerStep > 0 and kNumPeersPerBatch > 0, "Invalid reduction geometry");
    constexpr int kNumPeers = kNumRanks - 1;
    constexpr int64_t kNumStepBytes = kNumBlocksPerStep * kNumBulkBytes;
    // Keep all SMs on rank_idx accessing peers in the same rank-rotated permutation order
    // (r -> r+1, r+2, ...): at any instant every GPU pairs 1-to-1 with a distinct peer,
    // avoiding multi-sender ICN/L2 incast across SMs.
    int8_t* const* sm_peers = lsa_peers;

    // For <= 16 ranks, hoist peer base pointers into scalar registers once before the main loop
    // so the hot loop performs zero shared-memory reloads.
    int8_t* reg_peers[kNumRanks <= 16 ? kNumPeers : 1];
    if constexpr (kNumRanks <= 16) {
        #pragma unroll
        for (int p = 0; p < kNumPeers; ++ p)
            reg_peers[p] = sm_peers[p];
    }
    int8_t* const* active_peers = kNumRanks <= 16 ? reg_peers : sm_peers;

    const auto shard_bytes = [&](const int& bucket) {
        return kFullTensor ? buckets[bucket].num_bytes / kNumRanks : buckets[bucket].num_bytes;
    };
    const auto shard_offset = [&](const int& bucket) {
        return buckets[bucket].offset + static_cast<int64_t>(rank_idx) * shard_bytes(bucket);
    };
    const auto head_bytes = [&](const int& bucket) {
        const auto misalignment = static_cast<int64_t>(
            reinterpret_cast<uintptr_t>(local_buffer + shard_offset(bucket)) % kNumBulkBytes);
        return misalignment == 0 ? int64_t(0) : min(shard_bytes(bucket), kNumBulkBytes - misalignment);
    };
    const auto num_steps = [&](const int& bucket) {
        return (shard_bytes(bucket) - head_bytes(bucket)) / kNumStepBytes;
    };

    flattened_for_each(num_buckets, warp_worker, num_warp_workers, num_steps,
        [&](const int& bucket, const int64_t& step) {
            const auto off = shard_offset(bucket) + head_bytes(bucket) + step * kNumStepBytes;
            lsa_reduce_blocks_ring<kNumRanks, kNumBlocksPerStep, kNumPeersPerBatch, kWithScale>(
                local_buffer, active_peers, off, scale,
                [&](const int64_t& byte_off, uint4 (&acc)[kNumBlocksPerStep]) {
                    if constexpr (kBroadcastResult) {
                        if constexpr (kNumRanks <= 16) {
                            #pragma unroll
                            for (int p = 0; p < kNumPeers; ++ p) {
                                auto* peer_dst = active_peers[p] + byte_off;
                                #pragma unroll
                                for (int i = 0; i < kNumBlocksPerStep; ++ i)
                                    lsa_bulk_store_remote(peer_dst + i * kNumBulkBytes, acc[i]);
                            }
                        } else {
                            #pragma unroll 1
                            for (int p = 0; p < kNumPeers; ++ p) {
                                auto* peer_dst = active_peers[p] + byte_off;
                                #pragma unroll
                                for (int i = 0; i < kNumBlocksPerStep; ++ i)
                                    lsa_bulk_store_remote(peer_dst + i * kNumBulkBytes, acc[i]);
                            }
                        }
                    }
                    auto* local_dst = local_buffer + byte_off;
                    #pragma unroll
                    for (int i = 0; i < kNumBlocksPerStep; ++ i)
                        lsa_bulk_store_local(local_dst + i * kNumBulkBytes, acc[i]);
                });
        });

    // Head and tail stay out of the block-aligned steps above; both are 16-byte multiples.
    const auto num_vecs = [&](const int& bucket) {
        return (shard_bytes(bucket) - num_steps(bucket) * kNumStepBytes) / static_cast<int64_t>(sizeof(float4));
    };
    flattened_for_each(num_buckets, thread_worker, num_thread_workers, num_vecs,
        [&](const int& bucket, const int64_t& vec) {
            const auto vec_bytes = vec * static_cast<int64_t>(sizeof(float4));
            const auto off = shard_offset(bucket) +
                (vec_bytes < head_bytes(bucket) ? vec_bytes : vec_bytes + num_steps(bucket) * kNumStepBytes);
            auto value = __ldcg(reinterpret_cast<const float4*>(local_buffer + off));
            #pragma unroll 1
            for (int p = 0; p < kNumPeers; ++ p)
                value = ptx::fadd4(value, ld_volatile_f32x4(sm_peers[p] + off));
            if constexpr (kWithScale)
                value = ptx::fmul4(value, scale);
            if constexpr (kBroadcastResult) {
                const auto* u = reinterpret_cast<const uint64_t*>(&value);
                #pragma unroll 1
                for (int p = 0; p < kNumPeers; ++ p) {
                    auto* dst = reinterpret_cast<uint64_t*>(sm_peers[p] + off);
                    ptx::st_relaxed_sys(dst, u[0]);
                    ptx::st_relaxed_sys(dst + 1, u[1]);
                }
            }
            __stcg(reinterpret_cast<float4*>(local_buffer + off), value);
        });
    __syncwarp();
}

// Load each source block once and broadcast it to all scale-up ranks in rotated peer order
// to avoid ICN write incast. When `kSkipSelf` is true, skip writing back to `lsa_buffers[rank_idx]`
// (for in-place all-reduce where `src` is already in `lsa_buffers[rank_idx]`).
// NOTES: `num_bytes` is a multiple of 16. A lane-linear head reaches the first 512-byte boundary (peers share the
// source's alignment); the helper then copies whole blocks with bulk instructions and the rest lane-linearly.
template <int kNumRanks, bool kSkipSelf = false, bool kFenceAtEnd = true, int kUnroll = 4>
__device__ __forceinline__ void lsa_broadcast(const int8_t* src, int8_t* const* lsa_buffers,
                                              const int64_t& offset, const int& num_bytes,
                                              const int& lane_idx, const int& rank_idx) {
    const int misalignment = static_cast<int>(reinterpret_cast<uintptr_t>(src) % kNumBulkBytes);
    const int num_head_bytes = misalignment == 0 ? 0 : min(num_bytes, kNumBulkBytes - misalignment);
    __syncwarp();
    if (num_head_bytes > 0) {
        for (int i = lane_idx * static_cast<int>(sizeof(int4)); i < num_head_bytes; i += 32 * static_cast<int>(sizeof(int4))) {
            const auto value = __ldcg(reinterpret_cast<const int4*>(src + i));
            const auto* u = reinterpret_cast<const uint64_t*>(&value);
            #pragma unroll
            for (int step = 1; step < kNumRanks; ++ step) {
                auto* dst = reinterpret_cast<uint64_t*>(lsa_buffers[(rank_idx + step) % kNumRanks] + offset + i);
                ptx::st_relaxed_sys(dst, u[0]);
                ptx::st_relaxed_sys(dst + 1, u[1]);
            }
            if constexpr (not kSkipSelf)
                __stcg(reinterpret_cast<int4*>(lsa_buffers[rank_idx] + offset + i), value);
        }
        __syncwarp();
    }

    const int8_t* body_src = src + num_head_bytes;
    const int64_t body_offset = offset + num_head_bytes;
    const int body_bytes = num_bytes - num_head_bytes;
    constexpr int kStepBytes = kUnroll * kNumBulkBytes;
    int processed = 0;

    for (; processed + kStepBytes <= body_bytes; processed += kStepBytes) {
        uint4 regs[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            ptx::bulk_load_cg(regs[u], body_src + processed + u * kNumBulkBytes);

        #pragma unroll
        for (int step = 1; step < kNumRanks; ++ step) {
            auto* peer_dst = lsa_buffers[(rank_idx + step) % kNumRanks] + body_offset + processed;
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u)
                lsa_bulk_store_remote(peer_dst + u * kNumBulkBytes, regs[u]);
        }
        if constexpr (not kSkipSelf) {
            auto* self_dst = lsa_buffers[rank_idx] + body_offset + processed;
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u)
                lsa_bulk_store_local(self_dst + u * kNumBulkBytes, regs[u]);
        }
    }

    for (; processed + kNumBulkBytes <= body_bytes; processed += kNumBulkBytes) {
        uint4 reg;
        ptx::bulk_load_cg(reg, body_src + processed);
        #pragma unroll
        for (int step = 1; step < kNumRanks; ++ step)
            lsa_bulk_store_remote(lsa_buffers[(rank_idx + step) % kNumRanks] + body_offset + processed, reg);
        if constexpr (not kSkipSelf)
            lsa_bulk_store_local(lsa_buffers[rank_idx] + body_offset + processed, reg);
    }

    if (processed < body_bytes) {
        for (int i = processed + lane_idx * static_cast<int>(sizeof(int4)); i < body_bytes; i += 32 * static_cast<int>(sizeof(int4))) {
            const auto value = __ldcg(reinterpret_cast<const int4*>(body_src + i));
            const auto* u = reinterpret_cast<const uint64_t*>(&value);
            #pragma unroll
            for (int step = 1; step < kNumRanks; ++ step) {
                auto* dst = reinterpret_cast<uint64_t*>(lsa_buffers[(rank_idx + step) % kNumRanks] + body_offset + i);
                ptx::st_relaxed_sys(dst, u[0]);
                ptx::st_relaxed_sys(dst + 1, u[1]);
            }
            if constexpr (not kSkipSelf)
                __stcg(reinterpret_cast<int4*>(lsa_buffers[rank_idx] + body_offset + i), value);
        }
    }

    if constexpr (kFenceAtEnd) {
        __ppu_wait_remote_vstcnt(0);
        __ppu_wait_vstcnt(0);
    }
    __syncwarp();
}

// The received chunk is local. A whole warp adds whole blocks with unrolled bulk instructions; the tail uses vector accesses.
template <bool kWithScale, int kUnroll = 4>
__device__ __forceinline__ void reduce_add_local(void* dst_ptr, const void* src_ptr, const int& num_bytes,
                                                const float& scale, const int& lane_idx) {
    auto* dst = static_cast<int8_t*>(dst_ptr);
    const auto* src = static_cast<const int8_t*>(src_ptr);
    __syncwarp();
    constexpr int kStepBytes = kUnroll * kNumBulkBytes;
    int processed = 0;
    for (; processed + kStepBytes <= num_bytes; processed += kStepBytes) {
        uint4 x[kUnroll], y[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u) {
            ptx::bulk_load_cg(x[u], dst + processed + u * kNumBulkBytes);
            ptx::bulk_load_cg(y[u], src + processed + u * kNumBulkBytes);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u) {
            auto value = add_f32x4(x[u], y[u]);
            if constexpr (kWithScale)
                value = mul_f32x4(value, scale);
            lsa_bulk_store_local(dst + processed + u * kNumBulkBytes, value);
        }
    }
    for (; processed + kNumBulkBytes <= num_bytes; processed += kNumBulkBytes) {
        uint4 x, y;
        ptx::bulk_load_cg(x, dst + processed);
        ptx::bulk_load_cg(y, src + processed);
        auto value = add_f32x4(x, y);
        if constexpr (kWithScale)
            value = mul_f32x4(value, scale);
        lsa_bulk_store_local(dst + processed, value);
    }
    for (int i = processed + lane_idx * static_cast<int>(sizeof(float4)); i < num_bytes; i += 32 * sizeof(float4)) {
        auto value = ptx::fadd4(__ldcg(reinterpret_cast<const float4*>(dst + i)),
                                __ldcg(reinterpret_cast<const float4*>(src + i)));
        if constexpr (kWithScale)
            value = ptx::fmul4(value, scale);
        __stcg(reinterpret_cast<float4*>(dst + i), value);
    }
    __syncwarp();
}

// Fused multi-source local reduction: reads `local_src` and all remote peer chunks in one pass,
// accumulates in registers, and writes `dst_ptr` once (avoiding redundant copy + read-modify-write passes).
template <int kNumRDMARanks, int kUnroll = 4, typename get_peer_ptr_t>
__device__ __forceinline__ void reduce_local_all_peers(void* dst_ptr, const void* local_src_ptr,
                                                       const int& rdma_rank_idx, const int& num_bytes,
                                                       const int& lane_idx, const get_peer_ptr_t& get_peer_ptr) {
    auto* dst = static_cast<int8_t*>(dst_ptr);
    const auto* local_src = static_cast<const int8_t*>(local_src_ptr);
    __syncwarp();
    constexpr int kStepBytes = kUnroll * kNumBulkBytes;
    int processed = 0;
    for (; processed + kStepBytes <= num_bytes; processed += kStepBytes) {
        uint4 acc[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            ptx::bulk_load_cg(acc[u], local_src + processed + u * kNumBulkBytes);
        #pragma unroll
        for (int step = 1; step < kNumRDMARanks; ++ step) {
            const auto* peer = static_cast<const int8_t*>(get_peer_ptr((rdma_rank_idx + step) % kNumRDMARanks));
            uint4 peer_val[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u)
                ptx::bulk_load_cg(peer_val[u], peer + processed + u * kNumBulkBytes);
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u)
                acc[u] = add_f32x4(acc[u], peer_val[u]);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            lsa_bulk_store_local(dst + processed + u * kNumBulkBytes, acc[u]);
    }
    for (; processed + kNumBulkBytes <= num_bytes; processed += kNumBulkBytes) {
        uint4 acc;
        ptx::bulk_load_cg(acc, local_src + processed);
        #pragma unroll
        for (int step = 1; step < kNumRDMARanks; ++ step) {
            const auto* peer = static_cast<const int8_t*>(get_peer_ptr((rdma_rank_idx + step) % kNumRDMARanks));
            uint4 peer_val;
            ptx::bulk_load_cg(peer_val, peer + processed);
            acc = add_f32x4(acc, peer_val);
        }
        lsa_bulk_store_local(dst + processed, acc);
    }
    for (int i = processed + lane_idx * static_cast<int>(sizeof(float4)); i < num_bytes; i += 32 * sizeof(float4)) {
        auto acc = __ldcg(reinterpret_cast<const float4*>(local_src + i));
        #pragma unroll
        for (int step = 1; step < kNumRDMARanks; ++ step) {
            const auto* peer = static_cast<const int8_t*>(get_peer_ptr((rdma_rank_idx + step) % kNumRDMARanks));
            acc = ptx::fadd4(acc, __ldcg(reinterpret_cast<const float4*>(peer + i)));
        }
        __stcg(reinterpret_cast<float4*>(dst + i), acc);
    }
    __syncwarp();
}

}  // namespace deep_ep::bucket
