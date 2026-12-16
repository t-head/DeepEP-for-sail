#pragma once

#include <deep_ep/comm/handle.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/ptx.cuh>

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
    EP_STATIC_ASSERT(kNumRanks <= 32, "Too many LSA ranks");
    if (thread_idx < kNumRanks)
        lsa_buffers[thread_idx] = gin.get_sym_ptr<pcclTeamTagLsa>(static_cast<int8_t*>(buffer), thread_idx);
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

// Reduces `kNumBlocks` consecutive blocks starting at byte `offset`, loading `kNumPeersPerBatch` peers
// at a time to keep enough remote loads in flight
template <int kNumRanks, int kNumBlocks, int kNumPeersPerBatch, bool kWithScale, typename st_func_t>
__device__ __forceinline__ void lsa_reduce_blocks(int8_t* const* lsa_buffers, const int& rank_idx,
                                                  const int64_t& offset, const float& scale,
                                                  const st_func_t& st_func) {
    uint4 values[kNumBlocks];
    #pragma unroll
    for (int i = 0; i < kNumBlocks; ++ i)
        ptx::bulk_load_cg(values[i], lsa_buffers[rank_idx] + offset + i * kNumBulkBytes);

    #pragma unroll
    for (int j = 1; j < kNumRanks; j += kNumPeersPerBatch) {
        uint4 peer_values[kNumPeersPerBatch][kNumBlocks];
        #pragma unroll
        for (int k = 0; k < kNumPeersPerBatch; ++ k) {
            if (j + k < kNumRanks) {
                const auto peer_buffer = lsa_buffers[(rank_idx + j + k) % kNumRanks];
                #pragma unroll
                for (int i = 0; i < kNumBlocks; ++ i)
                    ptx::bulk_load_remote(peer_values[k][i], peer_buffer + offset + i * kNumBulkBytes);
            }
        }
        #pragma unroll
        for (int k = 0; k < kNumPeersPerBatch; ++ k) {
            if (j + k < kNumRanks) {
                #pragma unroll
                for (int i = 0; i < kNumBlocks; ++ i)
                    values[i] = add_f32x4(values[i], peer_values[k][i]);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < kNumBlocks; ++ i) {
        if constexpr (kWithScale)
            values[i] = mul_f32x4(values[i], scale);
        st_func(offset + i * kNumBulkBytes, values[i]);
    }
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

// Load each source block once and broadcast it to all scale-up ranks.
// NOTES: `num_bytes` is a multiple of 16. A lane-linear head reaches the first 512-byte boundary (peers share the
// source's alignment); the helper then copies whole blocks with bulk instructions and the rest lane-linearly.
template <int kNumRanks>
__device__ __forceinline__ void lsa_broadcast(const int8_t* src, int8_t* const* lsa_buffers,
                                             const int64_t& offset, const int& num_bytes,
                                             const int& lane_idx, const int& rank_idx) {
    const int misalignment = static_cast<int>(reinterpret_cast<uintptr_t>(src) % kNumBulkBytes);
    const int num_head_bytes = misalignment == 0 ? 0 : min(num_bytes, kNumBulkBytes - misalignment);
    __syncwarp();
    for (int i = lane_idx * static_cast<int>(sizeof(int4)); i < num_head_bytes; i += 32 * static_cast<int>(sizeof(int4))) {
        const auto value = __ldcg(reinterpret_cast<const int4*>(src + i));
        #pragma unroll
        for (int peer = 0; peer < kNumRanks; ++ peer)
            *reinterpret_cast<int4*>(lsa_buffers[peer] + offset + i) = value;
    }
    __syncwarp();

    void* dst = lane_idx < kNumRanks ? lsa_buffers[lane_idx] + offset + num_head_bytes : nullptr;
    ptx::bulk_copy_warp_iter_broadcast<int4, 4, kNumRanks>(
        dst, src + num_head_bytes, num_bytes - num_head_bytes, lane_idx, lane_idx, rank_idx);
    ptx::tma_store_wait();
    __syncwarp();
}

// The received chunk is local. A whole warp adds whole blocks with bulk instructions; the tail uses vector accesses.
template <bool kWithScale>
__device__ __forceinline__ void reduce_add_local(void* dst_ptr, const void* src_ptr, const int& num_bytes,
                                                const float& scale, const int& lane_idx) {
    auto* dst = static_cast<int8_t*>(dst_ptr);
    const auto* src = static_cast<const int8_t*>(src_ptr);
    __syncwarp();
    int processed = 0;
    for (; processed + kNumBulkBytes <= num_bytes; processed += kNumBulkBytes) {
        uint4 x, y;
        ptx::bulk_load_cg(x, dst + processed);
        ptx::bulk_load_cg(y, src + processed);
        auto value = add_f32x4(x, y);
        if constexpr (kWithScale)
            value = mul_f32x4(value, scale);
        ptx::bulk_store_local_cg(dst + processed, value);
    }
    for (int i = processed + lane_idx * static_cast<int>(sizeof(float4)); i < num_bytes; i += 32 * sizeof(float4)) {
        auto value = ptx::fadd4(ld_volatile_f32x4(dst + i), ld_volatile_f32x4(src + i));
        if constexpr (kWithScale)
            value = ptx::fmul4(value, scale);
        *reinterpret_cast<float4*>(dst + i) = value;
    }
    __syncwarp();
}

}  // namespace deep_ep::bucket
