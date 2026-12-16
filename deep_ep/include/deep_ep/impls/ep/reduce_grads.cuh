#pragma once

#include <cstdint>
#include <pccl.h>
#include <pccl_device.h>

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/layout/ep/eplb.cuh>
#include <deep_ep/layout/ep/workspace.cuh>

namespace deep_ep::ep {

namespace detail {

static constexpr int kLBReduceBulkBytes = 512;

struct LBGradSource {
    uint16_t src_rank;
    uint16_t redundant_expert_idx;
};

__device__ __forceinline__ uint4 lb_add_f32x4(const uint4& a, const uint4& b) {
    const auto v = ptx::fadd4(reinterpret_cast<const float4&>(a), reinterpret_cast<const float4&>(b));
    return reinterpret_cast<const uint4&>(v);
}

__device__ __forceinline__ float4 lb_ld_remote_f32x4(const void* ptr) {
    const auto* p = static_cast<const volatile float*>(ptr);
    return make_float4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ void lb_bulk_load_src(uint4& val, const void* ptr, const bool& is_local) {
    if (is_local)
        ptx::bulk_load_cg(val, ptr);
    else
        ptx::bulk_load_remote(val, ptr);
}

// Single-source 2-stage double-buffered 512B bulk FP32 reduction: `local += remote`.
// Uses `kUnroll = 8` (4 KiB per step = 8 in-flight remote bulk loads per warp).
// Local HBM loads are issued BEFORE the next remote prefetch so `vldcnt` FIFO allows
// `finish_step` to consume `(lv, rv[phase])` while all 8 prefetched remote loads stay in flight.
template <int kUnroll = 8>
__device__ __forceinline__ void lb_reduce_chunk_single(
    int8_t* local_dst, const int8_t* remote_src, const int& num_bytes,
    const bool& is_local, const int& lane_idx) {
    constexpr int kStepBytes = kUnroll * kLBReduceBulkBytes;
    const int num_steps = num_bytes / kStepBytes;

    auto finish_step = [&](const int& off, uint4 (&lv)[kUnroll], const uint4 (&rv)[kUnroll]) {
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            lv[u] = lb_add_f32x4(lv[u], rv[u]);
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            ptx::bulk_store_local(local_dst + off + u * kLBReduceBulkBytes, lv[u]);
    };

    if (num_steps > 0) {
        uint4 rv[2][kUnroll];
        uint4 lv[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            lb_bulk_load_src(rv[0][u], remote_src + u * kLBReduceBulkBytes, is_local);
        int s = 0;
        for (; s + 2 < num_steps; s += 2) {
            #pragma unroll
            for (int phase = 0; phase < 2; ++ phase) {
                const int cur_off = (s + phase) * kStepBytes;
                const int nxt_off = (s + phase + 1) * kStepBytes;
                const int nxt = phase ^ 1;
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u)
                    ptx::bulk_load_cg(lv[u], local_dst + cur_off + u * kLBReduceBulkBytes);
                #pragma unroll
                for (int u = 0; u < kUnroll; ++ u)
                    lb_bulk_load_src(rv[nxt][u], remote_src + nxt_off + u * kLBReduceBulkBytes, is_local);
                finish_step(cur_off, lv, rv[phase]);
            }
        }
        if (s + 1 < num_steps) {
            const int cur_off = s * kStepBytes;
            const int nxt_off = (s + 1) * kStepBytes;
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u)
                ptx::bulk_load_cg(lv[u], local_dst + cur_off + u * kLBReduceBulkBytes);
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u)
                lb_bulk_load_src(rv[1][u], remote_src + nxt_off + u * kLBReduceBulkBytes, is_local);
            finish_step(cur_off, lv, rv[0]);
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u)
                ptx::bulk_load_cg(lv[u], local_dst + nxt_off + u * kLBReduceBulkBytes);
            finish_step(nxt_off, lv, rv[1]);
        } else {
            const int cur_off = s * kStepBytes;
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u)
                ptx::bulk_load_cg(lv[u], local_dst + cur_off + u * kLBReduceBulkBytes);
            finish_step(cur_off, lv, rv[0]);
        }
    }

    int off = num_steps * kStepBytes;
    for (; off + kLBReduceBulkBytes <= num_bytes; off += kLBReduceBulkBytes) {
        uint4 rv, lv;
        lb_bulk_load_src(rv, remote_src + off, is_local);
        ptx::bulk_load_cg(lv, local_dst + off);
        lv = lb_add_f32x4(lv, rv);
        ptx::bulk_store_local(local_dst + off, lv);
    }

    if (off < num_bytes) {
        const int num_vecs = (num_bytes - off) / static_cast<int>(sizeof(float4));
        if (lane_idx < num_vecs) {
            const int vec_off = off + lane_idx * static_cast<int>(sizeof(float4));
            const float4 lv = __ldcg(reinterpret_cast<const float4*>(local_dst + vec_off));
            const float4 rv = is_local
                ? __ldcg(reinterpret_cast<const float4*>(remote_src + vec_off))
                : lb_ld_remote_f32x4(remote_src + vec_off);
            __stcg(reinterpret_cast<float4*>(local_dst + vec_off), ptx::fadd4(lv, rv));
        }
        __syncwarp();
    }
}

// Multi-source (`num_sources >= 2`) 512B bulk FP32 reduction: `local += sum_j remote_j`.
// Issues the first two rotated peers concurrently into `acc` and `pv` (2 * kUnroll in-flight
// bulk loads), then streams remaining peers through `pv`, touching local HBM only once per chunk.
template <int kUnroll = 8>
__device__ __forceinline__ void lb_reduce_chunk_multi(
    int8_t* local_dst,
    int8_t* const* sym_bases,
    const LBGradSource* sources,
    const int& num_sources,
    const int64_t& num_bytes_per_expert,
    const int64_t& chunk_offset,
    const int& num_bytes,
    const int& rank_idx,
    const int& warp_rot,
    const int& lane_idx) {
    constexpr int kStepBytes = kUnroll * kLBReduceBulkBytes;
    const int num_steps = num_bytes / kStepBytes;

    auto get_src_ptr = [&](const int& idx) -> const int8_t* {
        const int j = (idx + warp_rot < num_sources) ? (idx + warp_rot) : (idx + warp_rot - num_sources);
        const LBGradSource s = sources[j];
        return sym_bases[s.src_rank] +
               static_cast<int64_t>(s.redundant_expert_idx) * num_bytes_per_expert + chunk_offset;
    };
    auto is_src_local = [&](const int& idx) -> bool {
        const int j = (idx + warp_rot < num_sources) ? (idx + warp_rot) : (idx + warp_rot - num_sources);
        return sources[j].src_rank == rank_idx;
    };

    for (int s = 0; s < num_steps; ++ s) {
        const int off = s * kStepBytes;
        uint4 acc[kUnroll];
        uint4 pv[kUnroll];

        // Load peer 0 directly into `acc` and peer 1 into `pv` so `2 * kUnroll` (8 KiB) remote
        // bulk loads are simultaneously in flight while using only `2 * kUnroll` uint4 registers.
        const int8_t* p0 = get_src_ptr(0) + off;
        const int8_t* p1 = get_src_ptr(1) + off;
        const bool l0 = is_src_local(0);
        const bool l1 = is_src_local(1);
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            lb_bulk_load_src(acc[u], p0 + u * kLBReduceBulkBytes, l0);
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            lb_bulk_load_src(pv[u], p1 + u * kLBReduceBulkBytes, l1);
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            acc[u] = lb_add_f32x4(acc[u], pv[u]);

        for (int j = 2; j < num_sources; ++ j) {
            const int8_t* pj = get_src_ptr(j) + off;
            const bool lj = is_src_local(j);
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u)
                lb_bulk_load_src(pv[u], pj + u * kLBReduceBulkBytes, lj);
            #pragma unroll
            for (int u = 0; u < kUnroll; ++ u)
                acc[u] = lb_add_f32x4(acc[u], pv[u]);
        }

        // Reuse `pv` for the single local HBM load, then write back once.
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            ptx::bulk_load_cg(pv[u], local_dst + off + u * kLBReduceBulkBytes);
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            acc[u] = lb_add_f32x4(acc[u], pv[u]);
        #pragma unroll
        for (int u = 0; u < kUnroll; ++ u)
            ptx::bulk_store_local(local_dst + off + u * kLBReduceBulkBytes, acc[u]);
    }

    int off = num_steps * kStepBytes;
    for (; off + kLBReduceBulkBytes <= num_bytes; off += kLBReduceBulkBytes) {
        uint4 acc;
        ptx::bulk_load_cg(acc, local_dst + off);
        for (int j = 0; j < num_sources; ++ j) {
            uint4 pv;
            lb_bulk_load_src(pv, get_src_ptr(j) + off, is_src_local(j));
            acc = lb_add_f32x4(acc, pv);
        }
        ptx::bulk_store_local(local_dst + off, acc);
    }

    if (off < num_bytes) {
        const int num_vecs = (num_bytes - off) / static_cast<int>(sizeof(float4));
        if (lane_idx < num_vecs) {
            const int vec_off = off + lane_idx * static_cast<int>(sizeof(float4));
            float4 acc = __ldcg(reinterpret_cast<const float4*>(local_dst + vec_off));
            for (int j = 0; j < num_sources; ++ j) {
                const int8_t* p = get_src_ptr(j) + vec_off;
                const float4 pv = is_src_local(j)
                    ? __ldcg(reinterpret_cast<const float4*>(p))
                    : lb_ld_remote_f32x4(p);
                acc = ptx::fadd4(acc, pv);
            }
            __stcg(reinterpret_cast<float4*>(local_dst + vec_off), acc);
        }
        __syncwarp();
    }
}

// Compute per-expert chunk size so each chunk carries roughly equal remote-load work (`~W_target`),
// regardless of how many peers borrowed that expert (`num_sources`).
__device__ __forceinline__ int32_t compute_lb_reduce_chunk_bytes(
    const int64_t& num_bytes_per_expert,
    const int& num_sources,
    const int& total_sources,
    const int& num_global_warps) {
    constexpr int64_t kMaxWorkBytes = 64 * 1024;
    constexpr int64_t kAlignBytes = 4 * 1024;
    const int64_t min_chunk_bytes = (num_sources == 1) ? (8 * 1024) : (4 * 1024);
    if (num_bytes_per_expert <= min_chunk_bytes)
        return static_cast<int32_t>(num_bytes_per_expert);
    const int64_t total_remote_bytes = num_bytes_per_expert * static_cast<int64_t>(total_sources);
    int64_t work_target = total_remote_bytes / (static_cast<int64_t>(num_global_warps) * 4);
    work_target = max(min_chunk_bytes, min(kMaxWorkBytes, work_target));
    int64_t chunk_bytes = work_target / num_sources;
    chunk_bytes = (chunk_bytes / kAlignBytes) * kAlignBytes;
    chunk_bytes = max(min_chunk_bytes, min(kMaxWorkBytes, chunk_bytes));
    return static_cast<int32_t>(min(chunk_bytes, num_bytes_per_expert));
}

}  // namespace detail

template <int kNumSMs,
          int kNumWarps,
          int kNumRanks,
          int kNumLocalExperts,
          int kNumRedundantExperts,
          int64_t kNumTimeoutCycles>
__global__ void __launch_bounds__(kNumWarps * 32, 1)
lb_reduce_grads(const int* redundancy_mapping,
                const pcclDevComm_t pccl_dev_comm, const pcclWindow_t pccl_window,
                void* workspace,
                const __grid_constant__ layout::EPWeight weight) {
    constexpr int kNumThreads = kNumWarps * 32;
    constexpr int kNumGlobalWarps = kNumSMs * kNumWarps;
    constexpr int kMappingSize = kNumRanks * kNumRedundantExperts;
    constexpr int kMaxCachedSources = kMappingSize <= 0 ? 1 : (kMappingSize < 4096 ? kMappingSize : 4096);
    constexpr bool kCanCacheSources = kNumRedundantExperts <= 65535 and kNumRanks <= 65535 and kNumLocalExperts <= 65535;
    EP_STATIC_ASSERT(kNumWarps > 0 and kNumWarps <= 32, "Invalid number of warps");
    EP_STATIC_ASSERT(ptx::kNumVectorAlignBytes % static_cast<int>(sizeof(float4)) == 0,
                     "Vector alignment must be a multiple of 16 bytes");
    EP_STATIC_ASSERT(kNumSMs <= layout::EPSignals::kNumMaxLBBlockBarriers,
                     "Too many SMs for per-CTA EPLB barrier");
    EP_STATIC_ASSERT(kNumLocalExperts > 0 and kNumLocalExperts <= layout::EPSignals::kNumMaxExpertsPerRank,
                     "Invalid number of local experts");

    const int sm_idx = static_cast<int>(blockIdx.x);
    const int thread_idx = static_cast<int>(threadIdx.x);
    const int warp_idx = ptx::get_warp_idx();
    const int lane_idx = ptx::get_lane_idx();
    // Transpose `(warp_idx, sm_idx)` into the contiguous range partition so each SM's warps
    // spread evenly across all active experts and peers while each warp still walks contiguous chunks.
    const int global_warp_idx = warp_idx * kNumSMs + sm_idx;

    const auto gin = comm::PCCLGin(pccl_dev_comm, pccl_window, 0);
    const int rank_idx = pcclTeamLsa(pccl_dev_comm).rank;
    const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumRanks * kNumLocalExperts);

    // Compact per-CTA shared memory: symmetric peer bases + CSR of remote sources grouped by local expert.
    __shared__ int8_t* s_sym_bases[kNumRanks];
    __shared__ uint16_t s_counts[kNumLocalExperts];
    __shared__ uint16_t s_active_experts[kNumLocalExperts];
    __shared__ uint16_t s_src_offsets[kNumLocalExperts + 1];
    __shared__ int32_t s_chunk_bytes[kNumLocalExperts];
    __shared__ int64_t s_chunk_prefix[kNumLocalExperts + 1];
    __shared__ detail::LBGradSource s_sources[kMaxCachedSources];
    __shared__ int s_num_active;
    __shared__ int s_total_sources;

    for (int i = thread_idx; i < kMappingSize; i += kNumThreads) {
        const int expert_idx = redundancy_mapping[i];
        EP_DEVICE_ASSERT(expert_idx >= -1 and static_cast<int64_t>(expert_idx) <
                         static_cast<int64_t>(kNumRanks) * kNumLocalExperts);
    }
    for (int r = thread_idx; r < kNumRanks; r += kNumThreads) {
        s_sym_bases[r] = gin.get_sym_ptr<pcclTeamTagLsa>(
            static_cast<int8_t*>(weight.redundant_expert_weights), r);
    }
    for (int e = thread_idx; e < kNumLocalExperts; e += kNumThreads)
        s_counts[e] = 0;
    __syncthreads();

    const int64_t num_bytes_per_expert = weight.num_bytes_per_expert;

    // Group all incoming remote redundant copies by `local_expert_idx` into a compact CSR table.
    // Because each `(local_expert, chunk)` is exclusively owned by a single warp, local HBM
    // updates require zero `atomicAdd` and touch local HBM only once per chunk.
    if (thread_idx == 0) {
        int total_sources = 0;
        for (int i = 0; i < kMappingSize; ++ i) {
            const int expert_idx = redundancy_mapping[i];
            if (expert_idx >= 0 and expert_idx / kNumLocalExperts == rank_idx) {
                if (kCanCacheSources and total_sources < kMaxCachedSources)
                    ++ s_counts[expert_idx % kNumLocalExperts];
                ++ total_sources;
            }
        }
        s_total_sources = total_sources;

        int num_active = 0;
        if (kCanCacheSources and num_bytes_per_expert > 0 and
            total_sources > 0 and total_sources <= kMaxCachedSources) {
            uint16_t offset = 0;
            s_chunk_prefix[0] = 0;
            for (int e = 0; e < kNumLocalExperts; ++ e) {
                const uint16_t cnt = s_counts[e];
                if (cnt > 0) {
                    s_active_experts[num_active] = static_cast<uint16_t>(e);
                    s_src_offsets[num_active] = offset;
                    s_counts[e] = offset;  // Reuse `s_counts` as write cursor for pass 2
                    offset = static_cast<uint16_t>(offset + cnt);

                    const int32_t cb = detail::compute_lb_reduce_chunk_bytes(
                        num_bytes_per_expert, cnt, total_sources, kNumGlobalWarps);
                    s_chunk_bytes[num_active] = cb;
                    const int64_t nchunks = math::ceil_div<int64_t>(num_bytes_per_expert, cb);
                    s_chunk_prefix[num_active + 1] = s_chunk_prefix[num_active] + nchunks;
                    ++ num_active;
                }
            }
            s_src_offsets[num_active] = offset;

            // Populate CSR in rotated peer order so adjacent ranks pull staggered peers first.
            for (int step = 1; step <= kNumRanks; ++ step) {
                const int peer = (rank_idx + step) % kNumRanks;
                const int row_base = peer * kNumRedundantExperts;
                for (int c = 0; c < kNumRedundantExperts; ++ c) {
                    const int expert_idx = redundancy_mapping[row_base + c];
                    if (expert_idx >= 0 and expert_idx / kNumLocalExperts == rank_idx) {
                        const int local_e = expert_idx % kNumLocalExperts;
                        const uint16_t pos = s_counts[local_e]++;
                        s_sources[pos] = {static_cast<uint16_t>(peer), static_cast<uint16_t>(c)};
                    }
                }
            }
        }
        s_num_active = num_active;
    }
    __syncthreads();

    auto& barrier_slot = workspace_layout.get_lb_block_barrier_slot(sm_idx);
    comm::lsa_block_barrier<kNumRanks, kNumThreads, kNumTimeoutCycles, /*kWaitWrites=*/false>(
        gin, barrier_slot, rank_idx, sm_idx, thread_idx);

    const int total_sources = s_total_sources;
    const int num_active = s_num_active;
    auto* const local_base = static_cast<int8_t*>(weight.expert_weights);

    if (num_bytes_per_expert > 0 and num_active > 0) {
        // Fast path: contiguous equal-work range `[start_idx, end_idx)` per warp.
        // Every active expert receives warps proportional to its remote source count,
        // all active experts/peers are pulled simultaneously, and no two warps touch the same chunk.
        const int64_t total_chunks = s_chunk_prefix[num_active];
        const int64_t start_idx = (static_cast<int64_t>(global_warp_idx) * total_chunks) / kNumGlobalWarps;
        const int64_t end_idx = (static_cast<int64_t>(global_warp_idx + 1) * total_chunks) / kNumGlobalWarps;

        if (start_idx < end_idx) {
            // Binary search starting active expert `a` such that `s_chunk_prefix[a] <= start_idx < s_chunk_prefix[a + 1]`.
            int lo = 0, hi = num_active - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (s_chunk_prefix[mid] <= start_idx)
                    lo = mid;
                else
                    hi = mid - 1;
            }
            int active_idx = lo;

            for (int64_t idx = start_idx; idx < end_idx; ++ idx) {
                while (idx >= s_chunk_prefix[active_idx + 1])
                    ++ active_idx;

                const int local_e = s_active_experts[active_idx];
                const int src_begin = s_src_offsets[active_idx];
                const int num_sources = s_src_offsets[active_idx + 1] - src_begin;
                const int64_t chunk_bytes = s_chunk_bytes[active_idx];
                const int64_t chunk_idx = idx - s_chunk_prefix[active_idx];
                const int64_t chunk_offset = chunk_idx * chunk_bytes;
                const int copy_bytes = static_cast<int>(min(chunk_bytes, num_bytes_per_expert - chunk_offset));
                int8_t* const local_dst = local_base +
                    static_cast<int64_t>(local_e) * num_bytes_per_expert + chunk_offset;

                if (num_sources == 1) {
                    const detail::LBGradSource src = s_sources[src_begin];
                    const int8_t* const remote_src = s_sym_bases[src.src_rank] +
                        static_cast<int64_t>(src.redundant_expert_idx) * num_bytes_per_expert + chunk_offset;
                    detail::lb_reduce_chunk_single<8>(
                        local_dst, remote_src, copy_bytes, src.src_rank == rank_idx, lane_idx);
                } else {
                    const int warp_rot = global_warp_idx % num_sources;
                    detail::lb_reduce_chunk_multi<8>(
                        local_dst, s_sym_bases, s_sources + src_begin, num_sources,
                        num_bytes_per_expert, chunk_offset, copy_bytes,
                        rank_idx, warp_rot, lane_idx);
                }
            }
        }
    } else if (num_bytes_per_expert > 0 and total_sources > 0) {
        // Safe streaming fallback when incoming sources exceed SMEM cache capacity or uint16_t index range.
        const int64_t num_floats = num_bytes_per_expert / static_cast<int64_t>(sizeof(float));
        #pragma unroll 1
        for (int step = 1; step <= kNumRanks; ++ step) {
            const int peer = (rank_idx + step) % kNumRanks;
            const int row_base = peer * kNumRedundantExperts;
            for (int c = 0; c < kNumRedundantExperts; ++ c) {
                const int expert_idx = redundancy_mapping[row_base + c];
                if (expert_idx < 0 or expert_idx / kNumLocalExperts != rank_idx)
                    continue;
                const int local_e = expert_idx % kNumLocalExperts;
                auto* const dst_f = reinterpret_cast<float*>(
                    local_base + static_cast<int64_t>(local_e) * num_bytes_per_expert);
                const auto* const src_f = reinterpret_cast<const volatile float*>(
                    s_sym_bases[peer] + static_cast<int64_t>(c) * num_bytes_per_expert);
                const int64_t start = static_cast<int64_t>(global_warp_idx) * 32 + lane_idx;
                const int64_t stride = static_cast<int64_t>(kNumGlobalWarps) * 32;
                for (int64_t i = start; i < num_floats; i += stride)
                    atomicAdd(dst_f + i, src_f[i]);
            }
        }
    }

    // Exit barrier: drains local `.kp2` stores and ensures all remote reads have completed
    // before any peer mutates its redundant gradient buffer.
    comm::lsa_block_barrier<kNumRanks, kNumThreads, kNumTimeoutCycles, /*kWaitWrites=*/true>(
        gin, barrier_slot, rank_idx, sm_idx, thread_idx);
}

}  // namespace deep_ep::ep
