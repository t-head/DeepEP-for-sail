#pragma once

#include <deep_ep/comm/barrier.cuh>
#include <deep_ep/comm/bucket.cuh>
#include <deep_ep/layout/bucket/workspace.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/stochastic_bf16.cuh>

namespace deep_ep::bucket {

// PPU implementation without TMA/multimem: LSA local reduction, RAIL
// exchange, then reduce/broadcast. Each context uses a separate scratch buffer;
// communication barriers order every stage. FP32 local summation order and
// performance may differ from a multimem implementation and are not yet validated.
template <bool kReduceScatter, int kNumRDMARanks, int kNumNVLRanks,
          int kNumSMs, int kNumQPs, int64_t kTimeout, int kContext,
          bool kBf16Comm = false, int kNumThreads = 128>
__device__ __forceinline__ void ppu_collective(
    const pcclDevComm_t& dev_comm, const pcclWindow_t& window,
    void* workspace_ptr, void* buffer, const float& scale,
    const int& num_buckets, const comm::BucketList& buckets) {
    constexpr int kNumRanks = kNumRDMARanks * kNumNVLRanks;
    EP_STATIC_ASSERT(not kBf16Comm or (kReduceScatter and kNumNVLRanks == 1), "BF16 is RDMA-only reduce-scatter");
    constexpr int kContextBytes = layout::ChunkStorage::kNumBytes / kNumMaxContexts;
    constexpr int kMaxChunkBytes = kContextBytes / (2 * kNumRDMARanks);
    constexpr int kChunkBytes = (kMaxChunkBytes < 64 * 1024 ? kMaxChunkBytes : 64 * 1024) /
                                kNumRDMAAlignmentBytes * kNumRDMAAlignmentBytes;
    constexpr int kChunkElems = kChunkBytes / sizeof(float);
    EP_STATIC_ASSERT(kChunkBytes > 0 and kContext >= 0 and kContext < kNumMaxContexts,
                     "Invalid PPU collective scratch layout");
    EP_STATIC_ASSERT(2 * kNumRDMARanks * kChunkBytes <= kContextBytes, "Insufficient scratch storage");
    const int sm = blockIdx.x, thread = threadIdx.x;
    const int lane = ptx::get_lane_idx(), warp = ptx::get_warp_idx();
    const int global_thread = sm * kNumThreads + thread;
    const int global_warp = sm * (kNumThreads / 32) + warp;
    const int rank = dev_comm.rank;
    const int nvl_rank = dev_comm.lsaRank;
    const int rdma_rank = rank / kNumNVLRanks;
    auto& workspace = *static_cast<layout::BucketWorkspace*>(workspace_ptr);
    auto& signals = workspace.signals[kContext].barrier;
    auto* scratch = reinterpret_cast<float*>(workspace.chunk_storage.data + kContext * kContextBytes);
    auto* received = scratch + kNumRDMARanks * kChunkElems;
    const auto [qp, sharing] = comm::get_qp_mode<kNumSMs, kNumQPs, kNumThreads / 32>(sm, warp);
    const auto gin = comm::PCCLGin(dev_comm, window, qp, sharing);
    const auto barrier = [&]() {
        // Publish the GPU store here; a system fence is not NIC completion,
        // which GIN flush handles.
        ptx::fence_acq_rel_sys();
        comm::gpu_barrier<true, kNumRDMARanks, kNumNVLRanks, kNumSMs, kNumThreads,
                          kNumQPs, kTimeout, comm::kKernelBarrierTag, true, true, true>(
            gin, signals, rdma_rank, nvl_rank, sm, thread);
    };
    barrier();

    for (int bucket_idx = 0; bucket_idx < num_buckets; ++bucket_idx) {
        const auto bucket = buckets[bucket_idx];
        const int64_t shard_bytes = kReduceScatter ? bucket.num_bytes : bucket.num_bytes / kNumRanks;
        EP_DEVICE_ASSERT(shard_bytes > 0 and shard_bytes % sizeof(float) == 0);
        for (int64_t chunk_offset = 0; chunk_offset < shard_bytes; chunk_offset += kChunkBytes) {
            const int bytes = static_cast<int>(min(static_cast<int64_t>(kChunkBytes), shard_bytes - chunk_offset));
            const int elems = bytes / sizeof(float);
            EP_DEVICE_ASSERT(not kBf16Comm or elems % 4 == 0);

            // Each LSA rank owns all scaleout target shards on the same lane.
            for (int dst_node = 0; dst_node < kNumRDMARanks; ++dst_node) {
                const int dst_rank = dst_node * kNumNVLRanks + nvl_rank;
                const int64_t offset = bucket.offset + dst_rank * shard_bytes + chunk_offset;
                auto* input = math::advance_ptr<float>(buffer, offset);
                if constexpr (kBf16Comm) {
                    if (dst_node != rdma_rank) {
                        // Software carry rounding replaces the cvt.rs instruction that HGCC
                        // lowers to a trap. Keeps the float4 content hash, bucket-relative
                        // index, and random half-word assignment.
                        auto* packed = reinterpret_cast<uint32_t*>(scratch + dst_node * kChunkElems);
                        for (int i = global_thread; i < elems / 4; i += kNumSMs * kNumThreads) {
                            const auto v = reinterpret_cast<const float4*>(input)[i];
                            const uint32_t x = __float_as_uint(v.x), y = __float_as_uint(v.y);
                            const uint32_t z = __float_as_uint(v.z), w = __float_as_uint(v.w);
                            uint32_t h = x * 0x5671D42Bu + y * 0x9995E499u + z * 0xACE1B8A5u + w * 0xE153538Du +
                                         static_cast<uint32_t>(dst_node * (shard_bytes / 16) + chunk_offset / 16 + i);
                            h ^= h >> 23;
                            h *= 0x7FEB352Du;
                            h ^= h >> 16;
                            uint32_t h1 = h * 0x846CA68Bu, h2 = h * 0xD35A2D97u;
                            h1 ^= h1 >> 11;
                            h2 ^= h2 >> 11;
                            packed[i * 2] = math::stochastic_bf16x2_bits(x, y, h1);
                            packed[i * 2 + 1] = math::stochastic_bf16x2_bits(z, w, h2);
                        }
                        continue;
                    }
                }
                for (int i = global_thread; i < elems; i += kNumSMs * kNumThreads) {
                    float value = 0;
                    for (int peer = 0; peer < kNumNVLRanks; ++peer) {
                        const auto* ptr = gin.get_sym_ptr<pcclTeamTagLsa>(input, peer);
                        value = __fadd_rn(value, static_cast<const volatile float*>(ptr)[i]);
                    }
                    scratch[dst_node * kChunkElems + i] = value;
                }
            }
            barrier();

            // RAIL numbering matches PCCL's connection model; the remote window
            // reads the target node's local reduction.
            for (int peer = global_warp; peer < kNumRDMARanks; peer += kNumSMs * (kNumThreads / 32)) {
                auto* dst = received + peer * kChunkElems;
                auto* src = scratch + rdma_rank * kChunkElems;
                if (peer == rdma_rank) {
                    for (int i = lane; i < elems; i += 32)
                        dst[i] = src[i];
                } else {
                    gin.get<pcclTeamTagRail, pcclCoopWarp>(
                        window, gin.get_sym_offset(src), window, gin.get_sym_offset(dst),
                        kBf16Comm ? bytes / 2 : bytes, peer);
                }
            }
            barrier();

            const int64_t output_offset = bucket.offset + rank * shard_bytes + chunk_offset;
            auto* output = math::advance_ptr<float>(buffer, output_offset);
            for (int i = global_thread; i < elems; i += kNumSMs * kNumThreads) {
                float value = 0;
                // Matches the rotate-peer accumulation order of the RDMA-only path.
                for (int j = 0; j < kNumRDMARanks; ++j) {
                    const int peer = (rdma_rank - j + kNumRDMARanks) % kNumRDMARanks;
                    float operand;
                    if constexpr (kBf16Comm) {
                        operand = peer == rdma_rank ? received[peer * kChunkElems + i] :
                            __bfloat162float(reinterpret_cast<const ppu_bfloat16*>(received + peer * kChunkElems)[i]);
                    } else {
                        operand = received[peer * kChunkElems + i];
                    }
                    value = __fadd_rn(value, operand);
                }
                output[i] = value * scale;
            }
            barrier();

            if constexpr (not kReduceScatter) {
                // First broadcast the owned shard over RAIL, then let each LSA lane
                // broadcast all shards it received.
                for (int peer = global_warp; peer < kNumRDMARanks; peer += kNumSMs * (kNumThreads / 32)) {
                    if (peer != rdma_rank and lane == 0)
                        gin.put<pcclTeamTagRail>(output, output, bytes, peer);
                }
                barrier();
                for (int node = 0; node < kNumRDMARanks; ++node) {
                    auto* src = math::advance_ptr<float>(buffer,
                        bucket.offset + (node * kNumNVLRanks + nvl_rank) * shard_bytes + chunk_offset);
                    for (int peer = 0; peer < kNumNVLRanks; ++peer) {
                        if (peer == nvl_rank)
                            continue;
                        auto* dst = gin.get_sym_ptr<pcclTeamTagLsa>(src, peer);
                        for (int i = global_thread; i < elems; i += kNumSMs * kNumThreads)
                            dst[i] = static_cast<const volatile float*>(src)[i];
                    }
                }
                barrier();
            }
        }
    }
}

template <int kRDMARanks, int kNVLRanks, int kSMs, int kQPs, int64_t kTimeout, int kContext>
__global__ void __launch_bounds__(128, 1) ppu_all_reduce_impl(
    const pcclDevComm_t dev_comm, const pcclWindow_t window,
    void* workspace, void* buffer, const float scale,
    const int num_buckets, const __grid_constant__ comm::BucketList buckets) {
    ppu_collective<false, kRDMARanks, kNVLRanks, kSMs, kQPs, kTimeout, kContext>(
        dev_comm, window, workspace, buffer, scale, num_buckets, buckets);
}

template <int kRDMARanks, int kNVLRanks, int kSMs, int kQPs, int64_t kTimeout, int kContext, bool kBf16Comm = false>
__global__ void __launch_bounds__(128, 1) ppu_reduce_scatter_impl(
    const pcclDevComm_t dev_comm, const pcclWindow_t window,
    void* workspace, void* buffer, const float scale,
    const int num_buckets, const __grid_constant__ comm::BucketList buckets) {
    ppu_collective<true, kRDMARanks, kNVLRanks, kSMs, kQPs, kTimeout, kContext, kBf16Comm>(
        dev_comm, window, workspace, buffer, scale, num_buckets, buckets);
}

}  // namespace deep_ep::bucket
