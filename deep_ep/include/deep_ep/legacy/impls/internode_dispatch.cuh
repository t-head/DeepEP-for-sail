#pragma once

#include <deep_ep/legacy/common/configs.cuh>
#include <deep_ep/legacy/common/buffer.cuh>
#include <deep_ep/legacy/common/utils.cuh>
#include <deep_ep/legacy/common/internode_utils.cuh>
#include <deep_ep/legacy/common/internode_meta.cuh>
#include <deep_ep/legacy/common/backend_traits.cuh>

namespace deep_ep {
namespace legacy {
namespace internode {

// Keep printf argument packing out of the register-intensive forwarding loop.
static __device__ __noinline__ void report_dispatch_rdma_timeout(
        int channel_id, int rdma_rank, int nvl_rank, int peer, int lane_id,
        int head, int tail, int remaining, int returned) {
    printf("DeepEP dispatch forwarder timeout (RDMA check), channel: %d, RDMA: %d, nvl: %d, peer: %d, "
           "src RDMA lane: %d, head: %d, tail: %d, remaining: %d, returned: %d\n",
           channel_id, rdma_rank, nvl_rank, peer, lane_id, head, tail, remaining, returned);
}

static __device__ __noinline__ void report_dispatch_nvl_timeout(
        int channel_id, int rdma_rank, int nvl_rank, int src, int dst_nvl_rank,
        int dst_head, int dst_tail, int count, int dst_cap) {
    printf("DeepEP dispatch forwarder timeout (NVL check), channel: %d, RDMA: %d, nvl: %d, src RDMA: %d, "
           "dst NVL: %d, head: %d, tail: %d, count: %d, capacity: %d\n",
           channel_id, rdma_rank, nvl_rank, src, dst_nvl_rank, dst_head, dst_tail, count, dst_cap);
}

template <typename Backend, bool kLowLatencyMode, int kNumRDMARanks, bool kCachedMode,
          int kNumDispatchRDMASenderWarps, int kNumRanksPerNode, typename kScaleType, int kNumTopkRDMARanks = get_num_topk_rdma_ranks(kNumRDMARanks)>
__global__ void __launch_bounds__(((kNumDispatchRDMASenderWarps + 1 + kNumRanksPerNode) * 32), 1)
dispatch(int4* recv_x, void* recv_x_scales, int64_t* recv_topk_idx, float* recv_topk_weights, SourceMeta* recv_src_meta,
         const int4* x, const void* x_scales, const int64_t* topk_idx, const float* topk_weights,
         int* send_rdma_head, int* send_nvl_head,
         int* recv_rdma_channel_prefix_matrix, int* recv_gbl_channel_prefix_matrix,
         const int* rdma_channel_prefix_matrix, const int* recv_rdma_rank_prefix_sum,
         const int* gbl_channel_prefix_matrix, const int* recv_gbl_rank_prefix_sum,
         const bool* is_token_in_rank,
         int num_tokens, int num_worst_tokens, int hidden_int4, int num_scales, int num_topk, int num_experts,
         int scale_token_stride, int scale_hidden_stride,
         void* rdma_buffer_ptr, int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens,
         void** buffer_ptrs, int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
         int rank, int num_ranks, uint64_t timeout_cycles, int recv_scale_token_stride, int recv_scale_hidden_stride,
         typename Backend::Handle comm_handle) {
    constexpr bool kUseCachedFastPath = kCachedMode && kNumRDMARanks == 2 && kNumRanksPerNode == 8;
#ifndef BYPASS_ICN
    constexpr bool kUseCooperativeForwarder = kUseCachedFastPath;
#else
    constexpr bool kUseCooperativeForwarder = false;
#endif

    enum class WarpRole {
        kRDMASender,
        kRDMASenderCoordinator,
        kRDMAAndNVLForwarder,
        kForwarderCoordinator,
        kNVLReceivers
    };

    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto num_threads = static_cast<int>(blockDim.x), num_warps = num_threads / 32;
    const auto thread_id = static_cast<int>(threadIdx.x), warp_id = thread_id / 32, lane_id = get_lane_id();
    const auto num_channels = static_cast<int>(gridDim.x) / 2, channel_id = sm_id / 2;
    const bool is_forwarder = sm_id % 2 == 0;
    const auto rdma_rank = rank / kNumRanksPerNode, nvl_rank = rank % kNumRanksPerNode;
    // Per-invocation communication object (Rail team, channel-based context).
    typename Backend::template Comm<kLowLatencyMode, kNumRanksPerNode, TeamKind::Rail> comm(comm_handle, channel_id, nvl_rank);

    const auto role_meta = [=]() -> std::pair<WarpRole, int> {
        if (is_forwarder) {
            if (warp_id < kNumRanksPerNode) {
                return {WarpRole::kRDMAAndNVLForwarder, (warp_id + channel_id) % kNumRanksPerNode};
            } else {
                return {WarpRole::kForwarderCoordinator, warp_id - kNumRanksPerNode};
            }
        } else if (warp_id < kNumDispatchRDMASenderWarps) {
            return {WarpRole::kRDMASender, -1};
        } else if (warp_id == kNumDispatchRDMASenderWarps) {
            return {WarpRole::kRDMASenderCoordinator, -1};
        } else {
            return {WarpRole::kNVLReceivers, (warp_id + channel_id - kNumDispatchRDMASenderWarps) % kNumRanksPerNode};
        }
    }();
    auto warp_role = role_meta.first;
    auto target_rank = role_meta.second; // Not applicable for RDMA senders
    EP_DEVICE_ASSERT(num_warps == kNumDispatchRDMASenderWarps + 1 + kNumRanksPerNode);

    // Data checks
    EP_DEVICE_ASSERT(num_topk <= 32);

    // RDMA symmetric layout
    auto hidden_bytes = hidden_int4 * sizeof(int4);
    auto num_bytes_per_rdma_token = get_num_bytes_per_rdma_token(hidden_int4, num_scales, num_topk, num_topk);
    auto rdma_channel_data = SymBuffer<int8_t>(rdma_buffer_ptr, num_max_rdma_chunked_recv_tokens * num_bytes_per_rdma_token, kNumRDMARanks, channel_id, num_channels);
    auto rdma_channel_meta = SymBuffer<int>(rdma_buffer_ptr, kNumRanksPerNode * 2 + 2, kNumRDMARanks, channel_id, num_channels);
    auto rdma_channel_head = SymBuffer<uint64_t, false>(rdma_buffer_ptr, 1, kNumRDMARanks, channel_id, num_channels);
    auto rdma_channel_tail = SymBuffer<uint64_t, false>(rdma_buffer_ptr, 1, kNumRDMARanks, channel_id, num_channels);

    // NVL buffer layouts
    // NOTES: `rs_wr_buffer_ptr` means "Read for Senders, Write for Receivers", `ws_rr_buffer_ptr` means "Write for Senders, Read for Receivers"
    void *rs_wr_buffer_ptr = nullptr, *ws_rr_buffer_ptr = nullptr;
    int rs_wr_rank = 0, ws_rr_rank = 0;
    if (warp_role == WarpRole::kRDMAAndNVLForwarder)
        rs_wr_buffer_ptr = buffer_ptrs[nvl_rank], ws_rr_buffer_ptr = buffer_ptrs[target_rank], rs_wr_rank = nvl_rank, ws_rr_rank = target_rank;
    if (warp_role == WarpRole::kNVLReceivers)
        rs_wr_buffer_ptr = buffer_ptrs[target_rank], ws_rr_buffer_ptr = buffer_ptrs[nvl_rank], rs_wr_rank = target_rank, ws_rr_rank = nvl_rank;

    // Allocate buffers
    auto nvl_channel_x = AsymBuffer<int4>(ws_rr_buffer_ptr, num_max_nvl_chunked_recv_tokens * hidden_int4, kNumRanksPerNode, channel_id, num_channels, rs_wr_rank).advance_also(rs_wr_buffer_ptr);
    auto nvl_channel_src_meta = AsymBuffer<SourceMeta>(ws_rr_buffer_ptr, num_max_nvl_chunked_recv_tokens, kNumRanksPerNode, channel_id, num_channels, rs_wr_rank).advance_also(rs_wr_buffer_ptr);
    auto nvl_channel_x_scales = AsymBuffer<float>(ws_rr_buffer_ptr, num_max_nvl_chunked_recv_tokens * num_scales, kNumRanksPerNode, channel_id, num_channels, rs_wr_rank).advance_also(rs_wr_buffer_ptr);
    auto nvl_channel_topk_idx = AsymBuffer<int>(ws_rr_buffer_ptr, num_max_nvl_chunked_recv_tokens * num_topk, kNumRanksPerNode, channel_id, num_channels, rs_wr_rank).advance_also(rs_wr_buffer_ptr);
    auto nvl_channel_topk_weights = AsymBuffer<float>(ws_rr_buffer_ptr, num_max_nvl_chunked_recv_tokens * num_topk, kNumRanksPerNode, channel_id, num_channels, rs_wr_rank).advance_also(rs_wr_buffer_ptr);
    auto nvl_channel_prefix_start = AsymBuffer<int>(ws_rr_buffer_ptr, kNumRDMARanks, kNumRanksPerNode, channel_id, num_channels, rs_wr_rank).advance_also(rs_wr_buffer_ptr);
    auto nvl_channel_prefix_end = AsymBuffer<int>(ws_rr_buffer_ptr, kNumRDMARanks, kNumRanksPerNode, channel_id, num_channels, rs_wr_rank).advance_also(rs_wr_buffer_ptr);
    auto nvl_channel_head = AsymBuffer<int>(rs_wr_buffer_ptr, 1, kNumRanksPerNode, channel_id, num_channels, ws_rr_rank).advance_also(ws_rr_buffer_ptr);
    auto nvl_channel_tail = AsymBuffer<int>(ws_rr_buffer_ptr, 1, kNumRanksPerNode, channel_id, num_channels, rs_wr_rank).advance_also(rs_wr_buffer_ptr);

    // RDMA sender warp synchronization
    __shared__ volatile int rdma_send_next_token_idx;
    __shared__ volatile int rdma_send_channel_tail[kNumRDMARanks];
    __shared__ volatile int rdma_send_channel_next_tail[kNumRDMARanks];
    auto sync_rdma_sender_smem = []() { asm volatile("ppu.bar.sync 0, %0;" :: "r"((kNumDispatchRDMASenderWarps + 1) * 32)); };

    // Forward warp synchronization
    __shared__ volatile int forward_channel_head[kNumRanksPerNode][kNumRDMARanks];
    __shared__ volatile bool forward_channel_retired[kNumRanksPerNode];
    auto sync_forwarder_smem = []() { asm volatile("ppu.bar.sync 1, %0;" :: "r"((kNumRanksPerNode + 1) * 32)); };

    if (warp_role == WarpRole::kRDMASender) {
        // Get tasks
        int token_start_idx, token_end_idx;
        get_channel_task_range(num_tokens, num_channels, channel_id, token_start_idx, token_end_idx);

        // Clean shared memory
        EP_STATIC_ASSERT(kNumRDMARanks <= 32, "Invalid number of RDMA ranks");
        (warp_id == 0 and lane_id == 0) ? (rdma_send_next_token_idx = token_start_idx) : 0;
        (warp_id == 0 and lane_id < kNumRDMARanks) ? (rdma_send_channel_tail[lane_id] = 0) : 0;
        (warp_id == 0 and lane_id < kNumRDMARanks) ? (rdma_send_channel_next_tail[lane_id] = 0) : 0;

        // Send number of tokens in this channel by `-value - 1`
        for (int dst_rdma_rank = warp_id; dst_rdma_rank < kNumRDMARanks; dst_rdma_rank += kNumDispatchRDMASenderWarps) {
            auto dst_ptr = dst_rdma_rank == rdma_rank ? rdma_channel_meta.recv_buffer(dst_rdma_rank) : rdma_channel_meta.send_buffer(dst_rdma_rank);
            if (lane_id < kNumRanksPerNode) {
                dst_ptr[lane_id] = -(channel_id == 0 ? 0 : gbl_channel_prefix_matrix[(dst_rdma_rank * kNumRanksPerNode + lane_id) * num_channels + channel_id - 1]) - 1;
            } else if (lane_id < kNumRanksPerNode * 2) {
                dst_ptr[lane_id] = -gbl_channel_prefix_matrix[(dst_rdma_rank * kNumRanksPerNode + lane_id - kNumRanksPerNode) * num_channels + channel_id] - 1;
            }
            if (kNumRanksPerNode == 16) {
                if (lane_id == 0) {
                    dst_ptr[kNumRanksPerNode * 2 + lane_id] = -(channel_id == 0 ? 0 : rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel_id - 1]) - 1;
                } else if (lane_id == 1) {
                    dst_ptr[kNumRanksPerNode * 2 + lane_id] = -rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel_id] - 1;
                }
            } else {
                if (lane_id == kNumRanksPerNode * 2) {
                    dst_ptr[lane_id] = -(channel_id == 0 ? 0 : rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel_id - 1]) - 1;
                } else if (lane_id == kNumRanksPerNode * 2 + 1) {
                    dst_ptr[lane_id] = -rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel_id] - 1;
                }
            }

            if (dst_rdma_rank != rdma_rank) {
                comm.put_meta_warp(rdma_channel_meta.recv_buffer(rdma_rank), rdma_channel_meta.send_buffer(dst_rdma_rank), kNumRanksPerNode * 2 + 2, dst_rdma_rank);
            }
        }

        if constexpr (Backend::kind == BackendKind::Sailshmem)
            comm.fence();

        sync_rdma_sender_smem();

        // Iterate over tokens and copy into buffer
        int64_t token_idx;
        int cached_rdma_channel_head = 0, last_rdma_tail_idx = -1;
        auto send_buffer = lane_id == rdma_rank ? rdma_channel_data.recv_buffer(lane_id) : rdma_channel_data.send_buffer(lane_id);
        for (token_idx = token_start_idx + warp_id; token_idx < token_end_idx; token_idx += kNumDispatchRDMASenderWarps) {
            TokenInRank<kNumRanksPerNode> is_token_in_rank_i;
            // Read RDMA rank existence
            if (lane_id < kNumRDMARanks)
                // todo: define a struct type, sizeof() == NUM_MAX_NVL_PEERS
                is_token_in_rank_i.set_val(reinterpret_cast<const void*>(is_token_in_rank + token_idx * num_ranks + lane_id * kNumRanksPerNode));

            // Acquire sequential lock
            while (lane_id == 0 and rdma_send_next_token_idx != token_idx);
            __syncwarp();

            // Acquire next tail
            int rdma_tail_idx = -1;
            if (is_token_in_rank_i.hasVal()) {
                rdma_tail_idx = rdma_send_channel_next_tail[lane_id] ++;

                // Wait the remote buffer to be released
                auto start_time = clock64();
                while (rdma_tail_idx - cached_rdma_channel_head >= num_max_rdma_chunked_recv_tokens) {
                    cached_rdma_channel_head = comm.load_rdma_channel_head(
                            rdma_channel_head.buffer(lane_id), cached_rdma_channel_head);

                    // Timeout check
                    if (clock64() - start_time >= timeout_cycles) {
                        printf("DeepEP dispatch RDMA sender timeout, channel: %d, RDMA: %d, nvl: %d, dst RDMA lane: %d, head: %d, tail: %d, cached head: %d\n",
                            channel_id,
                            rdma_rank,
                            nvl_rank,
                            lane_id,
                            comm.load_rdma_channel_head(rdma_channel_head.buffer(lane_id)),
                            rdma_tail_idx,
                            cached_rdma_channel_head);
                        trap();
                    }
                }
            }
            __syncwarp();

            // Store RDMA head for combine
            if (lane_id < kNumRDMARanks and not kCachedMode)
                send_rdma_head[token_idx * kNumRDMARanks + lane_id] = rdma_tail_idx;

            // Update last token tail
            if (last_rdma_tail_idx >= 0)
                st_release_cta(const_cast<const int *>(rdma_send_channel_tail + lane_id), last_rdma_tail_idx + 1);
            last_rdma_tail_idx = rdma_tail_idx;

            __syncwarp();
            // Release sequential lock
            lane_id == 0 ? (rdma_send_next_token_idx += 1) : 0;

            // Broadcast tails
            SourceMeta src_meta;
            int num_topk_ranks = 0, topk_ranks[kNumTopkRDMARanks];
            void* dst_send_buffers[kNumTopkRDMARanks];
            #pragma unroll
            for (int i = 0, slot_idx; i < kNumRDMARanks; ++ i) if ((slot_idx = __shfl_sync(0xffffffff, rdma_tail_idx, i)) >= 0) {
                slot_idx = slot_idx % num_max_rdma_chunked_recv_tokens;
                topk_ranks[num_topk_ranks] = i;
                // auto recv_is_token_in_rank_uint128 = broadcast(is_token_in_rank_uint128, i);
                // auto recv_is_token_in_rank_values = reinterpret_cast<const bool*>(&recv_is_token_in_rank_uint128);
                auto recv_is_token_in_rank = is_token_in_rank_i.get_recv_is_token_in_rank(i);
                if (lane_id == num_topk_ranks)
                    src_meta = SourceMeta(rdma_rank, recv_is_token_in_rank, kNumRanksPerNode);
                dst_send_buffers[num_topk_ranks ++] = reinterpret_cast<uint8_t*>(broadcast(send_buffer, i)) + slot_idx * num_bytes_per_rdma_token;
            }
            EP_DEVICE_ASSERT(num_topk_ranks <= kNumTopkRDMARanks);

            // Copy `x` into symmetric send buffer
            if constexpr (kUseCachedFastPath) {
                // Even a remote node's send ring is local until the RDMA put.
                // Load each tile once and reuse its registers for both rings.
                const auto src = x + static_cast<int64_t>(token_idx) * hidden_int4;
                int offset = 0;
                auto pack = [&](auto unroll) {
                    constexpr int U = decltype(unroll)::value;
                    for (; offset + 32 * U <= hidden_int4; offset += 32 * U) {
                        uint4 data[U];
                        #pragma unroll
                        for (int u = 0; u < U; ++u)
                            BulkFetch128CG(data[u], src + offset + u * 32);
                        #pragma unroll
                        for (int d = 0; d < kNumRDMARanks; ++d) {
                            if (d < num_topk_ranks) {
                                auto dst = reinterpret_cast<int4*>(dst_send_buffers[d]) + offset;
                                #pragma unroll
                                for (int u = 0; u < U; ++u)
                                    LocalStore128CG(dst + u * 32, data[u]);
                            }
                        }
                    }
                };
                pack(std::integral_constant<int, 4>{});
                pack(std::integral_constant<int, 1>{});
                if (offset + lane_id < hidden_int4) {
                    const int idx = offset + lane_id;
                    const int4 v = __ldcg(src + idx);
                    #pragma unroll
                    for (int d = 0; d < kNumRDMARanks; ++d)
                        if (d < num_topk_ranks)
                            st_cg_global<int4>(reinterpret_cast<int4*>(dst_send_buffers[d]) + idx, v);
                }
            } else {
                auto st_broadcast = [=](const int key, const int4& value) {
                    #pragma unroll
                    for (int j = 0; j < num_topk_ranks; ++ j)
                        st_na_global(reinterpret_cast<int4*>(dst_send_buffers[j]) + key, value);
                };
                UNROLLED_WARP_COPY(5, lane_id, hidden_int4, 0, x + token_idx * hidden_int4, ld_nc_global, st_broadcast);
            }
            #pragma unroll
            for (int i = 0; i < num_topk_ranks; ++ i)
                dst_send_buffers[i] = reinterpret_cast<int4*>(dst_send_buffers[i]) + hidden_int4;

            // Copy source metadata into symmetric send buffer
            if (lane_id < num_topk_ranks)
                st_na_global(reinterpret_cast<SourceMeta*>(dst_send_buffers[lane_id]), src_meta);
            #pragma unroll
            for (int i = 0; i < num_topk_ranks; ++ i)
                dst_send_buffers[i] = reinterpret_cast<SourceMeta*>(dst_send_buffers[i]) + 1;

            // Copy `x_scales` into symmetric send buffer
            #pragma unroll
            for (int i = lane_id; i < num_scales; i += 32) {
                auto offset = token_idx * scale_token_stride + i * scale_hidden_stride;
                auto value = ld_nc_global((kScaleType*)x_scales + offset);
                #pragma unroll
                for (int j = 0; j < num_topk_ranks; ++ j)
                    st_na_global(reinterpret_cast<kScaleType*>(dst_send_buffers[j]) + i, value);
            }
            #pragma unroll
            for (int i = 0; i < num_topk_ranks; ++ i)
                dst_send_buffers[i] = reinterpret_cast<float*>(dst_send_buffers[i]) + num_scales; //mxfp4 scale maybe uint16 type, but use float to update ptr

            // Copy `topk_idx` and `topk_weights` into symmetric send buffer
            #pragma unroll
            for (int i = lane_id; i < num_topk * num_topk_ranks; i += 32) {
                auto rank_idx = i / num_topk, copy_idx = i % num_topk;
                auto idx_value = static_cast<int>(ld_nc_global(topk_idx + token_idx * num_topk + copy_idx));
                auto weight_value = ld_nc_global(topk_weights + token_idx * num_topk + copy_idx);
                st_na_global(reinterpret_cast<int*>(dst_send_buffers[rank_idx]) + copy_idx, idx_value);
                st_na_global(reinterpret_cast<float*>(dst_send_buffers[rank_idx]) + num_topk + copy_idx, weight_value);
            }
        }

        // Epilogue
        // Acquire sequential lock
        while (lane_id == 0 and rdma_send_next_token_idx != token_idx);
        __syncwarp();

        // Update last token tail
        if (last_rdma_tail_idx >= 0)
            st_release_cta(const_cast<const int*>(rdma_send_channel_tail + lane_id), last_rdma_tail_idx + 1);
        __syncwarp();

        // Release sequential lock
        lane_id == 0 ? (rdma_send_next_token_idx += 1) : 0;
    } else if (warp_role == WarpRole::kRDMASenderCoordinator) {
        // NOTES: in case of splitting, the issued put at the end of the buffer
        EP_DEVICE_ASSERT(num_max_rdma_chunked_recv_tokens % num_max_rdma_chunked_send_tokens == 0);

        // Synchronize shared memory
        sync_rdma_sender_smem();

        // Get number of tokens to send for each RDMA rank
        int num_tokens_to_send = 0;
        if (lane_id < kNumRDMARanks) {
            num_tokens_to_send = rdma_channel_prefix_matrix[lane_id * num_channels + channel_id];
            if (channel_id > 0)
                num_tokens_to_send -= rdma_channel_prefix_matrix[lane_id * num_channels + channel_id - 1];
        }

        // Iterate all RDMA ranks
        int last_issued_tail = 0;
        auto start_time = clock64();
        while (__any_sync(0xffffffff, num_tokens_to_send > 0)) {
            // Timeout check
            if (clock64() - start_time > timeout_cycles and lane_id < kNumRDMARanks) {
                printf("DeepEP RDMA sender coordinator timeout, channel: %d, IB: %d, nvl %d, dst IB: %d, tail %d, remaining %d\n",
                       channel_id, rdma_rank, nvl_rank, lane_id, last_issued_tail, num_tokens_to_send);
                trap();
            }
            for (int i = 0, synced_num_tokens_to_send; i < kNumRDMARanks; ++ i) {
                // To mitigate incast congestion, shuffle the starting index of target rank for different ranks and channels
                int dst_rdma_rank = (i + channel_id + rdma_rank) % kNumRDMARanks;
                synced_num_tokens_to_send = __shfl_sync(0xffffffff, num_tokens_to_send, dst_rdma_rank);
                if (synced_num_tokens_to_send == 0)
                    continue;

                // Read progress
                auto synced_last_issued_tail = __shfl_sync(0xffffffff, last_issued_tail, dst_rdma_rank);
                auto processed_tail = ld_acquire_cta(const_cast<const int*>(rdma_send_channel_tail + dst_rdma_rank));
                auto num_tokens_processed = processed_tail - synced_last_issued_tail;
                if (num_tokens_processed != synced_num_tokens_to_send and num_tokens_processed < num_max_rdma_chunked_send_tokens)
                    continue;

                // Issue RDMA send
                auto num_tokens_to_issue = min(num_tokens_processed, num_max_rdma_chunked_send_tokens);
                EP_DEVICE_ASSERT(num_tokens_to_issue >= 0 and num_tokens_to_issue <= synced_num_tokens_to_send);
                if (dst_rdma_rank != rdma_rank) {
                    auto dst_slot_idx = synced_last_issued_tail % num_max_rdma_chunked_recv_tokens;
                    EP_DEVICE_ASSERT(dst_slot_idx + num_tokens_to_issue <= num_max_rdma_chunked_recv_tokens);
                    const size_t num_bytes_per_msg = num_bytes_per_rdma_token * num_tokens_to_issue;
                    const auto dst_ptr = rdma_channel_data.recv_buffer(rdma_rank) + dst_slot_idx * num_bytes_per_rdma_token;
                    const auto src_ptr = rdma_channel_data.send_buffer(dst_rdma_rank) + dst_slot_idx * num_bytes_per_rdma_token;
                    comm.put_data_warp(dst_ptr, src_ptr, num_bytes_per_msg, dst_rdma_rank, lane_id, 0);
                    if constexpr (Backend::kind == BackendKind::Sailshmem)
                        comm.fence();
                } else {
                    // Lighter fence for local RDMA rank
                    memory_fence();
                }

                // Update tails
                __syncwarp();
                if (lane_id == dst_rdma_rank) {
                    last_issued_tail += num_tokens_to_issue;
                    num_tokens_to_send -= num_tokens_to_issue;
                    comm.rdma_channel_tail_notify(rdma_channel_tail.buffer(rdma_rank),
                                                  last_issued_tail,
                                                  static_cast<int64_t>(num_tokens_to_issue), dst_rdma_rank);
                }
                __syncwarp();
            }
        }
    } else if (warp_role == WarpRole::kRDMAAndNVLForwarder) {
        // RDMA consumers and NVL producers
        const auto dst_nvl_rank = target_rank;
        const auto dst_rank = rdma_rank * kNumRanksPerNode + dst_nvl_rank;
        const auto dst_rank_expert_begin = dst_rank * (num_experts / num_ranks);
        const auto dst_rank_expert_end = dst_rank_expert_begin + (num_experts / num_ranks);

        // Wait counters to arrive
        int num_tokens_to_recv_from_rdma = 0, src_rdma_channel_prefix = 0;
        EP_DEVICE_ASSERT(kNumRDMARanks <= 32);
        auto start_time = clock64();
        if (lane_id < kNumRDMARanks) {
            while (true) {
                auto meta_0 = ld_volatile_global(rdma_channel_meta.recv_buffer(lane_id) + dst_nvl_rank);
                auto meta_1 = ld_volatile_global(rdma_channel_meta.recv_buffer(lane_id) + kNumRanksPerNode + dst_nvl_rank);
                auto meta_2 = ld_volatile_global(rdma_channel_meta.recv_buffer(lane_id) + kNumRanksPerNode * 2);
                auto meta_3 = ld_volatile_global(rdma_channel_meta.recv_buffer(lane_id) + kNumRanksPerNode * 2 + 1);
                if (meta_0 < 0 and meta_1 < 0 and meta_2 < 0 and meta_3 < 0) {
                    // Notify NVL ranks
                    int start_sum = -meta_0 - 1, end_sum = -meta_1 - 1;
                    EP_DEVICE_ASSERT(start_sum >= 0 and end_sum >= 0 and end_sum >= start_sum);
                    st_relaxed_sys_global(nvl_channel_prefix_start.buffer() + lane_id, -start_sum - 1);
                    st_relaxed_sys_global(nvl_channel_prefix_end.buffer() + lane_id, -end_sum - 1);

                    // Save RDMA channel received token count
                    src_rdma_channel_prefix = -meta_2 - 1;
                    auto src_rdma_channel_prefix_1 = -meta_3 - 1;
                    num_tokens_to_recv_from_rdma = src_rdma_channel_prefix_1 - src_rdma_channel_prefix;
                    if (not kCachedMode)
                        recv_rdma_channel_prefix_matrix[lane_id * num_channels + channel_id] = src_rdma_channel_prefix_1;
                    src_rdma_channel_prefix += lane_id == 0 ? 0 : recv_rdma_rank_prefix_sum[lane_id - 1];
                    EP_DEVICE_ASSERT(num_tokens_to_recv_from_rdma >= 0);
                    break;
                }

                // Timeout check
                if (clock64() - start_time > timeout_cycles) {
                    printf("DeepEP dispatch forwarder timeout (RDMA meta), channel: %d, RDMA: %d, nvl: %d, src RDMA lane: %d, dst NVL: %d, meta: %d, %d, %d, %d\n",
                           channel_id, rdma_rank, nvl_rank, lane_id, dst_nvl_rank, meta_0, meta_1, meta_2, meta_3);
                    trap();
                }
            }
        }
        __syncwarp();

        if constexpr (kUseCooperativeForwarder) {
            // One forwarding warp per local rank. Warp zero selects the source
            // and returns credits after the batch drains.
            auto rendezvous = []() {
                asm volatile("ppu.bar.sync 1, %0;" :: "r"(kNumRanksPerNode * WARP_SIZE) : "memory");
            };
            static_assert(kNumRanksPerNode > 0 && kNumRanksPerNode <= WARP_SIZE);
            constexpr unsigned full = 0xffffffffu;
            constexpr unsigned kLocalRankMask = full >> (WARP_SIZE - kNumRanksPerNode);
            __shared__ int batch_src, batch_start, batch_size;
            __shared__ int route[WARP_SIZE];  // One destination mask per token.

            __shared__ int base_slot[kNumRanksPerNode];
            __shared__ unsigned dst_hits[kNumRanksPerNode];
            __shared__ int4* x_base[kNumRanksPerNode];
            __shared__ float* scales_base[kNumRanksPerNode];
            if (lane_id == 0) {
                x_base[dst_nvl_rank] = nvl_channel_x.buffer();
                scales_base[dst_nvl_rank] = nvl_channel_x_scales.buffer();
            }
            const int src_cap = num_max_rdma_chunked_recv_tokens;
            const int dst_cap = num_max_nvl_chunked_recv_tokens;
            const int limit = min(WARP_SIZE, num_max_nvl_chunked_send_tokens);
            int peer = rdma_rank, head = 0, tail = 0, returned = 0;
            int dst_head = 0, dst_tail = 0;
            while (true) {
                if (warp_id == 0) {
                    int n = 0, first = 0;
                    if (__any_sync(full, num_tokens_to_recv_from_rdma > 0)) {
                        start_time = clock64();
                        do {
                            peer = (peer + 1) % kNumRDMARanks;
                            if (lane_id == peer && num_tokens_to_recv_from_rdma > 0 && head == tail)
                                tail = comm.load_rdma_channel_tail(rdma_channel_tail.buffer(peer), tail);
                            n = min(limit, __shfl_sync(full, tail - head, peer));
                            if (clock64() - start_time > timeout_cycles) {
                                if (lane_id < kNumRDMARanks)
                                    report_dispatch_rdma_timeout(channel_id, rdma_rank, nvl_rank, peer, lane_id,
                                                                 head, tail, num_tokens_to_recv_from_rdma, returned);
                                trap();
                            }
                        } while (!n);
                        first = __shfl_sync(full, head, peer) % src_cap;
                        if (lane_id < n) {
                            int slot = first + lane_id;
                            if (slot >= src_cap)
                                slot -= src_cap;
                            auto row = rdma_channel_data.recv_buffer(peer) + static_cast<int64_t>(slot) * num_bytes_per_rdma_token;
                            route[lane_id] = ld_nc_global(reinterpret_cast<SourceMeta*>(row + hidden_bytes)).is_token_in_nvl_rank_bits;
                        }
                    }
                    if (lane_id == 0) {
                        batch_src = peer;
                        batch_start = first;
                        batch_size = n;
                    }
                }
                rendezvous();
                const int n = batch_size;
                if (!n)
                    break;
                const int src = batch_src;
                // Reserve in RDMA order, independently for each NVL ring.
                const int bits = lane_id < n ? route[lane_id] : 0;
                const bool hit = (bits >> dst_nvl_rank) & 1;
                const unsigned hits = __ballot_sync(full, hit);
                const int count = __popc(hits);
                const int first = dst_tail % dst_cap;
                if (lane_id == 0) {
                    start_time = clock64();
                    while (dst_tail - dst_head + count > dst_cap) {
                        dst_head = ld_volatile_global(nvl_channel_head.buffer());
                        if (clock64() - start_time > timeout_cycles) {
                            report_dispatch_nvl_timeout(channel_id, rdma_rank, nvl_rank, src, dst_nvl_rank,
                                                        dst_head, dst_tail, count, dst_cap);
                            trap();
                        }
                    }
                    base_slot[dst_nvl_rank] = first;
                    dst_hits[dst_nvl_rank] = hits;
                }
                __syncwarp();
                if (hit) {
                    int slot = first + __popc(hits & ((1u << lane_id) - 1));
                    if (slot >= dst_cap)
                        slot -= dst_cap;
                    SourceMeta meta;
                    meta.src_rdma_rank = src;
                    meta.is_token_in_nvl_rank_bits = bits;
                    st_na_global(nvl_channel_src_meta.buffer() + slot, meta);
                }
                rendezvous();
                // Lane d holds the pointers for local rank d. Broadcast each
                // selected pointer to the warp and reuse the loaded data.
                for (int i = warp_id; i < n; i += kNumRanksPerNode) {
                    int slot = batch_start + i;
                    if (slot >= src_cap)
                        slot -= src_cap;
                    auto row = rdma_channel_data.recv_buffer(src) + static_cast<int64_t>(slot) * num_bytes_per_rdma_token;
                    const unsigned targets = static_cast<unsigned>(route[i]) & kLocalRankMask;
                    const int d = static_cast<unsigned>(lane_id) % kNumRanksPerNode;
                    int dst = base_slot[d] + __popc(dst_hits[d] & ((1u << i) - 1));
                    if (dst >= dst_cap)
                        dst -= dst_cap;
                    auto x_ptr = x_base[d] + static_cast<int64_t>(dst) * hidden_int4;
                    auto scale_ptr = reinterpret_cast<kScaleType*>(scales_base[d] + dst * num_scales);
                    auto broadcast = [&](uintptr_t p, int to) {
                        unsigned lo = __shfl_sync(full, static_cast<unsigned>(p), to);
                        unsigned hi = __shfl_sync(full, static_cast<unsigned>(p >> 32), to);
                        return static_cast<uintptr_t>(lo) | (static_cast<uintptr_t>(hi) << 32);
                    };
                    const int4* payload = reinterpret_cast<const int4*>(row);
                    int j = 0;
                    auto broadcast_tile = [&](auto unroll) {
                        constexpr int U = decltype(unroll)::value;
                        for (; j + 32 * U <= hidden_int4; j += 32 * U) {
                            uint4 data[U];
                            #pragma unroll
                            for (int u = 0; u < U; ++u)
                                BulkFetch128CG(data[u], payload + j + u * 32);
                            for (unsigned m = targets; m; m &= m - 1) {
                                int to = __ffs(m) - 1;
                                auto out = reinterpret_cast<int4*>(broadcast(reinterpret_cast<uintptr_t>(x_ptr), to));
                                #pragma unroll
                                for (int u = 0; u < U; ++u) {
                                    if (to == nvl_rank)
                                        LocalStore128CG(out + j + u * 32, data[u]);
                                    else
                                        RemoteStore128CG(out + j + u * 32, data[u]);
                                }
                            }
                        }
                    };
                    broadcast_tile(std::integral_constant<int, 4>{});
                    broadcast_tile(std::integral_constant<int, 1>{});
                    if (j < hidden_int4) {
                        int4 v;
                        if (j + lane_id < hidden_int4)
                            v = __ldcg(payload + j + lane_id);
                        for (unsigned m = targets; m; m &= m - 1) {
                            auto out = reinterpret_cast<int4*>(broadcast(reinterpret_cast<uintptr_t>(x_ptr), __ffs(m) - 1));
                            if (j + lane_id < hidden_int4)
                                st_cg_global<int4>(out + j + lane_id, v);
                        }
                    }
                    auto scales = reinterpret_cast<const kScaleType*>(row + hidden_bytes + sizeof(SourceMeta));
                    for (int k = 0; k < num_scales; k += 32) {
                        kScaleType v{};
                        if (k + lane_id < num_scales)
                            v = ld_nc_global(scales + k + lane_id);
                        for (unsigned m = targets; m; m &= m - 1) {
                            auto out = reinterpret_cast<kScaleType*>(broadcast(reinterpret_cast<uintptr_t>(scale_ptr), __ffs(m) - 1));
                            if (k + lane_id < num_scales)
                                st_na_global(out + k + lane_id, v);
                        }
                    }
                }
                // No destination may expose a partially written batch, and
                // the producer must not reuse a row while a worker reads it.
                memory_fence();
                rendezvous();
                dst_tail += count;
                if (lane_id == 0 && count)
                    st_release_sys_global(nvl_channel_tail.buffer(), dst_tail);
                if (warp_id == 0 && lane_id == peer) {
                    head += n;
                    num_tokens_to_recv_from_rdma -= n;
                    if (head - returned >= num_max_rdma_chunked_send_tokens) {
                        comm.rdma_channel_head_notify(rdma_channel_head.buffer(rdma_rank),
                                                      head, static_cast<int64_t>(head - returned), peer, false);
                        returned = head;
                    }
                }
            }
            return;
        }

        // Shift cached head
        send_nvl_head += src_rdma_channel_prefix * kNumRanksPerNode + dst_nvl_rank;

        // Wait shared memory to be cleaned
        sync_forwarder_smem();

        // Forward tokens from RDMA buffer
        // NOTES: always start from the local rank
        int src_rdma_rank = sm_id % kNumRDMARanks;
        int cached_rdma_channel_head = 0, cached_rdma_channel_tail = 0;
        int cached_nvl_channel_head = 0, cached_nvl_channel_tail = 0, rdma_nvl_token_idx = 0;
        while (__any_sync(0xffffffff, num_tokens_to_recv_from_rdma > 0)) {
            // Check destination queue emptiness, or wait a buffer to be released
            start_time = clock64();
            while (lane_id == 0) {
                int num_used_slots = cached_nvl_channel_tail - cached_nvl_channel_head;
                if (num_max_nvl_chunked_recv_tokens - num_used_slots >= num_max_nvl_chunked_send_tokens)
                    break;
                cached_nvl_channel_head = ld_volatile_global(nvl_channel_head.buffer());

                // Timeout check
                if (clock64() - start_time > timeout_cycles) {
                    printf("DeepEP dispatch forwarder timeout (NVL check), channel: %d, RDMA: %d, nvl: %d, dst NVL: %d, head: %d, tail: %d\n",
                           channel_id, rdma_rank, nvl_rank, dst_nvl_rank, ld_volatile_global(nvl_channel_head.buffer()), cached_nvl_channel_tail);
                    trap();
                }
            }
            __syncwarp();

            // Find next source RDMA rank (round-robin)
            start_time = clock64();
            while (true) {
                src_rdma_rank = (src_rdma_rank + 1) % kNumRDMARanks;
                if (__shfl_sync(0xffffffff, num_tokens_to_recv_from_rdma, src_rdma_rank) > 0) {
                    if (lane_id == src_rdma_rank and cached_rdma_channel_head == cached_rdma_channel_tail)
                        cached_rdma_channel_tail = comm.load_rdma_channel_tail(
                                rdma_channel_tail.buffer(src_rdma_rank), cached_rdma_channel_tail);
                    if (__shfl_sync(0xffffffff, cached_rdma_channel_tail > cached_rdma_channel_head, src_rdma_rank))
                        break;
                }

                // Timeout check
                if (clock64() - start_time > timeout_cycles and lane_id < kNumRDMARanks) {
                    printf("DeepEP dispatch forwarder timeout (RDMA check), channel: %d, RDMA: %d, nvl: %d, dst NVL: %d, src RDMA lane: %d, head: %d, tail: %d, expected: %d, cached tail: %d\n",
                           channel_id, rdma_rank, nvl_rank, dst_nvl_rank, lane_id, cached_rdma_channel_head,
                           comm.load_rdma_channel_tail(rdma_channel_tail.buffer(lane_id)),
                           num_tokens_to_recv_from_rdma, cached_rdma_channel_tail);
                    trap();
                }
            }
            auto src_rdma_head = __shfl_sync(0xffffffff, cached_rdma_channel_head, src_rdma_rank);
            auto src_rdma_tail = __shfl_sync(0xffffffff, cached_rdma_channel_tail, src_rdma_rank);

            // The source ring interleaves payload, source metadata, scales and optional
            // routing data. Only the selected destination slots are contiguous.
            auto copy_row = [&](void* shifted, int dst_slot_idx) {
#ifndef BYPASS_ICN
                __syncwarp();
                RemoteBulkCopy<int4, 4>(reinterpret_cast<int4*>(shifted), nvl_channel_x.buffer() + dst_slot_idx * hidden_int4, hidden_int4, lane_id, target_rank != nvl_rank);
#endif

                shifted = static_cast<int8_t*>(shifted) + hidden_bytes + sizeof(SourceMeta);

                // NVL reserves float-sized slots even for packed scales. Copy pairs
                // when both addresses are aligned, otherwise keep the native type.
                auto scale_dst = nvl_channel_x_scales.buffer() + dst_slot_idx * num_scales;
                if (kCachedMode && std::is_same_v<kScaleType, float> && num_scales % 2 == 0 &&
                    ((reinterpret_cast<uintptr_t>(shifted) | reinterpret_cast<uintptr_t>(scale_dst)) & 7) == 0) {
                    for (int j = lane_id; j < num_scales / 2; j += 32)
                        st_na_global(reinterpret_cast<int64_t*>(scale_dst) + j,
                                     ld_nc_global(reinterpret_cast<const int64_t*>(shifted) + j));
                } else {
                    UNROLLED_WARP_COPY(1, lane_id, num_scales, reinterpret_cast<kScaleType*>(scale_dst),
                                       reinterpret_cast<kScaleType*>(shifted), ld_nc_global, st_na_global);
                }
                shifted = static_cast<float*>(shifted) + num_scales;

                // Copy `topk_idx` and `topk_weights`
                // NOTES: do not use `shifted` after this `if`, because only several lanes are shifted
                if (lane_id < num_topk) {
                    // Read
                    auto idx_value = ld_nc_global(static_cast<int*>(shifted) + lane_id);
                    shifted = static_cast<int*>(shifted) + num_topk;
                    auto weight_value = ld_nc_global(static_cast<float*>(shifted) + lane_id);

                    // Transform and write
                    idx_value = (idx_value >= dst_rank_expert_begin and idx_value < dst_rank_expert_end) ? idx_value - dst_rank_expert_begin : -1;
                    st_na_global(nvl_channel_topk_idx.buffer() + dst_slot_idx * num_topk + lane_id, idx_value);
                    weight_value = idx_value >= 0 ? weight_value : 0.0f;
                    st_na_global(nvl_channel_topk_weights.buffer() + dst_slot_idx * num_topk + lane_id, weight_value);
                }
            };

            if constexpr (kCachedMode) {
                auto records = rdma_channel_data.recv_buffer(src_rdma_rank);
                const int src_capacity = num_max_rdma_chunked_recv_tokens;
                const int dst_capacity = num_max_nvl_chunked_recv_tokens;
                int first_src = src_rdma_head % src_capacity;
                int first_dst = cached_nvl_channel_tail % dst_capacity;
                int cursor = src_rdma_head, room = num_max_nvl_chunked_send_tokens;
                while (cursor < src_rdma_tail && room > 0) {
                    // One lane per record. One subtraction suffices even for a short ring.
                    const int scan = min(min(32, src_capacity), src_rdma_tail - cursor);
                    auto record = [&](int offset) {
                        int slot = first_src + offset;
                        if (slot >= src_capacity)
                            slot -= src_capacity;
                        return records + static_cast<int64_t>(slot) * num_bytes_per_rdma_token;
                    };
                    SourceMeta meta;
                    bool hit = false;
                    if (lane_id < scan) {
                        meta = ld_nc_global(reinterpret_cast<const SourceMeta*>(record(lane_id) + hidden_bytes));
                        hit = meta.is_token_in_nvl_rank(dst_nvl_rank);
                    }
                    const unsigned hits = __ballot_sync(0xffffffff, hit);
                    const int pos = __popc(hits & ((1u << lane_id) - 1));
                    const bool accept = hit && pos < room;
                    unsigned mask = __ballot_sync(0xffffffff, accept);
                    const int count = __popc(mask);
                    // When the chunk fills, leave later records for the next chunk.
                    const int consumed = count == room ? 32 - __clz(mask) : scan;
                    if (accept) {
                        int slot = first_dst + pos;
                        if (slot >= dst_capacity)
                            slot -= dst_capacity;
                        st_na_global(nvl_channel_src_meta.buffer() + slot, meta);
                    }
                    while (mask) {
                        copy_row(record(__ffs(mask) - 1), first_dst);
                        mask &= mask - 1;
                        if (++first_dst == dst_capacity)
                            first_dst = 0;
                    }
                    first_src += consumed;
                    if (first_src >= src_capacity)
                        first_src -= src_capacity;
                    cursor += consumed;
                    cached_nvl_channel_tail += count;
                    room -= count;
                }
                if (lane_id == src_rdma_rank)
                    num_tokens_to_recv_from_rdma -= cursor - src_rdma_head;
                src_rdma_tail = cursor;
                __syncwarp();
            } else {
                // Handle creation also records a head for every source record, including misses.
                for (int i = src_rdma_head, sent = 0; i < src_rdma_tail; ++i) {
                    auto shifted = rdma_channel_data.recv_buffer(src_rdma_rank) +
                                   static_cast<int64_t>(i % num_max_rdma_chunked_recv_tokens) * num_bytes_per_rdma_token;
                    auto meta = ld_nc_global(reinterpret_cast<SourceMeta*>(shifted + hidden_bytes));
                    const bool hit = meta.is_token_in_nvl_rank(dst_nvl_rank);
                    if (lane_id == src_rdma_rank) {
                        --num_tokens_to_recv_from_rdma;
                        send_nvl_head[i * kNumRanksPerNode] = hit ? rdma_nvl_token_idx++ : -1;
                    }
                    if (!hit)
                        continue;
                    const int slot = cached_nvl_channel_tail++ % num_max_nvl_chunked_recv_tokens;
                    copy_row(shifted, slot);
                    if (lane_id == 0)
                        st_na_global(nvl_channel_src_meta.buffer() + slot, meta);
                    if (++sent == num_max_nvl_chunked_send_tokens)
                        src_rdma_tail = i + 1;
                }
            }

            // Sync head index
            if (lane_id == src_rdma_rank)
                forward_channel_head[dst_nvl_rank][src_rdma_rank] = (cached_rdma_channel_head = src_rdma_tail);

            // Move tail index
            __syncwarp();
            if (lane_id == 0)
                st_release_sys_global(nvl_channel_tail.buffer(), cached_nvl_channel_tail);
        }

        // Retired
        __syncwarp();
        if (lane_id == 0)
            forward_channel_retired[dst_nvl_rank] = true;
    } else if (warp_role == WarpRole::kForwarderCoordinator) {
        if constexpr (kUseCooperativeForwarder)
            return;  // Warp zero returns credits after all workers have drained.
        // Extra warps for forwarder coordinator should exit directly
        if (target_rank > 0)
            return;

        // Forward warp coordinator
        EP_STATIC_ASSERT(kNumRDMARanks <= 32, "Invalid number of RDMA peers");

        // Clean shared memory
        EP_DEVICE_ASSERT(kNumRanksPerNode <= 32);
        #pragma unroll
        for (int i = lane_id; i < kNumRDMARanks * kNumRanksPerNode; i += 32)
            forward_channel_head[i % kNumRanksPerNode][i / kNumRanksPerNode] = 0;
        if (lane_id < kNumRanksPerNode)
            forward_channel_retired[lane_id] = false;
        sync_forwarder_smem();

        int last_head = 0, target_rdma = lane_id < kNumRDMARanks ? lane_id : 0;
        while (true) {
            // Find minimum head
            int min_head = std::numeric_limits<int>::max();
            #pragma unroll
            for (int i = 0; i < kNumRanksPerNode; ++ i) if (not forward_channel_retired[i])
                min_head = min(min_head, forward_channel_head[i][target_rdma]);
            if (__all_sync(0xffffffff, min_head == std::numeric_limits<int>::max()))
                break;

            // Return credits without waiting for signal completion. Consumers have
            // already released these slots; payload-to-tail ordering is separate.
            if (min_head != std::numeric_limits<int>::max() and min_head >= last_head + num_max_rdma_chunked_send_tokens and lane_id < kNumRDMARanks) {
                comm.rdma_channel_head_notify(rdma_channel_head.buffer(rdma_rank),
                                              min_head,
                                              static_cast<int64_t>(min_head - last_head), lane_id, false);
                last_head = min_head;
            }

            // Nanosleep and let other warps work
            __nanosleep(NUM_WAIT_NANOSECONDS);
        }
    } else {
        // NVL consumers
        // Retrieve rank offset from barrier results (each lane's register stores an RDMA rank)
        int src_nvl_rank = target_rank, total_offset = 0;
        EP_STATIC_ASSERT(kNumRDMARanks <= 32, "Invalid number of RDMA peers");
        if (lane_id < kNumRDMARanks and lane_id * kNumRanksPerNode + src_nvl_rank > 0)
            total_offset = recv_gbl_rank_prefix_sum[lane_id * kNumRanksPerNode + src_nvl_rank - 1];

        // Receive channel offsets
        int start_offset = 0, end_offset = 0, num_tokens_to_recv;
        auto start_time = clock64();
        while (lane_id < kNumRDMARanks) {
            start_offset = ld_volatile_global(nvl_channel_prefix_start.buffer() + lane_id);
            end_offset = ld_volatile_global(nvl_channel_prefix_end.buffer() + lane_id);
            if (start_offset < 0 and end_offset < 0) {
                start_offset = -start_offset - 1, end_offset = -end_offset - 1;
                total_offset += start_offset;
                break;
            }

            // Timeout check
            if (clock64() - start_time > timeout_cycles) {
                printf("DeepEP dispatch NVL receiver timeout, channel: %d, RDMA: %d, nvl: %d, src RDMA: %d, src nvl: %d, start: %d, end: %d\n",
                       channel_id, rdma_rank, nvl_rank, lane_id, src_nvl_rank, start_offset, end_offset);
                trap();
            }
        }
        num_tokens_to_recv = warp_reduce_sum(end_offset - start_offset);

        // Save for combine usage
        if (lane_id < kNumRDMARanks and not kCachedMode)
            recv_gbl_channel_prefix_matrix[(lane_id * kNumRanksPerNode + src_nvl_rank) * num_channels + channel_id] = total_offset;
        __syncwarp();

        int cached_channel_head_idx = 0, cached_channel_tail_idx = 0;
        while (num_tokens_to_recv > 0) {
            // Check channel status by lane 0
            start_time = clock64();
            while (lane_id == 0) {
                // Ready to copy
                if (cached_channel_head_idx != cached_channel_tail_idx)
                    break;
                cached_channel_tail_idx = ld_acquire_sys_global(nvl_channel_tail.buffer());

                // Timeout check
                if (clock64() - start_time > timeout_cycles) {
                    printf("DeepEP dispatch NVL receiver timeout, channel: %d, RDMA: %d, nvl: %d, src NVL: %d, head: %d, tail: %d\n",
                           channel_id, rdma_rank, nvl_rank, src_nvl_rank, cached_channel_head_idx, cached_channel_tail_idx);
                    trap();
                }
            }

            // Sync queue tail
            cached_channel_tail_idx = __shfl_sync(0xffffffff, cached_channel_tail_idx, 0);

            // Copy data
            int num_recv_tokens = cached_channel_tail_idx - cached_channel_head_idx;
            for (int chunk_idx = 0; chunk_idx < num_recv_tokens; ++ chunk_idx, -- num_tokens_to_recv) {
                int token_idx_in_buffer = (cached_channel_head_idx ++) % num_max_nvl_chunked_recv_tokens;
                auto meta = ld_nc_global(nvl_channel_src_meta.buffer() + token_idx_in_buffer);
                int64_t recv_token_idx = __shfl_sync(0xffffffff, total_offset, meta.src_rdma_rank);
                (lane_id == meta.src_rdma_rank) ? (total_offset += 1) : 0;

                // Copy data
                UNROLLED_WARP_COPY(5, lane_id, hidden_int4,
                                   recv_x + recv_token_idx * hidden_int4,
                                   nvl_channel_x.buffer() + token_idx_in_buffer * hidden_int4,
                                   ld_nc_global, st_na_global);

                // Copy source meta
                if (lane_id == 0 and not kCachedMode)
                    st_na_global(recv_src_meta + recv_token_idx, meta);

                // Copy scales
                auto pack_recv_x_scales = reinterpret_cast<kScaleType*> (recv_x_scales);
                const kScaleType* src = reinterpret_cast<kScaleType*>(nvl_channel_x_scales.buffer() + token_idx_in_buffer * num_scales);
                for (int i = lane_id; i < num_scales; i += 32) {
                    kScaleType* dst = pack_recv_x_scales + recv_token_idx * recv_scale_token_stride + i * recv_scale_hidden_stride;
                    st_na_global(dst, ld_nc_global(src + i));
                }

                // Copy `topk_idx` and `topk_weights`
                if (lane_id < num_topk) {
                    auto recv_idx = recv_token_idx * num_topk + lane_id;
                    auto buffer_idx = token_idx_in_buffer * num_topk + lane_id;
                    st_na_global(recv_topk_idx + recv_idx, static_cast<int64_t>(ld_nc_global(nvl_channel_topk_idx.buffer() + buffer_idx)));
                    st_na_global(recv_topk_weights + recv_idx, ld_nc_global(nvl_channel_topk_weights.buffer() + buffer_idx));
                }
            }

            // Move queue
            __syncwarp();
            if (lane_id == 0)
                st_relaxed_sys_global(nvl_channel_head.buffer(), cached_channel_head_idx);
        }
    }

    // Clean unused `recv_topk_idx` as -1
    if (num_worst_tokens > 0) {
        if (is_forwarder)
            return;
        // get the actual number of num_recv_tokens on the current rank
        int num_recv_tokens = recv_gbl_rank_prefix_sum[num_ranks - 1];
        // some ForwarderCoordinator threads exit early, so we only use non-forwarder in clean-up
        // channel_id * num_threads is the offset of the current non-forwarder sms
        const auto clean_start = num_recv_tokens * num_topk + channel_id * num_threads;
        const auto clean_end = num_worst_tokens * num_topk;
        const auto clean_stride = num_channels * num_threads;
#pragma unroll
        for (int i = clean_start + thread_id; i < clean_end; i += clean_stride)
            recv_topk_idx[i] = -1;
    }
}

} // namespace internode
} // namespace legacy
} // namespace deep_ep
