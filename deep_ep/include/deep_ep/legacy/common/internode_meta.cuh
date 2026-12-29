#pragma once

// Shared metadata helpers for internode kernels.
//
// The host launcher computes clean offsets before launching the JIT kernels.
// Keep these helpers usable by both the host compiler and HGCC. The runtime
// headers provide empty host-side definitions of __host__ and __device__.

#include <utility>

#include <deep_ep/common/exception.cuh>
#include <deep_ep/legacy/common/configs.cuh>

namespace deep_ep::legacy {
namespace internode {

// Local copy of legacy::align to avoid pulling utils.cuh (with __device__
// inline asm) into the host JIT translation unit.
namespace meta_detail {
template <typename dtype_t>
__host__ __device__ __forceinline__ dtype_t align_up(dtype_t a, dtype_t b) {
    return ((a + b - 1) / b) * b;
}
}  // namespace meta_detail

// Source meta describing where an inbound RDMA token originated from.
// The non-default constructor is __device__-only (called from kernel code);
// host TUs only rely on sizeof(SourceMeta).
struct SourceMeta {
    int src_rdma_rank, is_token_in_nvl_rank_bits;

    __forceinline__ SourceMeta() = default;

    // TODO: faster encoding
    __device__ __forceinline__ SourceMeta(int rdma_rank, const bool* is_token_in_nvl_ranks, const int num_local_ranks) {
        src_rdma_rank = rdma_rank;
        is_token_in_nvl_rank_bits = is_token_in_nvl_ranks[0];
        #pragma unroll
        for (int i = 1; i < num_local_ranks; ++ i)
            is_token_in_nvl_rank_bits |= is_token_in_nvl_ranks[i] << i;
    }

    __device__ __forceinline__ bool is_token_in_nvl_rank(int nvl_rank) const {
        return (is_token_in_nvl_rank_bits >> nvl_rank) & 1;
    }
};

EP_STATIC_ASSERT(sizeof(SourceMeta) % sizeof(int) == 0, "Invalid size of `SourceMeta`");

// get_source_meta_bytes() is declared in api.cuh and defined out-of-line in
// internode_jit_host.cpp so buffer.hpp and config.hpp can query sizeof(SourceMeta)
// without including this header.

__host__ __device__ __forceinline__
int get_num_bytes_per_rdma_token(int hidden_int4, int num_scales, int num_topk_idx, int num_topk_weights) {
    return static_cast<int>(meta_detail::align_up(hidden_int4 * sizeof(int4) + sizeof(SourceMeta) + num_scales * sizeof(float) + num_topk_idx * sizeof(int) + num_topk_weights * sizeof(float), sizeof(int4)));
}

__host__ __device__ __forceinline__
std::pair<int, int> get_rdma_clean_meta(int hidden_int4, int num_scales, int num_topk_idx, int num_topk_weights, int num_rdma_ranks, int num_rdma_recv_buffer_tokens, int num_sms, int num_local_ranks) {
    // Return `int32_t` offset and count to clean
    return {
        (get_num_bytes_per_rdma_token(hidden_int4, num_scales, num_topk_idx, num_topk_weights) * num_rdma_recv_buffer_tokens * num_rdma_ranks * 2 * num_sms) / sizeof(int),
        (num_local_ranks * 2 + 4) * num_rdma_ranks * 2 * num_sms
    };
}

__host__ __device__ __forceinline__
std::pair<int, int> get_nvl_clean_meta(int hidden_int4, int num_scales, int num_topk_idx, int num_topk_weights, int num_rdma_ranks, int num_nvl_ranks, int num_nvl_recv_buffer_tokens, int num_sms) {
    // Return `int32_t` offset and to clean
    EP_STATIC_ASSERT(sizeof(SourceMeta) % sizeof(int) == 0, "Invalid size of `SourceMeta`");
    return {
        (num_nvl_recv_buffer_tokens * (hidden_int4 * sizeof(int4) + num_scales * sizeof(float) + num_topk_idx * sizeof(int) + num_topk_weights * sizeof(float) + sizeof(SourceMeta)) * num_nvl_ranks * num_sms) / sizeof(int),
        num_nvl_ranks * (2 * num_rdma_ranks + 2) * num_sms,
    };
}

}  // namespace internode
}  // namespace deep_ep::legacy
