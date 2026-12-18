#pragma once

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/common/ptx.cuh>

namespace deep_ep::layout {

__forceinline__ __device__ __host__ constexpr bool combine_has_topk_weights(
    bool expanded, bool allow_multiple, bool has_weights) {
    return has_weights and (not expanded or allow_multiple);
}

struct TokenLayout {
    int num_hidden_bytes, num_sf_bytes;
    // NOTES: the top-k index is always 32-bit
    bool with_metadata, with_bulk_padding;
    int num_topk, num_topk_idx, num_metadata_bytes;
    void* base;

    __forceinline__ __device__ __host__
    static constexpr int get_num_metadata_bytes(int num_topk, bool with_topk_idx, bool with_metadata) {
        EP_UNIFIED_ASSERT(num_topk >= 0);
        const int64_t bytes = (with_topk_idx ? static_cast<int64_t>(num_topk) * sizeof(int) : 0) +
                              static_cast<int64_t>(num_topk) * sizeof(float) +
                              (with_metadata ? (1ll + num_topk) * sizeof(int) : 0);
        EP_UNIFIED_ASSERT(bytes <= std::numeric_limits<int>::max());
        return static_cast<int>(bytes);
    }

    __forceinline__ __device__ __host__
    constexpr TokenLayout(const int& num_hidden_bytes, const int& num_sf_bytes,
                const int& num_topk, const bool& with_metadata, void* base = nullptr,
                const bool& with_topk_idx = true, const bool& with_bulk_padding = true) :
        num_hidden_bytes(num_hidden_bytes),
        num_sf_bytes(num_sf_bytes),
        // Metadata includes: top-k indices, weight and source rank/token index
        with_metadata(with_metadata), with_bulk_padding(with_bulk_padding),
        num_topk(num_topk), num_topk_idx(with_topk_idx ? num_topk : 0),
        num_metadata_bytes(get_num_metadata_bytes(num_topk, with_topk_idx, with_metadata)),
        base(base) {
        EP_STATIC_ASSERT(sizeof(int) == sizeof(float), "Invalid size assumption");
        EP_UNIFIED_ASSERT(num_hidden_bytes >= 0 and num_sf_bytes >= 0);
        EP_UNIFIED_ASSERT(num_hidden_bytes % ptx::kNumVectorAlignBytes == 0);
    }

    // Combine keeps routing indices in the dispatch handle, outside the payload.
    // Reserve only hidden data and, when present, the ordinary top-k weights.
    __forceinline__ __device__ __host__
    static constexpr TokenLayout for_combine(const int& num_hidden_bytes, const int& num_topk,
                                   const bool& has_topk_weights) {
        return TokenLayout(num_hidden_bytes, 0, has_topk_weights ? num_topk : 0,
                           false, nullptr, false);
    }

    // Output tensors use a compact stride without communication-slot bulk padding.
    __forceinline__ __device__ __host__
    static constexpr TokenLayout for_tensor(const int& num_hidden_bytes) {
        return TokenLayout(num_hidden_bytes, 0, 0, false, nullptr, false, false);
    }

    // Keep scales and metadata offsets fixed; pad their combined dispatch tail.
    __forceinline__ __device__ __host__ constexpr int get_dispatch_tail_padding() const {
        const auto tail_bytes = math::checked_add(math::checked_align(num_sf_bytes, ptx::kNumVectorAlignBytes),
                                                  math::checked_align(num_metadata_bytes, ptx::kNumVectorAlignBytes));
        return with_metadata ? static_cast<int>(math::checked_align(tail_bytes, 128) - tail_bytes) : 0;
    }

    template <bool kWithMBarrier, typename dtype_t = int>
    __forceinline__ __device__ __host__ constexpr dtype_t get_num_bytes() const {
        auto data_bytes = math::checked_add(
            math::checked_add(math::checked_align(num_hidden_bytes, ptx::kNumVectorAlignBytes),
                              math::checked_align(num_sf_bytes, ptx::kNumVectorAlignBytes)),
            math::checked_add(math::checked_align(num_metadata_bytes, ptx::kNumVectorAlignBytes),
                              get_dispatch_tail_padding()));
        if (with_bulk_padding)
            data_bytes = math::checked_align(data_bytes, kNumRDMAAlignmentBytes);
        const auto bytes = math::checked_add(data_bytes,
            math::checked_align(kWithMBarrier ? sizeof(ptx::mbarrier) : 0, ptx::kNumVectorAlignBytes));
        EP_UNIFIED_ASSERT(bytes <= std::numeric_limits<dtype_t>::max());
        return static_cast<dtype_t>(bytes);
    }

    __forceinline__ __device__ __host__ void* get_base_ptr() const {
        return base;
    }

    __forceinline__ __device__ __host__ void set_base_ptr(void* ptr) {
        base = ptr;
    }

    __forceinline__ __device__ __host__ void* get_hidden_ptr() const {
        return get_base_ptr();
    }

    __forceinline__ __device__ __host__ sf_pack_t* get_sf_ptr() const {
        return math::advance_ptr<sf_pack_t>(base, math::checked_align(num_hidden_bytes, ptx::kNumVectorAlignBytes));
    }

    __forceinline__ __device__ __host__ int* get_metadata_ptr() const {
        return math::advance_ptr<int>(get_sf_ptr(), math::checked_align(num_sf_bytes, ptx::kNumVectorAlignBytes));
    }

    __forceinline__ __device__ __host__ int* get_topk_idx_ptr() const {
        return get_metadata_ptr();
    }

    __forceinline__ __device__ __host__ float* get_topk_weights_ptr() const {
        return math::advance_ptr<float>(get_metadata_ptr(), num_topk_idx * sizeof(int));
    }

    __forceinline__ __device__ __host__ int* get_src_token_global_idx_ptr() const {
        return math::advance_ptr<int>(get_topk_weights_ptr(), num_topk * sizeof(float));
    }

    __forceinline__ __device__ __host__ int* get_linked_list_idx_ptr() const {
        return get_src_token_global_idx_ptr() + 1;
    }

    __forceinline__ __device__ ptx::mbarrier* get_mbarrier_ptr() const {
        return math::advance_ptr<ptx::mbarrier>(base, get_num_bytes<false>());
    }
};

template <bool kWithMBarrier>
struct BufferLayout {
    TokenLayout token_layout;
    int num_ranks;
    int64_t num_max_tokens_per_rank;

    void* base;

    __forceinline__ __device__ __host__
    constexpr BufferLayout(const TokenLayout& token_layout,
                 const int& num_ranks,
                 const int64_t& max_num_tokens_per_rank,
                 void* base = nullptr) :
        token_layout(token_layout),
        num_ranks(num_ranks), num_max_tokens_per_rank(max_num_tokens_per_rank),
        base(base) {}

    __forceinline__ __device__ __host__
    constexpr int64_t get_num_bytes_per_token() const {
        auto bytes = token_layout.get_num_bytes<kWithMBarrier, int64_t>();
        if constexpr (!kWithMBarrier) {
            if (token_layout.with_bulk_padding)
                bytes = math::checked_align(bytes, ptx::kNumBulkAlignBytes);
        }
        return bytes;
    }

    __forceinline__ __device__ __host__
    constexpr int64_t get_num_bytes_per_rank() const {
        return math::checked_mul(num_max_tokens_per_rank, get_num_bytes_per_token());
    }

    __forceinline__ __device__ __host__
    constexpr int64_t get_num_bytes() const {
        EP_UNIFIED_ASSERT(num_ranks >= 0);
        return num_ranks == 0 ? 0 : math::checked_mul(get_num_bytes_per_rank(), num_ranks);
    }

    __forceinline__ __device__ __host__
    void* get_buffer_end_ptr() const {
        return math::advance_ptr(base, get_num_bytes());
    }

    __forceinline__ __device__ __host__
    BufferLayout get_rank_buffer(const int& rank_idx) const {
        return BufferLayout(token_layout,
                            1, num_max_tokens_per_rank,
                            static_cast<int8_t*>(base) + get_num_bytes_per_rank() * rank_idx);
    }

    template <int kNumTokensPerChannel>
    __forceinline__ __device__ __host__
    BufferLayout get_channel_buffer(const int& channel_idx) const {
        EP_UNIFIED_ASSERT(num_max_tokens_per_rank % kNumTokensPerChannel == 0);
        return BufferLayout(token_layout,
                            // Do not use `num_max_tokens_per_rank / kNumTokensPerChannel` as the false stride
                            num_ranks, num_max_tokens_per_rank,
                            static_cast<int8_t*>(base) + get_num_bytes_per_token() * kNumTokensPerChannel * channel_idx);
    }

    __forceinline__ __device__ __host__
    TokenLayout get_token_buffer(const int& token_idx, const bool& global = false) const {
        EP_UNIFIED_ASSERT(num_ranks == 1 or global);
        auto token = token_layout;
        token.set_base_ptr(static_cast<int8_t*>(base) + get_num_bytes_per_token() * token_idx);
        return token;
    }
};

__forceinline__ __device__ __host__ constexpr int64_t get_dispatch_buffer_size(
    const TokenLayout& token, int64_t max_tokens, int scaleout, int scaleup, bool is_nvlink, int max_channels) {
    EP_UNIFIED_ASSERT(max_tokens >= 0 and scaleout > 0 and scaleup > 0 and max_channels >= 0);
    const auto ranks = math::checked_mul(scaleout, scaleup);
    EP_UNIFIED_ASSERT(ranks <= kNumMaxRanks);
    if (scaleout == 1) {
        const auto send = BufferLayout<false>(token, is_nvlink ? 0 : 1, max_tokens).get_num_bytes();
        const auto recv = BufferLayout<false>(token, static_cast<int>(ranks), max_tokens).get_num_bytes();
        return math::checked_add(send, recv);
    }
    const auto scaleup_recv = BufferLayout<false>(token, scaleup,
        math::checked_mul(scaleout, max_tokens)).get_num_bytes();
    const auto scaleout_send = BufferLayout<false>(token, 1, max_tokens).get_num_bytes();
    const auto scaleout_recv = BufferLayout<false>(token, scaleout,
        math::checked_add(max_tokens, max_channels)).get_num_bytes();
    return math::checked_add(math::checked_add(scaleup_recv, scaleout_send), scaleout_recv);
}

__forceinline__ __device__ __host__ constexpr int64_t get_combine_buffer_size(
    const TokenLayout& token, int64_t max_tokens, int topk, int scaleout, int scaleup,
    bool is_nvlink, bool allow_multiple, int max_channels) {
    EP_UNIFIED_ASSERT(max_tokens >= 0 and topk >= 0 and scaleout > 0 and scaleup > 0 and max_channels >= 0);
    const auto ranks = math::checked_mul(scaleout, scaleup);
    EP_UNIFIED_ASSERT(ranks <= kNumMaxRanks);
    if (scaleout == 1) {
        const int slots = allow_multiple ? static_cast<int>(ranks < topk ? ranks : topk) : topk;
        const auto send = BufferLayout<false>(token, is_nvlink ? 0 : static_cast<int>(ranks),
            math::checked_mul(max_tokens, allow_multiple ? 1 : topk)).get_num_bytes();
        const auto recv = BufferLayout<false>(token, slots, max_tokens).get_num_bytes();
        return math::checked_add(send, recv);
    }
    const int up_slots = allow_multiple ? (scaleup < topk ? scaleup : topk) : topk;
    const int out_slots = allow_multiple ? (scaleout < topk ? scaleout : topk) : topk;
    const auto scaleup_recv = BufferLayout<false>(token, up_slots,
        math::checked_mul(scaleout, max_tokens)).get_num_bytes();
    const auto scaleout_recv = BufferLayout<false>(token, out_slots, max_tokens).get_num_bytes();
    const auto scaleout_send = BufferLayout<false>(token, allow_multiple ? 1 : topk,
        math::checked_mul(scaleout, math::checked_add(max_tokens, max_channels))).get_num_bytes();
    return math::checked_add(math::checked_add(scaleup_recv, scaleout_send), scaleout_recv);
}

}  // namespace deep_ep::layout
