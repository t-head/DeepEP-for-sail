#pragma once

#include <algorithm>
#include <hgml.h>

#include "kernels/legacy/api.cuh"
#include <deep_ep/legacy/common/configs.cuh>
#include "deep_ep/common/exception.cuh"

namespace deep_ep::legacy {

template <typename dtype_t>
dtype_t ceil_div(dtype_t a, dtype_t b) {
    return (a + b - 1) / b;
}

template <typename dtype_t>
dtype_t align(dtype_t a, dtype_t b) {
    return ceil_div<dtype_t>(a, b) * b;
}

static bool hgml_initialized = false;

inline uint get_hgml_device_count() {
    uint hgml_device_count = 0;
    if (!hgml_initialized) {
        HGML_CHECK(hgmlInit());
        hgml_initialized = true;
    }
    HGML_CHECK(hgmlDeviceGetCount(&hgml_device_count));
    return hgml_device_count;
}

inline void shutdown_hgml() {
    if (hgml_initialized) {
        HGML_CHECK(hgmlShutdown());
        hgml_initialized = false;
    }
}

// DEEPEP_USE_DIRECT: cached on first call, later env changes are ignored.
inline bool get_use_direct() {
    static const bool cached = []{
        const char* env = getenv("DEEPEP_USE_DIRECT");
        return env ? std::atoi(env) != 0 : false;
    }();
    return cached;
}

struct Config {
    int num_sms;
    int num_max_nvl_chunked_send_tokens;
    int num_max_nvl_chunked_recv_tokens;
    int num_max_rdma_chunked_send_tokens;
    int num_max_rdma_chunked_recv_tokens;
    int num_local_devices;

    Config(int num_sms,
           int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
           int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens) :
            num_sms(num_sms),
            num_max_nvl_chunked_send_tokens(num_max_nvl_chunked_send_tokens),
            num_max_nvl_chunked_recv_tokens(num_max_nvl_chunked_recv_tokens),
            num_max_rdma_chunked_send_tokens(num_max_rdma_chunked_send_tokens),
            num_max_rdma_chunked_recv_tokens(num_max_rdma_chunked_recv_tokens) {
        EP_HOST_ASSERT(num_sms >= 0);
        EP_HOST_ASSERT(num_max_nvl_chunked_send_tokens > 0 and num_max_nvl_chunked_recv_tokens > 0);
        EP_HOST_ASSERT(num_max_nvl_chunked_send_tokens < num_max_nvl_chunked_recv_tokens);
        EP_HOST_ASSERT(num_max_rdma_chunked_send_tokens > 0 and num_max_rdma_chunked_recv_tokens > 0);

        // Ceil up RDMA buffer size
        this->num_max_rdma_chunked_recv_tokens = align<int>(num_max_rdma_chunked_recv_tokens, num_max_rdma_chunked_send_tokens);
        EP_HOST_ASSERT(num_max_rdma_chunked_send_tokens < num_max_rdma_chunked_recv_tokens);
        // NOTES: this assertion is related to RDMA lazy head update, we must ensure senders always have space to push
        EP_HOST_ASSERT(num_max_rdma_chunked_send_tokens <= num_max_rdma_chunked_recv_tokens / 2);

        num_local_devices = get_hgml_device_count();
        const char* pNumEnv = getenv("DEEPEP_NUM_MAX_ICN_PEERS");
        if (pNumEnv != nullptr and pNumEnv[0] != '\0') {
            num_local_devices = std::atoi(pNumEnv);
        }
    }

    int get_num_sms() const {
        return num_sms;
    }

    size_t get_nvl_buffer_size_hint(size_t hidden_bytes, int num_ranks) const {
        // Below are some assumptions
        // TODO: add assertions
        constexpr size_t kNumMaxTopK = 128;
        constexpr size_t kNumMaxScales = 128;
        EP_HOST_ASSERT(num_local_devices > 0);
        EP_HOST_ASSERT(num_ranks < num_local_devices or num_ranks % num_local_devices == 0);
        EP_HOST_ASSERT(num_ranks <= num_local_devices or num_sms % 2 == 0);
        const size_t num_rdma_ranks = static_cast<size_t>(std::max(num_ranks / num_local_devices, 1));
        const size_t num_nvl_ranks = static_cast<size_t>(std::min(num_ranks, num_local_devices));
        const size_t num_channels = static_cast<size_t>(num_sms / 2);
        const size_t num_recv_tokens = static_cast<size_t>(num_max_nvl_chunked_recv_tokens);
        const size_t total_slots = num_channels * num_nvl_ranks * num_recv_tokens;

        size_t num_bytes = 0;
        if (num_ranks <= num_local_devices) {
            // Pure intranode layout (matches `intranode_dispatch` / `intranode_combine` in buffer.hpp):
            // prefix matrix + channel offsets/head/tail + 512B alignment + per-slot payload.
            // Intranode kernels enforce `num_topk <= 32`, so reserving 32 top-k slots instead of
            // 128 avoids ~1.1 KiB/slot (~250 MiB/PPU at 64 ranks) of unusable metadata padding.
            constexpr size_t kIntranodeMaxTopK = 32;
            constexpr size_t kAlignReserveBytes = 512;
            num_bytes += num_nvl_ranks * num_nvl_ranks * sizeof(int);
            num_bytes += num_channels * num_nvl_ranks * 4 * sizeof(int);
            num_bytes += kAlignReserveBytes;
            num_bytes += total_slots * hidden_bytes;
            num_bytes += total_slots * sizeof(int);
            num_bytes += total_slots * kIntranodeMaxTopK * sizeof(int64_t);
            num_bytes += total_slots * kIntranodeMaxTopK * sizeof(float);
            num_bytes += total_slots * kNumMaxScales * sizeof(float);
        } else {
            num_bytes += num_channels * num_nvl_ranks * (2 * num_rdma_ranks + 3) * sizeof(int);
            num_bytes += total_slots * hidden_bytes;
            num_bytes += total_slots * static_cast<size_t>(internode::get_source_meta_bytes());
            num_bytes += total_slots * kNumMaxTopK * sizeof(int64_t);
            num_bytes += total_slots * kNumMaxTopK * sizeof(float);
            num_bytes += total_slots * kNumMaxScales * sizeof(float);
        }
        num_bytes = ((num_bytes + 127) / 128) * 128;
        return num_bytes;
    }

    size_t get_rdma_buffer_size_hint(int64_t hidden_bytes, int num_ranks) const {
        EP_HOST_ASSERT(num_local_devices > 0);
        // Legacy mode
        if (num_ranks <= num_local_devices)
            return 0;

        // Below are some assumptions
        // TODO: add assertions
        constexpr size_t kNumMaxTopK = 128;
        constexpr size_t kNumMaxScales = 128;
        EP_HOST_ASSERT(num_ranks % num_local_devices == 0);
        EP_HOST_ASSERT(num_sms % 2 == 0);
        const size_t num_rdma_ranks = static_cast<size_t>(num_ranks / num_local_devices);
        const size_t num_channels = static_cast<size_t>(num_sms / 2);
        const size_t num_recv_tokens = static_cast<size_t>(num_max_rdma_chunked_recv_tokens);
        const size_t total_slots = num_channels * num_rdma_ranks * num_recv_tokens;

        size_t num_bytes = 0;
        num_bytes += num_channels * num_rdma_ranks * (static_cast<size_t>(num_local_devices) * 2 + 2) * 2 * sizeof(int);
        num_bytes += total_slots * static_cast<size_t>(hidden_bytes) * 2;
        num_bytes += total_slots * static_cast<size_t>(internode::get_source_meta_bytes()) * 2;
        num_bytes += total_slots * kNumMaxTopK * sizeof(int64_t) * 2;
        num_bytes += total_slots * kNumMaxTopK * sizeof(float) * 2;
        num_bytes += total_slots * kNumMaxScales * sizeof(float) * 2;
        num_bytes += total_slots * sizeof(int4) * 2;
        num_bytes = ((num_bytes + 127) / 128) * 128;
        return num_bytes;
    }
};

struct LowLatencyBuffer {
    int num_clean_count = 0;

    void* dispatch_rdma_send_buffer = nullptr;

    // Dispatch (legacy / FP8 path) intermediate receive buffer and ready/count signaling
    void* dispatch_rdma_recv_data_buffer = nullptr;
    int64_t* dispatch_rdma_recv_count_buffer = nullptr;

    // Dispatch (BF16 direct-write path) final packed buffers and reservation metadata
    int* dispatch_rdma_packed_recv_count_buffer = nullptr;
    void* dispatch_rdma_packed_recv_x_buffer = nullptr;
    int64_t* dispatch_rdma_packed_recv_src_info_buffer = nullptr;
    float* dispatch_rdma_packed_recv_x_scales_buffer = nullptr;  // FP8 direct scales
    int* dispatch_rdma_recv_begin_buffer = nullptr;

    void* combine_rdma_send_buffer = nullptr;
    void* combine_rdma_recv_data_buffer = nullptr;
    int64_t* combine_rdma_recv_flag_buffer = nullptr;

    void* combine_rdma_send_buffer_data_start = nullptr;
    size_t num_bytes_per_combine_msg = 0;

    std::pair<int64_t*, int64_t> clean_meta() {
        EP_HOST_ASSERT(dispatch_rdma_recv_count_buffer == combine_rdma_recv_flag_buffer);
        return {dispatch_rdma_recv_count_buffer, num_clean_count};
    }
};

struct LowLatencyLayout {
    size_t total_bytes = 0;
    LowLatencyBuffer buffers[2];

    template <typename out_ptr_t = void*, typename count_ptr_t = uint8_t*, typename in_ptr_t = void*>
    out_ptr_t advance(const in_ptr_t& ptr, size_t count) {
        return reinterpret_cast<out_ptr_t>(reinterpret_cast<count_ptr_t>(ptr) + count);
    }

    LowLatencyLayout(void* rdma_buffer, int num_max_dispatch_tokens_per_rank, int hidden, int num_ranks, int num_experts, bool use_direct) {
        constexpr int kNumMaxScales = 128;
        const int num_local_experts = num_experts / num_ranks;

        // Double-buffered (odd/even) send / recv / signaling regions.

        // Message sizes
        // NOTES: you should add a control `int4` for combine messages if you want to do data transformation
        EP_HOST_ASSERT(kNumMaxScales * sizeof(float) <= hidden);
        size_t num_bytes_per_dispatch_msg = sizeof(int4) + std::max(hidden * sizeof(ppu_bfloat16), hidden + kNumMaxScales * sizeof(float));
        size_t num_bytes_per_combine_msg = std::max(hidden * sizeof(ppu_bfloat16), hidden + kNumMaxScales * sizeof(float));
        num_bytes_per_combine_msg = align<size_t>(num_bytes_per_combine_msg, SIZE_512B);
        num_bytes_per_dispatch_msg = align<size_t>(num_bytes_per_dispatch_msg, SIZE_512B);

        // Send buffer (shared by both paths)
        size_t dispatch_send_buffer_bytes = num_max_dispatch_tokens_per_rank * num_bytes_per_dispatch_msg;
        size_t combine_send_buffer_bytes = num_experts * num_max_dispatch_tokens_per_rank * num_bytes_per_combine_msg;
        size_t send_buffer_bytes = std::max(dispatch_send_buffer_bytes, combine_send_buffer_bytes);
        EP_HOST_ASSERT(send_buffer_bytes % sizeof(int4) == 0);
        send_buffer_bytes = align<size_t>(send_buffer_bytes, SIZE_512B);
        total_bytes += send_buffer_bytes * 2;

        // Symmetric receive buffers
        // TODO: optimize memory usages
        size_t combine_recv_buffer_bytes = num_experts * num_max_dispatch_tokens_per_rank * num_bytes_per_combine_msg;
        size_t recv_data_buffer_bytes;
        if (use_direct) {
            // Direct path: this region is only consumed by combine
            recv_data_buffer_bytes = combine_recv_buffer_bytes;
        } else {
            // Legacy path: dispatch intermediate recv buffer overlaps with combine recv buffer
            size_t dispatch_recv_data_buffer_bytes = num_experts * num_max_dispatch_tokens_per_rank * num_bytes_per_dispatch_msg;
            recv_data_buffer_bytes = std::max(dispatch_recv_data_buffer_bytes, combine_recv_buffer_bytes);
        }

        size_t dispatch_packed_recv_x_buffer_bytes = 0;
        size_t dispatch_packed_recv_src_info_buffer_bytes = 0;
        size_t dispatch_packed_recv_x_scales_buffer_bytes = 0;
        size_t dispatch_packed_recv_buffers_bytes = 0;
        if (use_direct) {
            // data
            dispatch_packed_recv_x_buffer_bytes =
                num_local_experts * num_ranks * num_max_dispatch_tokens_per_rank * hidden * sizeof(ppu_bfloat16);
            // src token idx
            dispatch_packed_recv_src_info_buffer_bytes =
                num_local_experts * num_ranks * num_max_dispatch_tokens_per_rank * sizeof(int64_t);
            dispatch_packed_recv_x_scales_buffer_bytes =
                num_local_experts * num_ranks * num_max_dispatch_tokens_per_rank * kNumMaxScales * sizeof(float);
            dispatch_packed_recv_buffers_bytes =
                dispatch_packed_recv_x_buffer_bytes + dispatch_packed_recv_src_info_buffer_bytes + dispatch_packed_recv_x_scales_buffer_bytes;
            dispatch_packed_recv_buffers_bytes = align<size_t>(dispatch_packed_recv_buffers_bytes, sizeof(int4));
        }

        size_t recv_buffer_bytes = recv_data_buffer_bytes + dispatch_packed_recv_buffers_bytes;
        EP_HOST_ASSERT(recv_buffer_bytes % sizeof(int4) == 0);
        recv_buffer_bytes = align<size_t>(recv_buffer_bytes, SIZE_512B);
        total_bytes += recv_buffer_bytes * 2;

        // Symmetric signaling buffers
        // Signaling counters/flags use 64-bit atomics on both backends (sailSHMEM
        // 8-byte standard FA in ibgda_device.cuh, PCCL GIN int64), so they are
        // always int64_t-sized end to end.
        size_t dispatch_recv_count_buffer_bytes = num_experts * sizeof(int64_t);
        size_t dispatch_recv_begin_buffer_bytes = use_direct ? num_experts * sizeof(int) : 0;
        size_t dispatch_packed_recv_count_buffer_bytes = use_direct ? num_local_experts * sizeof(int) : 0;
        size_t combine_recv_flag_buffer_bytes = dispatch_recv_count_buffer_bytes;
        size_t signaling_buffer_bytes =
            dispatch_recv_count_buffer_bytes + dispatch_recv_begin_buffer_bytes + dispatch_packed_recv_count_buffer_bytes;
        EP_HOST_ASSERT(signaling_buffer_bytes >= combine_recv_flag_buffer_bytes);
        size_t signaling_buffer_bytes_aligned = align<size_t>(signaling_buffer_bytes, 128);
        total_bytes += signaling_buffer_bytes_aligned * 2;

        // Assign pointers
        // NOTES: we still leave some space for distinguishing dispatch/combine buffer,
        // so you may see some parameters are duplicated
        for (int i = 0; i < 2; ++i) {
            auto signaling_base = advance<int64_t*>(rdma_buffer, signaling_buffer_bytes_aligned * i);
            auto send_base = advance(rdma_buffer, signaling_buffer_bytes_aligned * 2 + send_buffer_bytes * i);
            auto recv_base = advance(rdma_buffer, signaling_buffer_bytes_aligned * 2 + send_buffer_bytes * 2 + recv_buffer_bytes * i);

            void* packed_recv_base = nullptr;
            int* packed_recv_count_ptr = nullptr;
            int64_t* packed_recv_src_info_ptr = nullptr;
            float* packed_recv_x_scales_ptr = nullptr;
            int* recv_begin_ptr = nullptr;
            if (use_direct) {
                packed_recv_base = advance(recv_base, recv_data_buffer_bytes);
                packed_recv_count_ptr = advance<int*>(signaling_base, dispatch_recv_count_buffer_bytes + dispatch_recv_begin_buffer_bytes);
                packed_recv_src_info_ptr = advance<int64_t*>(packed_recv_base, dispatch_packed_recv_x_buffer_bytes);
                packed_recv_x_scales_ptr = advance<float*>(packed_recv_base, dispatch_packed_recv_x_buffer_bytes + dispatch_packed_recv_src_info_buffer_bytes);
                recv_begin_ptr = advance<int*>(signaling_base, dispatch_recv_count_buffer_bytes);
            }

            buffers[i] = {static_cast<int>((signaling_buffer_bytes + sizeof(int64_t) - 1) / sizeof(int64_t)),
                          send_base,
                          recv_base,
                          signaling_base,
                          packed_recv_count_ptr,
                          packed_recv_base,
                          packed_recv_src_info_ptr,
                          packed_recv_x_scales_ptr,
                          recv_begin_ptr,
                          send_base,
                          recv_base,
                          signaling_base,
                          send_base,
                          num_bytes_per_combine_msg};
        }
    }
};

inline size_t get_low_latency_rdma_size_hint(int num_max_dispatch_tokens_per_rank, int hidden, int num_ranks, int num_experts) {
    auto num_bytes = LowLatencyLayout(nullptr, num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts, get_use_direct()).total_bytes;
    return ((num_bytes + NUM_BUFFER_ALIGNMENT_BYTES) / NUM_BUFFER_ALIGNMENT_BYTES) * NUM_BUFFER_ALIGNMENT_BYTES;
}

} // namespace deep_ep::legacy
