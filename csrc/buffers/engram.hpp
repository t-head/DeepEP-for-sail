#pragma once

#include <algorithm>
#include <cmath>
#include <hggc_runtime.h>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <tuple>
#include <vector>
#include <pybind11/functional.h>
#include <torch/python.h>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/layout/engram/workspace.cuh>

#include "base.hpp"
#include "../comm/api.hpp"
#include "../kernels/engram/engram.hpp"
#include "../utils/tensor.hpp"

namespace deep_ep::engram {

class EngramBuffer: public BufferBase {
    static constexpr int kFlushDepthReserve = 256;

    bool allow_hybrid_mode;
    int qp_depth;

    std::vector<int> num_entries_per_layer;
    torch::ScalarType sf_dtype = torch::kFloat;
    bool sf_initialized = false;
    bool use_fast_group_exclusive = false;
    int configured_entries_per_token = 0;
    int hidden = 0, elem_size = 0;
    int num_max_tokens = 0;
    int num_sf_packs = 0;
    int64_t num_sf_shard_bytes = 0;

public:
    std::shared_ptr<comm::Context> context;

    EngramBuffer(const int& rank_idx, const int& num_ranks,
                 const int64_t& pccl_comm, const symmetric::shared_comm_t& shared_comm,
                 const int64_t& num_gpu_buffer_bytes, const int64_t& num_rdma_storage_bytes,
                 const bool& use_cpu_rdma_storage,
                 const bool& allow_hybrid_mode,
                 const std::optional<int>& sl_idx, const int& num_allocated_qps, const int& qp_depth,
                 const int& num_gpu_timeout_secs,
                 const bool& explicitly_destroy):
        BufferBase(explicitly_destroy),
        allow_hybrid_mode(allow_hybrid_mode),
        qp_depth(qp_depth) {
        EP_HOST_ASSERT(qp_depth > kFlushDepthReserve and qp_depth <= 32768 and
                       "Engram QP depth must leave room for flush requests");
        const auto num_workspace_bytes = math::align<int64_t>(
            sizeof(layout::EngramWorkspace),
            kNumAllocationAlignmentBytes);
        context = std::make_shared<comm::Context>(
            pccl_comm, shared_comm, num_ranks, rank_idx,
            num_workspace_bytes, num_gpu_buffer_bytes, num_rdma_storage_bytes, use_cpu_rdma_storage,
            allow_hybrid_mode, sl_idx, num_allocated_qps, qp_depth,
            0, num_gpu_timeout_secs);
        ScopeExit rollback([&]() noexcept { context->rollback(); });
        main_context = context;
        auto& workspace = *static_cast<layout::EngramWorkspace*>(context->workspace);
        context->set_barrier_signals(&workspace.barrier);
        rollback.release();
    }

    ~EngramBuffer() noexcept(false) override {
        destroy_on_destruction("Engram");
    }

    void destroy() override {
        EP_HOST_ASSERT(not destroyed);
        comm::barrier(*context, context->barrier_signals, at::cuda::getCurrentCUDAStream(),
                      context->num_gpu_timeout_cycles, true, true);
        context->finalize();
        context.reset();
        destroyed = true;
    }

    void set_config(const std::vector<int>& new_num_entries_per_layer,
                    const int& new_hidden, const int& new_elem_size,
                    const int& new_num_max_tokens, const int& num_entries_per_token,
                    const int& new_num_sf_packs) {
        EP_HOST_ASSERT(not destroyed and context != nullptr);
        comm::barrier(*context, context->barrier_signals, at::cuda::getCurrentCUDAStream(),
                      context->num_gpu_timeout_cycles, true, true);

        EP_HOST_ASSERT(new_num_max_tokens > 0 and num_entries_per_token > 0 and new_hidden > 0);
        EP_HOST_ASSERT(not new_num_entries_per_layer.empty() and
                       new_num_entries_per_layer.size() <= layout::EngramWorkspace::kNumMaxLayers);
        EP_HOST_ASSERT(new_num_sf_packs >= 0);
        EP_HOST_ASSERT((new_num_sf_packs == 0 and new_elem_size == sizeof(ppu_bfloat16)) or
                       (new_num_sf_packs > 0 and new_elem_size == sizeof(__hg_fp8_e4m3)));
        int64_t num_total_entries = 0;
        for (const auto& num_entries: new_num_entries_per_layer) {
            EP_HOST_ASSERT(num_entries > 0);
            num_total_entries = math::checked_add(num_total_entries, num_entries);
        }
        const auto sizes = layout::get_engram_storage_sizes(static_cast<int>(new_num_entries_per_layer.size()),
            num_total_entries, math::checked_mul(new_hidden, new_elem_size), new_num_max_tokens,
            num_entries_per_token, context->num_rdma_ranks, new_num_sf_packs);
        EP_HOST_ASSERT(sizes.rdma_bytes <= context->num_rdma_storage_bytes);
        EP_HOST_ASSERT(sizes.gpu_bytes <= context->num_gpu_buffer_bytes);
        num_sf_shard_bytes = sizes.sf_bytes;

        num_entries_per_layer = new_num_entries_per_layer;
        hidden = new_hidden, elem_size = new_elem_size;
        num_max_tokens = new_num_max_tokens;
        configured_entries_per_token = num_entries_per_token;
        num_sf_packs = new_num_sf_packs;
        sf_initialized = false;
#ifdef PCCL_GIN_HAS_GET_GROUP_EXCLUSIVE
        use_fast_group_exclusive = pcclGinSupportsGetGroupExclusive(
            context->dev_comm, context->window,
            context->rdma_storage_windows.data(),
            static_cast<int>(context->rdma_storage_windows.size()),
            static_cast<size_t>(math::checked_mul(new_hidden, new_elem_size)));
#else
        use_fast_group_exclusive = false;
#endif
    }

    void write(const std::vector<torch::Tensor>& storages,
               const std::optional<std::vector<torch::Tensor>>& sfs) {
        EP_HOST_ASSERT(not destroyed and context != nullptr and hidden > 0);
        EP_HOST_ASSERT(not sfs.has_value() or num_sf_packs > 0);
        comm::barrier(*context, context->barrier_signals, at::cuda::getCurrentCUDAStream(),
                      context->num_gpu_timeout_cycles, true, true);

        const auto compute_stream = at::cuda::getCurrentCUDAStream();
        const auto num_layers = num_entries_per_layer.size();
        EP_HOST_ASSERT(num_layers > 0 and storages.size() == num_layers);

        auto* storage_ptr = context->local_rdma_storage_ptr;
        for (int i = 0; i < num_layers; ++ i) {
            const auto& storage = storages[i];
            const auto [num_entries, storage_hidden] = get_shape<2>(storage);
            EP_HOST_ASSERT(num_entries == num_entries_per_layer[i] and storage_hidden == hidden);
            EP_HOST_ASSERT(storage.scalar_type() == torch::kBFloat16 or
                           storage.scalar_type() == torch::kFloat8_e4m3fn);
            EP_HOST_ASSERT(storage.is_cuda() and storage.is_contiguous());
            // The configured element size bounds each layer; mixing BF16 and FP8 would overwrite the next layer.
            EP_HOST_ASSERT(storage.element_size() == elem_size);
            HGGC_RUNTIME_CHECK(hggcMemcpyAsync(
                storage_ptr,
                storage.data_ptr(), storage.nbytes(),
                hggcMemcpyDefault, compute_stream));
            storage_ptr = math::advance_ptr(storage_ptr, storage.nbytes());
        }

        if (sfs.has_value()) {
            EP_HOST_ASSERT(sfs->size() == num_layers);
            sf_dtype = sfs->front().scalar_type();
            auto* shard_ptr = math::advance_ptr(context->buffer,
                                                context->num_gpu_buffer_bytes - num_sf_shard_bytes);
            for (int i = 0; i < num_layers; ++ i) {
                const auto& sf = sfs->at(i);
                const auto [num_rows, num_packs] = get_shape<2, int64_t>(sf);
                EP_HOST_ASSERT(sf.is_cuda() and sf.is_contiguous() and sf.element_size() == sizeof(sf_pack_t));
                EP_HOST_ASSERT(num_packs == num_sf_packs and
                               static_cast<int64_t>(num_rows) == static_cast<int64_t>(context->num_ranks) * num_entries_per_layer[i]);
                EP_HOST_ASSERT(sf.scalar_type() == sf_dtype);

                const auto num_shard_bytes = sf.nbytes() / context->num_nvl_ranks;
                HGGC_RUNTIME_CHECK(hggcMemcpyAsync(
                    shard_ptr,
                    math::advance_ptr(sf.data_ptr(), context->nvl_rank_idx * num_shard_bytes),
                    num_shard_bytes, hggcMemcpyDefault, compute_stream));
                shard_ptr = math::advance_ptr(shard_ptr, num_shard_bytes);
            }
            sf_initialized = true;
        }

        comm::barrier(*context, context->barrier_signals, at::cuda::getCurrentCUDAStream(),
                      context->num_gpu_timeout_cycles, true, true);
    }

    std::vector<std::function<pybind11::object()>>
    fetch(const torch::Tensor& indices, const int& num_qps,
          const bool& use_tma_aligned_col_major_sf) const {
        EP_HOST_ASSERT(not destroyed and context != nullptr and hidden > 0);
        EP_HOST_ASSERT(num_qps > 0 and num_qps <= context->num_allocated_qps);
        const auto use_fp8 = num_sf_packs > 0;
        EP_HOST_ASSERT(not use_fp8 or sf_initialized);
        const auto fetched_dtype = use_fp8 ? torch::kFloat8_e4m3fn : torch::kBFloat16;
        const auto [num_layers, num_tokens, num_entries_per_token] = get_shape<3>(indices);
        EP_HOST_ASSERT(indices.scalar_type() == torch::kInt);
        EP_HOST_ASSERT(indices.is_cuda() and indices.is_contiguous());
        EP_HOST_ASSERT(indices.device() == at::Device(torch::kCUDA, at::cuda::current_device()));
        EP_HOST_ASSERT(num_layers == num_entries_per_layer.size());
        EP_HOST_ASSERT(num_tokens <= num_max_tokens and num_entries_per_token == configured_entries_per_token);

        const auto num_layer_bytes = math::checked_mul(math::checked_mul(num_max_tokens, num_entries_per_token),
                                                       math::checked_mul(hidden, elem_size));
        const auto fetched_columns = math::checked_mul(hidden, num_entries_per_token);
        std::vector<torch::Tensor> fetched;
        for (int i = 0; i < num_layers; ++ i)
            fetched.push_back(torch::from_blob(
                math::advance_ptr(context->buffer, i * num_layer_bytes),
                {num_tokens, fetched_columns},
                torch::TensorOptions().dtype(fetched_dtype).device(torch::kCUDA)
            ));

        std::vector<torch::Tensor> fetched_sf;
        torch::Tensor sf_backing;
        void* sf_shards_ptr = nullptr;
        void* fetched_sf_ptr = nullptr;
        int64_t sf_token_stride = 0, sf_hidden_stride = 0, sf_layer_stride = 0;
        if (use_fp8) {
            const auto sf_layout = layout::get_engram_sf_layout(num_tokens, num_entries_per_token,
                                                               num_sf_packs, use_tma_aligned_col_major_sf);
            sf_token_stride = sf_layout.token_stride;
            sf_hidden_stride = sf_layout.hidden_stride;
            sf_layer_stride = sf_layout.layer_stride;
            math::checked_mul(math::checked_mul(num_layers, sf_layer_stride), sizeof(sf_pack_t));
            sf_backing = torch::empty({num_layers, sf_layer_stride},
                torch::TensorOptions().dtype(sf_dtype).device(torch::kCUDA));
            for (int i = 0; i < num_layers; ++ i)
                fetched_sf.push_back(sf_backing[i].as_strided({num_tokens, sf_layout.num_columns},
                                                               {sf_token_stride, sf_hidden_stride}));
            fetched_sf_ptr = sf_backing.data_ptr();
            sf_shards_ptr = math::advance_ptr(context->buffer,
                                              context->num_gpu_buffer_bytes - num_sf_shard_bytes);
        }

        EP_HOST_ASSERT(context->gin_min_stride > 0 and context->num_ranks % context->gin_min_stride == 0);
        EP_HOST_ASSERT(context->rdma_storage_windows.size() == context->gin_min_stride);
        const auto num_rdma_peers = context->num_ranks / context->gin_min_stride;
        EP_HOST_ASSERT(num_rdma_peers * num_qps <= layout::EngramWorkspace::kNumMaxPeerContexts);
        const auto num_active_gin_contexts =
            layout::get_engram_active_gin_contexts(num_qps, num_tokens);

        const auto last_gin_requests = torch::empty(
            {num_layers, num_rdma_peers * num_qps, sizeof(pcclGinRequest_t)},
            torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA)
        );

        launch_engram_fetch(
            context->dev_comm, context->window,
            context->rdma_storage_windows_gpu,
            context->buffer,
            context->workspace,
            indices.data_ptr<int>(),
            static_cast<pcclGinRequest_t*>(last_gin_requests.data_ptr()),
            sf_shards_ptr, fetched_sf_ptr,
            sf_token_stride, sf_hidden_stride, sf_layer_stride,
            context->num_nvl_ranks,
            num_entries_per_layer,
            hidden, elem_size, num_sf_packs,
            num_entries_per_token,
            num_tokens, num_max_tokens,
            num_rdma_peers,
            context->gin_min_stride,
            num_qps, qp_depth - kFlushDepthReserve,
            context->num_gpu_timeout_cycles,
            use_fast_group_exclusive,
            at::cuda::getCurrentCUDAStream()
        );

        std::vector<std::function<pybind11::object()>> hooks;
        for (int i = 0; i < num_layers; ++ i) {
            hooks.emplace_back([=, this]() -> pybind11::object {
                EP_HOST_ASSERT(not destroyed and context != nullptr and
                               "EngramBuffer was destroyed before waiting for its fetch");
                launch_engram_fetch_wait(
                    static_cast<pcclGinRequest_t*>(last_gin_requests[i].data_ptr()),
                    context->dev_comm,
                    context->window,
                    num_rdma_peers,
                    num_active_gin_contexts,
                    at::cuda::getCurrentCUDAStream()
                );
                return use_fp8 ? pybind11::make_tuple(fetched[i], fetched_sf[i]) : pybind11::cast(fetched[i]);
            });
        }
        return hooks;
    }

    static std::tuple<int64_t, int64_t> calculate_storage_size(
            const int64_t& pccl_comm,
            const std::vector<int>& num_entries_per_layer, const int& hidden, const int& elem_size,
            const int& num_max_tokens, const int& num_entries_per_token, const int& num_sf_packs) {
        const auto [num_rdma_ranks, num_nvl_ranks] = comm::get_physical_domain_size(pccl_comm);
        EP_HOST_ASSERT(not num_entries_per_layer.empty() and
                       num_entries_per_layer.size() <= layout::EngramWorkspace::kNumMaxLayers);
        EP_HOST_ASSERT((num_sf_packs == 0 and elem_size == sizeof(ppu_bfloat16)) or
                       (num_sf_packs > 0 and elem_size == sizeof(__hg_fp8_e4m3)));
        int64_t total_entries = 0;
        for (const auto entries: num_entries_per_layer) {
            EP_HOST_ASSERT(entries > 0);
            total_entries = math::checked_add(total_entries, entries);
        }
        const auto sizes = layout::get_engram_storage_sizes(static_cast<int>(num_entries_per_layer.size()),
            total_entries, math::checked_mul(hidden, elem_size), num_max_tokens, num_entries_per_token,
            num_rdma_ranks, num_sf_packs);
        return {sizes.gpu_bytes, sizes.rdma_bytes};
    }

    static std::tuple<int, int, bool> get_theoretical_config(const int64_t& pccl_comm,
                                                       const int& num_layers,
                                                       const int& num_max_tokens,
                                                       const int& num_entries_per_token,
                                                       const float& nic_read_mpps,
                                                       const int& num_max_read_requests_per_qp) {
        constexpr float kReadRTTSeconds = 10e-6f;

        EP_HOST_ASSERT(num_layers > 0 and num_layers <= layout::EngramWorkspace::kNumMaxLayers and
                       num_max_tokens > 0 and num_entries_per_token > 0 and
                       std::isfinite(nic_read_mpps) and nic_read_mpps > 0 and num_max_read_requests_per_qp > 0);
        const auto entries_per_layer = math::checked_mul(num_max_tokens, num_entries_per_token);
        EP_HOST_ASSERT(entries_per_layer <= std::numeric_limits<int>::max());

        const auto [gin_min_stride, num_rdma_peers] = comm::get_gin_min_stride(pccl_comm);

        EP_HOST_ASSERT(num_rdma_peers > 0);
        const auto requested_qps = std::max(std::ceil(
            static_cast<double>(nic_read_mpps) * 1e6 * kReadRTTSeconds / num_max_read_requests_per_qp / num_rdma_peers), 1.0);
        EP_HOST_ASSERT(requested_qps <= kNumMaxQPs);
        const int num_qps = static_cast<int>(requested_qps);
        const auto num_requests = math::checked_mul(num_layers, entries_per_layer);
        const auto num_required_slots = math::ceil_div<int64_t>(num_requests,
            math::checked_mul(num_qps, num_rdma_peers));
        if (num_required_slots > 32768) {
            const auto minimum_qps = math::ceil_div<int64_t>(num_requests, 32768ll * num_rdma_peers);
            const auto num_min_qps = math::ceil_div<int64_t>(math::checked_mul(minimum_qps, 105), 100);
            EP_HOST_ASSERT(num_min_qps <= kNumMaxQPs and
                           math::checked_mul(num_min_qps, num_rdma_peers) <= layout::EngramWorkspace::kNumMaxPeerContexts);
            return {static_cast<int>(num_min_qps), 32768, true};
        }
        EP_HOST_ASSERT(math::checked_mul(num_qps, num_rdma_peers) <= layout::EngramWorkspace::kNumMaxPeerContexts);

        auto qp_depth = kDefaultQPDepth;
        while (qp_depth < num_required_slots and qp_depth < 32768) qp_depth *= 2;
        return {num_qps, qp_depth, false};
    }

    static symmetric::shared_handle_t create_shared_handle(const int64_t& num_rdma_storage_bytes,
                                                           const bool& use_cpu_rdma_storage) {
        return symmetric::HybridElasticSymmetricMemory::create_shared_handle(num_rdma_storage_bytes, use_cpu_rdma_storage);
    }
};

static void register_apis(pybind11::module_& m) {
    pybind11::class_<EngramBuffer, BufferBase>(m, "EngramBuffer")
        .def(pybind11::init<int, int, int64_t, symmetric::shared_comm_t, int64_t, int64_t, bool, bool, std::optional<int>, int, int, int, bool>())
        .def_readonly("context", &EngramBuffer::context)
        .def("set_config", &EngramBuffer::set_config)
        .def("write", &EngramBuffer::write)
        .def("fetch", &EngramBuffer::fetch)
        .def_static("create_shared_handle", &EngramBuffer::create_shared_handle)
        .def_static("calculate_storage_size", &EngramBuffer::calculate_storage_size)
        .def_static("get_theoretical_config", &EngramBuffer::get_theoretical_config);
}

}  // namespace deep_ep::engram
