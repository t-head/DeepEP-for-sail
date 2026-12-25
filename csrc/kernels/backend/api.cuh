#pragma once

#include <memory>
#include <vector>
#include <optional>

// Elastic (v2) is the only consumer of the PCCL host API declared below, and
// `setup.py` defines `DEEPEP_ENABLE_V2` only when it found a usable PCCL/GIN
// environment. Gate the headers on it so a sailSHMEM-only build never requires
// PCCL headers to be installed, even though `legacy/buffer.hpp` includes this file.
#ifdef DEEPEP_ENABLE_V2
#include <pccl.h>
#include <pccl_device.h>
#endif

// TODO: make a unified API
#ifndef DEEPEP_LEGACY_BACKEND_GIN
namespace deep_ep::sailshmem {

std::vector<uint8_t> get_unique_id();

int init(const std::vector<uint8_t> &root_unique_id_val,
         const int& rank,
         const int& local_ranks,
         const int& num_ranks,
         const bool& low_latency_mode);

void* alloc(const size_t& size, const size_t& alignment);

void prepare_low_latency(void* ptr, size_t size, int num_ranks);

void free(void* ptr);

void barrier();

void finalize();

}  // deep_ep::sailshmem
#endif

#ifdef DEEPEP_ENABLE_V2
namespace deep_ep::pccl {

pybind11::bytearray get_local_unique_id();

int64_t create_pccl_comm(const pybind11::bytearray& root_unique_id_bytes,
                         const int& num_ranks, const int& rank_idx);

void destroy_pccl_comm(const int64_t& pccl_comm);

std::tuple<int, int> get_physical_domain_size(const int64_t& pccl_comm);

std::tuple<int, int> get_logical_domain_size(const int64_t& pccl_comm, const bool& allow_hybrid_mode);

// TODO: make it header only?
struct PCCLSymmetricMemoryContext {
private:
    // Can not use this unmapped pointer from outside
    void* raw_window_ptr;

public:
    // Global
    int rank_idx;
    int num_ranks;

    // Logical
    int num_scaleout_ranks, num_scaleup_ranks;
    int scaleout_rank_idx, scaleup_rank_idx;

    // Physical
    int num_rdma_ranks, num_nvl_ranks;
    int rdma_rank_idx, nvl_rank_idx;
    bool is_scaleup_nvlink;

    // PCCL handles
    pcclComm_t comm;
    pcclDevComm_t dev_comm;
    pcclWindow_t window;
    void* mapped_window_ptr;
    std::vector<void*> nvl_window_ptrs;

    // Configs
    int num_allocated_qps;

    PCCLSymmetricMemoryContext(const int64_t& pccl_comm,
                               const int& num_ranks, const int& rank_idx,
                               const size_t& size, const size_t& alignment,
                               const bool& allow_hybrid_mode,
                               const int& sl_idx, const int& num_allocated_qps);

    // TODO: finish this with `explicit_destroy`
    // ~PCCLSymmetricMemoryContext();

    void* get_sym_ptr(void* ptr, const int& dst_rank_idx) const;

    void finalize() const;
};

}  // deep_ep::pccl

namespace deep_ep::hggc_driver {

void batched_write(HGstream stream, const std::vector<void*>& ptrs, const int& value);

void batched_wait(HGstream stream, const std::vector<void*>& ptrs, const int& value);

void batched_write_and_wait(HGstream stream, const std::vector<void*>& write_ptrs, const std::vector<void*>& wait_ptrs, const int& value);

void kernel_notify_and_wait(HGstream stream,
                            const std::vector<void*>& write_ptrs,
                            const std::vector<void*>& wait_ptrs,
                            const int& value,
                            void* scratch_dev);

}  // namespace deep_ep::hggc_driver
#endif
