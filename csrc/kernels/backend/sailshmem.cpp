#include <cstring>
#include <exception>
#include <optional>
#include <vector>

#include "../../jit/launch_runtime.hpp"
#include <deep_ep/common/exception.cuh>
#include <deep_ep/legacy/common/configs.cuh>

namespace deep_ep::sailshmem {

static constexpr const char* kKernelHeader = "deep_ep/legacy/impls/sailshmem.cuh";

// QP protocol/device layout is final after SailSHMEM init and immutable until
// finalize. Recompute on each init; inspect actual QP paths rather than provider hints.
static int cpu_ll_single_device_path = QP_DATA_PATH_INVALID;
int ll_single_device_path() { return cpu_ll_single_device_path; }

nvshmem_team_t cpu_rdma_team = NVSHMEM_TEAM_INVALID;
nvshmem_team_config_t cpu_rdma_team_config;

std::vector<uint8_t> get_unique_id() {
    nvshmemx_uniqueid_t unique_id;
    nvshmemx_get_uniqueid(&unique_id);
    std::vector<uint8_t> result(sizeof(nvshmemx_uniqueid_t));
    std::memcpy(result.data(), &unique_id, sizeof(nvshmemx_uniqueid_t));
    return result;
}

int init(const std::vector<uint8_t> &root_unique_id_val,
         const int& rank,
         const int& local_ranks,
         const int& num_ranks,
         const bool& low_latency_mode) {
    cpu_ll_single_device_path = QP_DATA_PATH_INVALID;
    nvshmemx_uniqueid_t root_unique_id;
    nvshmemx_init_attr_t attr;
    std::memcpy(&root_unique_id, root_unique_id_val.data(), sizeof(nvshmemx_uniqueid_t));
    nvshmemx_set_attr_uniqueid_args(rank, num_ranks, &root_unique_id, &attr);
    // Each JIT module registers its own device state via nvshmemx_hglibrary_init.
    EP_HOST_ASSERT(nvshmemx_hostlib_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr) == 0);

    // Create sub-RDMA teams
    // NOTES: if `num_ranks <= NUM_MAX_NVL_PEERS` then only low-latency kernels are used
    if (low_latency_mode and num_ranks > local_ranks) {
        EP_HOST_ASSERT(cpu_rdma_team == NVSHMEM_TEAM_INVALID);
        EP_HOST_ASSERT(num_ranks % local_ranks == 0);
        EP_HOST_ASSERT(nvshmem_team_split_strided(NVSHMEM_TEAM_WORLD, rank % local_ranks, local_ranks,
                                                  num_ranks / local_ranks, &cpu_rdma_team_config, 0, &cpu_rdma_team) == 0);
        EP_HOST_ASSERT(cpu_rdma_team != NVSHMEM_TEAM_INVALID);
    }

    nvshmem_barrier_all();
    return nvshmem_my_pe();
}

void* alloc(const size_t& size, const size_t& alignment) {
    return nvshmem_align(alignment, size);
}

// Keep all rank-local operations together so a JIT failure cannot skip a collective.
static void setup_ll_kernels(int* scratch, size_t size, int num_ranks) {
    {
        const auto query = jit::build_kernel("query_ll_single_device_path", kKernelHeader,
                                             "deep_ep::sailshmem::query_ll_single_device_path<int>",
                                             /*init_sailshmem=*/true);
        jit::launch_simple(query->kernel, nullptr, 1, 1, 0, scratch);
        HGGC_CHECK(hggcMemcpy(&cpu_ll_single_device_path, scratch, sizeof(int),
                              hggcMemcpyDeviceToHost));
        EP_HOST_ASSERT_MSG(cpu_ll_single_device_path >= 0,
                           "DeepEP LL requires GPU-resident NIC queues, one RDMA device per PE and valid RC QPs");
    }

    // Validate the QP layout before receive preparation or any LL kernel uses it.
    // Avoid a launch when no remote QP needs WRITE_IMM reception.
    if (sailshmemx_ibgda_has_write_imm_recv_qps()) {
        constexpr int kNumRecvQueueInitThreads = 128;
        const auto recv_queues_init = jit::build_kernel(
            "init_ibgda_recv_queues", kKernelHeader,
            fmt::format("deep_ep::sailshmem::init_ibgda_recv_queues<{}>", kNumRecvQueueInitThreads),
            /*init_sailshmem=*/true);
        jit::launch_simple(recv_queues_init->kernel, nullptr, num_ranks, kNumRecvQueueInitThreads, 0);
        HGGC_CHECK(hggcDeviceSynchronize());
    }

    // Only the validated, uniform EIC QP path enables global lkey lookup.
    if (cpu_ll_single_device_path != QP_DATA_PATH_EIC) {
        const auto check = jit::build_kernel("check_ll_buffer_keys", kKernelHeader,
                                             "deep_ep::sailshmem::check_ll_buffer_keys<int>",
                                             /*init_sailshmem=*/true);
        int valid = 0;
        jit::launch_simple(check->kernel, nullptr, 1, 1, 0, scratch, size, scratch);
        HGGC_CHECK(hggcMemcpy(&valid, scratch, sizeof(int), hggcMemcpyDeviceToHost));
        EP_HOST_ASSERT_MSG(valid,
                           "DeepEP LL buffer exceeds local-key constant table address coverage");
    }
}

void prepare_low_latency(void* ptr, size_t size, int num_ranks) {
    // Borrow two words from the symmetric buffer before Buffer::sync zeros it.
    EP_HOST_ASSERT(ptr != nullptr && size >= 2 * sizeof(int));
    auto* scratch = static_cast<int*>(ptr);
    std::exception_ptr failure;
    try {
        setup_ll_kernels(scratch, size, num_ranks);
    } catch (...) {
        failure = std::current_exception();
    }

    // Use the host library's collective, independent of DeepEP's JIT modules.
    // Encode the failing PE plus one so zero means success on every PE.
    const int status = failure ? nvshmem_my_pe() + 1 : 0;
    HGGC_CHECK(hggcMemcpy(scratch, &status, sizeof(int), hggcMemcpyHostToDevice));
    EP_HOST_ASSERT(nvshmem_int_max_reduce(NVSHMEM_TEAM_WORLD, scratch + 1, scratch, 1) == 0);
    int failed = 0;
    HGGC_CHECK(hggcMemcpy(&failed, scratch + 1, sizeof(int), hggcMemcpyDeviceToHost));
    if (failure)
        std::rethrow_exception(failure);
    EP_HOST_ASSERT_MSG(failed == 0, "DeepEP LL setup failed on rank " << failed - 1);
}

void free(void* ptr) {
    nvshmem_free(ptr);
}

void barrier() {
    nvshmem_barrier_all();
}

void finalize() {
    cpu_ll_single_device_path = QP_DATA_PATH_INVALID;
    if (cpu_rdma_team != NVSHMEM_TEAM_INVALID) {
        nvshmem_team_destroy(cpu_rdma_team);
        cpu_rdma_team = NVSHMEM_TEAM_INVALID;
    }
    nvshmemx_hostlib_finalize();
}

}  // namespace deep_ep::sailshmem
