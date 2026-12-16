#include <cstring>
#include <vector>
#include <string>
#include <pybind11/pytypes.h>
#include <pybind11/stl.h>
#include <sstream>

#include <pccl.h>
#include <pccl_device/core.h>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/layout/bucket/workspace.cuh>

#include "api.hpp"
#include "../../runtime/jit.hpp"
#include "../../utils/system.hpp"


namespace deep_ep::comm {

pybind11::bytearray get_local_unique_id() {
    pcclUniqueId unique_id;
    PCCL_CHECK(pcclGetUniqueId(&unique_id));
    std::vector<char> result(sizeof(pcclUniqueId));
    std::memcpy(result.data(), &unique_id, sizeof(pcclUniqueId));
    return {result.data(), result.size()};
}

int64_t create_nccl_comm(const pybind11::bytearray& root_unique_id_bytes,
                         const int& num_ranks, const int& rank_idx) {
    // Copy unique ID
    pcclUniqueId root_unique_id;
    const auto root_unique_id_str = root_unique_id_bytes.cast<std::string>();
    EP_HOST_ASSERT(root_unique_id_str.size() == sizeof(pcclUniqueId));
    EP_HOST_ASSERT(num_ranks > 0 and rank_idx >= 0 and rank_idx < num_ranks);
    std::memcpy(&root_unique_id, root_unique_id_str.c_str(), sizeof(pcclUniqueId));

    // Init
    pcclComm_t comm;
    PCCL_CHECK(pcclCommInitRank(&comm, num_ranks, root_unique_id, rank_idx));
    if (get_env<int>("EP_BUFFER_DEBUG"))
        printf("New PCCL host communicator created (%d/%d)\n", rank_idx, num_ranks);
    return reinterpret_cast<int64_t>(comm);
}

void destroy_nccl_comm(const int64_t& pccl_comm) {
    PCCL_CHECK(pcclCommAbort(reinterpret_cast<pcclComm_t>(pccl_comm)));
    if (get_env<int>("EP_BUFFER_DEBUG"))
        printf("PCCL host communicator aborted\n");
}

std::tuple<int, int> get_physical_domain_size(const int64_t& pccl_comm) {
    const auto comm = reinterpret_cast<pcclComm_t>(pccl_comm);
    const int num_ranks = pcclTeamWorld(comm).nRanks, num_nvl_ranks = pcclTeamLsa(comm).nRanks;
    EP_HOST_ASSERT(num_ranks > 0 and num_nvl_ranks > 0 and num_ranks % num_nvl_ranks == 0);
    return {num_ranks / num_nvl_ranks, num_nvl_ranks};
}

std::tuple<int, int> get_logical_domain_size(const int64_t& pccl_comm, const bool& allow_hybrid_mode) {
    const auto [num_rdma_ranks, num_nvl_ranks] = get_physical_domain_size(pccl_comm);
    return {allow_hybrid_mode ? num_rdma_ranks : 1,
            allow_hybrid_mode ? num_nvl_ranks : num_rdma_ranks * num_nvl_ranks};
}

#if 0

std::tuple<int, int> get_gin_min_stride(const int64_t& pccl_comm) {
    const auto comm = reinterpret_cast<pcclComm_t>(pccl_comm);
    const int num_ranks = pcclTeamWorld(comm).nRanks;
    pcclCommProperties props = PCCL_COMM_PROPERTIES_INITIALIZER;
    PCCL_CHECK(pcclCommQueryProperties(comm, &props));
    const int stride = pcclTeamLsa(comm).nRanks;
    EP_HOST_ASSERT(stride > 0 and num_ranks % stride == 0);
    EP_HOST_ASSERT(stride == 1 or props.railedGinType != PCCL_GIN_TYPE_NONE);
    return {stride, num_ranks / stride};
}
#endif

Context::Context(const int64_t& pccl_comm,
                 const int& num_ranks, const int& rank_idx,
                 const int64_t& num_workspace_bytes,
                 const int64_t& num_gpu_buffer_bytes,
                 const int64_t& num_rdma_storage_bytes,
                 const bool& use_cpu_rdma_storage,
                 const bool& allow_hybrid_mode,
                 const std::optional<int>& sl_idx, const int& num_allocated_qps, const int& qp_depth,
                 const int& num_cpu_timeout_secs, const int& num_gpu_timeout_secs,
                 const bool& enable_lsa_multimem,
                 const std::shared_ptr<Context>& main_context):
    rank_idx(rank_idx), num_ranks(num_ranks),
    gin_min_stride(1),
    num_allocated_qps(num_allocated_qps),
    num_cpu_timeout_secs(num_cpu_timeout_secs),
    num_workspace_bytes(num_workspace_bytes),
    num_gpu_buffer_bytes(num_gpu_buffer_bytes),
    num_rdma_storage_bytes(num_rdma_storage_bytes),
    use_cpu_rdma_storage(use_cpu_rdma_storage) {
    EP_HOST_ASSERT(num_ranks > 0 and num_ranks <= kNumMaxRanks);
    EP_HOST_ASSERT(num_allocated_qps > 0 and num_allocated_qps <= kNumMaxQPs);
    EP_HOST_ASSERT(num_workspace_bytes > 0 and num_workspace_bytes % kNumAllocationAlignmentBytes == 0);
    EP_HOST_ASSERT(num_gpu_buffer_bytes >= 0 and num_gpu_buffer_bytes % kNumAllocationAlignmentBytes == 0);
    EP_HOST_ASSERT(num_rdma_storage_bytes >= 0 and num_rdma_storage_bytes % kNumAllocationAlignmentBytes == 0);
    const bool with_storage = num_rdma_storage_bytes > 0;
    EP_HOST_ASSERT((not with_storage or not use_cpu_rdma_storage) and
                   "PCCL DEFAULT Engram storage currently supports GPU memory only");
    EP_HOST_ASSERT((not with_storage or get_env("EP_DISABLE_GIN", 0) == 0) and
                   "PCCL DEFAULT Engram storage requires GIN");

    num_gpu_timeout_cycles = static_cast<int64_t>(num_gpu_timeout_secs) * runtime::get()->device.get_clock_rate();
    int pccl_runtime_version;
    PCCL_CHECK(pcclGetVersion(&pccl_runtime_version));
    if (get_env("EP_BUFFER_DEBUG", 0)) {
        printf("DeepEP initialized with PCCL version: %d.%d.%d (loaded library)\n",
               pccl_runtime_version / 1000, (pccl_runtime_version % 1000) / 100, pccl_runtime_version % 100);
    }

    // Reuse the PCCL communicator
    comm = reinterpret_cast<pcclComm_t>(pccl_comm);

    // Print number of allocated QPs
    if (get_env<int>("EP_BUFFER_DEBUG"))
        printf("EP PCCL device communicator has %d allocated QPs\n", num_allocated_qps);

    // Query props
    pcclCommProperties props = PCCL_COMM_PROPERTIES_INITIALIZER;
    PCCL_CHECK(pcclCommQueryProperties(comm, &props));
    // Each rank registers its own allocation in the DEFAULT storage window;
    // local peer storages are no longer merged.
    // Fetching an arbitrary world rank requires FULL GIN; reject before allocation
    // or registration when the capability is unavailable.
    EP_HOST_ASSERT((not with_storage or props.ginType == PCCL_GIN_TYPE_GDAKI) and
                   "PCCL DEFAULT Engram storage requires FULL GDAKI GIN; RAIL-only communicators are unsupported");
    const bool use_railed_gin = allow_hybrid_mode and not with_storage;
    // PPU has no multimem; when requested, bucket uses explicit
    // peer reduction/broadcast.
    const bool use_native_multimem = enable_lsa_multimem and backend::kHasNativeMultimem;
    EP_HOST_ASSERT((not use_native_multimem or props.multimemSupport) and
                   "PCCL multimem is unavailable");

    // Initialize PCCL device communicator
    pcclDevCommRequirements_t reqs = PCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.lsaMultimem = use_native_multimem;
    if ((num_ranks > 1 or with_storage) and get_env("EP_DISABLE_GIN", 0) == 0) {
        EP_HOST_ASSERT(
            (use_railed_gin ? props.railedGinType : props.ginType) != PCCL_GIN_TYPE_NONE and
            "PCCL GIN is unavailable. This is usually due to a network configuration issue, "
            "such as `allow_hybrid_mode=0` (disable direct RDMA kernels) in multi-plane network.");
        EP_HOST_ASSERT((use_railed_gin ? props.railedGinType : props.ginType) == PCCL_GIN_TYPE_GDAKI and
                       "DeepEP requires the PCCL GDAKI backend");
        reqs.ginContextCount = num_allocated_qps;
        reqs.ginExclusiveContexts = true;
        reqs.ginQueueDepth = qp_depth > 0 ? qp_depth : kDefaultQPDepth;

        // Customized RDMA barrier needs extra signals
        reqs.ginSignalCount = num_ranks + 2 * 2;
        reqs.ginConnectionType = use_railed_gin ? PCCL_GIN_CONNECTION_RAIL : PCCL_GIN_CONNECTION_FULL;

        // SL index
        if (std::getenv("EP_DEFAULT_RDMA_SL") != nullptr)
            reqs.ginTrafficClass = get_env<int>("EP_DEFAULT_RDMA_SL");
        if (sl_idx.has_value())
            reqs.ginTrafficClass = sl_idx.value();
        if (std::getenv("EP_OVERRIDE_RDMA_SL") != nullptr)
            reqs.ginTrafficClass = get_env<int>("EP_OVERRIDE_RDMA_SL");
    }
    // PCCL passes the device-comm structure by value; the current ABI
    // has no dynamically sized runtime-version structure.
    EP_HOST_ASSERT(PCCL_VERSION_CODE == pccl_runtime_version and
                   "PCCL compile-time and runtime versions must match; rebuild DeepEP for the loaded PCCL");
    PCCL_CHECK(pcclDevCommCreate(comm, &reqs, &dev_comm));
    if (get_env<int>("EP_BUFFER_DEBUG")) {
        printf("DeepEP rank %d: device communicator ready\n", rank_idx);
        fflush(stdout);
    }
    // Window/memory registration can fail due to device capability or
    // configuration; roll back all resources acquired so far.
    ScopeExit rollback([&]() noexcept {
        if (rdma_storage_windows_gpu != nullptr)
            symmetric::best_effort_release("window table free", [&] { return hggcFree(rdma_storage_windows_gpu); });
        for (auto storage_window : rdma_storage_windows) {
            if (storage_window != nullptr)
                symmetric::best_effort_release("storage window deregister", [&] { return pcclCommWindowDeregister(comm, storage_window); });
        }
        if (window != nullptr)
            symmetric::best_effort_release("main window deregister", [&] { return pcclCommWindowDeregister(comm, window); });
        symmetric::best_effort_release("device communicator destroy", [&] { return pcclDevCommDestroy(comm, &dev_comm); });
        symmetric_memory.reset();
    });

    // Now we know the NVLink domain size
    pcclTeam_t lsaTeam = pcclTeamLsa(comm);
    num_nvl_ranks = lsaTeam.nRanks, nvl_rank_idx = lsaTeam.rank;
    EP_HOST_ASSERT(num_nvl_ranks > 0);
    num_rdma_ranks = num_ranks / num_nvl_ranks, rdma_rank_idx = rank_idx / num_nvl_ranks;
    EP_HOST_ASSERT(num_rdma_ranks <= kNumMaxRDMARanks and num_nvl_ranks <= kNumMaxNVLRanks);
    EP_HOST_ASSERT(num_ranks % num_nvl_ranks == 0 and nvl_rank_idx == rank_idx % num_nvl_ranks);
    EP_HOST_ASSERT(rank_idx == rdma_rank_idx * num_nvl_ranks + nvl_rank_idx);

    // Calculate scaleout/up domain size
    if (allow_hybrid_mode) {
        num_scaleout_ranks = num_rdma_ranks, num_scaleup_ranks = num_nvl_ranks;
        scaleout_rank_idx = rdma_rank_idx, scaleup_rank_idx = nvl_rank_idx;
    } else {
        num_scaleout_ranks = 1, num_scaleup_ranks = num_ranks;
        scaleout_rank_idx = 0, scaleup_rank_idx = rank_idx;
    }
    EP_HOST_ASSERT(num_scaleout_ranks <= kNumMaxScaleoutRanks and num_scaleup_ranks <= kNumMaxScaleupRanks);
    is_scaleup_nvlink = num_scaleup_ranks == num_nvl_ranks;
    // Keep the logical-domain query semantics, but storage peers/window indices
    // always use world rank with stride 1.
    gin_min_stride = with_storage ? 1 : (allow_hybrid_mode ? num_nvl_ranks : 1);
    EP_HOST_ASSERT((not with_storage or not dev_comm.ginIsRailed) and
                   "PCCL DEFAULT Engram storage requires a FULL GIN device communicator");

    if (main_context == nullptr) {
#if 0
        symmetric_memory = symmetric::alloc(
            math::checked_add(num_workspace_bytes, num_gpu_buffer_bytes), num_rdma_storage_bytes,
            use_cpu_rdma_storage,
            allow_hybrid_mode, gin_min_stride, rank_idx / gin_min_stride,
            shared_comm);
#endif
        symmetric_memory = symmetric::alloc(
            math::checked_add(num_workspace_bytes, num_gpu_buffer_bytes), num_rdma_storage_bytes);
    } else {
        EP_HOST_ASSERT(not main_context->finalized);
        EP_HOST_ASSERT(main_context->num_workspace_bytes == num_workspace_bytes and
                       main_context->num_gpu_buffer_bytes == num_gpu_buffer_bytes and
                       main_context->num_rdma_storage_bytes == num_rdma_storage_bytes and
                       main_context->use_cpu_rdma_storage == use_cpu_rdma_storage);
        symmetric_memory = main_context->symmetric_memory;
    }
    if (get_env<int>("EP_BUFFER_DEBUG")) {
        printf("DeepEP rank %d: symmetric memory ready\n", rank_idx);
        fflush(stdout);
    }
    // Create window
    // NOTES: `pcclCommWindowRegister` is collective: it internally calls bootstrapBarrier
    // across all ranks, so no explicit barrier is needed after this call.
    raw_window_ptr = this->symmetric_memory->ptr;
    const int main_window_flags = with_storage ? PCCL_WIN_DEFAULT : PCCL_WIN_STRICT_ORDERING;
    PCCL_CHECK(pcclCommWindowRegister(comm, raw_window_ptr, symmetric_memory->num_sym_bytes, &window, main_window_flags));
    if (get_env<int>("EP_BUFFER_DEBUG")) {
        printf("DeepEP rank %d: main window ready\n", rank_idx);
        fflush(stdout);
    }
    PCCL_CHECK(pcclGetLsaDevicePointer(window, 0, nvl_rank_idx, &workspace));
    buffer = math::advance_ptr(workspace, num_workspace_bytes);
    if (use_native_multimem)
        PCCL_CHECK(pcclGetLsaMultimemDevicePointer(window, num_workspace_bytes, &buffer_multimem));
    if (main_context == nullptr)
        HGGC_RUNTIME_CHECK(hggcMemset(workspace, 0, num_workspace_bytes));

#if 0
#ifndef PCCL_WIN_GIN_ONLY
    EP_HOST_ASSERT((num_rdma_storage_bytes == 0 or (gin_min_stride == 1 and num_rdma_ranks == 1)) and
                   "RDMA storage across LSA domains requires PCCL_WIN_GIN_ONLY window registration");
#endif
    if (num_rdma_storage_bytes > 0) {
        auto* storage_base_ptr = math::advance_ptr(symmetric_memory->ptr, symmetric_memory->num_sym_bytes);
        const auto storage_stride_bytes = symmetric_memory->rdma_storage_stride_bytes;
        EP_HOST_ASSERT(storage_stride_bytes >= num_rdma_storage_bytes);
        local_rdma_storage_ptr = math::advance_ptr(
            storage_base_ptr, (rank_idx % gin_min_stride) * storage_stride_bytes);
        rdma_storage_windows.resize(gin_min_stride, nullptr);
#ifdef PCCL_WIN_GIN_ONLY
        constexpr int storage_window_flags = PCCL_WIN_GIN_ONLY;
#else
        constexpr int storage_window_flags = PCCL_WIN_STRICT_ORDERING;
#endif
        for (int i = 0; i < gin_min_stride; ++ i) {
            auto* storage_ptr = math::advance_ptr(storage_base_ptr, i * storage_stride_bytes);
            PCCL_CHECK(pcclCommWindowRegister(
                comm, storage_ptr, num_rdma_storage_bytes,
                &rdma_storage_windows[i], storage_window_flags));
            if (get_env<int>("EP_BUFFER_DEBUG")) {
                printf("DeepEP rank %d: storage window %d ready\n", rank_idx, i);
                fflush(stdout);
            }
        }
        HGGC_RUNTIME_CHECK(hggcMalloc(reinterpret_cast<void**>(&rdma_storage_windows_gpu), sizeof(pcclWindow_t) * gin_min_stride));
        HGGC_RUNTIME_CHECK(hggcMemcpy(
            rdma_storage_windows_gpu, rdma_storage_windows.data(),
            sizeof(pcclWindow_t) * gin_min_stride, hggcMemcpyHostToDevice));
    }
#endif
    if (with_storage) {
        local_rdma_storage_ptr = symmetric_memory->storage_ptr;
        EP_HOST_ASSERT(local_rdma_storage_ptr != nullptr);
        rdma_storage_windows.resize(1, nullptr);
        PCCL_CHECK(pcclCommWindowRegister(
            comm, local_rdma_storage_ptr, num_rdma_storage_bytes,
            &rdma_storage_windows[0], PCCL_WIN_DEFAULT));
        if (get_env<int>("EP_BUFFER_DEBUG")) {
            printf("DeepEP rank %d: DEFAULT storage window ready (FULL GIN)\n", rank_idx);
            fflush(stdout);
        }

        HGGC_RUNTIME_CHECK(hggcMalloc(reinterpret_cast<void**>(&rdma_storage_windows_gpu), sizeof(pcclWindow_t)));
        HGGC_RUNTIME_CHECK(hggcMemcpy(
            rdma_storage_windows_gpu, rdma_storage_windows.data(),
            sizeof(pcclWindow_t), hggcMemcpyHostToDevice));
    }
    rollback.release();
}

void* Context::get_sym_ptr(void* ptr, const int& dst_nvl_rank_idx) const {
    EP_HOST_ASSERT(dst_nvl_rank_idx >= 0 and dst_nvl_rank_idx < num_nvl_ranks);
    void* dst_ptr = nullptr;
    const auto offset = static_cast<uint8_t*>(ptr) - static_cast<uint8_t*>(workspace);
    PCCL_CHECK(pcclGetLsaDevicePointer(window, offset, dst_nvl_rank_idx, &dst_ptr));
    return dst_ptr;
}

std::tuple<int, int> Context::get_physical_domain_size() const {
    EP_HOST_ASSERT(not finalized);
    return {num_rdma_ranks, num_nvl_ranks};
}

std::tuple<int, int> Context::get_logical_domain_size() const {
    EP_HOST_ASSERT(not finalized);
    return {num_scaleout_ranks, num_scaleup_ranks};
}

void Context::rollback() noexcept {
    if (finalized)
        return;
    if (rdma_storage_windows_gpu != nullptr) {
        symmetric::best_effort_release("window table free", [&] { return hggcFree(rdma_storage_windows_gpu); });
        rdma_storage_windows_gpu = nullptr;
    }
    for (auto& storage_window: rdma_storage_windows) {
        if (storage_window != nullptr) {
            symmetric::best_effort_release("storage window deregister", [&] {
                return pcclCommWindowDeregister(comm, storage_window);
            });
            storage_window = nullptr;
        }
    }
    rdma_storage_windows.clear();
    local_rdma_storage_ptr = nullptr;

    if (window != nullptr) {
        symmetric::best_effort_release("main window deregister", [&] {
            return pcclCommWindowDeregister(comm, window);
        });
        window = nullptr;
    }
    symmetric_memory.reset();
    raw_window_ptr = nullptr;
    workspace = buffer = buffer_multimem = nullptr;
    barrier_signals = nullptr;
    symmetric::best_effort_release("device communicator destroy", [&] {
        return pcclDevCommDestroy(comm, &dev_comm);
    });
    finalized = true;
}

void Context::finalize() {
    EP_HOST_ASSERT(not finalized);
    if (rdma_storage_windows_gpu != nullptr) {
        HGGC_RUNTIME_CHECK(hggcFree(rdma_storage_windows_gpu));
        rdma_storage_windows_gpu = nullptr;
    }
    for (auto& storage_window: rdma_storage_windows) {
        if (storage_window != nullptr) {
            PCCL_CHECK(pcclCommWindowDeregister(comm, storage_window));
            storage_window = nullptr;
        }
    }
    rdma_storage_windows.clear();
    local_rdma_storage_ptr = nullptr;

    // Deregister window
    if (window != nullptr) {
        PCCL_CHECK(pcclCommWindowDeregister(comm, window));
        window = nullptr;
    }
    symmetric_memory.reset();

    // Barrier can no longer be used
    barrier_signals = nullptr;

    // Destroy device communicator
    PCCL_CHECK(pcclDevCommDestroy(comm, &dev_comm));
    finalized = true;
}

}  // namespace deep_ep::comm
