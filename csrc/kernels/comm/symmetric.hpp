#pragma once

#include <hggc.h>
#include <pccl.h>

#include <memory>
#include <algorithm>
#include <limits>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>

#include "../../utils/lazy_driver.hpp"
#include "../../utils/system.hpp"

namespace deep_ep::symmetric {

// Rollback and destruction must release the remaining resources; never overwrite
// the original exception with a second one.
template <typename Release>
static void best_effort_release(const char* operation, Release&& release) noexcept {
    try {
        const int error = static_cast<int>(release());
        if (error != 0)
            std::fprintf(stderr, "DeepEP cleanup failed: %s (%d)\n", operation, error);
    } catch (...) {
        std::fprintf(stderr, "DeepEP cleanup threw: %s\n", operation);
    }
}

using shared_handle_t = std::pair<int, int>;
using shared_comm_t = std::vector<shared_handle_t>;

class SymmetricMemory {
public:
    void* ptr = nullptr;
    int64_t num_sym_bytes = 0;
    int64_t rdma_storage_stride_bytes = 0;
    void* storage_ptr = nullptr;

    virtual ~SymmetricMemory() noexcept(0) = default;
};

// Wraps pcclMemAlloc/pcclMemFree (pure GPU, current default)
class GPUSymmetricMemory final : public SymmetricMemory {
    void cleanup() noexcept {
        if (storage_ptr != nullptr) {
            best_effort_release("storage pcclMemFree", [&] { return pcclMemFree(storage_ptr); });
            storage_ptr = nullptr;
        }
        if (ptr != nullptr) {
            best_effort_release("pcclMemFree", [&] { return pcclMemFree(ptr); });
            ptr = nullptr;
        }
    }

public:
    explicit GPUSymmetricMemory(const int64_t& num_sym_bytes, const int64_t& num_storage_bytes = 0) {
        EP_HOST_ASSERT(num_sym_bytes > 0 and num_sym_bytes % kNumAllocationAlignmentBytes == 0);
        EP_HOST_ASSERT(num_storage_bytes >= 0 and num_storage_bytes % kNumAllocationAlignmentBytes == 0);
        ScopeExit rollback([&]() noexcept { cleanup(); });
        PCCL_CHECK(pcclMemAlloc(&ptr, num_sym_bytes));
        EP_HOST_ASSERT(reinterpret_cast<uint64_t>(ptr) % kNumAllocationAlignmentBytes == 0);
        // Each rank owns a native PCCL storage allocation; all peer mapping is
        // handled by window registration.
        if (num_storage_bytes > 0)
            PCCL_CHECK(pcclMemAlloc(&storage_ptr, num_storage_bytes));
        this->num_sym_bytes = num_sym_bytes;
        rollback.release();
    }

    ~GPUSymmetricMemory() noexcept override { cleanup(); }
};

#if 0

struct DeviceContext {
    int device_idx;
    HGdevice device;
    int numa_idx;

    DeviceContext() {
        HGGC_RUNTIME_CHECK(hggcGetDevice(&device_idx));
        HGGC_DRIVER_CHECK(lazy_hgDeviceGet(&device, device_idx));
        HGGC_DRIVER_CHECK(lazy_hgDeviceGetAttribute(&numa_idx, HG_DEVICE_ATTRIBUTE_HOST_NUMA_ID, device));
    }

    HGmemAllocationProp gpu_alloc_prop(const bool& skip_fabric = false) const {
        return build_alloc_prop(HG_MEM_LOCATION_TYPE_DEVICE, device_idx, skip_fabric);
    }

    HGmemAllocationProp cpu_alloc_prop(const bool& skip_fabric = false) const {
        return build_alloc_prop(HG_MEM_LOCATION_TYPE_HOST_NUMA, numa_idx, skip_fabric);
    }

private:
    HGmemAllocationProp build_alloc_prop(const HGmemLocationType& location_type, const int& location_idx, const bool& skip_fabric = false) const {
        HGmemAllocationProp prop = {};
        prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = location_type;
        prop.location.id = location_idx;

        int requested_handle_types = HG_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        int flag = 0;
#if HGGCRT_VERSION >= 13000
        if (not skip_fabric) {
            HGGC_DRIVER_CHECK(lazy_hgDeviceGetAttribute(&flag, HG_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, device));
            if (flag)
                requested_handle_types |= HG_MEM_HANDLE_TYPE_FABRIC;
        }
#endif
        prop.requestedHandleTypes = static_cast<HGmemAllocationHandleType>(requested_handle_types);

        if (location_type == HG_MEM_LOCATION_TYPE_DEVICE) {
            flag = 0;
#if HGGCRT_VERSION >= 13000
            HGGC_DRIVER_CHECK(lazy_hgDeviceGetAttribute(&flag, HG_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_HGGC_VMM_SUPPORTED, device));
#else
            HGGC_DRIVER_CHECK(lazy_hgDeviceGetAttribute(&flag, HG_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED, device));
#endif
            EP_HOST_ASSERT(flag and "GPUDirect RDMA with HGGC VMM is not supported on this device");
            prop.allocFlags.gpuDirectRDMACapable = 1;
        }

        return prop;
    }
};

static int64_t get_allocation_granularity(const HGmemAllocationProp& prop) {
    size_t num_bytes = 0;
    HGGC_DRIVER_CHECK(lazy_hgMemGetAllocationGranularity(
        &num_bytes, &prop, HG_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    EP_HOST_ASSERT(num_bytes > 0 and num_bytes <= static_cast<size_t>(std::numeric_limits<int64_t>::max()));
    return static_cast<int64_t>(num_bytes);
}

// Try hgMemCreate with FABRIC fallback (mirrors pcclMemAlloc logic)
static void cumem_create_with_fallback(HGmemGenericAllocationHandle* handle,
                                       const int64_t& num_bytes, HGmemAllocationProp* prop) {
    if (prop->requestedHandleTypes & HG_MEM_HANDLE_TYPE_FABRIC) {
        HGresult err = lazy_hgMemCreate(handle, num_bytes, prop, 0);
        if (err == HGGC_ERROR_NOT_PERMITTED or err == HGGC_ERROR_NOT_SUPPORTED) {
            prop->requestedHandleTypes = static_cast<HGmemAllocationHandleType>(
                prop->requestedHandleTypes & ~HG_MEM_HANDLE_TYPE_FABRIC);
            HGGC_DRIVER_CHECK(lazy_hgMemCreate(handle, num_bytes, prop, 0));
        } else {
            HGGC_DRIVER_CHECK(err);
        }
    } else {
        HGGC_DRIVER_CHECK(lazy_hgMemCreate(handle, num_bytes, prop, 0));
    }
}

// Set read/write access for local GPU, and optionally a NUMA node
static void set_access(const HGdeviceptr& addr, const int64_t& num_bytes,
                       const int& device_idx, const int& numa_idx = -1) {
    const bool with_cpu = (numa_idx >= 0);
    HGmemAccessDesc desc[2];
    desc[0].location.type = HG_MEM_LOCATION_TYPE_DEVICE;
    desc[0].location.id = device_idx;
    desc[0].flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (with_cpu) {
        desc[1].location.type = HG_MEM_LOCATION_TYPE_HOST_NUMA;
        desc[1].location.id = numa_idx;
        desc[1].flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    HGGC_DRIVER_CHECK(lazy_hgMemSetAccess(addr, num_bytes, desc, with_cpu ? 2 : 1));
}

// GPU main allocation plus a separately backed CPU/GPU storage via HGGC Driver API.
// The two physical handles share one contiguous VA range.
class ElasticSymmetricMemory : public SymmetricMemory {
    int64_t num_allocated_bytes = 0;
    HGmemGenericAllocationHandle gpu_handle = {};
    HGmemGenericAllocationHandle storage_handle = {};
    bool gpu_mapped = false, storage_mapped = false;

    void cleanup() noexcept {
        if (ptr == nullptr)
            return;
        const auto addr = static_cast<HGdeviceptr>(reinterpret_cast<uintptr_t>(ptr));
        if (storage_mapped)
            best_effort_release("storage unmap", [&] {
                return lazy_hgMemUnmap(addr + num_sym_bytes, rdma_storage_stride_bytes);
            });
        if (gpu_mapped)
            best_effort_release("GPU unmap", [&] { return lazy_hgMemUnmap(addr, num_sym_bytes); });
        if (storage_handle != 0)
            best_effort_release("storage release", [&] { return lazy_hgMemRelease(storage_handle); });
        if (gpu_handle != 0)
            best_effort_release("GPU release", [&] { return lazy_hgMemRelease(gpu_handle); });
        best_effort_release("VA free", [&] { return lazy_hgMemAddressFree(addr, num_allocated_bytes); });
        ptr = nullptr;
    }

public:
    ElasticSymmetricMemory(const int64_t& num_sym_bytes, const int64_t& num_rdma_storage_bytes,
                           const bool& use_cpu_rdma_storage) {
        EP_HOST_ASSERT(num_sym_bytes > 0 and num_sym_bytes % kNumAllocationAlignmentBytes == 0);
        EP_HOST_ASSERT(num_rdma_storage_bytes > 0 and num_rdma_storage_bytes % kNumAllocationAlignmentBytes == 0);
        DeviceContext ctx;
        auto gpu_prop = ctx.gpu_alloc_prop();
        auto storage_prop = use_cpu_rdma_storage ? ctx.cpu_alloc_prop(true) : ctx.gpu_alloc_prop(true);
        const auto allocation_alignment = std::max(get_allocation_granularity(gpu_prop),
                                                   get_allocation_granularity(storage_prop));
        this->num_sym_bytes = math::checked_align(num_sym_bytes, allocation_alignment);
        rdma_storage_stride_bytes = math::checked_align(num_rdma_storage_bytes, allocation_alignment);
        num_allocated_bytes = math::checked_add(this->num_sym_bytes, rdma_storage_stride_bytes);

        // Reserve VA and map segments
        HGdeviceptr addr;
        HGGC_DRIVER_CHECK(lazy_hgMemAddressReserve(&addr, num_allocated_bytes, allocation_alignment, 0, 0));
        this->ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(addr));
        ScopeExit rollback([&]() noexcept { cleanup(); });

        cumem_create_with_fallback(&gpu_handle, this->num_sym_bytes, &gpu_prop);
        HGGC_DRIVER_CHECK(lazy_hgMemMap(addr, this->num_sym_bytes, 0, gpu_handle, 0));
        gpu_mapped = true;

        cumem_create_with_fallback(&storage_handle, rdma_storage_stride_bytes, &storage_prop);
        HGGC_DRIVER_CHECK(lazy_hgMemMap(
            addr + this->num_sym_bytes, rdma_storage_stride_bytes, 0, storage_handle, 0));
        storage_mapped = true;

        if (use_cpu_rdma_storage) {
            set_access(addr, this->num_sym_bytes, ctx.device_idx);
            set_access(addr + this->num_sym_bytes, rdma_storage_stride_bytes,
                       ctx.device_idx, ctx.numa_idx);
        } else {
            set_access(addr, num_allocated_bytes, ctx.device_idx);
        }

        EP_HOST_ASSERT(reinterpret_cast<uint64_t>(ptr) % allocation_alignment == 0);
        rollback.release();
    }

    ~ElasticSymmetricMemory() noexcept override { cleanup(); }
};

// Maps the RDMA storage shards exported by intra-node ranks contiguously after the main symmetric-memory segment.
class HybridElasticSymmetricMemory final : public SymmetricMemory {
    int num_scaleup_ranks;
    int64_t num_mapped_bytes = 0;
    HGmemGenericAllocationHandle gpu_handle = {};
    std::vector<HGmemGenericAllocationHandle> storage_handles;
    std::vector<int> local_export_fds;
    bool gpu_mapped = false;
    int num_mapped_storage = 0;

    void cleanup() noexcept {
        if (ptr == nullptr)
            return;
        const auto addr = static_cast<HGdeviceptr>(reinterpret_cast<uintptr_t>(ptr));
        for (int i = num_mapped_storage - 1; i >= 0; --i)
            best_effort_release("shared storage unmap", [&] {
                return lazy_hgMemUnmap(addr + num_sym_bytes + i * rdma_storage_stride_bytes,
                                       rdma_storage_stride_bytes);
            });
        if (gpu_mapped)
            best_effort_release("shared GPU unmap", [&] { return lazy_hgMemUnmap(addr, num_sym_bytes); });
        for (const auto handle : storage_handles) {
            if (handle != 0)
                best_effort_release("shared storage release", [&] { return lazy_hgMemRelease(handle); });
        }
        if (gpu_handle != 0)
            best_effort_release("shared GPU release", [&] { return lazy_hgMemRelease(gpu_handle); });
        for (const auto fd: local_export_fds) {
            if (fd >= 0)
                close(fd);
        }
        local_export_fds.clear();
        best_effort_release("shared VA free", [&] {
            return lazy_hgMemAddressFree(addr, num_mapped_bytes);
        });
        ptr = nullptr;
    }

public:
    HybridElasticSymmetricMemory(const shared_comm_t& shared_comm,
                                 const int64_t& num_sym_bytes, const int64_t& num_rdma_storage_bytes,
                                 const bool& use_cpu_rdma_storage,
                                 const int& num_scaleup_ranks, const int& scaleout_rank_idx):
        num_scaleup_ranks(num_scaleup_ranks) {
        EP_HOST_ASSERT(num_sym_bytes > 0 and num_sym_bytes % kNumAllocationAlignmentBytes == 0);
        EP_HOST_ASSERT(num_rdma_storage_bytes > 0 and num_rdma_storage_bytes % kNumAllocationAlignmentBytes == 0);
        EP_HOST_ASSERT(num_scaleup_ranks > 0 and num_scaleup_ranks <= kNumMaxNVLRanks and scaleout_rank_idx >= 0);
        EP_HOST_ASSERT(static_cast<int64_t>(num_scaleup_ranks) * (static_cast<int64_t>(scaleout_rank_idx) + 1) <=
                       static_cast<int64_t>(shared_comm.size()));
        storage_handles.resize(num_scaleup_ranks);

        DeviceContext ctx;
        auto gpu_prop = ctx.gpu_alloc_prop();
        auto storage_prop = use_cpu_rdma_storage ? ctx.cpu_alloc_prop(true) : ctx.gpu_alloc_prop(true);
        const auto allocation_alignment = std::max(get_allocation_granularity(gpu_prop),
                                                   get_allocation_granularity(storage_prop));
        this->num_sym_bytes = math::checked_align(num_sym_bytes, allocation_alignment);
        rdma_storage_stride_bytes = math::checked_align(num_rdma_storage_bytes, allocation_alignment);
        num_mapped_bytes = math::checked_add(this->num_sym_bytes,
            math::checked_mul(rdma_storage_stride_bytes, num_scaleup_ranks));

        // Reserve VA
        HGdeviceptr addr;
        HGGC_DRIVER_CHECK(lazy_hgMemAddressReserve(&addr, num_mapped_bytes, allocation_alignment, 0, 0));
        ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(addr));
        ScopeExit rollback([&]() noexcept { cleanup(); });
        EP_HOST_ASSERT(reinterpret_cast<uint64_t>(ptr) % allocation_alignment == 0);

        // Map GPU segment
        cumem_create_with_fallback(&gpu_handle, this->num_sym_bytes, &gpu_prop);
        HGGC_DRIVER_CHECK(lazy_hgMemMap(addr, this->num_sym_bytes, 0, gpu_handle, 0));
        gpu_mapped = true;

        // Import and map all intra-node storage segments. Python normally transfers each FD
        // with SCM_RIGHTS, so all relevant handles are already owned by this process.
        const auto local_pid = getpid();
        for (int i = 0; i < num_scaleup_ranks; ++i) {
            const auto [pid, fd] = shared_comm[num_scaleup_ranks * scaleout_rank_idx + i];
            if (pid == local_pid)
                local_export_fds.push_back(fd);
        }
        for (int i = 0; i < num_scaleup_ranks; ++ i) {
            auto [pid, fd] = shared_comm[num_scaleup_ranks * scaleout_rank_idx + i];
            EP_HOST_ASSERT(pid > 0 and fd >= 0);
            int local_fd = pid == local_pid ? fd : -1;
            if (pid != local_pid) {
                int pidfd = syscall(SYS_pidfd_open, pid, 0);
                if (pidfd >= 0) {
                    local_fd = syscall(SYS_pidfd_getfd, pidfd, fd, 0);
                    close(pidfd);
                }
                if (local_fd < 0) {
                    const auto proc_fd = fmt::format("/proc/{}/fd/{}", pid, fd);
                    local_fd = open(proc_fd.c_str(), O_RDWR | O_CLOEXEC);
                }
                EP_HOST_ASSERT(local_fd >= 0 and "Failed to duplicate a peer RDMA-storage file descriptor");
            }
            ScopeExit close_import_fd([&]() noexcept {
                if (pid != local_pid)
                    close(local_fd);
            });

            const auto offset = this->num_sym_bytes + i * rdma_storage_stride_bytes;
            HGGC_DRIVER_CHECK(lazy_hgMemImportFromShareableHandle(
                &storage_handles[i],
                reinterpret_cast<void*>(static_cast<uintptr_t>(local_fd)),
                HG_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
            HGGC_DRIVER_CHECK(lazy_hgMemMap(
                addr + offset, rdma_storage_stride_bytes, 0, storage_handles[i], 0));
            ++num_mapped_storage;
        }

        // Enable access
        if (use_cpu_rdma_storage) {
            set_access(addr, this->num_sym_bytes, ctx.device_idx);
            set_access(addr + this->num_sym_bytes, rdma_storage_stride_bytes * num_scaleup_ranks,
                       ctx.device_idx, ctx.numa_idx);
        } else {
            set_access(addr, num_mapped_bytes, ctx.device_idx);
        }
        rollback.release();
    }

    ~HybridElasticSymmetricMemory() noexcept override { cleanup(); }

    // Create a CPU/GPU storage segment and export its POSIX FD handle.
    // Returns (pid, fd) handle for cross-process sharing.
    static shared_handle_t create_shared_handle(const int64_t& num_bytes,
                                                const bool& use_cpu_rdma_storage) {
        EP_HOST_ASSERT(num_bytes > 0 and num_bytes % kNumAllocationAlignmentBytes == 0);

        DeviceContext ctx;
        auto gpu_prop = ctx.gpu_alloc_prop();
        auto prop = use_cpu_rdma_storage ? ctx.cpu_alloc_prop(true) : ctx.gpu_alloc_prop(true);
        const auto allocation_alignment = std::max(get_allocation_granularity(gpu_prop),
                                                   get_allocation_granularity(prop));
        const auto num_allocated_bytes = math::checked_align(num_bytes, allocation_alignment);

        HGmemGenericAllocationHandle handle = {};
        int fd = -1;
        ScopeExit rollback([&]() noexcept {
            if (fd >= 0)
                close(fd);
            if (handle != 0)
                best_effort_release("export allocation release", [&] { return lazy_hgMemRelease(handle); });
        });
        cumem_create_with_fallback(&handle, num_allocated_bytes, &prop);
        HGGC_DRIVER_CHECK(lazy_hgMemExportToShareableHandle(
            &fd, handle, HG_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));

        // Release the allocation handle -- the POSIX FD keeps the physical memory alive
        HGGC_DRIVER_CHECK(lazy_hgMemRelease(handle));
        handle = {};
        rollback.release();

        return {getpid(), fd};
    }
};

static std::shared_ptr<SymmetricMemory> alloc(const int64_t& num_sym_bytes,
                                              const int64_t& num_rdma_storage_bytes,
                                              const bool& use_cpu_rdma_storage,
                                              const bool& allow_hybrid_mode = false,
                                              const int& num_scaleup_ranks = 0, const int& scaleout_rank_idx = 0,
                                              const shared_comm_t& shared_comm = {}) {
    EP_HOST_ASSERT(num_sym_bytes > 0 and num_sym_bytes % kNumAllocationAlignmentBytes == 0);
    EP_HOST_ASSERT(num_rdma_storage_bytes >= 0 and num_rdma_storage_bytes % kNumAllocationAlignmentBytes == 0);

    std::shared_ptr<SymmetricMemory> result;
    if (num_rdma_storage_bytes > 0) {
        if (allow_hybrid_mode) {
            result = std::make_shared<HybridElasticSymmetricMemory>(
                shared_comm, num_sym_bytes, num_rdma_storage_bytes, use_cpu_rdma_storage,
                num_scaleup_ranks, scaleout_rank_idx);
        } else {
            result = std::make_shared<ElasticSymmetricMemory>(
                num_sym_bytes, num_rdma_storage_bytes, use_cpu_rdma_storage);
        }
    } else {
        result = std::make_shared<GPUSymmetricMemory>(num_sym_bytes);
    }

    // CPU registration capability is validated against actual PCCL properties by
    // Context; no version-specific environment switch is used.
    return result;
}
#endif

// DEFAULT workaround: create only this rank's native PCCL allocation.
static std::shared_ptr<SymmetricMemory> alloc(const int64_t& num_sym_bytes,
                                              const int64_t& num_rdma_storage_bytes = 0) {
    return std::make_shared<GPUSymmetricMemory>(num_sym_bytes, num_rdma_storage_bytes);
}

}  // namespace deep_ep::symmetric
