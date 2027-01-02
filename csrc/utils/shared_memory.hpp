#pragma once

#include <cstring>
#include <vector>
#include <hggc.h>
#include <hggc_runtime.h>
#include <deep_ep/common/exception.cuh>

// #include "lazy_driver.hpp"

namespace deep_ep::shared_memory {

union MemHandleInner {
    hggcIpcMemHandle_t hggc_ipc_mem_handle;
    HGmemFabricHandle hg_mem_fabric_handle;
};

struct MemHandle {
    MemHandleInner inner;
    size_t size;
};

constexpr size_t HANDLE_SIZE = sizeof(MemHandle);

class SharedMemoryAllocator {
public:
    SharedMemoryAllocator(bool use_fabric);
    void malloc(void** ptr, size_t size);
    void free(void* ptr);
    void get_mem_handle(MemHandle* mem_handle, void* ptr);
    void open_mem_handle(void** ptr, MemHandle* mem_handle);
    void close_mem_handle(void* ptr);

private:
    bool use_fabric;
};

void hg_mem_set_access_all(void* ptr, size_t size) {
    int device_count;
    HGGC_CHECK(hggcGetDeviceCount(&device_count));

    HGmemAccessDesc access_desc[device_count];
    for (int idx = 0; idx < device_count; ++idx) {
        access_desc[idx].location.type = HG_MEM_LOCATION_TYPE_DEVICE;
        access_desc[idx].location.id = idx;
        access_desc[idx].flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }

    HG_CHECK(hgMemSetAccess((HGdeviceptr)ptr, size, access_desc, device_count));
}

void hg_mem_free(void* ptr) {
    HGmemGenericAllocationHandle handle;
    HG_CHECK(hgMemRetainAllocationHandle(&handle, ptr));

    size_t size = 0;
    HG_CHECK(hgMemGetAddressRange(NULL, &size, (HGdeviceptr)ptr));

    HG_CHECK(hgMemUnmap((HGdeviceptr)ptr, size));
    HG_CHECK(hgMemAddressFree((HGdeviceptr)ptr, size));
    HG_CHECK(hgMemRelease(handle));
}

size_t get_size_align_to_granularity(size_t size_raw, size_t granularity) {
    size_t size = (size_raw + granularity - 1) & ~(granularity - 1);
    if (size == 0)
        size = granularity;
    return size;
}
SharedMemoryAllocator::SharedMemoryAllocator(bool use_fabric) : use_fabric(use_fabric) {}

void SharedMemoryAllocator::malloc(void** ptr, size_t size_raw) {
    if (use_fabric) {
        HGdevice device;
        HG_CHECK(hgCtxGetDevice(&device));

        HGmemAllocationProp prop = {};
        prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
        prop.requestedHandleTypes = HG_MEM_HANDLE_TYPE_FABRIC;
        prop.location.id = device;

        size_t granularity = 0;
        HG_CHECK(hgMemGetAllocationGranularity(&granularity, &prop, HG_MEM_ALLOC_GRANULARITY_MINIMUM));

        size_t size = get_size_align_to_granularity(size_raw, granularity);

        HGmemGenericAllocationHandle handle;
        HG_CHECK(hgMemCreate(&handle, size, &prop, 0));

        HG_CHECK(hgMemAddressReserve((HGdeviceptr*)ptr, size, granularity, 0, 0));
        HG_CHECK(hgMemMap((HGdeviceptr)*ptr, size, 0, handle, 0));
        HG_CHECK(hgMemRelease(handle));
        hg_mem_set_access_all(*ptr, size);
    } else {
        HGGC_CHECK(hggcMalloc(ptr, size_raw));
    }
}

void SharedMemoryAllocator::free(void* ptr) {
    if (use_fabric) {
        hg_mem_free(ptr);
    } else {
        HGGC_CHECK(hggcFree(ptr));
    }
}

void SharedMemoryAllocator::get_mem_handle(MemHandle* mem_handle, void* ptr) {
    size_t size = 0;
    HG_CHECK(hgMemGetAddressRange(NULL, &size, (HGdeviceptr)ptr));

    mem_handle->size = size;

    if (use_fabric) {
        HGmemGenericAllocationHandle handle;
        HG_CHECK(hgMemRetainAllocationHandle(&handle, ptr));

        HG_CHECK(hgMemExportToShareableHandle(&mem_handle->inner.hg_mem_fabric_handle, handle, HG_MEM_HANDLE_TYPE_FABRIC, 0));
        HG_CHECK(hgMemRelease(handle));
    } else {
        HGGC_CHECK(hggcIpcGetMemHandle(&mem_handle->inner.hggc_ipc_mem_handle, ptr));
    }
}

void SharedMemoryAllocator::open_mem_handle(void** ptr, MemHandle* mem_handle) {
    if (use_fabric) {
        size_t size = mem_handle->size;

        HGmemGenericAllocationHandle handle;
        HG_CHECK(hgMemImportFromShareableHandle(&handle, &mem_handle->inner.hg_mem_fabric_handle, HG_MEM_HANDLE_TYPE_FABRIC));

        HG_CHECK(hgMemAddressReserve((HGdeviceptr*)ptr, size, 0, 0, 0));
        HG_CHECK(hgMemMap((HGdeviceptr)*ptr, size, 0, handle, 0));
        HG_CHECK(hgMemRelease(handle));
        hg_mem_set_access_all(*ptr, size);
    } else {
        HGGC_CHECK(hggcIpcOpenMemHandle(ptr, mem_handle->inner.hggc_ipc_mem_handle, hggcIpcMemLazyEnablePeerAccess));
    }
}

void SharedMemoryAllocator::close_mem_handle(void* ptr) {
    if (use_fabric) {
        hg_mem_free(ptr);
    } else {
        HGGC_CHECK(hggcIpcCloseMemHandle(ptr));
    }
}

// Lightweight RAII probe for verifying cross-node HG_MEM_HANDLE_TYPE_FABRIC
// reachability without relying on HGML metadata or initializing sailSHMEM.
class FabricProbe {
public:
    FabricProbe() = default;
    ~FabricProbe() { release(); }

    FabricProbe(const FabricProbe&) = delete;
    FabricProbe& operator=(const FabricProbe&) = delete;

    static bool try_set_access_all(HGdeviceptr ptr, size_t size) {
        int device_count = 0;
        if (hggcGetDeviceCount(&device_count) != hggcSuccess or device_count <= 0)
            return false;
        std::vector<HGmemAccessDesc> access_desc(device_count);
        for (int idx = 0; idx < device_count; ++idx) {
            access_desc[idx].location.type = HG_MEM_LOCATION_TYPE_DEVICE;
            access_desc[idx].location.id = idx;
            access_desc[idx].flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }
        return hgMemSetAccess(ptr, size, access_desc.data(), device_count) == HGGC_SUCCESS;
    }

    bool init() {
        release();
        // Ensure the primary HGGC context is active on the current device.
        (void)hggcFree(nullptr);

        HGdevice device = 0;
        if (hgCtxGetDevice(&device) != HGGC_SUCCESS) {
            (void)hggcGetLastError();
            return false;
        }

        int fabric_supported = 0;
        if (hgDeviceGetAttribute(&fabric_supported,
                                 HG_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
                                 device) != HGGC_SUCCESS or not fabric_supported) {
            (void)hggcGetLastError();
            return false;
        }

        HGmemAllocationProp prop = {};
        prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
        prop.requestedHandleTypes = HG_MEM_HANDLE_TYPE_FABRIC;
        prop.location.id = device;

        size_t granularity = 0;
        if (hgMemGetAllocationGranularity(&granularity, &prop,
                                          HG_MEM_ALLOC_GRANULARITY_MINIMUM) != HGGC_SUCCESS or
            granularity == 0) {
            (void)hggcGetLastError();
            return false;
        }

        HGmemGenericAllocationHandle handle = 0;
        if (hgMemCreate(&handle, granularity, &prop, 0) != HGGC_SUCCESS) {
            (void)hggcGetLastError();
            return false;
        }

        HGdeviceptr ptr = 0;
        if (hgMemAddressReserve(&ptr, granularity, granularity, 0, 0) != HGGC_SUCCESS) {
            hgMemRelease(handle);
            (void)hggcGetLastError();
            return false;
        }
        if (hgMemMap(ptr, granularity, 0, handle, 0) != HGGC_SUCCESS) {
            hgMemAddressFree(ptr, granularity);
            hgMemRelease(handle);
            (void)hggcGetLastError();
            return false;
        }

        if (not try_set_access_all(ptr, granularity)) {
            hgMemUnmap(ptr, granularity);
            hgMemAddressFree(ptr, granularity);
            hgMemRelease(handle);
            (void)hggcGetLastError();
            return false;
        }

        HGmemFabricHandle fh = {};
        if (hgMemExportToShareableHandle(&fh, handle, HG_MEM_HANDLE_TYPE_FABRIC, 0) != HGGC_SUCCESS) {
            hgMemUnmap(ptr, granularity);
            hgMemAddressFree(ptr, granularity);
            hgMemRelease(handle);
            (void)hggcGetLastError();
            return false;
        }

        alloc_handle_ = handle;
        ptr_ = ptr;
        size_ = granularity;
        fabric_handle_ = fh;
        valid_ = true;
        return true;
    }

    void release() {
        if (not valid_)
            return;
        hgMemUnmap(ptr_, size_);
        hgMemAddressFree(ptr_, size_);
        hgMemRelease(alloc_handle_);
        alloc_handle_ = 0;
        ptr_ = 0;
        size_ = 0;
        valid_ = false;
    }

    bool is_valid() const { return valid_; }
    size_t size() const { return size_; }
    const HGmemFabricHandle& fabric_handle() const { return fabric_handle_; }

    // Attempt to import, map, and grant all-local-device access (matching `hg_mem_set_access_all`)
    // to a peer's Fabric handle. Returns false cleanly without poisoning the HGGC context if unreachable.
    static bool try_import(const void* handle_data, size_t handle_len, size_t size) {
        if (handle_data == nullptr or handle_len != sizeof(HGmemFabricHandle) or size == 0)
            return false;

        (void)hggcFree(nullptr);

        HGmemFabricHandle fh = {};
        std::memcpy(&fh, handle_data, sizeof(HGmemFabricHandle));

        HGmemGenericAllocationHandle handle = 0;
        if (hgMemImportFromShareableHandle(&handle, &fh, HG_MEM_HANDLE_TYPE_FABRIC) != HGGC_SUCCESS) {
            (void)hggcGetLastError();
            return false;
        }

        HGdeviceptr ptr = 0;
        bool ok = false;
        if (hgMemAddressReserve(&ptr, size, 0, 0, 0) == HGGC_SUCCESS) {
            if (hgMemMap(ptr, size, 0, handle, 0) == HGGC_SUCCESS) {
                ok = try_set_access_all(ptr, size);
                hgMemUnmap(ptr, size);
            }
            hgMemAddressFree(ptr, size);
        }
        hgMemRelease(handle);
        (void)hggcGetLastError();
        return ok;
    }

private:
    HGmemGenericAllocationHandle alloc_handle_ = 0;
    HGdeviceptr ptr_ = 0;
    size_t size_ = 0;
    HGmemFabricHandle fabric_handle_ = {};
    bool valid_ = false;
};

}  // namespace deep_ep::shared_memory
