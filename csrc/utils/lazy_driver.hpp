#pragma once

#include <hggc.h>
#include <dlfcn.h>
#include <utility>

#include <deep_ep/common/exception.cuh>

namespace deep_ep {

// Lazy loading all driver symbols
static void* get_driver_handle() {
    static void* const handle = []() {
        void* library = dlopen("libhg_wrapper.so", RTLD_LAZY | RTLD_LOCAL);
        EP_HOST_ASSERT(library != nullptr and "Failed to load HGGC driver `libhg_wrapper.so`");
        return library;
    }();
    return handle;
}

// Macro to define wrapper functions named `lazy_{API name}`
#define DECL_LAZY_HGGC_DRIVER_FUNCTION(name) \
template <typename... Args> \
static auto lazy_##name(Args&&... args) -> decltype(name(args...)) { \
    using FuncType = decltype(&name); \
    static const FuncType func = []() { \
        const auto symbol = reinterpret_cast<FuncType>(dlsym(get_driver_handle(), #name)); \
        EP_HOST_ASSERT(symbol != nullptr and "Failed to load HGGC driver API"); \
        return symbol; \
    }(); \
    return func(std::forward<decltype(args)>(args)...); \
}

DECL_LAZY_HGGC_DRIVER_FUNCTION(hgDeviceGet);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgDeviceGetAttribute);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgGetErrorName);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgGetErrorString);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgFuncSetAttribute);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgModuleLoad);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgModuleUnload);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgModuleGetFunction);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgLaunchKernelEx);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgMemSetAccess);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgMemRetainAllocationHandle);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgMemGetAddressRange_v2);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgMemAddressReserve);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgMemAddressFree);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgMemMap);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgMemUnmap);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgMemCreate);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgMemRelease);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgCtxGetDevice);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgMemImportFromShareableHandle);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgMemExportToShareableHandle);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgMemGetAllocationGranularity);
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgStreamBatchMemOp);

}  // namespace deep_ep
