#pragma once

// Forcibly disable NDEBUG
#ifdef NDEBUG
#undef NDEBUG
#endif

#include <atomic>
#include <chrono>
#include <memory>
#include <limits>
#include <tuple>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDADataType.h>
#include <pybind11/functional.h>
#include <pybind11/pytypes.h>
#include <torch/python.h>

#include <hggc_runtime.h>
#include "kernels/legacy/api.cuh"
#include <deep_ep/legacy/common/configs.cuh>
#include <deep_ep/legacy/common/profiler.cuh>
#include "deep_ep/common/exception.cuh"

#include "hgml.h"
#include "../utils/event.hpp"
#include "../utils/shared_memory.hpp"
#include "../utils/system.hpp"
#include "../kernels/legacy/api.cuh"
#include "../kernels/legacy/backend.cuh"
#include "../kernels/backend/api.cuh"
#include "config.hpp"

#define MAX_RECORD_NUM 100

namespace deep_ep::legacy {

// Get current Compute Capability
int getHggcCompCap() {
    int hggcDev;
    if (hggcGetDevice(&hggcDev) != hggcSuccess) return 0;
    int ccMajor, ccMinor;
    if (hggcDeviceGetAttribute(&ccMajor, hggcDevAttrComputeCapabilityMajor, hggcDev) != hggcSuccess) return 0;
    if (hggcDeviceGetAttribute(&ccMinor, hggcDevAttrComputeCapabilityMinor, hggcDev) != hggcSuccess) return 0;
    return ccMajor * 10 + ccMinor;
}

struct Buffer {
    // NOTES: this only sizes the fixed per-peer arrays below; the intranode kernels
    // are instantiated per rank count (see `RankWarpTiling` in legacy/common/utils.cuh).
    EP_STATIC_ASSERT(NUM_MAX_NVL_PEERS == 64, "The number of maximum NVLink peers must be 64");

private:
    // Low-latency mode buffer
    int low_latency_buffer_idx = 0;
    bool low_latency_mode = false;

    // NVLink Buffer
    int64_t num_nvl_bytes;
    void* buffer_ptrs[NUM_MAX_NVL_PEERS] = {nullptr};
    void** buffer_ptrs_gpu = nullptr;

    // NVSHMEM Buffer
    int64_t num_rdma_bytes;
    void* rdma_buffer_ptr = nullptr;

    // Selected backend, cross-checked against the compiled one in the constructor.
    int backend_kind = 0;  // 0 = sailSHMEM, 1 = PCCL GIN

#ifdef DEEPEP_LEGACY_BACKEND_GIN
    // PCCL GIN backend state. The sailSHMEM path keeps `rdma_buffer_ptr` as the
    // symmetric heap; GIN routes RDMA traffic through the PCCL symmetric-memory
    // window (`pccl_mapped_window_ptr`). Compiled out entirely for a sailSHMEM
    // build so that no PCCL type ever appears in this translation unit.
    pcclComm_t pccl_comm = nullptr;
    pcclDevComm_t pccl_dev_comm = {};
    pcclWindow_t pccl_window = nullptr;
    void* pccl_mapped_window_ptr = nullptr;
    void* pccl_raw_window_ptr = nullptr;
    int num_allocated_qps = 0;
#endif

    // Device info and communication
    int device_id;
    int hgml_device_index;
    int num_device_sms;
    int rank, rdma_rank, nvl_rank;
    int local_ranks, num_ranks, num_rdma_ranks, num_nvl_ranks;
    shared_memory::MemHandle ipc_handles[NUM_MAX_NVL_PEERS];

    // Stream for communication
    at::cuda::CUDAStream comm_stream;

    // After IPC/NVSHMEM synchronization, this flag will be true
    bool available = false;

    // Whether explicit `destroy()` is required.
    bool explicitly_destroy;
    // After `destroy()` be called, this flag will be true
    bool destroyed = false;

    // Barrier signals
    int* barrier_signal_ptrs[NUM_MAX_NVL_PEERS] = {nullptr};
    int** barrier_signal_ptrs_gpu = nullptr;

    // Workspace
    void* workspace = nullptr;

    // Host-side MoE info
    volatile int* moe_recv_counter = nullptr;
    int* moe_recv_counter_mapped = nullptr;

    // Host-side expert-level MoE info
    volatile int* moe_recv_expert_counter = nullptr;
    int* moe_recv_expert_counter_mapped = nullptr;

    // Host-side RDMA-level MoE info
    volatile int* moe_recv_rdma_counter = nullptr;
    int* moe_recv_rdma_counter_mapped = nullptr;

    int hggcCompCap = 0;
    uint64_t timeout_secs = NUM_CPU_TIMEOUT_SECS;
    uint64_t timeout_cycles = NUM_TIMEOUT_CYCLES;

    shared_memory::SharedMemoryAllocator shared_memory_allocator;

    bool enable_profiler = false;
    int loop_size;
    unsigned int freq_clocks = 0;
    volatile clock64_t* profiler_times = nullptr;
    clock64_t* profiler_times_gpu = nullptr;
    uintptr_t *profiler_ptr = nullptr;
    uintptr_t *profiler_ptr_gpu = nullptr;

    // ICN transport type setting
    int icn_use;
    // selects kernel path and RDMA buffer layout, ICN path only.
    bool use_direct;

    CombineQuantType combine_quant_type = CombineQuantType::COMBINE_QUANT_TYPE_NONE;
    CombineQuantSize combine_quant_size = CombineQuantSize::COMBINE_QUANT_SIZE_NONE;

public:
    Buffer(int rank, int local_ranks, int num_ranks, int64_t num_nvl_bytes, int64_t num_rdma_bytes, bool low_latency_mode, bool explicitly_destroy, bool use_fabric, int icn_use, int backend_kind = 0):
            rank(rank), local_ranks(local_ranks), num_ranks(num_ranks),
            num_nvl_bytes(num_nvl_bytes), num_rdma_bytes(num_rdma_bytes),
            low_latency_mode(low_latency_mode),
            explicitly_destroy(explicitly_destroy),
            comm_stream(at::cuda::getStreamFromPool(true)),
            shared_memory_allocator(use_fabric),
            icn_use(icn_use),
            backend_kind(backend_kind),
            use_direct(get_use_direct() && is_icn_only(icn_use)) {
        // The communication backend is fixed at build time (`DEEPEP_BACKEND`), so only
        // one backend's kernels exist in this binary. Reject a mismatching request here
        // instead of launching kernels that talk to the wrong transport.
        EP_HOST_ASSERT(backend_kind == kCompiledBackendKind and
                       "Requested backend was not compiled into DeepEP; rebuild with DEEPEP_BACKEND=sailshmem|pccl_gin");

        // Metadata memory
        int64_t barrier_signal_bytes = local_ranks * sizeof(int);
        int64_t buffer_ptr_bytes = local_ranks * sizeof(void*);
        int64_t barrier_signal_ptr_bytes = local_ranks* sizeof(int*);

        // Common checks
        EP_HOST_ASSERT(local_ranks <= NUM_MAX_NVL_PEERS);
        EP_HOST_ASSERT(local_ranks == 64 or local_ranks == 32 or local_ranks == 16 or local_ranks == 8 or local_ranks == 4 or local_ranks == 2);
        EP_HOST_ASSERT(num_nvl_bytes % NUM_BUFFER_ALIGNMENT_BYTES == 0 and (num_nvl_bytes <= std::numeric_limits<int>::max() or num_rdma_bytes == 0 or num_ranks <= local_ranks));
        EP_HOST_ASSERT(num_rdma_bytes % NUM_BUFFER_ALIGNMENT_BYTES == 0 and (low_latency_mode or num_rdma_bytes <= std::numeric_limits<int>::max()));
        EP_HOST_ASSERT(0 <= rank and rank < num_ranks and (num_ranks <= local_ranks * NUM_MAX_RDMA_PEERS or low_latency_mode));
        EP_HOST_ASSERT(num_ranks < local_ranks or num_ranks % local_ranks == 0);
        if (num_rdma_bytes > 0)
            EP_HOST_ASSERT(num_ranks > local_ranks or low_latency_mode);

        hggcCompCap = getHggcCompCap();

        // Get ranks
        HGGC_CHECK(hggcGetDevice(&device_id));
        rdma_rank = rank / local_ranks, nvl_rank = rank % local_ranks;
        num_rdma_ranks = std::max(1, num_ranks / local_ranks), num_nvl_ranks = std::min(num_ranks, local_ranks);

        // Get device info
        hggcDeviceProp device_prop = {};
        HGGC_CHECK(hggcGetDeviceProperties(&device_prop, device_id));
        num_device_sms = device_prop.multiProcessorCount;

        std::map<hgmlDevice_t, int> hgmlDeviceHandleMap = {};
        uint hgml_device_count = get_hgml_device_count();
        for (uint i = 0; i < hgml_device_count; i++) {
            hgmlDevice_t handle;
            HGML_CHECK(hgmlDeviceGetHandleByIndex(i, &handle));
            hgmlDeviceHandleMap[handle] = i;
        }

        char pciBusIdStr[] = "00000000:00:00.0";
        HGGC_CHECK(hggcDeviceGetPCIBusId(pciBusIdStr, sizeof(pciBusIdStr), device_id));

        hgmlDevice_t hgmlDevHandle;
        HGML_CHECK(hgmlDeviceGetHandleByPciBusId(pciBusIdStr, &hgmlDevHandle));
        hgml_device_index = hgmlDeviceHandleMap[hgmlDevHandle];

        if (num_nvl_bytes > 0) {
            // Local IPC: alloc local memory and set local IPC handles
            shared_memory_allocator.malloc(&buffer_ptrs[nvl_rank], num_nvl_bytes + barrier_signal_bytes + buffer_ptr_bytes + barrier_signal_ptr_bytes);
            shared_memory_allocator.get_mem_handle(&ipc_handles[nvl_rank], buffer_ptrs[nvl_rank]);
            buffer_ptrs_gpu = reinterpret_cast<void**>(static_cast<uint8_t*>(buffer_ptrs[nvl_rank]) + num_nvl_bytes + barrier_signal_bytes);

            // Set barrier signals
            barrier_signal_ptrs[nvl_rank] = reinterpret_cast<int*>(static_cast<uint8_t*>(buffer_ptrs[nvl_rank]) + num_nvl_bytes);
            barrier_signal_ptrs_gpu = reinterpret_cast<int**>(static_cast<uint8_t*>(buffer_ptrs[nvl_rank]) + num_nvl_bytes + barrier_signal_bytes + buffer_ptr_bytes);

            // No need to synchronize, will do a full device sync during `sync`
            HGGC_CHECK(hggcMemsetAsync(barrier_signal_ptrs[nvl_rank], 0, barrier_signal_bytes, comm_stream));
        }

        // Create 32 MiB workspace
        HGGC_CHECK(hggcMalloc(&workspace, NUM_WORKSPACE_BYTES));
        HGGC_CHECK(hggcMemsetAsync(workspace, 0, NUM_WORKSPACE_BYTES, comm_stream));

        // MoE counter
        HGGC_CHECK(hggcMallocHost(&moe_recv_counter, sizeof(int64_t), hggcHostAllocMapped));
        HGGC_CHECK(hggcHostGetDevicePointer(&moe_recv_counter_mapped, const_cast<int*>(moe_recv_counter), 0));
        *moe_recv_counter = -1;

        // MoE expert-level counter
        HGGC_CHECK(hggcMallocHost(&moe_recv_expert_counter, sizeof(int) * NUM_MAX_LOCAL_EXPERTS, hggcHostAllocMapped));
        HGGC_CHECK(hggcHostGetDevicePointer(&moe_recv_expert_counter_mapped, const_cast<int*>(moe_recv_expert_counter), 0));
        for (int i = 0; i < NUM_MAX_LOCAL_EXPERTS; ++ i)
            moe_recv_expert_counter[i] = -1;

        // MoE RDMA-level counter
        if (num_rdma_ranks > 0) {
            HGGC_CHECK(hggcMallocHost(&moe_recv_rdma_counter, sizeof(int), hggcHostAllocMapped));
            HGGC_CHECK(hggcHostGetDevicePointer(&moe_recv_rdma_counter_mapped, const_cast<int*>(moe_recv_rdma_counter), 0));
            *moe_recv_rdma_counter = -1;
        }

        // Read profiler enable flag from env at construction time; runtime
        // toggle avoids the need for a build-time -DENABLE_PROFILER.
        {
            const char* pEnableProfilerEnv = getenv("DEEPEP_PROFILER_ENABLE");
            enable_profiler = pEnableProfilerEnv and strtoll(pEnableProfilerEnv, NULL, 0) == 1;
        }
        if (enable_profiler) {
            // hgmlDeviceGetClockInfo(hgmlDevHandle, HGML_CLOCK_SM, &clock);
            HGML_CHECK(hgmlDeviceGetClock(hgmlDevHandle, HGML_CLOCK_SM, HGML_CLOCK_ID_CUSTOMER_BOOST_MAX, &freq_clocks));
            freq_clocks *= 1000000; // M unit -> cycles
            fprintf(stderr, "PPU %d clock: %d\n", device_id, freq_clocks);

            // max blocks * record stages * double size
            loop_size = 2 * num_device_sms * TOTAL_NUMS * sizeof(clock64_t);
            HGGC_CHECK(hggcMallocHost(&profiler_times, MAX_RECORD_NUM * loop_size, hggcHostAllocMapped));
            HGGC_CHECK(hggcMalloc(&profiler_times_gpu, MAX_RECORD_NUM * loop_size));
            HGGC_CHECK(hggcMemsetAsync(profiler_times_gpu, 0, MAX_RECORD_NUM * loop_size, comm_stream));

            HGGC_CHECK(hggcMalloc(&profiler_ptr, 3 * sizeof(uintptr_t)));
            uintptr_t data[3];
            data[0] = reinterpret_cast<uintptr_t>(nullptr);
            data[1] = (uintptr_t)loop_size; // step_size
            data[2] = (uintptr_t)0; // launch_count
            HGGC_CHECK(hggcMemcpy(profiler_ptr, data, 3 * sizeof(uintptr_t), hggcMemcpyHostToDevice));
        }

        char* pCombineQuantTypeEnv = getenv("DEEPEP_COMBINE_QUANT_TYPE");
        if (pCombineQuantTypeEnv) {
            if (strcmp(pCombineQuantTypeEnv, "bf16") == 0) {
                combine_quant_type = CombineQuantType::COMBINE_QUANT_TYPE_BF16;
            } else if (strcmp(pCombineQuantTypeEnv, "int8") == 0) {
                combine_quant_type = CombineQuantType::COMBINE_QUANT_TYPE_INT8;
            } else if (strcmp(pCombineQuantTypeEnv, "fp8") == 0) {
                combine_quant_type = CombineQuantType::COMBINE_QUANT_TYPE_FP8;
            } else {
                printf("WARNING: invalid DEEPEP_COMBINE_QUANT_TYPE env (%s) set, set to undefined\n", pCombineQuantTypeEnv);
                combine_quant_type = CombineQuantType::COMBINE_QUANT_TYPE_NONE;
            }
            printf("DEEPEP_COMBINE_QUANT_TYPE set by environment to %s\n", pCombineQuantTypeEnv);
        } else {
            combine_quant_type = CombineQuantType::COMBINE_QUANT_TYPE_NONE;
        }
        char* pCombineQuantSizeEnv = getenv("DEEPEP_COMBINE_QUANT_SIZE");
        if (pCombineQuantSizeEnv) {
            if (strcmp(pCombineQuantSizeEnv, "128") == 0) {
                combine_quant_size = CombineQuantSize::COMBINE_QUANT_SIZE_128;
            } else if (strcmp(pCombineQuantSizeEnv, "512") == 0) {
                combine_quant_size = CombineQuantSize::COMBINE_QUANT_SIZE_512;
            } else {
                printf("WARNING: invalid DEEPEP_COMBINE_QUANT_SIZE env (%s) set, set to undefined\n", pCombineQuantSizeEnv);
                combine_quant_size = CombineQuantSize::COMBINE_QUANT_SIZE_NONE;
            }
            printf("DEEPEP_COMBINE_QUANT_SIZE set by environment to %s\n", pCombineQuantSizeEnv);
        } else {
            combine_quant_size = CombineQuantSize::COMBINE_QUANT_SIZE_NONE;
        }

    }

    ~Buffer() noexcept(false) {
        if (not explicitly_destroy) {
            destroy();
        } else if (not destroyed) {
            printf("WARNING: destroy() was not called before DeepEP buffer destruction, which can leak resources.\n");
            fflush(stdout);
        }
        shutdown_hgml();

        if (enable_profiler) {
            HGGC_CHECK(hggcFreeHost(const_cast<clock64_t*>(profiler_times)));
            HGGC_CHECK(hggcFree(const_cast<clock64_t*>(profiler_times_gpu)));
            HGGC_CHECK(hggcFree(profiler_ptr));
        }
    }

    bool is_available() const {
        return available;
    }

    bool is_internode_available() const {
        return is_available() and num_ranks > local_ranks;
    }

    int get_num_rdma_ranks() const {
        return num_rdma_ranks;
    }

    int get_rdma_rank() const {
        return rdma_rank;
    }

    int get_root_rdma_rank(bool global) const {
        return global ? nvl_rank : 0;
    }
    void set_profiler(bool enable) {
        if (!enable_profiler) return;
        uintptr_t data[3];
        // must wait previous kernel profling done, or it will crash
        hggcDeviceSynchronize();
        if (enable) {
            // Rewind all records, including inactive CTAs and accumulated stages.
            HGGC_CHECK(hggcMemset(profiler_times_gpu, 0, MAX_RECORD_NUM * loop_size));
            data[0] = reinterpret_cast<uintptr_t>(profiler_times_gpu);
            data[1] = (uintptr_t)loop_size; // step_size
            data[2] = (uintptr_t)0; // launch_count
            HGGC_CHECK(hggcMemcpy(profiler_ptr, data, 3 * sizeof(uintptr_t), hggcMemcpyHostToDevice));
        } else {
            data[0] = reinterpret_cast<uintptr_t>(nullptr);
            HGGC_CHECK(hggcMemcpy(profiler_ptr, data, sizeof(uintptr_t), hggcMemcpyHostToDevice));
        }
    }

    void dump_profiler() {
        if (!enable_profiler) return;
        if (profiler_times) {
            uintptr_t data[3];
            HGGC_CHECK(hggcMemcpy((void*)profiler_times, profiler_times_gpu, MAX_RECORD_NUM * loop_size, hggcMemcpyDeviceToHost));
            HGGC_CHECK(hggcMemcpy(data, profiler_ptr, 3 * sizeof(uintptr_t), hggcMemcpyDeviceToHost));
            int launch_count = (int)data[2];
            FILE *file = nullptr;
            if (launch_count > 0) {
                fprintf(stderr, "GPU %d: clock profiler times: %d\n", rank, launch_count);
                std::string name = "profiler-rank" + std::to_string(rank) + "-" + std::to_string(getpid()) + ".log";
                file = fopen(name.c_str(), "w");
                if (!file) {
                    fprintf(stderr, "Failed to open profiler log file: %s\n", name.c_str());
                    return;
                }
            }
            int loop_cnt = loop_size / sizeof(clock64_t);
            for (int iter = 0; iter < launch_count; iter++) {
                // dispatch
                auto max = .0f;
                clock64_t clock_max = std::numeric_limits<unsigned long long>::min();
                clock64_t clock_min = std::numeric_limits<unsigned long long>::max();
                for (int b = 0; b < 2 * num_device_sms; b++) {
                    auto base = profiler_times + iter * loop_cnt + b * TOTAL_NUMS;
                    auto dispatch_send_tokens = base[DISPATCH_SEND_TOKENS];
                    auto dispatch_recv_tokens = base[DISPATCH_RECV_TOKENS];
                    if (use_direct) {
                        auto quant_time = base[DISPATCH_DIRECT_COUNT_TOKEN] * 1000000.0f / freq_clocks;
                        auto send_data_time = base[DISPATCH_DIRECT_RMT_RESERV] * 1000000.0f / freq_clocks;
                        auto send_count_time = base[DISPATCH_DIRECT_SEND_DATA] * 1000000.0f / freq_clocks;
                        auto sync_time = base[DISPATCH_DIRECT_SEND_SYNC] * 1000000.0f / freq_clocks;
                        auto wait_time = base[DISPATCH_DIRECT_SEND_NOTICE] * 1000000.0f / freq_clocks;
                        auto recv_time = base[DISPATCH_DIRECT_RECV] * 1000000.0f / freq_clocks;
                        auto total = quant_time + send_data_time + send_count_time + sync_time + wait_time + recv_time;
                        if (total < 0.1 and dispatch_send_tokens == 0 and dispatch_recv_tokens == 0) continue; // filter-out non-worker sms
                        fprintf(file, "Rank %2d Dispatch [%02d/%d] Block %2d: send=%llu recv=%llu [%llu %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %lld] %6.2f us\n",
                                rank, iter, launch_count, b, static_cast<unsigned long long>(dispatch_send_tokens), static_cast<unsigned long long>(dispatch_recv_tokens),
                                base[DISPATCH_DIRECT_ENTER], quant_time, send_data_time, send_count_time, sync_time, wait_time, recv_time, base[DISPATCH_DIRECT_EXIT], total);
                        if (total > max) max = total;
                    } else {
                        auto quant_time = base[DISPATCH_QUANT] * 1000000.0f / freq_clocks;
                        auto send_data_time = base[DISPATCH_SEND_DATA] * 1000000.0f / freq_clocks;
                        auto send_count_time = base[DISPATCH_SEND_COUNT] * 1000000.0f / freq_clocks;
                        auto sync_time = base[DISPATCH_SYNC] * 1000000.0f / freq_clocks;
                        auto wait_time = base[DISPATCH_WAIT] * 1000000.0f / freq_clocks;
                        auto recv_time = base[DISPATCH_RECV] * 1000000.0f / freq_clocks;
                        auto total = quant_time + send_data_time + send_count_time + sync_time + wait_time + recv_time;
                        if (total < 0.1 and dispatch_send_tokens == 0 and dispatch_recv_tokens == 0) continue; // filter-out non-worker sms
                        fprintf(file, "Rank %2d Dispatch [%02d/%d] Block %2d: send=%llu recv=%llu [%llu %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %lld] %6.2f us\n",
                                rank, iter, launch_count, b, static_cast<unsigned long long>(dispatch_send_tokens), static_cast<unsigned long long>(dispatch_recv_tokens),
                                base[DISPATCH_ENTER], quant_time, send_data_time, send_count_time, sync_time, wait_time, recv_time, base[DISPATCH_EXIT], total);
                        if (total > max) max = total;
                    }
                    if (base[DISPATCH_ENTER] > clock_max) clock_max = base[DISPATCH_ENTER];
                    if (base[DISPATCH_ENTER] < clock_min) clock_min = base[DISPATCH_ENTER];
                }
                auto block_delta = (clock_max - clock_min) * 1000000.0f / freq_clocks;
                fprintf(file, "Rank %2d Dispatch [%02d/%d] took %.2f us, block gap: %.2f us (%llu - %llu)\n", rank, iter, launch_count, max, block_delta, clock_max, clock_min);

                // combine
                max = .0f;
                clock_max = std::numeric_limits<unsigned long long>::min();
                clock_min = std::numeric_limits<unsigned long long>::max();
                for (int b = 0; b < 2 * num_device_sms; b++) {
                    auto base = profiler_times + iter * loop_cnt + b * TOTAL_NUMS;
                    auto combine_send_tokens = base[COMBINE_SEND_TOKENS];
                    auto combine_recv_tokens = base[COMBINE_RECV_TOKENS];

                    auto quant_time = base[COMBINE_QUANT] * 1000000.0f / freq_clocks;
                    auto send_data_time = base[COMBINE_SEND_DATA] * 1000000.0f / freq_clocks;
                    auto send_notify_time = base[COMBINE_SEND_NOTIFY] * 1000000.0f / freq_clocks;
                    auto wait_time = base[COMBINE_WAIT] * 1000000.0f / freq_clocks;
                    auto sync_time = base[COMBINE_SYNC] * 1000000.0f / freq_clocks;
                    auto recv_time = base[COMBINE_RECV] * 1000000.0f / freq_clocks;
                    auto total = quant_time + send_data_time + send_notify_time + wait_time + sync_time + recv_time;
                    if (total < 0.1 and combine_send_tokens == 0 and combine_recv_tokens == 0) continue; // filter-out non-worker sms

                    fprintf(file, "Rank %2d Combine [%02d/%d] Block %2d: send=%llu recv=%llu [%llu %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %lld] %6.2f us\n",
                            rank, iter, launch_count, b, static_cast<unsigned long long>(combine_send_tokens), static_cast<unsigned long long>(combine_recv_tokens),
                            base[COMBINE_ENTER], quant_time, send_data_time, send_notify_time, wait_time, sync_time, recv_time, base[COMBINE_EXIT], total);
                    if (total > max) max = total;
                    if (base[COMBINE_ENTER] > clock_max) clock_max = base[COMBINE_ENTER];
                    if (base[COMBINE_ENTER] < clock_min) clock_min = base[COMBINE_ENTER];
                }
                block_delta = (clock_max - clock_min) * 1000000.0f / freq_clocks;
                fprintf(file, "Rank %2d Combine [%02d/%d] took %.2f us, block gap: %.2f us (%llu -  %llu)\n", rank, iter, launch_count, max, block_delta, clock_max, clock_min);
            }
            if (launch_count > 0) fclose(file);
        }
    }

    int get_local_device_id() const {
        return device_id;
    }

    int get_hgml_device_index() const {
        return hgml_device_index;
    }

    pybind11::bytearray get_local_ipc_handle() const {
        const shared_memory::MemHandle& handle = ipc_handles[nvl_rank];
        return {reinterpret_cast<const char*>(&handle), sizeof(handle)};
    }

    pybind11::bytearray get_local_nvshmem_unique_id() const {
#ifdef DEEPEP_LEGACY_BACKEND_GIN
        EP_HOST_ASSERT(false and "sailSHMEM is not compiled into this DeepEP build");
        return {};
#else
        EP_HOST_ASSERT(rdma_rank == 0 and "Only RDMA rank 0 can get SAILSHMEM unique ID");
        auto unique_id = sailshmem::get_unique_id();
        return {reinterpret_cast<const char*>(unique_id.data()), unique_id.size()};
#endif
    }

    // PCCL GIN backend root unique ID (used when backend='pccl_gin').
    pybind11::bytearray get_local_pccl_unique_id() const {
#ifdef DEEPEP_LEGACY_BACKEND_GIN
        pcclUniqueId id;
        PCCL_CHECK(pcclGetUniqueId(&id));
        return {reinterpret_cast<const char*>(&id), sizeof(pcclUniqueId)};
#else
        EP_HOST_ASSERT(false and "PCCL GIN is not compiled into this DeepEP build");
        return {};
#endif
    }

    torch::Tensor get_local_buffer_tensor(const pybind11::object& dtype, int64_t offset, bool use_rdma_buffer) const {
        torch::ScalarType casted_dtype = torch::python::detail::py_object_to_dtype(dtype);
        auto element_bytes = static_cast<int64_t>(elementSize(casted_dtype));
        auto base_ptr = static_cast<uint8_t*>(use_rdma_buffer ? rdma_buffer_ptr : buffer_ptrs[nvl_rank]) + offset;
        auto num_bytes = use_rdma_buffer ? num_rdma_bytes : num_nvl_bytes;
        return torch::from_blob(base_ptr, num_bytes / element_bytes, torch::TensorOptions().dtype(casted_dtype).device(at::kCUDA));
    }

    void destroy() {
        EP_HOST_ASSERT(not destroyed);

        // Synchronize
        HGGC_CHECK(hggcDeviceSynchronize());

        if (num_nvl_bytes > 0) {
            // Barrier
            intranode::barrier(barrier_signal_ptrs_gpu, nvl_rank, num_nvl_ranks, comm_stream, timeout_cycles);
            HGGC_CHECK(hggcDeviceSynchronize());

            // Close remote IPC
            if (is_available()) {
                for (int i = 0; i < num_nvl_ranks; ++ i) if (i != nvl_rank)
                    shared_memory_allocator.close_mem_handle(buffer_ptrs[i]);
            }

            // Free local buffer and error flag
            shared_memory_allocator.free(buffer_ptrs[nvl_rank]);
        }

        // Free RDMA backend
        if (num_rdma_bytes > 0) {
            HGGC_CHECK(hggcDeviceSynchronize());
#ifdef DEEPEP_LEGACY_BACKEND_GIN
            // GIN is async RDMA: drain all in-flight ops and globally align
            // ranks before teardown (mirrors sailSHMEM's barrier below).
            // Without this, pcclDevCommDestroy can abort (SIGABRT) on
            // in-flight GIN operations still accessing the window.
            internode_ll::gin_world_barrier(at::cuda::getCurrentCUDAStream());
            HGGC_CHECK(hggcDeviceSynchronize());
            PCCL_CHECK(pcclDevCommDestroy(pccl_comm, &pccl_dev_comm));
            PCCL_CHECK(pcclCommWindowDeregister(pccl_comm, pccl_window));
            PCCL_CHECK(pcclMemFree(pccl_raw_window_ptr));
            PCCL_CHECK(pcclCommDestroy(pccl_comm));
            pccl_comm = nullptr;
#else
            sailshmem::barrier();
            sailshmem::free(rdma_buffer_ptr);
            sailshmem::finalize();
#endif
        }

        // Free workspace and MoE counter
        HGGC_CHECK(hggcFree(workspace));
        HGGC_CHECK(hggcFreeHost(const_cast<int*>(moe_recv_counter)));

        // Free chunked mode staffs
        HGGC_CHECK(hggcFreeHost(const_cast<int*>(moe_recv_expert_counter)));

        destroyed = true;
        available = false;
    }

    torch::Stream get_comm_stream() const {
        return comm_stream;
    }

    void sync(const std::vector<int> &device_ids,
                      const std::vector<std::optional<pybind11::bytearray>> &all_gathered_handles,
                      const std::optional<pybind11::bytearray>& root_unique_id_opt) {
        EP_HOST_ASSERT(not is_available());

        // Sync IPC handles
        if (num_nvl_bytes > 0) {
            EP_HOST_ASSERT(num_ranks == device_ids.size());
            EP_HOST_ASSERT(device_ids.size() == all_gathered_handles.size());
            for (int i = 0, offset = rdma_rank * num_nvl_ranks; i < num_nvl_ranks; ++ i) {
                EP_HOST_ASSERT(all_gathered_handles[offset + i].has_value());
                auto handle_str = std::string(all_gathered_handles[offset + i].value());
                EP_HOST_ASSERT(handle_str.size() == shared_memory::HANDLE_SIZE);
                if (offset + i != rank) {
                    std::memcpy(&ipc_handles[i], handle_str.c_str(), shared_memory::HANDLE_SIZE);
                    shared_memory_allocator.open_mem_handle(&buffer_ptrs[i], &ipc_handles[i]);
                    barrier_signal_ptrs[i] = reinterpret_cast<int*>(static_cast<uint8_t*>(buffer_ptrs[i]) + num_nvl_bytes);
                } else {
                    EP_HOST_ASSERT(std::memcmp(&ipc_handles[i], handle_str.c_str(), shared_memory::HANDLE_SIZE) == 0);
                }
            }

            // Copy all buffer and barrier signal pointers to GPU
            HGGC_CHECK(hggcMemcpy(buffer_ptrs_gpu, buffer_ptrs, sizeof(void*) * local_ranks, hggcMemcpyHostToDevice));
            HGGC_CHECK(hggcMemcpy(barrier_signal_ptrs_gpu, barrier_signal_ptrs, sizeof(int*) * local_ranks, hggcMemcpyHostToDevice));
            HGGC_CHECK(hggcDeviceSynchronize());
        }

        // Sync NVSHMEM handles and allocate memory
        if (num_rdma_bytes > 0) {
            EP_HOST_ASSERT(root_unique_id_opt.has_value());
#ifdef DEEPEP_LEGACY_BACKEND_GIN
            // Initialize PCCL GIN backend (comm / dev-comm / symmetric window).
            pcclUniqueId root_id;
            auto root_unique_id_str = root_unique_id_opt->cast<std::string>();
            EP_HOST_ASSERT(root_unique_id_str.size() == sizeof(pcclUniqueId));
            std::memcpy(&root_id, root_unique_id_str.c_str(), sizeof(pcclUniqueId));
            PCCL_CHECK(pcclCommInitRank(&pccl_comm, num_ranks, root_id, rank));

            pcclCommProperties props = PCCL_COMM_PROPERTIES_INITIALIZER;
            PCCL_CHECK(pcclCommQueryProperties(pccl_comm, &props));
            EP_HOST_ASSERT(props.ginType != PCCL_GIN_TYPE_NONE and
                           "PCCL GIN is unavailable. Check network configuration.");

            num_allocated_qps = get_env("DEEPEP_NUM_QPS", num_device_sms);
            pcclDevCommRequirements_t reqs = PCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
            reqs.ginContextCount = num_allocated_qps;
            reqs.ginExclusiveContexts = true;
            // The GIN proxy requires the default queue depth.
            if (props.ginType != PCCL_GIN_TYPE_PROXY)
                reqs.ginQueueDepth = 1024 * 4;
            reqs.ginSignalCount = num_ranks + 4;
            reqs.ginConnectionType = low_latency_mode ? PCCL_GIN_CONNECTION_FULL : PCCL_GIN_CONNECTION_RAIL;
            // Customized RDMA barrier signals for hybrid (world) + rail barriers.
            reqs.barrierCount = 1;
            reqs.railGinBarrierCount = 1;
            reqs.worldGinBarrierCount = 1;
            PCCL_CHECK(pcclDevCommCreate(pccl_comm, &reqs, &pccl_dev_comm));

            // Allocate symmetric memory and register a window.
            PCCL_CHECK(pcclMemAlloc(&pccl_raw_window_ptr, num_rdma_bytes));
            PCCL_CHECK(pcclCommWindowRegister(pccl_comm, pccl_raw_window_ptr, num_rdma_bytes, &pccl_window, PCCL_WIN_DEFAULT));
            auto lsa_rank = pccl_dev_comm.lsaRank;
            PCCL_CHECK(pcclGetLsaDevicePointer(pccl_window, 0, lsa_rank, &pccl_mapped_window_ptr));

            // Kernels address the RDMA buffer via the LSA-mapped window pointer,
            // matching the lsa_base computed on device (pcclGetLsaPointer).
            rdma_buffer_ptr = pccl_mapped_window_ptr;
            HGGC_CHECK(hggcMemset(rdma_buffer_ptr, 0, num_rdma_bytes));

            // Publish device-side handles for the AOT and JIT launchers.
            legacy::legacy_backend_state().pccl_dev_comm = pccl_dev_comm;
            legacy::legacy_backend_state().pccl_window = pccl_window;
            HGGC_CHECK(hggcDeviceSynchronize());
#else
            // Initialize sailSHMEM
            std::vector<uint8_t> root_unique_id(root_unique_id_opt->size());
            auto root_unique_id_str = root_unique_id_opt->cast<std::string>();
            std::memcpy(root_unique_id.data(), root_unique_id_str.c_str(), root_unique_id_opt->size());
            auto sailshmem_rank = low_latency_mode ? rank : rdma_rank;
            auto num_sailshmem_ranks = low_latency_mode ? num_ranks : num_rdma_ranks;
            EP_HOST_ASSERT(sailshmem_rank == sailshmem::init(root_unique_id, sailshmem_rank, local_ranks, num_sailshmem_ranks, low_latency_mode));
            sailshmem::barrier();

            // Allocate
            rdma_buffer_ptr = sailshmem::alloc(num_rdma_bytes, NUM_BUFFER_ALIGNMENT_BYTES);

            // check if mnnvl case
            for (int i = 0; i < num_ranks; i++) {
                if (i == rank) continue;
                if (!nvshmem_ptr(rdma_buffer_ptr, i)) {
                    icn_use &= ~(1 << 1);
                    break;
                }
            }

            // Clean buffer (mainly for low-latency mode)
            HGGC_CHECK(hggcMemset(rdma_buffer_ptr, 0, num_rdma_bytes));

            // Barrier
            sailshmem::barrier();
            HGGC_CHECK(hggcDeviceSynchronize());
#endif
        }

        // Ready to use
        available = true;
    }

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, std::optional<EventHandle>>
    get_dispatch_layout(const torch::Tensor& topk_idx, int num_experts,
                                std::optional<EventHandle>& previous_event, bool async, bool allocate_on_comm_stream) {
        EP_HOST_ASSERT(topk_idx.dim() == 2);
        EP_HOST_ASSERT(topk_idx.is_contiguous());
        EP_HOST_ASSERT(num_experts > 0);

        // Allocate all tensors on comm stream if set
        // NOTES: do not allocate tensors upfront!
        auto compute_stream = at::cuda::getCurrentCUDAStream();
        if (allocate_on_comm_stream) {
            EP_HOST_ASSERT(previous_event.has_value() and async);
            at::cuda::setCurrentCUDAStream(comm_stream);
        }

        // Wait previous tasks to be finished
        if (previous_event.has_value()) {
            stream_wait(comm_stream, previous_event.value());
        } else {
            stream_wait(comm_stream, compute_stream);
        }

        auto num_tokens = static_cast<int>(topk_idx.size(0)), num_topk = static_cast<int>(topk_idx.size(1));
        auto num_tokens_per_rank = torch::empty({num_ranks}, dtype(torch::kInt32).device(torch::kCUDA));
        auto num_tokens_per_rdma_rank = std::optional<torch::Tensor>();
        auto num_tokens_per_expert = torch::empty({num_experts}, dtype(torch::kInt32).device(torch::kCUDA));
        auto is_token_in_rank = torch::empty({num_tokens, num_ranks}, dtype(torch::kBool).device(torch::kCUDA));
        if (is_internode_available())
            num_tokens_per_rdma_rank = torch::empty({num_rdma_ranks}, dtype(torch::kInt32).device(torch::kCUDA));

        internode::get_dispatch_layout(topk_idx.data_ptr<int64_t>(),
                                       num_tokens_per_rank.data_ptr<int>(),
                                       num_tokens_per_rdma_rank.has_value() ? num_tokens_per_rdma_rank.value().data_ptr<int>() : nullptr,
                                       num_tokens_per_expert.data_ptr<int>(),
                                       is_token_in_rank.data_ptr<bool>(),
                                       num_tokens, num_topk, num_ranks, num_experts, local_ranks,
                                       comm_stream);

        // Wait streams
        std::optional<EventHandle> event;
        if (async) {
            event = EventHandle(comm_stream);
            for (auto& t: {topk_idx, num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank}) {
                t.record_stream(comm_stream);
                if (allocate_on_comm_stream)
                    t.record_stream(compute_stream);
            }
            for (auto& to: {num_tokens_per_rdma_rank}) {
                to.has_value() ? to->record_stream(comm_stream) : void();
                if (allocate_on_comm_stream)
                    to.has_value() ? to->record_stream(compute_stream) : void();
            }
        } else {
            stream_wait(compute_stream, comm_stream);
        }

        // Switch back compute stream
        if (allocate_on_comm_stream)
            at::cuda::setCurrentCUDAStream(compute_stream);

        return {num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, event};
    }

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::vector<int>, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::optional<EventHandle>>
    intranode_dispatch(const torch::Tensor& x, const std::optional<torch::Tensor>& x_scales,
                               const std::optional<torch::Tensor>& topk_idx, const std::optional<torch::Tensor>& topk_weights,
                               const std::optional<torch::Tensor>& num_tokens_per_rank, const torch::Tensor& is_token_in_rank, const std::optional<torch::Tensor>& num_tokens_per_expert,
                               int cached_num_recv_tokens, const std::optional<torch::Tensor>& cached_rank_prefix_matrix, const std::optional<torch::Tensor>& cached_channel_prefix_matrix,
                               int expert_alignment, int num_worst_tokens, const Config& config,
                               std::optional<EventHandle>& previous_event, bool async, bool allocate_on_comm_stream) {
        bool cached_mode = cached_rank_prefix_matrix.has_value();

        // One channel use two blocks, even-numbered blocks for sending, odd-numbered blocks for receiving.
        EP_HOST_ASSERT(config.num_sms % 2 == 0);
        int num_channels = config.num_sms / 2;
        if (cached_mode) {
            EP_HOST_ASSERT(cached_rank_prefix_matrix.has_value());
            EP_HOST_ASSERT(cached_channel_prefix_matrix.has_value());
        } else {
            EP_HOST_ASSERT(num_tokens_per_rank.has_value());
            EP_HOST_ASSERT(num_tokens_per_expert.has_value());
        }

        // Type checks
        EP_HOST_ASSERT(is_token_in_rank.scalar_type() == torch::kBool);
        if (cached_mode) {
            EP_HOST_ASSERT(cached_rank_prefix_matrix->scalar_type() == torch::kInt32);
            EP_HOST_ASSERT(cached_channel_prefix_matrix->scalar_type() == torch::kInt32);
        } else {
            EP_HOST_ASSERT(num_tokens_per_expert->scalar_type() == torch::kInt32);
            EP_HOST_ASSERT(num_tokens_per_rank->scalar_type() == torch::kInt32);
        }

        // Shape and contiguous checks
        EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
        EP_HOST_ASSERT((x.size(1) * x.element_size()) % sizeof(int4) == 0);
        EP_HOST_ASSERT(is_token_in_rank.dim() == 2 and is_token_in_rank.is_contiguous());
        EP_HOST_ASSERT(is_token_in_rank.size(0) == x.size(0) and is_token_in_rank.size(1) == num_ranks);
        if (cached_mode) {
            EP_HOST_ASSERT(cached_rank_prefix_matrix->dim() == 2 and cached_rank_prefix_matrix->is_contiguous());
            EP_HOST_ASSERT(cached_rank_prefix_matrix->size(0) == num_ranks and cached_rank_prefix_matrix->size(1) == num_ranks);
            EP_HOST_ASSERT(cached_channel_prefix_matrix->dim() == 2 and cached_channel_prefix_matrix->is_contiguous());
            EP_HOST_ASSERT(cached_channel_prefix_matrix->size(0) == num_ranks and cached_channel_prefix_matrix->size(1) == num_channels);
        } else {
            EP_HOST_ASSERT(num_tokens_per_expert->dim() == 1 and num_tokens_per_expert->is_contiguous());
            EP_HOST_ASSERT(num_tokens_per_expert->size(0) % num_ranks == 0);
            EP_HOST_ASSERT(num_tokens_per_expert->size(0) / num_ranks <= NUM_MAX_LOCAL_EXPERTS);
            EP_HOST_ASSERT(num_tokens_per_rank->dim() == 1 and num_tokens_per_rank->is_contiguous());
            EP_HOST_ASSERT(num_tokens_per_rank->size(0) == num_ranks);
        }

        auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1));
        auto num_experts = cached_mode ? 0 : static_cast<int>(num_tokens_per_expert->size(0)), num_local_experts = num_experts / num_ranks;

        // Top-k checks
        int num_topk = 0;
        int64_t* topk_idx_ptr = nullptr;
        float* topk_weights_ptr = nullptr;
        EP_HOST_ASSERT(topk_idx.has_value() == topk_weights.has_value());
        if (topk_idx.has_value()) {
            num_topk = static_cast<int>(topk_idx->size(1));
            EP_HOST_ASSERT(num_experts > 0);
            EP_HOST_ASSERT(topk_idx->dim() == 2 and topk_idx->is_contiguous());
            EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->is_contiguous());
            EP_HOST_ASSERT(num_tokens == topk_idx->size(0) and num_tokens == topk_weights->size(0));
            EP_HOST_ASSERT(num_topk == topk_weights->size(1));
            EP_HOST_ASSERT(topk_weights->scalar_type() == torch::kFloat32);
            topk_idx_ptr = topk_idx->data_ptr<int64_t>();
            topk_weights_ptr = topk_weights->data_ptr<float>();
        }

        // FP8 scales checks
        void* x_scales_ptr = nullptr;
        int num_scales = 0, scale_token_stride = 0, scale_hidden_stride = 0, recv_scale_token_stride = 0, recv_scale_hidden_stride = 0;
        Layout scale_layout = DEFAULT_LAYOUT;
        std::optional<torch::Tensor> x_scales_view;
        if (x_scales.has_value()) {
            EP_HOST_ASSERT(x.element_size() == 1);
            // for fp4 case
            if (x_scales->scalar_type() == torch::kUInt8) {
                x_scales_view = x_scales->view(torch::kFloat32);
                scale_layout = MXFP4_ROW_MAJOR_LAYOUT;
            } else if (x_scales->scalar_type() == torch::kUInt16) {
                x_scales_view = x_scales->view(torch::kUInt16);
                scale_layout = MXFP4_COL_MAJOR_LAYOUT;
            } else {
                x_scales_view = x_scales;
            }
            EP_HOST_ASSERT(x_scales_view->scalar_type() == torch::kFloat32 or x_scales_view->scalar_type() == torch::kInt or x_scales_view->scalar_type() == torch::kUInt16);
            EP_HOST_ASSERT(x_scales_view->dim() == 2);
            EP_HOST_ASSERT(x_scales_view->size(0) == num_tokens);
            num_scales = static_cast<int>(x_scales_view->size(1));
            x_scales_ptr = static_cast<void*>(x_scales_view->data_ptr());
            scale_token_stride = static_cast<int>(x_scales_view->stride(0));
            scale_hidden_stride = static_cast<int>(x_scales_view->stride(1));
        }

        // Allocate all tensors on comm stream if set
        // NOTES: do not allocate tensors upfront!
        auto compute_stream = at::cuda::getCurrentCUDAStream();
        if (allocate_on_comm_stream) {
            EP_HOST_ASSERT(previous_event.has_value() and async);
            at::cuda::setCurrentCUDAStream(comm_stream);
        }

        // Wait previous tasks to be finished
        if (previous_event.has_value()) {
            stream_wait(comm_stream, previous_event.value());
        } else {
            stream_wait(comm_stream, compute_stream);
        }

        // Create handles (only return for non-cached mode)
        int num_recv_tokens = -1;
        auto rank_prefix_matrix = torch::Tensor();
        auto channel_prefix_matrix = torch::Tensor();
        std::vector<int> num_recv_tokens_per_expert_list;

        // Barrier or send sizes
        // To clean: channel start/end offset, head and tail
        int num_memset_int = num_channels * num_ranks * 4;
        if (cached_mode) {
            num_recv_tokens = cached_num_recv_tokens;
            rank_prefix_matrix = cached_rank_prefix_matrix.value();
            channel_prefix_matrix = cached_channel_prefix_matrix.value();

            // Copy rank prefix matrix and clean flags
            intranode::cached_notify_dispatch(rank_prefix_matrix.data_ptr<int>(), num_memset_int,
                                              buffer_ptrs_gpu, barrier_signal_ptrs_gpu, rank, num_ranks,
                                              comm_stream, timeout_cycles);
        } else {
            rank_prefix_matrix = torch::empty({num_ranks, num_ranks}, dtype(torch::kInt32).device(torch::kCUDA));
            channel_prefix_matrix = torch::empty({num_ranks, num_channels}, dtype(torch::kInt32).device(torch::kCUDA));

            // Send sizes
            // Meta information:
            //  - Size prefix by ranks, shaped as `[num_ranks, num_ranks]`
            //  - Size prefix by experts (not used later), shaped as `[num_ranks, num_local_experts]`
            // NOTES: no more token dropping in this version
            *moe_recv_counter = -1;
            for (int i = 0; i < num_local_experts; ++ i)
                moe_recv_expert_counter[i] = -1;
            EP_HOST_ASSERT(num_ranks * (num_ranks + num_local_experts) * sizeof(int) <= num_nvl_bytes);
            intranode::notify_dispatch(num_tokens_per_rank->data_ptr<int>(), moe_recv_counter_mapped, num_ranks,
                                       num_tokens_per_expert->data_ptr<int>(), moe_recv_expert_counter_mapped, num_experts,
                                       num_tokens, is_token_in_rank.data_ptr<bool>(), channel_prefix_matrix.data_ptr<int>(),
                                       rank_prefix_matrix.data_ptr<int>(),
                                       num_memset_int, expert_alignment,
                                       buffer_ptrs_gpu, barrier_signal_ptrs_gpu, rank,
                                       comm_stream, num_channels, timeout_cycles);

            if (num_worst_tokens > 0) {
                // No CPU sync, just allocate the worst case
                num_recv_tokens = num_worst_tokens;

                // Must be forward with top-k stuffs
                EP_HOST_ASSERT(topk_idx.has_value());
                EP_HOST_ASSERT(topk_weights.has_value());
            } else {
                // Synchronize total received tokens and tokens per expert
                auto start_time = std::chrono::high_resolution_clock::now();
                while (true) {
                    // Read total count
                    num_recv_tokens = static_cast<int>(*moe_recv_counter);

                    // Read per-expert count
                    bool ready = (num_recv_tokens >= 0);
                    for (int i = 0; i < num_local_experts and ready; ++i)
                        ready &= moe_recv_expert_counter[i] >= 0;

                    if (ready)
                        break;

                    // Timeout check
                    if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() - start_time).count() > timeout_secs)
                        throw std::runtime_error("DeepEP error: CPU recv timeout");
                }
                num_recv_tokens_per_expert_list = std::vector<int>(moe_recv_expert_counter, moe_recv_expert_counter + num_local_experts);
            }
        }

        // Allocate new tensors
        auto recv_x = torch::empty({num_recv_tokens, hidden}, x.options());
        auto recv_src_idx = torch::empty({num_recv_tokens}, dtype(torch::kInt32).device(torch::kCUDA));
        auto recv_topk_idx = std::optional<torch::Tensor>(), recv_topk_weights = std::optional<torch::Tensor>(), recv_x_scales = std::optional<torch::Tensor>();
        auto recv_channel_prefix_matrix = torch::empty({num_ranks, num_channels}, dtype(torch::kInt32).device(torch::kCUDA));
        auto send_head = torch::empty({num_tokens, num_ranks}, dtype(torch::kInt32).device(torch::kCUDA));

        // Assign pointers
        int64_t* recv_topk_idx_ptr = nullptr;
        float* recv_topk_weights_ptr = nullptr;
        void* recv_x_scales_ptr = nullptr;
        if (topk_idx.has_value()) {
            recv_topk_idx = torch::empty({num_recv_tokens, num_topk}, topk_idx->options());
            recv_topk_weights = torch::empty({num_recv_tokens, num_topk}, topk_weights->options());
            recv_topk_idx_ptr = recv_topk_idx->data_ptr<int64_t>();
            recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
        }
        if (x_scales.has_value()) {
            if (scale_layout == MXFP4_COL_MAJOR_LAYOUT) {
                recv_x_scales = torch::empty({num_scales, num_recv_tokens}, x_scales_view->options());
                recv_x_scales = torch::transpose(recv_x_scales.value(), 0, 1);
            } else {
                recv_x_scales = torch::empty({num_recv_tokens, num_scales}, x_scales_view->options());
            }
            recv_x_scales_ptr = static_cast<void*>(recv_x_scales->data_ptr());
            recv_scale_token_stride = static_cast<int>(recv_x_scales->stride(0));
            recv_scale_hidden_stride = static_cast<int>(recv_x_scales->stride(1));
        }

        // Dispatch (compute byte footprint in 64-bit to avoid signed 32-bit overflow at 64 ranks).
        // If an external config requests a larger ring (e.g. 256/288) than fits inside a compact
        // intranode buffer, transparently clamp `effective_nvl_recv` to the largest aligned ring
        // that fits while preserving deadlock-freedom (`>= max(send + 1, 2 * send)`).
        const size_t n_channels_sz = static_cast<size_t>(num_channels);
        const size_t n_ranks_sz = static_cast<size_t>(num_ranks);
        const size_t fixed_bytes = n_ranks_sz * n_ranks_sz * sizeof(int) +
                                   n_channels_sz * n_ranks_sz * sizeof(int) * 4 +
                                   SIZE_512B;
        const size_t per_slot_bytes = static_cast<size_t>(hidden) * recv_x.element_size() +
                                      sizeof(int) +
                                      static_cast<size_t>(num_topk) * sizeof(int64_t) +
                                      static_cast<size_t>(num_topk) * sizeof(float) +
                                      sizeof(float) * static_cast<size_t>(num_scales);
        int effective_nvl_recv = config.num_max_nvl_chunked_recv_tokens;
        const size_t requested_bytes = fixed_bytes + n_channels_sz * n_ranks_sz * static_cast<size_t>(effective_nvl_recv) * per_slot_bytes;
        if (requested_bytes > static_cast<size_t>(num_nvl_bytes) and static_cast<size_t>(num_nvl_bytes) > fixed_bytes) {
            const size_t max_fit = (static_cast<size_t>(num_nvl_bytes) - fixed_bytes) / (n_channels_sz * n_ranks_sz * per_slot_bytes);
            const int aligned_fit = max_fit >= 8 ? static_cast<int>((max_fit / 8) * 8) : static_cast<int>(max_fit);
            const int min_safe_recv = std::max(config.num_max_nvl_chunked_send_tokens + 1,
                                               std::min(config.num_max_nvl_chunked_recv_tokens, config.num_max_nvl_chunked_send_tokens * 2));
            if (aligned_fit >= min_safe_recv)
                effective_nvl_recv = std::min(effective_nvl_recv, aligned_fit);
        }
        EP_HOST_ASSERT(fixed_bytes + n_channels_sz * n_ranks_sz * static_cast<size_t>(effective_nvl_recv) * per_slot_bytes
                       <= static_cast<size_t>(num_nvl_bytes));
        intranode::dispatch(recv_x.data_ptr(), recv_x_scales_ptr, recv_src_idx.data_ptr<int>(), recv_topk_idx_ptr, recv_topk_weights_ptr, recv_channel_prefix_matrix.data_ptr<int>(),
                            send_head.data_ptr<int>(),
                            x.data_ptr(), x_scales_ptr, topk_idx_ptr, topk_weights_ptr,
                            is_token_in_rank.data_ptr<bool>(), channel_prefix_matrix.data_ptr<int>(),
                            num_tokens, num_worst_tokens, static_cast<int>(hidden * recv_x.element_size() / sizeof(int4)),
                            num_topk, num_experts, num_scales,
                            scale_token_stride, scale_hidden_stride,
                            buffer_ptrs_gpu, rank, num_ranks, comm_stream, config.num_sms,
                            config.num_max_nvl_chunked_send_tokens, effective_nvl_recv, timeout_cycles, scale_layout, recv_scale_token_stride, recv_scale_hidden_stride);

        // Wait streams
        std::optional<EventHandle> event;
        if (async) {
            event = EventHandle(comm_stream);
            for (auto& t: {x, is_token_in_rank, rank_prefix_matrix, channel_prefix_matrix, recv_x, recv_src_idx, recv_channel_prefix_matrix, send_head}) {
                t.record_stream(comm_stream);
                if (allocate_on_comm_stream)
                    t.record_stream(compute_stream);
            }
            for (auto& to: {x_scales_view, topk_idx, topk_weights, num_tokens_per_rank, num_tokens_per_expert, cached_channel_prefix_matrix, cached_rank_prefix_matrix, recv_topk_idx, recv_topk_weights, recv_x_scales}) {
                to.has_value() ? to->record_stream(comm_stream) : void();
                if (allocate_on_comm_stream)
                    to.has_value() ? to->record_stream(compute_stream) : void();
            }
        } else {
            stream_wait(compute_stream, comm_stream);
        }

        // Switch back compute stream
        if (allocate_on_comm_stream)
            at::cuda::setCurrentCUDAStream(compute_stream);
        // mxfp4 row major, we use float to pack 4 uint8
        if (scale_layout == MXFP4_ROW_MAJOR_LAYOUT) {
            recv_x_scales = std::make_optional(recv_x_scales->view(torch::kUInt8));
        }
        // Return values
        return {recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx, send_head, event};
    }

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
    intranode_combine(const torch::Tensor& x, const std::optional<torch::Tensor>& topk_weights,
                              const std::optional<torch::Tensor>& bias_0, const std::optional<torch::Tensor>& bias_1,
                              const torch::Tensor& src_idx, const torch::Tensor& rank_prefix_matrix, const torch::Tensor& channel_prefix_matrix,
                              const torch::Tensor& send_head, const Config& config, std::optional<EventHandle>& previous_event, bool async, bool allocate_on_comm_stream) {
        EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
        EP_HOST_ASSERT(src_idx.dim() == 1 and src_idx.is_contiguous() and src_idx.scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(send_head.dim() == 2 and send_head.is_contiguous() and send_head.scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(rank_prefix_matrix.dim() == 2 and rank_prefix_matrix.is_contiguous() and rank_prefix_matrix.scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(channel_prefix_matrix.dim() == 2 and channel_prefix_matrix.is_contiguous() and channel_prefix_matrix.scalar_type() == torch::kInt32);

        // One channel use two blocks, even-numbered blocks for sending, odd-numbered blocks for receiving.
        EP_HOST_ASSERT(config.num_sms % 2 == 0);
        int num_channels = config.num_sms / 2;

        auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1));
        auto num_recv_tokens = static_cast<int>(send_head.size(0));
        EP_HOST_ASSERT(src_idx.size(0) == num_tokens);
        EP_HOST_ASSERT(send_head.size(1) == num_ranks);
        EP_HOST_ASSERT(rank_prefix_matrix.size(0) == num_ranks and rank_prefix_matrix.size(1) == num_ranks);
        EP_HOST_ASSERT(channel_prefix_matrix.size(0) == num_ranks and channel_prefix_matrix.size(1) == num_channels);
        EP_HOST_ASSERT((hidden * x.element_size()) % sizeof(int4) == 0);

        // Allocate all tensors on comm stream if set
        // NOTES: do not allocate tensors upfront!
        auto compute_stream = at::cuda::getCurrentCUDAStream();
        if (allocate_on_comm_stream) {
            EP_HOST_ASSERT(previous_event.has_value() and async);
            at::cuda::setCurrentCUDAStream(comm_stream);
        }

        // Wait previous tasks to be finished
        if (previous_event.has_value()) {
            stream_wait(comm_stream, previous_event.value());
        } else {
            stream_wait(comm_stream, compute_stream);
        }

        int num_topk = 0;
        auto recv_topk_weights = std::optional<torch::Tensor>();
        float* topk_weights_ptr = nullptr;
        float* recv_topk_weights_ptr = nullptr;
        if (topk_weights.has_value()) {
            EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->is_contiguous());
            EP_HOST_ASSERT(topk_weights->size(0) == num_tokens);
            EP_HOST_ASSERT(topk_weights->scalar_type() == torch::kFloat32);
            num_topk = static_cast<int>(topk_weights->size(1));
            topk_weights_ptr = topk_weights->data_ptr<float>();
            recv_topk_weights = torch::empty({num_recv_tokens, num_topk}, topk_weights->options());
            recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
        }

        // Launch barrier and reset queue head and tail
        EP_HOST_ASSERT(num_channels * num_ranks * sizeof(int) * 2 <= num_nvl_bytes);
        intranode::cached_notify_combine(buffer_ptrs_gpu, send_head.data_ptr<int>(),
                                         num_channels, num_recv_tokens, num_channels * num_ranks * 2,
                                         barrier_signal_ptrs_gpu, rank, num_ranks,
                                         comm_stream, timeout_cycles);

        // Assign bias pointers
        auto bias_opts = std::vector<std::optional<torch::Tensor>>({bias_0, bias_1});
        void* bias_ptrs[2] = {nullptr, nullptr};
        for (int i = 0; i < 2; ++ i) if (bias_opts[i].has_value()) {
            auto bias = bias_opts[i].value();
            EP_HOST_ASSERT(bias.dim() == 2 and bias.is_contiguous());
            EP_HOST_ASSERT(bias.scalar_type() == x.scalar_type());
            EP_HOST_ASSERT(bias.size(0) == num_recv_tokens and bias.size(1) == hidden);
            bias_ptrs[i] = bias.data_ptr();
        }

        // Combine data (compute byte footprint in 64-bit to avoid signed 32-bit overflow at 64 ranks).
        // Mirror dispatch's safe ring clamping when an external config exceeds a compact intranode buffer;
        // combine's 31 reducer warps require `effective_nvl_recv >= 32 + send_tokens` for deadlock freedom.
        auto recv_x = torch::empty({num_recv_tokens, hidden}, x.options());
        const size_t n_channels_sz = static_cast<size_t>(num_channels);
        const size_t n_ranks_sz = static_cast<size_t>(num_ranks);
        const size_t fixed_bytes = n_channels_sz * n_ranks_sz * sizeof(int) * 2 + SIZE_512B;
        const size_t per_slot_bytes = static_cast<size_t>(hidden) * x.element_size() +
                                      sizeof(int) +
                                      static_cast<size_t>(num_topk) * sizeof(float);
        int effective_nvl_recv = config.num_max_nvl_chunked_recv_tokens;
        const size_t requested_bytes = fixed_bytes + n_channels_sz * n_ranks_sz * static_cast<size_t>(effective_nvl_recv) * per_slot_bytes;
        if (requested_bytes > static_cast<size_t>(num_nvl_bytes) and static_cast<size_t>(num_nvl_bytes) > fixed_bytes) {
            const size_t max_fit = (static_cast<size_t>(num_nvl_bytes) - fixed_bytes) / (n_channels_sz * n_ranks_sz * per_slot_bytes);
            const int aligned_fit = max_fit >= 8 ? static_cast<int>((max_fit / 8) * 8) : static_cast<int>(max_fit);
            const int min_safe_recv = std::max(32 + config.num_max_nvl_chunked_send_tokens,
                                               config.num_max_nvl_chunked_send_tokens * 2);
            if (aligned_fit >= min_safe_recv)
                effective_nvl_recv = std::min(effective_nvl_recv, aligned_fit);
        }
        EP_HOST_ASSERT(fixed_bytes + n_channels_sz * n_ranks_sz * static_cast<size_t>(effective_nvl_recv) * per_slot_bytes
                       <= static_cast<size_t>(num_nvl_bytes));
        intranode::combine(at::cuda::ScalarTypeToCudaDataType(x.scalar_type()),
                           recv_x.data_ptr(), recv_topk_weights_ptr,
                           x.data_ptr(), topk_weights_ptr, bias_ptrs[0], bias_ptrs[1],
                           src_idx.data_ptr<int>(), rank_prefix_matrix.data_ptr<int>(), channel_prefix_matrix.data_ptr<int>(),
                           send_head.data_ptr<int>(), num_tokens, num_recv_tokens, hidden, num_topk,
                           buffer_ptrs_gpu, rank, num_ranks,
                           comm_stream, config.num_sms,
                           config.num_max_nvl_chunked_send_tokens, effective_nvl_recv, timeout_cycles);

        // Wait streams
        std::optional<EventHandle> event;
        if (async) {
            event = EventHandle(comm_stream);
            for (auto& t: {x, src_idx, send_head, rank_prefix_matrix, channel_prefix_matrix, recv_x}) {
                t.record_stream(comm_stream);
                if (allocate_on_comm_stream)
                    t.record_stream(compute_stream);
            }
            for (auto& to: {topk_weights, recv_topk_weights, bias_0, bias_1}) {
                to.has_value() ? to->record_stream(comm_stream) : void();
                if (allocate_on_comm_stream)
                    to.has_value() ? to->record_stream(compute_stream) : void();
            }
        } else {
            stream_wait(compute_stream, comm_stream);
        }

        // Switch back compute stream
        if (allocate_on_comm_stream)
            at::cuda::setCurrentCUDAStream(compute_stream);

        return {recv_x, recv_topk_weights, event};
    }

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::vector<int>, torch::Tensor, torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<EventHandle>>
    internode_dispatch(const torch::Tensor& x, const std::optional<torch::Tensor>& x_scales,
                               const std::optional<torch::Tensor>& topk_idx, const std::optional<torch::Tensor>& topk_weights,
                               const std::optional<torch::Tensor>& num_tokens_per_rank, const std::optional<torch::Tensor>& num_tokens_per_rdma_rank,
                               const torch::Tensor& is_token_in_rank, const std::optional<torch::Tensor>& num_tokens_per_expert,
                               int cached_num_recv_tokens, int cached_num_rdma_recv_tokens,
                               const std::optional<torch::Tensor>& cached_rdma_channel_prefix_matrix, const std::optional<torch::Tensor>& cached_recv_rdma_rank_prefix_sum,
                               const std::optional<torch::Tensor>& cached_gbl_channel_prefix_matrix, const std::optional<torch::Tensor>& cached_recv_gbl_rank_prefix_sum,
                               int expert_alignment, int num_worst_tokens, const Config& config, std::optional<EventHandle>& previous_event, bool async, bool allocate_on_comm_stream) {
        // In dispatch, CPU will busy-wait until GPU receive tensor size metadata from other ranks, which can be quite long.
        // If users of DeepEP need to execute other Python code on other threads, such as KV transfer, their code will get stuck due to GIL
        // unless we release GIL here.
        pybind11::gil_scoped_release release;

        const int num_channels = config.num_sms / 2;
        EP_HOST_ASSERT(config.num_sms % 2 == 0);
        EP_HOST_ASSERT(0 < get_num_rdma_ranks() and get_num_rdma_ranks() <= NUM_MAX_RDMA_PEERS);
        EP_HOST_ASSERT(local_ranks == 16 or local_ranks == 8);

        bool cached_mode = cached_rdma_channel_prefix_matrix.has_value();
        if (cached_mode) {
            EP_HOST_ASSERT(cached_rdma_channel_prefix_matrix.has_value());
            EP_HOST_ASSERT(cached_recv_rdma_rank_prefix_sum.has_value());
            EP_HOST_ASSERT(cached_gbl_channel_prefix_matrix.has_value());
            EP_HOST_ASSERT(cached_recv_gbl_rank_prefix_sum.has_value());
        } else {
            EP_HOST_ASSERT(num_tokens_per_rank.has_value());
            EP_HOST_ASSERT(num_tokens_per_rdma_rank.has_value());
            EP_HOST_ASSERT(num_tokens_per_expert.has_value());
        }

        // Type checks
        if (cached_mode) {
            EP_HOST_ASSERT(cached_rdma_channel_prefix_matrix->scalar_type() == torch::kInt32);
            EP_HOST_ASSERT(cached_recv_rdma_rank_prefix_sum->scalar_type() == torch::kInt32);
            EP_HOST_ASSERT(cached_gbl_channel_prefix_matrix->scalar_type() == torch::kInt32);
            EP_HOST_ASSERT(cached_recv_gbl_rank_prefix_sum->scalar_type() == torch::kInt32);
        } else {
            EP_HOST_ASSERT(num_tokens_per_rank->scalar_type() == torch::kInt32);
            EP_HOST_ASSERT(num_tokens_per_rdma_rank->scalar_type() == torch::kInt32);
            EP_HOST_ASSERT(num_tokens_per_expert->scalar_type() == torch::kInt32);
        }

        // Shape and contiguous checks
        EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
        EP_HOST_ASSERT((x.size(1) * x.element_size()) % sizeof(int4) == 0);
        if (cached_mode) {
            EP_HOST_ASSERT(cached_rdma_channel_prefix_matrix->dim() == 2 and cached_rdma_channel_prefix_matrix->is_contiguous());
            EP_HOST_ASSERT(cached_rdma_channel_prefix_matrix->size(0) == num_rdma_ranks and cached_rdma_channel_prefix_matrix->size(1) == num_channels);
            EP_HOST_ASSERT(cached_recv_rdma_rank_prefix_sum->dim() == 1 and cached_recv_rdma_rank_prefix_sum->is_contiguous());
            EP_HOST_ASSERT(cached_recv_rdma_rank_prefix_sum->size(0) == num_rdma_ranks);
            EP_HOST_ASSERT(cached_gbl_channel_prefix_matrix->dim() == 2 and cached_gbl_channel_prefix_matrix->is_contiguous());
            EP_HOST_ASSERT(cached_gbl_channel_prefix_matrix->size(0) == num_ranks and cached_gbl_channel_prefix_matrix->size(1) == num_channels);
            EP_HOST_ASSERT(cached_recv_gbl_rank_prefix_sum->dim() == 1 and cached_recv_gbl_rank_prefix_sum->is_contiguous());
            EP_HOST_ASSERT(cached_recv_gbl_rank_prefix_sum->size(0) == num_ranks);
        } else {
            EP_HOST_ASSERT(num_tokens_per_rank->dim() == 1 and num_tokens_per_rank->is_contiguous());
            EP_HOST_ASSERT(num_tokens_per_rdma_rank->dim() == 1 and num_tokens_per_rdma_rank->is_contiguous());
            EP_HOST_ASSERT(num_tokens_per_expert->dim() == 1 and num_tokens_per_expert->is_contiguous());
            EP_HOST_ASSERT(num_tokens_per_rank->size(0) == num_ranks);
            EP_HOST_ASSERT(num_tokens_per_rdma_rank->size(0) == num_rdma_ranks);
            EP_HOST_ASSERT(num_tokens_per_expert->size(0) % num_ranks == 0);
            EP_HOST_ASSERT(num_tokens_per_expert->size(0) / num_ranks <= NUM_MAX_LOCAL_EXPERTS);
        }

        auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1)), hidden_int4 = static_cast<int>(x.size(1) * x.element_size() / sizeof(int4));
        auto num_experts = cached_mode ? 0 : static_cast<int>(num_tokens_per_expert->size(0)), num_local_experts = num_experts / num_ranks;

        // Top-k checks
        int num_topk = 0;
        int64_t* topk_idx_ptr = nullptr;
        float* topk_weights_ptr = nullptr;
        EP_HOST_ASSERT(topk_idx.has_value() == topk_weights.has_value());
        if (topk_idx.has_value()) {
            num_topk = static_cast<int>(topk_idx->size(1));
            EP_HOST_ASSERT(num_experts > 0);
            EP_HOST_ASSERT(topk_idx->dim() == 2 and topk_idx->is_contiguous());
            EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->is_contiguous());
            EP_HOST_ASSERT(num_tokens == topk_idx->size(0) and num_tokens == topk_weights->size(0));
            EP_HOST_ASSERT(num_topk == topk_weights->size(1));
            EP_HOST_ASSERT(topk_weights->scalar_type() == torch::kFloat32);
            topk_idx_ptr = topk_idx->data_ptr<int64_t>();
            topk_weights_ptr = topk_weights->data_ptr<float>();
        }

        // FP8 scales checks
        void* x_scales_ptr = nullptr;
        int num_scales = 0, scale_token_stride = 0, scale_hidden_stride = 0, recv_scale_token_stride = 0, recv_scale_hidden_stride = 0;
        Layout scale_layout = DEFAULT_LAYOUT;
        std::optional<torch::Tensor> x_scales_view;
        if (x_scales.has_value()) {
            EP_HOST_ASSERT(x.element_size() == 1);
            // for fp4 case
            if (x_scales->scalar_type() == torch::kUInt8) {
                x_scales_view = x_scales->view(torch::kFloat32);
                scale_layout = MXFP4_ROW_MAJOR_LAYOUT;
            } else if (x_scales->scalar_type() == torch::kUInt16) {
                x_scales_view = x_scales->view(torch::kUInt16);
                scale_layout = MXFP4_COL_MAJOR_LAYOUT;
            } else {
                x_scales_view = x_scales;
            }
            EP_HOST_ASSERT(x_scales_view->scalar_type() == torch::kFloat32 or x_scales_view->scalar_type() == torch::kInt or x_scales_view->scalar_type() == torch::kUInt16);
            EP_HOST_ASSERT(x_scales_view->dim() == 2);
            EP_HOST_ASSERT(x_scales_view->size(0) == num_tokens);
            num_scales = static_cast<int>(x_scales_view->size(1));
            x_scales_ptr = static_cast<void*>(x_scales_view->data_ptr());
            scale_token_stride = static_cast<int>(x_scales_view->stride(0));
            scale_hidden_stride = static_cast<int>(x_scales_view->stride(1));
        }

        // Allocate all tensors on comm stream if set
        // NOTES: do not allocate tensors upfront!
        auto compute_stream = at::cuda::getCurrentCUDAStream();
        if (allocate_on_comm_stream) {
            EP_HOST_ASSERT(previous_event.has_value() and async);
            at::cuda::setCurrentCUDAStream(comm_stream);
        }

        // Wait previous tasks to be finished
        if (previous_event.has_value()) {
            stream_wait(comm_stream, previous_event.value());
        } else {
            stream_wait(comm_stream, compute_stream);
        }

        // Create handles (only return for non-cached mode)
        int num_recv_tokens = -1, num_rdma_recv_tokens = -1;
        auto rdma_channel_prefix_matrix = torch::Tensor();
        auto recv_rdma_rank_prefix_sum = torch::Tensor();
        auto gbl_channel_prefix_matrix = torch::Tensor();
        auto recv_gbl_rank_prefix_sum = torch::Tensor();
        std::vector<int> num_recv_tokens_per_expert_list;

        // Barrier or send sizes
        if (cached_mode) {
            num_recv_tokens = cached_num_recv_tokens;
            num_rdma_recv_tokens = cached_num_rdma_recv_tokens;
            rdma_channel_prefix_matrix = cached_rdma_channel_prefix_matrix.value();
            recv_rdma_rank_prefix_sum = cached_recv_rdma_rank_prefix_sum.value();
            gbl_channel_prefix_matrix = cached_gbl_channel_prefix_matrix.value();
            recv_gbl_rank_prefix_sum = cached_recv_gbl_rank_prefix_sum.value();

            // Just a barrier and clean flags
            internode::cached_notify(hidden_int4, num_scales, num_topk, num_topk,
                                     num_ranks, num_channels, 0, nullptr,
                                     nullptr, nullptr, nullptr,
                                     rdma_buffer_ptr, config.num_max_rdma_chunked_recv_tokens,
                                     buffer_ptrs_gpu, config.num_max_nvl_chunked_recv_tokens,
                                     barrier_signal_ptrs_gpu, rank, comm_stream,
                                     config.get_rdma_buffer_size_hint(hidden_int4 * sizeof(int4), num_ranks),
                                     num_nvl_bytes, true, low_latency_mode, local_ranks, timeout_cycles);
        } else {
            rdma_channel_prefix_matrix = torch::empty({num_rdma_ranks, num_channels}, dtype(torch::kInt32).device(torch::kCUDA));
            recv_rdma_rank_prefix_sum = torch::empty({num_rdma_ranks}, dtype(torch::kInt32).device(torch::kCUDA));
            gbl_channel_prefix_matrix = torch::empty({num_ranks, num_channels}, dtype(torch::kInt32).device(torch::kCUDA));
            recv_gbl_rank_prefix_sum = torch::empty({num_ranks}, dtype(torch::kInt32).device(torch::kCUDA));

            // Send sizes
            *moe_recv_counter = -1, *moe_recv_rdma_counter = -1;
            for (int i = 0; i < num_local_experts; ++ i)
                moe_recv_expert_counter[i] = -1;
            internode::notify_dispatch(num_tokens_per_rank->data_ptr<int>(), moe_recv_counter_mapped, num_ranks,
                                       num_tokens_per_rdma_rank->data_ptr<int>(), moe_recv_rdma_counter_mapped,
                                       num_tokens_per_expert->data_ptr<int>(), moe_recv_expert_counter_mapped, num_experts,
                                       is_token_in_rank.data_ptr<bool>(), num_tokens, num_worst_tokens, num_channels,
                                       hidden_int4, num_scales, num_topk, expert_alignment,
                                       rdma_channel_prefix_matrix.data_ptr<int>(), recv_rdma_rank_prefix_sum.data_ptr<int>(),
                                       gbl_channel_prefix_matrix.data_ptr<int>(), recv_gbl_rank_prefix_sum.data_ptr<int>(),
                                       rdma_buffer_ptr, config.num_max_rdma_chunked_recv_tokens,
                                       buffer_ptrs_gpu, config.num_max_nvl_chunked_recv_tokens,
                                       barrier_signal_ptrs_gpu, rank, comm_stream,
                                       config.get_rdma_buffer_size_hint(hidden_int4 * sizeof(int4), num_ranks),
                                       num_nvl_bytes, low_latency_mode, local_ranks, timeout_cycles);

            // Synchronize total received tokens and tokens per expert
            if (num_worst_tokens > 0) {
                num_recv_tokens = num_worst_tokens;
                num_rdma_recv_tokens = num_worst_tokens;
            } else {
                auto start_time = std::chrono::high_resolution_clock::now();
                while (true) {
                    // Read total count
                    num_recv_tokens = static_cast<int>(*moe_recv_counter);
                    num_rdma_recv_tokens = static_cast<int>(*moe_recv_rdma_counter);

                    // Read per-expert count
                    bool ready = (num_recv_tokens >= 0) and (num_rdma_recv_tokens >= 0);
                    for (int i = 0; i < num_local_experts and ready; ++ i)
                        ready &= moe_recv_expert_counter[i] >= 0;

                    if (ready)
                        break;

                    // Timeout check
                    if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() - start_time).count() > timeout_secs) {
                        printf("Global rank: %d, num_recv_tokens: %d, num_rdma_recv_tokens: %d\n", rank, num_recv_tokens, num_rdma_recv_tokens);
                        for (int i = 0; i < num_local_experts; ++ i)
                            printf("moe_recv_expert_counter[%d]: %d\n", i, moe_recv_expert_counter[i]);
                        throw std::runtime_error("DeepEP error: timeout (dispatch CPU)");
                    }
                }
                num_recv_tokens_per_expert_list = std::vector<int>(moe_recv_expert_counter, moe_recv_expert_counter + num_local_experts);
            }
        }

        // Allocate new tensors
        auto recv_x = torch::empty({num_recv_tokens, hidden}, x.options());
        auto recv_topk_idx = std::optional<torch::Tensor>(), recv_topk_weights = std::optional<torch::Tensor>(), recv_x_scales = std::optional<torch::Tensor>();
        auto recv_src_meta = std::optional<torch::Tensor>();
        auto recv_rdma_channel_prefix_matrix = std::optional<torch::Tensor>();
        auto recv_gbl_channel_prefix_matrix = std::optional<torch::Tensor>();
        auto send_rdma_head = std::optional<torch::Tensor>();
        auto send_nvl_head = std::optional<torch::Tensor>();
        if (not cached_mode) {
            recv_src_meta = torch::empty({num_recv_tokens, internode::get_source_meta_bytes()}, dtype(torch::kByte).device(torch::kCUDA));
            recv_rdma_channel_prefix_matrix = torch::empty({num_rdma_ranks, num_channels}, dtype(torch::kInt32).device(torch::kCUDA));
            recv_gbl_channel_prefix_matrix = torch::empty({num_ranks, num_channels}, dtype(torch::kInt32).device(torch::kCUDA));
            send_rdma_head = torch::empty({num_tokens, num_rdma_ranks}, dtype(torch::kInt32).device(torch::kCUDA));
            send_nvl_head = torch::empty({num_rdma_recv_tokens, local_ranks}, dtype(torch::kInt32).device(torch::kCUDA));
        }

        // Assign pointers
        int64_t* recv_topk_idx_ptr = nullptr;
        float* recv_topk_weights_ptr = nullptr;
        void* recv_x_scales_ptr = nullptr;
        if (topk_idx.has_value()) {
            recv_topk_idx = torch::empty({num_recv_tokens, num_topk}, topk_idx->options());
            recv_topk_weights = torch::empty({num_recv_tokens, num_topk}, topk_weights->options());
            recv_topk_idx_ptr = recv_topk_idx->data_ptr<int64_t>();
            recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
        }
        if (x_scales.has_value()) {
            if (scale_layout == MXFP4_COL_MAJOR_LAYOUT) {
                recv_x_scales = torch::empty({num_scales, num_recv_tokens}, x_scales_view->options());
                recv_x_scales = torch::transpose(recv_x_scales.value(), 0, 1);
            } else {
                recv_x_scales = torch::empty({num_recv_tokens, num_scales}, x_scales_view->options());
            }
            recv_x_scales_ptr = static_cast<void*>(recv_x_scales->data_ptr());
            recv_scale_token_stride = static_cast<int>(recv_x_scales->stride(0));
            recv_scale_hidden_stride = static_cast<int>(recv_x_scales->stride(1));
        }

        // Launch data dispatch
        // NOTES: the buffer size checks are moved into the `.cu` file
        internode::dispatch(recv_x.data_ptr(), recv_x_scales_ptr, recv_topk_idx_ptr, recv_topk_weights_ptr,
                            cached_mode ? nullptr : recv_src_meta->data_ptr(),
                            x.data_ptr(), x_scales_ptr, topk_idx_ptr, topk_weights_ptr,
                            cached_mode ? nullptr : send_rdma_head->data_ptr<int>(), cached_mode ? nullptr : send_nvl_head->data_ptr<int>(),
                            cached_mode ? nullptr : recv_rdma_channel_prefix_matrix->data_ptr<int>(),
                            cached_mode ? nullptr : recv_gbl_channel_prefix_matrix->data_ptr<int>(),
                            rdma_channel_prefix_matrix.data_ptr<int>(), recv_rdma_rank_prefix_sum.data_ptr<int>(),
                            gbl_channel_prefix_matrix.data_ptr<int>(), recv_gbl_rank_prefix_sum.data_ptr<int>(),
                            is_token_in_rank.data_ptr<bool>(),
                            num_tokens, num_worst_tokens, hidden_int4, num_scales, num_topk, num_experts,
                            scale_token_stride, scale_hidden_stride,
                            rdma_buffer_ptr, config.num_max_rdma_chunked_send_tokens, config.num_max_rdma_chunked_recv_tokens,
                            buffer_ptrs_gpu, config.num_max_nvl_chunked_send_tokens, config.num_max_nvl_chunked_recv_tokens,
                            rank, num_ranks, cached_mode,
                            comm_stream, num_channels, low_latency_mode, local_ranks, timeout_cycles, scale_layout, recv_scale_token_stride, recv_scale_hidden_stride);

        // Wait streams
        std::optional<EventHandle> event;
        if (async) {
            event = EventHandle(comm_stream);
            for (auto& t: {x, is_token_in_rank, recv_x,
                           rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum, gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum}) {
                t.record_stream(comm_stream);
                if (allocate_on_comm_stream)
                    t.record_stream(compute_stream);
            }
            for (auto& to: {x_scales_view, topk_idx, topk_weights,
                            num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert,
                            cached_rdma_channel_prefix_matrix, cached_recv_rdma_rank_prefix_sum,
                            cached_gbl_channel_prefix_matrix, cached_recv_gbl_rank_prefix_sum,
                            recv_topk_idx, recv_topk_weights, recv_x_scales,
                            recv_rdma_channel_prefix_matrix, recv_gbl_channel_prefix_matrix, send_rdma_head, send_nvl_head,
                            recv_src_meta}) {
                to.has_value() ? to->record_stream(comm_stream) : void();
                if (allocate_on_comm_stream)
                    to.has_value() ? to->record_stream(compute_stream) : void();
            }
        } else {
            stream_wait(compute_stream, comm_stream);
        }

        // Switch back compute stream
        if (allocate_on_comm_stream)
            at::cuda::setCurrentCUDAStream(compute_stream);
        if (scale_layout == MXFP4_ROW_MAJOR_LAYOUT) {
            recv_x_scales = std::make_optional(recv_x_scales->view(torch::kUInt8));
        }
        // Return values
        return {recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list,
                rdma_channel_prefix_matrix, gbl_channel_prefix_matrix,
                recv_rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum,
                recv_gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum,
                recv_src_meta, send_rdma_head, send_nvl_head, event};
    }

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
    internode_combine(const torch::Tensor& x, const std::optional<torch::Tensor>& topk_weights,
                              const std::optional<torch::Tensor>& bias_0, const std::optional<torch::Tensor>& bias_1,
                              const torch::Tensor& src_meta, const torch::Tensor& is_combined_token_in_rank,
                              const torch::Tensor& rdma_channel_prefix_matrix, const torch::Tensor& rdma_rank_prefix_sum, const torch::Tensor& gbl_channel_prefix_matrix,
                              const torch::Tensor& gbl_rank_prefix_sum, const torch::Tensor& combined_rdma_head, const torch::Tensor& combined_nvl_head,
                              const Config& config, std::optional<EventHandle>& previous_event, bool async, bool allocate_on_comm_stream) {
        const int num_channels = config.num_sms / 2;
        EP_HOST_ASSERT(config.num_sms % 2 == 0);
        EP_HOST_ASSERT(local_ranks == 16 or local_ranks == 8);

        // Shape and contiguous checks
        EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous());
        EP_HOST_ASSERT(src_meta.dim() == 2 and src_meta.is_contiguous() and src_meta.scalar_type() == torch::kByte);
        EP_HOST_ASSERT(is_combined_token_in_rank.dim() == 2 and is_combined_token_in_rank.is_contiguous() and is_combined_token_in_rank.scalar_type() == torch::kBool);
        EP_HOST_ASSERT(rdma_channel_prefix_matrix.dim() == 2 and rdma_channel_prefix_matrix.is_contiguous() and rdma_channel_prefix_matrix.scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(rdma_rank_prefix_sum.dim() == 1 and rdma_rank_prefix_sum.is_contiguous() and rdma_rank_prefix_sum.scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(gbl_channel_prefix_matrix.dim() == 2 and gbl_channel_prefix_matrix.is_contiguous() and gbl_channel_prefix_matrix.scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(gbl_rank_prefix_sum.size(0) == num_ranks);
        EP_HOST_ASSERT(combined_rdma_head.dim() == 2 and combined_rdma_head.is_contiguous() and combined_rdma_head.scalar_type() == torch::kInt32);
        EP_HOST_ASSERT(combined_nvl_head.dim() == 2 and combined_nvl_head.is_contiguous() and combined_nvl_head.scalar_type() == torch::kInt32);

        auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1)), hidden_int4 = static_cast<int>(x.size(1) * x.element_size() / sizeof(int4));
        auto num_combined_tokens = static_cast<int>(is_combined_token_in_rank.size(0));
        EP_HOST_ASSERT((hidden * x.element_size()) % sizeof(int4) == 0);
        EP_HOST_ASSERT(src_meta.size(1) == internode::get_source_meta_bytes());
        EP_HOST_ASSERT(is_combined_token_in_rank.size(1) == num_ranks);
        EP_HOST_ASSERT(rdma_channel_prefix_matrix.size(0) == num_rdma_ranks and rdma_channel_prefix_matrix.size(1) == num_channels);
        EP_HOST_ASSERT(rdma_rank_prefix_sum.size(0) == num_rdma_ranks);
        EP_HOST_ASSERT(gbl_channel_prefix_matrix.size(0) == num_ranks and gbl_channel_prefix_matrix.size(1) == num_channels);
        EP_HOST_ASSERT(combined_rdma_head.dim() == 2 and combined_rdma_head.size(0) == num_combined_tokens and combined_rdma_head.size(1) == num_rdma_ranks);
        EP_HOST_ASSERT(combined_nvl_head.dim() == 2 and combined_nvl_head.size(1) == local_ranks);

        // Allocate all tensors on comm stream if set
        // NOTES: do not allocate tensors upfront!
        auto compute_stream = at::cuda::getCurrentCUDAStream();
        if (allocate_on_comm_stream) {
            EP_HOST_ASSERT(previous_event.has_value() and async);
            at::cuda::setCurrentCUDAStream(comm_stream);
        }

        // Wait previous tasks to be finished
        if (previous_event.has_value()) {
            stream_wait(comm_stream, previous_event.value());
        } else {
            stream_wait(comm_stream, compute_stream);
        }

        // Top-k checks
        int num_topk = 0;
        auto combined_topk_weights = std::optional<torch::Tensor>();
        float* topk_weights_ptr = nullptr;
        float* combined_topk_weights_ptr = nullptr;
        if (topk_weights.has_value()) {
            EP_HOST_ASSERT(topk_weights->dim() == 2 and topk_weights->is_contiguous());
            EP_HOST_ASSERT(topk_weights->size(0) == num_tokens);
            EP_HOST_ASSERT(topk_weights->scalar_type() == torch::kFloat32);
            num_topk = static_cast<int>(topk_weights->size(1));
            topk_weights_ptr = topk_weights->data_ptr<float>();
            combined_topk_weights = torch::empty({num_combined_tokens, num_topk}, topk_weights->options());
            combined_topk_weights_ptr = combined_topk_weights->data_ptr<float>();
        }

        // Extra check for avoid-dead-lock design
        EP_HOST_ASSERT(config.num_max_nvl_chunked_recv_tokens % num_rdma_ranks == 0);
        EP_HOST_ASSERT(config.num_max_nvl_chunked_send_tokens <= config.num_max_nvl_chunked_recv_tokens / num_rdma_ranks);

        // Launch barrier and reset queue head and tail
        internode::cached_notify(hidden_int4, 0, 0, num_topk,
                                 num_ranks, num_channels,
                                 num_combined_tokens, combined_rdma_head.data_ptr<int>(),
                                 rdma_channel_prefix_matrix.data_ptr<int>(), rdma_rank_prefix_sum.data_ptr<int>(), combined_nvl_head.data_ptr<int>(),
                                 rdma_buffer_ptr, config.num_max_rdma_chunked_recv_tokens,
                                 buffer_ptrs_gpu, config.num_max_nvl_chunked_recv_tokens,
                                 barrier_signal_ptrs_gpu, rank, comm_stream,
                                 config.get_rdma_buffer_size_hint(hidden_int4 * sizeof(int4), num_ranks),
                                 num_nvl_bytes, false, low_latency_mode, local_ranks, timeout_cycles);

        // Assign bias pointers
        auto bias_opts = std::vector<std::optional<torch::Tensor>>({bias_0, bias_1});
        void* bias_ptrs[2] = {nullptr, nullptr};
        for (int i = 0; i < 2; ++ i) if (bias_opts[i].has_value()) {
            auto bias = bias_opts[i].value();
            EP_HOST_ASSERT(bias.dim() == 2 and bias.is_contiguous());
            EP_HOST_ASSERT(bias.scalar_type() == x.scalar_type());
            EP_HOST_ASSERT(bias.size(0) == num_combined_tokens and bias.size(1) == hidden);
            bias_ptrs[i] = bias.data_ptr();
        }

        // Launch data combine
        auto combined_x = torch::empty({num_combined_tokens, hidden}, x.options());
        internode::combine(at::cuda::ScalarTypeToCudaDataType(x.scalar_type()),
                           combined_x.data_ptr(), combined_topk_weights_ptr,
                           is_combined_token_in_rank.data_ptr<bool>(),
                           x.data_ptr(), topk_weights_ptr, bias_ptrs[0], bias_ptrs[1],
                           combined_rdma_head.data_ptr<int>(), combined_nvl_head.data_ptr<int>(),
                           src_meta.data_ptr(), rdma_channel_prefix_matrix.data_ptr<int>(), rdma_rank_prefix_sum.data_ptr<int>(), gbl_channel_prefix_matrix.data_ptr<int>(),
                           gbl_rank_prefix_sum.data_ptr<int>(), num_tokens, num_combined_tokens, hidden, num_topk,
                           rdma_buffer_ptr, config.num_max_rdma_chunked_send_tokens, config.num_max_rdma_chunked_recv_tokens,
                           buffer_ptrs_gpu, config.num_max_nvl_chunked_send_tokens, config.num_max_nvl_chunked_recv_tokens,
                           rank, num_ranks, comm_stream, num_channels, low_latency_mode, local_ranks, timeout_cycles);

        // Wait streams
        std::optional<EventHandle> event;
        if (async) {
            event = EventHandle(comm_stream);
            for (auto& t: {x, src_meta,
                           is_combined_token_in_rank, rdma_channel_prefix_matrix, rdma_rank_prefix_sum, gbl_channel_prefix_matrix,
                           gbl_rank_prefix_sum, combined_x, combined_rdma_head, combined_nvl_head}) {
                t.record_stream(comm_stream);
                if (allocate_on_comm_stream)
                    t.record_stream(compute_stream);
            }
            for (auto& to: {topk_weights, combined_topk_weights, bias_0, bias_1}) {
                to.has_value() ? to->record_stream(comm_stream) : void();
                if (allocate_on_comm_stream)
                    to.has_value() ? to->record_stream(compute_stream) : void();
            }
        } else {
            stream_wait(compute_stream, comm_stream);
        }

        // Switch back compute stream
        if (allocate_on_comm_stream)
            at::cuda::setCurrentCUDAStream(compute_stream);

        // Return values
        return {combined_x, combined_topk_weights, event};
    }

    void clean_low_latency_buffer(int num_max_dispatch_tokens_per_rank, int hidden, int num_experts) {
        EP_HOST_ASSERT(low_latency_mode);

        auto layout = LowLatencyLayout(rdma_buffer_ptr, num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts, use_direct);
        auto clean_meta_0 = layout.buffers[0].clean_meta();
        auto clean_meta_1 = layout.buffers[1].clean_meta();

        auto check_boundary = [=](void* ptr, size_t num_bytes) {
            auto offset = reinterpret_cast<int64_t>(ptr) - reinterpret_cast<int64_t>(rdma_buffer_ptr);
            EP_HOST_ASSERT(0 <= offset and offset + num_bytes <= num_rdma_bytes);
        };
        check_boundary(clean_meta_0.first, clean_meta_0.second * sizeof(int64_t));
        check_boundary(clean_meta_1.first, clean_meta_1.second * sizeof(int64_t));

        internode_ll::clean_low_latency_buffer(clean_meta_0.first, clean_meta_0.second,
                                               clean_meta_1.first, clean_meta_1.second,
                                               at::cuda::getCurrentCUDAStream());
    }

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, torch::Tensor, std::optional<EventHandle>, std::optional<std::function<void()>>>
    low_latency_dispatch(const torch::Tensor& x, const torch::Tensor& topk_idx,
                                 const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
                                 const std::optional<torch::Tensor>& dispatch_wait_recv_cost_stats,
                                 int num_max_dispatch_tokens_per_rank, int num_experts,
                                 bool use_fp8, bool round_scale, bool use_ue8m0, bool use_mxfp4,
                                 bool async, bool return_recv_hook, bool use_int8, int quant_size, bool mxfp4_scale_row_major) {
        constexpr int kNumMaxScales = 256;
        EP_HOST_ASSERT(low_latency_mode);
        if (use_fp8 or use_mxfp4) EP_HOST_ASSERT(hggcCompCap >= 89);

        // Tensor checks
        // By default using `ptp128c` FP8 cast
        EP_HOST_ASSERT(x.dim() == 2 and x.is_contiguous() and x.scalar_type() == torch::kBFloat16);
        EP_HOST_ASSERT(x.size(1) % sizeof(int4) == 0 and x.size(1) % quant_size == 0);
        EP_HOST_ASSERT(topk_idx.dim() == 2 and topk_idx.is_contiguous());
        EP_HOST_ASSERT_MSG(x.size(0) == topk_idx.size(0) and x.size(0) <= num_max_dispatch_tokens_per_rank,
                           "x.size(0)=" << x.size(0)
                           << " topk_idx.size(0)=" << topk_idx.size(0)
                           << " num_max_dispatch_tokens_per_rank=" << num_max_dispatch_tokens_per_rank);
        EP_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt64);
        EP_HOST_ASSERT(num_experts % num_ranks == 0);
        if (cumulative_local_expert_recv_stats.has_value()) {
            EP_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt);
            EP_HOST_ASSERT(cumulative_local_expert_recv_stats->dim() == 1 and cumulative_local_expert_recv_stats->is_contiguous());
            EP_HOST_ASSERT(cumulative_local_expert_recv_stats->size(0) == num_experts / num_ranks);
        }

        if (dispatch_wait_recv_cost_stats.has_value()) {
            EP_HOST_ASSERT(dispatch_wait_recv_cost_stats->scalar_type() == torch::kInt64);
            EP_HOST_ASSERT(dispatch_wait_recv_cost_stats->dim() == 1 and dispatch_wait_recv_cost_stats->is_contiguous());
            EP_HOST_ASSERT(dispatch_wait_recv_cost_stats->size(0) == num_ranks);
        }

        auto num_tokens = static_cast<int>(x.size(0)), hidden = static_cast<int>(x.size(1));
        auto num_scales = hidden / quant_size, num_topk = static_cast<int>(topk_idx.size(1));
        auto num_local_experts = num_experts / num_ranks;
        EP_HOST_ASSERT(hidden / quant_size <= kNumMaxScales);

        // Buffer control
        LowLatencyLayout layout(rdma_buffer_ptr, num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts, use_direct);
        EP_HOST_ASSERT(layout.total_bytes <= num_rdma_bytes);
        auto buffer = layout.buffers[low_latency_buffer_idx];
        auto next_buffer = layout.buffers[low_latency_buffer_idx ^= 1];

        // Wait previous tasks to be finished
        // NOTES: the hook mode will always use the default stream
        auto compute_stream = at::cuda::getCurrentCUDAStream();
        auto launch_stream = return_recv_hook ? compute_stream : comm_stream;
        EP_HOST_ASSERT(not (async and return_recv_hook));
        if (not return_recv_hook)
            stream_wait(launch_stream, compute_stream);

        // Allocate packed tensors
        torch::Tensor packed_recv_x;
        torch::Tensor packed_recv_src_info;
        auto packed_recv_layout_range = torch::empty({num_local_experts, num_ranks}, torch::dtype(torch::kInt64).device(torch::kCUDA));
        torch::Tensor packed_recv_count;

        if (use_direct) {
            packed_recv_x = torch::from_blob(buffer.dispatch_rdma_packed_recv_x_buffer,
                                             {num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank, hidden >> (use_mxfp4 ? 1 : 0)},
                                             x.options().dtype(use_mxfp4 ? torch::kUInt8 : (use_fp8 ? torch::kFloat8_e4m3fn: (use_int8 ? torch::kInt8 : torch::kBFloat16))));
            packed_recv_src_info = torch::from_blob(buffer.dispatch_rdma_packed_recv_src_info_buffer,
                                                    {num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank},
                                                    torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
            packed_recv_count = torch::empty(
                {num_local_experts},
                torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        } else {
            packed_recv_x = torch::empty({num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank, hidden >> (use_mxfp4 ? 1 : 0)},
                                         x.options().dtype(use_mxfp4 ? torch::kUInt8 : (use_fp8 ? torch::kFloat8_e4m3fn: (use_int8 ? torch::kInt8 : torch::kBFloat16))));
            packed_recv_src_info = torch::empty({num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank}, torch::dtype(torch::kInt64).device(torch::kCUDA));
            packed_recv_count = torch::empty({num_local_experts}, torch::dtype(torch::kInt32).device(torch::kCUDA));
        }

        // Allocate column-majored scales
        auto packed_recv_x_scales = std::optional<torch::Tensor>();
        void* packed_recv_x_scales_ptr = nullptr;
        // EP_HOST_ASSERT((num_ranks * num_max_dispatch_tokens_per_rank) % 4 == 0 and "TMA requires the number of tokens to be multiple of 4");

        if (use_fp8 or use_int8) {
            // TODO: support unaligned cases
            EP_HOST_ASSERT(hidden % 512 == 0);
            const bool is_per_token = (quant_size == hidden);
            if (use_direct and is_per_token) {
                packed_recv_x_scales = torch::from_blob(buffer.dispatch_rdma_packed_recv_x_scales_buffer,
                                                        {num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank, num_scales},
                                                        torch::dtype(torch::kFloat32).device(torch::kCUDA));
            } else {
                if (not use_ue8m0) {
                    packed_recv_x_scales = torch::empty({num_local_experts, num_scales, num_ranks * num_max_dispatch_tokens_per_rank},
                                                        torch::dtype(torch::kFloat32).device(torch::kCUDA));
                } else {
                    EP_HOST_ASSERT(round_scale);
                    packed_recv_x_scales = torch::empty({num_local_experts, num_scales / (int)sizeof(int), num_ranks * num_max_dispatch_tokens_per_rank},
                                                        torch::dtype(torch::kInt).device(torch::kCUDA));
                }
                packed_recv_x_scales = torch::transpose(packed_recv_x_scales.value(), 1, 2);
            }
            packed_recv_x_scales_ptr = packed_recv_x_scales->data_ptr();
        } else if (use_mxfp4) {
            // Row-major is zero-copy in direct mode (sender writes the final layout
            // via contiguous remote int4 writes). Col-major used to be zero-copy
            // too, but the strided 2-byte remote writes hurt P2P throughput, so
            // direct mode now reshapes a row-major intermediate -> col-major at
            // recv (independent tensor, same as the legacy path).
            const int num_total_tokens = num_ranks * num_max_dispatch_tokens_per_rank;
            if (mxfp4_scale_row_major) {
                if (use_direct) {
                    packed_recv_x_scales = torch::from_blob(buffer.dispatch_rdma_packed_recv_x_scales_buffer,
                                                            {num_local_experts, num_total_tokens, num_scales / (int)sizeof(int32_t)},
                                                            torch::dtype(torch::kInt).device(torch::kCUDA));
                } else {
                    packed_recv_x_scales = torch::empty({num_local_experts, num_total_tokens, num_scales / (int)sizeof(int32_t)},
                                                        torch::dtype(torch::kInt).device(torch::kCUDA));
                }
            } else {
                packed_recv_x_scales = torch::empty({num_local_experts, num_scales / (int)sizeof(uint16_t), num_total_tokens},
                                                    torch::dtype(torch::kUInt16).device(torch::kCUDA));
                packed_recv_x_scales = torch::transpose(packed_recv_x_scales.value(), 1, 2);
            }
            packed_recv_x_scales_ptr = packed_recv_x_scales->data_ptr();
        }

        // Kernel launch
        auto next_clean_meta = next_buffer.clean_meta();
        auto launcher = [=](int phases) {
            if (use_direct) {
                internode_ll::dispatch_direct(packed_recv_x.data_ptr(), packed_recv_x_scales_ptr,
                                              packed_recv_src_info.data_ptr<int64_t>(), packed_recv_layout_range.data_ptr<int64_t>(),
                                              packed_recv_count.data_ptr<int>(),
                                              cumulative_local_expert_recv_stats.has_value() ? cumulative_local_expert_recv_stats->data_ptr<int>() : nullptr,
                                              dispatch_wait_recv_cost_stats.has_value() ? dispatch_wait_recv_cost_stats->data_ptr<int64_t>() : nullptr,
                                              buffer.dispatch_rdma_recv_count_buffer, buffer.dispatch_rdma_recv_begin_buffer,
                                              buffer.dispatch_rdma_packed_recv_count_buffer, buffer.dispatch_rdma_packed_recv_x_scales_buffer,
                                              buffer.dispatch_rdma_send_buffer,
                                              x.data_ptr(), topk_idx.data_ptr<int64_t>(),
                                              next_clean_meta.first, next_clean_meta.second,
                                              num_tokens, hidden, num_max_dispatch_tokens_per_rank,
                                              num_topk, num_experts, rank, num_ranks,
                                              use_fp8, round_scale, use_ue8m0, use_int8, use_mxfp4, mxfp4_scale_row_major, quant_size,
                                              workspace, num_device_sms, launch_stream, phases, profiler_ptr);
            } else {
                internode_ll::dispatch(packed_recv_x.data_ptr(), packed_recv_x_scales_ptr,
                                       packed_recv_src_info.data_ptr<int64_t>(), packed_recv_layout_range.data_ptr<int64_t>(),
                                       packed_recv_count.data_ptr<int>(),
                                       cumulative_local_expert_recv_stats.has_value() ? cumulative_local_expert_recv_stats->data_ptr<int>() : nullptr,
                                       dispatch_wait_recv_cost_stats.has_value() ? dispatch_wait_recv_cost_stats->data_ptr<int64_t>() : nullptr,
                                       buffer.dispatch_rdma_recv_data_buffer, buffer.dispatch_rdma_recv_count_buffer,
                                       buffer.dispatch_rdma_send_buffer,
                                       x.data_ptr(), topk_idx.data_ptr<int64_t>(),
                                       next_clean_meta.first, next_clean_meta.second,
                                       num_tokens, hidden, num_max_dispatch_tokens_per_rank,
                                       num_topk, num_experts, rank, num_ranks, use_fp8, round_scale, use_ue8m0, use_mxfp4,
                                       workspace, num_device_sms, launch_stream, phases, use_int8, quant_size, hggcCompCap,
                                       profiler_ptr, icn_use, mxfp4_scale_row_major);
            }
        };
        launcher(return_recv_hook ? LOW_LATENCY_SEND_PHASE : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE));

        // Wait streams
        std::optional<EventHandle> event;
        if (async) {
            // NOTES: we must ensure the all tensors will not be deallocated before the stream-wait happens,
            // so in Python API, we must wrap all tensors into the event handle.
            event = EventHandle(launch_stream);
        } else if (not return_recv_hook) {
            stream_wait(compute_stream, launch_stream);
        }

        // Receiver callback
        std::optional<std::function<void()>> recv_hook = std::nullopt;
        if (return_recv_hook)
            recv_hook = [=]() { launcher(LOW_LATENCY_RECV_PHASE); };

        // Return values
        return {packed_recv_x, packed_recv_x_scales, packed_recv_count, packed_recv_src_info, packed_recv_layout_range, event, recv_hook};
    }

    std::tuple<torch::Tensor, std::optional<EventHandle>, std::optional<std::function<void()>>>
    low_latency_combine(const torch::Tensor& x, const torch::Tensor& topk_idx, const torch::Tensor& topk_weights,
                                const torch::Tensor& src_info, const torch::Tensor& layout_range,
                                bool overlap, const std::optional<torch::Tensor>& packed_recv_count,
                                const std::optional<torch::Tensor>& comp_signal, int block_m, int threshold, int num_sms,
                                const std::optional<torch::Tensor>& combine_wait_recv_cost_stats,
                                int num_max_dispatch_tokens_per_rank, int num_experts,
                                bool zero_copy, bool async, bool return_recv_hook,
                                bool use_fp8, bool round_scale, bool use_int8, int quant_size,
                                const std::optional<torch::Tensor>& out) {
        constexpr int kMinBlockM = 16;
        EP_HOST_ASSERT(low_latency_mode);
        EP_HOST_ASSERT((!overlap || return_recv_hook) and "Overlap mode requires return_recv_hook=True");

        // Tensor checks
        EP_HOST_ASSERT(x.dim() == 3 and x.is_contiguous() and x.scalar_type() == torch::kBFloat16);
        EP_HOST_ASSERT(x.size(0) == num_experts / num_ranks);
        EP_HOST_ASSERT(x.size(1) == num_ranks * num_max_dispatch_tokens_per_rank);
        EP_HOST_ASSERT(x.size(2) % sizeof(int4) == 0 and x.size(2) % 128 == 0);
        EP_HOST_ASSERT(topk_idx.dim() == 2 and topk_idx.is_contiguous());
        EP_HOST_ASSERT(topk_idx.size(0) == topk_weights.size(0) and topk_idx.size(1) == topk_weights.size(1));
        EP_HOST_ASSERT(topk_idx.scalar_type() == torch::kInt64);
        EP_HOST_ASSERT(topk_weights.dim() == 2 and topk_weights.is_contiguous());
        EP_HOST_ASSERT(topk_weights.size(0) <= num_max_dispatch_tokens_per_rank);
        EP_HOST_ASSERT(topk_weights.scalar_type() == torch::kFloat32);
        EP_HOST_ASSERT(src_info.dim() == 2 and src_info.is_contiguous());
        EP_HOST_ASSERT(src_info.scalar_type() == torch::kInt64 and x.size(0) == src_info.size(0));
        EP_HOST_ASSERT(layout_range.dim() == 2 and layout_range.is_contiguous());
        EP_HOST_ASSERT(layout_range.scalar_type() == torch::kInt64);
        EP_HOST_ASSERT(layout_range.size(0) == num_experts / num_ranks and layout_range.size(1) == num_ranks);

        if (comp_signal.has_value()) {
            EP_HOST_ASSERT(comp_signal->dim() == 1 and comp_signal->is_contiguous());
            EP_HOST_ASSERT(comp_signal->scalar_type() == torch::kInt32);
            EP_HOST_ASSERT(comp_signal->size(0) == num_experts / num_ranks * ceil_div(num_ranks * num_max_dispatch_tokens_per_rank, kMinBlockM));
        }

        if (combine_wait_recv_cost_stats.has_value()) {
            EP_HOST_ASSERT(combine_wait_recv_cost_stats->scalar_type() == torch::kInt64);
            EP_HOST_ASSERT(combine_wait_recv_cost_stats->dim() == 1 and combine_wait_recv_cost_stats->is_contiguous());
            EP_HOST_ASSERT(combine_wait_recv_cost_stats->size(0) == num_ranks);
        }

        auto hidden = static_cast<int>(x.size(2));
        auto num_local_experts = num_experts / num_ranks, num_topk = static_cast<int>(topk_weights.size(1));
        auto num_combined_tokens = static_cast<int>(topk_weights.size(0));

        // Buffer control
        LowLatencyLayout layout(rdma_buffer_ptr, num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts, use_direct);
        EP_HOST_ASSERT(layout.total_bytes <= num_rdma_bytes);
        auto buffer = layout.buffers[low_latency_buffer_idx];
        auto next_buffer = layout.buffers[low_latency_buffer_idx ^= 1];

        // Wait previous tasks to be finished
        // NOTES: the hook mode will always use the default stream
        auto compute_stream = at::cuda::getCurrentCUDAStream();
        auto launch_stream = return_recv_hook ? compute_stream : comm_stream;
        EP_HOST_ASSERT(not (async and return_recv_hook));
        if (not return_recv_hook)
            stream_wait(launch_stream, compute_stream);

        // Allocate output tensor
        torch::Tensor combined_x;
        if (out.has_value()) {
            EP_HOST_ASSERT(out->dim() == 2 and out->is_contiguous());
            EP_HOST_ASSERT(out->size(0) == num_combined_tokens and out->size(1) == hidden);
            EP_HOST_ASSERT(out->scalar_type() == x.scalar_type());
            combined_x = out.value();
        } else {
            combined_x = torch::empty({num_combined_tokens, hidden}, x.options());
        }

        // Kernel launch
        auto next_clean_meta = next_buffer.clean_meta();
        auto launcher = [=](int phases) {
            internode_ll::combine(combined_x.data_ptr(),
                                  buffer.combine_rdma_recv_data_buffer, buffer.combine_rdma_recv_flag_buffer,
                                  buffer.combine_rdma_send_buffer,
                                  x.data_ptr(), topk_idx.data_ptr<int64_t>(), topk_weights.data_ptr<float>(),
                                  src_info.data_ptr<int64_t>(), layout_range.data_ptr<int64_t>(),
                                  overlap, packed_recv_count.has_value() ? packed_recv_count->data_ptr<int>() : nullptr,
                                  comp_signal.has_value() ? comp_signal->data_ptr<int>() : nullptr, block_m, threshold,
                                  combine_wait_recv_cost_stats.has_value() ? combine_wait_recv_cost_stats->data_ptr<int64_t>() : nullptr,
                                  next_clean_meta.first, next_clean_meta.second,
                                  num_combined_tokens, hidden, num_max_dispatch_tokens_per_rank,
                                  num_topk, num_experts, rank, num_ranks,
                                  workspace, num_device_sms, num_sms, launch_stream,
                                  phases, zero_copy, combine_quant_type ? (combine_quant_type == CombineQuantType::COMBINE_QUANT_TYPE_FP8) : use_fp8, round_scale,
                                  combine_quant_type ? (combine_quant_type == CombineQuantType::COMBINE_QUANT_TYPE_INT8) : use_int8,
                                  combine_quant_size ? combine_quant_size : quant_size,
                                  hggcCompCap, profiler_ptr, icn_use);
        };
        launcher(return_recv_hook ? LOW_LATENCY_SEND_PHASE : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE));

        // Wait streams
        std::optional<EventHandle> event;
        if (async) {
            // NOTES: we must ensure the all tensors will not be deallocated before the stream-wait happens,
            // so in Python API, we must wrap all tensors into the event handle.
            event = EventHandle(launch_stream);
        } else if (not return_recv_hook) {
            stream_wait(compute_stream, launch_stream);
        }

        // Receiver callback
        std::optional<std::function<void()>> recv_hook = std::nullopt;
        if (return_recv_hook)
            recv_hook = [=]() { launcher(LOW_LATENCY_RECV_PHASE); };

        // Return values
        return {combined_x, event, recv_hook};
    }

    torch::Tensor
    get_next_low_latency_combine_buffer(int num_max_dispatch_tokens_per_rank, int hidden, int num_experts, torch::ScalarType dtype, int quant_size) const {
        LowLatencyLayout layout(rdma_buffer_ptr, num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts, use_direct);

        auto buffer = layout.buffers[low_latency_buffer_idx];
        bool quant = not (dtype == torch::kBFloat16);
        int numScales = ceil_div(hidden, quant_size);
        size_t num_bytes_per_combine_msg = quant ? hidden * elementSize(dtype) + numScales * sizeof(float) : hidden * elementSize(torch::kBFloat16);
        EP_HOST_ASSERT(buffer.num_bytes_per_combine_msg >= num_bytes_per_combine_msg);
        num_bytes_per_combine_msg = align<size_t>(num_bytes_per_combine_msg, SIZE_512B);
        auto num_msg_elems = static_cast<int>(num_bytes_per_combine_msg / elementSize(dtype));

        return torch::from_blob(buffer.combine_rdma_send_buffer_data_start,
                                {num_experts / num_ranks, num_ranks * num_max_dispatch_tokens_per_rank, num_msg_elems},
                                {num_ranks * num_max_dispatch_tokens_per_rank * num_msg_elems, num_msg_elems, 1},
                                torch::TensorOptions().dtype(dtype).device(torch::kCUDA));
    }

    void wait(int period_us) {
        auto compute_stream = at::cuda::getCurrentCUDAStream();
        internode_ll::sleep(period_us, compute_stream);
    }

    void barrier() {
#ifdef DEEPEP_LEGACY_BACKEND_GIN
        internode_ll::gin_world_barrier(at::cuda::getCurrentCUDAStream());
#else
        nvshmemx_barrier_all_on_stream(at::cuda::getCurrentCUDAStream());
#endif
    }

    void set_timeout_seconds(int64_t timeout_secs){
        int  clock_rate_khz;
        HGGC_CHECK(hggcDeviceGetAttribute(&clock_rate_khz, hggcDevAttrClockRate, device_id));
        this->timeout_secs = timeout_secs;
        this->timeout_cycles = clock_rate_khz * timeout_secs * 1000;
    }

};

static void register_apis(pybind11::module_& m) {
    // The backend is chosen at build time; Python defaults to it and refuses to
    // request the other one (see `deep_ep.Buffer.__init__`).
    m.def("get_compiled_backend", []() { return std::string(kCompiledBackendName); });

    pybind11::class_<Config>(m, "Config")
        .def(pybind11::init<int, int, int, int, int>(),
             py::arg("num_sms") = 20,
             py::arg("num_max_nvl_chunked_send_tokens") = 6, py::arg("num_max_nvl_chunked_recv_tokens") = 256,
             py::arg("num_max_rdma_chunked_send_tokens") = 6, py::arg("num_max_rdma_chunked_recv_tokens") = 256)
        .def("get_nvl_buffer_size_hint", &Config::get_nvl_buffer_size_hint)
        .def("get_rdma_buffer_size_hint", &Config::get_rdma_buffer_size_hint)
        .def("get_num_sms", &Config::get_num_sms);
    m.def("get_low_latency_rdma_size_hint", &get_low_latency_rdma_size_hint);
    m.def("get_hgml_device_count", &get_hgml_device_count);

    pybind11::class_<shared_memory::FabricProbe>(m, "FabricProbe")
        .def(pybind11::init<>())
        .def("init", &shared_memory::FabricProbe::init)
        .def("release", &shared_memory::FabricProbe::release)
        .def("is_valid", &shared_memory::FabricProbe::is_valid)
        .def("size", &shared_memory::FabricProbe::size)
        .def("get_handle_bytes", [](const shared_memory::FabricProbe& self) {
            if (not self.is_valid())
                return pybind11::bytes();
            return pybind11::bytes(
                reinterpret_cast<const char*>(&self.fabric_handle()),
                sizeof(HGmemFabricHandle));
        })
        .def_static("try_import", [](const pybind11::bytes& handle_bytes, size_t size) {
            const std::string buf = handle_bytes;
            return shared_memory::FabricProbe::try_import(buf.data(), buf.size(), size);
        });

    pybind11::class_<EventHandle>(m, "EventHandle")
        .def(pybind11::init<>())
        .def("current_stream_wait", &EventHandle::current_stream_wait);

    pybind11::class_<Buffer>(m, "Buffer")
        .def(pybind11::init<int, int, int, int64_t, int64_t, bool, bool, bool, int, int>())
        .def("is_available", &Buffer::is_available)
        .def("get_num_rdma_ranks", &Buffer::get_num_rdma_ranks)
        .def("get_rdma_rank", &Buffer::get_rdma_rank)
        .def("get_root_rdma_rank", &Buffer::get_root_rdma_rank)
        .def("set_profiler", &Buffer::set_profiler)
        .def("dump_profiler", &Buffer::dump_profiler)
        .def("get_local_device_id", &Buffer::get_local_device_id)
        .def("get_local_ipc_handle", &Buffer::get_local_ipc_handle)
        .def("get_local_nvshmem_unique_id", &Buffer::get_local_nvshmem_unique_id)
        .def("get_local_pccl_unique_id", &Buffer::get_local_pccl_unique_id)
        .def("get_local_buffer_tensor", &Buffer::get_local_buffer_tensor)
        .def("get_comm_stream", &Buffer::get_comm_stream)
        .def("sync", &Buffer::sync)
        .def("wait", &Buffer::wait)
        .def("barrier", &Buffer::barrier)
        .def("destroy", &Buffer::destroy)
        .def("get_dispatch_layout", &Buffer::get_dispatch_layout)
        .def("intranode_dispatch", &Buffer::intranode_dispatch)
        .def("intranode_combine", &Buffer::intranode_combine)
        .def("internode_dispatch", &Buffer::internode_dispatch)
        .def("internode_combine", &Buffer::internode_combine)
        .def("clean_low_latency_buffer", &Buffer::clean_low_latency_buffer)
        .def("low_latency_dispatch", &Buffer::low_latency_dispatch)
        .def("low_latency_combine", &Buffer::low_latency_combine)
        .def("get_next_low_latency_combine_buffer", &Buffer::get_next_low_latency_combine_buffer)
        .def("get_hgml_device_index", &Buffer::get_hgml_device_index)
        .def("set_timeout_seconds", &Buffer::set_timeout_seconds);
}

} // namespace deep_ep::legacy
