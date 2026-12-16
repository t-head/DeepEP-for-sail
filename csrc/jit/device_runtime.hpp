#pragma once

#include <mutex>

#include <deep_ep/common/exception.cuh>

#include "../utils/lazy_init.hpp"

namespace deep_ep::jit {

class DeviceRuntime {
    std::mutex mutex;
    int64_t cached_clock_rate = 0;
    std::shared_ptr<hggcDeviceProp> cached_prop;

    std::shared_ptr<hggcDeviceProp> get_prop() {
        std::lock_guard<std::mutex> lock(mutex);
        if (cached_prop == nullptr) {
            int device_idx;
            hggcDeviceProp prop;
            HGGC_RUNTIME_CHECK(hggcGetDevice(&device_idx));
            HGGC_RUNTIME_CHECK(hggcGetDeviceProperties(&prop, device_idx));
            cached_prop = std::make_shared<hggcDeviceProp>(prop);
        }
        return cached_prop;
    }

public:
    int64_t get_clock_rate() {
        std::lock_guard<std::mutex> lock(mutex);
        if (cached_clock_rate == 0) {
            // NOTES: we should convert kHz into Hz
            int device_idx, rate;
            HGGC_RUNTIME_CHECK(hggcGetDevice(&device_idx));
            HGGC_RUNTIME_CHECK(hggcDeviceGetAttribute(&rate, hggcDevAttrClockRate, device_idx));
            cached_clock_rate = static_cast<int64_t>(rate) * 1000ll;
        }
        return cached_clock_rate;
    }

    int get_num_smem_bytes() {
        return static_cast<int>(get_prop()->sharedMemPerBlockOptin) - 1024;
    }

    int get_num_sms() {
        return get_prop()->multiProcessorCount;
    }

    int get_max_threads_per_block() {
        return get_prop()->maxThreadsPerBlock;
    }

    int64_t get_l2_cache_bytes() {
        const auto bytes = static_cast<int64_t>(get_prop()->l2CacheSize);
        return bytes > 0 ? bytes : int64_t(32) * 1024 * 1024;
    }

    std::pair<int, int> get_arch_pair() {
        const auto prop = get_prop();
        return {prop->major, prop->minor};
    }

    int get_arch_major() {
        return get_arch_pair().first;
    }
};

static auto device_runtime = LazyInit<DeviceRuntime>([](){ return std::make_shared<DeviceRuntime>(); });

} // namespace deep_ep::jit
