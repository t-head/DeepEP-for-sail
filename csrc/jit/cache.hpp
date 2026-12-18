#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "kernel_runtime.hpp"

namespace deep_ep::jit {

class KernelRuntimeCache {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<KernelRuntime>> cache;
    std::atomic<uint64_t> cache_generation{0};

public:
    KernelRuntimeCache() = default;

    uint64_t generation() const {
        return cache_generation.load(std::memory_order_acquire);
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        cache.clear();
        cache_generation.fetch_add(1, std::memory_order_release);
    }

    std::shared_ptr<KernelRuntime> get(const std::filesystem::path& dir_path, bool init_sailshmem = false,
                                       bool allow_load = true) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto key = dir_path.string() + (init_sailshmem ? "$$sailshmem" : "$$plain");
        // Hit the runtime cache
        if (const auto iterator = cache.find(key); iterator != cache.end())
            return iterator->second;

        if (not allow_load)
            return nullptr;
        if (KernelRuntime::check_validity(dir_path))
            return cache[key] = std::make_shared<KernelRuntime>(dir_path, init_sailshmem);
        return nullptr;
    }
};

inline auto kernel_runtime_cache = std::make_shared<KernelRuntimeCache>();

} // namespace deep_ep::jit
