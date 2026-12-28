#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace deep_ep::elastic::agrs {

constexpr int kMaxStreams = 4;

inline bool outside_session(uintptr_t src, int64_t bytes, uintptr_t base, int64_t capacity) {
    // Subtract ordered addresses instead of forming an overflowing end pointer.
    return src < base ? static_cast<uintptr_t>(bytes) <= base - src
                      : src - base >= static_cast<uintptr_t>(capacity);
}

inline int copy_streams(int limit, int peers, int count, int64_t total) {
    // Small batches don't amortize the event fan-out and join.
    if (total / count < 64 * 1024 and total <= (4 << 20) / peers)
        return 1;
    return std::min(limit, peers);
}

inline int trcp_blocks(int budget, bool external, int64_t total, int64_t largest) {
    if ((budget == 1 and total > (1 << 20)) or (external and budget < 4 and largest > (8 << 20)))
        return 0;
    return std::min(budget, !external and total >= (4 << 20) ? 2 : 4);
}

struct CopySchedule {
    int streams;
    std::array<int64_t, kMaxStreams> queued{};

    template <typename Emit>
    void add(int64_t bytes, Emit emit) {
        if (bytes == 0)
            return;
        if (streams > 1 and bytes >= streams * (256 << 10)) {
            const int64_t stride = ((bytes - 1) / streams / 4096 + 1) * 4096;
            for (int s = 0; s < streams and s * stride < bytes; ++s) {
                const auto size = std::min(stride, bytes - s * stride);
                queued[s] += size;
                emit(s, s * stride, size);
            }
        } else {
            const auto slot = std::min_element(queued.begin(), queued.begin() + streams);
            *slot += bytes;
            emit(static_cast<int>(slot - queued.begin()), 0, bytes);
        }
    }
};

}  // namespace deep_ep::elastic::agrs
