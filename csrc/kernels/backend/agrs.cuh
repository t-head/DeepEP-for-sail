#pragma once

#include <cstdint>
#include <hggc.h>

namespace deep_ep::hggc_driver {

// Pass the small batch by value. Larger batches use the unrestricted CE path.
struct AGRSBatch {
    static constexpr int kRanks = 8;
    static constexpr int kMaxShards = 64;
    struct Shard {
        uint8_t* src;
        int64_t dst_offset;
        int64_t bytes;
    };
    Shard shards[kMaxShards];
    uint8_t* buffers[kRanks];
    int* signals[kRanks];
    int rank, session, count;
};

void launch_agrs(HGstream stream, const AGRSBatch& batch, int blocks, int threads);

}  // namespace deep_ep::hggc_driver
