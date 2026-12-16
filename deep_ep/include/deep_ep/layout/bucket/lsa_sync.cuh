#pragma once

#include <cstdint>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>

namespace deep_ep::layout {

// Per-CTA persistent 2-phase LSA barrier slot (cache-line aligned, O(1) in rank count).
struct alignas(kNumRDMAAlignmentBytes) LsaBlockBarrierSlot {
    uint64_t counter;
    int signals[2];
};

// Per-channel persistent LSA ring synchronization state (cache-line aligned).
// `tail` is updated remotely by prev_rank, `head` is updated remotely by next_rank,
// and `send_seq`/`recv_seq` persist locally across calls without entry/exit grid barriers.
struct alignas(kNumRDMAAlignmentBytes) LsaRingChannelState {
    int64_t tail;
    int64_t head;
    int64_t send_seq;
    int64_t recv_seq;
};

struct alignas(kNumRDMAAlignmentBytes) LsaSyncSignals {
    static constexpr int kNumMaxBlockBarriers = 256;
    static constexpr int kNumMaxRingChannels = 128;

    LsaBlockBarrierSlot block_barriers[kNumMaxBlockBarriers];
    LsaRingChannelState ring_channels[kNumMaxRingChannels];
};
EP_STATIC_ASSERT(sizeof(LsaSyncSignals) <= kNumMaxSignalBytes, "Too many LSA sync signals");

// Compact per-rank multi-ring routing table for direct-connect mesh topologies.
// Passed by value (`__grid_constant__`) only when `kMultiRing` is enabled; switch fabrics
// use zero-overhead `(rank +/- 1) % N` arithmetic without touching this table.
struct LsaRingTable {
    static constexpr int kMaxRings = 32;
    static constexpr int kMaxRanks = 32;

    int num_rings;
    int active_channels;
    uint8_t next_rank[kMaxRings];
    uint8_t prev_rank[kMaxRings];
    // `shards[g][s]` is the shard index processed on ring `g` at RS step `s` (`0 <= s < N`,
    // with `s = 0` equal to `prev_rank[g]` and `s = N - 1` equal to local `rank_idx`).
    // AG step `s` (`1 <= s < N - 1`) forwards `shards[g][s - 1]`.
    uint8_t shards[kMaxRings][kMaxRanks];
};

}  // namespace deep_ep::layout
