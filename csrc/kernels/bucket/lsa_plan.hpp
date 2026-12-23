#pragma once

#include <algorithm>
#include <cstdint>

#include <ATen/cuda/CUDAContext.h>
#include <pccl.h>

#include <deep_ep/comm/bucket.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/layout/bucket/chunk.cuh>
#include <deep_ep/layout/bucket/lsa_sync.cuh>

#include "../../runtime/jit.hpp"
#include "../../utils/format.hpp"
#include "lsa_topo.hpp"

namespace deep_ep::bucket {

// Tracks the persistent Ring slot layout used on a context so any dynamic `num_sms` tier
// change triggers entry/exit synchronization before repurposing `ChunkStorage`.
struct LsaRingLayout {
    int num_sms = 0;
    int num_channels_per_sm = 0;
    int slot_bytes = 0;
    int active_channels = 0;

    bool operator==(const LsaRingLayout& other) const {
        return num_sms == other.num_sms and
               num_channels_per_sm == other.num_channels_per_sm and
               slot_bytes == other.slot_bytes and
               active_channels == other.active_channels;
    }

    bool operator!=(const LsaRingLayout& other) const {
        return not (*this == other);
    }
};

struct LsaCollectivePlan {
    bool use_ring = false;
    bool use_multi_ring = false;

    // Ring schedule (valid when `use_ring` is true)
    static constexpr int kNumRingSlots = 4;
    static constexpr int kNumRingThreads = 1024;
    LsaRingLayout ring_layout = {};
    int max_slice_bytes = 0;

    // Direct schedule (valid when `use_ring` is false)
    static constexpr int kNumDirectThreads = 512;
    static constexpr int kNumPeersPerBatch = 4;
    int active_sms = 0;
    int num_blocks_per_step = 1;
};

// Empirical bus-bandwidth and latency parameters for choosing between Direct Pull and Ring Push
// on pure-LSA domains (calibrated across M890P switch and ZW810E direct-connect fabrics).
struct LsaCostModel {
    static constexpr int64_t kMinRingShardBytes = 64 * 1024;
    static constexpr int64_t kFallbackL2Bytes = 32 * 1024 * 1024;

    // Steady-state bus-bandwidth efficiency relative to sustainable per-rank ICN bandwidth.
    static constexpr double kRingRsEff = 0.915;
    static constexpr double kRingArEff = 0.935;
    static constexpr double kRingSaturationSms = 8.0;

    static constexpr double kDirectRsBaseEff = 0.74;
    static constexpr double kDirectArBaseEff = 0.83;
    static constexpr double kDirectRsRankDecay = 0.0015;
    static constexpr double kDirectArRankDecay = 0.0055;
    static constexpr double kDirectSaturationSms = 9.0;

    // Multi-hop attenuation for direct all-to-all pull/push on non-switch mesh topologies.
    static constexpr double kMeshDirectBase = 0.15;
    static constexpr double kMeshDirectDensitySlope = 0.35;
    static constexpr double kMeshDirectMin = 0.25;
    static constexpr double kMeshDirectMax = 0.55;

    // Startup and propagation latencies (microseconds).
    static constexpr double kBaseLaunchLatencyUs = 6.0;
    static constexpr double kDirectBarrierPerRankUs = 0.4;
    static constexpr double kRingPerHopLatencyUs = 3.0;
};

static inline LsaCollectivePlan plan_lsa_collective(
    const int num_nvl_ranks,
    const int num_sms,
    const int64_t total_shard_bytes,
    const float nvl_bandwidth,
    const bool is_all_reduce,
    const int64_t l2_bytes,
    const LsaTopology& topo) {
    LsaCollectivePlan plan;

    const bool multi_ring = (not topo.is_switch) and topo.num_rings > 1 and
                            num_nvl_ranks <= layout::LsaRingTable::kMaxRanks;

    // Ring channel geometry depends only on `(topo, num_nvl_ranks, num_sms)` — never on payload size —
    // so persistent per-channel slots remain fixed across consecutive steady-state calls.
    const int max_ch_per_sm = num_sms <= 16 ? 8 : (num_sms <= 32 ? 4 : (num_sms <= 64 ? 2 : 1));
    int target_ch_per_sm = 2;
    if (multi_ring) {
        // On direct-connect meshes, use 2 channels/SM up to 32 SMs (1 above 32) to overlap
        // per-step fence/wait bubbles inside each SM while ensuring at least one channel per ring.
        target_ch_per_sm = num_sms <= 32 ? 2 : 1;
        while (target_ch_per_sm < max_ch_per_sm and num_sms * target_ch_per_sm < topo.num_rings)
            target_ch_per_sm *= 2;
    } else {
        // Switch fabric: larger domains (>16 / >32 ranks) use fewer, wider channels per SM to cut
        // cross-node signal/fence traffic and keep per-channel transfer bursts large.
        target_ch_per_sm = num_nvl_ranks <= 16 ? 8 : (num_nvl_ranks <= 32 ? 4 : 2);
    }
    const int num_channels_per_sm = std::min(target_ch_per_sm, max_ch_per_sm);
    const int total_channels = num_sms * num_channels_per_sm;
    // Match `ring_idx` interleaving (`sm_idx % num_rings` when `num_sms >= num_rings`,
    // `chan_idx % num_rings` otherwise) so every disjoint ring gets identical channel load.
    const int active_channels = (multi_ring and total_channels >= topo.num_rings)
        ? (num_sms >= topo.num_rings
               ? ((num_sms / topo.num_rings) * topo.num_rings * num_channels_per_sm)
               : ((total_channels / topo.num_rings) * topo.num_rings))
        : total_channels;

    const int64_t desired_slot_bytes = std::min<int64_t>(
        int64_t(2 * 1024 * 1024),
        int64_t(4 * 1024 * 1024) / num_channels_per_sm);
    const int64_t max_slot_bytes =
        (layout::ChunkStorage::kNumBytes /
         (static_cast<int64_t>(total_channels) * LsaCollectivePlan::kNumRingSlots)) &
        ~int64_t(4095);
    const int slot_bytes = static_cast<int>(std::min(desired_slot_bytes, max_slot_bytes));

    // Unified bus-bandwidth analytical cost model driven by runtime-probed `nvl_bandwidth`
    // (`bytes/s`, already scaled to sustainable fabric bandwidth = 0.9 * raw link rate).
    // True per-rank wire traffic is `(N - 1) * shard_bytes` for RS and `2 * (N - 1) * shard_bytes` for AR.
    const double nvl_gbs = std::max(1.0, static_cast<double>(nvl_bandwidth) / 1e9);
    const double wire_bytes =
        static_cast<double>(total_shard_bytes) * (num_nvl_ranks - 1) * (is_all_reduce ? 2.0 : 1.0);

    const double ring_eff =
        (is_all_reduce ? LsaCostModel::kRingArEff : LsaCostModel::kRingRsEff) *
        std::min(1.0, num_sms / LsaCostModel::kRingSaturationSms);
    const double direct_base_eff =
        is_all_reduce ? LsaCostModel::kDirectArBaseEff : LsaCostModel::kDirectRsBaseEff;
    const double direct_decay = 1.0 / (1.0 +
        (is_all_reduce ? LsaCostModel::kDirectArRankDecay : LsaCostModel::kDirectRsRankDecay) *
        std::max(0, num_nvl_ranks - 8));
    const double mesh_direct_factor = topo.is_switch
        ? 1.0
        : std::clamp(LsaCostModel::kMeshDirectBase +
                         LsaCostModel::kMeshDirectDensitySlope * static_cast<double>(topo.direct_pair_density),
                     LsaCostModel::kMeshDirectMin, LsaCostModel::kMeshDirectMax);
    const double direct_eff = direct_base_eff * direct_decay * mesh_direct_factor *
                              std::min(1.0, num_sms / LsaCostModel::kDirectSaturationSms);

    const double ring_busbw_gbs = ring_eff * nvl_gbs * static_cast<double>(topo.ring_bw_fraction);
    const double direct_busbw_gbs = direct_eff * nvl_gbs;

    const double direct_lat_us = LsaCostModel::kBaseLaunchLatencyUs +
                                 LsaCostModel::kDirectBarrierPerRankUs * num_nvl_ranks;
    const double ring_hops = static_cast<double>(num_nvl_ranks - 1) * (is_all_reduce ? 2.0 : 1.0);
    const double ring_lat_us = LsaCostModel::kBaseLaunchLatencyUs +
                               LsaCostModel::kRingPerHopLatencyUs * ring_hops;

    const double direct_est_us = direct_lat_us + wire_bytes / (direct_busbw_gbs * 1e3);
    const double ring_est_us = ring_lat_us + wire_bytes / (ring_busbw_gbs * 1e3);

    plan.use_ring = num_nvl_ranks >= 2 and
                    total_shard_bytes >= LsaCostModel::kMinRingShardBytes and
                    slot_bytes >= LsaCostModel::kMinRingShardBytes and
                    total_channels <= layout::LsaSyncSignals::kNumMaxRingChannels and
                    (not multi_ring or total_channels >= topo.num_rings) and
                    ring_est_us < direct_est_us;

    if (plan.use_ring) {
        plan.use_multi_ring = multi_ring;
        plan.ring_layout = {num_sms, num_channels_per_sm, slot_bytes, active_channels};
        const int64_t effective_l2 = l2_bytes > 0 ? l2_bytes : LsaCostModel::kFallbackL2Bytes;
        // Keep shards that fit inside L2 as a single slice on >=16 ranks to avoid multiplying
        // the `(N - 1)`-hop pipeline latency across multiple slices.
        const int64_t l2_slice_budget = num_nvl_ranks >= 16 ? effective_l2 : (effective_l2 / 2);
        const int64_t per_ch_bytes = math::ceil_div<int64_t>(total_shard_bytes, active_channels);
        int max_slice_bytes = slot_bytes;
        if (total_shard_bytes > l2_slice_budget or per_ch_bytes > slot_bytes) {
            const int64_t target_slice = total_shard_bytes > l2_slice_budget
                ? std::clamp<int64_t>((effective_l2 / 2) / active_channels, LsaCostModel::kMinRingShardBytes, slot_bytes)
                : static_cast<int64_t>(slot_bytes);
            const int64_t num_slices = math::ceil_div<int64_t>(per_ch_bytes, target_slice);
            const int64_t even_slice = math::align<int64_t>(math::ceil_div<int64_t>(per_ch_bytes, num_slices), 512);
            max_slice_bytes = static_cast<int>(std::clamp<int64_t>(even_slice, LsaCostModel::kMinRingShardBytes, slot_bytes));
        }
        plan.max_slice_bytes = max_slice_bytes;
    } else {
        constexpr int kNumWarpsPerSM = LsaCollectivePlan::kNumDirectThreads / 32;
        const int64_t total_blocks = std::max<int64_t>(1, total_shard_bytes / 512);
        // On large cross-node domains (>16 ranks), cap active CTAs to the shard's block count
        // to avoid redundant cross-node barrier atomics on tiny payloads.
        const int min_active_sms = std::min(2, num_sms);
        const int active_sms = num_nvl_ranks > 16
            ? static_cast<int>(std::clamp<int64_t>(math::ceil_div<int64_t>(total_blocks, kNumWarpsPerSM), min_active_sms, num_sms))
            : num_sms;
        const int64_t total_warps = static_cast<int64_t>(active_sms) * kNumWarpsPerSM;
        plan.active_sms = active_sms;
        plan.num_blocks_per_step = total_blocks >= total_warps * 4 ? 4
                                 : (total_blocks >= total_warps * 2 ? 2 : 1);
    }
    return plan;
}

static inline bool resolve_ring_sync_slots(
    const bool is_multi_context,
    const LsaRingLayout& current_layout,
    LsaRingLayout& last_layout) {
    const bool layout_changed = last_layout.slot_bytes != 0 and last_layout != current_layout;
    last_layout = current_layout;
    return is_multi_context or layout_changed;
}

template <bool kIsAllReduce>
static inline void launch_lsa_ring_collective(
    const pcclDevComm_t& pccl_dev_comm, const pcclWindow_t& window,
    void* workspace, void* buffer,
    const int num_nvl_ranks, const int num_sms,
    const int64_t num_timeout_cycles, const float scale,
    const int num_buckets, const comm::BucketList& buckets,
    const int context_idx, const bool is_multi_context,
    const LsaTopology& lsa_topo,
    const LsaCollectivePlan& plan,
    LsaRingLayout& last_ring_layout,
    const at::cuda::CUDAStream& stream) {
    const bool sync_slots = resolve_ring_sync_slots(
        is_multi_context, plan.ring_layout, last_ring_layout);
    const auto launch_opts = runtime::LaunchOptions {
        .stream = stream,
        .grid_dim = dim3(num_sms, 1, 1),
        .block_dim = dim3(LsaCollectivePlan::kNumRingThreads, 1, 1),
        .cooperative = false,
    };
    const char* jit_name = kIsAllReduce ? "bucket_all_reduce" : "bucket_reduce_scatter";
    const char* fn_name = plan.use_multi_ring
        ? (kIsAllReduce ? "lsa_multiring_all_reduce" : "lsa_multiring_reduce_scatter")
        : (kIsAllReduce ? "lsa_ring_all_reduce" : "lsa_ring_reduce_scatter");
    const auto kernel = runtime::get()->compile(jit_name, fmt::format(R"(
#include <deep_ep/impls/bucket/lsa_ring.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::bucket::{}<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)",         fn_name, num_nvl_ranks, num_sms, LsaCollectivePlan::kNumRingThreads,
            num_timeout_cycles, scale != 1.0f, context_idx,
            sync_slots, plan.ring_layout.slot_bytes,
            LsaCollectivePlan::kNumRingSlots, plan.ring_layout.num_channels_per_sm));

    if (plan.use_multi_ring) {
        auto ring_table = lsa_topo.ring_table;
        ring_table.active_channels = plan.ring_layout.active_channels;
        runtime::get()->launch(
            kernel, launch_opts,
            pccl_dev_comm, window, workspace, buffer,
            scale, num_buckets, buckets, plan.max_slice_bytes, ring_table);
    } else {
        runtime::get()->launch(
            kernel, launch_opts,
            pccl_dev_comm, window, workspace, buffer,
            scale, num_buckets, buckets, plan.max_slice_bytes);
    }
}

}  // namespace deep_ep::bucket
