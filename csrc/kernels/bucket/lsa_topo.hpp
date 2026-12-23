#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <unistd.h>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hggc_runtime_api.h>
#include <hgml.h>
#include <pccl.h>

#include <deep_ep/common/exception.cuh>
#include <deep_ep/layout/bucket/lsa_sync.cuh>

#include "../comm/api.hpp"

namespace deep_ep::bucket {

// Discovered scale-up interconnect topology for an LSA group.
// Distinguishes full-bisection switch fabrics (where a single canonical `+1` ring saturates
// aggregate ICN bandwidth) from direct-connect meshes/cubes (where edge-disjoint directed
// Hamiltonian rings saturate all parallel physical links simultaneously).
struct LsaTopology {
    bool is_switch = true;
    int num_rings = 1;
    // Effective multi-ring link utilization relative to per-PPU aggregate ICN bandwidth (`<= 1.0`).
    float ring_bw_fraction = 1.0f;
    // Fraction of distinct peer pairs connected by at least one direct ICN link (`1.0` on switch).
    float direct_pair_density = 1.0f;
    layout::LsaRingTable ring_table = {};
};

namespace detail {

struct alignas(8) LocalIcnTopo {
    static constexpr int kMaxLinks = 32;

    uint64_t host_hash = 0;
    uint64_t self_pci = 0;
    int32_t num_switch_links = 0;
    int32_t num_ppu_links = 0;
    int32_t num_direct_links = 0;
    int32_t total_active_links = 0;
    uint64_t peer_pci[kMaxLinks] = {};
};
static_assert(sizeof(LocalIcnTopo) % sizeof(int) == 0);

static inline uint64_t pack_pci_id(const hgmlPciInfo_t& pci) {
    // Bit 63 marks a valid PCI ID so 0000:00:00 cannot collide with the uninitialized 0 sentinel.
    constexpr uint64_t kValidPciBit = uint64_t(1) << 63;
    return kValidPciBit |
           ((static_cast<uint64_t>(pci.domain) & 0x7fffffffu) << 32) |
           (static_cast<uint64_t>(pci.bus & 0xffffu) << 16) |
           static_cast<uint64_t>(pci.device & 0xffffu);
}

static inline uint64_t fnv1a_hostname() {
    char host[256] = {};
    gethostname(host, sizeof(host) - 1);
    uint64_t h = 14695981039346656037ull;
    for (const char* p = host; *p != '\0'; ++ p) {
        h ^= static_cast<uint8_t>(*p);
        h *= 1099511628211ull;
    }
    return h;
}

static inline LocalIcnTopo probe_local_icn_topo(const int device_idx) {
    LocalIcnTopo info;
    info.host_hash = fnv1a_hostname();

    char bus_id[64] = {};
    if (hggcDeviceGetPCIBusId(bus_id, sizeof(bus_id), device_idx) != hggcSuccess)
        return info;
    if (hgmlInit_v2() != HGML_SUCCESS)
        return info;

    hgmlDevice_t dev = nullptr;
    if (hgmlDeviceGetHandleByPciBusId_v2(bus_id, &dev) == HGML_SUCCESS) {
        hgmlPciInfo_t self_pci = {};
        if (hgmlDeviceGetPciInfo_v3(dev, &self_pci) == HGML_SUCCESS)
            info.self_pci = pack_pci_id(self_pci);

        const int max_links = std::min(HGML_ICNLINK_MAX_LINKS, LocalIcnTopo::kMaxLinks);
        for (int l = 0; l < max_links; ++ l) {
            hgmlEnableState_t active = HGML_FEATURE_DISABLED;
            if (hgmlDeviceGetIcnLinkState(dev, static_cast<unsigned int>(l), &active) != HGML_SUCCESS)
                break;
            if (active != HGML_FEATURE_ENABLED)
                continue;
            ++ info.total_active_links;

            hgmlIntIcnLinkDeviceType_t dev_type = HGML_ICNLINK_DEVICE_TYPE_UNKNOWN;
            const bool has_type =
                (hgmlDeviceGetIcnLinkRemoteDeviceType(dev, static_cast<unsigned int>(l), &dev_type) == HGML_SUCCESS);
            if (has_type and dev_type == HGML_ICNLINK_DEVICE_TYPE_SWITCH) {
                ++ info.num_switch_links;
                continue;
            }
            if (has_type and dev_type == HGML_ICNLINK_DEVICE_TYPE_PPU)
                ++ info.num_ppu_links;

            // Query remote PCI info for explicit PPU links and as fallback when RemoteDeviceType is
            // unsupported/unknown; non-PPU endpoints will not match any peer's self_pci below.
            hgmlPciInfo_t remote_pci = {};
            if (hgmlDeviceGetIcnLinkRemotePciInfo_v2(dev, static_cast<unsigned int>(l), &remote_pci) == HGML_SUCCESS and
                info.num_direct_links < LocalIcnTopo::kMaxLinks) {
                info.peer_pci[info.num_direct_links++] = pack_pci_id(remote_pci);
            }
        }
    }

    hgmlShutdown();
    return info;
}

// Checks that the residual directed multigraph is strongly connected (necessary for further cycles).
static inline bool is_strongly_connected(const std::vector<std::vector<int>>& rem) {
    const int n = static_cast<int>(rem.size());
    std::array<uint8_t, layout::LsaRingTable::kMaxRanks> vis;
    std::array<int, layout::LsaRingTable::kMaxRanks> stk;
    for (int rev = 0; rev < 2; ++ rev) {
        vis.fill(0);
        int top = 0;
        stk[top++] = 0;
        vis[0] = 1;
        int cnt = 1;
        while (top > 0) {
            const int u = stk[--top];
            for (int v = 0; v < n; ++ v) {
                if (not vis[v] and (rev ? rem[v][u] : rem[u][v]) > 0) {
                    vis[v] = 1;
                    ++ cnt;
                    stk[top++] = v;
                }
            }
        }
        if (cnt < n)
            return false;
    }
    return true;
}

// Generate candidate directed Hamiltonian cycles on residual capacity matrix `rem`.
// Orders transitions by highest remaining capacity, highest local common-neighbor affinity
// (staying inside dense clusters to conserve sparse inter-cluster bridges), and lowest
// forward exit degree (Warnsdorff heuristic).
static inline std::vector<std::vector<int>> generate_hamiltonian_cycles(
    const std::vector<std::vector<int>>& rem,
    const std::vector<std::vector<int>>& aff,
    const int max_yield,
    const int step_limit) {
    const int n = static_cast<int>(rem.size());
    std::array<uint8_t, layout::LsaRingTable::kMaxRanks> vis = {};
    std::vector<int> path;
    path.reserve(n);
    vis[0] = 1;
    path.push_back(0);
    int steps = 0;
    std::vector<std::vector<int>> out;

    auto dfs = [&](auto&& self, const int u) -> void {
        if (++ steps > step_limit or static_cast<int>(out.size()) >= max_yield)
            return;
        if (static_cast<int>(path.size()) == n) {
            if (rem[u][0] > 0)
                out.push_back(path);
            return;
        }
        std::array<std::tuple<int, int, int, int>, layout::LsaRingTable::kMaxRanks> cands;
        int num_cands = 0;
        for (int v = 1; v < n; ++ v) {
            if (vis[v] or rem[u][v] <= 0)
                continue;
            int out_deg = 0;
            for (int w = 0; w < n; ++ w) {
                if ((not vis[w] or w == 0) and rem[v][w] > 0)
                    ++ out_deg;
            }
            if (out_deg == 0)
                continue;
            cands[num_cands++] = {-rem[u][v], -aff[u][v], out_deg, v};
        }
        std::sort(cands.begin(), cands.begin() + num_cands);

        for (int i = 0; i < num_cands; ++ i) {
            const int v = std::get<3>(cands[i]);
            vis[v] = 1;
            path.push_back(v);
            self(self, v);
            path.pop_back();
            vis[v] = 0;
            if (static_cast<int>(out.size()) >= max_yield or steps > step_limit)
                return;
        }
    };

    dfs(dfs, 0);
    return out;
}

// Pack edge-disjoint directed Hamiltonian rings on `scale * cap` using bridge-preserving
// backtracking pruned by residual strong connectivity. Finds exact optimal decompositions
// on both even- and odd-degree meshes, cubes, and tori.
static inline std::pair<std::vector<std::vector<int>>, double> pack_edge_disjoint_rings(
    const std::vector<std::vector<int>>& cap,
    const int scale) {
    const int n = static_cast<int>(cap.size());
    std::vector<std::vector<int>> rem(n, std::vector<int>(n, 0));
    int target = layout::LsaRingTable::kMaxRings;
    for (int u = 0; u < n; ++ u) {
        int deg = 0;
        for (int v = 0; v < n; ++ v) {
            rem[u][v] = cap[u][v] * scale;
            deg += rem[u][v];
        }
        target = std::min(target, deg);
    }

    // Structural edge affinity = shared-neighbor capacity; 0 identifies sparse inter-cluster bridges.
    std::vector<std::vector<int>> aff(n, std::vector<int>(n, 0));
    for (int u = 0; u < n; ++ u) {
        for (int v = 0; v < n; ++ v) {
            if (cap[u][v] <= 0)
                continue;
            int a = 0;
            for (int w = 0; w < n; ++ w) {
                if (w != u and w != v)
                    a += std::min(cap[u][w], cap[v][w]);
            }
            aff[u][v] = a;
        }
    }

    constexpr int kMaxSearchNodes = 500;
    constexpr int kMaxCandCycles = 12;
    constexpr int kMaxDfsSteps = 15000;
    constexpr int kMaxBranchFactor = 4;

    std::vector<std::vector<int>> best, cur;
    int nodes = 0;
    auto solve = [&](auto&& self) -> void {
        if (cur.size() > best.size())
            best = cur;
        if (static_cast<int>(best.size()) == target or nodes > kMaxSearchNodes)
            return;
        ++ nodes;

        auto cands = generate_hamiltonian_cycles(rem, aff, kMaxCandCycles, kMaxDfsSteps);
        std::stable_sort(cands.begin(), cands.end(), [&](const auto& a, const auto& b) {
            int ba = 0, bb = 0;
            for (int i = 0; i < n; ++ i) {
                ba += (aff[a[i]][a[(i + 1) % n]] == 0);
                bb += (aff[b[i]][b[(i + 1) % n]] == 0);
            }
            return ba < bb;
        });

        int tried = 0;
        for (const auto& c: cands) {
            for (int i = 0; i < n; ++ i)
                rem[c[i]][c[(i + 1) % n]] -= 1;
            const bool ok = (static_cast<int>(cur.size()) + 1 == target) or is_strongly_connected(rem);
            if (ok) {
                cur.push_back(c);
                self(self);
                cur.pop_back();
                ++ tried;
            }
            for (int i = 0; i < n; ++ i)
                rem[c[i]][c[(i + 1) % n]] += 1;
            if (static_cast<int>(best.size()) == target or tried >= kMaxBranchFactor or nodes > kMaxSearchNodes)
                return;
        }
    };
    solve(solve);

    if (best.empty())
        return {best, 0.0};

    std::vector<std::vector<int>> load(n, std::vector<int>(n, 0));
    for (const auto& r: best)
        for (int i = 0; i < n; ++ i)
            load[r[i]][r[(i + 1) % n]] += 1;

    double max_load_ratio = 0.0;
    for (int u = 0; u < n; ++ u)
        for (int v = 0; v < n; ++ v)
            if (load[u][v] > 0)
                max_load_ratio = std::max(max_load_ratio, static_cast<double>(load[u][v]) / cap[u][v]);

    const double eff_links = max_load_ratio > 0.0 ? (static_cast<double>(best.size()) / max_load_ratio) : 0.0;
    return {best, eff_links};
}

}  // namespace detail

static inline LsaTopology discover_lsa_topology(
    const pcclComm_t pccl_comm,
    const int num_nvl_ranks,
    const int nvl_rank_idx,
    const int device_idx,
    const at::cuda::CUDAStream& stream) {
    LsaTopology topo;
    if (num_nvl_ranks <= 2 or num_nvl_ranks > layout::LsaRingTable::kMaxRanks)
        return topo;

    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    const auto local_info = detail::probe_local_icn_topo(device_idx);
    constexpr int64_t kIntsPerRank = static_cast<int64_t>(sizeof(detail::LocalIcnTopo) / sizeof(int));
    const auto opts = at::TensorOptions().dtype(at::kInt).device(at::Device(at::kCUDA, device_idx));
    auto send_cpu = at::empty({kIntsPerRank}, at::TensorOptions().dtype(at::kInt));
    std::memcpy(send_cpu.data_ptr(), &local_info, sizeof(local_info));
    auto send_dev = send_cpu.to(opts);
    auto recv_dev = at::empty({static_cast<int64_t>(num_nvl_ranks) * kIntsPerRank}, opts);

    PCCL_CHECK(pcclAllGather(
        send_dev.data_ptr<int>(), recv_dev.data_ptr<int>(),
        static_cast<size_t>(kIntsPerRank), pcclInt, pccl_comm, stream));
    auto recv_cpu = recv_dev.to(at::kCPU);

    std::vector<detail::LocalIcnTopo> all_info(num_nvl_ranks);
    std::memcpy(all_info.data(), recv_cpu.data_ptr(),
                static_cast<size_t>(num_nvl_ranks) * sizeof(detail::LocalIcnTopo));

    // Fall back to default switch topology if any rank sees an ICN switch link or HGML probe failed.
    bool any_explicit_ppu = false;
    int min_active_links = std::numeric_limits<int>::max();
    for (int r = 0; r < num_nvl_ranks; ++ r) {
        if (all_info[r].num_switch_links > 0 or
            all_info[r].total_active_links <= 0 or
            all_info[r].self_pci == 0)
            return topo;
        if (all_info[r].num_ppu_links > 0)
            any_explicit_ppu = true;
        min_active_links = std::min(min_active_links, all_info[r].total_active_links);
    }

    // Build symmetric direct ICN link-capacity multigraph among the group's ranks.
    std::vector<std::vector<int>> cap(num_nvl_ranks, std::vector<int>(num_nvl_ranks, 0));
    int direct_pairs = 0;
    for (int u = 0; u < num_nvl_ranks; ++ u) {
        for (int l = 0; l < all_info[u].num_direct_links; ++ l) {
            const uint64_t target_pci = all_info[u].peer_pci[l];
            for (int v = 0; v < num_nvl_ranks; ++ v) {
                if (v != u and all_info[v].host_hash == all_info[u].host_hash and
                    all_info[v].self_pci == target_pci) {
                    cap[u][v] += 1;
                    break;
                }
            }
        }
    }
    int min_in_group_deg = std::numeric_limits<int>::max();
    for (int u = 0; u < num_nvl_ranks; ++ u) {
        int deg = 0;
        for (int v = 0; v < num_nvl_ranks; ++ v) {
            cap[u][v] = std::min(cap[u][v], cap[v][u]);
            if (cap[u][v] > 0) {
                ++ direct_pairs;
                deg += cap[u][v];
            }
        }
        min_in_group_deg = std::min(min_in_group_deg, deg);
    }

    // Without explicit PPU link types or any matched peer links, keep default switch topology.
    if (direct_pairs == 0 and not any_explicit_ppu)
        return topo;

    topo.is_switch = false;
    topo.direct_pair_density =
        static_cast<float>(direct_pairs) / static_cast<float>(num_nvl_ranks * (num_nvl_ranks - 1));

    // Try unit-weight packing first; if residual odd degree leaves links unused, try 2x scaling
    // (splitting odd-degree links into symmetric half-weight ring pairs for 100% link saturation).
    auto [best_rings, best_eff] = detail::pack_edge_disjoint_rings(cap, /*scale=*/1);
    if (best_eff + 1e-6 < static_cast<double>(min_in_group_deg)) {
        auto [rings2, eff2] = detail::pack_edge_disjoint_rings(cap, /*scale=*/2);
        if (eff2 > best_eff + 1e-6) {
            best_rings = std::move(rings2);
            best_eff = eff2;
        }
    }

    if (best_rings.empty()) {
        // Disconnected subset with no direct-ICN Hamiltonian cycle: fall back to single canonical ring.
        topo.num_rings = 1;
        topo.ring_bw_fraction = 1.0f / static_cast<float>(std::max(1, min_active_links));
        return topo;
    }

    topo.num_rings = static_cast<int>(best_rings.size());
    topo.ring_bw_fraction = static_cast<float>(std::clamp(
        best_eff / static_cast<double>(std::max(1, min_active_links)), 0.05, 1.0));

    // Precompute this rank's compact per-ring neighbor & shard-order table.
    topo.ring_table.num_rings = topo.num_rings;
    for (int g = 0; g < topo.num_rings; ++ g) {
        const auto& cycle = best_rings[g];
        int pos = -1;
        for (int i = 0; i < num_nvl_ranks; ++ i) {
            if (cycle[i] == nvl_rank_idx) {
                pos = i;
                break;
            }
        }
        EP_HOST_ASSERT(pos >= 0);
        topo.ring_table.next_rank[g] = static_cast<uint8_t>(cycle[(pos + 1) % num_nvl_ranks]);
        topo.ring_table.prev_rank[g] = static_cast<uint8_t>(cycle[(pos - 1 + num_nvl_ranks) % num_nvl_ranks]);
        for (int s = 0; s < num_nvl_ranks; ++ s) {
            const int idx = (pos - 1 - s + 2 * num_nvl_ranks) % num_nvl_ranks;
            topo.ring_table.shards[g][s] = static_cast<uint8_t>(cycle[idx]);
        }
    }
    return topo;
}

}  // namespace deep_ep::bucket
