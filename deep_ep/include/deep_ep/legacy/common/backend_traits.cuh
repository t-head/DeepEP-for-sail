#pragma once

// Communication backend traits for DeepEP legacy internode kernels.
//
// The two backends share one templated kernel body; the compiler inlines the
// selected backend's primitives (zero runtime overhead).
//
//   SailshmemBackend -> sailshmem_* / sailshmemx_*_with_ep / sailshmemi_ibgda_*
//   PcclGinBackend   -> pccl_gin_* (see pccl_gin_device.cuh)
//
// The backend is picked at BUILD time, never both: `setup.py` turns
// DEEPEP_BACKEND=pccl_gin into `-DDEEPEP_LEGACY_BACKEND_GIN`, otherwise
// sailSHMEM is compiled. The JIT compiler forwards the same selection to
// device code so that kernel arguments use the host's backend handle.
//
// Design:
//   - Handle: lightweight data passed from host into the kernel.
//       * sailSHMEM: empty (state lives in global nvshmemi_device_state_d).
//       * PCCL GIN : { dev_comm, window }.
//   - Comm<kLowLatencyMode, kNumRanksPerNode, kTeam>: per-invocation object
//     constructed inside the kernel (GIN builds pcclGin here -> scoped, avoids
//     register spill). kTeam selects Rail (normal) vs World (low-latency).
// - count_t: signaling buffer element type (low-latency count/flag/clean).
//   Both backends use int64_t storage, so the device kernels use int64_t*
//   directly instead of a backend-specific type alias.

#include <deep_ep/legacy/common/configs.cuh>          // sailSHMEM API (via nvshmem headers), NVSHMEM_SIGNAL_ADD

// PcclGinBackend::Handle carries pcclDevComm_t / pcclWindow_t, so the PCCL
// device *types* are needed on every compilation pass. On non-device passes
// (the pure host compiler building internode_jit_host.cpp / internode_ll_jit_host.cpp,
// and hgcc's host pass) we request the types-only view via PCCL_HOSTLIB_ONLY;
// otherwise pccl_device.h drags in device function bodies (__device__,
// hggc::thread_scope_*, inline PTX) that a host compiler cannot parse.
// A sailSHMEM build must not pull this in at all: GIN needs a very recent PCCL
// (pcclGin / pcclDevComm / pcclWindow), which a sailSHMEM-only environment is not
// required to provide.
#ifdef DEEPEP_LEGACY_BACKEND_GIN
#include <pccl_device.h>
#endif

// The remaining helpers are pure device code (__shfl_sync, inline PTX,
// sailSHMEM GDA state, pcclGin, hggc::thread_scope_*, __threadfence_system).
// Only include them during the device compilation pass.
#ifdef __HGGC_ARCH__
#include <deep_ep/legacy/common/internode_utils.cuh>   // translate_dst_rdma_rank
#ifndef DEEPEP_LEGACY_BACKEND_GIN
#include <deep_ep/legacy/common/backend_eic.cuh>     // EIC normal-path adaptation
#include <deep_ep/legacy/common/backend_troce.cuh>   // TROCE normal-path counter publication
#include <deep_ep/legacy/common/ibgda_device.cuh>      // exact-QP put / notification dispatch / P2P lookup
#endif
#ifdef DEEPEP_LEGACY_BACKEND_GIN
#include <deep_ep/legacy/common/pccl_gin_device.cuh>   // pccl_gin_* wrappers
#endif
#endif

namespace deep_ep::legacy {

enum class BackendKind { Sailshmem, PcclGin };

// Team semantics (backend-neutral). Normal path talks to RDMA peers within the
// Rail sub-team; low-latency path addresses global ranks in the World team.
enum class TeamKind { Rail, World };

// ============================================================================
// sailSHMEM backend
// ============================================================================
#ifndef DEEPEP_LEGACY_BACKEND_GIN
struct SailshmemBackend {
    // sailSHMEM signaling counters use 64-bit storage. The provider selects
    // incremental atomics or an absolute-value publication codec.
    static constexpr BackendKind kind = BackendKind::Sailshmem;

    // sailSHMEM keeps device state global; only the RDMA sub-team handle is
    // needed for cross-node barriers (sailshmem_sync).
    struct Handle { nvshmem_team_t rdma_team; };

#ifdef __HGGC_ARCH__
    // Provider hints only affect that provider; MLX5 ignores the EIC hint.
    // Combine keeps its existing batching and terminal-notification behavior.
    __device__ static __forceinline__ uint32_t ll_dispatch_put_flags(int num_tokens) {
        return eic::ll_dispatch_put_flags(num_tokens);
    }
    static constexpr uint32_t kLLCombinePutFlags = 1u << 0;

    template <bool kLowLatencyMode, int kNumRanksPerNode, TeamKind kTeam>
    struct Comm {
        int ep;        // normal: channel_id; low-latency: qp_id (== local_expert_idx)
        int nvl_rank;  // for Rail peer translation

        __device__ __forceinline__ Comm(const Handle&, int ep_, int nvl_rank_)
            : ep(ep_), nvl_rank(nvl_rank_) {}

        // Rail peers are addressed via translate_dst_rdma_rank; World peers are
        // already global ranks.
        __device__ __forceinline__ int peer_of(int logical_peer) const {
            if constexpr (kTeam == TeamKind::Rail)
                return internode::translate_dst_rdma_rank<kLowLatencyMode, kNumRanksPerNode>(logical_peer, nvl_rank);
            else
                return logical_peer;
        }

        // Warp-collective put of an int array (normal metadata).
        __device__ __forceinline__ void put_meta_warp(void* dst, void* src, int nelems, int logical_peer) const {
            const auto pe = peer_of(logical_peer);
            if (nvshmemi_device_state_d.provider_type == NIC_PROVIDER_EIC) {
                eic::normal::put_meta_warp(dst, src, nelems, pe, nvl_rank);
            } else {
                sailshmemx_int_put_nbi_warp_with_ep(
                        reinterpret_cast<int*>(dst), reinterpret_cast<int*>(src), nelems,
                        pe, ep);
            }
        }

        // Warp-collective put of a byte range (normal data / low-latency data).
        // Payload flags are interpreted by the selected exact-QP provider.
        __device__ __forceinline__ void put_data_warp(void* dst, void* src, size_t bytes, int logical_peer,
                                                       int lane_id, int msg_idx, uint32_t flags = 0) const {
            if constexpr (kTeam == TeamKind::Rail) {
                const auto pe = peer_of(logical_peer);
                if (nvshmemi_device_state_d.provider_type == NIC_PROVIDER_EIC) {
                    eic::normal::put_data_warp(dst, src, bytes, pe, nvl_rank);
                } else {
                    sailshmemx_int8_put_nbi_warp_with_ep(
                            reinterpret_cast<int8_t*>(dst), reinterpret_cast<int8_t*>(src), bytes,
                            pe, ep);
                }
            } else {
                sailshmemi_ibgda_put_nbi_warp(
                        reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(src),
                        bytes, logical_peer, ep, lane_id, msg_idx, flags);
            }
        }

        // Dispatch returns head credits asynchronously; Combine keeps its existing
        // post-signal fence. Payload-to-tail ordering remains at the call site.
        __device__ __forceinline__ void rdma_channel_head_notify(void* addr, int head,
                                                                int64_t delta, int logical_peer,
                                                                bool fence_after = true) const {
            publish_counter(addr, head, delta, logical_peer, fence_after);
        }

        __device__ __forceinline__ void rdma_channel_tail_notify(void* addr, int tail,
                                                                int64_t delta, int logical_peer) const {
            publish_counter(addr, tail, delta, logical_peer, false);
        }

    private:
        // Publish a cumulative normal-path queue counter. EIC and TROCE use
        // provider-specific absolute-value codecs; MLX5 uses incremental ADD.
        __device__ __forceinline__ void publish_counter(void* addr, int absolute_value,
                                                        int64_t delta, int logical_peer,
                                                        bool fence_after) const {
            const auto pe = peer_of(logical_peer);

            // Normal channel encoding is provider-level, not a QP data-path choice.
            switch (nvshmemi_device_state_d.provider_type) {
                case NIC_PROVIDER_EIC:
                    eic::normal::publish_counter(addr, absolute_value, pe, fence_after);
                    break;
                case NIC_PROVIDER_TROCE:
                    troce::normal::publish_counter(addr, absolute_value, pe, ep);
                    break;
                case NIC_PROVIDER_MLX5:
                default:
                    sailshmemx_signal_op_with_ep(
                            reinterpret_cast<uint64_t*>(addr), static_cast<uint64_t>(delta),
                            NVSHMEM_SIGNAL_ADD, pe, ep);
                    break;
            }
        }

    public:
        // Reload the provider-decoded head without a cached lower bound. EIC
        // stores the counter in two 32-bit locations, which are read separately.
        __device__ __forceinline__ int load_rdma_channel_head(const uint64_t* addr) const {
            if (nvshmemi_device_state_d.provider_type == NIC_PROVIDER_EIC) {
                return eic::normal::load_head(addr);
            }
            return static_cast<int>(ld_volatile_global(addr));
        }

        // Only EIC's split counter needs a cached lower bound. MLX5 retains
        // the original native-counter load, without an extra max dependency.
        __device__ __forceinline__ int load_rdma_channel_head(const uint64_t* addr, int cached_head) const {
            if (nvshmemi_device_state_d.provider_type == NIC_PROVIDER_EIC) {
                return eic::normal::load_head(addr, cached_head);
            }
            return static_cast<int>(ld_volatile_global(addr));
        }

        // Tail readiness requires acquire loads and EIC's conservative min decode.
        __device__ __forceinline__ int load_rdma_channel_tail(const uint64_t* addr) const {
            if (nvshmemi_device_state_d.provider_type == NIC_PROVIDER_EIC) {
                return eic::normal::load_tail(addr);
            }
            return static_cast<int>(ld_acquire_sys_global(addr));
        }

        // Preserve the acquire load for every provider; EIC owns its cache clamp.
        __device__ __forceinline__ int load_rdma_channel_tail(const uint64_t* addr, int cached_tail) const {
            if (nvshmemi_device_state_d.provider_type == NIC_PROVIDER_EIC) {
                return eic::normal::load_tail(addr, cached_tail);
            }
            return static_cast<int>(ld_acquire_sys_global(addr));
        }

        // Push queued operations to the NIC + make GPU writes system-visible.
        __device__ __forceinline__ void fence() const { nvshmem_fence(); }
    };

    // ---- notify path ----
    // Thread put of an int array to a global peer (no channel/QP).
    __device__ __forceinline__ static void put_counts(const Handle&, void* dst, void* src, int nelems,
                                                      int pe, int nvl_rank) {
        if (nvshmemi_device_state_d.provider_type == NIC_PROVIDER_EIC) {
            eic::normal::put_counts(dst, src, nelems, pe, nvl_rank);
        } else {
            nvshmem_int_put_nbi(reinterpret_cast<int*>(dst), reinterpret_cast<int*>(src), nelems, pe);
        }
    }

    // Drain all outstanding operations (all QPs). Call from a single thread.
    __device__ __forceinline__ static void quiet_all(const Handle&, int /*tid*/, int /*nthreads*/) {
        nvshmem_quiet();
    }

    // Cross-node RDMA barrier over the RDMA sub-team. Call from a single thread.
    template <bool kLowLatencyMode>
    __device__ __forceinline__ static void rdma_sync(const Handle& h) {
        internode::sailshmem_sync_with_same_gpu_idx<kLowLatencyMode>(h.rdma_team);
    }

    // ---- low-latency helpers ----
    // Base of the local symmetric heap. Combined with p2p_ptr() this gives a single
    // per-peer delta that translates any symmetric address (see dispatch_direct,
    // which maps many addresses per token).
    __device__ __forceinline__ static uint64_t heap_base(const Handle&) {
        return reinterpret_cast<uint64_t>(nvshmemi_device_state_d.heap_base);
    }

    // Resolve an NVLink-reachable peer pointer; returns 0 if the peer is only
    // reachable via RDMA.
    __device__ __forceinline__ static uint64_t p2p_ptr(const Handle&, uint64_t ptr, int rank, int dst_rank) {
        return sailshmemi_get_p2p_ptr(ptr, rank, dst_rank);
    }

    // Publish one terminal low-latency notification.  This is intentionally
    // distinct from normal-path channel counters: notification values are absolute flags,
    // not cumulative queue deltas.
    __device__ __forceinline__ static void notify_set(const Handle&, void* addr, int64_t final_value,
                                                      int dst_rank, int qp_id) {
        sailshmemi_ibgda_notify_set(addr, final_value, dst_rank, qp_id);
    }

    // Return the acquired nonzero notification value when payload visibility is
    // complete; zero means the caller must wait on its flag. Dispatch reuses the
    // count, while Combine only tests completion.
    __device__ __forceinline__ static int64_t consume_notify(const Handle&, int src_rank, int qp_id,
                                                          const int64_t* notify_addr) {
        return sailshmemi_ibgda_consume_notify(src_rank, qp_id, notify_addr);
    }

    // EIC completes receive-side visibility in the block consuming the CQEs.
    // All blocks must wait for that block before token-balanced reduction.
    __device__ __forceinline__ static bool use_ll_combine_recv_grid_sync(const Handle&) {
        return nvshmemi_device_state_d.provider_type == NIC_PROVIDER_EIC;
    }
#endif
};
// LL-only specialization after initialization validates one device and a uniform
// final QP path. Normal, GIN and mixed-protocol LL keep their existing backend.
// No provider implementations move here: only the operation dispatch is selected.
template <qp_data_path_type_t kPath>
struct SailshmemLLBackend : SailshmemBackend {
    static_assert(kPath == QP_DATA_PATH_MLX5 || kPath == QP_DATA_PATH_EIC ||
                  kPath == QP_DATA_PATH_TROCE,
                  "Invalid LL specialization");
#ifdef __HGGC_ARCH__
    template <bool kLowLatencyMode, int kNumRanksPerNode, TeamKind kTeam>
    struct Comm : SailshmemBackend::Comm<kLowLatencyMode, kNumRanksPerNode, kTeam> {
        using Base = SailshmemBackend::Comm<kLowLatencyMode, kNumRanksPerNode, kTeam>;
        using Base::Base;
        __device__ __forceinline__ void put_data_warp(void* dst, void* src, size_t bytes,
                int peer, int lane, int msg, uint32_t flags = 0) const {
            if constexpr (kTeam == TeamKind::World)
                sailshmemi_ibgda_put_nbi_warp<kPath>(reinterpret_cast<uint64_t>(dst),
                    reinterpret_cast<uint64_t>(src), bytes, peer, this->ep, lane, msg, flags);
            else
                Base::put_data_warp(dst, src, bytes, peer, lane, msg, flags);
        }
    };
    __device__ __forceinline__ static void notify_set(const Handle&, void* addr,
            int64_t value, int peer, int ep) {
        sailshmemi_ibgda_notify_set<kPath>(addr, value, peer, ep);
    }
    __device__ __forceinline__ static int64_t consume_notify(const Handle&, int peer,
            int ep, const int64_t* addr) {
        return sailshmemi_ibgda_consume_notify<kPath>(peer, ep, addr);
    }

    // The validated LL path is fixed at launch: no provider load or runtime
    // branch is needed for the specialized MLX5/EIC kernels.
    __device__ __forceinline__ static constexpr bool use_ll_combine_recv_grid_sync(const Handle&) {
        return kPath == QP_DATA_PATH_EIC;
    }
#endif
};
#endif  // !DEEPEP_LEGACY_BACKEND_GIN

// ============================================================================
// PCCL GIN backend
// ============================================================================
#ifdef DEEPEP_LEGACY_BACKEND_GIN
struct PcclGinBackend {
    static constexpr BackendKind kind = BackendKind::PcclGin;

    struct Handle {
        pcclDevComm_t dev_comm;
        pcclWindow_t window;
    };

#ifdef __HGGC_ARCH__

    // Low-latency dispatch payload puts skip the credit check and aggregate
    // requests; both are safe there because the following grid sync + count
    // atomic order the traffic. This policy is independent of token count.
    static constexpr uint32_t kLLDispatchPutFlags =
        pcclGinOptFlagsMaySkipCreditCheck | pcclGinOptFlagsAggregateRequests;
    __device__ static __forceinline__ uint32_t ll_dispatch_put_flags(int /*num_tokens*/) {
        return kLLDispatchPutFlags;
    }
    static constexpr uint32_t kLLCombinePutFlags = pcclGinOptFlagsDefault;

    template <bool kLowLatencyMode, int kNumRanksPerNode, TeamKind kTeam>
    struct Comm {
        pcclGin gin;
        pcclTeam team;
        pcclWindow_t window;
        uint64_t lsa_base;

        __device__ __forceinline__ Comm(const Handle& h, int ctx_idx, int /*nvl_rank*/)
            : gin(h.dev_comm, ctx_idx % static_cast<int>(h.dev_comm.ginContextCount), PCCL_GIN_RESOURCE_SHARING_GPU),
              team(kTeam == TeamKind::Rail ? pcclTeamRail(h.dev_comm) : pcclTeamWorld(h.dev_comm)),
              window(h.window),
              lsa_base(pccl_gin_lsa_base(h.window, h.dev_comm)) {}

        // GIN addresses peers by team-relative rank directly (no translation).
        __device__ __forceinline__ int peer_of(int logical_peer) const { return logical_peer; }

        __device__ __forceinline__ void put_meta_warp(void* dst, void* src, int nelems, int logical_peer) const {
            pccl_gin_put_nbi(gin, team, window, lsa_base, dst, src,
                             static_cast<size_t>(nelems) * sizeof(int), logical_peer,
                             pcclGinOptFlagsDefault, pcclCoopWarp());
        }

        // flags: 0 = default, 1 = pcclGinOptFlagsMaySkipCreditCheck, 2 = pcclGinOptFlagsAggregateRequests.
        // Set the value at the call site (in-kernel) to experiment; 0 keeps default behavior.
        __device__ __forceinline__ void put_data_warp(void* dst, void* src, size_t bytes, int logical_peer,
                                                       int /*lane_id*/, int /*msg_idx*/, uint32_t flags = pcclGinOptFlagsDefault) const {
            pccl_gin_put_nbi(gin, team, window, lsa_base, dst, src, bytes, logical_peer, flags, pcclCoopWarp());
        }

        __device__ __forceinline__ void atomic_add(void* addr, long value, int logical_peer, bool /*is_local*/ = false) const {
            // Fast path: hand-rolled ATOMIC_FA + single doorbell under CTA-fence
            // lock (mirrors sailSHMEM amo). Drop-in swap: same resolution chain
            // (teamRankToGinRank / getGinWindow / windowOffsetToGinOffset) and
            // built-in loopback handling as the stock path.
            pccl_gin_fast_amo_add(gin, team, window, lsa_base, addr, static_cast<uint64_t>(value), logical_peer);
        }

        // GIN retains incremental atomics for both counters, with no added fence.
        __device__ __forceinline__ void rdma_channel_head_notify(void* addr, int /*head*/,
                                                                int64_t delta, int logical_peer,
                                                                bool /*fence_after*/ = true) const {
            atomic_add(addr, static_cast<long>(delta), logical_peer);
        }

        __device__ __forceinline__ void rdma_channel_tail_notify(void* addr, int /*tail*/,
                                                                int64_t delta, int logical_peer) const {
            atomic_add(addr, static_cast<long>(delta), logical_peer);
        }

        // The one-argument overload returns a fresh read, without cache clamping.
        __device__ __forceinline__ int load_rdma_channel_head(const uint64_t* addr) const {
            return static_cast<int>(ld_volatile_global(addr));
        }

        __device__ __forceinline__ int load_rdma_channel_head(const uint64_t* addr, int cached_head) const {
            return max(cached_head, load_rdma_channel_head(addr));
        }

        __device__ __forceinline__ int load_rdma_channel_tail(const uint64_t* addr) const {
            return static_cast<int>(ld_acquire_sys_global(addr));
        }

        __device__ __forceinline__ int load_rdma_channel_tail(const uint64_t* addr, int cached_tail) const {
            const auto current_tail = load_rdma_channel_tail(addr);
            return current_tail < cached_tail ? cached_tail : current_tail;
        }

        __device__ __forceinline__ void fence() const { pccl_gin_fence(gin, pcclCoopWarp()); }
    };

    // ---- notify path ----
    // GIN has no standalone thread-put helper analogous to nvshmem_int_put_nbi;
    // notify uses a World-team Comm to issue the count puts (see internode_notify).
    __device__ __forceinline__ static void quiet_all(const Handle& h, int tid, int nthreads) {
        // Hang-free drain: sailSHMEM-quiet semantics per QP (progress >= tail,
        // no cqe_ci window), immune to bookkeeping-lag deadlocks. Also repairs
        // cqe_ci for the stock paths on each drained QP.
        pccl_gin_fast_flush_all(h.dev_comm, tid, nthreads);
    }

    // Global barrier across all ranks (LSA intra-node + Rail inter-node),
    // equivalent to sailSHMEM's sailshmem_sync + barrier_block. Call from one warp.
    __device__ __forceinline__ static void world_barrier(const Handle& h) {
        auto gin = pcclGin(h.dev_comm, 0, PCCL_GIN_RESOURCE_SHARING_CTA);
        pcclBarrierSession<pcclCoopWarp> bs(pcclCoopWarp(), pcclTeamTagWorld(), gin, 0);
        bs.sync(pcclCoopWarp(), hggc::memory_order_acq_rel, pcclGinFenceLevel::Relaxed);
    }

    // RDMA-peer barrier (Rail team only), for syncing metadata between nodes.
    __device__ __forceinline__ static void rail_barrier(const Handle& h) {
        auto gin = pcclGin(h.dev_comm, 0, PCCL_GIN_RESOURCE_SHARING_CTA);
        pcclGinBarrierSession<pcclCoopWarp> bs(pcclCoopWarp(), gin, pcclTeamTagRail(), 0);
        bs.sync(pcclCoopWarp(), hggc::memory_order_acq_rel, pcclGinFenceLevel::Relaxed);
    }

    // ---- low-latency helpers ----
    // See SailshmemBackend::heap_base. `p2p_ptr` below resolves against the same
    // local mapping, so the two stay consistent.
    __device__ __forceinline__ static uint64_t heap_base(const Handle& h) {
        return reinterpret_cast<uint64_t>(pcclGetLocalPointer(h.window, 0));
    }

    __device__ __forceinline__ static uint64_t p2p_ptr(const Handle& h, uint64_t ptr, int rank, int dst_rank) {
        return pccl_get_p2p_ptr(ptr, rank, dst_rank, h.window, h.dev_comm);
    }

    // GIN needs a scoped World Comm for remote atomic add to
    // reach the pcclGin/window state; qp_id maps to the GIN context index.
    __device__ __forceinline__ static void remote_atomic_add(const Handle& h, void* addr, int64_t value, int dst_rank, int qp_id) {
        Comm<false, 1, TeamKind::World> _c(h, qp_id, 0);
        _c.atomic_add(addr, static_cast<long>(value), dst_rank);
    }

    __device__ __forceinline__ static void notify_set(const Handle& h, void* addr, int64_t final_value,
                                                      int dst_rank, int qp_id) {
        Comm<false, 1, TeamKind::World> _c(h, qp_id, 0);
        // Preserve GIN's existing wire protocol: the caller supplies the FA
        // addend (positive for dispatch counts, one for combine flags).
        _c.atomic_add(addr, static_cast<long>(final_value), dst_rank);
    }

    __device__ __forceinline__ static int64_t consume_notify(const Handle&, int /*src_rank*/, int /*qp_id*/,
                                                          const int64_t* /*notify_addr*/) {
        return 0;
    }

    __device__ __forceinline__ static constexpr bool use_ll_combine_recv_grid_sync(const Handle&) {
        return false;
    }
#endif
};
#endif  // DEEPEP_LEGACY_BACKEND_GIN

// ============================================================================
// The backend compiled into this binary
// ============================================================================
// Every launcher goes through `ActiveBackend` instead of naming a
// concrete backend, so a build only ever instantiates one of the two.
// `kCompiledBackendKind` mirrors `LegacyBackendKind` in kernels/legacy/backend.cuh
// and the `backend_kind` integer Python passes to the `Buffer` constructor;
// `kCompiledBackendTypeName` is spliced into JIT-generated kernel sources.
#ifdef DEEPEP_LEGACY_BACKEND_GIN
using ActiveBackend = PcclGinBackend;
constexpr int kCompiledBackendKind = 1;
constexpr const char* kCompiledBackendName = "pccl_gin";
constexpr const char* kCompiledBackendTypeName = "deep_ep::legacy::PcclGinBackend";
#else
using ActiveBackend = SailshmemBackend;
constexpr int kCompiledBackendKind = 0;
constexpr const char* kCompiledBackendName = "sailshmem";
constexpr const char* kCompiledBackendTypeName = "deep_ep::legacy::SailshmemBackend";
#endif

} // namespace deep_ep::legacy
