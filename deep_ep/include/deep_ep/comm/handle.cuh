#pragma once

#include <pccl.h>
#include <pccl_device.h>

#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/ptx.cuh>

namespace deep_ep::comm {

struct PCCLGin {
#define IS_TEAM_WORLD(code) if constexpr (std::is_same_v<team_t, pcclTeamTagWorld>) { code }
#define IS_TEAM_LSA(code) if constexpr (std::is_same_v<team_t, pcclTeamTagLsa>) { code }
#define IS_TEAM_RAIL(code) if constexpr (std::is_same_v<team_t, pcclTeamTagRail>) { code }
#define IS_TEAM_WORLD_RAIL(code) if constexpr (std::is_same_v<team_t, pcclTeamTagWorld> or std::is_same_v<team_t, pcclTeamTagRail>) { code }
#define IS_TEAM_WORLD_LSA(code) if constexpr (std::is_same_v<team_t, pcclTeamTagWorld> or std::is_same_v<team_t, pcclTeamTagLsa>) { code }
#define TEAM_WORLD_RAIL() ((std::is_same_v<team_t, pcclTeamTagWorld>) ? team_world : team_rail)

    const pcclDevComm_t& pccl_dev_comm;
    const pcclWindow_t& pccl_window;
    pcclGin gin;
    pcclTeam team_world, team_lsa, team_rail;
    uint64_t lsa_base_ptr;

    // TODO(PCCL): QP index should just be a hint or the users maintain the mapping?
    __device__ __forceinline__
    PCCLGin(const pcclDevComm_t& pccl_dev_comm, const pcclWindow_t& pccl_window,
            const int& qp_idx = 0,
            const pcclGinResourceSharingMode& resource_sharing_mode = PCCL_GIN_RESOURCE_SHARING_GPU):
        pccl_dev_comm(pccl_dev_comm), pccl_window(pccl_window),
        gin(pcclGin(pccl_dev_comm, qp_idx, resource_sharing_mode)),
        team_world(pcclTeamWorld(pccl_dev_comm)), team_lsa(pcclTeamLsa(pccl_dev_comm)), team_rail(pcclTeamRail(pccl_dev_comm)) {
        // TODO: what if we only have 1 ICN rank
        lsa_base_ptr = reinterpret_cast<uint64_t>(pcclGetLsaPointer(pccl_window, 0, team_lsa.rank));
    }

    template <typename team_t>
    __device__ __forceinline__ bool is_nvlink_accessible(const int& dst_rank_idx) const {
        IS_TEAM_LSA({
            return true;
        })

        IS_TEAM_WORLD({
            // TODO(PCCL): optimize this function's cycles
            // return pcclTeamRankIsMember(team_lsa, team_world, dst_rank_idx);
            return team_rail.rank * team_lsa.nRanks <= dst_rank_idx and
                   dst_rank_idx < (team_rail.rank + 1) * team_lsa.nRanks;
        })

        IS_TEAM_RAIL({
            // TODO(PCCL): some ranks may be connected by ICN, e.g., "2 + 2 + 4"
            return team_rail.rank == dst_rank_idx;
        })
    }

    // ReSharper disable once CppNotAllPathsReturnValue
    template <typename dtype_t = void*>
    __device__ __forceinline__
    uint64_t get_sym_offset(dtype_t* ptr) const {
        return reinterpret_cast<uint64_t>(ptr) - lsa_base_ptr;
    }

    // ReSharper disable once CppNotAllPathsReturnValue
    template <typename team_t, typename dtype_t = void*>
    __device__ __forceinline__
    dtype_t* get_sym_ptr(dtype_t* ptr, const int& dst_rank_idx) const {
        IS_TEAM_RAIL({
            return team_rail.rank == dst_rank_idx ? ptr : nullptr;
        })

        IS_TEAM_WORLD_LSA({
            constexpr bool kIsTeamLSA = (std::is_same_v<team_t, pcclTeamTagLsa>);

            // Team world and not accessible by symmetric pointers
            if (not is_nvlink_accessible<team_t>(dst_rank_idx))
                return nullptr;

            // Translate into ICN/LSA rank index
            const auto dst_nvl_rank_idx = kIsTeamLSA ?
                dst_rank_idx : (dst_rank_idx - team_rail.rank * team_lsa.nRanks);

            // Local rank bypass
            // TODO(PCCL): support this
            if (dst_nvl_rank_idx == team_lsa.rank)
                return ptr;

            // Get base ptr
            const auto dst_ptr = pcclGetLsaPointer(
                pccl_window, get_sym_offset(ptr), dst_nvl_rank_idx);
            return static_cast<dtype_t*>(dst_ptr);
        });
    }

    // NOTES: take care of this function when `team_t` is not LSA
    // Do not mix atomic add with gin signal into a single position
    template <typename team_t, typename dtype_t>
    __device__ __forceinline__
    void red_add_rel(dtype_t* sym_ptr, const dtype_t& value, const int& dst_rank_idx,
                     const int& extra_options = 0) const {
        const auto dst_ptr = get_sym_ptr<team_t>(sym_ptr, dst_rank_idx);
        // Use symmetric pointers as much as possible, RDMA otherwise
        if (dst_ptr != nullptr) {
            if (std::is_same_v<team_t, pcclTeamTagRail> or dst_ptr == sym_ptr) {
                ptx::red_add_rel_sys(dst_ptr, value);
            } else {
                ptx::red_add_rel_sys(dst_ptr, value);
            }
        } else {
            EP_DEVICE_ASSERT((not std::is_same_v<team_t, pcclTeamTagLsa>));
            EP_DEVICE_ASSERT((std::is_same_v<dtype_t, int64_t>) or (std::is_same_v<dtype_t, uint64_t>));
            // TODO(PCCL): support all dtypes
            gin.signal(TEAM_WORLD_RAIL(), dst_rank_idx,
                       pcclGin_VASignalAdd(pccl_window, reinterpret_cast<int64_t>(sym_ptr) - lsa_base_ptr, static_cast<uint64_t>(value)),
                       pcclCoopThread(),
                       pcclGin_None(),
                       hggc::thread_scope_thread,
                       hggc::thread_scope_device,
                       pcclGinOptFlagsDefault | extra_options);
        }
    }

    // Single-writer progress only: use the absolute sequence on remote TROCE,
    // preserving the original additive update for local peers and other backends.
    template <typename team_t, typename dtype_t>
    __device__ __forceinline__
    void notify_progress(dtype_t* sym_ptr, const dtype_t& delta, const dtype_t& sequence,
                         const int& dst_rank_idx, const int& extra_options = 0) const {
#if defined(PCCLX_GIN_TROCE_ENABLE) && PCCLX_GIN_TROCE_ENABLE
        if (gin._ginBackend == PCCLX_NET_DEVICE_GIN_TROCE and
            get_sym_ptr<team_t>(sym_ptr, dst_rank_idx) == nullptr) {
            IS_TEAM_WORLD_RAIL({
                gin.signal(TEAM_WORLD_RAIL(), dst_rank_idx,
                           pcclxGin_VASignalSet(pccl_window, get_sym_offset(sym_ptr), static_cast<uint64_t>(sequence)),
                           pcclCoopThread(), pcclGin_None(),
                           hggc::thread_scope_thread, hggc::thread_scope_device,
                           pcclGinOptFlagsDefault | extra_options);
            });
            return;
        }
#endif
        red_add_rel<team_t>(sym_ptr, delta, dst_rank_idx, extra_options);
    }

    // Single-writer ordered payload + progress notification on the same GIN QP.
    // Both payload and signal traverse the same NIC QP (including intra-node peers) so
    // the NIC orders payload before signal asynchronously without stalling on `flush()`.
    // Uses absolute flush-write SET on TROCE and additive VA signal on other backends.
    template <typename team_t, typename dtype_t>
    __device__ __forceinline__
    void put_with_progress(void* recv_sym_ptr, void* send_sym_ptr, const int64_t& num_bytes,
                           dtype_t* signal_sym_ptr, const dtype_t& delta, const dtype_t& sequence,
                           const int& dst_rank_idx, const int& extra_options = 0) const {
        EP_DEVICE_ASSERT((not std::is_same_v<team_t, pcclTeamTagLsa>));
        EP_DEVICE_ASSERT((std::is_same_v<dtype_t, int64_t>) or (std::is_same_v<dtype_t, uint64_t>));
#if defined(PCCLX_GIN_TROCE_ENABLE) && PCCLX_GIN_TROCE_ENABLE
        if (gin._ginBackend == PCCLX_NET_DEVICE_GIN_TROCE) {
            const auto remote_action = pcclxGin_VASignalSet(
                pccl_window, get_sym_offset(signal_sym_ptr), static_cast<uint64_t>(sequence));
            if (num_bytes > 0) {
                put<team_t>(recv_sym_ptr, send_sym_ptr, num_bytes, dst_rank_idx, extra_options, remote_action);
            } else {
                IS_TEAM_WORLD_RAIL({
                    gin.signal(TEAM_WORLD_RAIL(), dst_rank_idx, remote_action,
                               pcclCoopThread(), pcclGin_None(),
                               hggc::thread_scope_thread, hggc::thread_scope_device,
                               pcclGinOptFlagsDefault | extra_options);
                });
            }
            return;
        }
#endif
        const auto remote_action = pcclGin_VASignalAdd(
            pccl_window, get_sym_offset(signal_sym_ptr), static_cast<uint64_t>(delta));
        if (num_bytes > 0) {
            put<team_t>(recv_sym_ptr, send_sym_ptr, num_bytes, dst_rank_idx, extra_options, remote_action);
        } else {
            IS_TEAM_WORLD_RAIL({
                gin.signal(TEAM_WORLD_RAIL(), dst_rank_idx, remote_action,
                           pcclCoopThread(), pcclGin_None(),
                           hggc::thread_scope_thread, hggc::thread_scope_device,
                           pcclGinOptFlagsDefault | extra_options);
            });
        }
    }

    __device__ __forceinline__
    void wait(pcclGinRequest_t& request,
              const hggc::memory_order order = hggc::memory_order_acquire) const {
        gin.wait(request, pcclCoopThread(), pcclGin_None(), order);
    }

    template <typename team_t, typename coop_t = pcclCoopThread, typename segment_t = pcclGin_SegmentDevice>
    __device__ __forceinline__
    void get(const pcclWindow_t& remote_window, const int64_t& remote_offset,
             const pcclWindow_t& local_window, const int64_t& local_offset,
             const int64_t& num_bytes, const int& src_rank_idx,
             const int& extra_options = 0) const {
        IS_TEAM_WORLD_RAIL({
            gin.get(
                TEAM_WORLD_RAIL(),
                src_rank_idx,
                remote_window, remote_offset,
                local_window, local_offset,
                num_bytes,
                coop_t(),
                pcclGin_None(),
                pcclGinOptFlagsDefault | extra_options,
                segment_t()
            );
        });
    }

#ifdef PCCL_GIN_HAS_GET_BATCH_WARP
    template <typename team_t, typename segment_t = pcclGin_SegmentDevice>
    __device__ __forceinline__
    void get_batch_warp(const int& batch_size,
                        const pcclWindow_t& remote_window, const int64_t& remote_offset,
                        const pcclWindow_t& local_window, const int64_t& local_offset,
                        const int64_t& num_bytes, const int& src_rank_idx,
                        const int& extra_options = 0) const {
        IS_TEAM_WORLD_RAIL({
            gin.getBatchWarp(
                TEAM_WORLD_RAIL(),
                src_rank_idx,
                batch_size,
                remote_window, remote_offset,
                local_window, local_offset,
                num_bytes,
                pcclGinOptFlagsDefault | extra_options,
                segment_t()
            );
        });
    }
#endif

#ifdef PCCL_GIN_HAS_GET_GROUP_WARP
    template <typename team_t>
    __device__ __forceinline__
    bool get_group_warp_init(const pcclWindow_t* remote_windows, const int& num_remote_windows,
                             const pcclWindow_t& local_window,
                             const int64_t& num_bytes, const int& src_rank_idx,
                             pcclGinGetGroupWarpState* state) const {
        IS_TEAM_WORLD_RAIL({
            return gin.getGroupWarpInit(
                TEAM_WORLD_RAIL(),
                src_rank_idx,
                remote_windows, num_remote_windows,
                local_window,
                num_bytes,
                state
            );
        });
        return false;
    }

    __device__ __forceinline__
    void get_group_warp_begin(pcclGinGetGroupWarpState* state,
                              const int& total_count,
                              const int& extra_options) const {
        gin.getGroupWarpBegin(
            state,
            total_count,
            pcclGinOptFlagsDefault | extra_options
        );
    }

    __device__ __forceinline__
    void get_group_warp_prepare(const pcclGinGetGroupWarpState* state, const int& ordinal,
                                const pcclWindow_t& remote_window, const int64_t& remote_offset,
                                const pcclWindow_t& local_window, const int64_t& local_offset,
                                const int64_t& num_bytes) const {
        gin.getGroupWarpPrepare(
            state, ordinal,
            remote_window, remote_offset,
            local_window, local_offset,
            num_bytes
        );
    }

    __device__ __forceinline__
    void get_group_warp_commit(const pcclGinGetGroupWarpState* state) const {
        gin.getGroupWarpCommit(state);
    }
#endif

#ifdef PCCL_GIN_HAS_GET_GROUP_EXCLUSIVE
    static __device__ __forceinline__
    void get_group_exclusive_reserve(pcclGinGetGroupWarpState* state,
                                     const int& total_count,
                                     const bool& with_flush) {
        pcclGinGetGroupExclusiveReserveFast(state, total_count, with_flush);
    }

    static __device__ __forceinline__
    void get_group_exclusive_prepare_dump(const pcclGinGetGroupWarpState* state) {
        pcclGinGetGroupExclusivePrepareDumpFast(state);
    }

    static __device__ __forceinline__
    void get_group_exclusive_commit(const pcclGinGetGroupWarpState* state,
                                    const bool& rings_doorbell,
                                    const bool& with_flush,
                                    pcclGinRequest_t* out_request) {
        pcclGinGetGroupExclusiveCommitFast(state, rings_doorbell, with_flush, out_request);
    }

    static __device__ __forceinline__
    void get_group_prepare_fast(const pcclGinGetGroupWarpState* state, const int& ordinal,
                                const pcclWindow_t& remote_window, const int64_t& remote_offset,
                                const int64_t& local_offset) {
        pcclGinGetGroupPrepareFast(state, ordinal, remote_window, remote_offset, local_offset);
    }
#endif

    template <typename coop_t = pcclCoopThread>
    __device__ __forceinline__
    void flush() const {
        gin.flush(coop_t());
    }

    template <typename team_t, typename coop_t = pcclCoopThread>
    __device__ __forceinline__
    void flush_async(const int& src_rank_idx, pcclGinRequest_t* request,
                     const int& extra_options = 0) const {
        IS_TEAM_WORLD_RAIL({
            gin.flushAsync(
                TEAM_WORLD_RAIL(),
                src_rank_idx,
                request,
                coop_t(),
                pcclGinOptFlagsDefault | extra_options
            );
        });
    }

    template <typename team_t, typename remote_action_t>
    __device__ __forceinline__
    void signal(const int& dst_rank_idx, const remote_action_t& remote_action) const {
        IS_TEAM_WORLD_RAIL({
            gin.signal(TEAM_WORLD_RAIL(), dst_rank_idx, remote_action);
        });
    }

    template <typename team_t, int64_t kNumTimeoutCycles>
    __device__ __forceinline__
    void wait_signal(const int& signal_idx, const int& rank_idx) const {
        IS_TEAM_WORLD_RAIL({
            // NOTES: signals are rolling counters, whose width follows the shadow counter type
            const auto shadow_ptr = gin.getSignalShadowPtr(signal_idx);
            const auto target = ++(*shadow_ptr);
            // PCCL waitSignal has no timeout argument; poll the public readSignal
            // to keep timeout and acquire semantics.
            const auto start = clock64();
            while (true) {
                const auto signal = gin.readSignal(signal_idx, sizeof(*shadow_ptr) * 8, hggc::memory_order_acquire);
                if (signal >= target)
                    break;
                if (clock64() - start >= kNumTimeoutCycles) {
                    printf("DeepEP Gin signal timeout, rank: %d, signal_idx: %d, signal: %lu, target: %lu\n",
                           rank_idx, signal_idx, signal, target);
                    ptx::trap();
                }
            }
        });
    }

    // TODO: can we always use a single window?
    template <typename team_t,
              typename remote_action_t = pcclGin_None>
    __device__ __forceinline__
    void put(void* recv_sym_ptr, const pcclWindow_t& send_window, const void* send_window_base_ptr, const void* send_ptr,
             const int64_t& num_bytes, const int& dst_rank_idx, const int& extra_options = 0,
             const remote_action_t& remote_action = remote_action_t()) const {
        IS_TEAM_WORLD_RAIL({
            gin.put(TEAM_WORLD_RAIL(), dst_rank_idx,
                    pccl_window, reinterpret_cast<int64_t>(recv_sym_ptr) - lsa_base_ptr,
                    send_window, reinterpret_cast<int64_t>(send_ptr) - reinterpret_cast<int64_t>(send_window_base_ptr),
                    num_bytes, remote_action, pcclGin_None(), pcclCoopThread(), pcclGin_None(),
                    hggc::thread_scope_thread, hggc::thread_scope_device, pcclGinOptFlagsDefault | extra_options);
        });
    }

    template <typename team_t,
              typename remote_action_t = pcclGin_None>
    __device__ __forceinline__
    void put(void* recv_sym_ptr, void* send_sym_ptr, const int64_t& num_bytes, const int& dst_rank_idx,
             const int& extra_options = 0,
             const remote_action_t& remote_action = remote_action_t()) const {
        // NOTES: local or ICN put will also go through NIC via this API
        put<team_t>(recv_sym_ptr, pccl_window, reinterpret_cast<void*>(lsa_base_ptr), send_sym_ptr,
                    num_bytes, dst_rank_idx, extra_options, remote_action);
    }

    template <typename team_t, typename dtype_t>
    __device__ __forceinline__
    void put_value(dtype_t* sym_ptr, const dtype_t& value, const int& dst_rank_idx,
                   const int& extra_options = 0) const {
        const auto dst_ptr = get_sym_ptr<team_t>(sym_ptr, dst_rank_idx);
        if (dst_ptr != nullptr) {
            ptx::st_relaxed_sys(dst_ptr, value);
        } else {
            EP_DEVICE_ASSERT((not std::is_same_v<team_t, pcclTeamTagLsa>));
            gin.putValue(TEAM_WORLD_RAIL(),
                         dst_rank_idx,
                         pccl_window, reinterpret_cast<int64_t>(sym_ptr) - lsa_base_ptr,
                         value,
                         pcclGin_None(),
                         pcclCoopThread(),
                         pcclGin_None(),
                         hggc::thread_scope_thread,
                         hggc::thread_scope_device,
                         pcclGinOptFlagsDefault | extra_options);
        }
    }

#undef IS_TEAM_WORLD
#undef IS_TEAM_LSA
#undef IS_TEAM_RAIL
#undef IS_TEAM_WORLD_RAIL
#undef IS_TEAM_WORLD_LSA
#undef TEAM_WORLD_RAIL
};

}  // namespace deep_ep::comm
