#pragma once

#include <hggc_bf16.h>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>

namespace deep_ep::ptx {

// Keep the barrier size and alignment consistent across host and device.
struct alignas(8) mbarrier { uint64_t __placeholder; };
using arrival_phase = uint32_t;

// `longlong4` requires 32-byte alignment
static constexpr int kNumVectorAlignBytes = 32;

// Bulk instructions operate on 512 bytes per warp (32 lanes * 16B)
static constexpr int kNumBulkAlignBytes = 512;

#ifdef __HGGCCC__

/// Exceptions
__forceinline__ __device__ void trap() {
    __trap();
}

/// Thread layout
__forceinline__ __device__ int get_warp_idx() {
    return __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
}

__forceinline__ __device__ int get_lane_idx() {
    int lane_idx;
    asm volatile("ppu.mov.s32 %0, %laneid;" : "=r"(lane_idx));
    return lane_idx;
}

/// Election
__forceinline__ __device__ int elect_one_sync() {
    return get_lane_idx() == 0;
}

/// Copies between global and shared memory, and synchronization

__forceinline__ __device__ void mbarrier_arrive_and_set_tx(mbarrier* ptr, const int& num_bytes) {
    // Commit this thread's pending cp.async copies.
    (void)ptr; (void)num_bytes;
    asm volatile("ppu.cp.async.commit_group;\n" ::: "memory");
}

__forceinline__ __device__ void mbarrier_wait_and_flip_phase(mbarrier* ptr, arrival_phase& phase) {
    // Wait for all committed cp.async groups from this thread, then flip phase.
    // No __syncwarp() here — the caller provides it for cross-lane SMEM visibility.
    (void)ptr;
    asm volatile("ppu.cp.async.wait_group 0;\n" ::: "memory");
    phase ^= 1;
}

__forceinline__ __device__ void tma_store_fence() {
    __threadfence_block();
}

template <int kNumRemainingWaits = 0>
__forceinline__ __device__ void tma_store_wait() {
    // Fence this thread's global stores.
    __threadfence();
}

enum L2CacheHint: int64_t {
    kEvictFirst = 0x12f0000000000000ll,
    kEvictNormal = 0x1000000000000000ll
};

__forceinline__ __device__ void cp_async_ca_warp(
    const void* dst_ptr, const void* src_ptr, mbarrier* ptr, const int& num_bytes,
    const L2CacheHint& hint = L2CacheHint::kEvictFirst) {
    // SM80: warp-cooperative cp.async — all 32 lanes MUST call this together (NOT inside elect_one)
    (void)ptr; (void)hint;
    const int lane_idx = threadIdx.x % 32;
    const int num_int4 = num_bytes / sizeof(int4);
    auto smem_dst = static_cast<int4*>(const_cast<void*>(dst_ptr));
    auto gmem_src = static_cast<const int4*>(src_ptr);
    for (int i = lane_idx; i < num_int4; i += 32) {
        asm volatile("ppu.cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                     "r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst + i))),
                     "l"(gmem_src + i));
    }
}

__forceinline__ __device__ void store_smem_warp(
    const void* dst_ptr, const void* src_ptr, const int& num_bytes,
    const L2CacheHint& hint = L2CacheHint::kEvictNormal) {
    // SM80: warp-cooperative store — all 32 lanes MUST call this together (NOT inside elect_one)
    (void)hint;
    const int lane_idx = threadIdx.x % 32;
    const int num_int4 = num_bytes / sizeof(int4);
    auto gmem_dst = static_cast<int4*>(const_cast<void*>(dst_ptr));
    auto smem_src = static_cast<const int4*>(src_ptr);
    for (int i = lane_idx; i < num_int4; i += 32) {
        gmem_dst[i] = smem_src[i];
    }
}

__forceinline__ __device__ void tma_store_1d_lane(
    const void* dst_ptr, const void* src_ptr, const int& num_bytes,
    const L2CacheHint& hint = L2CacheHint::kEvictNormal) {
    // SM80: single-lane store for per-lane conditional paths (e.g. NVLink per-destination)
    (void)hint;
    const int num_int4 = num_bytes / sizeof(int4);
    auto gmem_dst = static_cast<int4*>(const_cast<void*>(dst_ptr));
    auto smem_src = static_cast<const int4*>(src_ptr);
    for (int i = 0; i < num_int4; i++) {
        gmem_dst[i] = smem_src[i];
    }
}

__forceinline__ __device__ void store_smem_warp_iter(
    const void* dst_ptr, const void* src_ptr, const int& num_bytes) {
    // SM80: warp-cooperative iteration over per-lane destinations.
    // All 32 lanes MUST call this. Lanes with dst_ptr == nullptr are skipped.
    auto dst_val = reinterpret_cast<uintptr_t>(dst_ptr);
    uint32_t active = __ballot_sync(0xffffffff, dst_ptr != nullptr);
    while (active) {
        int src_lane = __ffs(active) - 1;
        auto lo = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val), src_lane);
        auto hi = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val >> 32), src_lane);
        auto dest = reinterpret_cast<void*>(
            static_cast<uintptr_t>(lo) | (static_cast<uintptr_t>(hi) << 32));
        store_smem_warp(dest, src_ptr, num_bytes);
        active ^= (1u << src_lane);
    }
}

__forceinline__ __device__ void cp_async_mbarrier_arrive(mbarrier* ptr) {
    // Commit this thread's pending cp.async copies without waiting. This fallback
    // uses per-thread groups instead of attaching completion to the mbarrier.
    // Before consuming shared-memory data, every issuing thread must wait for its
    // copies; the caller must then synchronize lanes for cross-lane consumption.
    (void)ptr;
    asm volatile("ppu.cp.async.commit_group;\n" ::: "memory");
}

// All lanes load one shared tail before iterating over per-lane destinations.
// All 32 lanes must participate, including lanes with dst_ptr == nullptr.
// src_ptr and self_rank_idx must be warp-uniform; every destination must hold
// kNumBytes. Bulk widths describe transfer lengths, not address alignment.
template <int kNumBytes>
__forceinline__ __device__ void store_smem_tail_warp_iter(
    const void* dst_ptr, const void* src_ptr, const int& lane_idx,
    const int& dst_rank_idx, const int& self_rank_idx) {
    EP_STATIC_ASSERT(kNumBytes > 0 and kNumBytes % 128 == 0,
                     "Invalid shared tail size");
    const auto dst_val = reinterpret_cast<uintptr_t>(dst_ptr);
    uint32_t active = __ballot_sync(0xffffffff, dst_ptr != nullptr);
    if (active == 0)
        return;

    constexpr int kNumChunks = kNumBytes / 128;
    uint32_t values[kNumChunks];
    const auto src_words = static_cast<const uint32_t*>(src_ptr);
    #pragma unroll
    for (int chunk = 0; chunk < kNumChunks; ++ chunk)
        values[chunk] = src_words[chunk * 32 + lane_idx];

    while (active) {
        const int src_lane = __ffs(active) - 1;
        const auto lo = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val), src_lane);
        const auto hi = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val >> 32), src_lane);
        auto dest = reinterpret_cast<uint32_t*>(
            static_cast<uintptr_t>(lo) | (static_cast<uintptr_t>(hi) << 32));
        const auto cur_rank = __shfl_sync(0xffffffff, dst_rank_idx, src_lane);
        // Use the widest store that fits the remaining transfer length, then
        // handle the remaining 128-byte planes without reading shared again.
        constexpr int kNumQuads = kNumChunks / 4;
        constexpr int kPairStart = kNumQuads * 4;
        constexpr int kNumPairs = (kNumChunks - kPairStart) / 2;
        constexpr int kScalarStart = kPairStart + kNumPairs * 2;
        #pragma unroll
        for (int quad = 0; quad < kNumQuads; ++ quad) {
            constexpr int kWordsPerPlane = 32;
            const int chunk = quad * 4;
            const auto value = make_uint4(values[chunk], values[chunk + 1],
                                          values[chunk + 2], values[chunk + 3]);
            if (cur_rank == self_rank_idx)
                __ppu_global_store_bulk_volatile_b32x4(dest + chunk * kWordsPerPlane, value);
            else
                __ppu_remote_store_bulk_volatile_b32x4(dest + chunk * kWordsPerPlane, value);
        }
        #pragma unroll
        for (int pair = 0; pair < kNumPairs; ++ pair) {
            const int chunk = kPairStart + pair * 2;
            const auto value = make_uint2(values[chunk], values[chunk + 1]);
            if (cur_rank == self_rank_idx)
                __ppu_global_store_bulk_volatile_b32x2(dest + chunk * 32, value);
            else
                __ppu_remote_store_bulk_volatile_b32x2(dest + chunk * 32, value);
        }
        #pragma unroll
        for (int chunk = kScalarStart; chunk < kNumChunks; ++ chunk) {
            if (cur_rank == self_rank_idx)
                __ppu_global_store_bulk_volatile_b32(dest + chunk * 32, values[chunk]);
            else
                __ppu_remote_store_bulk_volatile_b32(dest + chunk * 32, values[chunk]);
        }
        active ^= (1u << src_lane);
    }
}

/// PPU bulk copy utilities
/// Bulk instructions operate on global memory only (not smem), 512 bytes per warp.

__forceinline__ __device__ void bulk_load_cg(uint4& val, const void* ptr) {
    val = __ppu_global_ldcg_bulk_b32x4(ptr);
}

// Peer memory over ICNLink, with rtmd=1 as in PCCL's symmetric reduce kernels
// NOTES: lane `l` component `c` holds word `l + 32 c` of the 512 bytes at `ptr`, the same mapping as the local
// bulk load/store, for any 16-byte-aligned `ptr`
__forceinline__ __device__ void bulk_load_remote(uint4& val, const void* ptr) {
    val = __ppu_remote_load_bulk_b32x4(ptr, 1);
}

__forceinline__ __device__ void bulk_store_remote_cg(void* ptr, uint4& val) {
    __ppu_remote_store_bulk_volatile_b32x4(ptr, val);
}

__forceinline__ __device__ void bulk_store_local_cg(void* ptr, uint4& val) {
    __ppu_global_store_bulk_volatile_b32x4(ptr, val);
}

// Non-volatile 512B L1-bypassing (`.kp2`) bulk stores for LSA collectives;
// visibility is enforced by subsequent store-drain + release barrier.
// Remote store uses rtmd=1 matching `bulk_load_remote` for optimal ICN routing.
__forceinline__ __device__ void bulk_store_remote(void* ptr, uint4& val) {
    __ppu_remote_store_bulk_b32x4(ptr, val, 1);
}

__forceinline__ __device__ void bulk_store_local(void* ptr, uint4& val) {
    __ppu_global_stcg_bulk_b32x4(ptr, val);
}

// Drain this warp's pending `.kp2` vector stores (`s.wait vstcnt(0)`) before CTA sync + release barrier.
__forceinline__ __device__ void wait_vector_stores() {
    __ppu_wait_vstcnt(0);
}

// Store one shared-memory payload into a full 512B global slot. The caller must
// provide 512 writable bytes at every destination; bytes beyond the payload are
// zero-filled in registers, without reading past the payload into the mbarrier.
// All 32 lanes must call this together, with warp-uniform src_ptr.
template <int kNumBytes>
__forceinline__ __device__ void bulk_store_smem_warp_iter(
    const void* dst_ptr, const void* src_ptr,
    const int& lane_idx, const int& dst_rank_idx, const int& self_rank_idx) {
    EP_STATIC_ASSERT(kNumBytes > 0 and kNumBytes <= kNumBulkAlignBytes,
                     "Invalid bulk store payload size");
    EP_STATIC_ASSERT(kNumBytes % sizeof(uint32_t) == 0, "Unaligned bulk store payload");

    const auto dst_val = reinterpret_cast<uintptr_t>(dst_ptr);
    uint32_t active = __ballot_sync(0xffffffff, dst_ptr != nullptr);
    if (active == 0)
        return;

    // PPU b32x4 component c maps to word lane_idx + 32*c, as verified by an
    // M890P SDK probe. A lane-linear uint4 load from shared memory is incorrect.
    constexpr int kNumWords = kNumBytes / sizeof(uint32_t);
    const auto src_words = static_cast<const uint32_t*>(src_ptr);
    uint4 reg = make_uint4(
        lane_idx < kNumWords ? src_words[lane_idx] : 0,
        lane_idx + 32 < kNumWords ? src_words[lane_idx + 32] : 0,
        lane_idx + 64 < kNumWords ? src_words[lane_idx + 64] : 0,
        lane_idx + 96 < kNumWords ? src_words[lane_idx + 96] : 0);

    while (active) {
        const int src_lane = __ffs(active) - 1;
        const auto lo = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val), src_lane);
        const auto hi = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val >> 32), src_lane);
        auto dest = reinterpret_cast<void*>(
            static_cast<uintptr_t>(lo) | (static_cast<uintptr_t>(hi) << 32));
        const auto cur_rank = __shfl_sync(0xffffffff, dst_rank_idx, src_lane);
        if (cur_rank == self_rank_idx)
            bulk_store_local_cg(dest, reg);
        else
            bulk_store_remote_cg(dest, reg);
        active ^= (1u << src_lane);
    }
}

template <typename T>
__forceinline__ __device__ int ptr_align_4b(T* ptr) {
    return reinterpret_cast<uint64_t>(ptr) % 4;
}

template <typename T, int UNROLL, bool RMT>
__device__ __forceinline__ void bulk_copy_512b_per_warp(
    const T* srcAddr, T* dstAddr, const int offset, const int Npack) {

    constexpr int kBulkV4Elems = 512 / sizeof(T);
    T* src = const_cast<T*>(srcAddr) + offset;
    T* dst = dstAddr + offset;

    const int inc = UNROLL * kBulkV4Elems;
    int w = 0;
    int nMainLoops = Npack - 1;
    int nOptLoops = nMainLoops / 2 * 2;

    uint4 vals[2][UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u)
        bulk_load_cg(vals[0][u], src + u * kBulkV4Elems);

    while (w < nOptLoops) {
        #pragma unroll
        for (int phase0 = 0; phase0 < 2; ++phase0) {
            int phase1 = (phase0 + 1) & 0x1;
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u)
                bulk_load_cg(vals[phase1][u], src + inc + u * kBulkV4Elems);
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                if constexpr (RMT)
                    bulk_store_remote_cg(dst + u * kBulkV4Elems, vals[phase0][u]);
                else
                    bulk_store_local_cg(dst + u * kBulkV4Elems, vals[phase0][u]);
            }
            src += inc;
            dst += inc;
            w += 1;
        }
    }

    while (w < Npack) {
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            if constexpr (RMT)
                bulk_store_remote_cg(dst + u * kBulkV4Elems, vals[0][u]);
            else
                bulk_store_local_cg(dst + u * kBulkV4Elems, vals[0][u]);
        }
        w += 1;
        src += inc;
        dst += inc;
        if (w < Npack) {
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u)
                bulk_load_cg(vals[0][u], src + u * kBulkV4Elems);
        }
    }
}

template <typename T, int UNROLL, bool RMT = true>
__device__ __forceinline__ void bulk_copy_warp(
    const T* src, T* dst, int N, int lane_idx) {

    constexpr int kBulkV4Elems = 512 / sizeof(T);
    int Nrem = N;
    if (Nrem <= 0) return;

    int align4B = ptr_align_4b(src) | ptr_align_4b(dst);
    int offset = 0;

    if (align4B == 0) {
        int Npack = Nrem / (kBulkV4Elems * UNROLL);
        int Nelem = Npack * (kBulkV4Elems * UNROLL);
        if (Npack > 0)
            bulk_copy_512b_per_warp<T, UNROLL, RMT>(src, dst, offset, Npack);
        Nrem -= Nelem;
        if (Nrem == 0) return;
        offset += Nelem;

        Npack = Nrem / kBulkV4Elems;
        Nelem = Npack * kBulkV4Elems;
        if (Npack > 0)
            bulk_copy_512b_per_warp<T, 1, RMT>(src, dst, offset, Npack);
        Nrem -= Nelem;
        if (Nrem == 0) return;
        offset += Nelem;
    }

    for (int i = lane_idx; i < Nrem; i += 32)
        dst[offset + i] = __ldcg(src + offset + i);
}

template <typename T, int UNROLL>
__forceinline__ __device__ void bulk_copy_warp_iter(
    const void* dst_ptr, const void* src_ptr, const int& num_bytes,
    const int& lane_idx, const int& dst_rank_idx, const int& self_rank_idx) {

    auto dst_val = reinterpret_cast<uintptr_t>(dst_ptr);
    uint32_t active = __ballot_sync(0xffffffff, dst_ptr != nullptr);
    const int N = num_bytes / static_cast<int>(sizeof(T));

    while (active) {
        int src_lane = __ffs(active) - 1;
        auto lo = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val), src_lane);
        auto hi = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val >> 32), src_lane);
        auto dest = reinterpret_cast<T*>(
            static_cast<uintptr_t>(lo) | (static_cast<uintptr_t>(hi) << 32));

        auto cur_dst_rank = __shfl_sync(0xffffffff, dst_rank_idx, src_lane);
        if (cur_dst_rank == self_rank_idx)
            bulk_copy_warp<T, UNROLL, false>(
                static_cast<const T*>(src_ptr), dest, N, lane_idx);
        else
            bulk_copy_warp<T, UNROLL, true>(
                static_cast<const T*>(src_ptr), dest, N, lane_idx);

        active ^= (1u << src_lane);
    }
}

// Load source once per chunk, store to all destinations — avoids redundant L2 reads
// NOTES: `kMaxRemoteDsts` bounds the register array holding deduplicated remote
// destinations. Callers MUST pass an upper bound on the number of deduplicated remote
// ranks (e.g. `kNumTopk`), otherwise `remote_dsts` overflows on the stack.
// `extra_local_dst` (optional, warp-uniform) is an always-local destination written with
// the same loaded registers — used to fuse the RDMA send_buffer build so `src` is read once.
// NOTES: this variant and `bulk_copy_warp_iter_local_broadcast` are deliberately separate
// implementations. The dispatch hot loop needs the destination classification hoisted out
// of the chunk loop and a branch-free back-to-back bulk-store stream; a unified variant
// paying per-chunk ballot re-gathering plus a runtime local/remote branch per store
// measurably regresses dispatch at small batch sizes. The all-local epilogue path instead
// must avoid any runtime-indexed local array (see its NOTES).
template <typename T, int UNROLL, int kMaxRemoteDsts = 8>
__forceinline__ __device__ void bulk_copy_warp_iter_broadcast(
    const void* dst_ptr, const void* src_ptr, const int& num_bytes,
    const int& lane_idx, const int& dst_rank_idx, const int& self_rank_idx,
    void* extra_local_dst = nullptr) {

    T* extra_local = static_cast<T*>(extra_local_dst);
    auto dst_val = reinterpret_cast<uintptr_t>(dst_ptr);
    uint32_t active = __ballot_sync(0xffffffff, dst_ptr != nullptr);
    if (active == 0 && extra_local == nullptr) return;

    constexpr int kBulkV4Elems = 512 / sizeof(T);
    constexpr int kChunkElems = UNROLL * kBulkV4Elems;
    const int N = num_bytes / static_cast<int>(sizeof(T));
    const int num_chunks = N / kChunkElems;

    T* remote_dsts[kMaxRemoteDsts];
    T* local_dst = nullptr;
    int num_remote = 0;

    uint32_t remaining = active;
    while (remaining) {
        int src_lane = __ffs(remaining) - 1;
        auto lo = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val), src_lane);
        auto hi = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val >> 32), src_lane);
        auto dest = reinterpret_cast<T*>(
            static_cast<uintptr_t>(lo) | (static_cast<uintptr_t>(hi) << 32));
        auto cur_rank = __shfl_sync(0xffffffff, dst_rank_idx, src_lane);

        if (cur_rank == self_rank_idx)
            local_dst = dest;
        else
            remote_dsts[num_remote++] = dest;

        remaining ^= (1u << src_lane);
    }

    const T* src = static_cast<const T*>(src_ptr);

    for (int c = 0; c < num_chunks; c++) {
        const int base = c * kChunkElems;
        uint4 regs[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; u++)
            bulk_load_cg(regs[u], src + base + u * kBulkV4Elems);

        for (int d = 0; d < num_remote; d++) {
            #pragma unroll
            for (int u = 0; u < UNROLL; u++)
                bulk_store_remote_cg(remote_dsts[d] + base + u * kBulkV4Elems, regs[u]);
        }

        if (local_dst != nullptr) {
            #pragma unroll
            for (int u = 0; u < UNROLL; u++)
                bulk_store_local_cg(local_dst + base + u * kBulkV4Elems, regs[u]);
        }

        if (extra_local != nullptr) {
            #pragma unroll
            for (int u = 0; u < UNROLL; u++)
                bulk_store_local_cg(extra_local + base + u * kBulkV4Elems, regs[u]);
        }
    }

    int processed = num_chunks * kChunkElems;

    // 512B-granular bulk stage for the remainder: load once → store to all destinations.
    // Mirrors `bulk_copy_warp`'s single-unroll pass so sub-chunk tails avoid the scalar path.
    const int num_512b = (N - processed) / kBulkV4Elems;
    for (int p = 0; p < num_512b; ++p) {
        const int base = processed + p * kBulkV4Elems;
        uint4 reg;
        bulk_load_cg(reg, src + base);
        for (int d = 0; d < num_remote; ++d)
            bulk_store_remote_cg(remote_dsts[d] + base, reg);
        if (local_dst != nullptr)
            bulk_store_local_cg(local_dst + base, reg);
        if (extra_local != nullptr)
            bulk_store_local_cg(extra_local + base, reg);
    }
    processed += num_512b * kBulkV4Elems;

    // Scalar tail for the final sub-512B remainder: still load src once per lane, store to all.
    if (processed < N) {
        const int rem = N - processed;
        for (int i = lane_idx; i < rem; i += 32) {
            const T v = __ldcg(src + processed + i);
            for (int d = 0; d < num_remote; ++d)
                remote_dsts[d][processed + i] = v;
            if (local_dst != nullptr)
                local_dst[processed + i] = v;
            if (extra_local != nullptr)
                extra_local[processed + i] = v;
        }
    }
}

// All-local variant of `bulk_copy_warp_iter_broadcast`: every active lane's destination is
// a local global-memory address (there may be several, unlike the single `local_dst` slot
// above). The source is loaded once per chunk and broadcast to every destination, avoiding
// the per-destination re-read of `bulk_copy_warp_iter`. All 32 lanes MUST call this together.
// NOTES: destination pointers are re-gathered from the ballot mask per chunk instead of
// being cached in a per-thread array — on SM80-class PPU targets a dynamically indexed
// local array is lowered to SHARED memory (array_bytes * kNumThreads per block), which
// blows the static SMEM budget when the launch requests near-full dynamic SMEM.
template <typename T, int UNROLL>
__forceinline__ __device__ void bulk_copy_warp_iter_local_broadcast(
    const void* dst_ptr, const void* src_ptr, const int& num_bytes, const int& lane_idx) {

    auto dst_val = reinterpret_cast<uintptr_t>(dst_ptr);
    const uint32_t active = __ballot_sync(0xffffffff, dst_ptr != nullptr);
    if (active == 0) return;

    constexpr int kBulkV4Elems = 512 / sizeof(T);
    constexpr int kChunkElems = UNROLL * kBulkV4Elems;
    const int N = num_bytes / static_cast<int>(sizeof(T));
    const int num_chunks = N / kChunkElems;
    const T* src = static_cast<const T*>(src_ptr);

    for (int c = 0; c < num_chunks; ++ c) {
        const int base = c * kChunkElems;
        uint4 regs[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++ u)
            bulk_load_cg(regs[u], src + base + u * kBulkV4Elems);

        uint32_t mask = active;
        while (mask) {
            const int src_lane = __ffs(mask) - 1;
            auto lo = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val), src_lane);
            auto hi = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val >> 32), src_lane);
            auto dest = reinterpret_cast<T*>(
                static_cast<uintptr_t>(lo) | (static_cast<uintptr_t>(hi) << 32));
            #pragma unroll
            for (int u = 0; u < UNROLL; ++ u)
                bulk_store_local_cg(dest + base + u * kBulkV4Elems, regs[u]);
            mask ^= (1u << src_lane);
        }
    }

    int processed = num_chunks * kChunkElems;

    // 512B-granular bulk stage for the remainder: load once → store to all destinations
    const int num_512b = (N - processed) / kBulkV4Elems;
    for (int p = 0; p < num_512b; ++ p) {
        const int base = processed + p * kBulkV4Elems;
        uint4 reg;
        bulk_load_cg(reg, src + base);
        uint32_t mask = active;
        while (mask) {
            const int src_lane = __ffs(mask) - 1;
            auto lo = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val), src_lane);
            auto hi = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val >> 32), src_lane);
            auto dest = reinterpret_cast<T*>(
                static_cast<uintptr_t>(lo) | (static_cast<uintptr_t>(hi) << 32));
            bulk_store_local_cg(dest + base, reg);
            mask ^= (1u << src_lane);
        }
    }
    processed += num_512b * kBulkV4Elems;

    // Scalar tail for the final sub-512B remainder: destinations walked outer so no warp
    // collective sits inside the divergent lane-strided loop; the sub-512B re-read per
    // destination is negligible
    if (processed < N) {
        uint32_t mask = active;
        while (mask) {
            const int src_lane = __ffs(mask) - 1;
            auto lo = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val), src_lane);
            auto hi = __shfl_sync(0xffffffff, static_cast<unsigned>(dst_val >> 32), src_lane);
            auto dest = reinterpret_cast<T*>(
                static_cast<uintptr_t>(lo) | (static_cast<uintptr_t>(hi) << 32));
            for (int i = processed + lane_idx; i < N; i += 32)
                dest[i] = __ldcg(src + i);
            mask ^= (1u << src_lane);
        }
    }
}

template <class dtype_t>
__forceinline__ __device__ void cp_async_ca(const dtype_t* gmem_src, const dtype_t* smem_dst) {
    EP_STATIC_ASSERT(sizeof(dtype_t) == 4 or sizeof(dtype_t) == 8 or sizeof(dtype_t) == 16, "Invalid dtype bytes");
    asm volatile("ppu.cp.async.ca.shared.global [%0], [%1], %2;\n" ::
                 "r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst))),
                 "l"(gmem_src),
                 "n"(sizeof(dtype_t)));
}

/// Barriers
template <int kNumThreads>
__forceinline__ __device__ void named_barrier(const int& idx) {
    // Equivalent to `barrier.sync.aligned`, which requires all threads run the same location of code
    asm volatile("ppu.bar.sync %0, %1;" ::"r"(idx), "r"(kNumThreads));
}

// Different warp roles rendezvous at different call sites; every participating lane must arrive.
template <int kNumThreads>
__forceinline__ __device__ void named_barrier_unaligned(const int& idx) {
    asm volatile("ppu.bar.sync %0, %1;" :: "r"(idx), "r"(kNumThreads) : "memory");
}

/// LD/ST instructions
__forceinline__ __device__ int4 ldg_with_gez_pred(const int4* ptr, const int& value, const L2CacheHint& cache_hint = L2CacheHint::kEvictFirst) {
    int4 ret = make_int4(0, 0, 0, 0);
    (void)cache_hint;
    if (value >= 0) {
        asm volatile(
            "ppu.ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];\n\t"
            : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
            : "l"(ptr)
            : "memory");
    }
    return ret;
}

__forceinline__ __device__ int4 ldg_with_gtz_pred(const int4* ptr, const int& value, const L2CacheHint& cache_hint = L2CacheHint::kEvictFirst) {
    int4 ret = make_int4(0, 0, 0, 0);
    (void)cache_hint;
    if (value > 0) {
        asm volatile(
            "ppu.ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];\n\t"
            : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
            : "l"(ptr)
            : "memory");
    }
    return ret;
}

__forceinline__ __device__ int4 ld_with_gez_pred(const int4* ptr, const int& value, const L2CacheHint& cache_hint = L2CacheHint::kEvictFirst) {
    int4 ret = make_int4(0, 0, 0, 0);
    (void)cache_hint;
    if (value >= 0) {
        asm volatile(
            "ppu.ld.global.v4.s32 {%0, %1, %2, %3}, [%4];\n\t"
            : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
            : "l"(ptr)
            : "memory");
    }
    return ret;
}

__forceinline__ __device__ int4 ldg(const int4* ptr) {
    return __ldg(ptr);
}

template <typename dtype_t>
__forceinline__ __device__ void st_with_gez_pred(dtype_t* ptr, dtype_t value, const int& condition) {
    EP_STATIC_ASSERT(sizeof(dtype_t) == 4, "Invalid data type");
    auto view = *reinterpret_cast<int*>(&value);
    asm volatile(
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  ppu.cmpp.ge.s32 p, %2, 0;\n\t"
        "  @p ppu.st.global.s32 [%0], %1;\n\t"
        "}"
        :: "l"(ptr), "r"(view), "r"(condition)
        : "memory");
}

// Loads `ptr` only if `lhs > rhs`, zeros otherwise; `.cg` keeps reused receive slots out of L1
__forceinline__ __device__ float4 ld_with_gt_pred(const float4* ptr, const int& lhs = 1, const int& rhs = 0) {
    float4 ret = make_float4(0, 0, 0, 0);
    asm volatile(
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  ppu.cmpp.gt.s32 p, %5, %6;\n\t"
        "  @p ppu.ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n\t"
        "}"
        : "+f"(ret.x), "+f"(ret.y), "+f"(ret.z), "+f"(ret.w)
        : "l"(ptr), "r"(lhs), "r"(rhs)
        : "memory");
    return ret;
}

__forceinline__ __device__ void st_with_gt_pred(float4* ptr, const float4& value, const int& lhs = 1, const int& rhs = 0) {
    asm volatile(
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  ppu.cmpp.gt.s32 p, %5, %6;\n\t"
        "  @p ppu.st.global.v4.f32 [%0], {%1, %2, %3, %4};\n\t"
        "}"
        :: "l"(ptr), "f"(value.x), "f"(value.y), "f"(value.z), "f"(value.w), "r"(lhs), "r"(rhs)
        : "memory");
}

__forceinline__ __device__ longlong4_t ld_with_gt_pred(const longlong4_t* ptr, const int& lhs = 1, const int& rhs = 0) {
    longlong4_t value{};
    auto* parts = reinterpret_cast<float4*>(&value);
    const auto* src = reinterpret_cast<const float4*>(ptr);
    parts[0] = ld_with_gt_pred(src, lhs, rhs);
    parts[1] = ld_with_gt_pred(src + 1, lhs, rhs);
    return value;
}

__forceinline__ __device__ void st_with_gt_pred(longlong4_t* ptr, const longlong4_t& value, const int& lhs = 1, const int& rhs = 0) {
    auto* dst = reinterpret_cast<float4*>(ptr);
    const auto* parts = reinterpret_cast<const float4*>(&value);
    st_with_gt_pred(dst, parts[0], lhs, rhs);
    st_with_gt_pred(dst + 1, parts[1], lhs, rhs);
}

template <typename dtype_t>
__forceinline__ __device__ dtype_t ld_volatile(const void* ptr) {
    if constexpr (sizeof(dtype_t) == 4) {
        uint32_t value;
        asm volatile("ppu.ld.volatile.global.u32 %0, [%1];" : "=r"(value) : "l"(ptr));
        return reinterpret_cast<const dtype_t&>(value);
    } else if constexpr (sizeof(dtype_t) == 8) {
        uint64_t value;
        asm volatile("ppu.ld.volatile.global.u64 %0, [%1];" : "=l"(value) : "l"(ptr));
        return reinterpret_cast<const dtype_t&>(value);
    } else {
        EP_STATIC_ASSERT(sizeof(dtype_t) == 4 or sizeof(dtype_t) == 8, "Invalid data type length");
    }
}

__forceinline__ __device__ void red_add(const int64_t* ptr, const int64_t& value) {
    // SM80: use atomicAdd as fallback for red.gpu.global
    atomicAdd(reinterpret_cast<unsigned long long*>(const_cast<int64_t*>(ptr)),
              static_cast<unsigned long long>(value));
}

__forceinline__ __device__ void red_add_rel_sys(const int* ptr, const int& value) {
    asm volatile("ppu.atom.release.sys.global.add.s32 _, [%0], %1;" :: "l"(ptr), "r"(value));
}

__forceinline__ __device__ void red_add_rel_sys(const int64_t* ptr, const int64_t& value) {
    asm volatile("ppu.atom.release.sys.global.add.u64 _, [%0], %1;" :: "l"(ptr), "l"(value));
}

template <typename dtype_t>
__forceinline__ __device__ dtype_t ld_acquire_sys(const dtype_t* ptr) {
    if constexpr (sizeof(dtype_t) == 4) {
        uint32_t value;
        asm volatile("ppu.ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(ptr));
        return reinterpret_cast<const dtype_t&>(value);
    } else if constexpr (sizeof(dtype_t) == 8) {
        uint64_t value;
        asm volatile("ppu.ld.acquire.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(ptr));
        return reinterpret_cast<const dtype_t&>(value);
    } else {
        EP_STATIC_ASSERT(sizeof(dtype_t) == 4 or sizeof(dtype_t) == 8, "Invalid data type length");
    }
}

template <typename dtype_t>
__forceinline__ __device__ void st_relaxed_sys(void* ptr, dtype_t value) {
    if constexpr (sizeof(dtype_t) == 4) {
        uint32_t int_value = reinterpret_cast<const uint32_t&>(value);
        asm volatile("ppu.st.relaxed.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(int_value));
    } else if constexpr (sizeof(dtype_t) == 8) {
        uint64_t int_value = reinterpret_cast<const uint64_t&>(value);
        asm volatile("ppu.st.relaxed.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(int_value));
    } else {
        EP_STATIC_ASSERT(sizeof(dtype_t) == 4 or sizeof(dtype_t) == 8, "Invalid data type length");
    }
}

template <typename dtype_t>
__forceinline__ __device__ void st_release_sys(void* ptr, dtype_t value) {
    if constexpr (sizeof(dtype_t) == 4) {
        uint32_t int_value = reinterpret_cast<const uint32_t&>(value);
        asm volatile("ppu.st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(int_value));
    } else if constexpr (sizeof(dtype_t) == 8) {
        uint64_t int_value = reinterpret_cast<const uint64_t&>(value);
        asm volatile("ppu.st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(int_value));
    } else {
        EP_STATIC_ASSERT(sizeof(dtype_t) == 4 or sizeof(dtype_t) == 8, "Invalid data type length");
    }
}

/// General fences
__device__ __forceinline__ void fence_acquire_sys() {
    asm volatile("ppu.fence.acquire.sys;" ::: "memory");
}

__device__ __forceinline__ void fence_acq_rel_sys() {
    asm volatile("ppu.fence.acq_rel.sys;" ::: "memory");
}

// Plain stores already read shared memory synchronously; keep the completion fence anyway.
template <int kNumRemainingWaits = 0>
__device__ __forceinline__ void tma_store_wait_read() {
    tma_store_wait<kNumRemainingWaits>();
}

template <int kNumBytes>
__device__ __forceinline__ void st_bulk(void* smem_ptr) {
    EP_STATIC_ASSERT(kNumBytes % sizeof(uint64_t) == 0, "Unaligned shared-memory clear");
    for (int i = get_lane_idx(); i < kNumBytes / sizeof(uint64_t); i += 32)
        static_cast<uint64_t*>(smem_ptr)[i] = 0;
    __syncwarp();
}

// Must be called by all lanes; PPU remote FP32 atomic add requires system scope.
__device__ __forceinline__ void tma_store_reduce_add_f32(
    float* dst_ptr, const void* src_ptr, const int& num_bytes) {
    const auto src = static_cast<const float*>(src_ptr);
    for (int i = get_lane_idx(); i < num_bytes / sizeof(float); i += 32)
        atomicAdd_system(dst_ptr + i, src[i]);
}

/// Intrinsics
template <typename dtype_t>
__device__ __forceinline__ dtype_t exchange(dtype_t ptr, const int& src_lane_idx) {
    EP_STATIC_ASSERT(sizeof(dtype_t) % sizeof(int) == 0, "");
    const auto send_int_values = reinterpret_cast<int*>(&ptr);
    dtype_t recv_dtype;
    auto recv_int_values = reinterpret_cast<int*>(&recv_dtype);
    #pragma unroll
    for (int i = 0; i < sizeof(dtype_t) / sizeof(int); ++i)
        recv_int_values[i] = __shfl_sync(0xffffffff, send_int_values[i], src_lane_idx);
    return recv_dtype;
}

__device__ __forceinline__ unsigned gather(const bool& value) {
    return __ballot_sync(0xffffffff, value);
}

__device__ __forceinline__ bool all(const bool& value) {
    return __all_sync(0xffffffff, value);
}

__device__ __forceinline__ bool any(const bool& value) {
    return __any_sync(0xffffffff, value);
}

__device__ __forceinline__ unsigned reduce_or(const unsigned& value) {
    return __reduce_or_sync(0xffffffff, value);
}

__device__ __forceinline__ unsigned long long reduce_or(const unsigned long long& value) {
    const auto low = __reduce_or_sync(0xffffffff, static_cast<unsigned>(value));
    const auto high = __reduce_or_sync(0xffffffff, static_cast<unsigned>(value >> 32));
    return (static_cast<unsigned long long>(high) << 32) | low;
}

__device__ __forceinline__ int reduce_add(const int& value) {
    return __reduce_add_sync(0xffffffff, value);
}

__device__ __forceinline__ unsigned match(const int& value) {
    return __match_any_sync(0xffffffff, value);
}

__device__ __forceinline__ int fns(const unsigned& value, const int& offset) {
    return __fns(value, 0, offset);
}

template <typename dtype_t>
__device__ __forceinline__ auto ffs(const dtype_t& value) {
    if constexpr (sizeof(dtype_t) == 4) {
        return __ffs(static_cast<int>(value)) - 1;
    } else {
        EP_STATIC_ASSERT(sizeof(dtype_t) == 8, "Invalid data type");
        return __ffsll(static_cast<long long>(value)) - 1;
    }
}

__device__ __forceinline__ int get_master_lane_idx(const unsigned& mask) {
    // NOTES: this must NOT be written as `asm volatile("bfind.u32 ...")`. PPU has no native
    // `bfind`, so the inline asm is lowered into a bit-by-bit scan from bit 31 downwards -- a
    // divergent loop of up to 32 iterations, with execution-mask save/restore, executed once per
    // token by four kernels (`dispatch.cuh`'s per-token `deduplicate`, both epilogues, and
    // `combine.cuh`). Measured on `dispatch_copy_epilogue_impl`: removing a single call site cut
    // the kernel from ~100 us to ~80 us. `__clz` maps to the native `v.blzd.b32`, one instruction.
    // The two forms are bit-identical including the empty-mask case: `bfind.u32(0)` yields
    // 0xffffffff, and `31 - __clz(0)` is `31 - 32 == -1`, the same bit pattern.
    return 31 - __clz(mask);
}

__device__ __forceinline__ bool deduplicate(const int& value, const int& lane_idx) {
    return get_master_lane_idx(match(value)) == lane_idx;
}

__device__ __forceinline__ int warp_inclusive_sum(int value, const int& lane_idx) {
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const auto synced = __shfl_up_sync(0xffffffff, value, offset);
        if (lane_idx >= offset)
            value += synced;
    }
    return value;
}

__device__ __forceinline__ float2 fadd2(const float2& a, const float2& b) {
    return {a.x + b.x, a.y + b.y};
}

__device__ __forceinline__ float4 fadd4(const float4& a, const float4& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}

__device__ __forceinline__ float4 fmul4(const float4& a, const float& b) {
    return {a.x * b, a.y * b, a.z * b, a.w * b};
}

__device__ __forceinline__ void accumulate(float2& a, ppu_bfloat162 b) {
#if defined(DEEPEP_USE_SDK_2V3)
    const auto [x, y] = __hg_bfloat1622float2(b);
#else
    const auto [x, y] = __bfloat1622float2(b);
#endif
    a.x += x, a.y += y;
}

#endif

} // namespace deep_ep::ptx
