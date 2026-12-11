#include <deep_ep/legacy/common/configs.cuh>
#include "deep_ep/common/exception.cuh"
#include "launch.cuh"
#ifndef DEEPEP_LEGACY_BACKEND_GIN
#include <deep_ep/legacy/common/ibgda_device.cuh>
#endif
#include <deep_ep/legacy/common/utils.cuh>
#include <deep_ep/legacy/common/profiler.cuh>
#include <deep_ep/legacy/common/backend_traits.cuh>
#include "backend.cuh"

#if defined(DEEPEP_USE_SDK_2V3)
#include <sail/cooperative_groups.h>
namespace cg = sail::cooperative_groups;
#else
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#endif
#include <hggc_fp8.h>
namespace deep_ep::legacy {

namespace internode_ll {

#if defined(HGGC_VERSION) && HGGC_VERSION >= 12080
__device__ __forceinline__ __hg_fp8_storage_t cvt_float2_to_fp4x2(float2 val) {
    unsigned short storage;
    asm("{ .reg .b8 __$temp1;                                        \n"
        " ppu.cvt.rtte.satfinite.e2m1x2.f32 __$temp1, %2, %1;        \n"
        " ppu.mov.b16 %0, {__$temp1, 0};}\n"
        : "=h"(storage)
        : "f"(val.x), "f"(val.y));
    return (__hg_fp8_storage_t)storage;
}
#endif

// Warp-parallel reduction of the first `num_topk` values in shared memory.
// Each lane reads one element and `warp_reduce_max` broadcasts the final max
// to all lanes. `num_topk` is warp-uniform and <= 32, so there is no warp
// divergence beyond the consistent `lane < num_topk` predicate pattern.
__device__ __forceinline__
float reduce_topk_amax(const float* values, int num_topk, float init) {
    const int lane = get_lane_id();
    float value = lane < num_topk ? values[lane] : init;
    return warp_reduce_max(value);  // every lane receives the final max
}

// Direct-dispatch: sender P2P-writes into receiver's packed buffers, skipping
// intermediate staging. Reservation via `rdma_packed_recv_count` (atomic);
// sender publishes base slot via `rdma_recv_begin`; recv phase reshapes
// row-major `rdma_packed_recv_x_scales` into col-major `packed_recv_x_scales`.
// Every (rank, dst_rank) pair must be NVLink-reachable, i.e. `Backend::p2p_ptr`
// must be non-zero for all peers -- guaranteed by the `is_icn_only` requirement on
// `Buffer::use_direct`. Backend-agnostic: sailSHMEM resolves peers through the
// GDA symmetric heap, GIN through the LSA window mapping.
constexpr int kNumPerChannels         = 128;            // block-128 scale group size
constexpr int kMXFP4QuantSize         = 32;             // MXFP4 block-32 scale group size
constexpr int kNumMaxWarpGroups       = 32;
constexpr int kNumMaxWarps            = 32;
constexpr int kNumMaxTokensPerWave    = 32;
// Hard cap on top-k: the combine kernels size their per-token register arrays
// for at most 32 slots, so 32 is the tightest bound that is still a real kernel
// limit. Here it sizes the per-token quant scale staging in shared memory
// (`QuantSharedMem::data[2][kNumMaxTokensPerWave][kNumMaxTopK]`, PERTOKEN quant
// types only) and the unrolled reduction over top-k slots.
constexpr int kNumMaxTopK             = 32;
constexpr int kNumElemsPerRead        = sizeof(int4) / sizeof(ppu_bfloat16);

// UE8M0 vs E4M3 is a runtime `round_scale` arg, not a separate enum.
enum class QuantType {
    BF16,                       // no quant
    FP8_BLOCK128,               // FP8E4M3 (round_scale=false) or FP8UE8M0 (round_scale=true)
    FP8_PERTOKEN,
    INT8_BLOCK128,              // INT8 symmetric, amax/127 per block-128
    INT8_PERTOKEN,              // INT8 symmetric, amax/127 per token
    MXFP4_BLOCK32_ROW,          // MXFP4 block-32, row-major scales (zero-copy at recv)
    MXFP4_BLOCK32_COL,          // MXFP4 block-32, column-major scales (recv-phase transpose)
};


enum class QuantDtype { BF16, FP8, INT8, FP4E2M1 };
enum class QuantScope { Block128, PerToken, Block32 };

constexpr QuantDtype decode_dtype(bool use_fp8, bool use_int8, bool use_fp4) {
    if (use_fp8)  return QuantDtype::FP8;
    if (use_int8) return QuantDtype::INT8;
    if (use_fp4)  return QuantDtype::FP4E2M1;
    return QuantDtype::BF16;
}

constexpr QuantType make_quant_type(QuantDtype d, QuantScope s, bool mxfp4_row_major = true) {
    switch (d) {
        case QuantDtype::BF16:    return QuantType::BF16;
        case QuantDtype::FP8:     return s == QuantScope::PerToken ? QuantType::FP8_PERTOKEN : QuantType::FP8_BLOCK128;
        case QuantDtype::INT8:    return s == QuantScope::PerToken ? QuantType::INT8_PERTOKEN : QuantType::INT8_BLOCK128;
        case QuantDtype::FP4E2M1: return mxfp4_row_major ? QuantType::MXFP4_BLOCK32_ROW : QuantType::MXFP4_BLOCK32_COL;
        default: break;
    }
    return QuantType::BF16;
}

constexpr bool is_mxfp4(QuantType q) {
    return q == QuantType::MXFP4_BLOCK32_ROW or q == QuantType::MXFP4_BLOCK32_COL;
}

// Scale dtype for smem / Phase 2 P2P scale write: uint8_t for MXFP4, float otherwise.
template <QuantType kT>
using QuantScaleT = std::conditional_t<is_mxfp4(kT), uint8_t, float>;

template <QuantType kT, int kHidden>
constexpr size_t quant_hidden_bytes_v =
        (kT == QuantType::BF16) ? (static_cast<size_t>(kHidden) * sizeof(ppu_bfloat16))
      : is_mxfp4(kT)            ? (static_cast<size_t>(kHidden) / 2)
                                : static_cast<size_t>(kHidden);

template <QuantType kT, int kHidden>
constexpr int quant_num_scales_v =
    is_mxfp4(kT) ? (kHidden / kMXFP4QuantSize)
                 : (kHidden / kNumPerChannels);

template <QuantType kT, int kHidden>
constexpr int quant_smem_last_dim_v =
        is_mxfp4(kT)                                                        ? (kHidden / kMXFP4QuantSize)
      : (kT == QuantType::FP8_PERTOKEN or kT == QuantType::INT8_PERTOKEN)   ? kNumMaxTopK
      : (kT == QuantType::FP8_BLOCK128 or kT == QuantType::INT8_BLOCK128)   ? (kHidden / kNumPerChannels)
                                                                            : 1;  // BF16 placeholder

// Dim [2] = wave_parity: alternating banks so consecutive waves avoid a barrier.
template <QuantType kT, int kHidden>
struct QuantSharedMem {
    using ScaleT = QuantScaleT<kT>;
    static constexpr int kLastDim = quant_smem_last_dim_v<kT, kHidden>;
    ScaleT data[2][kNumMaxTokensPerWave][kLastDim];
};

template <class PackedT>
struct WaveCtx {
    bool             token_active;        // is_send_warp && token_idx < num_tokens
    int              token_idx;
    const int4*      src_bf16;            // x + token_idx * hidden_bf16_int4
    PackedT*         local_out;           // staging_buffer + token_idx * kStagingPerToken
    int              wave_parity;
    int              wave_warp_token_idx;
    int              wave_warp_topk_idx;
    int              num_topk;
    int              lane_id;
};

template <class PackedT>
__forceinline__ __device__
WaveCtx<PackedT> build_wave_ctx(int wave_base, int num_sms, int num_tokens,
                                int hidden_bf16_int4,
                                int wave_warp_token_idx, int wave_warp_topk_idx,
                                int wave_parity, int num_topk, int lane_id,
                                const void* x, void* staging_buffer,
                                size_t staging_per_token) {
    WaveCtx<PackedT> c{};
    c.wave_parity         = wave_parity;
    c.wave_warp_token_idx = wave_warp_token_idx;
    c.wave_warp_topk_idx  = wave_warp_topk_idx;
    c.num_topk            = num_topk;
    c.lane_id             = lane_id;
    c.token_active        = false;
    c.token_idx           = -1;
    c.src_bf16            = nullptr;
    c.local_out           = nullptr;
    c.token_idx = wave_base + wave_warp_token_idx * num_sms;
    c.token_active = c.token_idx < num_tokens;
    if (c.token_active) {
        c.src_bf16  = static_cast<const int4*>(x) + c.token_idx * hidden_bf16_int4;
        c.local_out = reinterpret_cast<PackedT*>(
            static_cast<uint8_t*>(staging_buffer) +
            static_cast<size_t>(c.token_idx) * staging_per_token);
    }
    return c;
}

// Each specialization exposes: `PackedT`, `kPerTokenScale`, `quantize<kHidden>()`.
template <QuantType kT> struct QuantTraits {
    // Primary: only `kPerTokenScale` is defined; PackedT/quantize intentionally absent.
    static constexpr bool kPerTokenScale = false;
};

template <> struct QuantTraits<QuantType::BF16> {
    // PackedT = int4 lets c.local_out alias c.src_bf16; Phase 2 reads x directly.
    using PackedT = int4;
    static constexpr bool kPerTokenScale = false;

    template <int kHidden>
    static __forceinline__ __device__
    void quantize(const WaveCtx<PackedT>&,
                  QuantSharedMem<QuantType::BF16, kHidden>&,
                  bool,
                  float&, float*&,
                  int) {}
};

// Block-128: 1-pass amax + scale + quantize per int4-of-bf16.
template <> struct QuantTraits<QuantType::FP8_BLOCK128> {
    using PackedT = int2;                              // 8 fp8 = 8 bytes
    static constexpr bool kPerTokenScale = false;

    template <int kHidden>
    static __forceinline__ __device__
    void quantize(const WaveCtx<PackedT>& c,
                  QuantSharedMem<QuantType::FP8_BLOCK128, kHidden>& smem,
                  bool round_scale,
                  float& scale_inv, float*& local_scales,
                  int /*sync_thread_count*/) {
        constexpr int kHiddenInt4 = kHidden / kNumElemsPerRead;
        scale_inv = 1.0f;
        if (!c.token_active) { local_scales = nullptr; return; }

        local_scales = smem.data[c.wave_parity][c.wave_warp_token_idx];
        const int stride = c.num_topk * 32;
        for (int i = c.wave_warp_topk_idx * 32 + c.lane_id; i < kHiddenInt4; i += stride) {
            int4 v_int4 = __ldg(c.src_bf16 + i);
            auto v_bf16 = reinterpret_cast<const ppu_bfloat16*>(&v_int4);

            float fp32_values[kNumElemsPerRead];
            float amax = kFP8Margin;
            #pragma unroll
            for (int j = 0; j < kNumElemsPerRead; ++j) {
                fp32_values[j] = static_cast<float>(v_bf16[j]);
                amax = fmaxf(amax, fabsf(fp32_values[j]));
            }
            amax = half_warp_reduce_max(amax);

            float scale, block_scale_inv;
            calculate_fp8_scales(amax, scale, block_scale_inv, round_scale);
            if (c.lane_id == 0 || c.lane_id == 16)
                local_scales[i * kNumElemsPerRead / kNumPerChannels] = block_scale_inv;

            int2 out;
            auto fp8x2 = reinterpret_cast<__hg_fp8x2_storage_t*>(&out);
            #pragma unroll
            for (int j = 0; j < kNumElemsPerRead; j += 2) {
                float2 f = {fp32_values[j]      * scale,
                            fp32_values[j + 1] * scale};
                fp8x2[j / 2] = __hg_cvt_float2_to_fp8x2(f, __HG_SATFINITE, __HG_E4M3);
            }
            c.local_out[i] = out;
        }
    }
};

// Per-token: 2-pass with cross-warp reduce.
//    1a: per-warp partial amax → publish to smem.data[parity][slot][topk]
//    __syncthreads
//    1b: cross-warp reduce → token-level scale → quantize
template <> struct QuantTraits<QuantType::FP8_PERTOKEN> {
    using PackedT = int2;
    static constexpr bool kPerTokenScale = true;

    template <int kHidden>
    static __forceinline__ __device__
    void quantize(const WaveCtx<PackedT>& c,
                  QuantSharedMem<QuantType::FP8_PERTOKEN, kHidden>& smem,
                  bool round_scale,
                  float& scale_inv, float*& local_scales,
                  int sync_thread_count) {
        constexpr int kHiddenInt4 = kHidden / kNumElemsPerRead;
        local_scales = nullptr;
        scale_inv    = 1.0f;
        const int stride = c.num_topk * 32;

        if (c.token_active) {
            float warp_amax = kFP8Margin;
            for (int i = c.wave_warp_topk_idx * 32 + c.lane_id; i < kHiddenInt4; i += stride) {
                int4 v_int4 = __ldg(c.src_bf16 + i);
                auto v_bf16 = reinterpret_cast<const ppu_bfloat16*>(&v_int4);
                #pragma unroll
                for (int j = 0; j < kNumElemsPerRead; ++j)
                    warp_amax = fmaxf(warp_amax, fabsf(static_cast<float>(v_bf16[j])));
            }
            warp_amax = warp_reduce_max(warp_amax);
            if (c.lane_id == 0)
                smem.data[c.wave_parity][c.wave_warp_token_idx][c.wave_warp_topk_idx] = warp_amax;
        }
        asm volatile("ppu.bar.sync 1, %0;" :: "r"(sync_thread_count));

        if (c.token_active) {
            const float token_amax = reduce_topk_amax(
                smem.data[c.wave_parity][c.wave_warp_token_idx], c.num_topk, kFP8Margin);
            float scale;
            calculate_fp8_scales(token_amax, scale, scale_inv, round_scale);

            for (int i = c.wave_warp_topk_idx * 32 + c.lane_id; i < kHiddenInt4; i += stride) {
                int4 v_int4 = __ldg(c.src_bf16 + i);
                auto v_bf16 = reinterpret_cast<const ppu_bfloat16*>(&v_int4);
                int2 out;
                auto fp8x2 = reinterpret_cast<__hg_fp8x2_storage_t*>(&out);
                #pragma unroll
                for (int j = 0; j < kNumElemsPerRead; j += 2) {
                    float2 f = {static_cast<float>(v_bf16[j])     * scale,
                                static_cast<float>(v_bf16[j + 1]) * scale};
                    fp8x2[j / 2] = __hg_cvt_float2_to_fp8x2(f, __HG_SATFINITE, __HG_E4M3);
                }
                c.local_out[i] = out;
            }
        }
    }
};

// INT8 block-128: 1-pass amax + symmetric scale + quantize per int4-of-bf16.
// scale = 127 / amax, scale_inv = amax / 127. round_scale is ignored (INT8
// has no UE8M0 analog).
template <> struct QuantTraits<QuantType::INT8_BLOCK128> {
    using PackedT = int2;                              // 8 int8 = 8 bytes
    static constexpr bool kPerTokenScale = false;

    template <int kHidden>
    static __forceinline__ __device__
    void quantize(const WaveCtx<PackedT>& c,
                  QuantSharedMem<QuantType::INT8_BLOCK128, kHidden>& smem,
                  bool /*round_scale*/,
                  float& scale_inv, float*& local_scales,
                  int /*sync_thread_count*/) {
        constexpr int kHiddenInt4 = kHidden / kNumElemsPerRead;
        constexpr float kINT8Amax = 127.0f, kINT8AmaxInv = 1.0f / kINT8Amax;
        scale_inv = 1.0f;
        if (!c.token_active) { local_scales = nullptr; return; }

        local_scales = smem.data[c.wave_parity][c.wave_warp_token_idx];
        const int stride = c.num_topk * 32;
        for (int i = c.wave_warp_topk_idx * 32 + c.lane_id; i < kHiddenInt4; i += stride) {
            int4 v_int4 = __ldg(c.src_bf16 + i);
            auto v_bf16 = reinterpret_cast<const ppu_bfloat16*>(&v_int4);

            float fp32_values[kNumElemsPerRead];
            float amax = 1e-6f;
            #pragma unroll
            for (int j = 0; j < kNumElemsPerRead; ++j) {
                fp32_values[j] = static_cast<float>(v_bf16[j]);
                amax = fmaxf(amax, fabsf(fp32_values[j]));
            }
            amax = half_warp_reduce_max(amax);
            const float scale           = kINT8Amax / amax;
            const float block_scale_inv = amax * kINT8AmaxInv;
            if (c.lane_id == 0 || c.lane_id == 16)
                local_scales[i * kNumElemsPerRead / kNumPerChannels] = block_scale_inv;

            int2 out;
            auto int8_values = reinterpret_cast<int8_t*>(&out);
            #pragma unroll
            for (int j = 0; j < kNumElemsPerRead; ++j)
                int8_values[j] = type_cast<int8_t, float>(fp32_values[j] * scale);
            c.local_out[i] = out;
        }
    }
};

// INT8 per-token: 2-pass cross-warp reduce → token-level symmetric scale → quantize
template <> struct QuantTraits<QuantType::INT8_PERTOKEN> {
    using PackedT = int2;
    static constexpr bool kPerTokenScale = true;

    template <int kHidden>
    static __forceinline__ __device__
    void quantize(const WaveCtx<PackedT>& c,
                  QuantSharedMem<QuantType::INT8_PERTOKEN, kHidden>& smem,
                  bool /*round_scale*/,
                  float& scale_inv, float*& local_scales,
                  int sync_thread_count) {
        constexpr int kHiddenInt4 = kHidden / kNumElemsPerRead;
        constexpr float kINT8Amax = 127.0f, kINT8AmaxInv = 1.0f / kINT8Amax;
        local_scales = nullptr;
        scale_inv    = 1.0f;
        const int stride = c.num_topk * 32;

        if (c.token_active) {
            float warp_amax = 1e-6f;
            for (int i = c.wave_warp_topk_idx * 32 + c.lane_id; i < kHiddenInt4; i += stride) {
                int4 v_int4 = __ldg(c.src_bf16 + i);
                auto v_bf16 = reinterpret_cast<const ppu_bfloat16*>(&v_int4);
                #pragma unroll
                for (int j = 0; j < kNumElemsPerRead; ++j)
                    warp_amax = fmaxf(warp_amax, fabsf(static_cast<float>(v_bf16[j])));
            }
            warp_amax = warp_reduce_max(warp_amax);
            if (c.lane_id == 0)
                smem.data[c.wave_parity][c.wave_warp_token_idx][c.wave_warp_topk_idx] = warp_amax;
        }
        // Named barrier 1: send warps only (atomic warps skip the wave-loop).
        asm volatile("ppu.bar.sync 1, %0;" :: "r"(sync_thread_count));

        if (c.token_active) {
            const float token_amax = reduce_topk_amax(
                smem.data[c.wave_parity][c.wave_warp_token_idx], c.num_topk, 1e-6f);
            const float scale = kINT8Amax / token_amax;
            scale_inv = token_amax * kINT8AmaxInv;

            for (int i = c.wave_warp_topk_idx * 32 + c.lane_id; i < kHiddenInt4; i += stride) {
                int4 v_int4 = __ldg(c.src_bf16 + i);
                auto v_bf16 = reinterpret_cast<const ppu_bfloat16*>(&v_int4);
                int2 out;
                auto int8_values = reinterpret_cast<int8_t*>(&out);
                #pragma unroll
                for (int j = 0; j < kNumElemsPerRead; ++j)
                    int8_values[j] = type_cast<int8_t, float>(static_cast<float>(v_bf16[j]) * scale);
                c.local_out[i] = out;
            }
        }
    }
};

// MXFP4 block-32: 1-pass amax (bf16-domain) + scale + cast-to-fp4 per int4-of-bf16.
// Each int4 input = 8 bf16 elements; one warp iteration covers 32 int4s = 256 bf16
// = 8 scale groups (32 elements each). Within each scale group, 4 lanes hold
// the same amax post-shfl_xor, so only 1 of every 4 lanes (lane_id & 3 == 0)
// writes its scale to smem.
template <int kHidden>
__forceinline__ __device__
void mxfp4_quantize_phase1(const WaveCtx<int>& c, uint8_t* smem_base,
                            bool round_scale, uint8_t*& local_scales) {
#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ >= 150) && defined(HGGC_VERSION) && HGGC_VERSION >= 12080
    constexpr int kHiddenInt4 = kHidden / kNumElemsPerRead;
    if (!c.token_active) { local_scales = nullptr; return; }
    local_scales = smem_base;

    const int stride = c.num_topk * 32;
    for (int i = c.wave_warp_topk_idx * 32 + c.lane_id; i < kHiddenInt4; i += stride) {
        int4 v_int4 = __ldg(c.src_bf16 + i);

        // bf16-domain amax via __hmax2 / __habs2 (4 pairwise ops on 8 elems).
        __ppu_bfloat162 local_v2[kNumElemsPerRead / 2];
#if defined(DEEPEP_USE_SDK_2V3)
        __ppu_bfloat162 amax2 = __hg_float2bfloat162_rn(0.0f);
#else
        __ppu_bfloat162 amax2 = __float2bfloat162_rn(0.0f);
#endif
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead / 2; ++j) {
            local_v2[j] = reinterpret_cast<const __ppu_bfloat162*>(&v_int4)[j];
            amax2 = __hmax2(amax2, __habs2(local_v2[j]));
        }
        __ppu_bfloat16 amax = __hmax(amax2.x, amax2.y);

        // 4-lane reduce: each scale group spans 4 contiguous lanes (32 elems).
        amax = __hmax(amax, __shfl_xor_sync(0xffffffff, amax, 2, 4));
        amax = __hmax(amax, __shfl_xor_sync(0xffffffff, amax, 1, 4));

        __ppu_bfloat16 scale;
        uint8_t scale_inv;
        calculate_mxfp4_scales_bf16(amax, scale, scale_inv, round_scale);

        // 1 lane per group writes scale_inv; (i & ~31) == i - lane_id.
        if ((c.lane_id & 3) == 0) {
            const int scale_idx = (i - c.lane_id) / 4 + (c.lane_id >> 2);
            local_scales[scale_idx] = scale_inv;
        }

        // Cast 8 bf16 -> 8 fp4 packed into one int.
        int int_value;
        auto fp4x2_values = reinterpret_cast<__hg_fp8_storage_t*>(&int_value);
#if defined(DEEPEP_USE_SDK_2V3)
        __ppu_bfloat162 scale2 = __hg_halves2bfloat162(scale, scale);
#else
        __ppu_bfloat162 scale2 = __halves2bfloat162(scale, scale);
#endif
        #pragma unroll
        for (int j = 0; j < kNumElemsPerRead / 2; ++j) {
            __ppu_bfloat162 bf16x2 = __hmul2(local_v2[j], scale2);
#if defined(DEEPEP_USE_SDK_2V3)
            fp4x2_values[j] = cvt_float2_to_fp4x2(__hg_bfloat1622float2(bf16x2));
#else
            fp4x2_values[j] = cvt_float2_to_fp4x2(__bfloat1622float2(bf16x2));
#endif
        }
        c.local_out[i] = int_value;
    }
#else
    local_scales = nullptr;
#endif
}

// Shared Phase-1 impl for MXFP4 row/col; row vs col only affects Phase-2 scale write.
template <QuantType kT>
struct QuantTraitsMXFP4Base {
    static_assert(is_mxfp4(kT), "QuantTraitsMXFP4Base only valid for MXFP4");
    using PackedT = int;             // 8 fp4 = 4 bytes
    static constexpr bool kPerTokenScale = false;

    template <int kHidden>
    static __forceinline__ __device__
    void quantize(const WaveCtx<PackedT>& c,
                  QuantSharedMem<kT, kHidden>& smem,
                  bool round_scale,
                  uint8_t& /*scale_inv_unused*/, uint8_t*& local_scales,
                  int /*sync_thread_count*/) {
        mxfp4_quantize_phase1<kHidden>(c,
            smem.data[c.wave_parity][c.wave_warp_token_idx],
            round_scale, local_scales);
    }
};

template <> struct QuantTraits<QuantType::MXFP4_BLOCK32_ROW>
    : QuantTraitsMXFP4Base<QuantType::MXFP4_BLOCK32_ROW> {};
template <> struct QuantTraits<QuantType::MXFP4_BLOCK32_COL>
    : QuantTraitsMXFP4Base<QuantType::MXFP4_BLOCK32_COL> {};

template <typename Backend, QuantType kT, int kHidden>
__forceinline__ __device__
void phase2_p2p_send(const WaveCtx<typename QuantTraits<kT>::PackedT>& c,
                     QuantScaleT<kT> scale_inv,
                     const QuantScaleT<kT>* local_scales,
                     const int64_t* topk_idx, int* begin_cache_per_expert,
                     int* atomic_counter_per_expert,
                     int rank, int num_local_experts, int num_total_tokens,
                     void* packed_recv_x,
                     float* rdma_packed_recv_x_scales,
                     int64_t* packed_recv_src_info,
                     typename Backend::Handle comm_handle) {
    using QT = QuantTraits<kT>;
    constexpr bool   kIsBF16          = (kT == QuantType::BF16);
    constexpr bool   kPerTokenScale   = QT::kPerTokenScale;
    constexpr bool   kIsMXFP4         = is_mxfp4(kT);
    constexpr bool   kIsMXFP4RowMajor = (kT == QuantType::MXFP4_BLOCK32_ROW);
    constexpr int    kNumScales       = quant_num_scales_v<kT, kHidden>;
    constexpr size_t kHiddenBytes     = quant_hidden_bytes_v<kT, kHidden>;
    constexpr size_t kHiddenInt4      = kHiddenBytes / sizeof(int4);

    if (!c.token_active) return;

    const int topk_slot = c.wave_warp_topk_idx;
    auto dst_expert_idx = static_cast<int>(__ldg(topk_idx + c.token_idx * c.num_topk + topk_slot));
    if (dst_expert_idx < 0) return;

    // Pre-wait work: hoisted above the `begin` load to overlap remote-atomic-add latency.
    const auto dst_rank             = dst_expert_idx / num_local_experts;
    const auto dst_expert_local_idx = dst_expert_idx % num_local_experts;

    int slot_idx = c.lane_id == 0 ? atomicAdd(atomic_counter_per_expert + dst_expert_idx, 1) : 0;
    slot_idx = __shfl_sync(0xffffffff, slot_idx, 0);

    auto local_out_int4 = reinterpret_cast<int4*>(c.local_out);

    // One translation per peer covers every symmetric-heap address below: the local
    // and remote heaps are laid out identically, so a single base delta suffices.
    const auto local_heap_base = Backend::heap_base(comm_handle);
    const auto peer_heap_base  = Backend::p2p_ptr(comm_handle, local_heap_base, rank, dst_rank);
    EP_DEVICE_ASSERT(peer_heap_base != 0);
    const auto peer_offset = static_cast<int64_t>(peer_heap_base - local_heap_base);
    // Spin until the atomic warp publishes `begin` (stored as begin+1, 0 = not ready).
    int raw;
    while ((raw = ld_relaxed_cta(begin_cache_per_expert + dst_expert_idx)) == 0);
    const int begin       = raw - 1;
    const auto packed_idx = begin + slot_idx;

    if constexpr (kIsBF16) {
    } else if constexpr (kPerTokenScale) {
        // Per-token: 1 scale per token, P2P-written directly to final layout (no recv-side transpose).
        if (c.lane_id == 0) {
            const auto scale_ptr     = reinterpret_cast<uint64_t>(rdma_packed_recv_x_scales) +
                (dst_expert_local_idx * num_total_tokens + packed_idx) * sizeof(float);
            const auto scale_p2p_ptr = reinterpret_cast<float*>(scale_ptr + peer_offset);
            EP_DEVICE_ASSERT(scale_p2p_ptr != nullptr);
            __stbl(scale_p2p_ptr, scale_inv);
        }
    } else if constexpr (kIsMXFP4) {
        // MXFP4: contiguous int4 write to row-major intermediate; col-major reshape at recv.
        EP_STATIC_ASSERT(kNumScales % static_cast<int>(sizeof(int4)) == 0,
                         "MXFP4 num_scales must be multiple of 16");
        constexpr int kNumScalesInt4 = kNumScales / static_cast<int>(sizeof(int4));

        const auto scales_ptr = reinterpret_cast<uint64_t>(rdma_packed_recv_x_scales) +
            (dst_expert_local_idx * num_total_tokens + packed_idx) * static_cast<size_t>(kNumScales);
        const auto scales_p2p_ptr = reinterpret_cast<int4*>(scales_ptr + peer_offset);
        EP_DEVICE_ASSERT(scales_p2p_ptr != nullptr);

        const auto local_scales_i4 = reinterpret_cast<const int4*>(local_scales);
        #pragma unroll
        for (int s = c.lane_id; s < kNumScalesInt4; s += 32) {
            int4 v = local_scales_i4[s];
            __stbl(scales_p2p_ptr + s, v);
        }
    } else {
        // Block-128 FP8/INT8: P2P write scales to row-major intermediate (int4 = 4 floats).
        const auto scales_ptr     = reinterpret_cast<uint64_t>(rdma_packed_recv_x_scales) +
            (dst_expert_local_idx * num_total_tokens + packed_idx) * kNumScales * sizeof(float);
        const auto scales_p2p_ptr = reinterpret_cast<float*>(scales_ptr + peer_offset);
        EP_DEVICE_ASSERT(scales_p2p_ptr != nullptr);

        constexpr int kNumScalesInt4 = kNumScales / 4;
        const auto local_scales_i4 = reinterpret_cast<const int4*>(local_scales);
        const auto dst_scales_i4   = reinterpret_cast<int4*>(scales_p2p_ptr);
        #pragma unroll
        for (int s = c.lane_id; s < kNumScalesInt4; s += 32) {
            int4 v = local_scales_i4[s];
            __stbl(dst_scales_i4 + s, v);
        }
    }

    // Hidden payload P2P: cross-rank uses RemoteBulkCopy; local rank uses UNROLLED_WARP_COPY.
    {
        const auto dst_p2p_ptr = reinterpret_cast<uint64_t>(packed_recv_x) +
                       (dst_expert_local_idx * num_total_tokens + packed_idx) * kHiddenBytes + peer_offset;
        const auto dst_int4 = reinterpret_cast<int4*>(dst_p2p_ptr);
        if (dst_rank != rank) {
            if constexpr (kHidden % 2048 == 0)
                RemoteBulkCopy<int4, 2>(local_out_int4, reinterpret_cast<int4*>(dst_p2p_ptr),  static_cast<int>(kHiddenInt4), c.lane_id);
            else
                warp_copy_bulk(c.lane_id, static_cast<int>(kHiddenInt4), reinterpret_cast<int4*>(dst_p2p_ptr), local_out_int4, true);
        } else {
            UNROLLED_WARP_COPY(8, c.lane_id, kHiddenInt4, dst_int4, local_out_int4,
                               ld_nc_global, st_na_global);
        }
    }

    if (c.lane_id == 0) {
        const auto src_info_ptr     = reinterpret_cast<uint64_t>(packed_recv_src_info) +
            (dst_expert_local_idx * num_total_tokens + packed_idx) * sizeof(int64_t);
        const auto src_info_p2p_ptr = src_info_ptr + peer_offset;
        EP_DEVICE_ASSERT(src_info_p2p_ptr != 0);
        const int64_t encoded = (static_cast<int64_t>(rank) << 32) | static_cast<uint32_t>(c.token_idx);
        __stbl(reinterpret_cast<int64_t*>(src_info_p2p_ptr), encoded);
    }
}

__device__ __forceinline__ void write_dispatch_direct_send_token_count(
        clock64_t* dump, int sm_id, int num_sms, int thread_id, int num_warps,
        int num_tokens, int num_topk, const int64_t* topk_idx,
        int* shared_block_send_tokens) {
    if (thread_id == 0)
        *shared_block_send_tokens = 0;
    __syncthreads();
    const int warp_id = thread_id / WARP_SIZE;
    const int lane_id = get_lane_id();
    int send_tokens = 0;
    // Match the sender's token assignment: token_idx % num_sms == sm_id.
    for (int64_t token_idx = sm_id + static_cast<int64_t>(warp_id) * num_sms;
         token_idx < num_tokens; token_idx += static_cast<int64_t>(num_sms) * num_warps) {
        for (int i = lane_id; i < num_topk; i += WARP_SIZE)
            send_tokens += __ldg(topk_idx + token_idx * num_topk + i) >= 0;
    }
    if (send_tokens)
        atomicAdd_block(shared_block_send_tokens, send_tokens);
    __syncthreads();
    if (thread_id == 0)
        WRITE_PROFILER_TOKEN_COUNT(dump, sm_id, DISPATCH_SEND_TOKENS, (int64_t)*shared_block_send_tokens);
}

__device__ __forceinline__ void write_dispatch_direct_recv_token_count(
        clock64_t* dump, int sm_id, int num_warp_groups, int num_experts,
        int num_local_experts, int num_ranks, const int64_t* packed_recv_layout_range) {
    int64_t recv_tokens = 0;
    const int num_tasks = min(num_warp_groups, num_experts - sm_id * num_warp_groups);
    for (int g = 0; g < num_tasks; ++g) {
        const int expert_idx = sm_id * num_warp_groups + g;
        const int src_rank = expert_idx / num_local_experts;
        const int local_expert_idx = expert_idx % num_local_experts;
        int num_recv_tokens, recv_token_begin_idx;
        unpack2(ld_nc_global(packed_recv_layout_range + local_expert_idx * num_ranks + src_rank),
                num_recv_tokens, recv_token_begin_idx);
        recv_tokens += num_recv_tokens;
    }
    WRITE_PROFILER_TOKEN_COUNT(dump, sm_id, DISPATCH_RECV_TOKENS, recv_tokens);
}

template <typename Backend, QuantType kQuantType, int kHidden, bool kEnableProfiler = false>
__global__ __launch_bounds__(1024, 1) void
dispatch_direct(void* packed_recv_x, void* packed_recv_x_scales,
                int64_t* packed_recv_src_info, int64_t* packed_recv_layout_range,
                int* packed_recv_count,
                int* cumulative_local_expert_recv_stats,
                int64_t* dispatch_wait_recv_cost_stats,
                int64_t* rdma_recv_count, int* rdma_recv_begin,
                int* rdma_packed_recv_count, float* rdma_packed_recv_x_scales,
                void* staging_buffer,
                const void* x, const int64_t* topk_idx,
                int* atomic_counter_per_expert, int* atomic_finish_counter_per_expert,
                int* begin_cache_per_expert,
                int64_t* next_clean, int num_next_clean_count,
                int num_tokens, int num_max_dispatch_tokens_per_rank,
                int num_topk, int num_experts, int rank, int num_ranks,
                int num_warp_groups, bool round_scale, bool all_warps_send,
                int phases, uintptr_t* profiler_info,
                typename Backend::Handle comm_handle) {
    constexpr bool kIsBF16         = (kQuantType == QuantType::BF16);
    constexpr bool kPerTokenScale  = QuantTraits<kQuantType>::kPerTokenScale;
    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto thread_id = static_cast<int>(threadIdx.x);
    const auto warp_id = thread_id / 32, lane_id = get_lane_id();
    const auto num_sms = static_cast<int>(gridDim.x);
    const auto num_warps = static_cast<int>(blockDim.x) / 32;
    const auto num_local_experts = num_experts / num_ranks;

    // Warp roles share `warp_id`: atomic (first num_warp_groups) reserves/publishes
    // per expert; send (after atomic) groups by num_topk for two-phase wave;
    // recv re-partitions all warps into recv_warps_per_expert groups per expert.
    const int recv_warps_per_expert = num_warps / num_warp_groups;
    const bool is_atomic_warp = warp_id < num_warp_groups;
    const int  atomic_warp_slot = warp_id;
    const int  atomic_responsible_expert_idx = is_atomic_warp
        ? (sm_id * num_warp_groups + atomic_warp_slot) : -1;
    const int  recv_expert_slot = warp_id / recv_warps_per_expert;
    const int  recv_sub_warp_id = warp_id % recv_warps_per_expert;
    const int  recv_responsible_expert_idx = recv_expert_slot < num_warp_groups
        ? (sm_id * num_warp_groups + recv_expert_slot) : -1;

    constexpr bool kIsMXFP4         = is_mxfp4(kQuantType);
    constexpr bool kIsMXFP4RowMajor = (kQuantType == QuantType::MXFP4_BLOCK32_ROW);
    // Scale count per token; only used by Block-128 and MXFP4 paths.
    const int num_scales = quant_num_scales_v<kQuantType, kHidden>;
    const int num_total_tokens = num_ranks * num_max_dispatch_tokens_per_rank;

    constexpr size_t kHiddenBytes = quant_hidden_bytes_v<kQuantType, kHidden>;
    constexpr size_t kHiddenInt4  = kHiddenBytes / sizeof(int4);

    // FP8/INT8 staging stride is payload-only; scales live in quant_smem.
    constexpr size_t kStagingPerToken = kIsBF16 ? kHiddenBytes : static_cast<size_t>(kHidden);

    // Two-phase wave: num_topk warps cooperate on one token across Phase 1/2.
    // all_warps_send=true: atomic warps also join send wave (effective=0).
    // num_topk > 0 is enforced on host (`tokens_per_wave = send_slack / num_topk`).
    const int effective_num_atomic_warps = all_warps_send ? 0 : num_warp_groups;
    const int num_send_warps_budget = num_warps - effective_num_atomic_warps;
    const int tokens_per_wave       = num_send_warps_budget / num_topk;
    const int num_send_warps        = tokens_per_wave * num_topk;
    const bool is_send_warp = warp_id >= effective_num_atomic_warps &&
                              warp_id <  effective_num_atomic_warps + num_send_warps;
    const int  send_warp_id        = warp_id - effective_num_atomic_warps;
    const int  wave_warp_token_idx = send_warp_id / num_topk;
    const int  wave_warp_topk_idx  = send_warp_id % num_topk;

    __shared__ int shared_num_tokens_sent_per_expert[kNumMaxWarpGroups];
    [[maybe_unused]] __shared__ int shared_block_send_tokens;

    // Phase-1 scale buffer; BF16 path uses a size-1 placeholder (never read).
    __shared__ __align__(16) QuantSharedMem<kQuantType, kHidden> quant_smem;
    EP_STATIC_ASSERT((kHidden / kNumPerChannels) % 4 == 0, "num_scales must be multiple of 4 for vectorized store");

    // Profiler locals at function scope so INSPECT macros can name them; the
    // `if constexpr (kEnableProfiler)` inside INSPECT discards writes when off.
    [[maybe_unused]] clock64_t *dump = kEnableProfiler ? reinterpret_cast<clock64_t *>(profiler_info[0]) : nullptr;
    [[maybe_unused]] clock64_t start_time = 0ll;
    [[maybe_unused]] auto work_threads = num_warps * 32;
    if constexpr (kEnableProfiler) {
        if ((sm_id == num_sms - 1) and (num_experts % num_warp_groups != 0)) {
            work_threads = (num_experts % num_warp_groups) * (num_warps / num_warp_groups) * 32;
        }
        EP_DEVICE_ASSERT(num_warp_groups < kNumMaxGroupsWithProfiler);
    }

    int num_tokens_sent = 0, begin;
    INSPECT(DISPATCH_DIRECT_ENTER, false);

    if ((phases & LOW_LATENCY_SEND_PHASE) == 0)
        goto LOW_LATENCY_DISPATCH_RECV;

    if (sm_id == 0) {
        #pragma unroll 8
        for (int i = thread_id; i < num_next_clean_count; i += num_warps * 32)
            next_clean[i] = 0;
    }

    {
        const auto expert_begin_idx = sm_id * num_warp_groups;
        const auto expert_end_idx   = min(expert_begin_idx + num_warp_groups, num_experts);

        for (int e = thread_id; e < expert_end_idx - expert_begin_idx; e += num_warps * 32) {
            shared_num_tokens_sent_per_expert[e] = 0;
        }
        __syncthreads();

        for (int i = thread_id; i < num_tokens * num_topk; i += num_warps * 32) {
            auto idx = static_cast<int>(__ldg(topk_idx + i));
            if (idx >= expert_begin_idx && idx < expert_end_idx)
                atomicAdd(shared_num_tokens_sent_per_expert + (idx - expert_begin_idx), 1);
        }
        __syncthreads();
    }

    INSPECT(DISPATCH_DIRECT_COUNT_TOKEN, false);
    if (is_atomic_warp and atomic_responsible_expert_idx < num_experts and lane_id == 0) {
        const auto dst_rank             = atomic_responsible_expert_idx / num_local_experts;
        const auto dst_expert_local_idx = atomic_responsible_expert_idx % num_local_experts;
        num_tokens_sent = shared_num_tokens_sent_per_expert[atomic_warp_slot];

        if (num_tokens_sent > 0) {
            const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_packed_recv_count + dst_expert_local_idx);
            const auto dst_p2p_ptr = Backend::p2p_ptr(comm_handle, dst_ptr, rank, dst_rank);
            EP_DEVICE_ASSERT(dst_p2p_ptr != 0);
            begin = atomic_fetch_add_sys_global(reinterpret_cast<int*>(dst_p2p_ptr), num_tokens_sent);
        }

        // Publish begin locally (for other SMs) and remotely (for receiver metadata).
        st_release_cta(begin_cache_per_expert + atomic_responsible_expert_idx, begin + 1);
        const auto begin_ptr = reinterpret_cast<uint64_t>(rdma_recv_begin + dst_expert_local_idx * num_ranks + rank);
        const auto begin_p2p_ptr = Backend::p2p_ptr(comm_handle, begin_ptr, rank, dst_rank);
        EP_DEVICE_ASSERT(begin_p2p_ptr != 0);
        __stbl(reinterpret_cast<int*>(begin_p2p_ptr), begin);
    }
    INSPECT(DISPATCH_DIRECT_RMT_RESERV, false);

    if (is_send_warp) {
        using QT       = QuantTraits<kQuantType>;
        using PackedT  = typename QT::PackedT;
        constexpr int kHiddenBf16Int4 = kHidden / kNumElemsPerRead;
        EP_STATIC_ASSERT(kHidden % (32 * kNumElemsPerRead) == 0, "Invalid hidden for direct dispatch");
        EP_STATIC_ASSERT(kNumElemsPerRead * 32 / kNumPerChannels == 2, "Invalid vectorization");

        void* wave_staging = kIsBF16 ? const_cast<void*>(x) : staging_buffer;
        const int send_sync_count = num_send_warps * 32;
        for (int wave_base = sm_id, wave_parity = 0;
             wave_base < num_tokens;
             wave_base += num_sms * tokens_per_wave, wave_parity ^= 1) {
            EP_DEVICE_ASSERT(num_topk <= kNumMaxTopK);
            EP_DEVICE_ASSERT(tokens_per_wave <= kNumMaxTokensPerWave);

            auto c = build_wave_ctx<PackedT>(
                wave_base, num_sms, num_tokens, kHiddenBf16Int4,
                wave_warp_token_idx, wave_warp_topk_idx, wave_parity,
                num_topk, lane_id, x, wave_staging, kStagingPerToken);

            using ScaleT = QuantScaleT<kQuantType>;
            ScaleT  scale_inv    = ScaleT{};
            ScaleT* local_scales = nullptr;
            QT::template quantize<kHidden>(c, quant_smem, round_scale, scale_inv, local_scales, send_sync_count);
            asm volatile("ppu.bar.sync 1, %0;" :: "r"(send_sync_count));

            phase2_p2p_send<Backend, kQuantType, kHidden>(
                c, scale_inv, local_scales,
                topk_idx, begin_cache_per_expert, atomic_counter_per_expert,
                rank, num_local_experts, num_total_tokens,
                packed_recv_x, rdma_packed_recv_x_scales, packed_recv_src_info,
                comm_handle);
            // NOTE: no trailing barrier — wave_parity ping-pong puts
            // next iter's Phase 1 writes on a disjoint bank.
        }
    }
    INSPECT(DISPATCH_DIRECT_SEND_DATA, false);
    __syncthreads();
    if (thread_id == 0)  __ppu_threadfence_system_uncache();
    cg::this_grid().sync();
    INSPECT(DISPATCH_DIRECT_SEND_SYNC, false);

    // Notify receiver: all tokens destined for this expert from our rank are ready.
    if (is_atomic_warp and atomic_responsible_expert_idx < num_experts and lane_id == 0) {
        const auto dst_rank             = atomic_responsible_expert_idx / num_local_experts;
        const auto dst_expert_local_idx = atomic_responsible_expert_idx % num_local_experts;

        const auto dst_ptr = reinterpret_cast<uint64_t>(rdma_recv_count + dst_expert_local_idx * num_ranks + rank);
        const auto dst_p2p_ptr = Backend::p2p_ptr(comm_handle, dst_ptr, rank, dst_rank);
        EP_DEVICE_ASSERT(dst_p2p_ptr != 0);
        __stbl(reinterpret_cast<int64_t*>(dst_p2p_ptr), static_cast<int64_t>(-num_tokens_sent - 1));
        atomic_counter_per_expert[atomic_responsible_expert_idx] = 0;
        begin_cache_per_expert[atomic_responsible_expert_idx] = 0;
    }
    INSPECT(DISPATCH_DIRECT_SEND_NOTICE, false);

LOW_LATENCY_DISPATCH_RECV:
    if ((phases & LOW_LATENCY_RECV_PHASE) == 0)
        goto LOW_LATENCY_DISPATCH_DIRECT_FINALIZE;

    if (recv_responsible_expert_idx >= 0 and recv_responsible_expert_idx < num_experts) {
        const auto src_rank        = recv_responsible_expert_idx / num_local_experts;
        const auto local_expert_idx = recv_responsible_expert_idx % num_local_experts;
        const auto recv_range = packed_recv_layout_range + local_expert_idx * num_ranks;
        __shared__ int shared_num_recv_tokens[kNumMaxWarpGroups], shared_recv_token_begin_idx[kNumMaxWarpGroups];

        int num_recv_tokens = 0, recv_token_begin_idx = 0;
        if (recv_sub_warp_id == 0 and lane_id == 0) {
            auto start_time = clock64();
            uint64_t wait_recv_cost = 0;
            int64_t recv_signal = 0;
            while ((recv_signal = __ldbl(rdma_recv_count + local_expert_idx * num_ranks + src_rank)) == 0 &&
                   (wait_recv_cost = clock64() - start_time) <= NUM_TIMEOUT_CYCLES);
            EP_DEVICE_ASSERT(wait_recv_cost <= NUM_TIMEOUT_CYCLES);

            num_recv_tokens = static_cast<int>(-recv_signal - 1);
            recv_token_begin_idx = __ldbl(rdma_recv_begin + local_expert_idx * num_ranks + src_rank);
            recv_range[src_rank] = pack2<int, int64_t>(num_recv_tokens, recv_token_begin_idx);
            if constexpr (!kIsBF16) {
                shared_num_recv_tokens[recv_expert_slot]      = num_recv_tokens;
                shared_recv_token_begin_idx[recv_expert_slot] = recv_token_begin_idx;
            }

            if (cumulative_local_expert_recv_stats != nullptr)
                atomicAdd(cumulative_local_expert_recv_stats + local_expert_idx, num_recv_tokens);
            if (dispatch_wait_recv_cost_stats != nullptr)
                atomicAdd(reinterpret_cast<unsigned long long*>(dispatch_wait_recv_cost_stats + src_rank), wait_recv_cost);
        }
        if constexpr (!kIsBF16) {
            asm volatile("ppu.bar.sync %0, %1;" :: "r"(recv_expert_slot), "r"(recv_warps_per_expert * 32));
            num_recv_tokens      = shared_num_recv_tokens[recv_expert_slot];
            recv_token_begin_idx = shared_recv_token_begin_idx[recv_expert_slot];
        }

        int finished = 0;
        if (recv_sub_warp_id == 0 and lane_id == 0) {
            finished = atomicAdd(atomic_finish_counter_per_expert + local_expert_idx, 1) + 1;
        }

        if constexpr (!kIsBF16) {
            if constexpr (kPerTokenScale) {
            } else if constexpr (kIsMXFP4) {
                // MXFP4 row-major: zero-copy view (no recv work).
                // MXFP4 col-major: reshape intermediate row-major -> col-major output.
                if constexpr (!kIsMXFP4RowMajor) {
                    // Transpose row-major scales to col-major, packing 2 uint8 scales per uint16 load.
                    EP_DEVICE_ASSERT(num_scales % 2 == 0);
                    const int num_packs = num_scales / 2;
                    const auto base_off_u16 = static_cast<size_t>(local_expert_idx) * num_packs * num_total_tokens;
                    auto* out_packs = reinterpret_cast<uint16_t*>(packed_recv_x_scales) + base_off_u16;
                    const auto src_base = reinterpret_cast<const uint16_t*>(rdma_packed_recv_x_scales) + base_off_u16;
                    for (int i = recv_sub_warp_id; i < num_recv_tokens; i += recv_warps_per_expert) {
                        const auto packed_idx = recv_token_begin_idx + i;
                        const auto src_packs  = src_base + static_cast<size_t>(packed_idx) * num_packs;
                        for (int j = lane_id; j < num_packs; j += 32) {
                            out_packs[packed_idx + static_cast<size_t>(j) * num_total_tokens] =
                                __ldbl(src_packs + j);
                        }
                    }
                }
            } else {
                // Block-128 scale transpose: row-major intermediate -> col-major output.
                // round_scale=true: float -> uint8_t (UE8M0, 4x smaller per scale).
                // round_scale=false: float -> float (E4M3, keep original precision).
                EP_DEVICE_ASSERT(num_scales <= 64);
                const auto base_off = local_expert_idx * num_scales * num_total_tokens;
                if (round_scale) {
                    auto out_scales = static_cast<uint8_t*>(packed_recv_x_scales) + base_off;
                    for (int i = recv_sub_warp_id; i < num_recv_tokens; i += recv_warps_per_expert) {
                        const auto packed_idx = recv_token_begin_idx + i;
                        const auto src_scales = rdma_packed_recv_x_scales +
                            (local_expert_idx * num_total_tokens + packed_idx) * num_scales;
                        float scale0, scale1;
                        if (lane_id < num_scales)
                            scale0 = __ldbl(src_scales + lane_id);
                        if (lane_id + 32 < num_scales)
                            scale1 = __ldbl(src_scales + lane_id + 32);
                        if (lane_id < num_scales)
                            out_scales[packed_idx + lane_id * num_total_tokens] =
                                extract_required_scale_format<true>(scale0);
                        if (lane_id + 32 < num_scales)
                            out_scales[packed_idx + (lane_id + 32) * num_total_tokens] =
                                extract_required_scale_format<true>(scale1);
                    }
                } else {
                    auto out_scales = static_cast<float*>(packed_recv_x_scales) + base_off;
                    for (int i = recv_sub_warp_id; i < num_recv_tokens; i += recv_warps_per_expert) {
                        const auto packed_idx = recv_token_begin_idx + i;
                        const auto src_scales = rdma_packed_recv_x_scales +
                            (local_expert_idx * num_total_tokens + packed_idx) * num_scales;
                        float scale0, scale1;
                        if (lane_id < num_scales)
                            scale0 = __ldbl(src_scales + lane_id);
                        if (lane_id + 32 < num_scales)
                            scale1 = __ldbl(src_scales + lane_id + 32);
                        if (lane_id < num_scales)
                            out_scales[packed_idx + lane_id * num_total_tokens] = scale0;
                        if (lane_id + 32 < num_scales)
                            out_scales[packed_idx + (lane_id + 32) * num_total_tokens] = scale1;
                    }
                }
            }
        }
        if (recv_sub_warp_id == 0 and lane_id == 0) {
            if (finished == num_ranks) {
                packed_recv_count[local_expert_idx] = rdma_packed_recv_count[local_expert_idx];
                atomic_finish_counter_per_expert[local_expert_idx] = 0;
            }
        }
    }

    INSPECT(DISPATCH_DIRECT_RECV, false);

LOW_LATENCY_DISPATCH_DIRECT_FINALIZE:
    if constexpr (kEnableProfiler) {
        if (phases & LOW_LATENCY_SEND_PHASE) {
            if (dump)
                write_dispatch_direct_send_token_count(dump, sm_id, num_sms, thread_id, num_warps,
                    num_tokens, num_topk, topk_idx, &shared_block_send_tokens);
        }
        if (phases & LOW_LATENCY_RECV_PHASE) {
            if (dump and thread_id == 0)
                write_dispatch_direct_recv_token_count(dump, sm_id, num_warp_groups, num_experts,
                    num_local_experts, num_ranks, packed_recv_layout_range);
            start_time = 0ll;
            INSPECT(DISPATCH_DIRECT_EXIT, false);
        }
    }
}

void dispatch_direct(void* packed_recv_x, void* packed_recv_x_scales,
                     int64_t* packed_recv_src_info, int64_t* packed_recv_layout_range,
                     int* packed_recv_count,
                     int* cumulative_local_expert_recv_stats,
                     int64_t* dispatch_wait_recv_cost_stats,
                     int64_t* rdma_recv_count, int* rdma_recv_begin,
                     int* rdma_packed_recv_count, float* rdma_packed_recv_x_scales,
                     void* staging_buffer,
                     const void* x, const int64_t* topk_idx,
                     int64_t* next_clean, int num_next_clean_count,
                     int num_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
                     int num_topk, int num_experts, int rank, int num_ranks,
                     bool use_fp8, bool round_scale, bool use_ue8m0, bool use_int8, bool use_mxfp4, bool mxfp4_scale_row_major, int quant_size,
                     void* workspace, int num_device_sms, hggcStream_t stream,
                     int phases, uintptr_t* profiler_info) {
    auto& env = getKernelEnvCache();
    if (!env.disable_hgtx) {
        std::string profiler_name = "[deepep]t:" + std::to_string(num_tokens) + " k:" + std::to_string(num_topk) + \
        " e:" + std::to_string(num_experts) + " h:" + std::to_string(hidden) + " r:" + std::to_string(rank) + \
        " w:" + std::to_string(num_ranks) + " q:" + std::to_string(quant_size) + " p:" + std::to_string(phases);
        hgtxRangePushA(profiler_name.c_str());
    }

    // Half warps: double effective SMs when warp groups exceed barrier limit (16).
    int maxWarps = kNumMaxWarps;
    int eff_sms = num_device_sms;
    if (ceil_div(num_experts, num_device_sms) > 16) {
        maxWarps /= 2;
        eff_sms *= 2;
    }

    const int num_warp_groups = ceil_div(num_experts, eff_sms);
    EP_HOST_ASSERT(num_warp_groups > 0 and num_warp_groups <= 16);

    // Auto-enable all_warps_send when send budget < num_topk.
    const bool all_warps_send = getKernelEnvCache().all_warps_send
                                or (maxWarps - num_warp_groups) < num_topk;
    const int send_slack = all_warps_send ? maxWarps : (maxWarps - num_warp_groups);
    EP_HOST_ASSERT(send_slack >= num_topk);

    const int tokens_per_wave = send_slack / num_topk;
    const int num_send_warps  = tokens_per_wave * num_topk;
    const int num_warps = all_warps_send ? num_send_warps : (num_warp_groups + num_send_warps);

    const int num_warps_per_group = num_warps / num_warp_groups;
    EP_HOST_ASSERT(num_warps_per_group >= 1);

    const auto num_sms = ceil_div(num_experts, num_warp_groups);

    // 3 * num_experts ints: [counter | finish_counter (reserved) | begin_cache (begin+1)].
    auto atomic_counter_per_expert        = static_cast<int*>(workspace);
    auto atomic_finish_counter_per_expert = atomic_counter_per_expert + num_experts;
    auto begin_cache_per_expert           = atomic_finish_counter_per_expert + num_experts;
    EP_HOST_ASSERT(num_experts * sizeof(int) * 3 <= NUM_WORKSPACE_BYTES);
    EP_HOST_ASSERT(quant_size == 32 or quant_size == 128 or quant_size == hidden);

    const auto dtype = decode_dtype(use_fp8, use_int8, use_mxfp4);
    const auto scope = use_mxfp4            ? QuantScope::Block32
                     : quant_size == hidden ? QuantScope::PerToken
                                            : QuantScope::Block128;
    const auto quant_type = make_quant_type(dtype, scope, mxfp4_scale_row_major);

    // Dispatch strategy config (matches legacy `dispatch` conventions).
    LegacyDispatchConfig config;
    config.dispatch_policy = LEGACY_DISPATCH_MASK_ADAPTIVE;
    config.one_batch_per_ce = 1;
    config.num_blocks = num_sms;

#define DISPATCH_DIRECT_LAUNCH_KERNEL_IMPL(qt, hidden, kEnableProf) { \
        auto dispatch_func = dispatch_direct<ActiveBackend, qt, hidden, kEnableProf>; \
        HGfunction kernelPtr = nullptr; \
        HGGC_CHECK(hggcGetFuncBySymbol(reinterpret_cast<hggcFunction_t*>(&kernelPtr), (const void*)dispatch_func)); \
        EP_HOST_ASSERT(set_dispatch_strategy(kernelPtr, &config) == 0); \
        LAUNCH_KERNEL(&cfg, dispatch_func, \
              packed_recv_x, packed_recv_x_scales, \
              packed_recv_src_info, packed_recv_layout_range, \
              packed_recv_count, \
              cumulative_local_expert_recv_stats, \
              dispatch_wait_recv_cost_stats, \
              rdma_recv_count, rdma_recv_begin, \
              rdma_packed_recv_count, rdma_packed_recv_x_scales, \
              staging_buffer, \
              x, topk_idx, \
              atomic_counter_per_expert, atomic_finish_counter_per_expert, \
              begin_cache_per_expert, \
              next_clean, num_next_clean_count, \
              num_tokens, num_max_dispatch_tokens_per_rank, \
              num_topk, num_experts, rank, num_ranks, \
              num_warp_groups, round_scale, all_warps_send, phases, profiler_info, \
              active_backend_handle()); \
    }

// Runtime profiler toggle: pick between kEnableProfiler true/false template
// instantiations based on the cached env flag; both variants must be present
// in the AOT build (see internode_ll_aot.cu explicit instantiations).
#define DISPATCH_DIRECT_LAUNCH_KERNEL(qt, hidden) do { \
        if (env.enable_profiler) { \
            DISPATCH_DIRECT_LAUNCH_KERNEL_IMPL(qt, hidden, true) \
        } else { \
            DISPATCH_DIRECT_LAUNCH_KERNEL_IMPL(qt, hidden, false) \
        } \
    } while (0)

#define DISPATCH_DIRECT_LAUNCH_CASE(hidden)                                                                     \
    {                                                                                                            \
        switch (quant_type) {                                                                                    \
            case QuantType::BF16:               DISPATCH_DIRECT_LAUNCH_KERNEL(QuantType::BF16,              hidden); break;  \
            case QuantType::FP8_BLOCK128:       DISPATCH_DIRECT_LAUNCH_KERNEL(QuantType::FP8_BLOCK128,      hidden); break;  \
            case QuantType::FP8_PERTOKEN:       DISPATCH_DIRECT_LAUNCH_KERNEL(QuantType::FP8_PERTOKEN,      hidden); break;  \
            case QuantType::INT8_BLOCK128:      DISPATCH_DIRECT_LAUNCH_KERNEL(QuantType::INT8_BLOCK128,     hidden); break;  \
            case QuantType::INT8_PERTOKEN:      DISPATCH_DIRECT_LAUNCH_KERNEL(QuantType::INT8_PERTOKEN,     hidden); break;  \
            case QuantType::MXFP4_BLOCK32_ROW:  DISPATCH_DIRECT_LAUNCH_KERNEL(QuantType::MXFP4_BLOCK32_ROW, hidden); break;  \
            case QuantType::MXFP4_BLOCK32_COL:  DISPATCH_DIRECT_LAUNCH_KERNEL(QuantType::MXFP4_BLOCK32_COL, hidden); break;  \
            default:                                                                                             \
                EP_HOST_ASSERT(false and "Unsupported QuantType");                                               \
        }                                                                                                        \
    }                                                                                                            \
    break

    SETUP_LAUNCH_CONFIG(num_sms, num_warps * 32, stream);
    SWITCH_HIDDEN(DISPATCH_DIRECT_LAUNCH_CASE);
#undef DISPATCH_DIRECT_LAUNCH_CASE
    if (!env.disable_hgtx) {
        hgtxRangePop();
    }
}

} // namespace internode_ll

} // namespace deep_ep::legacy
