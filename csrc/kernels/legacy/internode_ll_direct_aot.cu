#if !defined(DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE)
#include <deep_ep/legacy/common/configs.cuh>
#include "launch.cuh"
#include <deep_ep/legacy/impls/internode_ll_direct.cuh>
#include "backend.cuh"

namespace deep_ep::legacy {
namespace internode_ll {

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

void dispatch_direct_aot(void* packed_recv_x, void* packed_recv_x_scales,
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
// in the AOT build.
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
#endif
