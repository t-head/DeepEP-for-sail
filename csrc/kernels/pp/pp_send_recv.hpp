#pragma once

#include <algorithm>
#include <cstdint>
#include "../../utils/format.hpp"
#include <string>

#include <ATen/cuda/CUDAContext.h>
#include <pccl.h>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/math.cuh>
#include <deep_ep/layout/pp/workspace.cuh>

#include "../comm/api.hpp"
#include "../../runtime/jit.hpp"
#include "../../utils/hgtx.hpp"

namespace deep_ep::pp {

static int get_num_qps(const comm::Context& context) {
    return std::min(layout::PPSignals::kNumMaxQPs, context.num_allocated_qps);
}

static int get_recv_signal_context_idx(const comm::Context& context, const int& num_qps) {
    // Use a dedicated release-signal context when allocated so send and recv never share a QP
    // context across concurrent streams; otherwise share context 0 with device-scoped GIN locking.
    return context.num_allocated_qps > num_qps ? num_qps : 0;
}

static int get_num_warps() {
    // Multi-warp 512B bulk copy saturates local HBM bandwidth across both full-chip and
    // low-SM launches; bounded by device max threads per block.
    const int max_warps = runtime::get()->device.get_max_threads_per_block() / 32;
    const int num_warps = std::min(32, max_warps);
    EP_HOST_ASSERT(num_warps > 0);
    return num_warps;
}

static void launch_pp_send(
    const comm::Context& context,
    void* x, const int64_t& num_x_bytes,
    const int& dst_rank_idx,
    const int64_t& num_max_tensor_bytes, const int& num_max_inflight_tensors,
    const int& num_sms,
    const at::cuda::CUDAStream& stream) {
    const auto num_warps = get_num_warps();
    const auto num_threads = num_warps * 32;
    const auto num_qps = get_num_qps(context);
    const bool dedicated_recv_ctx = get_recv_signal_context_idx(context, num_qps) != 0;
    EP_HOST_ASSERT(num_sms > 0 and num_sms <= runtime::get()->device.get_num_sms());
    const auto effective_num_sms = layout::get_pp_effective_num_sms(num_x_bytes, num_warps, num_sms);

    // Compile
    const auto kernel = runtime::get()->compile("pp_send", fmt::format(R"(
#include <deep_ep/impls/pp/pp_send_recv.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::pp::pp_send_impl<{}, {}, {}, {}, {}>);
}}
)", num_warps, context.num_ranks, num_qps, dedicated_recv_ctx ? "true" : "false",
    context.num_gpu_timeout_cycles));

    // Launch
    const auto options = runtime::LaunchOptions {
        .stream = stream,
        .num_smem_bytes = 0,
        .grid_dim = dim3(effective_num_sms, 1, 1),
        .block_dim = dim3(num_threads, 1, 1),
        .cooperative = false,
    };
    const profiler::hgtx_range range([&] {
        return fmt::format("[deepep]r:{} w:{} d:{} nb:{} mb:{} mi:{} q:{} s:{}",
                           context.rank_idx, context.num_ranks, dst_rank_idx, num_x_bytes,
                           num_max_tensor_bytes, num_max_inflight_tensors, num_qps, effective_num_sms);
    }, options);
    runtime::get()->launch(
        kernel, options,
        context.dev_comm, context.window,
        x, num_x_bytes,
        context.buffer, context.workspace,
        context.rank_idx, dst_rank_idx,
        num_max_tensor_bytes, num_max_inflight_tensors
    );
}

static void launch_pp_recv(
    const comm::Context& context,
    void* x, const int64_t& num_x_bytes,
    const int& src_rank_idx,
    const int64_t& num_max_tensor_bytes, const int& num_max_inflight_tensors,
    const int& num_sms,
    const at::cuda::CUDAStream& stream) {
    const auto num_warps = get_num_warps();
    const auto num_threads = num_warps * 32;
    const auto num_qps = get_num_qps(context);
    const auto recv_signal_ctx = get_recv_signal_context_idx(context, num_qps);
    EP_HOST_ASSERT(num_sms > 0 and num_sms <= runtime::get()->device.get_num_sms());
    const auto effective_num_sms = layout::get_pp_effective_num_sms(num_x_bytes, num_warps, num_sms);

    // Compile
    const auto kernel = runtime::get()->compile("pp_recv", fmt::format(R"(
#include <deep_ep/impls/pp/pp_send_recv.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::pp::pp_recv_impl<{}, {}, {}, {}, {}>);
}}
)", num_warps, context.num_ranks, num_qps, recv_signal_ctx, context.num_gpu_timeout_cycles));

    // Launch
    const auto options = runtime::LaunchOptions {
        .stream = stream,
        .num_smem_bytes = 0,
        .grid_dim = dim3(effective_num_sms, 1, 1),
        .block_dim = dim3(num_threads, 1, 1),
        .cooperative = false,
    };
    const profiler::hgtx_range range([&] {
        return fmt::format("[deepep]r:{} w:{} s:{} nb:{} mb:{} mi:{} q:{} sm:{}",
                           context.rank_idx, context.num_ranks, src_rank_idx, num_x_bytes,
                           num_max_tensor_bytes, num_max_inflight_tensors, num_qps, effective_num_sms);
    }, options);
    runtime::get()->launch(
        kernel, options,
        context.dev_comm, context.window,
        x, num_x_bytes,
        context.buffer, context.workspace,
        context.rank_idx, src_rank_idx,
        num_max_tensor_bytes, num_max_inflight_tensors
    );
}

}  // namespace deep_ep::pp
