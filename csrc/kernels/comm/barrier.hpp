#pragma once

#include <cstdint>
#include "../../utils/format.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <pccl.h>
#include <pccl_device.h>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>

#include "../../runtime/jit.hpp"
#include "../../utils/hgtx.hpp"

namespace deep_ep::comm {

static void launch_barrier(const pcclDevComm_t& pccl_dev_comm, const pcclWindow_t& pccl_window,
                           void* signals,
                           const int& scaleout_rank_idx, const int& scaleup_rank_idx,
                           const int& num_scaleout_ranks, const int& num_scaleup_ranks,
                           const int64_t& num_timeout_cycles,
                           const bool& is_scaleup_nvlink,
                           const bool& flush_stores, const bool& sequential,
                           const at::cuda::CUDAStream& stream) {
    // Number of threads equals to the number of ranks
    constexpr auto kNumThreads = 512;

    // NOTES: only the parallel hybrid kernel needs 2 SMs; the sequential mode does scaleout and
    // scaleup one after another, so a single SM is sufficient.
    const auto num_sms = (not sequential and num_scaleout_ranks > 1) ? 2 : 1;

    // Compile
    const auto kernel = runtime::get()->compile("barrier", fmt::format(R"(
#include <deep_ep/impls/comm/barrier.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_ep::comm::barrier_impl<{}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", is_scaleup_nvlink, num_sms, kNumThreads,
        num_scaleout_ranks, num_scaleup_ranks,
        num_timeout_cycles, flush_stores, sequential));

    // Launch
    const auto options = runtime::LaunchOptions {
        .stream = stream.stream(),
        .grid_dim = dim3(num_sms, 1, 1),
        .block_dim = dim3(kNumThreads, 1, 1),
        .cooperative = true,
    };
    const profiler::hgtx_range range([&] {
        return fmt::format("[deepep]r:{} w:{} so:{} su:{} "
                           "nv:{} tc:{}",
                           scaleout_rank_idx * num_scaleup_ranks + scaleup_rank_idx, num_scaleout_ranks * num_scaleup_ranks,
                           num_scaleout_ranks, num_scaleup_ranks, is_scaleup_nvlink, num_timeout_cycles);
    }, options);
    runtime::get()->launch(
        kernel, options,
        pccl_dev_comm, pccl_window,
        signals, scaleout_rank_idx, scaleup_rank_idx
    );
}

}  // namespace deep_ep::comm
