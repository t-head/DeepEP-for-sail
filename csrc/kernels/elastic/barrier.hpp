#pragma once

#include <pccl.h>
#include <pccl_device.h>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>

#include "../../jit/compiler.hpp"
#include "../../jit/launch_runtime.hpp"
#include "../../utils/hgtx.hpp"
#include "gin_jit.hpp"

namespace deep_ep::elastic {

class BarrierRuntime final : public jit::LaunchRuntime<BarrierRuntime> {
public:
    struct Args {
        // Templated arguments
        bool is_scaleup_nvlink;
        int num_scaleout_ranks, num_scaleup_ranks;
        int64_t num_timeout_cycles;

        // Parameters
        pcclDevComm_t pccl_dev_comm;
        pcclWindow_t pccl_window;
        void* workspace;
        int scaleout_rank_idx, scaleup_rank_idx;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/impls/barrier.cuh>

using namespace deep_ep::elastic;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&barrier_impl<{}, {}, {}, {}, {}, {}>);
}}
)",                        args.is_scaleup_nvlink,
                           args.launch_args.grid_dim.first, args.launch_args.num_threads,
                           args.num_scaleout_ranks, args.num_scaleup_ranks,
                           args.num_timeout_cycles);
    }

    static void launch_impl(const jit::KernelHandle& kernel, const jit::LaunchConfigHandle& config, Args args) {
        EP_HGGC_UNIFIED_CHECK(jit::launch_kernel(
            kernel, config,
            args.pccl_dev_comm, args.pccl_window,
            args.workspace, args.scaleout_rank_idx, args.scaleup_rank_idx
        ));
    }
};

static void launch_barrier(const pcclDevComm_t& pccl_dev_comm, const pcclWindow_t& pccl_window,
                           void* workspace,
                           const int& scaleout_rank_idx, const int& scaleup_rank_idx,
                           const int& num_scaleout_ranks, const int& num_scaleup_ranks,
                           const int64_t& num_timeout_cycles,
                           const bool& is_scaleup_nvlink,
                           const at::cuda::CUDAStream& stream) {
    // Number of threads equals to the number of ranks
    constexpr auto kNumThreads = 512;

    // Generate, build and launch
    // NOTES: only the hybrid kernel needs 2 SMs
    const auto num_sms = num_scaleout_ranks > 1 ? 2 : 1;
    const BarrierRuntime::Args args = {
        .is_scaleup_nvlink = is_scaleup_nvlink,
        .num_scaleout_ranks = num_scaleout_ranks, .num_scaleup_ranks = num_scaleup_ranks,
        .num_timeout_cycles = num_timeout_cycles,
        .pccl_dev_comm = pccl_dev_comm,
        .pccl_window = pccl_window,
        .workspace = workspace,
        .scaleout_rank_idx = scaleout_rank_idx, .scaleup_rank_idx = scaleup_rank_idx,
        .launch_args = jit::LaunchArgs(num_sms, kNumThreads, 0, 1, true)};
    const auto code = collective_jit_source(pccl_dev_comm, is_scaleup_nvlink, num_scaleout_ranks, BarrierRuntime::generate(args));
    const auto runtime = jit::compiler->build("barrier", code, /*init_sailshmem=*/false, /*skip_rdc=*/true);
    const profiler::hgtx_range range([&] {
        return fmt::format("[deepep]r:{} w:{} so:{} su:{} "
                           "nv:{} tc:{}",
                           scaleout_rank_idx * num_scaleup_ranks + scaleup_rank_idx, num_scaleout_ranks * num_scaleup_ranks,
                           num_scaleout_ranks, num_scaleup_ranks, is_scaleup_nvlink, num_timeout_cycles);
    }, args.launch_args);
    BarrierRuntime::launch(runtime, args, stream);
}

}  // namespace deep_ep::elastic
