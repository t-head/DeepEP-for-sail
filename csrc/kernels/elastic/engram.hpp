#pragma once

#include <pccl.h>
#include <pccl_device.h>

#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/exception.cuh>
#include <deep_ep/common/layout.cuh>

#include "../../jit/compiler.hpp"
#include "../../jit/launch_runtime.hpp"
#include "../../utils/hgtx.hpp"
#include "gin_jit.hpp"

namespace deep_ep::elastic {

class EngramFetchRuntime final : public jit::LaunchRuntime<EngramFetchRuntime> {
public:
    struct Args {
        // Templated arguments
        int num_entries_per_rank;
        int hidden;
        int num_ranks;
        int num_qps;

        // Parameters
        pcclDevComm_t pccl_dev_comm;
        pcclWindow_t pccl_window;
        void* storage;
        void* fetched;
        int* indices;
        pcclGinRequest_t* last_gin_requests;
        int num_tokens;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/impls/engram_fetch.cuh>

using namespace deep_ep::elastic;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&engram_fetch_impl<{}, {}, {}, {}, {}>);
}}
)", args.num_qps,
    args.num_entries_per_rank, args.hidden,
    args.num_ranks, args.launch_args.num_threads);
    }

    static void launch_impl(const jit::KernelHandle& kernel, const jit::LaunchConfigHandle& config, Args args) {
        EP_HGGC_UNIFIED_CHECK(jit::launch_kernel(
            kernel, config,
            args.pccl_dev_comm, args.pccl_window,
            args.storage, args.fetched,
            args.indices,
            args.last_gin_requests,
            args.num_tokens
        ));
    }
};

static void launch_engram_fetch(const pcclDevComm_t& pccl_dev_comm, const pcclWindow_t& pccl_window,
                                void* storage, void* fetched,
                                int* indices,
                                pcclGinRequest_t* last_gin_requests,
                                const int& num_entries_per_rank, const int& hidden,
                                const int& num_tokens,
                                const int& num_ranks, const int& num_qps,
                                const at::cuda::CUDAStream& stream) {
    constexpr int kNumEngramFetchThreads = 1024;

    // Generate, build and launch
    const EngramFetchRuntime::Args args = {
        .num_entries_per_rank = num_entries_per_rank,
        .hidden = hidden,
        .num_ranks = num_ranks,
        .num_qps = num_qps,
        .pccl_dev_comm = pccl_dev_comm,
        .pccl_window = pccl_window,
        .storage = storage,
        .fetched = fetched,
        .indices = indices,
        .last_gin_requests = last_gin_requests,
        .num_tokens = num_tokens,
        .launch_args = jit::LaunchArgs(num_qps, kNumEngramFetchThreads)};
    const auto code = gin_jit_source(args.pccl_dev_comm, EngramFetchRuntime::generate(args));
    const auto runtime = jit::compiler->build("engram_fetch", code, /*init_sailshmem=*/false, /*skip_rdc=*/true);
    const profiler::hgtx_range range([&] {
        return fmt::format("[deepep]t:{} h:{} w:{} er:{} q:{}",
                           num_tokens, hidden, num_ranks, num_entries_per_rank, num_qps);
    }, args.launch_args);
    EngramFetchRuntime::launch(runtime, args, stream);
}

class EngramFetchWaitRuntime final : public jit::LaunchRuntime<EngramFetchWaitRuntime> {
public:
    struct Args {
        // Templated arguments
        int num_ranks;

        pcclDevComm_t pccl_dev_comm;
        pcclWindow_t pccl_window;
        pcclGinRequest_t* last_gin_requests;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_ep/impls/engram_fetch.cuh>

using namespace deep_ep::elastic;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&engram_fetch_wait_impl<{}, {}>);
}}
)", args.num_ranks, args.launch_args.num_threads);
    }

    static void launch_impl(const jit::KernelHandle& kernel, const jit::LaunchConfigHandle& config, Args args) {
        EP_HGGC_UNIFIED_CHECK(jit::launch_kernel(
            kernel, config,
            args.pccl_dev_comm, args.pccl_window,
            args.last_gin_requests
        ));
    }
};

static void launch_engram_fetch_wait(pcclGinRequest_t* last_gin_requests,
                                     const pcclDevComm_t& pccl_dev_comm, const pcclWindow_t& pccl_window,
                                     const int& num_ranks, const int& num_qps,
                                     const at::cuda::CUDAStream& stream) {
    constexpr int kNumEngramFetchWaitThreads = 1024;

    // Generate, build and launch
    const EngramFetchWaitRuntime::Args args = {
        .num_ranks = num_ranks,
        .pccl_dev_comm = pccl_dev_comm,
        .pccl_window = pccl_window,
        .last_gin_requests = last_gin_requests,
        .launch_args = jit::LaunchArgs(num_qps, kNumEngramFetchWaitThreads)};
    const auto code = gin_jit_source(args.pccl_dev_comm, EngramFetchWaitRuntime::generate(args));
    const auto runtime = jit::compiler->build("engram_fetch_wait", code, /*init_sailshmem=*/false, /*skip_rdc=*/true);
    const profiler::hgtx_range range([&] {
        return fmt::format("[deepep]w:{} q:{}", num_ranks, num_qps);
    }, args.launch_args);
    EngramFetchWaitRuntime::launch(runtime, args, stream);
}

}  // namespace deep_ep::elastic
