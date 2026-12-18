#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <vector>

#include <deep_ep/common/exception.cuh>

#include "../utils/format.hpp"
#include "../utils/lazy_init.hpp"
#include "handle.hpp"

namespace deep_ep::jit {

class KernelRuntime final {
public:
    static std::filesystem::path hgobjdump_path;

    LibraryHandle library;
    KernelHandle kernel;

    explicit KernelRuntime(const std::filesystem::path& dir_path, bool init_sailshmem = false) {
        EP_HOST_ASSERT(not hgobjdump_path.empty());

        // NOLINT(*-pro-type-member-init)
        const auto hgbin_path = dir_path / "kernel.hgbin";
        if (get_env<int>("EP_JIT_DEBUG"))
            printf("Loading HGBIN: %s\n", hgbin_path.c_str());

        // Find the only symbol
        // TODO: use kernel enumeration for newer drivers
        const std::vector<std::string> illegal_names = {"vprintf", "__instantiate_kernel", "__internal", "__assertfail"};
        const auto [exit_code, symbols] = call_external_command(fmt::format("{} --list-elf {}", hgobjdump_path.c_str(), hgbin_path.c_str()));
        if (exit_code != 0) {
            printf("hgobjdump --list-elf failed (exit=%d) for hgbin: %s\n"
                   "Command: %s --list-elf %s\n"
                   "Output:\n%s\n",
                   exit_code, hgbin_path.c_str(),
                   hgobjdump_path.c_str(), hgbin_path.c_str(),
                   symbols.c_str());
            EP_HOST_ASSERT(exit_code == 0);
        }
        std::istringstream iss(symbols);
        std::vector<std::string> symbol_names;
        for (std::string line; std::getline(iss, line); ) {
            if (line.find("Func") == 0 and
                std::none_of(illegal_names.begin(), illegal_names.end(),
                [&](const auto name) { return line.find(name) != std::string::npos; })) {
                const auto last_space = line.rfind(' ');
                symbol_names.push_back(line.substr(last_space + 1));
            }
        }

        // Print symbols
        if (symbol_names.size() != 1) {
            printf("Corrupted JIT cache directory (expected 1 kernel symbol, found %zu): %s, "
                   "please run `rm -rf %s` and restart your task.\n",
                   symbol_names.size(), dir_path.c_str(), dir_path.c_str());
            printf("Symbol names: ");
            for (const auto& symbol: symbol_names)
                printf("%s, ", symbol.c_str());
            printf("\n");
            EP_HOST_ASSERT(false and "Corrupted JIT cache directory");
        }

        // Load from the library
        kernel = load_kernel(hgbin_path, symbol_names[0], &library, init_sailshmem);
    }

    static void prepare_init(const std::string& hgobjdump_path_by_python) {
        hgobjdump_path = hgobjdump_path_by_python;
    }

    static bool check_validity(const std::filesystem::path& dir_path) {
        if (not std::filesystem::exists(dir_path))
            return false;
        // NOTES: if the directory exists, kernel.cu and kernel.hgbin must both exist,
        // because the directory is created atomically via rename
        if (not std::filesystem::exists(dir_path / "kernel.cu") or
            not std::filesystem::exists(dir_path / "kernel.hgbin")) {
            printf("Corrupted JIT cache directory (missing kernel.cu or kernel.hgbin): %s, "
                   "please run `rm -rf %s` and restart your task.\n",
                   dir_path.c_str(), dir_path.c_str());
            EP_HOST_ASSERT(false and "Corrupted JIT cache directory");
        }
        return true;
    }

    ~KernelRuntime() noexcept {
        best_effort_cleanup("JIT library unload", [&] { unload_library(library); });
    }
};

EP_DECLARE_STATIC_VAR_IN_CLASS(KernelRuntime, hgobjdump_path);

} // namespace deep_ep::jit
