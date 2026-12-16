#pragma once

#include <tuple>
#include <pybind11/pybind11.h>

#include "compiler.hpp"
#include "include_parser.hpp"
#include "kernel_runtime.hpp"

namespace deep_ep::jit {

static void init(const std::string& library_root_path,
                 const std::string& sdk_home_path_by_python,
                 const std::string& pccl_root_path_by_python,
                 const std::string& hgobjdump_path_by_python) {
    static const auto paths = [&]() {
        EP_HOST_ASSERT(not library_root_path.empty() and not sdk_home_path_by_python.empty() and
                       not hgobjdump_path_by_python.empty());
        IncludeParser::prepare_init(library_root_path);
        Compiler::prepare_init(library_root_path, sdk_home_path_by_python, pccl_root_path_by_python, hgobjdump_path_by_python);
        KernelRuntime::prepare_init(hgobjdump_path_by_python);
        return std::make_tuple(library_root_path, sdk_home_path_by_python, pccl_root_path_by_python, hgobjdump_path_by_python);
    }();
    EP_HOST_ASSERT(paths == std::make_tuple(library_root_path, sdk_home_path_by_python,
                                          pccl_root_path_by_python, hgobjdump_path_by_python) and
                   "JIT paths cannot be changed after initialization");
}

static void register_apis(pybind11::module_& m) {
    m.def("init_jit", &init);
}

}  // namespace deep_ep::jit
