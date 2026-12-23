#include <pybind11/pybind11.h>
#include <torch/python.h>

// Elastic (v2) is compiled in only when `setup.py` found a usable PCCL/GIN
// environment and defined `DEEPEP_ENABLE_V2`. Its headers pull in <pccl.h>, so they
// have to stay out of a sailSHMEM-only build entirely.
#ifdef DEEPEP_ENABLE_V2
#include <deep_ep/common/compiled.cuh>
#endif

#include "jit/api.hpp"
#ifdef DEEPEP_ENABLE_V2
#include "buffers/base.hpp"
#include "buffers/bucket.hpp"
#include "buffers/engram.hpp"
#include "buffers/ep.hpp"
#include "buffers/pp.hpp"
#include "comm/api.hpp"
#endif
#include "legacy/buffer.hpp"
#include "utils/event.hpp"

#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME _C
#endif

bool is_sm90_supported() {
    return deep_ep::jit::device_runtime->get_arch_major() > 8;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "DeepEP: an efficient expert-parallel communication library";

    // Whether the runtime architecture major version is greater than 8.
    m.def("is_sm90_supported", &is_sm90_supported);

    // JIT API
    deep_ep::jit::register_apis(m);

    deep_ep::register_event_apis(m);

    // Register legacy buffer APIs
    deep_ep::legacy::register_apis(m);

#ifdef DEEPEP_ENABLE_V2
    // The integer type of top-k indices. `deep_ep/__init__.py` probes this attribute
    // to tell whether this wheel carries the elastic (v2) APIs.
    m.attr("topk_idx_t") = py::cast(c10::CppTypeToScalarType<deep_ep::topk_idx_t>::value);

    m.attr("has_v25") = true;
    m.def("get_num_allocation_alignment", []() { return deep_ep::kNumAllocationAlignmentBytes; });
    m.def("get_num_tma_alignment", []() { return deep_ep::kNumTMAAlignmentBytes; });
    m.def("get_num_rdma_alignment", []() { return deep_ep::kNumRDMAAlignmentBytes; });
    deep_ep::comm::register_apis(m);
    deep_ep::base::register_apis(m);
    deep_ep::ep::register_apis(m);
    deep_ep::engram::register_apis(m);
    deep_ep::bucket::register_apis(m);
    deep_ep::pp::register_apis(m);
#else
    m.attr("has_v25") = false;
#endif
}
