#pragma once

// The refactored 2.3 SDK moves CUDA-compatible headers under include/sail and
// keeps the implementation in sail::cooperative_groups. Provide the classic
// global name for both the legacy and the newer comm kernels.
#if defined(__HGGCCC__) && __has_include(<sail/cooperative_groups.h>)
#include <sail/cooperative_groups.h>
namespace cooperative_groups = ::sail::cooperative_groups;
#else
#include <cooperative_groups.h>
#endif
