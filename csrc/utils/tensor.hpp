#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <torch/python.h>

#include <deep_ep/common/exception.cuh>

namespace deep_ep {

using tensor_list_t = std::vector<std::optional<torch::Tensor>>;

static constexpr bool contains_buffer_range(uintptr_t base, int64_t capacity, uintptr_t ptr, int64_t bytes) {
    if (capacity < 0 or bytes < 0 or ptr < base)
        return false;
    const auto offset = ptr - base;
    return offset <= static_cast<uint64_t>(capacity) and
           static_cast<uint64_t>(bytes) <= static_cast<uint64_t>(capacity) - offset;
}

static constexpr bool buffer_ranges_overlap(uintptr_t a, int64_t a_bytes, uintptr_t b, int64_t b_bytes) {
    if (a_bytes <= 0 or b_bytes <= 0)
        return false;
    return a <= b ? b - a < static_cast<uint64_t>(a_bytes) : a - b < static_cast<uint64_t>(b_bytes);
}

template <int kNumDims, typename index_t = int>
static auto get_shape(const torch::Tensor& t) {
    EP_HOST_ASSERT(t.dim() == kNumDims);
    for (const auto size: t.sizes())
        EP_HOST_ASSERT(size >= 0 and size <= std::numeric_limits<index_t>::max());
    return [&t] <size_t... Is> (std::index_sequence<Is...>) {
        return std::make_tuple(static_cast<index_t>(t.sizes()[Is])...);
    }(std::make_index_sequence<kNumDims>());
}

template <typename dtype_t = void>
static dtype_t* get_data_ptr(const std::optional<torch::Tensor>& t) {
    return t.has_value() ? t->data_ptr<dtype_t>() : nullptr;
}

}  // namespace deep_ep
