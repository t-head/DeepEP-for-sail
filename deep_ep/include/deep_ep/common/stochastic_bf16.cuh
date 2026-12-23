#pragma once

#include <cstdint>
#include <deep_ep/common/compiled.cuh>

namespace deep_ep::math {

// PTX cvt.rs: add random bits to the truncated 16-bit mantissa; the carry decides
// rounding toward or away from zero.
// satfinite is not used; finite values may round to infinity, and NaN always stays NaN.
__forceinline__ __device__ __host__ constexpr uint16_t stochastic_bf16_bits(
    const uint32_t source, const uint32_t random_bits) {
    const uint32_t magnitude = source & 0x7fffffffu;
    if (magnitude > 0x7f800000u)
        return 0x7fffu;
    if (magnitude == 0x7f800000u)
        return static_cast<uint16_t>(source >> 16);
    return static_cast<uint16_t>((source + (random_bits & 0xffffu)) >> 16);
}

// Inputs are x/y; the low half-word is x and the high half-word is y, matching the
// upstream asm operand order.
__forceinline__ __device__ __host__ constexpr uint32_t stochastic_bf16x2_bits(
    const uint32_t x, const uint32_t y, const uint32_t random_bits) {
    return static_cast<uint32_t>(stochastic_bf16_bits(x, random_bits)) |
           (static_cast<uint32_t>(stochastic_bf16_bits(y, random_bits >> 16)) << 16);
}

}  // namespace deep_ep::math
