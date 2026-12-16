#pragma once

namespace deep_ep::backend {

// PPU provides no multimem. Bucket entry points use LSA peer reduction + RAIL GIN
// exchange; the multimem kernels are kept for reference.
inline constexpr bool kHasNativeMultimem = false;

// These gaps are verified against the current PCCL 2.2 headers.
// Upgrading PCCL requires syncing Context, window registration, and the device
// protocol, not just flipping these constants. The current implementation does
// not depend on the missing interfaces.
inline constexpr bool kHasCustomGinStride = false;      // Use the actual FULL/RAIL topology; never assume stride=1.
inline constexpr bool kHasRuntimeDeviceCommABI = false; // POD passed by value; compile-time and runtime versions must match.
inline constexpr bool kHasGinOnlyWindow = false;        // Engram uses PCCL allocation + DEFAULT/FULL GIN; the shared path stays disabled.
inline constexpr bool kHasTimedGinWaitSignal = false;   // readSignal(acquire) + clock64 timeout polling.
inline constexpr bool kHasThreadGinSharing = false;     // Single-CTA Engram wait uses CTA sharing.
inline constexpr bool kHasWeakStrongVASignals = false;  // Ordered VA signal; PP flushes the payload before publishing arrival.

// HGCC accepts cvt.rs syntax, but the current PPU probe entry is
// emitted as a printf/trap stub. The BF16 RDMA path uses PTX integer-carry
// rounding and preserves random half-words, content hash, and wire BF16;
// NaN uses canonical NaN. Compile validation does not imply bitwise comparison
// against the device instruction.
inline constexpr bool kHasNativeStochasticBF16 = false;

}  // namespace deep_ep::backend
