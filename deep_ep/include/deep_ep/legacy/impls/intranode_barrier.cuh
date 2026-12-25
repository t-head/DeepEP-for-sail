#pragma once

// Pure device kernel: intranode barrier

#include <deep_ep/legacy/common/configs.cuh>
#include <deep_ep/legacy/common/buffer.cuh>
#include <deep_ep/legacy/common/utils.cuh>

namespace deep_ep::legacy::intranode {

template<int kNumRanks>
__global__ void barrier(int** barrier_signal_ptrs, int rank, uint64_t timeout_cycles) {
    barrier_block<kNumRanks>(barrier_signal_ptrs, rank, timeout_cycles);
}

} // namespace deep_ep::legacy::intranode
