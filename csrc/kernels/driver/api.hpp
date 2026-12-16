#pragma once

#include <cstddef>
#include <cstdint>
#include <hggc.h>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <torch/types.h>

namespace deep_ep::driver {

uint64_t increase_seq_idx(const HGstream& stream, uint64_t& seq_idx);

void copy_engine_push(const HGstream& stream,
                      const std::vector<void*>& dsts,
                      const std::vector<void*>& srcs,
                      const std::vector<size_t>& sizes);

void copy_engine_sync(const HGstream& stream, const uint64_t& seq_idx,
                      const std::vector<uint64_t*>& write_signals,
                      const std::vector<uint64_t*>& wait_signals);

void copy_engine_wait(const HGstream& stream, const std::vector<uint64_t*>& signals, const uint64_t& target);

struct CopyBatch {
    std::vector<void*> dsts, srcs;
    std::vector<size_t> sizes;

    void clear() {
        dsts.clear();
        srcs.clear();
        sizes.clear();
    }
};

class CopyEngineGroup {
    static constexpr std::size_t kNumMaxCopyStreams = 4;

    struct Worker {
        at::cuda::CUDAStream stream;
        torch::Event done{torch::kCUDA};
        CopyBatch copies;

        explicit Worker(const at::cuda::CUDAStream& stream): stream(stream) {}
    };

    std::vector<void*> peer_buffers;
    std::vector<uint64_t*> write_signals, wait_signals;
    std::vector<Worker> workers;
    torch::Event ready{torch::kCUDA};
    CopyBatch comm_copies;

public:
    CopyEngineGroup(std::vector<void*> peer_buffers,
                    std::vector<uint64_t*> write_signals,
                    std::vector<uint64_t*> wait_signals,
                    c10::DeviceIndex device_idx);

    const std::vector<void*>& get_peer_buffers() const {
        return peer_buffers;
    }

    void sync(const HGstream& stream, const uint64_t& seq_idx) const {
        copy_engine_sync(stream, seq_idx, write_signals, wait_signals);
    }

    bool use_parallel(int num_buckets, int64_t num_shard_bytes,
                      float nvl_bandwidth, bool has_local_copies) const;

    void push_parallel(const at::cuda::CUDAStream& stream, const CopyBatch& copies, int num_buckets);
};

}  // namespace deep_ep::driver
