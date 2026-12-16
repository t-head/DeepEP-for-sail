#pragma once

#include <cstdlib>
#include <string>

#include "hgtx3.hpp"
#include "format.hpp"

namespace deep_ep::profiler {

// Match legacy's default-on HGTX annotations and process-cached disable switch.
inline bool enabled() {
    static const bool value = [] {
        const auto* env = std::getenv("DEEPEP_DISABLE_HGTX");
        return std::strtoll(env ? env : "0", nullptr, 0) != 1;
    }();
    return value;
}

// Label keys:
// t/k/e/h/r/w: tokens/top-k/experts/hidden/rank/world.
// so/su: scale-out/up ranks; eb/hb/sf: element bytes/hidden bytes/scale packs.
// mt/a/q/ch: token capacity/expert alignment/QPs/channels.
// ca/cs/nv/zp: cached/CPU sync/scale-up NVLink/zero padding.
// nw/dw/ow/uw/fw: notify/dispatch/scale-out/scale-up/forward warps; ui: update interval.
// ex/mr/tw/b0/b1: expanded/multiple reduction/top-k weights/bias 0/bias 1.
// tc: timeout cycles; s/d/nb/mb/mi: source/destination/bytes/max tensor bytes/max inflight.
// et: entries per token; rr/nr: RDMA/NVLink ranks; bk/cx/bf: buckets/context/BF16 transport.
// le/re/wn: local experts/redundant experts/weights.
// b/nt/smem/cl/co/pd: blocks (grid x)/threads/dynamic shared bytes/cluster/cooperative/PDL.
class hgtx_range final {
public:
    // Construct the label lazily: disabled profiling performs no formatting.
    template <typename MakeMessage>
    explicit hgtx_range(MakeMessage&& make_message): active_(enabled()) {
        if (active_) {
            const auto message = make_message();
            hgtxRangePushA(message.c_str());
        }
    }

    // `launch` is a `runtime::LaunchOptions`; its launch geometry is appended to the label.
    template <typename MakeMessage, typename LaunchOptions>
    hgtx_range(MakeMessage&& make_message, const LaunchOptions& launch):
        hgtx_range([&] {
            return fmt::format("{} b:{} nt:{} smem:{} cl:{} co:{} pd:{}",
                               make_message(), launch.grid_dim.x,
                               launch.block_dim.x, launch.num_smem_bytes, launch.cluster_dim.x,
                               launch.cooperative, launch.enable_pdl);
        }) {}

    ~hgtx_range() {
        if (active_)
            hgtxRangePop();
    }

    hgtx_range(const hgtx_range&) = delete;
    hgtx_range& operator=(const hgtx_range&) = delete;
    hgtx_range(hgtx_range&&) = delete;
    hgtx_range& operator=(hgtx_range&&) = delete;

private:
    const bool active_;
};

}  // namespace deep_ep::profiler
