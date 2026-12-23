# DeepEP-for-sail

## Overview

This repository is a PPU-oriented fork of DeepEP.

[DeepEP](https://github.com/deepseek-ai/DeepEP) (DeepEveryParallel) is a high-performance communication library for modern machine learning training and inference. It focuses on expert parallelism (EP), providing high-throughput and low-latency all-to-all kernels for Mixture-of-Experts (MoE) dispatch and combine, with low-precision communication and communication-computation overlap.

DeepEP-for-sail adapts these capabilities to T-Head PPU hardware, ICN Link, the SAIL SDK toolchain, and sailSHMEM/PCCL communication backends. It maintains both **Legacy V1** (`Buffer`) and **V2.5** (`EPBuffer`, `BucketBuffer`, `EngramBuffer`, and `PPBuffer`) interfaces in the same package. PPU-specific extensions include additional quantization formats, larger ICN communication domains, platform-aware tuning, and decoding optimizations. The package version remains **2.3.0**; V2.5 identifies the API generation, not the Python package version.

### V2.5 APIs

- `EPBuffer`, `EngramBuffer`, `PPBuffer`, and `BucketBuffer` share the `BufferBase` lifecycle.
- `BufferAllocator` plans symmetric tensor allocations before buffer construction.
- `BucketBuffer` provides batched all-gather, reduce-scatter, and all-reduce, with sessions for ordinary PyTorch tensors.
- `EPBuffer.lb_prefetch_weights` and `EPBuffer.lb_reduce_grads` exchange redundant experts' weights, quantization scales, and FP32 gradients over the scale-up domain. These primitives support the expert-replication approach explored by [MoonEP](https://github.com/MoonshotAI/MoonEP) and [UltraEP](https://github.com/Dots-Infra/UltraEP); see [Expert load balancing](#expert-load-balancing) for the API and integration requirements.
- EP supports deferred epilogues, cached expanded layouts, and zero padding between experts.
- Engram supports multi-layer fetches with one wait hook per layer, using PPU or host RDMA storage with matching PCCL/SDK support.
- Unlike upstream V2.5, this fork retains Legacy V1 with sailSHMEM or PCCL GIN. NVSHMEM is not a dependency of the native build.

## Features and Optimizations

### Capabilities

- **Expert-parallel communication**: high-throughput dispatch/combine for training and inference prefilling, and low-latency communication for inference decoding.
- **Low-precision communication**: BF16 and FP8 dispatch paths, subject to hardware support, with BF16 expert outputs and reduction.
- **Communication-computation overlap**: asynchronous operations, stream events, cached routing handles, and graph-compatible execution after warmup.
- **V2.5 unified EP interface**: `EPBuffer` serves both throughput-oriented and latency-oriented EP workloads, with hybrid and non-hybrid modes, analytical SM/QP recommendations, and an optional expert-expanded GEMM layout.
- **Experimental V2.5 primitives**: Engram remote-memory fetch, pipeline-parallel send/receive, and bucket collectives for CP/DP are retained. Their availability and performance on a particular PPU deployment should be validated separately; upstream zero-SM results are not PPU benchmark claims. EP dispatch and combine require PPU SMs; zero-SM RDMA EP is not supported.

### PPU-specific extensions

- **Communication backend**
  - **Legacy V1**: build-time choice of `sailshmem` or `pccl_gin`.
  - **V2.5**: PCCL GIN, independently of the selected Legacy backend.
- **Kernel compilation**
  - **Legacy V1**: AOT and JIT implementations; JIT is the current default.
  - **V2.5**: runtime JIT through HGCC.
- **Scale-up communication**
  - **Legacy V1**: ICN Link; up to 16 participating PPUs per host, and ICN-only domains spanning up to 64 PPUs through ICN Switch.
  - **V2.5**: ICN scale-up and PCCL-managed scale-out domains; hybrid hierarchical forwarding or non-hybrid direct communication.
- **Quantization extensions**
  - **Legacy V1**: INT8/FP8/MXFP4 dispatch and INT8/FP8 low-latency combine, depending on the platform and mode.
  - **V2.5**: BF16 or pre-quantized FP8 dispatch; BF16 combine.

Additional Legacy optimizations include:

- **Group-wise and channel-wise quantization**: low-latency dispatch supports INT8/FP8 with groups of 128 elements or one scale per hidden channel vector. MXFP4 uses groups of 32 and automatically enables power-of-two UE8M0 scaling. Low-latency combine also supports INT8/FP8 communication while accepting BF16 expert outputs.
- **Single Batch Overlap (SBO)**: signal-based overlap between Down GEMM and low-latency combine send, integrated from the upstream AntGroup [SBO](https://github.com/deepseek-ai/DeepEP/pull/483) optimization work and intended for use with a compatible DeepGEMM implementation.
- **ICN-only direct dispatch**: direct writes into the final packed receive layout avoid an intermediate copy when all peers are P2P-reachable.
- **Token-balanced scheduling**: optional dispatch/combine scheduling redistributes work across tokens to reduce the impact of expert load imbalance.
- **Platform-aware intranode tuning**: recommended ICN chunk sizes account for the PPU model, EP size, hidden dimension, and dispatch data type. Internode configurations retain rank-based recommendations.
- **Shape and transport tuning**: hidden-size-specific transfer optimizations, low-latency combine TopK specialization, multiple QPs, and NIC-affinity handling.
- **Operational controls**: configurable communication timeouts, kernel-stage profiling, HGTX tracing, and per-rank benchmark traces.

## Supported PPU Platforms

Supported platforms are **Zhenwu 810 / 810E / M890**. Their hardware quantization capabilities and communication configurations are:

| Platform | INT8 | FP8 | MXFP4 | Communication |
| :---: | :---: | :---: | :---: | :---: |
| 810 | Yes | No | No | ICN Link within an 8-card host; RDMA for scale-out |
| 810E | Yes | No | No | ICN Link within a host of up to 16 cards; RDMA for scale-out |
| M890 | Yes | Yes | Yes | ICN Link, cross-host ICN Switch domains of up to 64 cards, and RDMA |

These are hardware capabilities, not a promise that every API supports every format. In particular, V2.5 currently accepts BF16 or FP8 dispatch inputs, not the Legacy INT8/MXFP4 extensions. BF16 is the common baseline across platforms.

- **Intranode/scale-up** communication uses ICN Link.
- **Internode/scale-out** deployments can use Mellanox CX6/CX7 RDMA NICs, Alibaba Cloud EIC, or T-HEAD SNIC, with a compatible communication-library/provider release.
- **M890 ICN-only supernodes** can span multiple hosts through ICN Switch. For Legacy, set `DEEPEP_NUM_MAX_ICN_PEERS` to the EP group size before sizing and constructing buffers when treating such a group as one intranode domain. All ranks must use the same setting, and every peer must be ICN/P2P-reachable.

## Performance

The following PPU measurements are retained from master, including the historical V2 EP results. They are not new V2.5 or CUDA validation results.

### Legacy V1: normal dispatch/combine

Example workload on **M890**: **16K tokens (16,384) per rank**, hidden size **7168**, **384 experts**, and **TopK 6**, with **FP8 and INT8 dispatch** using group-wise scales (group size 128) and **BF16 combine**. Normal combine accepts BF16 expert outputs; FP8 and INT8 refer to the dispatch communication formats.

| EP size | FP8 dispatch bandwidth (GB/s) | INT8 dispatch bandwidth (GB/s) | BF16 combine bandwidth (GB/s) |
| :---: | :---: | :---: | :---: |
| EP8 | 309 | 308 | 313 |
| EP16 | 289 | 289 | 299 |
| EP32 | 273 | 273 | 284 |
| EP64 | 258 | 258 | 271 |

### Legacy V1: low-latency dispatch/combine

Example decoding workload on **M890**: **128 tokens per rank**, hidden size **7168**, **384 experts**, and **TopK 6**, with multi-node ICN enabled (`allow_mnnvl=True`). Dispatch latency is reported separately for **FP8** and **MXFP4**, while combine latency uses **BF16** communication:

- **FP8 dispatch**: group-wise scales with group size 128.
- **MXFP4 dispatch**: group size 32 and UE8M0 scales.
- **BF16 combine**: BF16 expert outputs and BF16 communication.

Both dispatch profiles accept BF16 token inputs. Each latency column measures the corresponding communication operator in **us**, not the full MoE layer or GEMM time. SBO measurements should be labeled separately.

| EP size | FP8 Dispatch latency (us) | MXFP4 Dispatch latency (us) | BF16 Combine latency (us) |
| :---: | :---: | :---: | :---: |
| EP8 | 42.3 | 34.8 | 54.6 |
| EP16 | 44.8 | 37.5 | 59.3 |
| EP32 | 44.1 | 36.2 | 59.7 |
| EP64 | 46.2 | 35.9 | 61.2 |

### V2: dispatch/combine

#### 1. Non-hybrid: ICN-only

This benchmark uses **M890**: **384 experts**, hidden size **7168**, **TopK 6**, and **16K tokens (16,384) per rank**, with **FP8 dispatch** using group-wise scales (group size 128) and **BF16 combine**. V2 dispatch accepts pre-quantized FP8 tokens and scales; combine accepts BF16 expert outputs. This specifies the communication benchmark shape, not a complete model implementation.

This benchmark uses `allow_hybrid_mode=False` on a fully ICN-connected domain. All communication uses ICN Link or ICN Switch, including cross-host traffic; RDMA is not used. The table reports logical ICN bandwidth. Disabling hybrid mode alone does not make an RDMA-connected deployment ICN-only: the required ICN topology must be available.

| EP size | FP8 dispatch bandwidth (GB/s) | BF16 combine bandwidth (GB/s) |
| :---: | :---: | :---: |
| EP8 | 330 | 337 |
| EP16 | 305 | 312 |
| EP32 | 295 | 298 |
| EP64 | 290 | 292 |


#### 2. Hybrid: RDMA scale-out

This benchmark uses RDMA for scale-out communication and ICN for local scale-up forwarding, with `allow_hybrid_mode=True`. All results use 8 SMs, include top-k weights, and measure BF16 combine following FP8 dispatch.

**Network configuration:** 4 × 50 GB/s RDMA NICs per M890 host, shared by 8 PPUs: **25 GB/s nominal bandwidth per PPU** on average.

| EP size | Topology | #SMs | FP8 dispatch<br><sub>(GB/s)</sub> | BF16 combine<br><sub>Multiple reductions disabled<br>(GB/s)</sub> | BF16 combine<br><sub>Multiple reductions enabled<br>(GB/s)</sub> |
| :---: | :---: | :---: | :---: | :---: | :---: |
| EP16 | 2 × ICN8 | 8 | 44 | 48 | 47 |
| EP32 | 2 × ICN16 | 8 | 43 | 48 | 45 |
| EP64 | 2 × ICN32 | 8 | 42 | 47 | 41 |
| EP128 | 2 × ICN64 | 8 | 41 | 46 | 34 |

**Test configuration (V3-shaped)**

- M890; hidden size 7168; 256 routed experts; top-k 8; approximately 8192 tokens per rank.
- 33 QPs; 8 channels per SM; scale-out update interval 3.
- `--prefer-overlap-with-compute 1`; communication benchmarked independently.

**Measurement notes**

- Logical scale-out bandwidth includes local traffic and uses main communication kernel time, averaged across all ranks and two runs.
- Dispatch values are from the multiple-reductions-disabled runs.
- Combine modes transfer different data volumes; higher GB/s does not necessarily mean lower latency.

Use the [Legacy intranode benchmark](tests/legacy/test_intranode.py), [Legacy internode benchmark](tests/legacy/test_internode.py), [Legacy low-latency benchmark](tests/legacy/test_low_latency.py), and current [V2.5 benchmark](tests/ep/test_ep.py) for measurements. The EP benchmark reports communication and copy/reduction epilogues separately; published results must identify which timing is used and must not mix these measurements silently.

The Legacy internode benchmark replays the best dispatch and combine configurations to report each bond member's TX/RX traffic share through [tests/legacy/port_stats.py](tests/legacy/port_stats.py), including SNIC MAC-counter fallback when PHY byte counters are unavailable. These counters include **all port traffic** during the replay window, not only DeepEP payload. `--port-balance-tolerance` defaults to **2 percentage points** from equal share for load-sharing bonds. Use `--no-port-balance` on every node to disable replay/sampling. Sampling requires readable counters and an independent Gloo management interface; unavailable sampling is reported rather than treated as a bandwidth result.

## Quick Start

### Requirements

- Zhenwu 810 / 810E / M890, with a Linux environment matched to its SAIL SDK release.
- Python and a **PPU-enabled PyTorch** distribution compatible with that SDK.
- **T-Head SAIL SDK**, including HGCC and runtime libraries. HGCC is needed at runtime for JIT, not just when building the host extension.
- A **C++20** host compiler and HGCC toolchain. The build uses the bundled `fmt` headers.
- ICN Link for scale-up; a supported RDMA network/provider for scale-out unless the deployment is entirely ICN-connected.
- A communication backend as described below. RDMA builds also require the system verbs/provider development libraries, including `libmlx5`.
- `setuptools`, `wheel`, and `ninja` for source builds; benchmark utilities additionally use packages such as `numpy` and `nvtx`.

### Native and CUDA source trees

This repository contains native **HGGC/PPU sources**, compiled with HGCC, and its own runtime JIT. The native build does not depend on DeepJIT, NVIDIA GPUs, the CUDA toolkit, or NVIDIA NCCL packages. CUDA builds must use a separately prepared **external cudafy snapshot** and that snapshot's CUDA/NCCL toolchain; setting `DEEPEP_BUILD_TARGET` does not convert this source tree automatically.

In the native port, inherited names such as `torch.cuda`, `device='cuda'`, `NCCLCommHandle`, and `num_nvlink_ranks` refer to PPU device tensors, PCCL communicators, and ICN scale-up domains. They are API names, not requirements for NVIDIA hardware.

### Communication dependencies

| Required functionality | Dependencies |
| :--- | :--- |
| Legacy V1 with `DEEPEP_BACKEND=sailshmem` (default) | sailSHMEM headers, host library, and device library matched to the SAIL SDK |
| Legacy V1 with `DEEPEP_BACKEND=pccl_gin` | PCCL with GIN device APIs; no sailSHMEM dependency in this build |
| V2.5 buffers and `deep_ep.comm` | PCCL with GIN device APIs, regardless of the Legacy backend |
| Legacy sailSHMEM and V2.5 in the same wheel | Both sailSHMEM and GIN-capable PCCL |

The current build checks for **PCCL 2.2.0 or newer** (`PCCL_VERSION_CODE >= 2200`). The release must actually provide the `pcclGin`, `pcclDevComm`, and `pcclWindow` APIs. V2.5 is automatically included when a qualifying PCCL installation is found; otherwise a sailSHMEM build remains Legacy-only. An explicitly requested Legacy `pccl_gin` build fails if PCCL does not meet the requirement. V2.5 RDMA operations require PCCL GDAKI GIN; Engram requires FULL GIN rather than a RAIL-only communicator.

Install the SDK-matched sailSHMEM/PCCL distributions and initialize their library/toolchain environment first. The paths below illustrate dependency discovery; replace them with your installation locations:

```bash
export PPU_SDK=/path/to/PPU_SDK
export PPU_PATH="$PPU_SDK"
export SAILSHMEM_DIR=/path/to/sailshmem
export PCCL_HOME=/path/to/pccl
```

For an existing PCCL development build, source its environment instead of pointing `PCCL_HOME` at the source checkout:

```bash
source /path/to/pccl/envsetup.sh dev
```

This sets `PCCL_HOME` to the checkout's existing `build/` directory and adds its `bin/` and `lib/` directories to the environment; it does not build PCCL. That directory must already contain the compatible headers and `libpccl.so`.

`SAILSHMEM_DIR` is required for a source build selecting the sailSHMEM backend. `PCCL_HOME` is required when PCCL is not otherwise discoverable. Keep the appropriate library directories available at runtime. Legacy sailSHMEM JIT also needs its headers and device library at runtime; do not remove the dependency after installing the wheel. PyTorch and DeepEP must load the same PCCL shared library, and V2.5 requires an exact compile-time/runtime PCCL version match.

### Build and install

Build a wheel from the repository root, then install the generated artifact:

```bash
DEEPEP_BACKEND=sailshmem python setup.py bdist_wheel
python -m pip install --no-deps dist/deep_ep-*.whl
```

For a PCCL-only communication build, use `setup.py` directly; no sailSHMEM preparation is required:

```bash
DEEPEP_BACKEND=pccl_gin python setup.py bdist_wheel
python -m pip install --no-deps dist/deep_ep-*.whl
```

The default `DEEPEP_DISABLE_COMPAT_HEADER=0` preserves the existing behavior of force-including PyTorch's PPU compatibility header when present. For the current **SDK 2.3 / PyTorch 2.10** combination, set `DEEPEP_DISABLE_COMPAT_HEADER=1` before building either a wheel or an in-place extension.

Legacy heavyweight AOT kernels are **disabled by default** (`DEEPEP_DISABLE_AOT=1`), and execution defaults to JIT. To build both AOT and JIT implementations and explicitly use Legacy AOT:

```bash
DEEPEP_DISABLE_AOT=0 DEEPEP_BACKEND=sailshmem python setup.py bdist_wheel
python -m pip install --no-deps dist/deep_ep-*.whl
DEEPEP_USE_JIT=0 python tests/legacy/test_intranode.py --num-pernode 8
```

Building a wheel still compiles the host extension and device-side helpers; JIT does not make installation completely compilation-free. Before graph capture, warm up each required kernel configuration outside capture so compilation and loading have completed.

For in-place development:

```bash
python setup.py build_ext --inplace
```

Inspect the installed interfaces and Legacy backend:

```bash
python -c "import deep_ep; print('Version:', deep_ep.__version__); print('V2.5 available:', deep_ep._C.has_v25); print('Legacy backend:', deep_ep._C.get_compiled_backend())"
```

`deep_ep._C.has_v25` gates the V2.5 Python exports: Legacy-only wheels do not expose `EPBuffer`, `BucketBuffer`, `EngramBuffer`, `PPBuffer`, `BufferAllocator`, or `deep_ep.comm`. Selecting `DEEPEP_BACKEND` at runtime cannot change the backend compiled into the Legacy wheel. A mismatch is rejected. This variable does not select the V2.5 backend.

### Run examples and benchmarks

Run each test script **once per host**; the script spawns its PPU worker processes internally. In these scripts, `WORLD_SIZE` means the number of hosts and `RANK` means the host rank, not the final EP worker world size/rank.

Single-host examples on M890 (FP8 and MXFP4 require M890):

```bash
python tests/legacy/test_intranode.py --num-pernode 8 --num-tokens 16384 --hidden-size 7168 --num-experts 384 --num-topk 6 --quant-mode group
python tests/legacy/test_low_latency.py --num-pernode 8 --num-tokens 128 --hidden-size 7168 --num-experts 384 --num-topk 6 --allow-mnnvl --use-fp8 --quant-mode group --combine-quant-size 128
python tests/legacy/test_low_latency.py --num-pernode 8 --num-tokens 128 --hidden-size 7168 --num-experts 384 --num-topk 6 --allow-mnnvl --use-mxfp4
python tests/ep/test_ep.py --num-processes 8 --num-tokens 1024 --hidden 7168 --num-experts 384 --num-topk 6 --allow-hybrid-mode 0
```

For a two-host V2.5 hybrid benchmark, set `MASTER_ADDR` to the rendezvous host address and run the following on host 0 and host 1, respectively:

```bash
WORLD_SIZE=2 RANK=0 MASTER_PORT=8361 python tests/ep/test_ep.py --num-processes 8 --num-tokens 16384 --hidden 7168 --num-experts 384 --num-topk 6 --allow-hybrid-mode 1
WORLD_SIZE=2 RANK=1 MASTER_PORT=8361 python tests/ep/test_ep.py --num-processes 8 --num-tokens 16384 --hidden 7168 --num-experts 384 --num-topk 6 --allow-hybrid-mode 1
```

For the ICN-only non-hybrid table, run with `--allow-hybrid-mode 0` on a fully ICN-connected domain; changing this flag on an RDMA topology is not sufficient. The normal Legacy and V2.5 benchmarks exercise multiple data types; use their FP8 dispatch/BF16 combine results for the bandwidth tables above. The two low-latency commands select FP8 and MXFP4 dispatch, respectively; use the BF16 combine latency from the MXFP4 run. Legacy internode tests use the same host-level launch convention with `tests/legacy/test_internode.py` and `--num-pernode`. Use each script's `--help` for supported options.

Additional V2.5 tests cover [EP](tests/ep), [bucket collectives](tests/bucket), [Engram](tests/engram), [PP](tests/pp), [communication](tests/comm), and [allocation](tests/buffer):

```bash
python tests/bucket/test_all_gather.py
python tests/bucket/test_reduce_scatter.py
python tests/bucket/test_all_reduce.py
python tests/buffer/test_allocation.py
python tests/comm/test_barrier.py
python tests/ep/test_prefetch_weights.py
python tests/ep/test_reduce_grads.py
python tests/engram/test_engram.py
python tests/pp/test_pp.py
```

Weight-prefetch and gradient-reduction tests use a single ICN scale-up domain; PP tests require an RDMA-only group. `BucketBuffer` scheduling queries ICN bandwidth using `ppu-smi icn -s` and RDMA bandwidth using `ibstat` (from `infiniband-diags`). Construction requires positive bandwidth estimates even for a single-transport group; failed RDMA detection falls back to 25 GB/s, which is a scheduling estimate, not measured bandwidth.

### Distributed test shutdown

Legacy and V2.5 tests keep TCPStore in the node-zero parent until all workers
exit and every parent finishes reading the results. Existing Legacy commands are unchanged:
`WORLD_SIZE` / `RANK` identify nodes, with one test parent per node.
`DEEPEP_TEST_STORE_PORT` defaults to `MASTER_PORT + 1` (8362 if unset); use the same
free, reachable port on every node. `DEEPEP_TEST_EXIT_TIMEOUT` defaults to 300 seconds
for parent Store connection and cross-node teardown, not the test's total runtime.

The shared helper is [tests/distributed_test_utils.py](tests/distributed_test_utils.py). V2.5 scripts import `init_dist` and `spawn_with_store` directly from `distributed_test_utils`; it delegates initialization to [deep_ep/utils/envs.py](deep_ep/utils/envs.py) with the parent-managed Store. Legacy paths and their launch convention are unchanged.

**Optional: validate the test shutdown logic (for developers)**

[tests/test_distributed_launcher.py](tests/test_distributed_launcher.py) checks that TCPStore stays alive while workers
finish, and that worker failures or missing nodes are reported. It does not run
DeepEP communication kernels and is not a prerequisite for the tests above.

```bash
# Gloo: check normal/delayed exit, worker failure, and missing-node timeout
python tests/test_distributed_launcher.py
# NCCL: also exercise the torch heartbeat shutdown path; requires GPUs/PPUs
DEEPEP_LAUNCHER_TEST_BACKEND=nccl python tests/test_distributed_launcher.py
```

## Interfaces and Examples

Buffer construction is collective: all participating ranks must construct compatible buffers in the same order. The V2.5 examples use the native PPU-enabled PyTorch device API; inherited CUDA/NVLink identifiers retain their upstream spelling. Finish outstanding operations before destroying buffers or their communication groups.

### Buffer initialization

High-throughput and low-latency EP operations share a single `EPBuffer` interface. Initialize the buffer with MoE settings directly; SM and QP counts are estimated analytically and can be overridden per call. Choose hybrid or non-hybrid communication when constructing the buffer with `allow_hybrid_mode`; `num_experts` belongs to `dispatch`, not the constructor.

Create and reuse a buffer for each EP group. All ranks must agree on `num_max_tokens_per_rank`; choose a common capacity covering the intended training, prefill, and decoding batches. Use the same hybrid, reduction, and precision settings in size hints and buffer construction. The example below manages one EP group with the default settings. Finish outstanding operations before replacing its buffer.

V2.5 dispatch accepts BF16 inputs or pre-quantized FP8 `(data, scales)`. `use_fp8_dispatch=True` is a buffer-sizing setting, not automatic input quantization. These APIs do not expose Legacy INT8/MXFP4 or receive-hook options. Routing indices must use the compiled `deep_ep.topk_idx_t` (32 or 64 bits); router weights use FP32. Convert indices with `topk_idx = topk_idx.to(dtype=deep_ep.topk_idx_t)` before capturing any input-ready event or launching communication.

```python
import torch.distributed as dist
from typing import Optional

from deep_ep import EPBuffer

# Communication buffer (will allocate at runtime)
_buffer: Optional[EPBuffer] = None

# Number of SMs to use for communication kernels (will be set at buffer creation)
_num_comm_sms: int = 0


def get_buffer(group: dist.ProcessGroup,
               num_max_tokens_per_rank: int,
               hidden: int,
               num_topk: int,
               num_experts: int,
               use_fp8_dispatch: bool = False) -> EPBuffer:
    """Initialize or retrieve the EPBuffer for EP communication."""
    global _buffer, _num_comm_sms

    # Check if we can reuse the existing buffer
    required_bytes = EPBuffer.get_buffer_size_hint(
        group, num_max_tokens_per_rank, hidden,
        num_topk=num_topk, use_fp8_dispatch=use_fp8_dispatch,
    )
    if _buffer is not None and _buffer.group == group and _buffer.num_bytes >= required_bytes:
        _num_comm_sms = _buffer.get_theoretical_num_sms(num_experts, num_topk)
        return _buffer

    # Allocate a new buffer with MoE settings
    _buffer = EPBuffer(
        group,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        hidden=hidden,
        num_topk=num_topk,
        use_fp8_dispatch=use_fp8_dispatch,
    )

    # Estimate the SM count from the topology and communication volume
    # You may also specify `num_sms` manually in dispatch/combine calls to override
    _num_comm_sms = _buffer.get_theoretical_num_sms(num_experts, num_topk)

    return _buffer
```

### Example use in model training and inference

Training, inference prefilling, and inference decoding use the same `EPBuffer` dispatch and combine APIs. The example uses an expanded layout for grouped expert GEMMs and defers the forward epilogues until the framework waits for their results. Set `expert_alignment` to the grouped GEMM's token alignment; for DeepGEMM, use `deep_gemm.get_mk_alignment_for_contiguous_layout()`.

`do_cpu_sync=True` obtains exact output sizes and CPU-side expert counts, commonly used for training and prefill. Set it to `False` when using GPU-side receive counts, as in decoding: outputs are allocated to the configured capacity, and the expert GEMMs must use `handle.psum_num_recv_tokens_per_expert` to identify valid expert ranges. A new routing decision needs a fresh dispatch; decoding alone does not make an old routing handle reusable.

```python
import torch
from typing import Optional, Tuple, Union

from deep_ep import EPBuffer, EPHandle, EventHandle, EventOverlap


def dispatch_forward(x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                     topk_idx: torch.Tensor, topk_weights: torch.Tensor,
                     num_experts: int,
                     num_max_tokens_per_rank: int,
                     expert_alignment: int = 1,
                     do_cpu_sync: bool = True,
                     previous_event: Optional[EventHandle] = None) -> EventOverlap:
    """
    MoE dispatch: route tokens to the corresponding experts across all ranks.
    Supports both BF16 and FP8 (x as a tuple of [data, scale_factors]) inputs.
    Wait on the returned event to obtain the expanded tensors and routing handle.
    """
    global _buffer, _num_comm_sms

    return _buffer.dispatch(
        x,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        num_experts=num_experts,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        expert_alignment=expert_alignment,
        num_sms=_num_comm_sms,
        previous_event=previous_event,
        async_with_compute_stream=True,
        allocate_on_comm_stream=previous_event is not None,
        do_cpu_sync=do_cpu_sync,
        do_expand=True,
        do_zero_padding=True,
        use_tma_aligned_col_major_sf=True,
        defer_epilogue=True,
    )


def dispatch_backward(grad_recv_x: torch.Tensor,
                      grad_recv_topk_weights: torch.Tensor,
                      handle: EPHandle,
                      bias: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, EventOverlap]:
    """The backward pass of MoE dispatch is actually a combine."""
    global _buffer, _num_comm_sms

    combined_grad_x, combined_grad_topk_weights, event = _buffer.combine(
        grad_recv_x,
        handle=handle,
        bias=bias,
        topk_weights=grad_recv_topk_weights,
        num_sms=_num_comm_sms,
        async_with_compute_stream=True,
    )

    return combined_grad_x, combined_grad_topk_weights, event


def combine_forward(x: torch.Tensor,
                    handle: EPHandle,
                    bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = None,
                    previous_event: Optional[EventHandle] = None) -> EventOverlap:
    """MoE combine: reduce expert outputs back to their original ranks."""
    global _buffer, _num_comm_sms

    return _buffer.combine(
        x,
        handle=handle,
        bias=bias,
        num_sms=_num_comm_sms,
        previous_event=previous_event,
        async_with_compute_stream=True,
        allocate_on_comm_stream=previous_event is not None,
        defer_epilogue=True,
    )


def combine_backward(grad_combined_x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                     handle: EPHandle) -> \
        Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], EventOverlap]:
    """The backward pass of MoE combine is actually a dispatch."""
    global _buffer, _num_comm_sms

    grad_x, _, _, _, event = _buffer.dispatch(
        grad_combined_x,
        handle=handle,
        num_sms=_num_comm_sms,
        async_with_compute_stream=True,
        do_expand=True,
        do_zero_padding=True,
        use_tma_aligned_col_major_sf=True,
    )

    return grad_x, event
```

For communication-computation overlap, launch communication first and wait at the point where the expert computation needs its results:

```python
# Use do_cpu_sync=False for decoding with GPU-side expert counts
event = dispatch_forward(...)

# ... do some independent computation here ...

# Run the deferred dispatch epilogue and obtain its results
recv_x, _, recv_topk_weights, handle = event.current_stream_wait()

# ... run the expert GEMMs and apply recv_topk_weights to produce expert_output ...
event = combine_forward(expert_output, handle)

# ... do some independent computation here ...
combined_x, _ = event.current_stream_wait()
```

The expanded `recv_topk_weights` is one-dimensional, with one value per expert row. The expert computation applies these router weights before combine; combine sums the supplied expert outputs. Combine inputs must be BF16. `bias` can add the shared-expert output or residual during the combine epilogue.

Training saves the forward `handle` for `combine_backward` and `dispatch_backward`. The backward helpers above return tensors and an event; wait on that event before using the tensors. Cached dispatch replays the saved expanded layout without another receive-count CPU synchronization. Keep the original `topk_idx` unchanged until all uses of the handle finish.

### Deferred epilogues

Dispatch and combine accept `defer_epilogue=True` together with `async_with_compute_stream=True`. In this mode, the call returns an `EventOverlap` directly. Calling `.wait()` runs the deferred epilogue on the current stream and returns `(recv_x, recv_topk_idx, recv_topk_weights, handle)` for dispatch, or `(combined_x, combined_topk_weights)` for combine.

The returned result is produced by the first wait, so retain it for the following computation. Without other work to overlap, call `.wait()` immediately. `do_zero_padding=True` clears alignment gaps between experts; in the no-CPU-sync mode, it does not make unused output capacity valid data.

If independent computation is already queued before the communication call, capture the input-ready event with `_buffer.capture()` before enqueueing that computation and pass it as `previous_event`. The forward helpers set `allocate_on_comm_stream=True` in this case, as required by EP. The deferred epilogue still runs on the current stream at `.wait()`; this also allows a combine `bias` produced by the intervening computation to be consumed there.

### Bucket collectives (experimental)

`BucketBuffer` provides batched `all_gather`, `reduce_scatter`, and `all_reduce` for CP and DP workloads. In normal usage, inputs must reside in the bucket's own storage. Use `BufferAllocator` to plan tensors before creating the buffer. The plan's meta tensors become PPU device views into the buffer when it is constructed.

```python
import torch

from deep_ep import BufferAllocator, BucketBuffer

# group is an initialized CP or DP process group
allocation_plan = BufferAllocator()
x = allocation_plan.allocate((group.size(), 1024), torch.float32)
buffer = BucketBuffer(group, allocation_plan)

# Gather each rank's local shard into the registered tensor
x[group.rank()].fill_(group.rank())
gathered_x = buffer.all_gather(x[group.rank()]).wait()

# Reduce-scatter and all-reduce use FP32 tensors in the buffer
x.fill_(1)
shard = buffer.reduce_scatter(x).wait()
x.fill_(1)
reduced_x = buffer.all_reduce(x).wait()
```

All ranks must use the same allocation plan. Each collective also accepts a list of tensors, and `.wait()` returns the corresponding tensor or list of tensors. Results are views into the buffer; all-gather returns flattened views. Reduce-scatter and all-reduce accept FP32 inputs and sum contributions by default; use `scale` to scale the result. Reduce-scatter also supports `comm_precision="bf16"` for lower-precision communication while retaining FP32 input and output tensors.

To use tensors allocated outside the bucket, wrap the collective calls in a `buffer.session()`. The session manages temporary bucket storage and the required staging copies:

```python
with buffer.session():
    reduced_x = buffer.all_reduce(external_x).wait()
    # Consume or copy reduced_x before reusing the session storage
```

The ICN-only all-gather path also supports an external source with an explicitly supplied in-bucket `dsts`; use a session for general out-of-bucket inputs.

All three collectives support ICN, RDMA, and hybrid domains in the native port. ICN reductions use explicit peer reduction/broadcast through PCCL LSA rather than NVIDIA multimem instructions. All-gather uses copy-engine transfers with `num_sms=0`; PPU synchronization may fall back to a notify/wait kernel. Reduce-scatter and all-reduce use PPU SMs. See [the bucket tests](tests/bucket) and [allocation tests](tests/buffer/test_allocation.py) for examples, including registration with multiple communication groups.

### Expert load balancing

Dynamic expert replication spreads a heavily loaded expert's computation across additional GPUs. [MoonEP](https://github.com/MoonshotAI/MoonEP) explores online planning with dynamic redundant experts, weight prefetching, and gradient reduction. [UltraEP](https://github.com/Dots-Infra/UltraEP) ([paper](https://arxiv.org/abs/2606.04101)) plans replication and token rerouting from the current post-gating load, keeping expert replication within the NVLink domain. These works motivate the redundant-expert communication primitives exposed by `EPBuffer`.

- `lb_prefetch_weights(redundant_expert_weights, expert_weights, redundancy_mapping)` pushes original expert weights to the requested redundant slots before expert computation. It accepts one tensor or matching nonempty tensor sequences, so weights and quantization scales can be transferred together without dtype conversion.
- `lb_reduce_grads(redundant_expert_grads, expert_grads, redundancy_mapping)` reads the redundant experts' FP32 gradients over ICN in the native port and adds them into the original experts' gradients in place. Use the same mapping as the forward pass and initialize `expert_grads` with the local contribution, or zeros, before reduction.

The caller supplies the replication plan, reroutes tokens to the chosen expert instances, and manages the expert GEMMs. Both exchange operations are collective within each ICN scale-up domain: every rank in that domain must call them, including ranks with no assigned redundant slots. They run asynchronously on the communication stream and return an `EventOverlap`; call `.wait()` before consuming their results. `previous_event` can specify when the inputs are ready, and `num_sms=0` selects an analytical SM estimate.

Reserve redundant weight and gradient storage with `lb_allocation_plan_or_num_bytes`, using a `BufferAllocator` plan or an aligned byte count. This LB region is separate from the EP dispatch/combine buffer. The redundant tensors must reside in it; original expert weights and gradients can use ordinary PPU device allocations. Plans must have the same shapes and allocation order on every rank in the ICN scale-up domain.

`redundancy_mapping` must be a contiguous PPU device int32 tensor of shape `[num_nvlink_ranks, num_redundant_experts]`, with identical contents on every rank in the domain. Entry `[r, c]` assigns an expert to redundant slot `c` on domain-local rank `r`, or is `-1` for an unused slot. Expert IDs are `owner_rank * num_local_experts + local_expert_idx`, using domain-local rank indices. Assign replicas to peers; a rank's own experts must not appear in its redundant slots. Unused slots are skipped.

All weight and gradient tensors must be contiguous PPU device tensors. Weight tensors have leading dimension `num_local_experts` and redundant tensors `num_redundant_experts`; the trailing shapes may differ as long as each matching pair has the same byte count per expert, a multiple of `deep_ep.get_num_tma_alignment()` (32 bytes). All ranks in the domain must have the same `num_local_experts`. Gradient reduction takes two-dimensional FP32 tensors; flatten each expert's parameters into a row with the same byte alignment.

```python
import torch

from deep_ep import BufferAllocator, EPBuffer

# Use the same plan on every rank; each example expert row is 1024 elements
lb_plan = BufferAllocator()
redundant_weights = lb_plan.allocate((num_redundant_experts, 1024), torch.bfloat16)
redundant_grads = lb_plan.allocate((num_redundant_experts, 1024), torch.float32)
buffer = EPBuffer(
    group,
    num_max_tokens_per_rank=num_max_tokens_per_rank,
    hidden=hidden,
    num_topk=num_topk,
    lb_allocation_plan_or_num_bytes=lb_plan,
)

# expert_weights: contiguous PPU device BF16 [num_local_experts, 1024]
# redundancy_mapping: supplied by the caller's replication planner
weights_ready = buffer.lb_prefetch_weights(
    redundant_weights, expert_weights, redundancy_mapping,
)
# ... independent computation can overlap the exchange ...
weights_ready.wait()
# ... run expert computation using the prefetched weights ...

# After backward has written redundant_grads and the local expert_grads:
grads_ready = buffer.lb_reduce_grads(
    redundant_grads, expert_grads, redundancy_mapping,
)
# ... independent backward computation can overlap the reduction ...
grads_ready.wait()
# expert_grads now includes contributions from all redundant instances
```

Keep the mapping and tensor storage valid until the corresponding exchange finishes. If redundant storage is reused across layers or microbatches, restore the required weights before backward computation and finish gradient reduction before reusing its inputs. Reduction does not clear redundant gradients; overwrite or zero them before the next accumulation. See [weight prefetch tests](tests/ep/test_prefetch_weights.py) and [gradient reduction tests](tests/ep/test_reduce_grads.py) for complete allocation and correctness examples.

### Engram (experimental)

`EngramBuffer` provides multi-layer fetches over RDMA. Use `get_storage_size_hint` and `get_theoretical_config` to size the buffer and its QPs, then `set_config` and `write` to populate the layer tables.

Select PPU or host RDMA storage with `use_cpu_rdma_storage`. Host storage reserves a contiguous device-visible virtual address range, imports each rank's allocation FD, and registers GIN-only storage windows; it requires matching PCCL/SDK support. Engram requires FULL GIN; RAIL-only communicators and `EP_DISABLE_GIN=1` are unsupported. `allow_hybrid_mode` retains logical-domain query semantics; it does not enable the old hybrid storage protocol. The Engram test's `--remote-node-only` option restricts all valid requests to another node, while `--test-boundaries` covers request tails, invalid indices, scale layouts, and pre-warmed Graph replay.

`fetch(indices)` takes an int32 tensor of shape `[num_layers, num_tokens, num_entries_per_token]` and returns one completion hook per layer. Call the corresponding hook before using that layer's fetched data. See [Engram tests](tests/engram/test_engram.py) for BF16/FP8, PPU/host storage, remote-node, boundary, and Graph examples.

### Pipeline parallelism (experimental)

`PPBuffer` provides `send(x, dst_rank_idx)` and `recv(x, src_rank_idx)` between adjacent ranks in an RDMA-only pipeline ring. Set `num_max_tensor_bytes` and `num_max_inflight_tensors` at construction to reserve the send/recv slots. Inputs and outputs must be contiguous PPU device tensors with 32-byte-aligned pointers and sizes. Both methods accept `num_sms`; the default `None` selects all device SMs, not a zero-SM path. See [PP tests](tests/pp/test_pp.py) for usage.

The following Legacy snippets assume an initialized EP process group `group`, BF16 PPU token tensor `x` with shape `[num_tokens, hidden]`, expert indices `topk_idx` with dtype `torch.int64`, and FP32 weights `topk_weights`, both shaped `[num_tokens, num_topk]`. `num_experts` is the total expert count, and experts must be evenly partitioned across the group.

### Legacy V1: training and inference prefilling

Size a normal buffer for both dispatch and combine. For the EP8/EP16/EP32/EP64 examples, the following includes both rank-based internode and platform-aware intranode recommendations:

```python
from deep_ep import Buffer

num_ranks = group.size()
hidden = x.shape[1]
hidden_bytes = hidden * x.element_size()
configs = [
    Buffer.get_dispatch_config(num_ranks),
    Buffer.get_combine_config(num_ranks),
    Buffer.get_intranode_dispatch_config(num_ranks, hidden, 'bf16'),
    Buffer.get_intranode_combine_config(num_ranks, hidden),
]

buffer = Buffer(
    group,
    num_nvl_bytes=max(c.get_nvl_buffer_size_hint(hidden_bytes, num_ranks) for c in configs),
    num_rdma_bytes=max(c.get_rdma_buffer_size_hint(hidden_bytes, num_ranks) for c in configs),
    num_qps_per_rank=max(12, Buffer.num_sms // 2),
)

num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, _ = \
    buffer.get_dispatch_layout(topk_idx, num_experts)

recv_x, recv_topk_idx, recv_topk_weights, recv_counts, handle, event = buffer.dispatch(
    x,
    num_tokens_per_rank=num_tokens_per_rank,
    num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
    num_tokens_per_expert=num_tokens_per_expert,
    is_token_in_rank=is_token_in_rank,
    topk_idx=topk_idx,
    topk_weights=topk_weights,
    async_finish=True,
)
event.current_stream_wait()
```

`recv_counts` is the CPU list of aligned token counts per local expert. `recv_topk_idx` identifies the local expert selections. The model's expert stage must produce a BF16 `expert_output` in the received token layout, aggregating and weighting local expert contributions as required by the model. **Normal combine adds token contributions; its `topk_weights` argument reduces weight metadata, not a request to multiply expert outputs by gating weights.**

```python
combined_x, combined_topk_weights, event = buffer.combine(
    expert_output,
    handle=handle,
    topk_weights=recv_topk_weights,
    async_finish=True,
)
event.current_stream_wait()
```

For normal training, the communication part of dispatch backward is `combine(grad_recv_x, handle, topk_weights=grad_recv_topk_weights)`. The communication part of combine backward is a cached `dispatch(grad_combined_x, handle=handle)`. Cached Legacy dispatch still returns six values, but does not return a new routing handle; preserve the original handle. Autograd integration and the expert computation are the caller's responsibility.

If a custom `Config` or SM count is used, include it when calculating buffer sizes. Configure ICN-domain overrides before calling any size hints.

### Legacy V1: inference decoding and PPU quantization

Use a separate low-latency buffer with a capacity shared by all ranks. Here, `x` is a small decoding batch, such as 32 tokens, and must fit within `num_max_dispatch_tokens_per_rank`:

```python
from deep_ep import Buffer

num_max_dispatch_tokens_per_rank = 128
num_rdma_bytes = Buffer.get_low_latency_rdma_size_hint(
    num_max_dispatch_tokens_per_rank, x.shape[1], group.size(), num_experts,
)
ll_buffer = Buffer(
    group,
    num_rdma_bytes=num_rdma_bytes,
    low_latency_mode=True,
    num_qps_per_rank=num_experts // group.size(),
)

recv_x, recv_count, ll_handle, _, recv_hook = ll_buffer.low_latency_dispatch(
    x,
    topk_idx,
    num_max_dispatch_tokens_per_rank,
    num_experts,
    async_finish=False,
    return_recv_hook=True,
)
recv_hook()
```

The BF16 `recv_x` layout is `[num_local_experts, group.size() * capacity, hidden]`; only the token ranges indicated by the device-side `recv_count` are valid. The model produces BF16 `expert_output` in that packed layout. Low-latency combine, unlike normal combine, **applies the original gating weights**:

```python
combined_x, _, recv_hook = ll_buffer.low_latency_combine(
    expert_output,
    topk_idx,
    topk_weights,
    ll_handle,
    async_finish=False,
    return_recv_hook=True,
)
recv_hook()
```

A receive hook must run before consuming the received result. Alternatively, use `return_recv_hook=False, async_finish=True` and wait on the returned event. Do not combine hook mode with event waiting as if they were the same protocol. Low-latency results reuse double-buffered storage; do not retain more than two outstanding result sets.

PPU quantization options extend the upstream low-latency API:

| Operation | Options | Constraints |
| :---: | :---: | :---: |
| Dispatch INT8 | `use_int8=True`, `quant_size=128` or `quant_size=hidden` | Supported PPU families; returns `(data, scales)` |
| Dispatch FP8 | `use_fp8=True`, `quant_size=128` or `quant_size=hidden` | M890; channel-wise FP8 cannot use `use_ue8m0=True` |
| Dispatch MXFP4 | `use_mxfp4=True`, `quant_size=32`, optional `mxfp4_scale_row_major` | M890; packed data and UE8M0 scales; `round_scale` and `use_ue8m0` are enabled automatically |
| Combine INT8/FP8 | `use_int8=True` or `use_fp8=True`, `quant_size=128`, `512`, or `hidden` | Input/output remain BF16; FP8 requires M890 |

Choose one quantized format at a time, and use a GEMM/dequantization implementation compatible with the returned scale layout. SBO additionally uses `overlap=True`, `packed_recv_count`, `comp_signal`, `block_m`, and `threshold` to coordinate GEMM completion with combine send; it is not enabled by merely setting an async flag.

## Environment Variables

Set variables before importing/initializing DeepEP or launching the relevant kernels. Layout/protocol settings must agree across ranks. Some settings are cached on first use, so changing them inside a running process is not a supported way to switch modes.

### General and V2.5 runtime controls

| Variable | Default | Description |
| :---: | :---: | :---: |
| `EP_BUFFER_DEBUG` | Unset | Buffer, topology, SM-estimation, and backend debug output; leave unset to disable all diagnostics, since Python checks also treat the string `"0"` as enabled |
| `EP_SUPPRESS_PCCL_CHECK` | `1` | Skip the runtime PCCL library consistency check; set `0` to enable it. Does not bypass the device-communicator version check |
| `EP_REUSE_NCCL_COMM` | `0` | Reuse PyTorch's `_comm_ptr` only when its PCCL ABI is confirmed; otherwise create a DeepEP-managed communicator. The inherited variable name still says NCCL |
| `EP_AVOID_RECORD_STREAM` | `0` | Retain EP/bucket tensors in the completion event instead of calling `record_stream`; keep the event alive until communication completes |
| `EP_NIC_NAME` | `mlx5_bond_1` | NIC used by bandwidth/capability queries; not a universal transport NIC selector |
| `EP_DEFAULT_RDMA_SL` | Unset | Default GIN traffic class/service level when the buffer's `sl_idx` is not supplied |
| `EP_OVERRIDE_RDMA_SL` | Unset | Override both `EP_DEFAULT_RDMA_SL` and the buffer's `sl_idx` |
| `EP_DISABLE_GIN` | `0` | Disable GIN initialization for ICN-only use; RDMA and Engram storage require GIN, and this flag does not select another backend |
| `EP_GIN_GDAKI_DEBUG` | `0` | Compile debug instrumentation from PCCL GIN device headers |
| `EP_ELASTIC_SCALEOUT_UPDATE_INTERVAL` | `3` | PPU V2.5 hybrid dispatch update batching; supported values: `1`, `2`, `3`, `4`, `6`, `8`, `10`; inherited variable name is unchanged |
| `EP_DISABLE_BARRIER_PROFILING` | `0` | Disable barrier-based communication profiling in benchmark utilities |
| `EP_USE_NVIDIA_TOOLS` | `0` | Inherited test-profiler flag: skip internal profiling when using external tools; reported internal timings are placeholders while enabled |

The profiling flags affect `bench_kineto` in [deep_ep/utils/testing.py](deep_ep/utils/testing.py), not production communication.

Communication-library-specific NIC/provider settings are configured in sailSHMEM/PCCL, not by the benchmark query variable alone.

### Legacy PPU runtime and tuning controls

| Variable | Default | Description |
| :---: | :---: | :---: |
| `DEEPEP_BACKEND` | Compiled backend | `sailshmem` or `pccl_gin`; overrides the `Buffer(backend=...)` argument, but must match the wheel |
| `DEEPEP_USE_JIT` | `1` | Select Legacy JIT; `0` selects AOT only if it was included at build time |
| `DEEPEP_DISABLE_NETWORK` | `0` | Skip Legacy sailSHMEM network initialization for an ICN-only deployment; cannot make RDMA traffic work without a network |
| `DEEPEP_NUM_MAX_ICN_PEERS` | Detected device count | Override ICN-domain sizing; cross-host intranode mode requires a value equal to the EP group size, at most `64`, with full peer reachability |
| `DEEPEP_NUM_QPS` | Derived | Legacy PCCL GIN context count; Python defaults to `max(num_qps_per_rank // 4, 4)` |
| `DEEPEP_PLATFORM` | Auto-detected | Intranode tuning profile: `810`, `810e`, `890L`, `890P`, or `default` |
| `DEEPEP_TIMEOUT_SECONDS` | Unset | Legacy timeout override in seconds; takes precedence over `Buffer.set_timeout_seconds`; `-1` disables supported dispatch/combine timeouts |
| `DEEPEP_DESYNC_BARRIER` | `0` | Add Legacy low-latency barriers for benchmark synchronization |
| `DEEPEP_USE_DIRECT` | `0` | ICN-only low-latency direct dispatch; affects buffer layout and must be set before size hints/construction on every rank |
| `DEEPEP_DIRECT_ALL_WARPS_SEND` | `0` | Increase send participation in the direct path |
| `DEEPEP_DISPATCH_TOKEN_BALANCED` | Auto (`1` for ICN-only, `0` otherwise) | Token-balanced low-latency dispatch scheduling; set `1` or `0` to override |
| `DEEPEP_COMBINE_TOKEN_BALANCED` | `0` | Token-balanced low-latency combine scheduling |
| `DEEPEP_COMBINE_NUM_SMS` / `DEEPEP_COMBINE_NUM_WARPS` | `0` (automatic) | Override supported low-latency combine launch geometry; values must satisfy kernel constraints |
| `DEEPEP_COMBINE_TOPK_FALLBACK` | `0` | Force dynamic TopK for AOT combine comparison/debugging |
| `DEEPEP_COMBINE_QUANT_TYPE` | Unset | Override low-latency combine communication type: `bf16`, `int8`, or `fp8` |
| `DEEPEP_COMBINE_QUANT_SIZE` | Unset | Override low-latency combine quantization size: `128` or `512` |
| `DEEPEP_PROFILER_ENABLE` | `0` | Enable Legacy low-latency kernel-stage profiler setup |
| `DEEPEP_DISABLE_HGTX` | `0` | Disable HGTX tracing |
| `DEEPEP_DISPATCH_DISPERSE` / `DEEPEP_DISABLE_SUB_DISPATCH` | `0` | Legacy launch-distribution/sub-dispatch diagnostic controls |

`DEEPEP_USE_DIRECT` is a Legacy optimization, not the V2.5 mode switch. Use `EPBuffer(allow_hybrid_mode=False)` for V2.5 non-hybrid communication. V2.5 timeouts are constructor options (`num_cpu_timeout_secs`, `num_gpu_timeout_secs`), not `DEEPEP_TIMEOUT_SECONDS`.

### JIT controls

| Variable | Default | Description |
| :---: | :---: | :---: |
| `EP_JIT_CACHE_DIR` | `$HOME/.deep_ep` | Compiled-kernel cache root; artifacts live in its `cache` subdirectory |
| `EP_JIT_HGCC_COMPILER` | SDK `bin/hgcc` | Override the PPU JIT compiler executable |
| `EP_JIT_CPP_STANDARD` | `20` | C++ language standard for HGCC JIT compilation; C++20 or newer is required |
| `EP_JIT_EXTRA_FLAGS` | Unset | Append HGCC compilation flags |
| `EP_LIBRARY_ROOT_DIR` | Installed `deep_ep` directory | Override the library root used to find JIT headers |
| `EP_JIT_DEBUG` | `0` | Enable compiler commands, resource information, line information, and saved intermediates |
| `EP_JIT_PRINT_COMPILER_COMMAND` | `0` | Print compilation commands |
| `EP_JIT_PTXAS_VERBOSE` | `0` | Request HGCC resource information; retains the inherited variable name |
| `EP_JIT_PTXAS_CHECK` | `0` | Request/check local-memory diagnostics where supported |
| `EP_JIT_WITH_LINEINFO` | `0` | Include profiling line information |
| `EP_JIT_SAVE_TEMPS` | `0` | Keep compiler intermediates |
| `EP_JIT_DUMP_ISA` | `0` | Disassemble PPU kernel binaries into ISA output |

The PPU JIT compiler is HGCC, using the native `EP_JIT_*` controls above rather than DeepJIT's `DJ_JIT_*` fallbacks. Top-k index encoding must agree with the installed extension's `topk_idx_t`; a mismatched runtime `EP_NUM_TOPK_IDX_BITS` is rejected. Rebuild the extension to change the ABI rather than changing only the JIT setting.

### Build and dependency controls

| Variable | Default | Description |
| :---: | :---: | :---: |
| `PPU_SDK` | Required in SDK build mode | SAIL SDK root; also preferred for runtime SDK discovery |
| `PPU_PATH` | Runtime auto-detection if unset | Alternate SDK discovery path; does not replace `PPU_SDK` in the default source-build mode |
| `SAILSHMEM_DIR` | Required for sailSHMEM source builds | sailSHMEM root; also used for Legacy JIT dependency lookup |
| `PCCL_HOME` | Auto-detected if possible | PCCL root used by build probing and runtime discovery |
| `EP_PCCL_ROOT_DIR` | Auto-detected if possible | Explicit PCCL root for package/runtime discovery |
| `DEEPEP_BACKEND` | `sailshmem` | Compile exactly one Legacy communication backend |
| `DEEPEP_DISABLE_AOT` | `1` | Exclude heavyweight Legacy AOT dispatch/combine instantiations and force runtime JIT |
| `DEEPEP_DISABLE_COMPAT_HEADER` | `0` | Preserve PyTorch PPU compat-header force-include when present; set `1` to disable it for the current SDK 2.3 / PyTorch 2.10 build |
| `EP_NUM_TOPK_IDX_BITS` | `64` | Build-time V2.5 routing-index ABI (`32` or `64`); use `deep_ep.topk_idx_t`. Changing it requires rebuilding; Legacy indices remain `torch.int64` |
| `DEEPEP_PPU_ARCHS` | `ppu001,ppu0015` | HGCC build targets: `ppu001`, `ppu0015`, or both; select the SDK target matching the deployment |
| `DEEPEP_MULTI_ARCH_COMPILE` | Derived from targets | If explicitly set, must be `1` for both targets and `0` for a single target |
| `DEEPEP_BUILD_MODE` | `sdk` | SDK build uses `PPU_SDK`; non-SDK build uses `OUTPUT_DIR` |
| `DEEPEP_RELEASE` / `DEEPEP_STRIP` | `1` | Release/path-remapping controls; `DEEPEP_RELEASE` takes precedence |
| `DISABLE_AGGRESSIVE_PTX_INSTRS` | `1` | Disable unsupported aggressive cache-hint instructions in Legacy AOT; PPU JIT also disables them |

For a platform-specific build, use the target identifiers from the SDK/build environment matching your 810, 810E, or M890 deployment. These build variables take SDK target identifiers, not product model names; keep their settings consistent.

The build captures `EP_JIT_CACHE_DIR`, `EP_JIT_PRINT_COMPILER_COMMAND`, `EP_JIT_CPP_STANDARD`, `EP_NUM_TOPK_IDX_BITS`, `EP_PCCL_ROOT_DIR`, `EP_DEFAULT_RDMA_SL`, and `EP_OVERRIDE_RDMA_SL` as persistent package defaults. At import time, current environment values take precedence over these defaults, but cannot change the compiled routing-index ABI.

## Network Configurations

Use a supported RDMA provider matched to the SDK and communication library. Validate InfiniBand or RoCE configurations on the actual deployment; upstream InfiniBand coverage is not a claim of validation for every PPU/provider combination. The Legacy sailSHMEM provider release scope is described in [docs/provider-scope.md](docs/provider-scope.md).

### Traffic isolation

InfiniBand supports traffic isolation through Virtual Lanes (VL). Segregate expert-parallel and other workloads where the fabric supports it. For V2.5, the service-level precedence is `EP_OVERRIDE_RDMA_SL` > buffer `sl_idx` > `EP_DEFAULT_RDMA_SL` > PCCL's default. The fabric's SL-to-VL mapping determines the virtual lane.

### Adaptive routing and congestion control

Adaptive routing can distribute traffic across InfiniBand paths but may add latency; validate it for the fabric and workload. For maximum-bandwidth workloads, disabling congestion control can be evaluated after validating the fabric configuration. If congestion is unavoidable, consider lower-priority virtual lanes. DeepEP does not configure congestion control on the fabric.

### PCI atomic mode

If supported by the target NIC, the following command configures `PCI_ATOMIC_MODE` to improve RDMA atomic operation performance:

```bash
# Replace mlx5_0 with the target NIC
sudo mlxconfig -y -d mlx5_0 set PCI_ATOMIC_MODE=4
```

## Acknowledgement

DeepEP-for-sail is inspired by the DeepSeek DeepEP project. Thanks and respect to the developers!

Upstream DeepEP's V2.5 design builds on the [NCCL](https://github.com/nvidia/nccl) Gin backend; this native port uses PCCL GIN. Thanks to [@sjeaugey](https://github.com/sjeaugey), [@pakmarkthub](https://github.com/pakmarkthub), [@sb17v](https://github.com/sb17v), [@xiaofanl-nvidia](https://github.com/xiaofanl-nvidia), and the NCCL team for their support!

We also acknowledge [MoonEP](https://github.com/MoonshotAI/MoonEP) and [UltraEP](https://github.com/Dots-Infra/UltraEP) for their work on dynamic expert replication and the weight/gradient exchange that supports expert load balancing.

## Contributing and Compliance

Follow [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution workflow and DCO sign-off requirements. Keep changes focused, preserve existing copyright and attribution notices, including those from DeepSeek, and follow the licenses applicable to dependencies and third-party files. Report only builds and tests actually performed, and state validation limitations explicitly. The current V2.5 API and test paths are documented above.

## License

This code repository is released under [the MIT License](LICENSE). Preserve the T-Head and DeepSeek copyright and permission notices when redistributing copies or substantial portions of the software. Dependencies and third-party files remain subject to their own licenses.

## Citation

```bibtex
@misc{deepep2025,
      title={DeepEP: an efficient expert-parallel communication library},
      author={Chenggang Zhao and Shangyan Zhou and Liyue Zhang and Chengqi Deng and Zhean Xu and Yuxuan Liu and Kuai Yu and Jiashi Li and Liang Zhao},
      year={2025},
      publisher = {GitHub},
      howpublished = {\url{https://github.com/deepseek-ai/DeepEP}},
}
```
