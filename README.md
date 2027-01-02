# DeepEP-for-sail

## Overview

This repository is a PPU-oriented fork of DeepEP.

[DeepEP](https://github.com/deepseek-ai/DeepEP) (DeepEveryParallel) is a high-performance communication library for modern machine learning training and inference. It focuses on expert parallelism (EP), providing high-throughput and low-latency all-to-all kernels for Mixture-of-Experts (MoE) dispatch and combine, with low-precision communication and communication-computation overlap.

DeepEP-for-sail adapts these capabilities to T-Head PPU hardware, ICN Link, the SAIL SDK toolchain, and sailSHMEM/PCCL communication backends. It maintains both **Legacy V1** (`Buffer`) and **V2** (`ElasticBuffer`) interfaces in the same package. PPU-specific extensions include additional quantization formats, larger ICN communication domains, platform-aware tuning, and decoding optimizations.

## Features and Optimizations

### Capabilities

- **Expert-parallel communication**: high-throughput dispatch/combine for training and inference prefilling, and low-latency communication for inference decoding.
- **Low-precision communication**: BF16 and FP8 dispatch paths, subject to hardware support, with BF16 expert outputs and reduction.
- **Communication-computation overlap**: asynchronous operations, stream events, cached routing handles, and graph-compatible execution after warmup.
- **V2 unified interface**: `ElasticBuffer` serves both throughput-oriented and latency-oriented EP workloads, with hybrid and non-hybrid modes, analytical SM/QP recommendations, and an optional expert-expanded GEMM layout.
- **Experimental V2 primitives**: Engram remote-memory fetch, pipeline-parallel send/receive, and all-gather building blocks are retained. Their availability and performance on a particular PPU deployment should be validated separately; upstream zero-SM results are not PPU benchmark claims.

### PPU-specific extensions

- **Communication backend**
  - **Legacy V1**: build-time choice of `sailshmem` or `pccl_gin`.
  - **V2**: PCCL GIN, independently of the selected Legacy backend.
- **Kernel compilation**
  - **Legacy V1**: AOT and JIT implementations; JIT is the current default.
  - **V2**: runtime JIT through HGCC.
- **Scale-up communication**
  - **Legacy V1**: ICN Link; up to 16 participating PPUs per host, and ICN-only domains spanning up to 64 PPUs through ICN Switch.
  - **V2**: ICN scale-up and PCCL-managed scale-out domains; hybrid hierarchical forwarding or non-hybrid direct communication.
- **Quantization extensions**
  - **Legacy V1**: INT8/FP8/MXFP4 dispatch and INT8/FP8 low-latency combine, depending on the platform and mode.
  - **V2**: BF16 or pre-quantized FP8 dispatch; BF16 combine.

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

These are hardware capabilities, not a promise that every API supports every format. In particular, V2 currently accepts BF16 or FP8 dispatch inputs, not the Legacy INT8/MXFP4 extensions. BF16 is the common baseline across platforms.

- **Intranode/scale-up** communication uses ICN Link.
- **Internode/scale-out** deployments can use Mellanox CX6/CX7 RDMA NICs, Alibaba Cloud EIC, or T-HEAD SNIC, with a compatible communication-library/provider release.
- **M890 ICN-only supernodes** can span multiple hosts through ICN Switch. For Legacy, set `DEEPEP_NUM_MAX_ICN_PEERS` to the EP group size before sizing and constructing buffers when treating such a group as one intranode domain. All ranks must use the same setting, and every peer must be ICN/P2P-reachable.

## Performance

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

Use the [Legacy intranode benchmark](tests/legacy/test_intranode.py), [Legacy internode benchmark](tests/legacy/test_internode.py), [Legacy low-latency benchmark](tests/legacy/test_low_latency.py), and [V2 benchmark](tests/elastic/test_ep.py) for measurements. The V2 benchmark reports communication and copy/reduction epilogues separately; published results must identify which timing is used and must not mix these measurements silently.

## Quick Start

### Requirements

- Zhenwu 810 / 810E / M890, with a Linux environment matched to its SAIL SDK release.
- Python and a **PPU-enabled PyTorch** distribution compatible with that SDK.
- **T-Head SAIL SDK**, including HGCC and runtime libraries. HGCC is needed at runtime for JIT, not just when building the host extension.
- ICN Link for scale-up; a supported RDMA network/provider for scale-out unless the deployment is entirely ICN-connected.
- A communication backend as described below. RDMA builds also require the system verbs/provider development libraries, including `libmlx5`.
- `setuptools`, `wheel`, and `ninja` for source builds; benchmark utilities additionally use packages such as `numpy` and `nvtx`.

### Communication dependencies

| Required functionality | Dependencies |
| :--- | :--- |
| Legacy V1 with `DEEPEP_BACKEND=sailshmem` (default) | sailSHMEM headers, host library, and device library matched to the SAIL SDK |
| Legacy V1 with `DEEPEP_BACKEND=pccl_gin` | PCCL with GIN device APIs; no sailSHMEM dependency in this build |
| V2 `ElasticBuffer` | PCCL with GIN device APIs, regardless of the Legacy backend |
| Legacy sailSHMEM and V2 in the same wheel | Both sailSHMEM and GIN-capable PCCL |

The current build checks for **PCCL 2.2.0 or newer** (`PCCL_VERSION_CODE >= 2200`). The release must actually provide the `pcclGin`, `pcclDevComm`, and `pcclWindow` APIs. V2 is automatically included when a qualifying PCCL installation is found; otherwise a sailSHMEM build remains Legacy-only. An explicitly requested Legacy `pccl_gin` build fails if PCCL does not meet the requirement.

Install the SDK-matched sailSHMEM/PCCL distributions and initialize their library/toolchain environment first. The paths below illustrate dependency discovery; replace them with your installation locations:

```bash
export PPU_SDK=/path/to/PPU_SDK
export PPU_PATH="$PPU_SDK"
export SAILSHMEM_DIR=/path/to/sailshmem
export PCCL_HOME=/path/to/pccl
```

`SAILSHMEM_DIR` is required for a source build selecting the sailSHMEM backend. `PCCL_HOME` is required when PCCL is not otherwise discoverable. Keep the appropriate library directories available at runtime. Legacy sailSHMEM JIT also needs its headers and device library at runtime; do not remove the dependency after installing the wheel.

### Build and install

Build a wheel from the repository root, then install the generated artifact:

```bash
DEEPEP_BACKEND=sailshmem python setup.py bdist_wheel
python -m pip install --no-deps dist/deep_ep-*.whl
```

For a PCCL-only communication build, use `setup.py` directly; this does not require the installer script's sailSHMEM preparation:
Legacy and elastic tests keep TCPStore in the node-zero parent until all workers
exit and every parent finishes reading the results. Existing commands are unchanged:
`WORLD_SIZE` / `RANK` identify nodes, with one test parent per node.
`DEEPEP_TEST_STORE_PORT` defaults to `MASTER_PORT + 1` (8362 if unset); use the same
free, reachable port on every node. `DEEPEP_TEST_EXIT_TIMEOUT` defaults to 300 seconds
for parent Store connection and cross-node teardown, not the test's total runtime.

**Optional: validate the test shutdown logic (for developers)**

`tests/test_distributed_launcher.py` checks that TCPStore stays alive while workers
finish, and that worker failures or missing nodes are reported. It does not run
DeepEP communication kernels and is not a prerequisite for the tests above.

```bash
# Gloo: check normal/delayed exit, worker failure, and missing-node timeout
python tests/test_distributed_launcher.py
# NCCL: also exercise the torch heartbeat shutdown path; requires GPUs/PPUs
DEEPEP_LAUNCHER_TEST_BACKEND=nccl python tests/test_distributed_launcher.py
```

### Installation

```bash
DEEPEP_BACKEND=pccl_gin python setup.py bdist_wheel
python -m pip install --no-deps dist/deep_ep-*.whl
```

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
python -c "import deep_ep; print('V2 available:', hasattr(deep_ep, 'ElasticBuffer')); print('Legacy backend:', deep_ep._C.get_compiled_backend())"
```

Selecting `DEEPEP_BACKEND` at runtime cannot change the backend compiled into the Legacy wheel. A mismatch is rejected. This variable does not select the V2 backend.

### Run examples and benchmarks

Run each test script **once per host**; the script spawns its PPU worker processes internally. In these scripts, `WORLD_SIZE` means the number of hosts and `RANK` means the host rank, not the final EP worker world size/rank.

Single-host examples on M890 (FP8 and MXFP4 require M890):

```bash
python tests/legacy/test_intranode.py --num-pernode 8 --num-tokens 16384 --hidden-size 7168 --num-experts 384 --num-topk 6 --quant-mode group
python tests/legacy/test_low_latency.py --num-pernode 8 --num-tokens 128 --hidden-size 7168 --num-experts 384 --num-topk 6 --allow-mnnvl --use-fp8 --quant-mode group --combine-quant-size 128
python tests/legacy/test_low_latency.py --num-pernode 8 --num-tokens 128 --hidden-size 7168 --num-experts 384 --num-topk 6 --allow-mnnvl --use-mxfp4
python tests/elastic/test_ep.py --num-processes 8 --num-tokens 1024 --hidden 7168 --num-experts 384 --num-topk 6 --allow-hybrid-mode 0
```

For a two-host V2 hybrid benchmark, set `MASTER_ADDR` to the rendezvous host address and run the following on host 0 and host 1, respectively:

```bash
WORLD_SIZE=2 RANK=0 MASTER_PORT=8361 python tests/elastic/test_ep.py --num-processes 8 --num-tokens 16384 --hidden 7168 --num-experts 384 --num-topk 6 --allow-hybrid-mode 1
WORLD_SIZE=2 RANK=1 MASTER_PORT=8361 python tests/elastic/test_ep.py --num-processes 8 --num-tokens 16384 --hidden 7168 --num-experts 384 --num-topk 6 --allow-hybrid-mode 1
```

For the ICN-only non-hybrid table, run with `--allow-hybrid-mode 0` on a fully ICN-connected domain; changing this flag on an RDMA topology is not sufficient. The normal Legacy and V2 benchmarks exercise multiple data types; use their FP8 dispatch/BF16 combine results for the bandwidth tables above. The two low-latency commands select FP8 and MXFP4 dispatch, respectively; use the BF16 combine latency from the MXFP4 run. Legacy internode tests use the same host-level launch convention with `tests/legacy/test_internode.py` and `--num-pernode`. Use each script's `--help` for supported options.

## Interfaces and Examples

The snippets assume an initialized EP process group `group`, BF16 PPU token tensor `x` with shape `[num_tokens, hidden]`, expert indices `topk_idx`, and FP32 weights `topk_weights`, both shaped `[num_tokens, num_topk]`. `num_experts` is the total expert count, and experts must be evenly partitioned across the group. Buffer construction is collective: all participating ranks must construct compatible buffers in the same order.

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

### V2: hybrid and non-hybrid training/prefilling

V2 is available only in wheels built with qualifying PCCL support. Choose the communication mode **when constructing the buffer**, not on individual dispatch/combine calls. `num_experts` belongs to `dispatch`, not the constructor.

```python
from deep_ep import ElasticBuffer, topk_idx_t

num_max_tokens_per_rank = 16384
num_experts = 384
num_topk = 6
topk_idx = topk_idx.to(dtype=topk_idx_t)

elastic_buffer = ElasticBuffer(
    group,
    num_max_tokens_per_rank=num_max_tokens_per_rank,
    hidden=x.shape[1],
    num_topk=num_topk,
    use_fp8_dispatch=False,
    allow_hybrid_mode=True,
    prefer_overlap_with_compute=True,
)
num_comm_sms = elastic_buffer.get_theoretical_num_sms(num_experts, num_topk)

recv_x, recv_topk_idx, recv_topk_weights, ep_handle, event = elastic_buffer.dispatch(
    x,
    topk_idx=topk_idx,
    topk_weights=topk_weights,
    num_experts=num_experts,
    num_max_tokens_per_rank=num_max_tokens_per_rank,
    expert_alignment=1,
    num_sms=num_comm_sms,
    do_cpu_sync=True,
    do_expand=False,
    async_with_compute_stream=True,
)
event.current_stream_wait()
```

Set `allow_hybrid_mode=False` in the constructor for the non-hybrid version; the dispatch/combine signatures are unchanged. If calculating sizes with `ElasticBuffer.get_buffer_size_hint`, use the same hybrid, reduction, and precision settings as the constructor. V2 generally consumes more communication-buffer memory than Legacy V1.

The non-expanded expert stage produces weighted, locally aggregated BF16 `expert_output` matching the received token rows, as in the normal Legacy example. Combine returns **three** values:

```python
combined_x, combined_topk_weights, event = elastic_buffer.combine(
    expert_output,
    handle=ep_handle,
    topk_weights=recv_topk_weights,
    num_sms=num_comm_sms,
    async_with_compute_stream=True,
)
event.current_stream_wait()
```

`ep_handle.num_recv_tokens_per_expert_list` provides CPU-side expert counts when CPU synchronization is enabled. For an expert-expanded GEMM layout, dispatch with `do_expand=True` and the required `expert_alignment`; each expert gets its own aligned token slots. Combine must receive outputs in that expanded layout with the same handle. In expanded mode, combine does not consume `topk_weights`; apply gating weights in the expert stage.

V2 accepts pre-quantized FP8 dispatch as `(data, scales)`. `use_fp8_dispatch=True` in the constructor is a buffer-sizing setting, not an instruction to cast a BF16 dispatch input automatically. V2 does not expose the Legacy `use_int8`, `use_mxfp4`, `overlap`, or receive-hook options.

### V2: decoding, replay, and backward communication

Use the same `ElasticBuffer` API for decoding with a smaller token capacity. For fresh routing decisions without CPU synchronization, set `do_cpu_sync=False` in dispatch. This uses capacity-sized outputs and device-side routing/count metadata; do not treat padded rows or CPU expert-count lists as exact valid-token information.

A cached handle is suitable only when token counts, routing decisions, and layout remain unchanged, for example in replay or combine-backward communication. Do not reuse it for decoding steps whose gating decisions have changed:

```python
replayed_x, _, _, _, event = elastic_buffer.dispatch(
    new_x,
    handle=ep_handle,
    num_sms=ep_handle.num_sms,
    do_expand=ep_handle.do_expand,
    async_with_compute_stream=True,
)
event.current_stream_wait()
```

Cached dispatch requires both `topk_idx` and `topk_weights` to be omitted. Keep the original routing/weight metadata where the expert stage needs it. Passing the handle's SM count explicitly also avoids recalculating tuning from omitted expert parameters.

For non-expanded training, dispatch-backward communication uses `elastic_buffer.combine(grad_recv_x, ep_handle, topk_weights=grad_recv_topk_weights)`, while combine-backward communication uses cached dispatch of `grad_combined_x`. These are communication primitives, not complete autograd implementations.

For either version, run independent computation before `event.current_stream_wait()` to overlap it with communication, but wait before reading outputs. The flag names differ between V1 and V2. When using V2 `previous_event`, pass an `EventHandle` and set `allocate_on_comm_stream=True`.

### Copy Engine combine on a single ICN domain

Set `EP_USE_COPY_ENGINE=1` on all ranks before constructing `ElasticBuffer` to
enable Copy Engine (CE) transfers for ordinary BF16 combine, with or without
FP32 top-k weights. The default is `0` (SM). Dispatch still uses SM. The
combine epilogue reduces the received rows on SM in the original arithmetic
order. Expanded/reduced combine stays on SM and logs a warning once per
buffer on group rank 0 when CE is enabled.

CE requires a single physical ICN domain, hidden size divisible by 256, top-k
in [1, 32], and `handle.num_max_tokens_per_rank >= 1024`. The product of
group size and this token bound must fit in int32. Use the same layout, bound,
hidden size, top-k, weight presence and capture schedule on every rank.
Actual token counts can differ. The initial dispatch must use
`do_cpu_sync=True` on every rank. Cached dispatch reuses the original plan.
Missing host counts, stream capture, incompatible topology or insufficient
capacity select SM. Invalid tensor inputs still raise errors.

The buffer agrees on the switch and minimum capacity at construction using
existing scratch. Only CE-enabled and supported ordinary dispatch with CPU
synchronization includes return offsets in its rank count notifications.
The handle owns a native host plan with source rows and receive offsets.
Each combine uses that plan directly, and the reduction receives its prefix
table by value.
There is no additional device tensor, staging allocation or increase to the
symmetric window. CE reuses at most
`min(num_ranks, num_topk) * num_max_tokens_per_rank * (hidden * 2 + weight_bytes)`
bytes of that window. The optional FP32 weight plane uses
`weight_bytes = 4 * num_topk` per row.

The self copy runs on the communication stream. Remote transfers use eight
lanes with two streams per lane, created lazily and owned by the buffer.
Completion events join the communication stream before the peer barrier and
reduction. The returned event includes all copies.

Rebuild the extension and update the headers on every rank. Use the standalone
[`test_ce_ep.py`](tests/elastic/test_ce_ep.py) for complete combine timing and
extra CE checks. The standard `test_ep.py` skips these additional workloads.
Compare the same workload in separate processes, for example

```bash
EP_USE_COPY_ENGINE=0 python tests/elastic/test_ce_ep.py --num-sms 12 --dump-api-json
EP_USE_COPY_ENGINE=1 python tests/elastic/test_ce_ep.py --num-sms 12 --dump-api-json
```

Default correctness checks compare against the PCCL reference. Add
`--test-ce-cases` with CE enabled for extra bitwise comparisons, skewed and
masked routes, cached handles, asynchronous calls and fallback tests. These
extra checks allocate a second SM reference buffer and are separate from
default performance tests. This option excludes `--skip-check` and requires
every rank to select CE for both weighted and unweighted ordinary combine.

By default, each combine case prints one complete-API timing summary on rank 0,
including the actual CE/SM transport, dispatch/allocation mode, mean across all
ranks and samples, and the mean of the slowest rank in each sample.
Add `--dump-api-json` to also print `EP_COMBINE_API_JSON` and
`EP_COMBINE_API_SUMMARY_JSON`, retaining every rank's samples and complete API
event time, CPU enqueue time and CPU wall time for all three combine cases.
Timing events are primed and reused; JIT,
warmups, cache flushes and rank alignment are outside timing. CPU enqueue includes
Python, event records and the returned-event join; wall time also waits for GPU
completion. With CE disabled, the original five Kineto outputs are retained.
With CE enabled, ordinary combine Kineto output reports only the final reduce
kernel, while reduced combine retains the SM main and final reduce timings.
The ordinary kernel figures exclude CE DMA and do not measure the complete CE
transport.
Use the complete API output for SM/CE comparisons.

## Environment Variables

Set variables before importing/initializing DeepEP or launching the relevant kernels. Layout/protocol settings must agree across ranks. Some settings are cached on first use, so changing them inside a running process is not a supported way to switch modes.

### General and V2 runtime controls

| Variable | Default | Description |
| :---: | :---: | :---: |
| `EP_BUFFER_DEBUG` | Off | Buffer, topology, SM-estimation, and backend debug output |
| `EP_SUPPRESS_PCCL_CHECK` | `1` | Skip the runtime PCCL library consistency check; set `0` to enable it |
| `EP_REUSE_PCCL_COMM` | `0` | Reuse the PyTorch PCCL communicator if its backend exposes `_comm_ptr` |
| `EP_AVOID_RECORD_STREAM` | `0` | Avoid recording V2 output tensors on the compute stream; the caller must manage lifetimes correctly |
| `EP_NIC_NAME` | `mlx5_bond_1` | NIC used by bandwidth/capability queries; not a universal transport NIC selector |
| `EP_OVERRIDE_RDMA_SL` | Unset | Override V2 RDMA service level (`sl_idx`) |
| `EP_DISABLE_GIN` | `0` | Disable V2 GIN initialization; use only when the workload does not require GIN/RDMA |
| `EP_GIN_GDAKI_DEBUG` | `0` | Compile debug instrumentation from PCCL GIN device headers |
| `EP_ELASTIC_SCALEOUT_UPDATE_INTERVAL` | `3` | PPU V2 hybrid dispatch update batching; supported values: `1`, `2`, `3`, `4`, `6`, `8`, `10` |
| `EP_DISABLE_BARRIER_PROFILING` | `0` | Disable barrier-based communication profiling in benchmark utilities |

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
| `DEEPEP_COMBINE_TOKEN_BALANCED` | `1` | Token-balanced low-latency combine is enabled by default. Set to `0` on all ranks to disable it. |
| `DEEPEP_COMBINE_NUM_SMS` / `DEEPEP_COMBINE_NUM_WARPS` | `0` (automatic) | Override supported low-latency combine launch geometry; values must satisfy kernel constraints |
| `DEEPEP_COMBINE_TOPK_FALLBACK` | `0` | Force dynamic TopK for AOT combine comparison/debugging |
| `DEEPEP_COMBINE_QUANT_TYPE` | Unset | Override low-latency combine communication type: `bf16`, `int8`, or `fp8` |
| `DEEPEP_COMBINE_QUANT_SIZE` | Unset | Override low-latency combine quantization size: `128` or `512` |
| `DEEPEP_PROFILER_ENABLE` | `0` | Enable Legacy low-latency kernel-stage profiler setup |
| `DEEPEP_DISABLE_HGTX` | `0` | Disable HGTX tracing |
| `DEEPEP_DISPATCH_DISPERSE` / `DEEPEP_DISABLE_SUB_DISPATCH` | `0` | Legacy launch-distribution/sub-dispatch diagnostic controls |

**Use the same `DEEPEP_COMBINE_TOKEN_BALANCED` setting on every rank.** For non-overlapped BF16 combine on pure ICN, `1` (the default) sends one completion flag per expert group and `0` sends one per expert. DeepEP does not check this across ranks. Mixed settings can cause a hang or incorrect results.

`DEEPEP_USE_DIRECT` is a Legacy optimization, not the V2 mode switch. Use `ElasticBuffer(allow_hybrid_mode=False)` for V2 non-hybrid communication. V2 timeouts are constructor options (`num_cpu_timeout_secs`, `num_gpu_timeout_secs`), not `DEEPEP_TIMEOUT_SECONDS`.

### JIT controls

| Variable | Default | Description |
| :---: | :---: | :---: |
| `EP_JIT_CACHE_DIR` | `$HOME/.deep_ep` | Compiled-kernel cache root; artifacts live in its `cache` subdirectory |
| `EP_JIT_HGCC_COMPILER` | SDK `bin/hgcc` | Override the PPU JIT compiler executable |
| `EP_JIT_CPP_STANDARD` | `20` | C++ language standard for JIT compilation |
| `EP_JIT_EXTRA_FLAGS` | Unset | Append HGCC compilation flags |
| `EP_LIBRARY_ROOT_DIR` | Installed `deep_ep` directory | Override the library root used to find JIT headers |
| `EP_NUM_TOPK_IDX_BITS` | `0` (no override) | Override JIT top-k index encoding; this does not change Legacy's `torch.int64` Python API |
| `EP_JIT_DEBUG` | `0` | Enable compiler commands, resource information, line information, and saved intermediates |
| `EP_JIT_PRINT_COMPILER_COMMAND` | `0` | Print compilation commands |
| `EP_JIT_PTXAS_VERBOSE` | `0` | Request HGCC resource information; retains the inherited variable name |
| `EP_JIT_PTXAS_CHECK` | `0` | Request/check local-memory diagnostics where supported |
| `EP_JIT_WITH_LINEINFO` | `0` | Include profiling line information |
| `EP_JIT_SAVE_TEMPS` | `0` | Keep compiler intermediates |
| `EP_JIT_DUMP_ASM` | `0` | Disassemble PPU kernel binaries into ISA output |

The PPU JIT compiler is HGCC. Top-k index encoding must agree with the installed extension's `topk_idx_t`; do not change only the JIT encoding while leaving the host API unchanged.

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
| `DEEPEP_PPU_ARCHS` | Multi-platform targets | SDK target selection for the supported 810, 810E, and M890 platforms |
| `PYTORCH_SAIL_ARCH` | Derived from SDK targets | HGCC target selection; must agree with `DEEPEP_PPU_ARCHS` |
| `DEEPEP_MULTI_ARCH_COMPILE` | Derived from targets | If explicitly set, use `1` for multiple SDK targets and `0` for a single target |
| `DEEPEP_BUILD_MODE` | `sdk` | SDK build uses `PPU_SDK`; non-SDK build uses `OUTPUT_DIR` |
| `DEEPEP_RELEASE` / `DEEPEP_STRIP` | `1` | Release/path-remapping controls; `DEEPEP_RELEASE` takes precedence |
| `DISABLE_AGGRESSIVE_PTX_INSTRS` | `1` | Disable unsupported aggressive cache-hint instructions in Legacy AOT; PPU JIT also disables them |

For a platform-specific build, use the target identifiers from the SDK/build environment matching your 810, 810E, or M890 deployment. These build variables take SDK target identifiers, not product model names; keep their settings consistent.

The build captures `EP_JIT_CACHE_DIR`, `EP_JIT_PRINT_COMPILER_COMMAND`, `EP_NUM_TOPK_IDX_BITS`, and `EP_PCCL_ROOT_DIR` as persistent package defaults. At import time, current environment values take precedence over these defaults.

## Acknowledgement

DeepEP-for-sail is inspired by the DeepSeek DeepEP project. Thanks and respect to the developers!

## License

This code repository is released under [the MIT License](LICENSE).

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
