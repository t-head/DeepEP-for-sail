import collections
import inspect
import math
import numpy as np
import os
import sys
import re
import torch
import argparse
import torch.distributed as dist
from typing import Optional
import nvtx
# Keep direct `python tests/legacy/test_*.py` invocation working.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from distributed_launcher import spawn_with_store, worker_store

def init_dist(local_rank: int, num_local_ranks: int):
    # NOTES: you may rewrite this function with your own cluster settings
    ip = os.getenv('MASTER_ADDR', '127.0.0.1')
    port = int(os.getenv('MASTER_PORT', '8361'))
    num_nodes = int(os.getenv('WORLD_SIZE', 1))
    node_rank = int(os.getenv('RANK', 0))
    assert num_local_ranks <= 16

    sig = inspect.signature(dist.init_process_group)
    params = {
        'backend': 'nccl',
        'world_size': num_nodes * num_local_ranks,
        'rank': node_rank * num_local_ranks + local_rank,
    }
    store = worker_store()
    if store is None:
        params['init_method'] = f'tcp://{ip}:{port}'
    else:
        params['store'] = store
    if 'device_id' in sig.parameters:
        # noinspection PyTypeChecker
        params['device_id'] = torch.device(f'cuda:{local_rank}')
    dist.init_process_group(**params)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device('cuda')
    torch.cuda.set_device(local_rank)

    return dist.get_rank(), dist.get_world_size(), dist.new_group(list(range(num_local_ranks * num_nodes)))

def num_local_ranks_valid(n):
    return (n == 16) or (n == 8)

def calc_diff(x: torch.Tensor, y: torch.Tensor):
    x, y = x.double() + 1, y.double() + 1
    denominator = (x * x + y * y).sum()
    sim = 2 * (x * y).sum() / denominator
    return (1 - sim).item()


def per_token_cast_to_fp8(x: torch.Tensor, quant_size: int = 128):
    assert x.dim() == 2 and x.size(1) % quant_size == 0
    m, n = x.shape
    x_view = x.view(m, -1, quant_size)
    x_amax = x_view.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)
    return (x_view * (448.0 / x_amax.unsqueeze(2))).to(torch.float8_e4m3fn).view(m, n), (x_amax / 448.0).view(m, -1)

# https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/quantization/qtensor/mxfp4_tensor.py
def unpack_fp4(x_uint8):
    shape = list(x_uint8.shape)
    shape[-1] = shape[-1] * 2
    result = torch.empty(shape, dtype=torch.uint8, device=x_uint8.device)
    result[..., 0::2] = x_uint8 & 0x0F
    result[..., 1::2] = (x_uint8 >> 4) & 0x0F
    return result

def per_token_cast_to_fp4(x: torch.Tensor, quant_size: int = 32):
    assert x.dim() == 2 and x.size(1) % quant_size == 0
    m, n = x.shape
    x_view = x.view(-1, quant_size)
    x_amax = x_view.abs().float().max(dim=-1, keepdim=True).values
    descale = x_amax / 6.0
    e8m0_scale = torch.ceil(torch.maximum(torch.log2(descale), torch.tensor(-127.0, device=descale.device)))
    x_quant = (x_view / torch.exp2(e8m0_scale)).view(m,n)
    sign = torch.sign(x_quant)
    sign_bit = (2 - sign) // 2
    is_right_index_even = torch.tensor([False, True, False, True, False, True, False], device=x.device)
    diff = x_quant.abs().unsqueeze(-1) - torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5]).to(x_quant.device)
    ord_ = torch.sum(
                (diff > 0) | ((diff == 0) & is_right_index_even), dim=-1
            ).to(torch.uint8)
    fp4_val = (sign_bit * 0b1000 + ord_).to(torch.uint8)
    # get scale with shape [m, n/quant_size]
    e8m0_scale = (e8m0_scale + 127).to(torch.uint8)
    # uint8, uint8
    return fp4_val.view(m, n), e8m0_scale.view(m, n//quant_size)

def dequant_mxfp4(unpacked_x_uint8, uint8_scale, quant_size: int = 32):
    # uint8_scale has same shape [m,n/quant_size]
    sign = 1 - 2 * ((unpacked_x_uint8 & 0b1000) >> 3).to(torch.float32)
    magnitude = (unpacked_x_uint8 & 0b0111).to(torch.int)
    x_shape = magnitude.shape
    mxfp4_values_map = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=unpacked_x_uint8.device)
    x_float = mxfp4_values_map[magnitude.reshape(-1)].reshape(x_shape).float()
    x_float = sign.float() * x_float
    x_float = x_float.reshape(-1, quant_size)
    scale_factor = torch.exp2(uint8_scale.float()-127).reshape(-1,1)
    x_float = x_float * scale_factor
    return x_float.reshape(x_shape).to(torch.bfloat16)

def fp4quant_dequant(x, quant=32):
    x_uint8, scale_uint8 = per_token_cast_to_fp4(x, quant)
    x_dequant = dequant_mxfp4(x_uint8, scale_uint8, quant)
    return x_dequant

def per_token_cast_back(quantized_x_: torch.Tensor, x_scales: torch.Tensor, quant_size: int = 128, use_mxfp4: bool = False):
    if quantized_x_.numel() == 0:
        return quantized_x_.to(torch.bfloat16)
    if use_mxfp4:
        unpacked_x_uint8 = unpack_fp4(quantized_x_)
        x = dequant_mxfp4(unpacked_x_uint8, x_scales.view(dtype=torch.uint8))
        return  x
    else:
        if x_scales.dtype == torch.int:
            x_scales = x_scales.view(dtype=torch.int8).to(torch.int) << 23
            x_scales = x_scales.view(dtype=torch.float)
        x_fp32 = quantized_x_.to(torch.float32).view(quantized_x_.size(0), -1, quant_size)
        x_scales = x_scales.view(quantized_x_.size(0), -1, 1)
        return (x_fp32 * x_scales).view(quantized_x_.shape).to(torch.bfloat16)

def per_token_cast_back_mxfp4_scale_layout(quantized_x_: torch.Tensor, x_scales: torch.Tensor, quant_size: int = 128, use_mxfp4: bool = False):
    x_scales = x_scales.contiguous().view(torch.float)
    return per_token_cast_back(quantized_x_, x_scales, quant_size, use_mxfp4)

def per_token_cast_to_int8(x: torch.Tensor, quant_size: int = 128):
    assert x.dim() == 2 and x.size(1) % quant_size == 0
    m, n = x.shape
    x_view = x.view(m, -1, quant_size)
    x_amax = x_view.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)
    return (x_view * (127.0 / x_amax.unsqueeze(2))).round().to(torch.int8).view(m, n), (x_amax / 127.0).view(m, -1)


def inplace_unique(x: torch.Tensor, num_slots: int):
    assert x.dim() == 2
    mask = x < 0
    x_padded = x.masked_fill(mask, num_slots)
    bin_count = torch.zeros((x.size(0), num_slots + 1), dtype=x.dtype, device=x.device)
    bin_count.scatter_add_(1, x_padded, torch.ones_like(x_padded))
    bin_count = bin_count[:, :num_slots]
    sorted_bin_count, sorted_bin_idx = torch.sort(bin_count, dim=-1, descending=True)
    sorted_bin_idx.masked_fill_(sorted_bin_count == 0, -1)
    sorted_bin_idx = torch.sort(sorted_bin_idx, descending=True, dim=-1).values
    x[:, :].fill_(-1)
    valid_len = min(num_slots, x.size(1))
    x[:, :valid_len] = sorted_bin_idx[:, :valid_len]


def create_grouped_scores(scores: torch.Tensor, group_idx: torch.Tensor, num_groups: int):
    num_tokens, num_experts = scores.shape
    scores = scores.view(num_tokens, num_groups, -1)
    mask = torch.zeros((num_tokens, num_groups), dtype=torch.bool, device=scores.device)
    mask = mask.scatter_(1, group_idx, True).unsqueeze(-1).expand_as(scores)
    return (scores * mask).view(num_tokens, num_experts)


def bench(fn, num_warmups: int = 20, num_tests: int = 30, post_fn=None, args=None, deep_ep=None):
    # Flush L2 cache with 256 MB data
    torch.cuda.synchronize()
    cache = torch.empty(int(256e6 // 4), dtype=torch.int, device='cuda')

    # Warmup
    for _ in range(num_warmups):
        fn()

    # Flush L2
    cache.zero_()

    # Testing
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_tests)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_tests)]

    if args and args.use_acu and dist.get_rank() == args.acu_rank:
        torch.cuda.synchronize()
        range_dispatch = nvtx.start_range("deep_ep")

    for i in range(num_tests):
        if args and not args.without_barrier and deep_ep:
            deep_ep.barrier()
        # Record
        start_events[i].record()
        fn()
        end_events[i].record()
        if post_fn is not None:
            post_fn()
    torch.cuda.synchronize()

    if args and args.use_acu and dist.get_rank() == args.acu_rank:
        torch.cuda.synchronize()
        nvtx.end_range(range_dispatch)

    times = np.array([s.elapsed_time(e) / 1e3 for s, e in zip(start_events, end_events)])[1:]
    return np.average(times), np.min(times), np.max(times)


class empty_suppress:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


class suppress_stdout_stderr:
    def __enter__(self):
        self.outnull_file = open(os.devnull, 'w')
        self.errnull_file = open(os.devnull, 'w')

        self.old_stdout_fileno_undup = sys.stdout.fileno()
        self.old_stderr_fileno_undup = sys.stderr.fileno()

        self.old_stdout_fileno = os.dup(sys.stdout.fileno())
        self.old_stderr_fileno = os.dup(sys.stderr.fileno())

        self.old_stdout = sys.stdout
        self.old_stderr = sys.stderr

        os.dup2(self.outnull_file.fileno(), self.old_stdout_fileno_undup)
        os.dup2(self.errnull_file.fileno(), self.old_stderr_fileno_undup)

        sys.stdout = self.outnull_file
        sys.stderr = self.errnull_file
        return self

    def __exit__(self, *_):
        sys.stdout = self.old_stdout
        sys.stderr = self.old_stderr

        os.dup2(self.old_stdout_fileno, self.old_stdout_fileno_undup)
        os.dup2(self.old_stderr_fileno, self.old_stderr_fileno_undup)

        os.close(self.old_stdout_fileno)
        os.close(self.old_stderr_fileno)

        self.outnull_file.close()
        self.errnull_file.close()


def bench_kineto(fn, kernel_names, num_tests: int = 30, suppress_kineto_output: bool = False,
                 trace_path: Optional[str] = None, barrier_comm_profiling: bool = False, args = None):
    assert isinstance(kernel_names, (str, tuple))
    assert num_tests > 0
    is_tupled = isinstance(kernel_names, tuple)
    kernel_names = (kernel_names, ) if isinstance(kernel_names, str) else kernel_names
    assert len(kernel_names) > 0 and all(isinstance(name, str) and name for name in kernel_names)

    def run_iterations():
        # NOTES: use a large kernel and a barrier to eliminate the unbalanced CPU launch overhead
        if barrier_comm_profiling:
            lhs = torch.randn((8192, 8192), dtype=torch.float, device='cuda')
            rhs = torch.randn((8192, 8192), dtype=torch.float, device='cuda')
            lhs @ rhs
            dist.all_reduce(torch.ones(1, dtype=torch.float, device='cuda'))
        for _ in range(num_tests):
            if args and not args.without_barrier:
                dist.all_reduce(torch.ones(1, dtype=torch.float, device='cuda'))
            fn()

    # Profile
    suppress = suppress_stdout_stderr if suppress_kineto_output else empty_suppress
    with suppress():
        # Finish warmup before recording so warmup kernels cannot enter the active trace
        run_iterations()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            run_iterations()
            torch.cuda.synchronize()

    # Save chrome traces
    if trace_path is not None:
        prof.export_chrome_trace(trace_path)

    # Read raw device events instead of parsing the width-limited, unit-rounded profiler table
    events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    kernel_times = []
    for name in kernel_names:
        matched = [e for e in events if name in e.name]
        matched_names = sorted({e.name for e in matched})
        if len(matched_names) != 1 or len(matched) != num_tests:
            observed = dict(collections.Counter(e.name for e in events))
            raise RuntimeError(f'{name}: expected {num_tests} samples of one kernel, '
                               f'got {len(matched)} samples from {matched_names}; '
                               f'observed device events: {observed}')
        samples_us = [e.device_time for e in matched]
        if not all(math.isfinite(t) and t > 0 for t in samples_us):
            raise ValueError(f'{name}: invalid device times (us): {samples_us}')
        kernel_times.append(sum(samples_us) / num_tests / 1e6)
    return tuple(kernel_times) if is_tupled else kernel_times[0]

"""
This is a customized version for low latency case, which will fix below issues:
1. PCCL no-blocking mode has multi-threads schedule issue, which will cause performance variance
2. Pytorch all_reduce sometimes hit cpu thread blocking, which cause deep_ep kernel launch desync
3. Even if cpu is sync, we could still hit compute launch gap or execute time gap, which also cause performance variance
4. Lack of CPU and stack information to analyze and debug
"""
def bench_kineto_low_latency(fn, kernel_names, num_tests: int = 30, suppress_kineto_output: bool = False,
                 trace_path: Optional[str] = None, barrier_comm_profiling: bool = False,
                 args = None, deep_ep=None):
    assert deep_ep, 'deep_ep is None'
    # Profile
    with_stack=False
    profiler_activity = [torch.profiler.ProfilerActivity.CUDA]
    if trace_path:
        with_stack=True
        profiler_activity.append(torch.profiler.ProfilerActivity.CPU)
    suppress = suppress_stdout_stderr if suppress_kineto_output else empty_suppress
    with suppress():
        schedule = torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=1)
        with torch.profiler.profile(activities=profiler_activity, schedule=schedule, with_stack=with_stack) as prof:
            for i in range(2):
                # NOTES: use a large kernel and a barrier to eliminate the unbalanced CPU launch overhead
                if barrier_comm_profiling:
                    deep_ep.barrier()
                    lhs = torch.randn((8192, 8192), dtype=torch.float, device='cuda')
                    rhs = torch.randn((8192, 8192), dtype=torch.float, device='cuda')
                    lhs @ rhs
                for _ in range(num_tests):
                    if args and not args.without_barrier:
                        deep_ep.barrier()
                    fn()
                prof.step()

    # Save chrome traces
    if trace_path is not None:
        prof.export_chrome_trace(trace_path)

    times = {}
    for name in kernel_names:
        times[name] = []
    events = prof.events()
    for event in events:
        for name in kernel_names:
            if name in event.name:
                times[name].append(event.device_time)

    # Return average kernel times
    kernel_times = []
    for name in kernel_names:
        # obtain last num_tests - 1 records to fliter-out first desync time
        avg_time = sum(times[name][1-num_tests:]) / 1e6 / (num_tests-1)
        kernel_times.append(avg_time)
    return tuple(kernel_times)

def hash_tensor(t: torch.Tensor):
    return t.view(torch.int64).sum().item()


def ceil_div(a, b):
        return (a + b - 1) // b

def parse_num_tokens(num_tokens: str):
    match = re.match(r"^(\d+)([KMG]?)$", num_tokens, re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError(
            f"Invalid num_tokens format: '{num_tokens}'. Expected integer (e.g., 4096) or integer with suffix K/M/G (e.g., 4K)."
        )

    num_str, suffix = match.groups()
    num = int(num_str)
    suffix = suffix.upper()
    multiplier = 1
    if suffix == "K":
        multiplier = 1024
    elif suffix == "M":
        multiplier = 1024 ** 2
    elif suffix == "G":
        multiplier = 1024 ** 3
    return num * multiplier

def get_device_capabilities():
    device_index = torch.cuda.current_device()
    capabilities = torch.cuda.get_device_capability(device_index)
    device_capability = capabilities[0] * 10 + capabilities[1]
    return device_capability

def get_params(parser=None):
    default_num_tokens = 128 if "low_latency" in sys.argv[0] else 4096

    """ parse command parameters """
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.add_argument('--use-fp8', action='store_true', help='use fp8 data type to dispatch; default is false.')
    parser.add_argument('--use-int8', action='store_true', help='use int8 quant data type to dispatch; default is false.')
    parser.add_argument('--use-mxfp4', action="store_true", help='use mxfp4 quant data type to dispatch; default is false.')
    parser.add_argument('--quant-mode', choices=['group', 'channel'], default='channel', type=str, metavar='', \
                        help="choose the detail quant type, group will choose 128 and channel will choose whole hidden size")
    parser.add_argument('--combine-quant-size', default=128, type=int, metavar='', help="configure combine quant size")
    parser.add_argument('--daily', action='store_true', help='enable daily test mode to do full coverage tests')
    parser.add_argument('-n', '--num-pernode', default=16, type=int, metavar='', help="configure ppu num per node; default is 16.")
    parser.add_argument('-t', '--num-tokens', default=default_num_tokens, type=parse_num_tokens, metavar='',
                        help=f"configure dispatch or combine token number; default is 128 for low latency test and 4096 for other tests. \
                            Following formats are also supported: 4K, 4M, 4G.")
    parser.add_argument('-e','--num-experts', default=256, type=int, metavar='', help="configure number of experts; default is 256.")
    parser.add_argument('-k','--num-topk', default=8, type=int, metavar='', help="configure number of topk; default is 8.")
    parser.add_argument('-m', '--multi-node', action='store_true', help="Specify run single or multinode tests; default is false.")
    parser.add_argument('-p', '--pressure', action='store_true',
                        help="Specify run pressure test or normal functional test; default is false.")
    parser.add_argument('-s', '--seed-range', default=1e9, type=int, metavar='',
                        help="configure seed iteration range for pressure test; default is 1e9.")
    parser.add_argument('-i', '--hash-iter', default=20, type=int, metavar='',
                        help="configure iteration number for hash consistency test; default is 20.")
    parser.add_argument('--bypass-rdma', default=False, type=bool, metavar='', help="bypass dispatch or combine rdma token traffic")
    parser.add_argument('--bypass-icn', default=False, type=bool, metavar='', help="bypass dispatch or combine icn token traffic")
    parser.add_argument('--ll-with-icn', choices=[0, 1], type=int, default=1, help='enable nvlink for low latency kernel')
    parser.add_argument('--hidden-size', default=7168, type=int, metavar='', help="configure hidden size")
    parser.add_argument('--enable-diagnose', action='store_true', help='enable diagnose tests')
    parser.add_argument('--mem-check', action='store_true', help='enable hggc memory check tests')
    parser.add_argument('--balance-level', default=0, type=int, metavar='', help="confiure topk balance level, 0 = default, 1 = workload balance, 2 = workload + pxn")
    parser.add_argument('--with-gemm', action='store_true', help='if insert gemm for each iteration, simulate atten and mlp compute')
    parser.add_argument('--without-barrier', action='store_true', help='if disable barrier operation for each iteration')
    parser.add_argument('--with-wait', action='store_true', help='if insert wait kernel between dispatch and combine')
    parser.add_argument('--trace', action='store_true', help='configure export torch profiler json trace file')
    parser.add_argument('--stress', action='store_true', help='configure if enter torch profiler stress mode')
    parser.add_argument('--allow-mnnvl', action="store_true", help='Allow MNNVL for communication')
    parser.add_argument('--cross-rack', action="store_true", help='the ranks span multiple racks: MNNVL inside a rack, RDMA across racks')
    parser.add_argument('--disable-graph', action="store_true", help='enable graph tests')
    parser.add_argument('--use-fabric', action="store_true", help='Enable fabric mode')
    parser.add_argument("--profile", action='store_true', help='Whether to enable clock profiler')
    parser.add_argument('--use-asys', action="store_true", help='enable asys profile')
    parser.add_argument('--use-acu', action="store_true", help='enable acu profile')
    parser.add_argument('--acu-rank', default=0, type=int, metavar='', help="configure which rank to profile")
    parser.add_argument('--check', choices=[0, 1], type=int, default=1, help='configure if enable data check')
    args = parser.parse_args()

    return args
