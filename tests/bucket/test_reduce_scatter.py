import os
import sys

# Must pop before PyTorch imports
os.environ.pop('NCCL_MIN_NCHANNELS', None)
os.environ.pop('NCCL_MAX_NCHANNELS', None)
os.environ.pop('NCCL_NVLS_ENABLE', None)

import argparse
import torch
import torch.distributed as dist

# Keep direct `python tests/<category>/test_*.py` invocation working.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import deep_ep
from distributed_test_utils import init_dist, spawn_with_store
from deep_ep.utils.envs import dist_print
from deep_ep.utils.math import align
from deep_ep.utils.testing import bench_kineto, parse_num_bytes


def stochastic_round_bf16_cpu(x: torch.Tensor, self_rank: int, num_ranks: int) -> torch.Tensor:
    """Build the software-rounding reference on CPU while preserving this rank's FP32 shard."""
    values = x.cpu().contiguous()
    bits = values.view(torch.int32).to(torch.int64).view(-1, 4) & 0xffffffff
    # NOTES: `init_dist` sets the default device to PPU, so CPU tensors must be explicit
    index = torch.arange(bits.shape[0], dtype=torch.int64, device='cpu')
    weights = torch.tensor([0x5671D42B, 0x9995E499, 0xACE1B8A5, 0xE153538D], dtype=torch.int64, device='cpu')
    h = ((bits * weights).sum(dim=1) + index) & 0xffffffff
    h ^= h >> 23
    h = (h * 0x7FEB352D) & 0xffffffff
    h ^= h >> 16
    h1 = (h * 0x846CA68B) & 0xffffffff
    h2 = (h * 0xD35A2D97) & 0xffffffff
    h1 ^= h1 >> 11
    h2 ^= h2 >> 11
    random_bits = torch.stack((h1 & 0xffff, h1 >> 16, h2 & 0xffff, h2 >> 16), dim=1)
    rounded = ((bits + random_bits) & 0xffffffff) >> 16
    magnitude = bits & 0x7fffffff
    rounded = torch.where(magnitude == 0x7f800000, bits >> 16, rounded)
    rounded = torch.where(magnitude > 0x7f800000, torch.full_like(rounded, 0x7fff), rounded)
    output = (rounded << 16).to(torch.int32).view(torch.float32).view_as(values)
    shard = x.numel() // num_ranks
    output[self_rank * shard:(self_rank + 1) * shard] = values[self_rank * shard:(self_rank + 1) * shard]
    return output.to(x.device)


def import_baseline():
    stochastic_round_bf16 = None
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'tilelang_ops',
            os.path.join(os.path.dirname(os.path.realpath(__file__)), '../..', 'third-party', 'tilelang_ops', '__init__.py'))
        tilelang_ops = importlib.util.module_from_spec(spec)
        sys.modules['tilelang_ops'] = tilelang_ops
        spec.loader.exec_module(tilelang_ops)
        stochastic_round_bf16 = tilelang_ops.stochastic_round_bf16
    except Exception as ex:
        dist_print(f'TileLang reference unavailable ({ex}); using CPU software-rounding reference with exact comparison', once_in_node=True)
        stochastic_round_bf16 = stochastic_round_bf16_cpu
        dist_print(once_in_node=True)
    return stochastic_round_bf16


@torch.inference_mode()
def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace) -> None:
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    num_rdma_ranks, num_nvl_ranks = deep_ep.comm.get_physical_domain_size(group)
    assert num_rdma_ranks * num_nvl_ranks == num_ranks

    # Allocate
    allocator = deep_ep.BufferAllocator()
    src_0 = allocator.allocate((num_ranks * 4096,), torch.float32)
    src_1 = allocator.allocate((num_ranks * (3 * 1024 + 8),), torch.float32)
    perf_src = allocator.allocate((align(args.num_bytes // 4, num_ranks * 8),), torch.float32)
    buffer = deep_ep.BucketBuffer(group, allocator, explicitly_destroy=True)
    num_sms = buffer.get_theoretical_num_sms('reduce_scatter', group) if args.num_sms is None else args.num_sms

    # Print configs
    dist_print(f'Config:\n'
               f' > Ranks: {num_rdma_ranks} x {num_nvl_ranks}\n'
               f' > #SM: {num_sms}\n'
               f' > Communication precision: {args.comm_precision}\n',
               once_in_node=True)

    use_bf16 = num_rdma_ranks > 1 and num_nvl_ranks == 1 and args.comm_precision == 'bf16'
    stochastic_round_bf16 = import_baseline() if use_bf16 else None

    # Check correctness
    scale = args.scale
    reference_inputs = []

    for bucket_idx, src in enumerate((src_0, src_1)):
        torch.manual_seed(rank_idx * 17 + bucket_idx)
        src.normal_()
        reference_input = src.clone()
        if use_bf16 and stochastic_round_bf16 is not None:
            reference_input = stochastic_round_bf16(src, rank_idx, num_ranks)
        reference_inputs.append(reference_input)

    handle = buffer.reduce_scatter([src_0, src_1], num_sms=num_sms, group=group, scale=scale, comm_precision=args.comm_precision)
    dsts = handle.wait()
    assert 0 < handle.num_sms <= torch.cuda.get_device_properties('cuda').multi_processor_count
    for src, dst, reference_input in zip((src_0, src_1), dsts, reference_inputs, strict=True):
        assert dst.data_ptr() == src.data_ptr() + rank_idx * dst.nbytes

        reference = torch.zeros(src.numel() // num_ranks, dtype=torch.float32, device='cuda')
        if num_nvl_ranks > 1:
            dist.reduce_scatter_tensor(reference, reference_input, group=group)
        else:
            reference_input_all_to_all = torch.empty_like(reference_input)
            torch.distributed.all_to_all_single(reference_input_all_to_all, reference_input)
            for i in range(num_rdma_ranks):
                peer = (rank_idx - i) % num_rdma_ranks
                reference.add_(reference_input_all_to_all[peer * reference.numel(): (peer + 1) * reference.numel()])
        reference.mul_(scale)

        if num_nvl_ranks > 1:
            torch.testing.assert_close(dst, reference, rtol=1e-5, atol=1e-5)
        elif not use_bf16 or stochastic_round_bf16 is not None:
            torch.testing.assert_close(dst, reference, rtol=0, atol=0)
        else:
            torch.testing.assert_close(dst, reference, rtol=1e-1, atol=1e-1) # just a loose check, use tilelang for bitwise alignment for strict correctness

    # Perf PCCL
    torch.manual_seed(rank_idx)
    original = torch.randn_like(perf_src)
    nccl_input = original.clone()
    nccl_output = torch.empty(perf_src.numel() // num_ranks, dtype=torch.float32, device='cuda')
    nccl_duration = bench_kineto(
        lambda: dist.reduce_scatter_tensor(nccl_output, nccl_input, group=group),
        kernel_names='ncclDevKernel_ReduceScatter', barrier_comm_profiling=True,
        barrier=buffer.barrier)

    # Perf ours
    dist_print('Performance:', once_in_node=True)
    duration = bench_kineto(
        lambda: buffer.reduce_scatter(
            perf_src, num_sms=num_sms, group=group, scale=scale, comm_precision=args.comm_precision).wait(),
        kernel_names='reduce_scatter', barrier_comm_profiling=True,
        barrier=buffer.barrier)
    dist_print(
        f' > Perf ({num_sms=}): '
        f'{duration * 1e6:7.1f} us | '
        f'{perf_src.nbytes / duration / 1e9:5.1f} GB/s | '
        f'{nccl_duration / duration:.2f}x NCCL',
        once_in_node=True)

    # Destroy
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test reduce-scatter')
    parser.add_argument('--num-processes', type=int, default=8)
    parser.add_argument('--num-bytes', type=parse_num_bytes, default=1 << 30)
    parser.add_argument('--num-sms', type=int)
    parser.add_argument('--comm-precision', choices=('fp32', 'bf16'), default='fp32')
    parser.add_argument('--scale', type=float, default=1.0)
    args = parser.parse_args()
    spawn_with_store(test, args=(args.num_processes, args), nprocs=args.num_processes)
