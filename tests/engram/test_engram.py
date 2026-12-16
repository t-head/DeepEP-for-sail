import argparse
import os
import sys
import torch
import torch.distributed as dist

# Keep direct `python tests/<category>/test_*.py` invocation working.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import deep_ep
from distributed_test_utils import init_dist, spawn_with_store
from deep_ep.utils.envs import dist_print
from deep_ep.utils.math import ceil_div, per_token_cast_to_fp8
from deep_ep.utils.testing import bench_kineto


# noinspection PyUnboundLocalVariable,PyShadowingNames
@torch.inference_mode()
def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank, num_ranks, group = init_dist(local_rank, num_local_ranks)
    num_nodes = num_ranks // num_local_ranks
    if args.remote_node_only:
        assert num_nodes > 1, '--remote-node-only requires multiple nodes'
    remote_node = (rank // num_local_ranks + 1) % num_nodes
    dtype = torch.float8_e4m3fn if args.use_fp8 else torch.bfloat16
    num_entries_per_layer = [int(x) for x in args.num_entries_per_layer.split(',')]
    num_layers = len(num_entries_per_layer)
    num_sf_packs = ceil_div(args.hidden, 128) if args.use_fp8 else 0
    num_gpu_bytes, num_rdma_storage_bytes = deep_ep.EngramBuffer.get_storage_size_hint(
        group, num_entries_per_layer, args.hidden, args.num_tokens, args.num_entries_per_token,
        dtype, num_sf_packs)

    num_allocated_qps, qp_depth, restrict_rd_atomic = deep_ep.EngramBuffer.get_theoretical_config(
        group, num_layers, args.num_tokens, args.num_entries_per_token)
    num_qps = args.num_qps if args.num_qps else num_allocated_qps

    # Allocate buffer
    dist_print(f'Config:\n'
               f' > Ranks: {num_ranks}\n'
               f' > QPs: {num_qps}\n'
               f' > Entries per rank: {num_entries_per_layer}, hidden: {args.hidden}\n'
               f' > Tokens to fetch: {args.num_tokens} x {args.num_entries_per_token} entries x {num_layers} layers\n'
               f' > Storage per rank: {sum(num_entries_per_layer) * args.hidden * dtype.itemsize / 1024 / 1024:.1f} MB\n',
               once_in_node=True)
    buffer = deep_ep.EngramBuffer(
        group, num_gpu_bytes, num_rdma_storage_bytes, args.use_cpu_rdma_storage,
        num_allocated_qps, qp_depth, restrict_rd_atomic,
        allow_hybrid_mode=args.allow_hybrid_mode, explicitly_destroy=True)
    buffer.set_config(num_entries_per_layer, args.hidden,
                      args.num_tokens, args.num_entries_per_token, dtype, num_sf_packs)

    # Write buffer: each rank writes its own local storages into the PCCL window
    local_storages, sfs = [], [] if args.use_fp8 else None
    for num_entries in num_entries_per_layer:
        local_bf16 = torch.randn((num_entries, args.hidden), dtype=torch.bfloat16, device='cuda')
        if args.use_fp8:
            local_storage, local_sf = per_token_cast_to_fp8(local_bf16)
            # Replicate the scaling factors so any rank can fetch any entry's factors locally
            sf = torch.empty((num_ranks * num_entries, local_sf.shape[1]), dtype=local_sf.dtype, device='cuda')
            dist.all_gather_into_tensor(sf, local_sf, group=group)
            sfs.append(sf)
        else:
            local_storage = local_bf16
        local_storages.append(local_storage)

    buffer.write(local_storages, sfs=sfs)

    def gen_indices():
        indices_per_layer = []
        for num_entries in num_entries_per_layer:
            source_ranks = num_local_ranks if args.remote_node_only else num_ranks
            first_source_rank = remote_node * num_local_ranks if args.remote_node_only else 0
            table_size = source_ranks * num_entries // args.num_entries_per_token
            table_offsets = first_source_rank * num_entries + torch.arange(
                args.num_entries_per_token, device='cuda', dtype=torch.int) * table_size
            indices_per_layer.append(table_offsets + torch.randint(
                0, table_size, (args.num_tokens, args.num_entries_per_token),
                device='cuda', dtype=torch.int))
            if args.remote_node_only:
                assert torch.all(indices_per_layer[-1] // (num_local_ranks * num_entries) == remote_node)
        return torch.stack(indices_per_layer)

    # Correctness check
    if not args.skip_check:
        global_storages = []
        for local_storage in local_storages:
            global_storage = torch.empty((num_ranks * local_storage.shape[0], args.hidden), dtype=dtype, device='cuda')
            dist.all_gather_into_tensor(global_storage, local_storage, group=group)
            global_storages.append(global_storage)

        # Verify that layers can be waited in both forward and reverse order
        for layer_order in (range(num_layers), reversed(range(num_layers))):
            indices = gen_indices()
            ref_data_per_layer = [
                global_storages[layer_idx][indices[layer_idx].view(-1)].view(args.num_tokens, -1)
                for layer_idx in range(num_layers)
            ]
            ref_sf_per_layer = [
                sfs[layer_idx][indices[layer_idx].view(-1)].view(args.num_tokens, -1)
                for layer_idx in range(num_layers)
            ] if args.use_fp8 else None

            hooks = buffer.fetch(indices, num_qps=num_qps)
            for layer_idx in layer_order:
                fetched = hooks[layer_idx]()
                data, fetched_sf = fetched if args.use_fp8 else (fetched, None)
                assert torch.equal(ref_data_per_layer[layer_idx], data), f'data mismatch ({layer_idx=})'
                if args.use_fp8:
                    assert torch.equal(ref_sf_per_layer[layer_idx], fetched_sf), \
                        f'fp8 scaling-factor mismatch ({layer_idx=})'

    if args.test_boundaries:
        assert not args.skip_check, '--test-boundaries requires correctness checking'
        # 同一 buffer 跨分块阈值反复调用，同时验证零请求及每层 flush/reset。
        count = 0
        for tokens in (0, 1, 7, 31, 32, 33, 64, 128, 129, 512, 513, 0, 32, 1, 33):
            if tokens > args.num_tokens:
                continue
            for invalid_mode in ('valid', 'sparse', 'all'):
                for column_major in ((False, True) if args.use_fp8 else (True,)):
                    indices = gen_indices()[:, :tokens].contiguous()
                    if invalid_mode == 'sparse':
                        indices.view(-1)[::3] = -1
                    elif invalid_mode == 'all':
                        indices.fill_(-1)
                    hooks = buffer.fetch(indices, num_qps=num_qps,
                                         use_tma_aligned_col_major_sf=column_major)
                    for layer in reversed(range(num_layers)):
                        fetched = hooks[layer]()
                        data, sf = fetched if args.use_fp8 else (fetched, None)
                        valid = indices[layer] >= 0
                        safe = indices[layer].clamp_min(0).view(-1)
                        wanted = global_storages[layer][safe].to(torch.float32).view(
                            tokens, args.num_entries_per_token, args.hidden)
                        actual = data.to(torch.float32).view(tokens, args.num_entries_per_token, args.hidden)
                        # -1 对应输出未定义，只比较有效 entry；全 -1 仍必须完成 flush/wait。
                        assert torch.equal(actual[valid], wanted[valid]), (
                            tokens, invalid_mode, column_major, layer)
                        if args.use_fp8:
                            wanted_sf = sfs[layer][safe].view(tokens, args.num_entries_per_token, num_sf_packs)
                            actual_sf = sf.reshape(tokens, args.num_entries_per_token, num_sf_packs)
                            assert torch.equal(actual_sf[valid], wanted_sf[valid]), (
                                'SF', tokens, invalid_mode, column_major, layer)
                    count += 1
        dist_print(f' > 边界检查通过：{count} cases，host storage={args.use_cpu_rdma_storage}', once_in_node=True)

        # 各 tile specialization 必须分别预热后再 capture。
        for tokens in (1, 33, 129, 513):
            if tokens > args.num_tokens:
                continue
            indices = gen_indices()[:, :tokens].contiguous()
            for _ in range(2):
                for hook in buffer.fetch(indices, num_qps=num_qps):
                    hook()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = [hook() for hook in buffer.fetch(indices, num_qps=num_qps)]
            for _ in range(3):
                graph.replay()
                torch.cuda.synchronize()
                for layer, fetched in enumerate(captured):
                    data, sf = fetched if args.use_fp8 else (fetched, None)
                    safe = indices[layer].view(-1)
                    wanted = global_storages[layer][safe].view(tokens, args.num_entries_per_token * args.hidden)
                    assert torch.equal(data, wanted), ('graph', tokens, layer)
                    if args.use_fp8:
                        wanted_sf = sfs[layer][safe].view(tokens, args.num_entries_per_token * num_sf_packs)
                        assert torch.equal(sf, wanted_sf), ('graph SF', tokens, layer)
            dist_print(f' > Graph 回放通过：tokens={tokens}', once_in_node=True)

    if args.skip_perf_test:
        buffer.destroy()
        dist.destroy_process_group()
        return

    # Performance test
    dist_print('Running performance test ...', once_in_node=True)
    indices = gen_indices()
    msg_bytes = args.hidden * dtype.itemsize
    num_fetched_bytes = num_layers * args.num_tokens * args.num_entries_per_token * msg_bytes

    # Measure fetch + wait (end-to-end)
    def fetch_and_wait():
        # noinspection PyShadowingNames
        hooks = buffer.fetch(indices, num_qps=num_qps)
        for hook in hooks:
            hook()

    issue_t, wait_t = bench_kineto(
        fetch_and_wait,
        kernel_names=('engram_fetch_impl', 'engram_fetch_wait_impl'),
        barrier_comm_profiling=True,
        barrier=buffer.barrier,
        trace_path=f'{args.dump_profile_traces}/engram_fetch_rank{buffer.rank_idx}.json' if args.dump_profile_traces else None)
    # NOTES: `wait_t` is a per-launch average, while each iteration waits once per layer
    total_t = issue_t + wait_t * num_layers
    mpps = num_layers * args.num_tokens * args.num_entries_per_token / total_t / 1e6
    dist_print(f' > Rank {rank:3}/{num_ranks} | '
               f'issue: {issue_t * 1e6:.1f} us, '
               f'wait: {wait_t * num_layers * 1e6:.1f} us, '
               f'{num_fetched_bytes / total_t / 1e9:.1f} GB/s, '
               f'bytes: {num_fetched_bytes / 1024 / 1024:.1f} MB, '
               f'{mpps:.2f} MPPS ({msg_bytes} B/msg)')
    dist_print('', once_in_node=True)

    # Destroy the runtime and communication group
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test engram fetch kernels')
    parser.add_argument('--num-processes', type=int, default=4, help='Number of processes to spawn')
    parser.add_argument('--num-qps', type=int, default=0, help='Number of QPs used (0 for automatic)')
    parser.add_argument('--num-entries-per-layer', type=str, default='524288,524309',
                        help='Comma-separated number of entries per rank for each layer')
    parser.add_argument('--hidden', type=int, default=256, help='Hidden dimension size')
    parser.add_argument('--num-tokens', type=int, default=512, help='Number of tokens to fetch')
    parser.add_argument('--num-entries-per-token', type=int, default=24, help='Number of entries concatenated per token')
    parser.add_argument('--skip-check', action='store_true', help='Skip correctness check')
    parser.add_argument('--test-boundaries', action='store_true', help='验证分块边界、-1 索引、SF 布局及 Graph 回放')
    parser.add_argument('--skip-perf-test', action='store_true', help='仅运行正确性测试')
    parser.add_argument('--use-fp8', action='store_true', help='Store entries in FP8 with replicated scaling factors')
    parser.add_argument('--use-cpu-rdma-storage', action='store_true', help='Store Engram shards in CPU memory')
    parser.add_argument('--remote-node-only', action='store_true', help='Read every valid request from another node')
    parser.add_argument('--allow-hybrid-mode', action='store_true', help='Enable hybrid mode (multi-plane)')
    parser.add_argument('--dump-profile-traces', type=str, default='', help='Dump profiling trace JSONs')
    args = parser.parse_args()

    # Create dump trace directories
    if args.dump_profile_traces:
        os.makedirs(args.dump_profile_traces, exist_ok=True)

    # Launch
    num_processes = args.num_processes
    spawn_with_store(test, args=(num_processes, args), nprocs=num_processes)
