import argparse
import os
import time
import torch
import torch.distributed as dist

# noinspection PyUnresolvedReferences
import deep_ep
from port_stats import best_control_group, sample_best
from utils import spawn_with_store, init_dist, bench, bench_kineto, calc_diff, create_grouped_scores, inplace_unique, per_token_cast_to_fp8, per_token_cast_to_int8, per_token_cast_back, get_params, num_local_ranks_valid, per_token_cast_back_mxfp4_scale_layout

# Test compatibility with low latency functions
import test_low_latency

class GraphTest:

    def __init__(self, buffer: deep_ep.Buffer):
        self.buffer = buffer

    def dispatch_combine(self,
        current_x: torch.Tensor,
        num_tokens_per_rank: torch.Tensor,
        num_tokens_per_rdma_rank: torch.Tensor,
        is_token_in_rank: torch.Tensor,
        num_tokens_per_expert: torch.Tensor,
        config : deep_ep.Config,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        bias_0: torch.Tensor,
        bias_1: torch.Tensor,
        num_worst_tokens: int):

        dispatch_args = {'x': current_x, 'num_tokens_per_rank': num_tokens_per_rank, 'num_tokens_per_rdma_rank': num_tokens_per_rdma_rank,  'is_token_in_rank': is_token_in_rank,
                                'num_tokens_per_expert': num_tokens_per_expert, 'config': config, 'async_finish': False}
        dispatch_args.update({'topk_idx': topk_idx, 'topk_weights': topk_weights})
        dispatch_args.update({'num_worst_tokens': num_worst_tokens})
        self.recv_worst_x, self.recv_worst_topk_idx, self.recv_worst_topk_weights, self.empty_list, self.handle, self.event = self.buffer.dispatch(**dispatch_args)

        combine_args = {'x': self.recv_worst_x, 'bias': (bias_0, bias_1), 'handle': self.handle, 'config': config, 'async_finish': False}
        combine_args.update({'topk_weights': self.recv_worst_topk_weights})
        self.combined_x, self.combined_topk_weights, self.event = self.buffer.combine(**combine_args)


    def capture(self,
        current_x: torch.Tensor,
        num_tokens_per_rank: torch.Tensor,
        num_tokens_per_rdma_rank: torch.Tensor,
        is_token_in_rank: torch.Tensor,
        num_tokens_per_expert: torch.Tensor,
        config : deep_ep.Config,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        bias_0: torch.Tensor,
        bias_1: torch.Tensor,
        num_worst_tokens: int):

        self.g = torch.cuda.CUDAGraph()
        self.current_x = current_x.clone()
        with torch.cuda.graph(self.g):
            self.dispatch_combine(self.current_x, num_tokens_per_rank, num_tokens_per_rdma_rank, is_token_in_rank, num_tokens_per_expert, config, topk_idx, topk_weights, bias_0, bias_1, num_worst_tokens)

    def run_graph(self, current_x: torch.Tensor):
        self.current_x.copy_(current_x)
        self.g.replay()


def compare(golden: GraphTest, test: GraphTest):
    result = True
    if not torch.equal(golden.recv_worst_x, test.recv_worst_x[:golden.recv_worst_x.size(0)]):
        print('recv_worst_x mismatch')
        print('golden')
        print(golden.recv_worst_x)
        print('test')
        print(test.recv_worst_x)
        result = False
    if not torch.equal(golden.recv_worst_topk_idx, test.recv_worst_topk_idx[:golden.recv_worst_x.size(0)]):
        print('recv_worst_topk_idx mismatch')
        result = False
    if not torch.equal(golden.recv_worst_topk_weights, test.recv_worst_topk_weights[:golden.recv_worst_x.size(0)]):
        print('recv_worst_topk_weights mismatch')
        result = False
    if not torch.all(test.recv_worst_topk_idx[golden.recv_worst_x.size(0):] == -1).item():
        print('recv_worst_topk_idx mismatch')
        result = False
    if not torch.equal(golden.combined_x, test.combined_x):
        print('combined_x mismatch')
        result = False
    if not torch.equal(golden.combined_topk_weights, test.combined_topk_weights):
        print('combined_topk_weights mismatch')
        result = False
    return result




def test_main(args, num_sms: int, local_rank: int, num_local_ranks: int, num_ranks: int, num_nodes: int, rank: int, buffer: deep_ep.Buffer, group: dist.ProcessGroup):
    # Settings
    num_tokens, hidden, num_topk_groups, num_topk, num_experts = args.num_tokens, args.hidden_size, min(num_nodes, 4), args.num_topk, (args.num_experts // num_ranks) * num_ranks
    assert num_experts % num_ranks == 0 and num_local_ranks_valid(num_local_ranks)
    if local_rank == 0:
        print(f'[config] num_tokens={num_tokens}, hidden={hidden}, num_topk_groups={num_topk_groups}, num_topk={num_topk}, num_experts={num_experts}', flush=True)

    # Random data
    x = torch.ones((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * rank
    x_pure_rand = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    x_e4m3 = per_token_cast_to_fp8(x, 128)
    x_int8_groupwise = per_token_cast_to_int8(x, 128)
    x_int8_channelwise = per_token_cast_to_int8(x, hidden)
    """
        When the framework performs inter-node transmission for MXFP4, the token data is passed as uint8 and the scale as uint16.
        To minimize specific modifications to the validation logic for MXFP4, we have reused the existing int8 case.
        Since the inter-node component is primarily responsible for scale transmission, the data can successfully pass the int8 validation as long as the scales are transmitted accurately.
    """
    x_int8_groupwise_col_scale_test = (x_int8_groupwise[0].clone(), x_int8_groupwise[1].clone().view(torch.uint16).t().contiguous().t())
    dispatch_input = {
        'bf16' : {
            'data': x,
            'factor': 1,
            'cast_back_func': None
        },
        'bf16_pure_rand' : {
            'data': x_pure_rand,
            'factor': 1,
            'cast_back_func': None
        },
        'int8_groupwise' : {
            'data': x_int8_groupwise,
            'factor': (1 + 4 / 128) / 2,
            'cast_back_func': per_token_cast_back,
            'quant_size': 128
        },
        'int8_channelwise' : {
            'data': x_int8_channelwise,
            'factor': (1 + 4 / hidden) / 2,
            'cast_back_func': per_token_cast_back,
            'quant_size': hidden
        },
        'x_int8_groupwise_col_scale_test' : {
            'data': x_int8_groupwise_col_scale_test,
            'factor': (1 + 4 / 128) / 2,
            'cast_back_func': per_token_cast_back_mxfp4_scale_layout,
            'quant_size': 128
        },
    }

    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device='cuda').abs() + 1
    group_scores = scores.view(num_tokens, num_nodes, -1).amax(dim=-1)
    group_idx = torch.topk(group_scores, k=num_topk_groups, dim=-1, sorted=False).indices
    masked_scores = create_grouped_scores(scores, group_idx, num_nodes)
    topk_idx = torch.topk(masked_scores, num_topk, dim=-1, largest=True, sorted=False)[1]
    topk_weights = torch.ones((num_tokens, num_topk), dtype=torch.float32, device='cuda') * rank
    topk_weights_pure_rand = torch.randn((num_tokens, num_topk), dtype=torch.float32, device='cuda')
    rank_idx = topk_idx // (num_experts // num_ranks)
    rank_idx.masked_fill_(topk_idx == -1, -1)
    inplace_unique(rank_idx, num_ranks)
    rdma_rank_idx = rank_idx // num_local_ranks
    rdma_rank_idx.masked_fill_(rank_idx == -1, -1)
    inplace_unique(rdma_rank_idx, num_nodes)

    # RDMA dispatch counts
    rdma_idx = topk_idx // (num_experts // num_nodes)
    rdma_idx.masked_fill_(topk_idx == -1, -1)
    inplace_unique(rdma_idx, num_nodes)
    num_rdma_token_sent = rdma_idx.ne(-1).sum().item()

    # Expert meta
    num_tokens_per_expert = torch.zeros((num_experts, ), dtype=torch.int, device='cuda')
    for i in range(num_experts):
        num_tokens_per_expert[i] = (topk_idx == i).sum()
    gbl_num_tokens_per_expert = num_tokens_per_expert.clone()
    dist.all_reduce(gbl_num_tokens_per_expert, group=group)

    # Rank layout meta
    num_tokens_per_rank = torch.empty((num_ranks, ), dtype=torch.int, device='cuda')
    num_tokens_per_rdma_rank = torch.empty((num_nodes, ), dtype=torch.int, device='cuda')
    token_idx_in_rank = torch.full((num_ranks, num_tokens), -1, dtype=torch.long, device='cuda')
    for i in range(num_ranks):
        num_tokens_per_rank[i] = (rank_idx == i).sum()
        token_sel = (rank_idx == i).max(dim=-1)[0]
        count = token_sel.sum().item()
        tokens = torch.sort(token_sel.to(torch.int), descending=True)[1]
        tokens[:count] = torch.sort(tokens[:count])[0]
        token_idx_in_rank[i][tokens[:count]] = torch.arange(count, dtype=torch.long, device='cuda')
    for i in range(num_nodes):
        num_tokens_per_rdma_rank[i] = (rdma_rank_idx == i).sum()
    token_idx_in_rank = token_idx_in_rank.T.contiguous().to(torch.int)
    is_token_in_rank = token_idx_in_rank >= 0
    gbl_num_tokens_per_rank = num_tokens_per_rank.clone()
    dist.all_reduce(gbl_num_tokens_per_rank, group=group)

    ref_num_tokens_per_rank, ref_num_tokens_per_rdma_rank, ref_num_tokens_per_expert, ref_is_token_in_rank, _ = \
        buffer.get_dispatch_layout(topk_idx, num_experts)
    assert torch.allclose(ref_num_tokens_per_rank, num_tokens_per_rank)
    assert torch.allclose(ref_num_tokens_per_rdma_rank, num_tokens_per_rdma_rank)
    assert torch.allclose(ref_num_tokens_per_expert, num_tokens_per_expert)
    assert torch.allclose(ref_is_token_in_rank, is_token_in_rank)
    t = bench(lambda: buffer.get_dispatch_layout(topk_idx, num_experts))[0]
    if local_rank == 0:
        print(f'[layout] Kernel performance: {t * 1000:.3f} ms', flush=True)
        print()
    group.barrier()
    time.sleep(1)

    # Config
    # nvl_buffer_size (= num_max_nvl_chunked_recv_tokens) is split across num_rdma_ranks
    # (== num_nodes) combine forwarder groups; each slice must stay strictly greater than the
    # largest chunk we sweep (32), see internode.cu:1969. Keep 64 slots per RDMA rank so the
    # invariant holds as the node count grows (e.g. 16 nodes: 512/16=32 would trip the assert).
    rdma_buffer_size = 128
    nvl_buffer_size = 720 if num_ranks in (144, 160) else max(512, 64 * num_nodes)
    config = deep_ep.Config(num_sms, 8, nvl_buffer_size, 16, rdma_buffer_size)

    bypass_mode = args.bypass_rdma or args.bypass_icn
    # Test dispatch
    # noinspection PyShadowingNames
    def check_data(check_x, recv_gbl_rank_prefix_sum):
        if bypass_mode:
            return
        assert torch.allclose(check_x.amin(dim=1), check_x.amax(dim=1))
        check_start = 0
        for i in range(num_ranks):
            check_end = recv_gbl_rank_prefix_sum[i].item()
            assert (check_x[check_start:check_end, :].int() - i).sum().item() == 0
            check_start = check_end

    if (not args.disable_graph) and (num_tokens < 8 * 1024):
        num_worst_tokens = num_tokens * num_ranks
        current_input = dispatch_input['bf16']
        current_x = current_input['data']

        bias_0 = torch.ones((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
        bias_1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')

        golden_test = GraphTest(buffer)
        eager_test = GraphTest(buffer)
        graph_test = GraphTest(buffer)

        golden_test.dispatch_combine(current_x, num_tokens_per_rank, num_tokens_per_rdma_rank, is_token_in_rank, num_tokens_per_expert, config, topk_idx, topk_weights, bias_0, bias_1, 0)
        eager_test.dispatch_combine(current_x, num_tokens_per_rank, num_tokens_per_rdma_rank, is_token_in_rank, num_tokens_per_expert, config, topk_idx, topk_weights, bias_0, bias_1, num_worst_tokens)
        # x_pure_rand is the same shape as current_x, use x_pure_rand to capture, then use current_x to run the graph
        graph_test.capture(x_pure_rand, num_tokens_per_rank, num_tokens_per_rdma_rank, is_token_in_rank, num_tokens_per_expert, config, topk_idx, topk_weights,bias_0, bias_1,  num_worst_tokens)
        graph_test.run_graph(current_x)
        torch.cuda.synchronize()

        assert compare(golden_test, eager_test)
        assert compare(golden_test, graph_test)

        for _ in range(20):
            graph_test.run_graph(current_x)
        torch.cuda.synchronize()

        if local_rank == 0:
            print('graph test done', flush=True)

        del golden_test
        del eager_test
        del graph_test
        del bias_0
        del bias_1
        torch.cuda.empty_cache()


    for previous_mode in (False, True):
        for async_mode in (False, True):
            for test_name in ('bf16_pure_rand', 'bf16', 'int8_groupwise', 'int8_channelwise', 'x_int8_groupwise_col_scale_test'):
                current_input = dispatch_input[test_name]
                current_x = current_input['data']
                cast_back_func = current_input['cast_back_func']
                for with_topk in (False, True):
                    if local_rank == 0:
                        print(f'[testing] Running with {test_name}, {"with" if with_topk else "without"} top-k (async={async_mode}, previous={previous_mode}) ...', flush=True, end='')
                    dispatch_args = {'x': current_x, 'num_tokens_per_rank': num_tokens_per_rank, 'num_tokens_per_rdma_rank': num_tokens_per_rdma_rank,  'is_token_in_rank': is_token_in_rank,
                                     'num_tokens_per_expert': num_tokens_per_expert, 'config': config, 'async_finish': async_mode}
                    if with_topk:
                        dispatch_args.update({'topk_idx': topk_idx, 'topk_weights': topk_weights_pure_rand if current_x is x_pure_rand else topk_weights})
                    if previous_mode:
                        dispatch_args.update({'previous_event': buffer.capture()})
                    recv_x, recv_topk_idx, recv_topk_weights, recv_num_tokens_per_expert_list, handle, event = buffer.dispatch(**dispatch_args)
                    event.current_stream_wait() if async_mode else ()
                    if cast_back_func is not None:
                        recv_x = cast_back_func(*recv_x, current_input['quant_size'])

                    # Checks
                    recv_gbl_rank_prefix_sum = handle[-4]
                    assert gbl_num_tokens_per_rank[rank].item() == recv_x.size(0), f'{gbl_num_tokens_per_rank[rank].item()} != {recv_x.size(0)}'
                    assert gbl_num_tokens_per_expert.view(num_ranks, -1)[rank].tolist() == recv_num_tokens_per_expert_list
                    if current_x is not x_pure_rand:
                        check_data(recv_x, recv_gbl_rank_prefix_sum)
                    recv_topk_weights_clone = None
                    if with_topk:
                        # Check `topk_idx`
                        assert (recv_topk_idx.eq(-1) | ((recv_topk_idx >= 0) & (recv_topk_idx < (num_experts // num_ranks)))).sum().item() == recv_topk_idx.numel()
                        if not bypass_mode:
                            for i, count in enumerate(recv_num_tokens_per_expert_list):
                                assert recv_topk_idx.eq(i).sum().item() == count

                        # Check `topk_weights`
                        recv_topk_weights_clone = recv_topk_weights.clone()
                        if current_x is not x_pure_rand:
                            recv_topk_weights[recv_topk_idx.eq(-1)] = recv_topk_weights.amax(dim=1, keepdim=True).expand_as(recv_topk_weights)[recv_topk_idx.eq(-1)]
                            check_data(recv_topk_weights, recv_gbl_rank_prefix_sum)

                    # Test `num_worst_tokens != 0`
                    if with_topk and num_tokens < 8 * 1024:
                        num_worst_tokens = num_tokens * num_ranks
                        dispatch_args.update({'num_worst_tokens': num_worst_tokens})
                        recv_worst_x, recv_worst_topk_idx, recv_worst_topk_weights, empty_list, _, event = buffer.dispatch(**dispatch_args)
                        event.current_stream_wait() if async_mode else ()
                        recv_worst_x = cast_back_func(*recv_worst_x) if isinstance(recv_worst_x, tuple) else recv_worst_x
                        assert len(empty_list) == 0
                        assert num_worst_tokens == recv_worst_x.size(0)
                        assert num_worst_tokens == recv_worst_topk_idx.size(0)
                        assert num_worst_tokens == recv_worst_topk_weights.size(0)
                        assert torch.equal(recv_x, recv_worst_x[:recv_x.size(0)])
                        assert torch.equal(recv_topk_idx, recv_worst_topk_idx[:recv_x.size(0)])
                        assert torch.equal(recv_topk_weights_clone, recv_worst_topk_weights[:recv_x.size(0)])
                        assert torch.all(recv_worst_topk_idx[recv_x.size(0):] == -1).item()

                    # Test cached dispatch (must without top-k staffs)
                    if not with_topk:
                        dispatch_args = {'x': current_x, 'handle': handle, 'config': config, 'async_finish': async_mode}
                        if previous_mode:
                            dispatch_args.update({'previous_event': buffer.capture()})
                        recv_x, _, _, _, _, event = buffer.dispatch(**dispatch_args)
                        event.current_stream_wait() if async_mode else ()
                        if cast_back_func is not None:
                            recv_x = cast_back_func(*recv_x, current_input['quant_size'])
                        if current_x is not x_pure_rand:
                            check_data(recv_x, recv_gbl_rank_prefix_sum)

                    # Test combine
                    bias_0 = torch.ones((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
                    bias_1 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
                    combine_args = {'x': recv_x, 'bias': (bias_0, bias_1), 'handle': handle, 'config': config, 'async_finish': async_mode}
                    if with_topk:
                        combine_args.update({'topk_weights': recv_topk_weights})
                    if previous_mode:
                        dispatch_args.update({'previous_event': buffer.capture()})
                    combined_x, combined_topk_weights, event = buffer.combine(**combine_args)
                    event.current_stream_wait() if async_mode else ()
                    check_x = (combined_x.float() - bias_0.float() - bias_1.float()) / is_token_in_rank.sum(dim=1).unsqueeze(1)
                    ref_x = x_pure_rand if current_x is x_pure_rand else x
                    if not bypass_mode:
                        assert calc_diff(check_x, ref_x) < 5e-6
                    if with_topk:
                        check_topk_weights = combined_topk_weights if (current_x is x_pure_rand) else (combined_topk_weights / is_token_in_rank.sum(dim=1).unsqueeze(1))
                        ref_topk_weights = topk_weights_pure_rand if current_x is x_pure_rand else topk_weights
                        if not bypass_mode:
                            assert calc_diff(check_topk_weights, ref_topk_weights) < 1e-9

                    # For later tuning
                    dispatch_bf16_rdma_send_bytes = num_rdma_token_sent * hidden * 2
                    dispatch_bf16_nvl_recv_bytes = recv_x.numel() * 2
                    combine_bf16_nvl_send_bytes = dispatch_bf16_nvl_recv_bytes
                    combine_bf16_rdma_recv_bytes = dispatch_bf16_rdma_send_bytes

                    if local_rank == 0:
                        print(' passed', flush=True)
    if local_rank == 0:
        print()

    def rank_zero_config(results):
        chunks = torch.tensor(results[:3] if rank == 0 else (0, 0, 0), dtype=torch.int32, device='cuda')
        dist.broadcast(chunks, src=0, group=group)
        return chunks.tolist()

    # Tune dispatch performance
    dispatch_handle = handle
    dispatch_bests = {}
    for test_name in ('bf16', 'int8_groupwise', 'int8_channelwise'):
        current_input = dispatch_input[test_name]
        current_x = current_input['data']
        factor = current_input['factor']
        best_time, best_results = 1e10, None
        rdma_send_bytes = (dispatch_bf16_rdma_send_bytes * factor) if isinstance(current_x, tuple) else dispatch_bf16_rdma_send_bytes
        nvl_recv_bytes = (dispatch_bf16_nvl_recv_bytes * factor) if isinstance(current_x, tuple) else dispatch_bf16_nvl_recv_bytes
        for nvl_chunk_size in range(4, 33, 4):
            for rdma_chunk_size in range(4, 33, 4):
                config = deep_ep.Config(num_sms, nvl_chunk_size, nvl_buffer_size, rdma_chunk_size, rdma_buffer_size)
                tune_args = {'x': current_x, 'handle': dispatch_handle, 'config': config}
                t, notify_t = bench_kineto(lambda: buffer.dispatch(**tune_args), ('dispatch', 'notify'), barrier_comm_profiling=True, suppress_kineto_output=True, args=args)
                if t < best_time:
                    best_time, best_results = t, (num_sms, nvl_chunk_size, rdma_chunk_size, notify_t)
                if local_rank == 0:
                    print(f'[tuning] SMs {num_sms}, NVL chunk {nvl_chunk_size}, RDMA chunk {rdma_chunk_size}, transmit: {t * 1e6:.2f} us, notify: {notify_t * 1e6:.2f} us, BW: {rdma_send_bytes / 1e9 / t:.2f} GB/s (RDMA), {nvl_recv_bytes / 1e9 / t:.2f} GB/s (NVL) ', flush=True)
        if local_rank == 0:
            print(f'[tuning] Best dispatch ({test_name}): SMs {best_results[0]}, NVL chunk {best_results[1]}, RDMA chunk {best_results[2]}, NVL bytes {int(nvl_recv_bytes)}, RDMA bytes {int(rdma_send_bytes)}, transmit: {best_time * 1e6:.2f} us, notify: {best_results[3] * 1e6:.2f} us, BW: {rdma_send_bytes / 1e9 / best_time:.2f} GB/s (RDMA), {nvl_recv_bytes / 1e9 / best_time:.2f} GB/s (NVL)', flush=True)
            print('', flush=True)

        dispatch_bests[test_name] = best_results

    best_dispatch_results = rank_zero_config(dispatch_bests['int8_channelwise'])
    dispatch_config = deep_ep.Config(best_dispatch_results[0], best_dispatch_results[1], nvl_buffer_size, best_dispatch_results[2], rdma_buffer_size)

    dispatch_args = {'x': x, 'num_tokens_per_rank': num_tokens_per_rank, 'num_tokens_per_rdma_rank': num_tokens_per_rdma_rank,
                     'is_token_in_rank': is_token_in_rank, 'num_tokens_per_expert': num_tokens_per_expert,
                     'config': dispatch_config if dispatch_config is not None else config}
    recv_x, _, _, _, combine_handle, _ = buffer.dispatch(**dispatch_args)

    # Tune combine performance
    best_time, best_results = 1e10, None
    for nvl_chunk_size in range(1, 8, 1):
        for rdma_chunk_size in range(12 if num_nodes == 2 else 8, 33, 4):
            config = deep_ep.Config(num_sms, nvl_chunk_size, nvl_buffer_size, rdma_chunk_size, rdma_buffer_size)
            tune_args = {'x': recv_x, 'handle': combine_handle, 'config': config}
            t, notify_t = bench_kineto(lambda: buffer.combine(**tune_args), ('combine', 'notify'), barrier_comm_profiling=True, suppress_kineto_output=True, args=args)
            if local_rank == 0:
                print(f'[tuning] SMs {num_sms}, NVL chunk {nvl_chunk_size}, RDMA chunk {rdma_chunk_size}, transmit: {t * 1e6:.2f} us, notify: {notify_t * 1e6:.2f} us, BW: {combine_bf16_rdma_recv_bytes / 1e9 / t:.2f} GB/s (RDMA), {combine_bf16_nvl_send_bytes / 1e9 / t:.2f} GB/s (NVL) ', flush=True)
                if t < best_time:
                    best_time, best_results = t, (num_sms, nvl_chunk_size, rdma_chunk_size, notify_t)

    if local_rank == 0:
        print(f'[tuning] Best combine: SMs {best_results[0]}, NVL chunk {best_results[1]}, RDMA chunk {best_results[2]}, NVL bytes {combine_bf16_nvl_send_bytes}, RDMA bytes {combine_bf16_rdma_recv_bytes}, transmit: {best_time * 1e6:.2f} us, notify: {best_results[3] * 1e6:.2f} us, BW: {combine_bf16_rdma_recv_bytes / 1e9 / best_time:.2f} GB/s (RDMA), {combine_bf16_nvl_send_bytes / 1e9 / best_time:.2f} GB/s (NVL)', flush=True)
        print('', flush=True)

    if not getattr(args, 'port_balance', False):
        return
    control_group = best_control_group(group, local_rank)
    if control_group is None:
        return

    def replay_best(op, dtype, payload, replay_handle, chunks):
        sms, nvl, rdma = chunks
        config = deep_ep.Config(sms, nvl, nvl_buffer_size, rdma, rdma_buffer_size)
        fn = buffer.dispatch if op == 'dispatch' else buffer.combine
        label = f'phase=best source_rank=0 op={op} dtype={dtype} SMs={sms} NVL={nvl} RDMA={rdma}'

        def replay():
            fn(x=payload, handle=replay_handle, config=config)

        replay()  # Warm up before the first snapshot.
        return sample_best(replay, control_group, group, local_rank, label, args.port_balance_tolerance)

    try:
        for dtype, results in dispatch_bests.items():
            chunks = best_dispatch_results if dtype == 'int8_channelwise' else rank_zero_config(results)
            if not replay_best('dispatch', dtype, dispatch_input[dtype]['data'], dispatch_handle, chunks):
                return
        replay_best('combine', 'bf16', recv_x, combine_handle, rank_zero_config(best_results))
    finally:
        dist.destroy_process_group(control_group)


# noinspection PyUnboundLocalVariable
def test_loop(local_rank: int, num_local_ranks: int, args):
    num_nodes = int(os.getenv('WORLD_SIZE', 1))
    rank, num_ranks, group = init_dist(local_rank, num_local_ranks)
    test_ll_compatibility = False
    if test_ll_compatibility:
        ll_num_tokens, ll_hidden, ll_num_experts, ll_num_topk = 16, 5120, 256, 9

    num_sms = 24
    num_qps_per_rank = max(num_sms // 2, ll_num_experts // num_ranks if test_ll_compatibility else 0)

    buffer = deep_ep.Buffer(group, int(2e9), int(2e9), low_latency_mode=test_ll_compatibility,
                            num_qps_per_rank=num_qps_per_rank, explicitly_destroy=True)
    assert num_local_ranks_valid(num_local_ranks) and (num_ranks > num_local_ranks)
    torch.manual_seed(rank)

    for i in (num_sms, ):
        test_main(args, i, local_rank, num_local_ranks, num_ranks, num_nodes, rank, buffer, group)
        if local_rank == 0:
            print(flush=True)

    # Test compatibility with low latency functions
    if test_ll_compatibility:
        buffer.clean_low_latency_buffer(ll_num_tokens, ll_hidden, ll_num_experts)
        test_low_latency.test_main(args, ll_num_tokens, ll_hidden, ll_num_experts, ll_num_topk, rank, num_ranks, group, buffer, seed=1)

    # Destroy the buffer runtime and communication group
    buffer.destroy()
    dist.barrier()
    dist.destroy_process_group()

if __name__ == '__main__':
    # This test explicitly exercises the RDMA internode path (asserting `num_tokens_per_rdma_rank`
    # and RDMA bandwidth), so default to `DEEPEP_USE_INTERNODE=1` unless the caller overrides it.
    os.environ.setdefault('DEEPEP_USE_INTERNODE', '1')
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-port-balance', dest='port_balance', action='store_false',
                        help='disable Best replay and port sampling; use the same option on all nodes')
    parser.add_argument('--port-balance-tolerance', type=float, default=2.0, metavar='PP',
                        help='maximum deviation from equal share for load-sharing bonds, in percentage points '
                             '(default: %(default)g). Shares include all port traffic during Best replay.')
    args = get_params(parser)
    if not 0 <= args.port_balance_tolerance <= 100:
        parser.error('--port-balance-tolerance must be between 0 and 100 percentage points')
    spawn_with_store(test_loop, args=(args.num_pernode, args), nprocs=args.num_pernode)
