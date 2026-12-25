import argparse
import json
import statistics
import time
import math
import os
import torch
import torch.distributed as dist
from typing import Union, Tuple, Optional

import deep_ep
from elastic_test_utils import init_dist, spawn_with_store
from deep_ep.utils.math import (
    align, count_bytes, calc_diff,
    per_token_cast_to_fp8, safe_div
)
from deep_ep.utils.gate import get_unbalanced_scores
from deep_ep.utils.envs import get_global_seed, init_seed, dist_print
from deep_ep.utils.refs import dispatch as ref_dispatch
from deep_ep.utils.refs import combine as ref_combine
from deep_ep.utils.refs import generate_pre_combine_data
from deep_ep.utils.testing import bench_kineto, flush_l2_cache


# Both SM and CE use the same complete-API timing, independently of Kineto.
NUM_API_WARMUPS = 5
NUM_API_SAMPLES = 30
CPU_TIMING_DESCRIPTION = (
    'CPU clocks include Python, timing-event records, API invocation and the returned-event join; '
    'cpu_wall_us also includes end-event synchronization. Event initialization, cache flush, '
    'rank alignment and JIT warmup are outside timing.'
)


class PrimedEventPair:
    def __init__(self, event_factory, clock=time.perf_counter):
        self.clock = clock
        self.start = event_factory(enable_timing=True)
        self.end = event_factory(enable_timing=True)
        self.start.record()
        self.end.record()
        self.end.synchronize()
        self.start.elapsed_time(self.end)

    def begin(self):
        wall_start = self.clock()
        self.start.record()
        return wall_start

    def finish(self, wall_start):
        self.end.record()
        enqueue_us = (self.clock() - wall_start) * 1e6
        self.end.synchronize()
        wall_us = (self.clock() - wall_start) * 1e6
        return dict(api_event_us=self.start.elapsed_time(self.end) * 1000,
                    cpu_enqueue_us=enqueue_us, cpu_wall_us=wall_us)


def uses_copy_engine(buffer, params):
    # The same complete-API benchmark also works with pre-CE builds.
    if not hasattr(buffer, '_resolve_combine_copy_engine'):
        return False
    return buffer._resolve_combine_copy_engine(
        params['x'], params['handle'], params.get('topk_weights'))


def all_ranks_true(group, condition):
    status = torch.tensor(int(bool(condition)), dtype=torch.int32, device='cuda')
    dist.all_reduce(status, op=dist.ReduceOp.MIN, group=group)
    return status.item() == 1


def bench_combine_api(buffer, params, label, args, use_fp8_dispatch, allocate_on_comm_stream):
    timer = PrimedEventPair(torch.cuda.Event)
    for _ in range(NUM_API_WARMUPS):
        output = buffer.combine(**params)
        if output[-1].event is not None:
            output[-1].current_stream_wait()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(NUM_API_SAMPLES):
        flush_l2_cache()
        dist.barrier(group=buffer.group)
        torch.cuda.synchronize()
        started = timer.begin()
        output = buffer.combine(**params)
        if output[-1].event is not None:
            output[-1].current_stream_wait()
        samples.append(timer.finish(started))
        del output
    ranks = [None] * buffer.num_ranks
    dist.all_gather_object(ranks, samples, group=buffer.group)
    if buffer.rank_idx == 0:
        transport = 'ce' if uses_copy_engine(buffer, params) else 'sm'
        rank_mean = {key: statistics.mean(row[key] for values in ranks for row in values) for key in samples[0]}
        max_rank_mean = {key: statistics.mean(max(values[i][key] for values in ranks)
                                             for i in range(NUM_API_SAMPLES)) for key in samples[0]}
        if args.dump_api_json:
            context = dict(schema_version=1, operation=label, ep=buffer.num_ranks, num_sms=params['num_sms'],
                           transport=transport,
                           tokens=args.num_tokens, hidden=args.hidden, experts=args.num_experts, topk=args.num_topk,
                           buffer_use_fp8_dispatch=args.buffer_use_fp8_dispatch,
                           fp8_dispatch=use_fp8_dispatch, allocate_on_comm_stream=allocate_on_comm_stream,
                           warmups=NUM_API_WARMUPS, samples=NUM_API_SAMPLES,
                           timing_scope='complete_api_with_returned_event_join',
                           cpu_timing_description=CPU_TIMING_DESCRIPTION)
            for rank, values in enumerate(ranks):
                print('EP_COMBINE_API_JSON=' + json.dumps(dict(context, rank=rank, measurements=values,
                    mean={key: statistics.mean(row[key] for row in values) for key in values[0]})), flush=True)
            print('EP_COMBINE_API_SUMMARY_JSON=' + json.dumps(dict(context,
                rank_mean=rank_mean, max_rank_mean=max_rank_mean)), flush=True)
        print(f'   API EP{buffer.num_ranks} | {label} ({transport.upper()}) | '
              f'dispatch={"FP8" if use_fp8_dispatch else "BF16"}, alloc={int(allocate_on_comm_stream)} | '
              f'mean: {rank_mean["api_event_us"]:.3f} us, '
              f'max-rank mean: {max_rank_mean["api_event_us"]:.3f} us', flush=True)
    return statistics.mean(row['api_event_us'] for row in samples)


def test_ce_combine_cases(buffer, args, use_fp8_dispatch, allocate_on_comm_stream):
    """Compare an environment-enabled buffer with a separately constructed SM buffer."""
    # Handles contain routing indices, counts and offsets, not communication-buffer
    # pointers. An identically configured reference buffer can consume the same
    # handles without changing the tested buffer's construction-time CE policy.
    saved_env = os.environ.get('EP_USE_COPY_ENGINE')
    os.environ['EP_USE_COPY_ENGINE'] = '0'
    try:
        reference_buffer = deep_ep.ElasticBuffer(
            buffer.group, num_bytes=buffer.num_bytes,
            num_max_tokens_per_rank=args.num_tokens, hidden=args.hidden, num_topk=args.num_topk,
            use_fp8_dispatch=args.buffer_use_fp8_dispatch, deterministic=args.deterministic,
            allow_hybrid_mode=args.allow_hybrid_mode,
            allow_multiple_reduction=args.allow_multiple_reduction,
            prefer_overlap_with_compute=bool(args.prefer_overlap_with_compute),
            sl_idx=args.sl_idx, num_allocated_qps=buffer.num_allocated_qps,
            explicitly_destroy=True, num_gpu_timeout_secs=args.num_gpu_timeout_secs,
            num_cpu_timeout_secs=args.num_cpu_timeout_secs)
    finally:
        if saved_env is None:
            os.environ.pop('EP_USE_COPY_ENGINE', None)
        else:
            os.environ['EP_USE_COPY_ENGINE'] = saved_env
    try:
        assert not reference_buffer._copy_engine_auto_enabled, 'EP_USE_COPY_ENGINE=0 must select SM'
        assert buffer._copy_engine_auto_enabled, 'CE suite requires EP_USE_COPY_ENGINE=1 on every rank'
        _test_ce_combine_cases(buffer, reference_buffer, args, use_fp8_dispatch, allocate_on_comm_stream)
    finally:
        reference_buffer.destroy()


def _test_ce_combine_cases(buffer, reference_buffer, args, use_fp8_dispatch, allocate_on_comm_stream):
    """Ordinary CE vs SM and reduced SM fallback, including asynchronous lifetime."""
    rank, ranks, group = buffer.rank_idx, buffer.num_ranks, buffer.group
    comm_sms = args.num_sms or buffer.get_theoretical_num_sms(args.num_experts, args.num_topk)
    num_experts = args.num_experts
    if num_experts % ranks or args.num_topk > min(32, num_experts):
        raise ValueError('Total experts must be divisible by EP, and topk must fit total experts and be <=32')
    experts_per_rank = num_experts // ranks
    use_fp8 = bool(use_fp8_dispatch)
    allocation = allocate_on_comm_stream
    mode_id = f'{"fp8" if use_fp8 else "bf16"}_alloc{int(allocation)}'

    def require_all(condition, label):
        if not all_ranks_true(group, condition):
            raise AssertionError(f'{label}: failed on at least one rank (local rank {rank}: {condition})')

    def equal_all(actual, expected, label):
        require_all(actual.shape == expected.shape and
                    torch.equal(actual.view(torch.int16), expected.view(torch.int16)), label)

    def passed(label):
        if rank == 0:
            print(f'PASS {mode_id}: {label}', flush=True)

    def prepare_input(x):
        if not use_fp8 or isinstance(x, tuple):
            return x
        if x.shape[0] == 0:
            # The native codec's view(0, -1, 128) is ambiguous for empty tensors.
            return x.to(torch.float8_e4m3fn), torch.empty((0, args.hidden // 128), device='cuda', dtype=torch.float32)
        return per_token_cast_to_fp8(x)

    def random_payload(received):
        shape = (received[0] if isinstance(received, tuple) else received).shape
        return torch.randn(shape, device='cuda', dtype=torch.bfloat16)

    def routing(case, iteration=0):
        torch.manual_seed(args.seed + rank * 97 + iteration * 1009)
        count = max(1, args.num_tokens - rank)
        if case == 'all_empty' or (case == 'empty_rank' and rank == ranks - 1):
            count = 0
        if case == 'uneven':
            count = max(0, args.num_tokens - rank * 7)
        x = torch.randn((count, args.hidden), device='cuda', dtype=torch.bfloat16)
        indices = torch.rand((count, num_experts), device='cuda', dtype=torch.float32)
        indices = indices.topk(args.num_topk, dim=1, sorted=False).indices.to(deep_ep.topk_idx_t)
        local_experts = torch.arange(args.num_topk, device='cuda', dtype=indices.dtype)
        if case == 'same_rank_experts':
            peers = (torch.arange(count, device='cuda', dtype=indices.dtype) + rank + iteration) % ranks
            indices = peers[:, None] * experts_per_rank + local_experts[None, :]
            indices[:, experts_per_rank:] = -1
        elif case == 'local_only':
            indices = (rank * experts_per_rank + local_experts).expand(count, -1).contiguous()
            indices[:, experts_per_rank:] = -1
        elif case == 'distinct_rank_experts':
            # Reach the compact receive bound: each token visits as many
            # distinct ranks as top-k permits, including zero-length peers.
            indices = (((rank + local_experts) % ranks) * experts_per_rank +
                       local_experts // ranks).expand(count, -1).contiguous()
        elif case == 'imbalanced':
            indices[:count * 4 // 5] = local_experts
        elif case == 'masked':
            indices[::3, ::2] = -1
        elif case == 'all_masked':
            indices.fill_(-1)
        return x, indices

    def dispatch(x, indices=None, handle=None, **kwargs):
        options = dict(num_sms=comm_sms, num_qps=args.num_qps, do_expand=False, allocate_on_comm_stream=allocation)
        if handle is None:
            options.update(topk_idx=indices, num_experts=num_experts,
                           num_max_tokens_per_rank=args.num_tokens, do_cpu_sync=True)
        else:
            options['handle'] = handle
        options.update(kwargs)
        return buffer.dispatch(prepare_input(x), **options)

    def check_host_counts(handle, label):
        counts = handle.num_recv_tokens_per_rank_list
        prefix = handle.psum_num_recv_tokens_per_scaleup_rank.cpu().tolist()
        expected = [end - start for start, end in zip([0] + prefix[:-1], prefix)]
        require_all(counts is not None and list(counts) == expected, f'{label}: CPU peer counts')
        require_all(sum(counts) == handle.num_recv_tokens, f'{label}: exact receive count')
        if handle.do_expand:
            return

        # Derive the return layout independently from the original routing.
        # This validates both the local reduce map and each remote CE write
        # destination, including masked routes and duplicate same-rank experts.
        peer_hits = torch.zeros((handle.topk_idx.shape[0], ranks), dtype=torch.int32, device='cuda')
        valid = handle.topk_idx >= 0
        peers = torch.div(handle.topk_idx.clamp_min(0), experts_per_rank,
                          rounding_mode='floor').long()
        peer_hits.scatter_add_(1, peers, valid.to(torch.int32))
        send_counts = (peer_hits > 0).sum(dim=0).cpu().tolist()
        expected_offsets = [0]
        for count in send_counts:
            expected_offsets.append(expected_offsets[-1] + count)
        require_all(handle.ce_recv_offsets is not None and
                    list(handle.ce_recv_offsets) == expected_offsets,
                    f'{label}: compact receive offsets match routing')
        require_all(expected_offsets[-1] <= min(ranks, args.num_topk) * handle.num_max_tokens_per_rank,
                    f'{label}: compact receive capacity')
        peer_offsets = [None] * ranks
        dist.all_gather_object(peer_offsets, expected_offsets, group=group)
        expected_remote_offsets = [offsets[rank] for offsets in peer_offsets]
        require_all(handle.ce_peer_recv_offsets_list is not None and
                    list(handle.ce_peer_recv_offsets_list) == expected_remote_offsets,
                    f'{label}: remote compact offsets match receiver routing')
        require_all(all(counts[peer] == offsets[rank + 1] - offsets[rank]
                        for peer, offsets in enumerate(peer_offsets)),
                    f'{label}: remote copy segments exactly fill disjoint receive ranges')

    def combine(x, handle, use_ce, **kwargs):
        target = reference_buffer if use_ce is False else buffer
        options = dict(num_sms=comm_sms, num_qps=args.num_qps, allocate_on_comm_stream=allocation)
        options.update(kwargs)
        selected_ce = target._resolve_combine_copy_engine(x, handle, options.get('topk_weights'))
        # Local, host-only assertions keep asynchronous lifetime tests unsynchronized.
        # Never report a CE comparison as passing if its candidate silently used SM.
        if use_ce is True:
            assert selected_ce == (not handle.do_expand), 'Expected CE for eligible ordinary combine'
        elif use_ce is False:
            assert not selected_ce, 'Environment-disabled reference must use SM'
        return target.combine(x, handle, **options)

    def wait_output(result):
        output, weights, event = result
        if event.event is not None:
            event.current_stream_wait()
        require_all(weights is None, 'no top-k weights requested')
        return output

    def compare(x, handle, label, bias=None, topk_weights=None, use_ce=True):
        if handle.do_expand:
            label += ' (SM with CE environment enabled)'
        expected, expected_weights, event = combine(x, handle, False, bias=bias, topk_weights=topk_weights)
        if event.event is not None:
            event.current_stream_wait()
        actual, actual_weights, event = combine(x, handle, use_ce, bias=bias, topk_weights=topk_weights)
        if event.event is not None:
            event.current_stream_wait()
        equal_all(actual, expected, label)
        require_all((actual_weights is None) == (expected_weights is None) == (topk_weights is None),
                    label + ' optional weight output')
        if topk_weights is not None:
            equal_all(actual_weights, expected_weights, label + ' weights')
        return expected

    def expect_rejected(fn, label, message):
        rejected = False
        try:
            fn()
        except (TypeError, ValueError, RuntimeError, AssertionError) as error:
            rejected = message in str(error)
            if rank == 0:
                print(f'EXPECTED REJECTION {label}: {error}', flush=True)
        require_all(rejected, f'{label}: explicit rejection on every rank')

    # Every case creates a fresh routing handle, including empty peer segments.
    for iteration, case in enumerate(('random', 'same_rank_experts', 'distinct_rank_experts', 'masked', 'all_masked',
                                      'empty_rank', 'all_empty', 'imbalanced', 'local_only', 'uneven')):
        x, indices = routing(case, iteration)
        recv_x, _, _, handle, _ = dispatch(x, indices)
        check_host_counts(handle, case)
        payload = random_payload(recv_x)
        expected = compare(payload, handle, case)
        if case == 'all_masked':
            equal_all(expected, torch.zeros_like(expected), 'all-masked output must be zero')
        if case == 'random':
            bias0, bias1 = torch.randn_like(x), torch.randn_like(x)
            compare(payload, handle, 'one bias', bias=bias0)
            compare(payload, handle, 'two biases', bias=(bias0, bias1))
        weights = torch.randn((payload.shape[0], args.num_topk), dtype=torch.float32, device='cuda')
        compare(payload, handle, case + ' weighted', topk_weights=weights)
        expanded_x, _, _, expanded_handle, _ = dispatch(x, indices, do_expand=True)
        expanded_payload = random_payload(expanded_x)
        check_host_counts(expanded_handle, case + ' expanded')
        compare(expanded_payload, expanded_handle, case + ' expanded')
        if case == 'random':
            compare(expanded_payload, expanded_handle, 'expanded biases', bias=(bias0, bias1))
        if case == 'random':
            compare(payload, handle, 'weighted biases', bias=(bias0, bias1), topk_weights=weights)
        del expanded_x, expanded_payload, expanded_handle, weights
        passed(case)

    # Cached dispatch reuses routing, not the current payload or its storage.
    x, indices = routing('random', 20)
    recv_x, _, _, handle, _ = dispatch(x, indices)
    new_x = torch.randn_like(x)
    cached_recv, _, _, cached_handle, _ = dispatch(new_x, handle=handle)
    check_host_counts(cached_handle, 'cached')
    require_all(tuple(cached_handle.num_recv_tokens_per_rank_list) == tuple(handle.num_recv_tokens_per_rank_list),
                'cached dispatch preserves host peer counts')
    require_all(cached_handle.ce_peer_recv_offsets_list == handle.ce_peer_recv_offsets_list and
                cached_handle.ce_recv_offsets == handle.ce_recv_offsets,
                'cached dispatch reuses compact receive offsets')
    payload = random_payload(cached_recv)
    replacement = torch.randn_like(payload)
    require_all(payload.numel() == 0 or payload.data_ptr() != replacement.data_ptr(), 'new source storage')
    compare(payload, cached_handle, 'cached first payload')
    compare(replacement, cached_handle, 'cached changed payload and storage')
    # The agreed environment switch gates the shared --num-tokens bound;
    # actual per-rank inputs are smaller and must not affect transport selection.
    expected_auto_ce = buffer._copy_engine_auto_enabled and args.num_tokens >= 1024
    require_all(cached_handle.num_max_tokens_per_rank == args.num_tokens,
                'cached handle preserves --num-tokens bound')
    require_all(buffer._resolve_combine_copy_engine(payload, cached_handle) == expected_auto_ce,
                'auto transport follows environment switch and --num-tokens threshold')
    for removed_value in (None, False, True):
        expect_rejected(lambda: buffer.combine(payload, cached_handle, use_copy_engine=removed_value),
                        f'removed per-call CE override ({removed_value})', 'use_copy_engine')
    expected = compare(payload, cached_handle, 'environment selects automatic transport', use_ce=None)
    default_result = buffer.combine(payload, cached_handle, num_sms=comm_sms, num_qps=args.num_qps,
                                    allocate_on_comm_stream=allocation)
    equal_all(wait_output(default_result), expected, 'default selects automatic transport')
    del default_result, expected
    weights = torch.randn((payload.shape[0], args.num_topk), dtype=torch.float32, device='cuda')
    compare(payload, cached_handle, 'cached weighted', topk_weights=weights)
    compare(replacement, cached_handle, 'cached changed weights', topk_weights=torch.randn_like(weights))
    # Expanded dispatch does not support cached mode. Its completed handle can
    # still be reused by multiple combine calls while routing stays unchanged.
    expanded_recv, _, _, expanded_handle, _ = dispatch(x, indices, do_expand=True)
    check_host_counts(expanded_handle, 'expanded handle reuse')
    expanded_payload = random_payload(expanded_recv)
    compare(expanded_payload, expanded_handle, 'expanded first payload')
    compare(torch.randn_like(expanded_payload), expanded_handle, 'expanded changed payload and storage')
    del expanded_recv
    passed('cached ordinary CE and repeated expanded SM fallback with changed storage')

    # Reuse one buffer across CE -> SM -> CE without synchronizing the CPU
    # between submissions, including temporary weighted and unweighted inputs.
    mixed_calls = ((payload, cached_handle, None),
                   (expanded_payload, expanded_handle, None),
                   (replacement, cached_handle, weights))
    references = [combine(value, route, False, topk_weights=weight)
                  for value, route, weight in mixed_calls]
    torch.cuda.synchronize()
    pending = [combine(value.clone(), route, True,
                       topk_weights=None if weight is None else weight.clone(),
                       async_with_compute_stream=True)
               for value, route, weight in mixed_calls]
    for result, reference in zip(pending, references):
        result[-1].current_stream_wait()
        equal_all(result[0], reference[0], 'queued CE/SM transport switch')
        require_all((result[1] is None) == (reference[1] is None), 'queued optional weights')
        if reference[1] is not None:
            equal_all(result[1], reference[1], 'queued CE/SM transport switch weights')
    del mixed_calls, references, pending
    passed('queued ordinary CE -> reduced SM -> ordinary CE on one buffer')

    # Queue calls without a CPU synchronization between CE submissions. Keep
    # the SM outputs as independent references, but release each CE input.
    payloads = [torch.randn_like(payload) for _ in range(6)]
    references = [wait_output(combine(value, cached_handle, False)) for value in payloads]
    torch.cuda.synchronize()
    pending = []
    for value in payloads:
        pending.append(combine(value.clone(), cached_handle, True, async_with_compute_stream=True))
    for iteration, (result, reference) in enumerate(zip(pending, references)):
        equal_all(wait_output(result), reference, f'queued call {iteration}')
    del pending, payloads, references
    passed('queued CE calls and temporary source tensors')

    for expanded in (False, True):
        received, _, _, route, _ = dispatch(x, indices, do_expand=expanded)
        values = [random_payload(received) for _ in range(6)]
        weight_values = [None if expanded else torch.randn(
            (value.shape[0], args.num_topk), dtype=torch.float32, device='cuda') for value in values]
        references = [combine(value, route, False, topk_weights=weight)
                      for value, weight in zip(values, weight_values)]
        torch.cuda.synchronize()
        pending = [combine(value.clone(), route, True,
                           topk_weights=None if weight is None else weight.clone(),
                           async_with_compute_stream=True)
                   for value, weight in zip(values, weight_values)]
        pressure = [torch.empty((route.num_recv_tokens, args.hidden), dtype=torch.bfloat16,
                                device='cuda').fill_(float('nan')) for _ in range(4)]
        for result, reference in zip(pending, references):
            result[-1].current_stream_wait()
            equal_all(result[0], reference[0], 'queued expanded SM fallback' if expanded else 'queued weighted CE')
            if not expanded:
                equal_all(result[1], reference[1], 'queued weights')
        del received, route, values, weight_values, references, pending, pressure
    passed('queued weighted CE and expanded SM fallback with allocator reuse')

    # Exercise both event dependencies for every layout. Producer streams create
    # temporary tensors that must survive asynchronous CE or reduced SM use.
    expected_bias = torch.randn_like(x)
    for label, route, base, source_weights in (
            ('unweighted', cached_handle, payload, None),
            ('weighted', cached_handle, payload, weights),
            ('expanded SM fallback', expanded_handle, expanded_payload, None)):
        reference = combine(base, route, False, bias=expected_bias, topk_weights=source_weights)
        producer, bias_producer = torch.cuda.Stream(), torch.cuda.Stream()
        producer.wait_stream(torch.cuda.current_stream())
        bias_producer.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(producer):
            torch.cuda._sleep(2000000)
            transient_payload = base.clone()
            transient_weights = None if source_weights is None else source_weights.clone()
            ready = buffer.capture()
        with torch.cuda.stream(bias_producer):
            torch.cuda._sleep(4000000)
            transient_bias = expected_bias.clone()
            bias_ready = buffer.capture()
        result = combine(transient_payload, route, True, bias=transient_bias,
                         topk_weights=transient_weights,
                         previous_event=ready, previous_event_before_epilogue=bias_ready,
                         allocate_on_comm_stream=True, async_with_compute_stream=True)
        del transient_payload, transient_weights, transient_bias, ready, bias_ready
        with torch.cuda.stream(producer):
            pressure = [torch.empty_like(base).fill_(float('nan')) for _ in range(4)]
            weight_pressure = [] if source_weights is None else [
                torch.empty_like(source_weights).fill_(float('nan')) for _ in range(4)]
        with torch.cuda.stream(bias_producer):
            bias_pressure = [torch.empty_like(expected_bias).fill_(float('nan')) for _ in range(4)]
        result[-1].current_stream_wait()
        equal_all(result[0], reference[0], label + ' event dependencies and allocator lifetime')
        if source_weights is not None:
            equal_all(result[1], reference[1], 'weighted event dependencies and allocator lifetime')
        producer.synchronize()
        bias_producer.synchronize()
        del pressure, weight_pressure, bias_pressure, result, reference
    del expanded_handle, expanded_payload, weights
    passed('previous_event, epilogue event, and allocator lifetime for all combine layouts')

    # Missing host plans use SM even when the environment enables CE.
    nosync_x, _, _, nosync_handle, _ = dispatch(x, indices, do_cpu_sync=False)
    nosync_payload = random_payload(nosync_x)
    torch.cuda.synchronize()
    require_all(nosync_handle.num_recv_tokens_per_rank_list is None, 'nosync handle has no host plan')
    require_all(not buffer._resolve_combine_copy_engine(nosync_payload, nosync_handle),
                'auto without a host plan selects SM')
    compare(nosync_payload, nosync_handle, 'auto without a host plan', use_ce=None)
    del nosync_x, nosync_payload, nosync_handle
    torch.cuda.synchronize()

    # Reduced SM fallback must not require CE's host plan. Keep this no-sync
    # dispatch small because its expanded allocation uses worst-case routing.
    nosync_x, _, _, nosync_handle, _ = dispatch(
        x[:16], indices[:16], do_expand=True, do_cpu_sync=False,
        num_max_tokens_per_rank=min(args.num_tokens, 16))
    nosync_payload = random_payload(nosync_x)
    require_all(nosync_handle.num_recv_tokens_per_rank_list is None, 'expanded handle has no host plan')
    compare(nosync_payload, nosync_handle, 'expanded without host plan')
    del nosync_x, nosync_payload, nosync_handle
    passed('reduced SM fallback without a CE host plan')

    # A single rank without CPU sync invalidates the CE plan for every rank.
    mixed_x, _, _, mixed_handle, _ = dispatch(
        x[:16], indices[:16], do_cpu_sync=rank != 0,
        num_max_tokens_per_rank=min(args.num_tokens, 16))
    mixed_payload = random_payload(mixed_x)
    require_all(mixed_handle.num_recv_tokens_per_rank_list is None, 'mixed CPU sync disables every CE plan')
    require_all(not buffer._resolve_combine_copy_engine(mixed_payload, mixed_handle),
                'mixed CPU sync selects SM on every rank')
    compare(mixed_payload, mixed_handle, 'mixed CPU sync auto fallback', use_ce=None)
    del mixed_x, mixed_payload, mixed_handle
    passed('auto SM fallback with mixed per-rank CPU sync')

    # Graph capture selects the original SM path. The reference call above has
    # already compiled its kernel; no CE host scheduling is captured or replayed.
    graph_reference = combine(payload, cached_handle, False)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert not buffer._resolve_combine_copy_engine(payload, cached_handle)
        graph_result = buffer.combine(payload, cached_handle, num_sms=comm_sms,
                                      num_qps=args.num_qps, allocate_on_comm_stream=allocation)
    graph.replay()
    torch.cuda.synchronize()
    equal_all(graph_result[0], graph_reference[0], 'CUDA Graph capture and replay use SM')
    del graph_result, graph_reference, graph
    passed('unsupported CE conditions fall back to SM')

    passed('ordinary CE and reduced SM fallback correctness suite')
    if rank == 0:
        print('EP_CE_SUITE_JSON=' + json.dumps(dict(
            mode=mode_id, ep=ranks, num_sms=comm_sms, tokens=args.num_tokens,
            hidden=args.hidden, experts=num_experts, topk=args.num_topk,
            auto_ce_expected=expected_auto_ce,
            fp8_dispatch=use_fp8_dispatch, allocate_on_comm_stream=allocation,
            buffer_use_fp8_dispatch=args.buffer_use_fp8_dispatch,
            allow_multiple_reduction=bool(args.allow_multiple_reduction), passed=True)), flush=True)


def generate_pre_combine_data_for_topk(src_token_global_idx: torch.Tensor,
                                       topk_position: int,
                                       num_max_tokens_per_rank: int,
                                       num_topk: int,
                                       hidden: int) -> torch.Tensor:
    """Generate one Top-K position without materializing the Top-K dimension."""
    # Keep the seed arithmetic in int64, matching generate_pre_combine_data(), whose
    # torch.arange(num_topk) promotes the full token seed tensor to int64. In int32,
    # multiplying realistic global token indices by 131071 overflows before modulo.
    token_seeds = src_token_global_idx.to(torch.int64) * num_topk + topk_position
    max_seed = dist.get_world_size() * num_max_tokens_per_rank * num_topk
    scale = ((token_seeds * 131071 % max_seed).float() + 1) / max_seed
    result = scale.unsqueeze(-1) * torch.arange(
        1, hidden + 1, device=src_token_global_idx.device, dtype=torch.float32).unsqueeze(0)
    result.add_(math.sin(float(get_global_seed())))
    result.sin_()
    return result.to(torch.bfloat16)


# noinspection PyUnusedLocal,PyShadowingNames
def enumerate_ep_modes(buffer_use_fp8_dispatch=False):
    for do_handle_copy in [1]:
        for expert_alignment in [1]:
            for use_fp8_dispatch in ((1,) if buffer_use_fp8_dispatch else (1, 0)):
                for num_bias in [0]:
                    for with_previous_event in [0]:
                        for async_with_compute_stream in [0]:
                            for allocate_on_comm_stream in ((1, ) if with_previous_event else (0, 1)):
                                yield (do_handle_copy, expert_alignment, use_fp8_dispatch, num_bias,
                                       with_previous_event, async_with_compute_stream, allocate_on_comm_stream)


def launch(buffer: deep_ep.ElasticBuffer, name: str,
           with_previous_event: int, async_with_compute_stream: int,
           params: dict):
    if with_previous_event:
        params.update(previous_event=buffer.capture())
    values = getattr(buffer, name)(**params)
    values[-1].current_stream_wait() if async_with_compute_stream else ()
    return values


def fold_expanded(expanded: Union[Tuple[torch.Tensor], torch.Tensor],
                  indices: torch.Tensor, valid_mask: torch.Tensor):
    if not isinstance(expanded, torch.Tensor):
        return tuple(fold_expanded(t, indices, valid_mask) for t in expanded)

    # Fold from the first valid expert assignment, then validate other assignments
    # one Top-K position at a time without creating [num_recv_tokens, topk, hidden].
    first_valid_position = valid_mask.to(torch.int).argmax(dim=1, keepdim=True)
    first_valid_indices = indices.gather(1, first_valid_position).squeeze(1)
    result = expanded[first_valid_indices]
    for topk_position in range(indices.shape[1]):
        valid_rows = torch.where(valid_mask[:, topk_position])[0]
        if valid_rows.numel() == 0:
            continue
        current = expanded[indices[valid_rows, topk_position]]
        assert torch.equal(current, result[valid_rows])
    return result


# noinspection PyUnboundLocalVariable,PyShadowingNames
def test_dispatch_combine(buffer: deep_ep.ElasticBuffer, args: argparse.Namespace):
    # Settings
    num_scaleout_ranks, num_scaleup_ranks = buffer.get_logical_domain_size()
    num_max_tokens_per_rank, num_tokens, hidden = args.num_tokens, max(1, args.num_tokens - dist.get_rank()), args.hidden
    num_topk, num_experts = args.num_topk, args.num_experts
    num_local_experts = num_experts // buffer.num_ranks
    num_sms = buffer.get_theoretical_num_sms(num_experts, num_topk) if args.num_sms == 0 else args.num_sms
    num_qps = buffer.get_theoretical_num_qps(num_sms) if args.num_qps == 0 else args.num_qps
    dist_print(f'Config:\n'
               f' > Ranks: {num_scaleout_ranks} x {num_scaleup_ranks}\n'
               f' > Experts: {num_topk}/{num_experts}\n'
               f' > Tokens: {num_tokens} (max: {num_max_tokens_per_rank}), hidden: {hidden}\n'
               f' > #SM: {num_sms}, #QPs: {num_qps}/{buffer.num_allocated_qps}\n',
               once_in_node=True)

    # Construct expert selections first (may have an unbalanced ratio here)
    scores = get_unbalanced_scores(num_tokens, num_experts, buffer.num_ranks, num_topk, args.unbalanced_ratio, args.precise_unbalanced_ratio)
    topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    topk_idx = topk_idx.to(deep_ep.topk_idx_t)
    if args.masked_ratio > 0:
        rand_mask = torch.rand_like(topk_idx, dtype=torch.float)
        topk_idx.masked_fill_(rand_mask < args.masked_ratio, -1)
        topk_weights.masked_fill_(topk_idx < 0, 0)

    # Run all tests
    dist_print('Running all test cases:', once_in_node=True)
    for (do_handle_copy, expert_alignment, use_fp8_dispatch, num_bias,
         with_previous_event, async_with_compute_stream, allocate_on_comm_stream) in enumerate_ep_modes(args.buffer_use_fp8_dispatch):
        dist_print(f' > Testing with '
                   f'{do_handle_copy=}, {expert_alignment=}, {use_fp8_dispatch=}, {num_bias=}, '
                   f'{with_previous_event=}, {async_with_compute_stream=}, {allocate_on_comm_stream=} ...',
                   once_in_node=True)

        # Random data
        # TODO: support top-k groups
        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
        x = per_token_cast_to_fp8(x) if use_fp8_dispatch else x
        bias = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') if num_bias == 1 else None
        if num_bias == 2:
            bias = tuple(torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') for _ in range(num_bias))
            assert len(bias) == 2   # To prevent linter warning

        # Test correctness with PCCL reference
        if not args.skip_check:
            ref_recv_x, ref_recv_topk_idx, ref_recv_topk_weights, \
                ref_recv_src_token_idx, ref_num_recv_tokens_per_rank = \
                ref_dispatch(x, topk_idx, topk_weights, num_max_tokens_per_rank, num_experts)
            ref_recv_x_size = (ref_recv_x[0] if use_fp8_dispatch else ref_recv_x).size()

            if args.allow_multiple_reduction:
                # Should be the same as the trigger condition of DeepEP's hybrid combine, which performs intra-scaleup reduction first
                if args.allow_hybrid_mode and num_scaleout_ranks > 1:
                    reduced_combine_recipe = (True, True)
                    combine_recipe = (True, True)
                else:
                    reduced_combine_recipe = (True, False)
                    combine_recipe = (True, False)
            else:
                reduced_combine_recipe = (False, False)
                combine_recipe = (True, False)
            ref_y = generate_pre_combine_data(
                dist.get_rank() * num_max_tokens_per_rank + torch.arange(num_tokens, device='cuda'),
                num_max_tokens_per_rank, num_topk, hidden)
            ref_y[topk_idx == -1] = 0
            ref_reduced_combined_y = ref_combine(
                ref_y, topk_idx,
                num_scaleout_ranks, num_scaleup_ranks, num_experts,
                bias,
                *reduced_combine_recipe
            )
            ref_combined_y = ref_combine(
                ref_y, topk_idx,
                num_scaleout_ranks, num_scaleup_ranks,
                num_experts, bias,
                *combine_recipe
            )  # Reduce within rank, then globally, for non-expand combine mode
            del ref_y
            torch.cuda.synchronize()

        # Do dispatch
        dispatch_args = dict(
            x=x, topk_idx=topk_idx, topk_weights=topk_weights,
            num_sms=num_sms, num_qps=num_qps,
            num_max_tokens_per_rank=num_max_tokens_per_rank, num_experts=num_experts,
            expert_alignment=expert_alignment,
            async_with_compute_stream=async_with_compute_stream,
            allocate_on_comm_stream=allocate_on_comm_stream,
            do_handle_copy=do_handle_copy, do_cpu_sync=args.do_cpu_sync)
        recv_x, recv_topk_idx, recv_topk_weights, handle, dispatch_event = \
            launch(buffer, 'dispatch', with_previous_event, async_with_compute_stream, dispatch_args)

        # Expanding mode
        expanded_dispatch_args = dispatch_args | dict(do_expand=True, use_tma_aligned_col_major_sf=True)
        expanded_recv_x, expanded_recv_topk_idx, expanded_recv_topk_weights, expanded_handle, expanded_dispatch_event = \
            launch(buffer, 'dispatch', with_previous_event, async_with_compute_stream, expanded_dispatch_args)
        expanded_recv_x_size = (expanded_recv_x[0] if use_fp8_dispatch else expanded_recv_x).size()

        # Cached mode
        cached_dispatch_args = dict(
            x=x,
            num_sms=num_sms, num_qps=num_qps,
            async_with_compute_stream=async_with_compute_stream,
            allocate_on_comm_stream=allocate_on_comm_stream,
            handle=handle)
        cached_recv_x, cached_recv_topk_idx, cached_recv_topk_weights, cached_handle, cached_dispatch_event = \
            launch(buffer, 'dispatch', with_previous_event, async_with_compute_stream, cached_dispatch_args)
        
        # Count the number of received tokens
        num_recv_tokens = handle.psum_num_recv_tokens_per_scaleup_rank[-1].item()
        assert num_recv_tokens == expanded_handle.psum_num_recv_tokens_per_scaleup_rank[-1].item(), \
               'Expand should not affect the number of received tokens.'
        num_expanded_tokens = expanded_handle.psum_num_recv_tokens_per_expert[-1].item()

        # Construction the input data for DeepEP combine
        src_token_global_idx = handle.recv_src_metadata[:num_recv_tokens, 0]
        if not args.skip_check:
            sorted_src_token_global_idx = torch.sort(src_token_global_idx).values
            assert torch.equal(ref_recv_src_token_idx, sorted_src_token_global_idx), \
                f'{ref_recv_src_token_idx=}, {sorted_src_token_global_idx=}'
        recv_x_for_shape = recv_x[0] if use_fp8_dispatch else recv_x
        input_for_combine_fp32 = torch.zeros(
            (num_recv_tokens, hidden), dtype=torch.float32, device='cuda')
        for topk_position in range(num_topk):
            valid_rows = torch.where(recv_topk_idx[:num_recv_tokens, topk_position] != -1)[0]
            if valid_rows.numel() == 0:
                continue
            local_y = generate_pre_combine_data_for_topk(
                src_token_global_idx[valid_rows], topk_position,
                num_max_tokens_per_rank, num_topk, hidden)
            accumulated = input_for_combine_fp32.index_select(0, valid_rows)
            accumulated += local_y.float()
            input_for_combine_fp32.index_copy_(0, valid_rows, accumulated)
            del local_y, accumulated
        input_for_combine = torch.empty_like(recv_x_for_shape, dtype=torch.bfloat16, device='cuda')
        del recv_x_for_shape
        input_for_combine[:num_recv_tokens].copy_(input_for_combine_fp32)
        del input_for_combine_fp32

        expanded_src_token_global_idx = expanded_handle.recv_src_metadata[:num_recv_tokens, 0]
        if not args.skip_check:
            sorted_expanded_src_token_global_idx = torch.sort(expanded_src_token_global_idx).values
            assert torch.equal(ref_recv_src_token_idx, sorted_expanded_src_token_global_idx), \
                f'{ref_recv_src_token_idx=}, {sorted_expanded_src_token_global_idx=}'
        input_for_expand_combine = torch.empty(
            expanded_recv_x_size, dtype=torch.bfloat16, device='cuda')
        expanded_dst_indices = expanded_handle.recv_src_metadata[:num_recv_tokens, 2:]
        for topk_position in range(num_topk):
            dst_indices = expanded_dst_indices[:, topk_position]
            valid_rows = torch.where(dst_indices >= 0)[0]
            if valid_rows.numel() == 0:
                continue
            local_y = generate_pre_combine_data_for_topk(
                expanded_src_token_global_idx[valid_rows], topk_position,
                num_max_tokens_per_rank, num_topk, hidden)
            input_for_expand_combine[dst_indices[valid_rows]] = local_y
            del local_y
        del expanded_dst_indices

        # Do combine
        combine_args = dict(
            x=input_for_combine, topk_weights=recv_topk_weights, bias=bias,
            handle=handle,
            num_sms=num_sms, num_qps=num_qps,
            async_with_compute_stream=async_with_compute_stream,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
        unweighted_combine_args = combine_args | dict(topk_weights=None)
        ordinary_ce = uses_copy_engine(buffer, combine_args)
        unweighted_ce = uses_copy_engine(buffer, unweighted_combine_args)
        # Check both routes collectively before any rank enters combine.
        if args.test_ce_cases and not all_ranks_true(buffer.group, ordinary_ce and unweighted_ce):
            raise RuntimeError('--test-ce-cases requires CE on every rank for ordinary combine with and without weights. '
                               'Set EP_USE_COPY_ENGINE=1 and use a CE-eligible configuration.')

        # Cover ordinary BF16 combine both with and without the optional weights.
        combined_x, combined_topk_weights, combine_event = \
            launch(buffer, 'combine', with_previous_event, async_with_compute_stream, combine_args)
        unweighted_combined_x, unweighted_weights, unweighted_event = \
            launch(buffer, 'combine', with_previous_event, async_with_compute_stream, unweighted_combine_args)

        # Reduced combine
        reduced_combine_args = dict(
            x=input_for_expand_combine, bias=bias,
            handle=expanded_handle,
            num_sms=num_sms, num_qps=num_qps,
            async_with_compute_stream=async_with_compute_stream,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
        reduced_combined_x, reduced_combined_topk_weights, reduced_combine_event = \
            launch(buffer, 'combine', with_previous_event, async_with_compute_stream, reduced_combine_args)

        assert not (args.dump_profile_traces and args.skip_perf_test), '`--skip-perf-test` should not be specified when `--dump-profile-traces` is provided'
        if not args.skip_perf_test:
            # Sparse data generation can leave large inactive blocks in the caching allocator.
            # All preceding work is complete here, so release those blocks before profiling.
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

            # Profiling
            def get_trace_path(prefix: str):
                return None if not args.dump_profile_traces else f'{args.dump_profile_traces}/{prefix}_rank{buffer.rank_idx}.json'

            # Calculate the number of tokens that are sent to the other scaleout peers
            dst_scaleout_rank_idx = topk_idx // (num_experts // num_scaleout_ranks)
            num_scaleout_send_tokens = 0
            for i in range(num_scaleout_ranks if num_scaleout_ranks > 1 else 0):
                if args.ignore_local_traffic and i == dist.get_rank() // num_scaleup_ranks:
                    continue
                num_scaleout_send_tokens += (dst_scaleout_rank_idx == i).any(dim=1).sum().item()

            # Calculate the number of tokens that are received via the other scaleup peers
            num_scaleup_recv_tokens = num_recv_tokens
            if args.ignore_local_traffic:
                num_scaleup_recv_tokens -= (src_token_global_idx // num_max_tokens_per_rank % num_scaleup_ranks == dist.get_rank() % num_scaleup_ranks).sum().item()

            # Test dispatch performance
            num_bytes_per_dispatch_token = safe_div(count_bytes(recv_x, recv_topk_idx, recv_topk_weights), recv_topk_idx.size(0))
            num_scaleup_bytes = num_bytes_per_dispatch_token * num_scaleup_recv_tokens  # Received via scaleup
            num_scaleout_bytes = num_bytes_per_dispatch_token * num_scaleout_send_tokens    # Send via scaleout
            t, copy_t = bench_kineto(lambda: buffer.dispatch(**dispatch_args),
                                    kernel_names=('dispatch_impl', 'dispatch_copy_epilogue_impl'),
                                    barrier_comm_profiling=True, barrier=buffer.barrier, trace_path=get_trace_path('dispatch'))
            dist_print(f'   * EP: {buffer.rank_idx:3}/{buffer.num_ranks} | '
                    f'dispatch: '
                    f'{num_scaleout_bytes / t / 1e9:.0f} GB/s (SO), '
                    f'{num_scaleup_bytes / t / 1e9:.0f} GB/s (SU), {t * 1e6:.3f} us, {num_scaleup_bytes:.0f} bytes | '
                    f'copy: {2 * num_recv_tokens * num_bytes_per_dispatch_token / copy_t / 1e9:.0f} GB/s, {copy_t * 1e6:.3f} us')

            # Test expanded dispatch performance
            num_bytes_per_dispatch_token_meta = safe_div(count_bytes(expanded_handle.recv_src_metadata), expanded_handle.recv_src_metadata.size(0))
            t, copy_t = bench_kineto(lambda: buffer.dispatch(**expanded_dispatch_args),
                                    kernel_names=('dispatch_impl', 'dispatch_copy_epilogue_impl'),
                                    barrier_comm_profiling=True, barrier=buffer.barrier, trace_path=get_trace_path('expanded_dispatch'))
            dist_print(f'   - EP: {buffer.rank_idx:3}/{buffer.num_ranks} | '
                    f'expanded dispatch: '
                    f'{num_scaleout_bytes / t / 1e9:.0f} GB/s (SO), '
                    f'{num_scaleup_bytes / t / 1e9:.0f} GB/s (SU), {t * 1e6:.3f} us, {num_scaleup_bytes:.0f} bytes | '
                    f'copy: {(num_recv_tokens * (num_bytes_per_dispatch_token_meta + num_bytes_per_dispatch_token) + num_expanded_tokens * num_bytes_per_dispatch_token) / copy_t / 1e9:.0f} GB/s, {copy_t * 1e6:.3f} us')

            # Test cached dispatch performance
            t, copy_t = bench_kineto(lambda: buffer.dispatch(**cached_dispatch_args),
                                    kernel_names=('dispatch_impl', 'dispatch_copy_epilogue_impl'),
                                    barrier_comm_profiling=True, barrier=buffer.barrier, trace_path=get_trace_path('cached_dispatch'))
            dist_print(f'   # EP: {buffer.rank_idx:3}/{buffer.num_ranks} | '
                    f'cached dispatch: '
                    f'{num_scaleout_bytes / t / 1e9:.0f} GB/s (SO), '
                    f'{num_scaleup_bytes / t / 1e9:.0f} GB/s (SU), {t * 1e6:.3f} us, {num_scaleup_bytes:.0f} bytes | '
                    f'copy: {2 * num_scaleup_bytes / copy_t / 1e9:.0f} GB/s, {copy_t * 1e6:.3f} us')

            # Test combine performance
            num_bytes_per_combine_token = safe_div(
                count_bytes(input_for_combine, recv_topk_weights), input_for_combine.size(0))
            num_bias_bytes = count_bytes(bias)
            num_reduction_write_bytes = count_bytes(combined_x, combined_topk_weights)

            def get_combine_bytes(is_expand_mode: bool) -> Tuple[float, float, float]:
                num_experts_per_rank = num_experts // (num_scaleup_ranks * num_scaleout_ranks)
                num_experts_per_scaleout_rank = num_experts_per_rank * num_scaleup_ranks

                def get_unique_and_valid_dst_count(dst_idx: torch.Tensor,
                                                   ignored_nums_l: Optional[int] = None, ignored_nums_r: Optional[int] = None,
                                                   max_num_in_dst_idx: int = num_experts - 1) -> int:
                    """
                    Get the number of valid destinations, with deduplication within each token and numbers within `[ignored_nums_l, ignored_nums_r)` being ignored
                    """
                    dst_idx = dst_idx.clone()
                    ignore_mask = dst_idx == -1
                    if args.ignore_local_traffic and ignored_nums_l is not None:
                        assert ignored_nums_r is not None
                        ignore_mask |= ((dst_idx >= ignored_nums_l) & (dst_idx < ignored_nums_r))
                    dst_idx = dst_idx + torch.arange(0, dst_idx.shape[0], dtype=dst_idx.dtype, device=dst_idx.device).unsqueeze(-1) * (max_num_in_dst_idx + 1)  # So that different rows will have different values
                    dst_idx[ignore_mask] = dst_idx[0][0].item()  # So that these `-1`s won't affect the count of unique numbers
                    return torch.unique(dst_idx, sorted=False).numel()
                
                if not args.allow_multiple_reduction:
                    # No multiple reduction
                    if not is_expand_mode:
                        num_scaleup_tokens = num_scaleup_recv_tokens
                        num_scaleout_tokens = get_unique_and_valid_dst_count(
                            topk_idx // num_experts_per_rank, buffer.scaleout_rank_idx * num_scaleup_ranks, (buffer.scaleout_rank_idx + 1) * num_scaleup_ranks)
                        num_reduction_read_tokens = get_unique_and_valid_dst_count(topk_idx // num_experts_per_rank)
                    else:
                        tokens_src_rank_idx = src_token_global_idx//num_max_tokens_per_rank
                        if args.ignore_local_traffic:
                            num_scaleup_tokens = (recv_topk_idx[:num_recv_tokens] != -1)[tokens_src_rank_idx % num_scaleup_ranks != buffer.scaleup_rank_idx].sum().item()
                        else:
                            num_scaleup_tokens = (recv_topk_idx[:num_recv_tokens] != -1).sum().item()
                        num_scaleout_tokens = get_unique_and_valid_dst_count(
                            topk_idx, buffer.scaleout_rank_idx * num_experts_per_scaleout_rank, (buffer.scaleout_rank_idx + 1) * num_experts_per_scaleout_rank)
                        num_reduction_read_tokens = get_unique_and_valid_dst_count(topk_idx)
                else:
                    # With `allow_multiple_reduction`, "combine" has exactly the same number of tokens as "dispatch"
                    num_scaleup_tokens = num_scaleup_recv_tokens
                    num_scaleout_tokens = num_scaleout_send_tokens
                    if args.allow_hybrid_mode:
                        num_reduction_read_tokens = get_unique_and_valid_dst_count(topk_idx // num_experts_per_scaleout_rank)
                    else:
                        num_reduction_read_tokens = get_unique_and_valid_dst_count(topk_idx // num_experts_per_rank)
                if not args.ignore_local_traffic and num_scaleout_ranks == 1:
                    num_scaleout_tokens = 0
                return num_scaleout_tokens * num_bytes_per_combine_token, num_scaleup_tokens * num_bytes_per_combine_token, num_reduction_read_tokens * num_bytes_per_combine_token

            if uses_copy_engine(buffer, combine_args):
                # DMA is absent from these kernel-only figures.
                reduce_t = bench_kineto(lambda: buffer.combine(**combine_args),
                    kernel_names='combine_reduce_epilogue_impl',
                    barrier_comm_profiling=True, barrier=buffer.barrier, trace_path=get_trace_path('combine'))
                dist_print(f'   CE EP: {buffer.rank_idx:3}/{buffer.num_ranks} | weighted combine: '
                           f'reduce: {reduce_t * 1e6:.3f} us (kernel only; CE copies excluded)')
            else:
                num_scaleout_bytes, num_scaleup_bytes, num_reduction_read_bytes = get_combine_bytes(False)
                t, copy_t = bench_kineto(lambda: buffer.combine(**combine_args),
                                        kernel_names=('combine_impl', 'combine_reduce_epilogue_impl'),
                                        barrier_comm_profiling=True, barrier=buffer.barrier, trace_path=get_trace_path('combine'))
                dist_print(f'   @ EP: {buffer.rank_idx:3}/{buffer.num_ranks} | '
                        f'combine: '
                        f'{num_scaleout_bytes / t / 1e9:.0f} GB/s (SO), '
                        f'{num_scaleup_bytes / t / 1e9:.0f} GB/s (SU), {t * 1e6:.3f} us, {num_scaleup_bytes:.0f} bytes | '
                        f'reduce: {(num_bias_bytes + num_reduction_read_bytes + num_reduction_write_bytes) / copy_t / 1e9:.0f} GB/s, {copy_t * 1e6:.3f} us')

            # Reduced combine always uses the original SM transport.
            num_scaleout_bytes, num_scaleup_bytes, num_reduction_read_bytes = get_combine_bytes(True)
            t, copy_t = bench_kineto(lambda: buffer.combine(**reduced_combine_args),
                                    kernel_names=('combine_impl', 'combine_reduce_epilogue_impl'),
                                    barrier_comm_profiling=True, barrier=buffer.barrier, trace_path=get_trace_path('reduced_combine'))
            dist_print(f'   + EP: {buffer.rank_idx:3}/{buffer.num_ranks} | '
                    f'reduced combine: '
                    f'{num_scaleout_bytes / t / 1e9:.0f} GB/s (SO), '
                    f'{num_scaleup_bytes / t / 1e9:.0f} GB/s (SU), {t * 1e6:.3f} us, {num_scaleup_bytes:.0f} bytes | '
                    f'reduce: {(num_bias_bytes + num_reduction_read_bytes + num_reduction_write_bytes) / copy_t / 1e9:.0f} GB/s, {copy_t * 1e6:.3f} us')
            # Full API time includes allocation, CE copies, joins and reduction.
            # Kineto reports kernel work; these intervals also cover CE DMA and joins.
            for label, params in (('unweighted combine', unweighted_combine_args),
                                  ('weighted combine', combine_args),
                                  ('reduced combine', reduced_combine_args)):
                bench_combine_api(buffer, params, label, args,
                                  use_fp8_dispatch, allocate_on_comm_stream)
            dist_print(once_in_node=True)

        # Checks
        # NOTES: we do checks after the performance tests, as we may modify some tensors
        if not args.skip_check:
            # Handle copy checks
            assert (topk_idx.data_ptr() != handle.topk_idx.data_ptr()) == do_handle_copy
            assert (topk_idx.data_ptr() != cached_handle.topk_idx.data_ptr()) == do_handle_copy
            assert handle.topk_idx.data_ptr() == cached_handle.topk_idx.data_ptr()

            # Make the valid part of the whole tensor for no CPU sync mode
            if not args.do_cpu_sync:
                if use_fp8_dispatch:
                    recv_x = (recv_x[0][:num_recv_tokens], recv_x[1][:num_recv_tokens])
                    cached_recv_x = (cached_recv_x[0][:num_recv_tokens], cached_recv_x[1][:num_recv_tokens])
                else:
                    recv_x = recv_x[:num_recv_tokens]
                    cached_recv_x = cached_recv_x[:num_recv_tokens]
                recv_topk_idx = recv_topk_idx[:num_recv_tokens]
                recv_topk_weights = recv_topk_weights[:num_recv_tokens]
                cached_recv_topk_idx = cached_recv_topk_idx[:num_recv_tokens]
                handle.recv_src_metadata = handle.recv_src_metadata[:num_recv_tokens]
                expanded_handle.recv_src_metadata = expanded_handle.recv_src_metadata[:num_recv_tokens]

            # Make sure deterministic mode works by doing the dispatch twice
            if args.deterministic:
                recv_x_twice, recv_topk_idx_twice, recv_topk_weights_twice, handle_twice, dispatch_event_twice = \
                    launch(buffer, 'dispatch', with_previous_event, async_with_compute_stream, dispatch_args)
                if not args.do_cpu_sync:
                    assert num_recv_tokens == handle_twice.psum_num_recv_tokens_per_scaleup_rank[-1].item()
                    handle_twice.recv_src_metadata = handle_twice.recv_src_metadata[:num_recv_tokens]
                assert torch.equal(handle.recv_src_metadata[:, :2], handle_twice.recv_src_metadata[:, :2])

            # Test cumulative stats counter
            cumulative_local_expert_recv_stats = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
            dispatch_args['cumulative_local_expert_recv_stats'] = cumulative_local_expert_recv_stats
            launch(buffer, 'dispatch', with_previous_event, async_with_compute_stream, dispatch_args)

            # Expanded checks
            assert expanded_recv_topk_idx is None
            assert expanded_handle.recv_src_metadata.size(0) == num_recv_tokens
            expanded_indices = expanded_handle.recv_src_metadata[:, 2:]
            expanded_mask = expanded_indices >= 0
            expanded_safe_indices = expanded_indices.clone()
            expanded_safe_indices[~expanded_mask] = 0
            expanded_recv_x = fold_expanded(expanded_recv_x, expanded_safe_indices, expanded_mask)
            expanded_recv_topk_weights = expanded_recv_topk_weights[expanded_safe_indices]

            # Cached checks
            if use_fp8_dispatch:
                assert torch.equal(recv_x[0], cached_recv_x[0])
                assert torch.equal(recv_x[1], cached_recv_x[1])
            else:
                assert torch.equal(recv_x, cached_recv_x)
            assert torch.equal(recv_topk_idx, cached_recv_topk_idx)
            assert torch.equal(handle.dst_buffer_slot_idx, cached_handle.dst_buffer_slot_idx)
            assert torch.equal(handle.psum_num_recv_tokens_per_scaleup_rank, cached_handle.psum_num_recv_tokens_per_scaleup_rank)
            assert handle.num_recv_tokens_per_expert_list == cached_handle.num_recv_tokens_per_expert_list

            # Check dispatch expert count
            recv_x_size = (recv_x[0] if use_fp8_dispatch else recv_x).size()
            assert recv_x_size == ref_recv_x_size, f'{recv_x_size=}, {ref_recv_x_size=}'
            assert recv_x_size[0] == num_recv_tokens
            for i in range(num_local_experts if args.do_cpu_sync else 0):
                ref_count = (ref_recv_topk_idx == i).sum().item()
                aligned_ref_count = align(ref_count, expert_alignment)
                assert ref_count == cumulative_local_expert_recv_stats[i].item(),\
                    f'{i}, {ref_count}, {cumulative_local_expert_recv_stats[i].item()}'
                assert aligned_ref_count == handle.num_recv_tokens_per_expert_list[i]
            psum_num_recv_tokens_per_expert_list = [0] + handle.psum_num_recv_tokens_per_expert.tolist()
            expanded_psum_num_recv_tokens_per_expert_list = [0] + expanded_handle.psum_num_recv_tokens_per_expert.tolist()
            for i in range(num_local_experts):
                ref_count = (ref_recv_topk_idx == i).sum().item()
                count = psum_num_recv_tokens_per_expert_list[i + 1] - psum_num_recv_tokens_per_expert_list[i]
                expanded_count = (expanded_psum_num_recv_tokens_per_expert_list[i + 1] -
                                  align(expanded_psum_num_recv_tokens_per_expert_list[i], expert_alignment))
                assert align(ref_count, expert_alignment) == count, f'{buffer.rank_idx=}, {i=}, {ref_count=}, {count=}'
                assert ref_count == expanded_count, f'{ref_count=}, {expanded_count=}'

            # Check dispatch scale-up received token psum
            psum_num_recv_tokens_per_scaleup_rank_list = [0] + handle.psum_num_recv_tokens_per_scaleup_rank.tolist()
            for i in range(num_scaleup_ranks):
                count = psum_num_recv_tokens_per_scaleup_rank_list[i + 1] - psum_num_recv_tokens_per_scaleup_rank_list[i]
                ref_count = sum(ref_num_recv_tokens_per_rank[i::num_scaleup_ranks])
                assert count == ref_count, f'{ref_count=}, {count=}'

            # Check dispatch data
            for check_recv_x, check_recv_topk_idx, check_recv_topk_weights, check_handle in (
                (expanded_recv_x, None, expanded_recv_topk_weights, expanded_handle),  # Expanded
                (recv_x, recv_topk_idx, recv_topk_weights, handle),  # Unexpanded
            ):
                for i in range(buffer.num_ranks):
                    rank_start_idx = sum(ref_num_recv_tokens_per_rank[:i])
                    rank_end_idx = rank_start_idx + ref_num_recv_tokens_per_rank[i]
                    sorted_metadata = torch.sort(check_handle.recv_src_metadata[:, 0])
                    sorted_indices = sorted_metadata.indices[rank_start_idx:rank_end_idx]
                    sorted_values = sorted_metadata.values[rank_start_idx:rank_end_idx]
                    assert torch.equal(ref_recv_src_token_idx[rank_start_idx:rank_end_idx], sorted_values)

                    # Data should be bitwise identical
                    check_list = [(ref_recv_topk_weights, check_recv_topk_weights, True)]
                    if check_recv_topk_idx is not None:
                        check_list.append((ref_recv_topk_idx, check_recv_topk_idx, False))
                    if use_fp8_dispatch:
                        check_list.append((ref_recv_x[0], check_recv_x[0], False))
                        check_list.append((ref_recv_x[1], check_recv_x[1], False))
                    else:
                        check_list.append((ref_recv_x, check_recv_x, False))
                    ref_mask = ref_recv_topk_idx[rank_start_idx:rank_end_idx] < 0
                    for ref_t, t, do_mask in check_list:
                        ref_t = ref_t[rank_start_idx:rank_end_idx]
                        t = t[sorted_indices]
                        if do_mask:
                            ref_t = ref_t.masked_fill(ref_mask, 0)
                            t = t.masked_fill(ref_mask, 0)
                        assert torch.equal(ref_t, t), f'{ref_t=}, {t=}'

            # Combined data should also be bitwise-identical
            assert unweighted_weights is None
            assert torch.equal(unweighted_combined_x, ref_combined_y)
            assert torch.equal(unweighted_combined_x, combined_x)
            assert torch.equal(combined_x, ref_combined_y), \
                f'Diff: {calc_diff(combined_x, ref_combined_y)}'
            assert torch.equal(reduced_combined_x, ref_reduced_combined_y), \
                f'Diff: {calc_diff(reduced_combined_x, ref_reduced_combined_y)}'
            assert torch.equal(combined_topk_weights, topk_weights), \
                f'{calc_diff(combined_topk_weights, topk_weights)}'

        reduced_ce = uses_copy_engine(buffer, reduced_combine_args)
        assert not reduced_ce, 'Expanded/reduced combine must always use SM'
        enabled = getattr(buffer, '_copy_engine_auto_enabled', False)
        if not enabled:
            assert not ordinary_ce and not unweighted_ce, 'Disabled environment must use SM'
        if not args.skip_check and buffer.rank_idx == 0:
            print('EP_ENV_ONLY_SUITE_JSON=' + json.dumps(dict(
                env=os.environ.get('EP_USE_COPY_ENGINE'),
                agreed_ce_enabled=enabled,
                ordinary_ce=ordinary_ce, unweighted_ce=unweighted_ce, reduced_ce=reduced_ce,
                fp8_dispatch=use_fp8_dispatch, allocate_on_comm_stream=allocate_on_comm_stream,
                buffer_use_fp8_dispatch=args.buffer_use_fp8_dispatch,
                ep=buffer.num_ranks, tokens=args.num_tokens, passed=True)), flush=True)

        # Explicitly drop references to argument dicts, handles, and output tensors so
        # the next iteration does not overlap with large tensors from the previous round
        # while computing assignment right-hand sides.
        del x, bias
        del dispatch_args, expanded_dispatch_args, cached_dispatch_args
        del combine_args, reduced_combine_args, unweighted_combine_args
        del unweighted_combined_x, unweighted_weights, unweighted_event
        del src_token_global_idx, expanded_src_token_global_idx, dst_indices, valid_rows
        del recv_x, recv_topk_idx, recv_topk_weights, handle, dispatch_event
        del expanded_recv_x, expanded_recv_topk_weights, expanded_handle, expanded_dispatch_event
        del cached_recv_x, cached_recv_topk_idx, cached_recv_topk_weights, cached_handle, cached_dispatch_event
        del input_for_combine, input_for_expand_combine
        del combined_x, combined_topk_weights, combine_event
        del reduced_combined_x, reduced_combined_topk_weights, reduced_combine_event
        if not args.skip_check:
            del ref_recv_x, ref_recv_topk_idx, ref_recv_topk_weights
            del ref_recv_src_token_idx, ref_num_recv_tokens_per_rank
            del ref_combined_y, ref_reduced_combined_y
            del check_recv_x, check_recv_topk_idx, check_recv_topk_weights, check_handle
            del check_list, ref_t, t
            if args.deterministic:
                del recv_x_twice, recv_topk_idx_twice, recv_topk_weights_twice
                del handle_twice, dispatch_event_twice

        if args.test_ce_cases:
            # Extra CE routing must not change the next native mode's input seed.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                test_ce_combine_cases(buffer, args, use_fp8_dispatch, allocate_on_comm_stream)

        # Break on the first test case
        if args.test_first_only:
            break
    dist_print('', once_in_node=True)


# noinspection PyUnboundLocalVariable,PyShadowingNames
@torch.inference_mode()
def test_loop(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks, seed=args.seed)
    def construct_elastic_buffer():
        buffer = deep_ep.ElasticBuffer(group,
                                     num_max_tokens_per_rank=args.num_tokens, hidden=args.hidden, num_topk=args.num_topk,
                                     use_fp8_dispatch=args.buffer_use_fp8_dispatch,
                                     deterministic=args.deterministic,
                                     allow_hybrid_mode=args.allow_hybrid_mode,
                                     allow_multiple_reduction=args.allow_multiple_reduction,
                                     prefer_overlap_with_compute=bool(args.prefer_overlap_with_compute),
                                     sl_idx=args.sl_idx,
                                     num_allocated_qps=max(args.num_allocated_qps, args.num_qps),
                                     explicitly_destroy=True,
                                     num_gpu_timeout_secs=args.num_gpu_timeout_secs,
                                     num_cpu_timeout_secs=args.num_cpu_timeout_secs)
        if args.buffer_use_fp8_dispatch:
            expected_bytes = deep_ep.ElasticBuffer.get_buffer_size_hint(
                group, args.num_tokens, args.hidden, args.num_topk, use_fp8_dispatch=True,
                allow_hybrid_mode=args.allow_hybrid_mode,
                allow_multiple_reduction=args.allow_multiple_reduction)
            assert buffer.num_bytes == expected_bytes, 'FP8 test must use the original FP8 buffer hint'
            row_bytes = args.hidden * 2 + args.num_topk * 4
            if rank_idx == 0:
                print('EP_BUFFER_CAPACITY_JSON=' + json.dumps(dict(
                    ep=num_ranks, tokens=args.num_tokens, hidden=args.hidden, topk=args.num_topk,
                    buffer_use_fp8_dispatch=True, allocated_bytes=buffer.num_bytes,
                    fp8_hint_bytes=expected_bytes,
                    fixed_rank_ce_bytes=num_ranks * args.num_tokens * row_bytes,
                    compact_ce_bytes=min(num_ranks, args.num_topk) * args.num_tokens * row_bytes)), flush=True)
        return buffer

    buffer = None
    try:
        buffer = construct_elastic_buffer()

        # Warning in case of precise unbalanced ratio
        if args.precise_unbalanced_ratio:
            dist_print('\033[33mWarning: Using precise unbalanced ratio mode. '
                       'Test data is manually constructed and may differ from real world distribution.\033[0m',
                       once_in_node=True)

        # Test MoE kernels
        test_dispatch_combine(buffer, args)

        # Pressure tests
        for seed in range(int(1e9) if args.do_pressure_test else 0):
            if not args.reuse_elastic_buffer:
                # Recreate elastic buffer
                buffer.destroy()
                buffer = construct_elastic_buffer()

            assert not args.skip_check
            dist_print(f'Testing with {seed=} ...', once_in_node=True)
            init_seed(seed)
            test_dispatch_combine(buffer, args)
    finally:
        try:
            if buffer is not None and buffer.runtime is not None:
                buffer.destroy()
        finally:
            dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Test elastic EP kernels. EP_USE_COPY_ENGINE=1 opts into eligible ordinary CE; '
                    'the default is SM. Expanded/reduced combine always uses SM.')

    # Resource settings
    parser.add_argument('--num-processes', type=int, default=8, help='Number of processes to spawn (default: 8)')
    parser.add_argument('--num-sms', type=int, default=0, help='Number of SMs to use (0 means auto)')
    parser.add_argument('--num-qps', type=int, default=0, help='Number of QPs to use (0 means auto)')
    parser.add_argument('--num-allocated-qps', type=int, default=0, help='Number of QPs to allocate (0 means auto)')
    parser.add_argument('--num-gpu-timeout-secs', type=int, default=100, help='Timeout in seconds (GPU side)')
    parser.add_argument('--num-cpu-timeout-secs', type=int, default=100, help='Timeout in seconds (CPU side)')
    parser.add_argument('--sl-idx', type=int, default=0, help='SL index')

    # Model settings
    parser.add_argument('--num-tokens', type=int, default=4096, help='Number of tokens')
    parser.add_argument('--hidden', type=int, default=7168, help='Hidden dimension size')
    parser.add_argument('--num-topk', type=int, default=6, help='Number of top-k experts')
    parser.add_argument('--num-experts', type=int, default=256, help='Number of experts')

    # Scenario settings
    parser.add_argument('--do-cpu-sync', type=int, default=1, help='Whether to do CPU sync')
    parser.add_argument('--allow-hybrid-mode', type=int, default=1, help='Whether to allow hybrid mode')
    parser.add_argument('--allow-multiple-reduction', type=int, default=1, help='Whether to allow multiple reductions')
    parser.add_argument('--prefer-overlap-with-compute', type=int, default=0, help='Whether to prefer overlap with compute')
    parser.add_argument('--deterministic', action='store_true', help='Use deterministic algorithm')
    parser.add_argument('--buffer-use-fp8-dispatch', action='store_true',
                        help='Allocate the original FP8 dispatch/SM combine buffer hint and test only FP8 dispatch modes')

    # Test settings
    parser.add_argument('--seed', type=int, default=0, help='Default seed for pressure tests')
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--skip-check', action='store_true', help='Whether to skip correctness checks')
    checks.add_argument('--test-ce-cases', action='store_true',
                        help='Require CE on every rank and run extra checks with a second SM reference buffer')
    parser.add_argument('--skip-perf-test', action='store_true', help='Whether to skip performance tests')
    parser.add_argument('--do-pressure-test', action='store_true', help='Whether to do pressure test')
    parser.add_argument('--reuse-elastic-buffer', action='store_true', help='Whether to reuse elastic buffer for each test')
    parser.add_argument('--test-first-only', action='store_true', help='Only test the first case')
    parser.add_argument('--unbalanced-ratio', type=float, default=1.0, help='The MoE unbalanced ratio')
    parser.add_argument('--precise-unbalanced-ratio', action='store_true', help='Generate topk index with precise unbalanced ratio')
    parser.add_argument('--masked-ratio', type=float, default=0.0, help='Mask some expert selections')
    parser.add_argument('--dump-profile-traces', type=str, default='', help='Dump profiling trace JSONs')
    parser.add_argument('--dump-api-json', action='store_true',
                        help='Print detailed combine API samples and summary JSON in addition to concise timing summaries')
    parser.add_argument('--ignore-local-traffic', action='store_true', help='Whether to ignore local traffic during bandwidth calculation')
    args = parser.parse_args()

    # Create dump trace directories
    if args.dump_profile_traces:
        os.makedirs(args.dump_profile_traces, exist_ok=True)

    # Launch test processes
    num_processes = args.num_processes
    spawn_with_store(test_loop, args=(num_processes, args), nprocs=num_processes)
