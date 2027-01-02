"""Standalone full-API combine benchmark and optional Copy Engine correctness tests."""
import json
import os
import statistics
import time

import torch
import torch.distributed as dist

import deep_ep
import test_ep
from deep_ep.utils.math import per_token_cast_to_fp8
from deep_ep.utils.testing import flush_l2_cache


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
        if handle.do_expand:
            require_all(handle._ce_plan is None, f'{label}: expanded dispatch has no CE plan')
            return
        require_all(handle._ce_plan is not None, f'{label}: ordinary dispatch has a CE plan')
        counts = handle.num_recv_tokens_per_rank_list
        prefix = handle.psum_num_recv_tokens_per_scaleup_rank.cpu().tolist()
        expected = [end - start for start, end in zip([0] + prefix[:-1], prefix)]
        require_all(counts is not None and list(counts) == expected, f'{label}: CPU peer counts')
        require_all(sum(counts) == handle.num_recv_tokens, f'{label}: exact receive count')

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
    require_all(cached_handle._ce_plan is handle._ce_plan, 'cached dispatch shares the original CE plan')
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
    require_all(nosync_handle._ce_plan is None, 'nosync handle has no host plan')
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
    require_all(nosync_handle._ce_plan is None, 'expanded handle has no host plan')
    compare(nosync_payload, nosync_handle, 'expanded without host plan')
    del nosync_x, nosync_payload, nosync_handle
    passed('reduced SM fallback without a CE host plan')

    # A single rank without CPU sync invalidates the CE plan for every rank.
    mixed_x, _, _, mixed_handle, _ = dispatch(
        x[:16], indices[:16], do_cpu_sync=rank != 0,
        num_max_tokens_per_rank=min(args.num_tokens, 16))
    mixed_payload = random_payload(mixed_x)
    require_all(mixed_handle._ce_plan is None, 'mixed CPU sync disables every CE plan')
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


class CombineSuite:
    """Exercise both ordinary layouts without retaining tensors between EP modes."""

    def __init__(self, buffer, args):
        self.buffer = buffer
        self.args = args

    def check_routes(self, params):
        # Check both routes collectively before any rank enters combine.
        self.ordinary_ce = uses_copy_engine(self.buffer, params)
        self.unweighted_ce = uses_copy_engine(self.buffer, params | dict(topk_weights=None))
        if self.args.test_ce_cases and not all_ranks_true(self.buffer.group, self.ordinary_ce and self.unweighted_ce):
            raise RuntimeError('--test-ce-cases requires CE on every rank for ordinary combine with and without weights. '
                               'Set EP_USE_COPY_ENGINE=1 and use a CE-eligible configuration.')
        if not (getattr(self.buffer, '_copy_engine_auto_enabled', False) and
                getattr(self.buffer, '_copy_engine_auto_supported', False)):
            assert not self.ordinary_ce and not self.unweighted_ce, 'Disabled or unsupported CE must use SM'
            assert getattr(params['handle'], '_ce_plan', None) is None, 'SM must not retain a CE plan'

    def run(self, weighted, reduced, combined_x, use_fp8_dispatch, with_previous_event):
        self.reduced_ce = uses_copy_engine(self.buffer, reduced)
        assert not self.reduced_ce, 'Expanded/reduced combine must always use SM'
        assert getattr(reduced['handle'], '_ce_plan', None) is None, 'Expanded dispatch must not retain a CE plan'
        unweighted = weighted | dict(topk_weights=None)
        if not self.args.skip_check:
            # The shared EP checks compare combined_x to the PCCL reference.
            output, weights, event = test_ep.launch(self.buffer, 'combine', with_previous_event,
                                                    unweighted['async_with_compute_stream'], unweighted)
            assert weights is None
            assert torch.equal(output, combined_x)
            del output, weights, event

        if not self.args.skip_perf_test:
            for label, params in (('unweighted combine', unweighted),
                                  ('weighted combine', weighted),
                                  ('reduced combine', reduced)):
                bench_combine_api(self.buffer, params, label, self.args,
                                  use_fp8_dispatch, weighted['allocate_on_comm_stream'])

    def finish_mode(self, use_fp8_dispatch, allocate_on_comm_stream):
        buffer, args = self.buffer, self.args
        if not args.skip_check and buffer.rank_idx == 0:
            print('EP_ENV_ONLY_SUITE_JSON=' + json.dumps(dict(
                env=os.environ.get('EP_USE_COPY_ENGINE'),
                agreed_ce_enabled=getattr(buffer, '_copy_engine_auto_enabled', False),
                ordinary_ce=self.ordinary_ce, unweighted_ce=self.unweighted_ce, reduced_ce=self.reduced_ce,
                fp8_dispatch=use_fp8_dispatch, allocate_on_comm_stream=allocate_on_comm_stream,
                buffer_use_fp8_dispatch=args.buffer_use_fp8_dispatch,
                ep=buffer.num_ranks, tokens=args.num_tokens, passed=True)), flush=True)

        if args.test_ce_cases:
            # Extra CE routing must not change the next native mode's input seed.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                test_ce_combine_cases(buffer, args, use_fp8_dispatch, allocate_on_comm_stream)


def test_dispatch_combine(buffer, args):
    if args.buffer_use_fp8_dispatch:
        expected_bytes = deep_ep.ElasticBuffer.get_buffer_size_hint(
            buffer.group, args.num_tokens, args.hidden, args.num_topk, use_fp8_dispatch=True,
            allow_hybrid_mode=args.allow_hybrid_mode,
            allow_multiple_reduction=args.allow_multiple_reduction)
        assert buffer.num_bytes == expected_bytes, 'FP8 test must use the original FP8 buffer hint'
        row_bytes = args.hidden * 2 + args.num_topk * 4
        if buffer.rank_idx == 0:
            print('EP_BUFFER_CAPACITY_JSON=' + json.dumps(dict(
                ep=buffer.num_ranks, tokens=args.num_tokens, hidden=args.hidden, topk=args.num_topk,
                buffer_use_fp8_dispatch=True, allocated_bytes=buffer.num_bytes,
                fp8_hint_bytes=expected_bytes,
                fixed_rank_ce_bytes=buffer.num_ranks * args.num_tokens * row_bytes,
                compact_ce_bytes=min(buffer.num_ranks, args.num_topk) * args.num_tokens * row_bytes)), flush=True)
    test_ep.test_dispatch_combine(buffer, args, combine_suite=CombineSuite(buffer, args),
                                  fp8_only=args.buffer_use_fp8_dispatch)


def test_loop(local_rank, num_local_ranks, args):
    test_ep.test_loop(local_rank, num_local_ranks, args, run_case=test_dispatch_combine,
                      num_topk=args.num_topk, use_fp8_dispatch=args.buffer_use_fp8_dispatch)


if __name__ == '__main__':
    parser = test_ep.make_parser(
        description='Benchmark complete combine calls on SM or CE. Set EP_USE_COPY_ENGINE=1 on all ranks to enable CE.')
    parser.add_argument('--buffer-use-fp8-dispatch', action='store_true',
                        help='Allocate the original FP8 dispatch/SM combine buffer hint and test only FP8 dispatch modes')
    parser.add_argument('--test-ce-cases', action='store_true',
                        help='Require CE on every rank and run extra checks with a second SM reference buffer')
    parser.add_argument('--dump-api-json', action='store_true',
                        help='Print detailed combine API samples and summary JSON in addition to concise timing summaries')
    args = parser.parse_args()
    if args.test_ce_cases and args.skip_check:
        parser.error('--test-ce-cases cannot be used with --skip-check')
    test_ep.run(args, test_loop)
