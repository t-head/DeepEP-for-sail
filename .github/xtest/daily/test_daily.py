from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from export_cases import PLANS, plan_filename, public_case_name
from performance import collect
from run_cases import (
    atomic_json, group_selection, json_bytes, load, matrix, read_selection, reconcile, run_group, run_worker,
    selection, selection_digest, stage_selection,
)



def inter_lines(bw):
    return (f'[tuning] Best dispatch (bf16): SMs 24, NVL chunk 4, RDMA chunk 8, NVL bytes 10, '
            f'RDMA bytes 20, transmit: 10.20 us, notify: 1.05 us, BW: {bw:.2f} GB/s (RDMA), 42.12 GB/s (NVL)\n'
            f'[tuning] Best combine: SMs 24, NVL chunk 4, RDMA chunk 8, NVL bytes 10, '
            f'RDMA bytes 20, transmit: 12.20 us, notify: 2.05 us, BW: {bw:.2f} GB/s (RDMA), 43.32 GB/s (NVL)\n')


def ll_lines(rank, bw, quant='dispatch_BF16_combine_BF16', copy=False):
    prefix = f'[rank {rank:02}] {quant} zero_copy={copy}'
    return (f'{prefix} Dispatch + combine bandwidth: {bw} GB/s, avg_t=4.90 us, min_t=3.00 us, max_t=6.01 us\n'
            f'{prefix} Dispatch bandwidth: {bw} GB/s, avg_t=2.00 us | '
            f'Combine bandwidth: 1.00 GB/s, avg_t=3.00 us, Avg Bw: 4.50 GB/s\n'
            f'{prefix} Dispatch send/recv time: 3.00 us | Combine send/recv time: 4.00 us\n')


class TestDaily(unittest.TestCase):
    def test_all_source_cases_selected_once(self):
        counts = {'shm-single': 76, 'shm-nodes2': 126, 'shm-nodes4': 130, 'shm-nodes8': 106,
                  'shm-multi2rack-nodes4': 54, 'shm-v2-single': 44, 'shm-v2-nodes2': 52,
                  'shm-v2-nodes4': 40, 'shm-v2-nodes8': 40, 'shm-v2-multi2rack-nodes4': 15,
                  'shm-v2-sm-single': 40, 'shm-v2-sm-nodes2': 40, 'shm-v2-sm-nodes4': 40,
                  'shm-v2-sm-nodes8': 40, 'shm-v2-sm-multi2rack-nodes4': 15, 'eic-nodes2': 46}
        for profile, total, shards in [('daily', 820, 18), ('full', 904, 21), ('smoke', 16, 16)]:
            with self.subTest(profile=profile):
                groups = matrix(profile)['include']
                self.assertEqual(sum(g['count'] for g in groups), total)
                self.assertEqual(len(groups), shards)
                for plan, count in counts.items():
                    selection = [g for g in groups if g['plan'] == plan]
                    indices = [i for g in selection for i in range(g['start'], g['end'])]
                    if profile == 'smoke':
                        self.assertEqual(len(indices), 1)
                        self.assertIn(indices[0], range(count))
                        if plan.startswith('shm-v2-'):
                            self.assertEqual(load(plan)['cases'][indices[0]]['script'], 'test_ep.py')
                    elif profile == 'daily' and 'multi2rack' in plan:
                        self.assertEqual(indices, [])
                    else:
                        self.assertEqual(indices, list(range(count)))
                    for group in selection:
                        self.assertLessEqual(group['count'], 64)
                        self.assertEqual(group['segment_policy'], 'same' if plan.startswith('eic-') else '')
                        if 'multi2rack' in plan:
                            self.assertEqual((group['nodes'], group['rack_policy'], group['rack_count']), (4, 'spread', '2'))
                        else:
                            self.assertEqual(group['rack_count'], '')
                            self.assertEqual(group['rack_policy'], '' if plan.startswith('eic-') else 'same')
                        if plan.endswith('nodes8'):
                            self.assertEqual((group['platform'], group['nodes'], group['cards']), ('m890p', 8, 8))

    def test_daily_and_full_selection_can_target_eic_only(self):
        for profile in ('daily', 'full'):
            with self.subTest(profile=profile):
                rows = matrix(profile, test_platform='oam810e_eic')
                self.assertEqual(rows['include'], [g for g in matrix(profile)['include'] if g['platform'] == 'oam810e_eic'])
                args = (profile, '123', 'a' * 40, 'b' * 64, json.dumps(rows))
                value = selection(*args, test_platform='oam810e_eic')
                self.assertEqual(value['profile'], profile)
                self.assertEqual([(g['id'], g['case_count']) for g in value['groups']], [('eic-nodes2-01', 46)])
                with self.assertRaisesRegex(ValueError, 'prepared matrix'):
                    selection(*args)

    def test_shm_export_uses_public_platform_names(self):
        legacy = 'test_ppu_inter_SHM_SOURCEBOARD1_experts128_ranks64_nodes8_tokens4K'
        elastic = 'test_ppu_V2_elastic_ep_hybrid_SHM_rack2_SOURCEBOARD1_ranks32_nodes4_tokens16'
        no_board = 'test_ppu_intra_SHM_rack2_experts128_ranks32_nodes4_tokens16'
        self.assertEqual(public_case_name(legacy, 'm890p'),
                         'test_ppu_inter_M890P_cx8_experts128_ranks64_nodes8_tokens4K')
        self.assertEqual(public_case_name(elastic, 'm890p'),
                         'test_ppu_V2_elastic_ep_hybrid_M890P_cx8_rack2_ranks32_nodes4_tokens16')
        self.assertEqual(public_case_name(no_board, 'm890p'),
                         'test_ppu_intra_M890P_cx8_rack2_experts128_ranks32_nodes4_tokens16')
        self.assertEqual(public_case_name(legacy, 'oam810e_eic'), legacy)
        with self.assertRaisesRegex(ValueError, 'transport/board label'):
            public_case_name('unknown_source_format', 'm890p')

        files = {path.name for path in Path(__file__).parent.glob('*.json')}
        self.assertEqual(files, {plan_filename(plan) for plan in PLANS})
        for plan in PLANS:
            data = load(plan)
            self.assertEqual(data['id'], plan)
            if data['platform'] == 'm890p':
                self.assertTrue(plan_filename(plan).startswith('M890P_cx8-'))
                for case in data['cases']:
                    self.assertIn('_M890P_cx8_', case['name'])
                    self.assertNotIn('_SHM_', case['name'])
            else:
                self.assertEqual(plan_filename(plan), 'eic-nodes2.json')

    def test_selection_matches_full_matrix_and_stage_is_immutable(self):
        expected = matrix('full')
        args = ('full', '123', 'a' * 40, 'b' * 64, json.dumps(expected))
        value = selection(*args)
        self.assertEqual(value, selection(*args))
        self.assertEqual(sum(g['case_count'] for g in value['groups']), 904)
        for row, group in zip(expected['include'], value['groups']):
            self.assertEqual(group, group_selection(row['id'], load(row['plan']), row['start'], row['end']))
        with self.assertRaisesRegex(ValueError, 'prepared matrix'):
            selection(*args[:-1], json.dumps(matrix('smoke')))
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=2) as pool:
            root = Path(tmp)
            futures = [pool.submit(stage_selection, value, root) for _ in range(2)]
            digest = selection_digest(json_bytes(value))
            self.assertEqual([future.result() for future in futures], [digest, digest])
            self.assertEqual(read_selection(root, digest), value)
            self.assertEqual(list(root.iterdir()), [root / digest])
            (root / digest / 'selection.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'selection differs'):
                stage_selection(value, root)

    def test_reconciliation_rejects_incomplete_order_and_wrong_selection(self):
        data = load('shm-single')
        group = group_selection('shm-single-01', data, 0, 2)
        value = {'groups': [group], 'source_revision': 'a' * 40, 'wheel_sha256': 'b' * 64,
                 'build_artifact_id': '123', 'profile': 'full'}
        digest = 'd' * 64
        report = {**group, 'schema_version': 2, 'groups_sha256': digest, 'source_sha': value['source_revision'],
                  'wheel_sha256': value['wheel_sha256']}
        cases = [dict(case, return_codes=[0], performance={'status': 'complete', 'missing_metric_nodes': {},
                      'metrics': {'intra.combine.nvl_gbps': {'mean': 3, 'unit': 'GB/s', 'samples': 1, 'nodes': 1}}})
                 for case in group['cases']]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / group['id'] / 'summary.json'
            path.parent.mkdir()
            for bad in ([], cases[:1], cases[::-1]):
                atomic_json(path, dict(report, cases=bad))
                with self.assertRaisesRegex(ValueError, 'identities, counts or ordering'):
                    reconcile(root, value, digest)
            atomic_json(path, dict(report, cases=cases))
            with self.assertRaisesRegex(ValueError, 'selection mismatch'):
                reconcile(root, value, 'e' * 64)
            receipt = reconcile(root, value, digest)
            self.assertEqual(receipt['case_count'], 2)
            (root / 'unexpected-01').mkdir()
            with self.assertRaisesRegex(ValueError, 'shards differ'):
                reconcile(root, value, digest)

    def test_cross_rack_v2_smoke_summary_binds_nas_metadata_and_metrics(self):
        value = selection('smoke', '123', 'a' * 40, 'b' * 64, json.dumps(matrix('smoke')))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / 'cache' / 'case-groups'
            digest = stage_selection(value, cache)
            frozen = read_selection(cache, digest)
            group = next(g for g in frozen['groups'] if g['id'] == 'shm-v2-sm-multi2rack-nodes4-01')
            self.assertEqual(frozen['wheel_sha256'], 'b' * 64)
            self.assertEqual((group['topology'], group['rack_policy'], group['rack_count']),
                             ('ICN64_890P_CX8', 'spread', '2'))
            self.assertEqual(group['suite_revision'], load(group['plan'])['source']['revision'])
            results = root / 'deepep-daily-results'
            path = results / group['id'] / 'summary.json'
            path.parent.mkdir(parents=True)
            metric = {'mean': 3, 'unit': 'GB/s', 'samples': 32, 'nodes': 4}
            perf = {'status': 'complete', 'missing_metric_nodes': {},
                    'metrics': {'v2.ep.mode.dispatch.so_gbps': metric}}
            record = dict(group['cases'][0], return_codes=[0] * 4, performance=perf)
            fields = ('plan', 'suite', 'platform', 'nodes', 'cards_per_node', 'definition_sha256', 'suite_revision')
            report = {key: group[key] for key in fields}
            report.update(schema_version=2, groups_sha256=digest, source_sha=frozen['source_revision'],
                          wheel_sha256=frozen['wheel_sha256'], cases=[record])
            atomic_json(path, report)
            self.assertEqual(reconcile(results, frozen, digest, group['id'])['case_count'], 1)
            for key in ('groups_sha256', 'wheel_sha256', 'suite_revision'):
                with self.subTest(key=key):
                    atomic_json(path, dict(report, **{key: '0' * len(report[key])}))
                    with self.assertRaises(ValueError):
                        reconcile(results, frozen, digest, group['id'])
            for label, unit, err in [('intra.combine.nvl_gbps', 'GB/s', 'must publish v2.ep'),
                                     ('v2.ep.mode.dispatch.so_gbps', 'us', 'invalid all-node performance')]:
                with self.subTest(label=label, unit=unit):
                    perf['metrics'] = {label: dict(metric, unit=unit)}
                    atomic_json(path, report)
                    with self.assertRaisesRegex(ValueError, err):
                        reconcile(results, frozen, digest, group['id'])

    def test_all_ranks_complete_before_next_case_and_failure_is_reported(self):
        data = load('eic-nodes2')
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'results' / 'group'
            logs = Path(tmp) / 'raw' / 'group'
            host_file = Path(tmp) / 'hosts'
            host_file.write_text('node-a\nnode-b\n', encoding='utf-8')
            env = {'RANK': '0', 'WORLD_SIZE': '2', 'NPROC_PER_NODE': '16', 'MASTER_ADDR': 'node-a',
                   'MASTER_PORT': '29500', 'CLUSTER_HOSTS_FILE': str(host_file),
                   'DEEPEP_REVISION': 'a' * 40, 'EXPECTED_WHEEL_SHA256': 'b' * 64}
            calls = set()
            lock = threading.Lock()

            def fake_worker(argv, *, stdout, stderr, timeout):
                index, rank = map(int, argv[-2:])
                if rank == 1:
                    self.assertEqual(argv[:3], ['cluster-exec', '--', 'node-b'])
                else:
                    self.assertEqual(argv[0], 'python3')
                with lock:
                    current = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
                    self.assertEqual(len(current['cases']), index)
                    if index == 1:
                        self.assertTrue({(0, 0), (0, 1)} <= calls)
                        self.assertEqual(current['cases'][0]['return_codes'], [0, 17])
                    calls.add((index, rank))
                stdout.write(inter_lines(20 + 20 * rank).encode())
                return subprocess.CompletedProcess(argv, 17 if (index, rank) == (0, 1) else 0)

            with patch.dict(os.environ, env, clear=True), patch('run_cases.subprocess.run', side_effect=fake_worker):
                with contextlib.redirect_stdout(io.StringIO()):
                    mask = os.umask(0o077)
                    try:
                        self.assertEqual(run_group(data, 0, 2, output, logs, 'd' * 64), 1)
                    finally:
                        os.umask(mask)
            report = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual([row['return_codes'] for row in report['cases']], [[0, 17], [0, 0]])
            self.assertEqual(report['wheel_sha256'], 'b' * 64)
            self.assertEqual(report['groups_sha256'], 'd' * 64)
            self.assertEqual(report['cases'][0]['performance']['status'], 'not_collected')
            self.assertEqual(report['cases'][1]['performance']['metrics']['inter.dispatch.bf16.rdma_gbps'],
                             {'mean': 30, 'unit': 'GB/s', 'nodes': 2, 'samples': 2})
            self.assertEqual([p.name for p in output.iterdir()], ['summary.json'])
            self.assertTrue((logs / 'node-00' / '001.log').is_file())
            self.assertTrue((logs / 'node-01' / '001.log').is_file())
            if os.name == 'posix':
                self.assertEqual(output.parent.stat().st_mode & 0o777, 0o755)
                self.assertEqual(output.stat().st_mode & 0o777, 0o755)
                self.assertEqual((output / 'summary.json').stat().st_mode & 0o777, 0o644)
                self.assertEqual(logs.stat().st_mode & 0o777, 0o700)
                self.assertEqual((logs / 'node-01' / '001.log').stat().st_mode & 0o777, 0o600)

    def test_low_latency_averages_samples_and_does_not_mix_quantization_or_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / str(i) for i in range(2)]
            paths[0].write_text(ll_lines(0, '8') + ll_lines(1, '16') + ll_lines(16, '9000'), encoding='utf-8')
            fp8 = ll_lines(16, '2.1', 'dispatch_BF16_combine_FP8_128')
            paths[1].write_text(ll_lines(16, '60') + fp8, encoding='utf-8')
            perf = collect(paths, 'test_low_latency.py', 16)
            bf16_key = 'll.dispatch_bf16_combine_bf16.non_zero_copy.dispatch_gbps'
            fp8_key = 'll.dispatch_bf16_combine_fp8_128.non_zero_copy.dispatch_gbps'
            self.assertEqual(perf['metrics'][bf16_key], {'mean': 28, 'unit': 'GB/s', 'nodes': 2, 'samples': 3})
            self.assertEqual(perf['missing_metric_nodes'][fp8_key], [0])
            self.assertNotIn(fp8_key, perf['metrics'])
            self.assertEqual(perf['status'], 'incomplete')

    def test_elastic_aggregates_matching_modes_and_uses_process_rank_for_pp(self):
        mode = (' > Testing with do_handle_copy=False, expert_alignment=128, use_fp8_dispatch=True, num_bias=0, '
                'with_previous_event=False, async_with_compute_stream=False, allocate_on_comm_stream=True ...\n')
        ep = (' * EP: {rank}/16 | dispatch: {bw} GB/s (SO), 30 GB/s (SU), 3 us, 100 bytes | copy: 5 GB/s, 1 us\n')
        pp = '> EP: {rank}/2 | hide=0, concurrent=1 | send: {bw} us, 41 GB/s | recv: 2 us, 42 GB/s\n'
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f'node-{i}.log' for i in range(2)]
            for i, path in enumerate(paths):
                path.write_text(mode + ep.format(rank=i * 8, bw=10 * (i + 1)), encoding='utf-8')
            result = collect(paths, 'test_ep.py', 8)
            key = 'v2.ep.false_128_true_0_false_false_true.dispatch.so_gbps'
            self.assertEqual(result['metrics'][key], {'mean': 15, 'unit': 'GB/s', 'samples': 2, 'nodes': 2})
            paths[1].write_text(mode + ep.format(rank=0, bw=99), encoding='utf-8')
            self.assertEqual(collect(paths, 'test_ep.py', 8)['missing_metric_nodes'][key], [1])
            for i, path in enumerate(paths):
                path.write_text(pp.format(rank=i, bw=i + 3), encoding='utf-8')
            key = 'v2.pp.hide0_concurrent1.send_us'
            self.assertEqual(collect(paths, 'test_pp.py', 1)['metrics'][key]['mean'], 3.5)

    def test_elastic_microbenchmark_log_formats(self):
        formats = {'test_barrier.py': (' > EP: 0/8, barrier time: 4.5 us', 'v2.barrier.latency_us'),
                   'test_engram.py': (' > Rank 0/8 | issue: 2 us, wait: 1 us, 50 GB/s', 'v2.engram.bandwidth_gbps'),
                   'test_agrs.py': (' > Rank: 0/8 | 8 x 4 KB | avg: 3 us, 40 GB/s (inplace=0, batched=1)',
                                    'v2.agrs.size8x4kb_inplace0_batched1.bandwidth_gbps')}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'node-0.log'
            for script, (line, name) in formats.items():
                path.write_text(line, encoding='utf-8')
                result = collect([path], script, 8)
                self.assertEqual(result['status'], 'complete')
                self.assertIn(name, result['metrics'])

    def test_intranode_requires_contribution_from_each_node(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / str(i) for i in range(2)]
            for path, bw in zip(paths, (100, 140)):
                path.write_text(f'[tuning] Best dispatch (BF16): SMs 24, NVL chunk 8, {bw}.00 GB/s (NVL)\n'
                                '[tuning] Best combine: SMs 24, NVL chunk 8: 110.00 GB/s (NVL)\n', encoding='utf-8')
            perf = collect(paths, 'test_intranode.py', 8)
            name = 'intra.dispatch.bf16.nvl_gbps'
            self.assertEqual(perf['metrics'][name]['mean'], 120)
            self.assertEqual(perf['status'], 'complete')
            paths[1].write_text('no tuning metrics\n', encoding='utf-8')
            perf = collect(paths, 'test_intranode.py', 8)
            self.assertNotIn(name, perf['metrics'])
            self.assertEqual(perf['missing_metric_nodes'][name], [1])

    def test_worker_uses_case_argv_and_transport_mode_without_shell(self):
        data = load('eic-nodes2')
        env = {'WORLD_SIZE': '2', 'NPROC_PER_NODE': '16', 'RANK': '1',
               'MASTER_ADDR': 'node-a', 'MASTER_PORT': '29500',
               'NCCL_SOCKET_FAMILY': 'AF_INET', 'NCCL_SOCKET_IFNAME': 'eth0'}
        with patch.dict(os.environ, env, clear=True), patch('run_cases.subprocess.call', return_value=0) as launch:
            for rank in range(2):
                os.environ['RANK'] = str(rank)
                with self.subTest(rank=rank), contextlib.redirect_stdout(io.StringIO()) as log:
                    self.assertEqual(run_worker(data, 0, rank), 0)
                    worker_env = launch.call_args.kwargs['env']
                    self.assertEqual(worker_env['NCCL_SOCKET_FAMILY'], 'AF_INET6')
                    self.assertEqual(worker_env['NCCL_SOCKET_IFNAME'], 'bond0')
                    self.assertIn(f'EIC worker rank {rank}: NCCL_SOCKET_FAMILY=AF_INET6 NCCL_SOCKET_IFNAME=bond0',
                                  log.getvalue())
            with self.assertRaises(RuntimeError):
                run_worker(data, 0, 0)
        argv = launch.call_args.args[0]
        self.assertEqual(argv[0], 'timeout')
        self.assertTrue(any(Path(arg).name == 'test_internode.py' for arg in argv))
        self.assertNotIn('--MODE', argv)
        self.assertEqual(launch.call_args.kwargs['env']['DEEPEP_INTERNODE_TRANSPORT_MODE'], '1')
        self.assertNotIn('SAILSHMEM_IBRC_ENABLE_MULTI_PATH', launch.call_args.kwargs['env'])

    def test_m890p_worker_keeps_existing_socket_settings(self):
        data = load('shm-single')
        env = {'WORLD_SIZE': '1', 'NPROC_PER_NODE': '8', 'RANK': '0', 'MASTER_ADDR': 'localhost',
               'MASTER_PORT': '29500', 'NCCL_SOCKET_IFNAME': 'eth0'}
        with patch.dict(os.environ, env, clear=True), patch('run_cases.subprocess.call', return_value=0) as launch:
            self.assertEqual(run_worker(data, 0, 0), 0)
        self.assertEqual(launch.call_args.kwargs['env']['NCCL_SOCKET_IFNAME'], 'eth0')
        self.assertNotIn('NCCL_SOCKET_FAMILY', launch.call_args.kwargs['env'])


if __name__ == '__main__':
    unittest.main()
