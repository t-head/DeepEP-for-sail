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

from performance import collect
from run_cases import load, matrix, run_group, run_worker, selection, stage_selection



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
        counts = {'shm-single': 76, 'shm-nodes2': 126, 'shm-nodes4': 130,
                  'shm-nodes8': 106, 'eic-nodes2': 46}
        for profile, total in [('daily', 378), ('full', 484), ('smoke', 5)]:
            with self.subTest(profile=profile):
                groups = matrix(profile)['include']
                self.assertEqual(sum(g['count'] for g in groups), total)
                for plan, count in counts.items():
                    selection = [g for g in groups if g['plan'] == plan]
                    indices = [i for g in selection for i in range(g['start'], g['end'])]
                    if profile == 'smoke':
                        self.assertEqual(len(indices), 1)
                        self.assertIn(indices[0], range(count))
                    elif profile == 'daily' and plan == 'shm-nodes8':
                        self.assertEqual(indices, [])
                    else:
                        self.assertEqual(indices, list(range(count)))
                    for group in selection:
                        self.assertLessEqual(group['count'], 64)
                        self.assertEqual(group['segment_policy'], 'same' if plan.startswith('eic-') else '')
                        self.assertEqual(group['rack_policy'], 'same' if group['nodes'] > 1 and plan.startswith('shm-') else '')

    def test_incremental_selection_is_deterministic_and_content_addressed(self):
        with patch.dict(os.environ, DEEPEP_REVISION='a' * 40):
            selected = selection('smoke', 123)
            self.assertEqual(selected['case_count'] if 'case_count' in selected else sum(g['case_count'] for g in selected['groups']), 5)
            self.assertTrue(all(group['cases'] for group in selected['groups']))
            self.assertEqual(selection('smoke', 123), selected)
            with tempfile.TemporaryDirectory() as tmp:
                digest = stage_selection('smoke', 123, tmp)
                self.assertEqual(stage_selection('smoke', 123, tmp), digest)
                self.assertEqual(json.loads((Path(tmp) / digest / 'selection.json').read_text()), selected)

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
                    if index == 1:
                        self.assertTrue({(0, 0), (0, 1)} <= calls)
                    calls.add((index, rank))
                stdout.write(inter_lines(20 + 20 * rank).encode())
                return subprocess.CompletedProcess(argv, 17 if (index, rank) == (0, 1) else 0)

            with patch.dict(os.environ, env, clear=True), patch('run_cases.subprocess.run', side_effect=fake_worker):
                with contextlib.redirect_stdout(io.StringIO()):
                    mask = os.umask(0o077)
                    try:
                        self.assertEqual(run_group(data, 0, 2, output, logs), 1)
                    finally:
                        os.umask(mask)
            report = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual([row['return_codes'] for row in report['cases']], [[0, 17], [0, 0]])
            self.assertEqual(report['wheel_sha256'], 'b' * 64)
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
               'MASTER_ADDR': 'node-a', 'MASTER_PORT': '29500'}
        with patch.dict(os.environ, env, clear=True), patch('run_cases.subprocess.call', return_value=0) as launch:
            self.assertEqual(run_worker(data, 0, 1), 0)
            with self.assertRaises(RuntimeError):
                run_worker(data, 0, 0)
        argv = launch.call_args.args[0]
        self.assertEqual(argv[0], 'timeout')
        self.assertTrue(any(Path(arg).name == 'test_internode.py' for arg in argv))
        self.assertNotIn('--MODE', argv)
        self.assertEqual(launch.call_args.kwargs['env']['DEEPEP_INTERNODE_TRANSPORT_MODE'], '1')
        self.assertNotIn('SAILSHMEM_IBRC_ENABLE_MULTI_PATH', launch.call_args.kwargs['env'])


if __name__ == '__main__':
    unittest.main()
