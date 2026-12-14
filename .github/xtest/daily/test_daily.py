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

from run_cases import load, matrix, run_group, run_worker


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

    def test_all_ranks_complete_before_next_case_and_failure_is_reported(self):
        data = load('eic-nodes2')
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'results'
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
                return subprocess.CompletedProcess(argv, 17 if (index, rank) == (0, 1) else 0)

            with patch.dict(os.environ, env, clear=True), patch('run_cases.subprocess.run', side_effect=fake_worker):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(run_group(data, 0, 2, output), 1)
            report = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual([row['return_codes'] for row in report['cases']], [[0, 17], [0, 0]])
            self.assertEqual(report['wheel_sha256'], 'b' * 64)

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
