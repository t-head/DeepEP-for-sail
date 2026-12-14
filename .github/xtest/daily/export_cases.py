#!/usr/bin/env python3
"""Export the five DeepEP V1 performance plans without importing test suites."""
import argparse
import ast
import csv
import json
from pathlib import Path
import re
import shlex
import subprocess

PLANS = {
    'shm-single': ('SHM_single_node', 'm890p', 1, 8),
    'shm-nodes2': ('SHM_nodes2', 'm890p', 2, 8),
    'shm-nodes4': ('SHM_nodes4', 'm890p', 4, 8),
    'shm-nodes8': ('SHM_nodes8', 'm890p', 8, 8),
    'eic-nodes2': ('EIC_nodes2', 'oam810e_eic', 2, 16),
}
SCRIPTS = {'test_intranode.py', 'test_internode.py', 'test_low_latency.py'}
PREFIX = '/home/image/DeepEP/tests/'


def export_plan(root, revision, plan_id):
    label, platform, nodes, cards = PLANS[plan_id]
    file = f'perf_{label}_plan.csv'
    with (root / 'csv/perf' / file).open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    if not rows or len({row['suite'] for row in rows}) != 1:
        raise ValueError(f'{file}: expected one nonempty suite')
    cases = []
    for row in rows:
        name = row['name']
        path = (root / 'v2' / row['case path']).resolve()
        if not path.is_relative_to(root / 'v2') or shlex.split(row['cmd']) != ['xtest', 'case', row['case path']]:
            raise ValueError(f'{name}: unexpected CSV command or path')
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        values = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                key = stmt.targets[0].id
                if key in {'command', 'case_name', 'work_root'}:
                    values[key] = ast.literal_eval(stmt.value)
        if values.get('case_name') != name or values.get('work_root') != 'DeepEP/tests':
            raise ValueError(f'{name}: unexpected case name or working directory')
        command = shlex.split(values['command'])
        python = command.index('python')
        env = {}
        for part in command[:python]:
            key, value = part.split('=', 1)
            if key != 'DEEPEP_NUM_MAX_ICN_PEERS' or value != str(nodes * cards) or key in env:
                raise ValueError(f'{name}: unsupported command prefix {part}')
            env[key] = value
        script, *args = command[python + 1:]
        if not script.startswith(PREFIX) or script.removeprefix(PREFIX) not in SCRIPTS:
            raise ValueError(f'{name}: unsupported test script {script}')
        if args.count('--num-pernode') != 1 or args[args.index('--num-pernode') + 1] != str(cards):
            raise ValueError(f'{name}: --num-pernode disagrees with the scheduler allocation')
        if '--MODE' in args:
            idx = args.index('--MODE')
            if args.count('--MODE') != 1 or args[idx + 1] != '1':
                raise ValueError(f'{name}: unsupported transport mode')
            env['DEEPEP_INTERNODE_TRANSPORT_MODE'] = args[idx + 1]
            del args[idx:idx + 2]
        cases.append({'id': row['case ID'], 'name': name, 'script': script.removeprefix(PREFIX), 'args': args, 'env': env})
    payload = {'schema_version': 1, 'id': plan_id, 'suite': rows[0]['suite'], 'platform': platform,
               'nodes': nodes, 'cards_per_node': cards, 'source': {'csv': file, 'revision': revision}}
    # Keep one case per line so the full command and case boundaries are easy to review.
    return json.dumps(payload, indent=2)[:-2] + ',\n  "cases": [\n' + ',\n'.join(
        '    ' + json.dumps(case) for case in cases) + '\n  ]\n}\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite_checkout', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--check', action='store_true', help='compare with the committed JSON instead of writing')
    args = parser.parse_args()
    root = args.suite_checkout.resolve()
    revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if not re.fullmatch('[0-9a-f]{40}', revision):
        raise ValueError('expected full source revision')
    args.output.mkdir(parents=True, exist_ok=True)
    for plan_id in PLANS:
        text = export_plan(root, revision, plan_id)
        target = args.output / f'{plan_id}.json'
        if args.check:
            if target.read_text(encoding='utf-8') != text:
                raise SystemExit(f'{target} differs from the source export')
        else:
            target.write_text(text, encoding='utf-8', newline='\n')
        print(f'{plan_id}: {len(json.loads(text)["cases"])} cases')


if __name__ == '__main__':
    main()
