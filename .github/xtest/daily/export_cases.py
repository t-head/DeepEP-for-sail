#!/usr/bin/env python3
"""Export DeepEP SHM and EIC performance plans without importing test suites."""
import argparse
import ast
import csv
import json
from pathlib import Path
import re
import shlex
import subprocess

SHM_VARIANTS = {'shm': 'SHM', 'shm-v2': 'SHM_V2', 'shm-v2-sm': 'SHM_V2_sm'}
PLANS = {f'{plan}-{suffix}': (f'{csv}_{label}', 'm890p', nodes, 8)
         for plan, csv in SHM_VARIANTS.items()
         for suffix, label, nodes in [('single', 'single_node', 1), ('nodes2', 'nodes2', 2),
                                      ('nodes4', 'nodes4', 4), ('nodes8', 'nodes8', 8),
                                      ('multi2rack-nodes4', 'multi2rack_nodes4', 4)]}
PLANS['eic-nodes2'] = ('EIC_nodes2', 'oam810e_eic', 2, 16)
ELASTIC = {'test_ep.py', 'test_pp.py', 'test_agrs.py', 'test_engram.py', 'test_barrier.py'}
LEGACY = {'test_intranode.py', 'test_internode.py', 'test_low_latency.py'}
SCRIPTS = ELASTIC | LEGACY
PREFIX = '/home/image/DeepEP/tests/'


def processes_per_node(script, options):
    option = '--num-processes' if script in ELASTIC else '--num-pernode'
    return int(options[option])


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
        native = script.removeprefix(PREFIX)
        is_elastic = '_V2' in label
        allowed = {'elastic/' + name for name in ELASTIC} if is_elastic else LEGACY
        if not script.startswith(PREFIX) or native not in allowed:
            raise ValueError(f'{name}: unsupported test script {script}')
        script_name = Path(native).name
        opt = '--num-processes' if is_elastic else '--num-pernode'
        if args.count(opt) != 1 or int(args[args.index(opt) + 1]) not in ({1, cards} if script_name == 'test_pp.py' else {cards}):
            raise ValueError(f'{name}: {opt} disagrees with the scheduler allocation')
        if '--MODE' in args:
            idx = args.index('--MODE')
            if args.count('--MODE') != 1 or args[idx + 1] != '1':
                raise ValueError(f'{name}: unsupported transport mode')
            env['DEEPEP_INTERNODE_TRANSPORT_MODE'] = args[idx + 1]
            del args[idx:idx + 2]
        cases.append({'id': row['case ID'], 'name': name, 'script': script_name, 'args': args, 'env': env})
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
    actual_shm = {path.name for path in (root / 'csv/perf').glob('*SHM*.csv')
                  if 'multi2rack' not in path.name or path.name.endswith('_multi2rack_nodes4_plan.csv')}
    expected_shm = {f'perf_{label}_plan.csv' for label, platform, _, _ in PLANS.values() if platform == 'm890p'}
    if actual_shm != expected_shm:
        raise SystemExit(f'SHM CSV inventory changed: missing={expected_shm - actual_shm}, new={actual_shm - expected_shm}')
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
