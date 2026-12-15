#!/usr/bin/env python3
"""Validate Daily definitions, shard by hardware, and run the exact case argv on every node."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from export_cases import PLANS, SCRIPTS
from performance import collect

ROOT = Path(__file__).resolve().parent
SELECTORS = {'m890p': 'board-type=ZW-M890P,nic-type=cx8',
             'oam810e_eic': 'board-type=OAM-810E,nic-type=eic'}
NUMERIC = {'--num-pernode', '--num-tokens', '--num-experts', '--num-topk', '--hidden-size', '--ll-with-icn'}
FLAGS = {'--allow-mnnvl', '--daily', '--without-barrier'}
BASE_ENV = {'NCCL_DEBUG_SUBSYS': 'INIT,PROFILE', 'NCCL_DEBUG': 'TRACE', 'NCCL_COMM_BLOCKING': '1',
            'PCCL_STATE_MONITOR_LEVEL': '2', 'PCCL_STATE_MONITOR_TIMEOUT_MS': '300000',
            'PPU_TEST_UPLOAD': 'false'}
SHM_ENV = {'NVSHMEM_IBRC_ENABLE_MULTI_PATH': 'true', 'SAILSHMEM_IBGDA_ENABLE_MULTI_PATH': 'true',
           'NVSHMEM_SHARED_RQ': 'false', 'PCCL_ALGO': '^TREE', 'SAILSHMEM_IBRC_ENABLE_MULTI_PATH': '1'}
CASE_TIMEOUT = 1800
SHARD_SIZE = 64


def case_options(args):
    options = {}
    index = 0
    while index < len(args):
        name = args[index]
        if name in options or name not in FLAGS | NUMERIC:
            raise ValueError(f'unexpected or duplicate option {name!r}')
        index += 1
        value = True
        if name in NUMERIC:
            if index >= len(args) or not re.fullmatch(r'[0-9]+[Kk]?' if name == '--num-tokens' else r'[0-9]+', args[index]):
                raise ValueError(f'invalid value for {name}')
            value = args[index]
            index += 1
        options[name] = value
    if not (NUMERIC - {'--ll-with-icn'}) <= options.keys() or options.get('--ll-with-icn', '0') not in {'0', '1'}:
        raise ValueError('missing numeric option or invalid ICN value')
    return options


def load(plan):
    label, platform, nodes, cards = PLANS[plan]
    raw = (ROOT / f'{plan}.json').read_bytes()
    data = json.loads(raw)
    source = data['source']
    if (data['schema_version'], data['id'], data['platform'], data['nodes'], data['cards_per_node'], source['csv']) != (
            1, plan, platform, nodes, cards, f'perf_{label}_plan.csv'):
        raise ValueError(f'{plan}: invalid plan metadata')
    if not re.fullmatch(r'[0-9a-f]{40}', source['revision']) or not re.fullmatch(r'\w+', data['suite']):
        raise ValueError(f'{plan}: invalid provenance')
    ids, names = set(), set()
    for case in data['cases']:
        case_id, name, script = (case[key] for key in ('id', 'name', 'script'))
        if not re.fullmatch(r'[\w-]+', case_id) or not re.fullmatch(r'[\w-]+', name) or case_id in ids or name in names:
            raise ValueError(f'{plan}: invalid or duplicate case {case_id!r}, {name!r}')
        ids.add(case_id)
        names.add(name)
        options = case_options(case['args'])
        if script not in SCRIPTS or options['--num-pernode'] != str(cards):
            raise ValueError(f'{name}: invalid test script or --num-pernode')
        expected_env = {}
        if script == 'test_internode.py':
            expected_env['DEEPEP_INTERNODE_TRANSPORT_MODE'] = '1'
        if script == 'test_intranode.py' and nodes > 1:
            expected_env['DEEPEP_NUM_MAX_ICN_PEERS'] = str(nodes * cards)
        if case['env'] != expected_env:
            raise ValueError(f'{name}: unexpected case environment')
    if not ids:
        raise ValueError(f'{plan}: empty plan')
    # Hash normalized data so Git autocrlf does not change the manifest identity.
    data['definition_sha256'] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return data


def matrix(profile):
    rows = []
    revision = None
    for plan in PLANS:
        data = load(plan)
        src = data['source']['revision']
        if revision is not None and revision != src:
            raise ValueError('mixed source revisions')
        revision = src
        nodes, platform = data['nodes'], data['platform']
        if profile == 'daily' and nodes > 4:
            continue
        count = len(data['cases'])
        if profile == 'smoke':
            preferred = ('test_low_latency.py' if platform == 'oam810e_eic' else
                         'test_internode.py' if nodes in {2, 4} else 'test_intranode.py')
            candidates = [i for i, case in enumerate(data['cases']) if case['script'] == preferred]
            # Check topology-specific behavior with a small but otherwise unchanged source case.
            def tokens(i):
                value = case_options(data['cases'][i]['args'])['--num-tokens'].lower()
                return int(value.rstrip('k')) * (1024 if value.endswith('k') else 1)
            index = min(candidates, key=tokens)
            groups = [(index, index + 1)]
        else:
            groups = [(i, min(i + SHARD_SIZE, count)) for i in range(0, count, SHARD_SIZE)]
        for i, (start, end) in enumerate(groups, 1):
            rows.append({'id': f'{plan}-{i:02}', 'plan': plan, 'platform': platform, 'nodes': nodes,
                         'cards': data['cards_per_node'], 'start': start, 'end': end, 'count': end - start,
                         'node_selector': SELECTORS[platform], 'rack_policy': 'same' if platform == 'm890p' and nodes > 1 else '',
                         'segment_policy': 'same' if platform == 'oam810e_eic' else '',
                         'definition_sha256': data['definition_sha256']})
    return {'include': rows}



def selection(profile, artifact_id):
    """Return the exact selected Case identities for incremental NAS consumers."""
    if not re.fullmatch(r'[1-9][0-9]*', str(artifact_id)):
        raise ValueError('invalid wheel artifact ID')
    groups = []
    for row in matrix(profile)['include']:
        data = load(row['plan'])
        cases = [{'id': case['id'], 'name': case['name']}
                 for case in data['cases'][row['start']:row['end']]]
        groups.append({'id': row['id'], 'plan': row['plan'], 'suite': data['suite'],
                       'platform': row['platform'], 'nodes': row['nodes'],
                       'cards_per_node': row['cards'], 'definition_sha256': row['definition_sha256'],
                       'case_count': row['count'], 'cases': cases})
    return {'schema_version': 1, 'repository': 't-head/deepep-for-sail', 'source_revision': os.environ['DEEPEP_REVISION'],
            'build_artifact_id': str(artifact_id), 'profile': profile, 'groups': groups}


def stage_selection(profile, artifact_id, parent):
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(selection(profile, artifact_id), sort_keys=True, indent=2) + '\n').encode()
    name = b'selection.json'
    digest = hashlib.sha256(len(name).to_bytes(4, 'big') + name + len(raw).to_bytes(8, 'big') + raw).hexdigest()
    output = parent / digest
    if output.exists():
        if output.is_symlink() or not output.is_dir() or (output / 'selection.json').read_bytes() != raw:
            raise ValueError('staged DeepEP Case selection differs')
        return digest
    temporary = parent / ('.staging-' + str(os.getpid()))
    temporary.mkdir()
    (temporary / 'selection.json').write_bytes(raw)
    temporary.replace(output)
    return digest



def rendezvous(data, expected_rank):
    env = os.environ
    nodes = data['nodes']
    if int(env['WORLD_SIZE']) != nodes or int(env['NPROC_PER_NODE']) != data['cards_per_node']:
        raise RuntimeError('worker allocation does not match the case')
    if int(env['RANK']) != expected_rank or not 0 <= expected_rank < nodes:
        raise RuntimeError('worker rank does not match the case')
    port = int(env['MASTER_PORT'])
    if not env['MASTER_ADDR'] or not 1 <= port <= 65535:
        raise RuntimeError('invalid worker rendezvous')
    return env['MASTER_ADDR'], port


def run_worker(data, case_index, expected_rank):
    case = data['cases'][case_index]
    address, port = rendezvous(data, expected_rank)
    # Run outside the source checkout so imports resolve to the installed wheel.
    script = ROOT.parents[2] / 'tests/legacy' / case['script']
    env = os.environ.copy()
    for key in ('DEEPEP_NUM_MAX_ICN_PEERS', 'DEEPEP_INTERNODE_TRANSPORT_MODE', 'LD_DEBUG'):
        env.pop(key, None)
    env.update(BASE_ENV)
    if data['platform'] == 'm890p':
        env.update(SHM_ENV)
    env.update(case['env'])
    env.update(MASTER_ADDR=address, MASTER_PORT=str(port), PYTHONUNBUFFERED='1')
    timeout = ['timeout', '--kill-after=20s', f'{CASE_TIMEOUT}s']
    return subprocess.call([*timeout, sys.executable, '-u', str(script), *case['args']], cwd='/tmp', env=env)


def hosts(data):
    if data['nodes'] == 1:
        return [None]
    workers = Path(os.environ['CLUSTER_HOSTS_FILE']).read_text().splitlines()
    if len(workers) != data['nodes'] or len(set(workers)) != data['nodes'] or any(
            not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*', host) for host in workers):
        raise RuntimeError('invalid cluster worker list')
    return [None, *workers[1:]]


def run_group(data, start, end, output, logs):
    if not 0 <= start < end <= len(data['cases']):
        raise ValueError('invalid case shard')
    rendezvous(data, 0)
    destinations = hosts(data)
    if output.resolve().is_relative_to(logs.resolve()) or logs.resolve().is_relative_to(output.resolve()):
        raise ValueError('raw logs and published performance must use separate directory trees')
    # cluster-run master inherits umask 077 from SSH setup. Only the dedicated
    # publication tree is traversable by the Actions collector. Raw logs stay private.
    mask = os.umask(0o022)
    try:
        output.mkdir(parents=True, exist_ok=False)
        logs.mkdir(mode=0o700, parents=True, exist_ok=False)
        node_dirs = [logs / f'node-{rank:02}' for rank in range(len(destinations))]
        for directory in node_dirs:
            directory.mkdir(mode=0o700)
    finally:
        os.umask(mask)

    def log_path(rank, index):
        return node_dirs[rank] / f'{index:03}.log'

    def private_open(path, flags):
        return os.open(path, flags, 0o600)

    def launch(rank, host, index):
        worker = ['python3', '-B', str(Path(__file__).resolve()), 'worker', data['id'],
                  data['definition_sha256'], str(index), str(rank)]
        command = worker if host is None else ['cluster-exec', '--', host, *worker]
        with open(log_path(rank, index), 'xb', opener=private_open) as log:
            try:
                return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=CASE_TIMEOUT + 60).returncode
            except subprocess.TimeoutExpired:
                log.write(b'\nWorker exceeded the controller timeout.\n')
                return 124
            except OSError as error:
                log.write(f'\nCould not launch worker: {error}\n'.encode())
                return 125

    def write_summary():
        summary = {'schema_version': 2, 'plan': data['id'], 'suite': data['suite'], 'platform': data['platform'],
                   'nodes': data['nodes'], 'cards_per_node': data['cards_per_node'], 'cases': results,
                   'definition_sha256': data['definition_sha256'], 'suite_revision': data['source']['revision'],
                   'source_sha': os.environ['DEEPEP_REVISION'], 'wheel_sha256': os.environ['EXPECTED_WHEEL_SHA256']}
        temporary = output / 'summary.tmp'
        temporary.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        temporary.chmod(0o644)
        temporary.replace(output / 'summary.json')

    results = []
    write_summary()
    with ThreadPoolExecutor(max_workers=len(destinations)) as pool:
        for index in range(start, end):
            now = time.monotonic()
            futures = [pool.submit(launch, rank, host, index) for rank, host in enumerate(destinations)]
            # Do not start the next rendezvous until all ranks terminate.
            codes = [task.result() for task in futures]
            case = data['cases'][index]
            success = not any(codes)
            performance = collect([log_path(rank, index) for rank in range(len(destinations))],
                                  case['script'], data['cards_per_node']) if success else {
                                      'status': 'not_collected', 'metrics': {}, 'missing_metric_nodes': {}}
            results.append({'id': case['id'], 'name': case['name'], 'return_codes': codes,
                            'duration_seconds': round(time.monotonic() - now, 3), 'performance': performance})
            write_summary()
            print(f'{case["name"]}: {"PASS" if success else "FAIL"} / performance={performance["status"]}', flush=True)
    return int(any(any(case['return_codes']) or case['performance']['status'] != 'complete' for case in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    select = sub.add_parser('matrix')
    selected = sub.add_parser('selection')
    selected.add_argument('profile', choices=['smoke', 'daily', 'full'])
    selected.add_argument('artifact_id')
    selected.add_argument('stage_root', type=Path)
    select.add_argument('profile', choices=['smoke', 'daily', 'full'])
    for mode in ('group', 'worker'):
        p = sub.add_parser(mode)
        p.add_argument('plan', choices=PLANS)
        p.add_argument('digest')
        if mode == 'group':
            p.add_argument('start', type=int)
            p.add_argument('end', type=int)
            p.add_argument('output', type=Path)
            p.add_argument('logs', type=Path)
        else:
            p.add_argument('index', type=int)
            p.add_argument('rank', type=int)
    args = parser.parse_args()
    if args.command == 'matrix':
        print(json.dumps(matrix(args.profile), separators=(',', ':')))
        return 0
    if args.command == 'selection':
        print(stage_selection(args.profile, args.artifact_id, args.stage_root))
        return 0
    data = load(args.plan)
    if data['definition_sha256'] != args.digest:
        raise ValueError('case definition does not match the prepared digest')
    if args.command == 'group':
        return run_group(data, args.start, args.end, args.output, args.logs)
    return run_worker(data, args.index, args.rank)


if __name__ == '__main__':
    sys.exit(main())
