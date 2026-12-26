#!/usr/bin/env python3
"""Validate Daily definitions, shard by hardware, and run the exact case argv on every node."""
import argparse
import errno
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time

from export_cases import ELASTIC, PLANS, SCRIPTS, plan_filename, processes_per_node
from performance import collect

ROOT = Path(__file__).resolve().parent
TOPOLOGY = {'m890p': 'ICN64_890P_CX8', 'oam810e_eic': '810E_EIC'}
SELECTORS = {'m890p': 'board-type=ZW-M890P,nic-type=cx8',
             'oam810e_eic': 'board-type=OAM-810E,nic-type=eic'}
TEST_PLATFORMS = ('all', *SELECTORS)
NUMERIC = {'--num-pernode', '--num-tokens', '--num-experts', '--num-topk', '--hidden-size', '--ll-with-icn'}
FLAGS = {'--allow-mnnvl', '--daily', '--without-barrier', '--cross-rack'}
BASE_ENV = {'NCCL_DEBUG_SUBSYS': 'INIT,PROFILE', 'NCCL_DEBUG': 'TRACE', 'NCCL_COMM_BLOCKING': '1',
            'PCCL_STATE_MONITOR_LEVEL': '2', 'PCCL_STATE_MONITOR_TIMEOUT_MS': '300000',
            'PPU_TEST_UPLOAD': 'false'}
SHM_ENV = {'NVSHMEM_IBRC_ENABLE_MULTI_PATH': 'true', 'SAILSHMEM_IBGDA_ENABLE_MULTI_PATH': 'true',
           'NVSHMEM_SHARED_RQ': 'false', 'PCCL_ALGO': '^TREE', 'SAILSHMEM_IBRC_ENABLE_MULTI_PATH': '1'}
EIC_SOCKET_ENV = {'NCCL_SOCKET_FAMILY': 'AF_INET6', 'NCCL_SOCKET_IFNAME': 'bond0'}
CASE_TIMEOUT = 1800
SHARD_SIZE = 64
NAS_METRIC = re.compile(r'(?:intra|inter|ll|v2\.(?:ep|pp|engram|agrs|barrier))\.[a-z0-9_.]{1,120}')


ELASTIC_OPTIONS = {'test_ep.py': {'--num-processes', '--hidden', '--num-experts', '--num-topk', '--num-tokens',
                                '--prefer-overlap-with-compute', '--num-sms'},
                   'test_pp.py': {'--num-processes', '--hidden', '--num-tokens'},
                   'test_engram.py': {'--num-processes', '--num-tokens'},
                   'test_agrs.py': {'--num-processes'}, 'test_barrier.py': {'--num-processes'}}


def case_options(args, script=None):
    elastic = script in ELASTIC
    numeric = ELASTIC_OPTIONS[script] if elastic else NUMERIC
    flags = set() if elastic else FLAGS
    options = {}
    index = 0
    while index < len(args):
        name = args[index]
        if name in options or name not in flags | numeric:
            raise ValueError(f'unexpected or duplicate option {name!r}')
        index += 1
        value = True
        if name in numeric:
            if index >= len(args) or not re.fullmatch(r'[0-9]+[Kk]?' if name == '--num-tokens' and not elastic else r'[0-9]+', args[index]):
                raise ValueError(f'invalid value for {name}')
            value = args[index]
            index += 1
        options[name] = value
    required = numeric - ({'--num-sms', '--prefer-overlap-with-compute'} if elastic else {'--ll-with-icn'})
    if (not required <= options.keys() or options.get('--ll-with-icn', '0') not in {'0', '1'}
            or options.get('--prefer-overlap-with-compute', '0') not in {'0', '1'}):
        raise ValueError('missing numeric option or invalid ICN value')
    return options


def load(plan):
    label, platform, nodes, cards = PLANS[plan]
    raw = (ROOT / plan_filename(plan)).read_bytes()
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
        if script not in SCRIPTS or (script in ELASTIC) != ('_V2' in label):
            raise ValueError(f'{name}: invalid test script for the plan')
        options = case_options(case['args'], script)
        if processes_per_node(script, options) not in ({1, cards} if script == 'test_pp.py' else {cards}):
            raise ValueError(f'{name}: invalid process count')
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


def matrix(profile, *, test_platform='all'):
    if test_platform not in TEST_PLATFORMS:
        raise ValueError(f'unknown test platform: {test_platform}')
    rows = []
    revision = None
    for plan in PLANS:
        data = load(plan)
        src = data['source']['revision']
        if revision is not None and revision != src:
            raise ValueError('mixed source revisions')
        revision = src
        nodes, platform = data['nodes'], data['platform']
        if test_platform != 'all' and platform != test_platform:
            continue
        if profile == 'daily' and (nodes > 4 or 'multi2rack' in plan):
            continue
        count = len(data['cases'])
        if profile == 'smoke':
            preferred = ('test_ep.py' if plan.startswith('shm-v2-') else
                         'test_low_latency.py' if platform == 'oam810e_eic' else
                         'test_internode.py' if nodes in {2, 4} else 'test_intranode.py')
            candidates = [i for i, case in enumerate(data['cases']) if case['script'] == preferred]
            # Check topology-specific behavior with a small but otherwise unchanged source case.
            def tokens(i):
                value = case_options(data['cases'][i]['args'], preferred)['--num-tokens'].lower()
                return int(value.rstrip('k')) * (1024 if value.endswith('k') else 1)
            index = min(candidates, key=tokens)
            groups = [(index, index + 1)]
        else:
            groups = [(i, min(i + SHARD_SIZE, count)) for i in range(0, count, SHARD_SIZE)]
        for i, (start, end) in enumerate(groups, 1):
            rows.append({'id': f'{plan}-{i:02}', 'plan': plan, 'platform': platform, 'nodes': nodes,
                         'cards': data['cards_per_node'], 'start': start, 'end': end, 'count': end - start,
                         'node_selector': SELECTORS[platform], **rack_placement(plan, platform),
                         'segment_policy': 'same' if platform == 'oam810e_eic' else '',
                         'definition_sha256': data['definition_sha256']})
    return {'include': rows}



def rack_placement(plan, platform):
    if 'multi2rack' in plan:
        return {'rack_policy': 'spread', 'rack_count': '2'}
    return {'rack_policy': 'same' if platform == 'm890p' else '', 'rack_count': ''}


def selection(profile, artifact_id, source, wheel, matrix_json, *, test_platform='all'):
    if not re.fullmatch(r'[1-9][0-9]*', str(artifact_id)) or not re.fullmatch(r'[0-9a-f]{40}', source):
        raise ValueError('invalid wheel artifact ID or source revision')
    if not re.fullmatch(r'[0-9a-f]{64}', wheel):
        raise ValueError('invalid wheel SHA-256')
    actual = matrix(profile, test_platform=test_platform)
    if json.loads(matrix_json) != actual:
        raise ValueError('prepared matrix does not match the selected Case definitions')
    groups = []
    for row in actual['include']:
        data = load(row['plan'])
        groups.append(group_selection(row['id'], data, row['start'], row['end']))
    return {'schema_version': 1, 'repository': 't-head/deepep-for-sail', 'source_revision': source,
            'build_artifact_id': str(artifact_id), 'wheel_sha256': wheel, 'profile': profile, 'groups': groups}


def group_selection(group, data, start, end):
    return {'id': group, 'plan': data['id'], 'suite': data['suite'], 'platform': data['platform'],
            'topology': TOPOLOGY[data['platform']], 'nodes': data['nodes'], 'cards_per_node': data['cards_per_node'],
            **rack_placement(data['id'], data['platform']), 'definition_sha256': data['definition_sha256'], 'suite_revision': data['source']['revision'],
            'case_count': end - start,
            'cases': [{key: case[key] for key in ('id', 'name')} for case in data['cases'][start:end]]}


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def selection_digest(raw):
    # The same single-entry tree framing as PCCL case_group_cache.tree_sha256.
    name = b'selection.json'
    return hashlib.sha256(len(name).to_bytes(4, 'big') + name + len(raw).to_bytes(8, 'big') + raw).hexdigest()


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name + '-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.chmod(0o644)
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def verify_reader_access(path, regular_file=False):
    # NAS consumers may have a different UID and group. Never relax permissions
    # on private logs; only apply this check to the publication paths.
    if os.name == 'posix':
        required = 0o004 if regular_file else 0o005
        if stat.S_IMODE(path.stat().st_mode) & required != required:
            raise ValueError(f'NAS publication path is not readable by the collector: {path.name}')


def read_selection(root, digest):
    if not re.fullmatch(r'[0-9a-f]{64}', digest):
        raise ValueError('invalid staged selection digest')
    directory = root / digest
    path = directory / 'selection.json'
    if directory.is_symlink() or path.is_symlink() or set(directory.iterdir()) != {path} or not path.is_file():
        raise ValueError('invalid staged selection tree')
    verify_reader_access(directory)
    verify_reader_access(path, regular_file=True)
    raw = path.read_bytes()
    if selection_digest(raw) != digest:
        raise ValueError('staged DeepEP Case selection differs')
    return json.loads(raw)


def stage_selection(value, root):
    raw = json_bytes(value)
    digest = selection_digest(raw)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.staging-', dir=root) as temporary:
        stage = Path(temporary) / 'tree'
        stage.mkdir()
        atomic_json(stage / 'selection.json', value)
        stage.chmod(0o755)
        try:
            stage.rename(root / digest)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY, errno.EACCES) or not (root / digest).is_dir():
                raise
    if read_selection(root, digest) != value:
        raise ValueError('staged DeepEP Case selection differs')
    return digest


def verify_selection_identity(value):
    actual = (value['repository'], value['source_revision'], value['wheel_sha256'], value['build_artifact_id'])
    expected = ('t-head/deepep-for-sail', os.environ['DEEPEP_REVISION'], os.environ['EXPECTED_WHEEL_SHA256'],
                os.environ['BUILD_ARTIFACT_ID'])
    if value['schema_version'] != 1 or actual != expected:
        raise ValueError('staged Case selection is not bound to the expected source and wheel')


def verify_summary(path, group, value, digest):
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f'{group["id"]}: missing or invalid NAS summary file')
    verify_reader_access(path.parent)
    verify_reader_access(path, regular_file=True)
    raw = path.read_bytes()
    report = json.loads(raw)
    for key in ('plan', 'suite', 'platform', 'nodes', 'cards_per_node', 'definition_sha256', 'suite_revision'):
        if report[key] != group[key]:
            raise ValueError(f'{group["id"]}: summary does not match selected {key}')
    if (report['schema_version'], report['source_sha'], report['wheel_sha256'], report['groups_sha256']) != (
            2, value['source_revision'], value['wheel_sha256'], digest):
        raise ValueError(f'{group["id"]}: summary source, wheel or selection mismatch')
    cases = report['cases']
    if [{k: c[k] for k in ('id', 'name')} for c in cases] != group['cases'] or len(cases) != group['case_count']:
        raise ValueError(f'{group["id"]}: final Case identities, counts or ordering differ from the staged selection')
    for case in cases:
        codes, perf = case['return_codes'], case['performance']
        if len(codes) != group['nodes'] or any(type(code) is not int or code != 0 for code in codes):
            raise ValueError(f'{group["id"]}: Case did not pass on every node')
        if perf['status'] != 'complete' or perf['missing_metric_nodes'] or not perf['metrics'] or any(
                metric['nodes'] != group['nodes'] or type(metric['samples']) is not int
                or metric['samples'] < group['nodes'] or type(metric['mean']) not in (int, float)
                or not math.isfinite(metric['mean']) or metric['mean'] < 0
                or not NAS_METRIC.fullmatch(name) or not name.endswith(('_gbps', '_us'))
                or metric['unit'] != ('GB/s' if name.endswith('_gbps') else 'us')
                for name, metric in perf['metrics'].items()):
            raise ValueError(f'{group["id"]}: incomplete or invalid all-node performance')
        if value['profile'] == 'smoke' and group['plan'].startswith('shm-v2-') and not all(
                name.startswith('v2.ep.') for name in perf['metrics']):
            raise ValueError(f'{group["id"]}: V2 smoke must publish v2.ep metrics')
    return {'id': group['id'], 'case_count': len(cases), 'summary_sha256': hashlib.sha256(raw).hexdigest()}


def reconcile(results, value, digest, group=None):
    groups = value['groups']
    if group is not None:
        groups = [row for row in groups if row['id'] == group]
        if len(groups) != 1:
            raise ValueError('unknown hardware shard')
    elif {p.name for p in results.iterdir()} != {row['id'] for row in groups}:
        raise ValueError('NAS result shards differ from the staged selection')
    rows = [verify_summary(results / row['id'] / 'summary.json', row, value, digest) for row in groups]
    return {'schema_version': 1, 'status': 'PASSED', 'groups_sha256': digest,
            'source_revision': value['source_revision'], 'build_artifact_id': value['build_artifact_id'],
            'wheel_sha256': value['wheel_sha256'], 'profile': value['profile'], 'groups': rows,
            'case_count': sum(row['case_count'] for row in rows)}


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
    directory = 'elastic' if case['script'] in ELASTIC else 'legacy'
    script = ROOT.parents[2] / 'tests' / directory / case['script']
    env = os.environ.copy()
    for key in ('DEEPEP_NUM_MAX_ICN_PEERS', 'DEEPEP_INTERNODE_TRANSPORT_MODE', 'LD_DEBUG'):
        env.pop(key, None)
    env.update(BASE_ENV)
    if data['platform'] == 'm890p':
        env.update(SHM_ENV)
    env.update(case['env'])
    if data['platform'] == 'oam810e_eic':
        # Apply after worker setup (which selects the default-route interface) and Case overrides.
        env.update(EIC_SOCKET_ENV)
        settings = ' '.join(f'{key}={env[key]}' for key in EIC_SOCKET_ENV)
        print(f'EIC worker rank {expected_rank}: {settings}', flush=True)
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


def run_group(data, start, end, output, logs, groups_sha256):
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
                   'source_sha': os.environ['DEEPEP_REVISION'], 'wheel_sha256': os.environ['EXPECTED_WHEEL_SHA256'],
                   'groups_sha256': groups_sha256}
        atomic_json(output / 'summary.json', summary)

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
            slots = processes_per_node(case['script'], case_options(case['args'], case['script']))
            performance = collect([log_path(rank, index) for rank in range(len(destinations))],
                                  case['script'], slots) if success else {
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
    select.add_argument('profile', choices=['smoke', 'daily', 'full'])
    selected = sub.add_parser('selection')
    selected.add_argument('profile', choices=['smoke', 'daily', 'full'])
    selected.add_argument('cache', type=Path)
    for command in (select, selected):
        command.add_argument('--platform', choices=TEST_PLATFORMS, default='all')
    check = sub.add_parser('reconcile')
    check.add_argument('cache', type=Path)
    check.add_argument('digest')
    check.add_argument('results', type=Path)
    check.add_argument('--group')
    check.add_argument('--output', type=Path)
    for mode in ('group', 'worker'):
        p = sub.add_parser(mode)
        p.add_argument('plan', choices=PLANS)
        p.add_argument('digest')
        if mode == 'group':
            p.add_argument('start', type=int)
            p.add_argument('end', type=int)
            p.add_argument('output', type=Path)
            p.add_argument('logs', type=Path)
            p.add_argument('cache', type=Path)
            p.add_argument('groups_sha256')
        else:
            p.add_argument('index', type=int)
            p.add_argument('rank', type=int)
    args = parser.parse_args()
    if args.command == 'matrix':
        print(json.dumps(matrix(args.profile, test_platform=args.platform), separators=(',', ':')))
        return 0
    if args.command == 'selection':
        value = selection(args.profile, os.environ['BUILD_ARTIFACT_ID'], os.environ['DEEPEP_REVISION'],
                          os.environ['EXPECTED_WHEEL_SHA256'], os.environ['DAILY_MATRIX'], test_platform=args.platform)
        digest = stage_selection(value, args.cache)
        for parent in (args.cache.parent.parent, args.cache.parent, args.cache):
            verify_reader_access(parent)
        verify_selection_identity(read_selection(args.cache, digest))
        print(digest)
        return 0
    if args.command == 'reconcile':
        value = read_selection(args.cache, args.digest)
        verify_selection_identity(value)
        verify_reader_access(args.results)
        receipt = reconcile(args.results, value, args.digest, args.group)
        if args.output:
            atomic_json(args.output, receipt)
        print(f'Verified {receipt["case_count"]} Cases in {len(receipt["groups"])} NAS shard(s).')
        return 0
    data = load(args.plan)
    if data['definition_sha256'] != args.digest:
        raise ValueError('case definition does not match the prepared digest')
    if args.command == 'group':
        value = read_selection(args.cache, args.groups_sha256)
        verify_selection_identity(value)
        group = group_selection(args.output.name, data, args.start, args.end)
        if [row for row in value['groups'] if row['id'] == group['id']] != [group]:
            raise ValueError('worker Case list does not match the staged shard')
        return run_group(data, args.start, args.end, args.output, args.logs, args.groups_sha256)
    return run_worker(data, args.index, args.rank)


if __name__ == '__main__':
    sys.exit(main())
