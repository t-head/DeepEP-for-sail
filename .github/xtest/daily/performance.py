"""Parse DeepEP V1 benchmark output and average complete all-node samples."""
from collections import defaultdict
from math import fsum, isfinite
import re

NUM = r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'
BEST = re.compile(r'\[tuning\]\s+Best (dispatch|combine)(?: \(([\w]+)\))?:')
INTER = re.compile(r'\btransmit:\s*' + NUM + r'\s+us,\s*notify:\s*' + NUM +
                   r'\s+us,\s*BW:\s*' + NUM + r'\s+GB/s\s+\(RDMA\),\s*' + NUM + r'\s+GB/s\s+\(NVL\)')
INTRA = re.compile(NUM + r'\s+GB/s\s+\(NVL\)')
LL = re.compile(r'\[rank\s+(\d+)\]\s+(dispatch_[\w]+_combine_[\w]+)\s+zero_copy=(True|False)\s+')
LL_PAIR = re.compile(r'Dispatch bandwidth:\s*' + NUM + r'\s+GB/s,\s*avg_t=' + NUM +
                     r'\s+us\s*\|\s*Combine bandwidth:\s*' + NUM + r'\s+GB/s,\s*avg_t=' + NUM +
                     r'\s+us,\s*Avg Bw:\s*' + NUM + r'\s+GB/s')
LL_HOOK = re.compile(r'Dispatch send/recv time:\s*' + NUM +
                     r'\s+us\s*\|\s*Combine send/recv time:\s*' + NUM + r'\s+us')
LL_TOTAL = re.compile(r'Dispatch \+ combine bandwidth:\s*' + NUM + r'\s+GB/s,\s*avg_t=' + NUM +
                      r'\s+us,\s*min_t=' + NUM + r'\s+us,\s*max_t=' + NUM + r'\s+us')
INTER_FIELDS = {'transmit_us': 'us', 'notify_us': 'us', 'rdma_gbps': 'GB/s', 'nvl_gbps': 'GB/s'}
LL_PAIR_FIELDS = {'dispatch_gbps': 'GB/s', 'dispatch_us': 'us', 'combine_gbps': 'GB/s',
                  'combine_us': 'us', 'avg_gbps': 'GB/s'}
LL_HOOK_FIELDS = {'dispatch_sendrecv_us': 'us', 'combine_sendrecv_us': 'us'}
LL_TOTAL_FIELDS = {'dispatch_combine_gbps': 'GB/s', 'dispatch_combine_us': 'us',
                   'dispatch_combine_min_us': 'us', 'dispatch_combine_max_us': 'us'}
REQUIRED = {
    'test_intranode.py': {'intra.dispatch.bf16.nvl_gbps', 'intra.combine.nvl_gbps'},
    'test_internode.py': {f'inter.{kind}.{key}' for kind in ('dispatch.bf16', 'combine') for key in INTER_FIELDS},
    'test_low_latency.py': {f'll.dispatch_bf16_combine_bf16.non_zero_copy.{key}'
                            for key in LL_PAIR_FIELDS | LL_HOOK_FIELDS | LL_TOTAL_FIELDS},
}


# V2 emits one rank-tagged measurement per mode. Keep EP mode, PP hide/concurrency
# and AGRS size/inplace/batched separate, as in the source suite's collector.
ELASTIC_PATTERNS = {
    'test_ep.py': re.compile(r'EP:\s*(\d+)\s*/\s*(\d+)\s*\|\s*'
                            r'(dispatch|expanded dispatch|cached dispatch|combine|reduced combine):\s*'
                            + NUM + r'\s*GB/s \(SO\),\s*' + NUM + r'\s*GB/s \(SU\),\s*' + NUM
                            + r'\s*us,\s*[0-9.]+\s*bytes\s*\|\s*(?:copy|reduce):\s*'
                            + NUM + r'\s*GB/s,\s*' + NUM + r'\s*us'),
    'test_pp.py': re.compile(r'EP:\s*(\d+)\s*/\s*(\d+)\s*\|\s*hide=([01]), concurrent=(\d+)\s*\|\s*send:\s*'
                            + NUM + r'\s*us,\s*' + NUM + r'\s*GB/s\s*\|\s*recv:\s*'
                            + NUM + r'\s*us,\s*' + NUM + r'\s*GB/s'),
    'test_engram.py': re.compile(r'Rank\s*(\d+)\s*/\s*(\d+)\s*\|\s*issue:\s*'
                                + NUM + r'\s*us,\s*wait:\s*' + NUM + r'\s*us,\s*' + NUM + r'\s*GB/s'),
    'test_agrs.py': re.compile(r'Rank:\s*(\d+)\s*/\s*(\d+)\s*\|\s*(\d+)\s*x\s*(\d+)\s*(MB|KB)\s*\|\s*avg:\s*'
                              + NUM + r'\s*us(?:,\s*' + NUM + r'\s*GB/s)?\s*\(inplace=([01]), batched=([01])\)'),
    'test_barrier.py': re.compile(r'EP:\s*(\d+)\s*/\s*(\d+),\s*barrier time:\s*' + NUM + r'\s*us'),
}
EP_FLAGS = ('do_handle_copy', 'expert_alignment', 'use_fp8_dispatch', 'num_bias',
            'with_previous_event', 'async_with_compute_stream', 'allocate_on_comm_stream')


def parse_elastic(lines, script, rank, processes, nodes):
    runs, units = defaultdict(list), {}
    mode = ''
    for line in lines:
        if script == 'test_ep.py' and '> Testing with ' in line:
            pairs = dict(re.findall(r'(\w+)=(\w+)', line))
            mode = '_'.join(pairs[k].lower() for k in EP_FLAGS) if all(k in pairs for k in EP_FLAGS) else ''
            continue
        match = ELASTIC_PATTERNS[script].search(line)
        if not match:
            continue
        global_rank, total, *values = match.groups()
        if int(total) != nodes * processes or int(global_rank) // processes != rank:
            continue
        if script == 'test_ep.py':
            if not mode:
                continue
            operation, *values = values
            prefix = 'v2.ep.' + mode + '.' + operation.replace(' ', '_')
            metrics = ('so_gbps', 'su_gbps', 'latency_us', 'epilogue_gbps', 'epilogue_us')
        elif script == 'test_pp.py':
            hide, concurrency, *values = values
            prefix = f'v2.pp.hide{hide}_concurrent{concurrency}'
            metrics = ('send_us', 'send_gbps', 'recv_us', 'recv_gbps')
        elif script == 'test_agrs.py':
            count, size, unit, latency, bandwidth, inplace, batched = values
            prefix = f'v2.agrs.size{count}x{size}{unit.lower()}_inplace{inplace}_batched{batched}'
            values, metrics = (latency, bandwidth), ('latency_us', 'bandwidth_gbps')
        elif script == 'test_engram.py':
            prefix, metrics = 'v2.engram', ('issue_us', 'wait_us', 'bandwidth_gbps')
        else:
            prefix, metrics = 'v2.barrier', ('latency_us',)
        for label, value in zip(metrics, values):
            if value is not None and isfinite(float(value)):
                name = f'{prefix}.{label}'
                runs[name].append(float(value))
                units[name] = 'GB/s' if label.endswith('_gbps') else 'us'
    return runs, units


def parse_node(lines, script, node_rank, cards):
    samples = defaultdict(list)
    units = {}

    def add(prefix, fields, match):
        if match is None:
            return
        for (name, unit), text in zip(fields.items(), match.groups()):
            value = float(text)
            if isfinite(value):
                key = f'{prefix}.{name}'
                units[key] = unit
                samples[key].append(value)

    for line in lines:
        if script == 'test_low_latency.py':
            match = LL.search(line)
            if not match:
                continue
            rank, quant, copy = match.groups()
            if int(rank) // cards != node_rank:
                continue  # Never count a measurement echoed from another node.
            prefix = f'll.{quant.lower()}.{"zero_copy" if copy == "True" else "non_zero_copy"}'
            add(prefix, LL_PAIR_FIELDS, LL_PAIR.match(line, match.end()))
            add(prefix, LL_HOOK_FIELDS, LL_HOOK.match(line, match.end()))
            add(prefix, LL_TOTAL_FIELDS, LL_TOTAL.match(line, match.end()))
        else:
            match = BEST.search(line)
            if not match:
                continue
            op, dtype = match.groups()
            if op == 'dispatch' and not dtype:
                continue
            suffix = f'{op}.{dtype.lower()}' if dtype else op
            if script == 'test_internode.py':
                add('inter.' + suffix, INTER_FIELDS, INTER.search(line, match.end()))
            else:
                add('intra.' + suffix, {'nvl_gbps': 'GB/s'}, INTRA.search(line, match.end()))
    return samples, units


def collect(log_paths, script, cards):
    """Read each node once; emit no average for metrics missing any expected node."""
    per_node = []
    units = {}
    for rank, path in enumerate(log_paths):
        with path.open(encoding='utf-8', errors='replace') as stream:
            if script in ELASTIC_PATTERNS:
                samples, node_units = parse_elastic(stream, script, rank, cards, len(log_paths))
            else:
                samples, node_units = parse_node(stream, script, rank, cards)
        per_node.append(samples)
        units.update(node_units)
    metrics, missing = {}, {}
    for name in sorted(units.keys() | REQUIRED.get(script, set())):
        absent = [rank for rank, node in enumerate(per_node) if not node.get(name)]
        if absent:
            missing[name] = absent
        else:
            values = [value for node in per_node for value in node[name]]
            metrics[name] = {'mean': round(fsum(values) / len(values), 2), 'unit': units[name],
                             'nodes': len(per_node), 'samples': len(values)}
    if not units:
        missing['no_metrics'] = list(range(len(log_paths)))
    return {'status': 'incomplete' if missing else 'complete', 'metrics': metrics,
            'missing_metric_nodes': missing}
