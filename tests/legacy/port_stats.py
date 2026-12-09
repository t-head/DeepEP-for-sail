"""Physical TX/RX byte shares of Linux bond members during Best dispatch and combine replay."""
from dataclasses import dataclass
from datetime import timedelta
import errno
import fcntl
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
from time import monotonic


_CONTROL_TIMEOUT_SECONDS = 60
# Leave time for ranks to enter the closing barrier after a slow counter read.
_SNAPSHOT_TIMEOUT_SECONDS = _CONTROL_TIMEOUT_SECONDS - 15
_missing_tool_hints = {
    'ethtool': 'On Ubuntu, run "apt-get update && apt-get install -y ethtool" inside the test container.',
    'ent': 'Provide the EIC ent tool in the test container, for example with '
           '"-v /usr/bin/ent:/usr/local/bin/ent:ro" if the host has it.',
}
_reported_missing_tools = set()
_reported_mapping_errors = set()
_reported_readonly_resources = set()


class _ReadOnlyEicResource(ValueError):
    def __init__(self, pci_address):
        super().__init__('EIC PCI resource0 is read-only')
        self.pci_address = pci_address


@dataclass
class _BondSample:
    members: tuple
    mode: str
    source: str
    counters: dict


def _counter_output(cmd, deadline):
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError('node snapshot deadline reached')
    return subprocess.run(cmd, capture_output=True, timeout=min(10, remaining), check=True).stdout.decode(errors='replace')


def _counter_pair(device, output, tx_name, rx_name):
    counts = {}
    for line in output.splitlines():
        name, _, value = line.strip().partition(':')
        if name in (tx_name, rx_name):
            value = value.strip()
            if name in counts or not value.isdecimal():
                raise ValueError(f'{device}: invalid {name}')
            counts[name] = int(value)
    if len(counts) != 2:
        raise ValueError(f'{device}: missing {tx_name}/{rx_name}')
    return counts[tx_name], counts[rx_name]


def _physical_counters(devices, deadline):
    stats = {dev: _counter_output(['ethtool', '-S', dev], deadline) for dev in devices}
    try:
        return 'phy', {dev: _counter_pair(dev, output, 'tx_bytes_phy', 'rx_bytes_phy')
                       for dev, output in stats.items()}
    except ValueError:
        if not all((Path('/sys/class/net') / dev / 'device/driver').resolve().name == 'tnic_core'
                   for dev in devices):
            raise
    return 'snic_mac', {dev: _counter_pair(dev, output, 'mac_tx_bytes', 'mac_rx_bytes')
                        for dev, output in stats.items()}


def _eic_device(bond):
    device = 'fic2_soe_' + bond
    ndev = Path('/sys/class/infiniband') / device / 'ports/1/gid_attrs/ndevs/0'
    try:
        return device if ndev.read_text().strip() == bond else None
    except FileNotFoundError:
        return None


def _eic_counters(device, deadline):
    # -v emits full decimal values. Without it ent can truncate to eight hex digits.
    cmd = ['ent', 'sar', '-d', device, '-m', 'soe', '-f', 'bytes', '-N', '-R',
           '-n', '1', '-v', '--no-color']
    try:
        output = _counter_output(cmd, deadline)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or b'').decode(errors='replace').strip()
        if 'Read-only file system' in detail and 'resource0' in detail:
            match = re.search(r'/sys/bus/pci/devices/([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:'
                              r'[0-9a-fA-F]{2}\.[0-7])/resource0: Read-only file system', detail)
            raise _ReadOnlyEicResource(match.group(1) if match else None) from exc
        raise ValueError(f'EIC ent sar failed for {device} (exit {exc.returncode}): '
                         f'{detail or "no stderr"}') from exc
    lines = [line.split() for line in output.splitlines() if line.strip()]
    header = next((i for i, fields in enumerate(lines) if fields[0] == 'time'), None)
    if header is None or not re.fullmatch(r'\d\d:\d\d:\d\d', lines[-1][0]):
        raise ValueError('missing ent sar byte sample')
    names = lines[header][1:]
    for continuation in lines[header + 1:-1]:
        if len(continuation) != len(names):
            raise ValueError('unexpected ent sar header')
        names = [a + b for a, b in zip(names, continuation)]
    fields = lines[-1][1:]
    expected = {f'm{i}_soe_{direction}_bytes' for i in (0, 1) for direction in ('o', 'in')}
    if set(names) != expected or len(names) != 4 or len(fields) != 4 or not all(v.isdecimal() for v in fields):
        raise ValueError('unexpected ent sar byte columns')
    counts = dict(zip(names, map(int, fields)))
    return {f'MAC{i}': (counts[f'm{i}_soe_o_bytes'], counts[f'm{i}_soe_in_bytes']) for i in (0, 1)}


def _read_counters(bond, devices, deadline):
    try:
        device = _eic_device(bond)
    except OSError as mapping_error:
        try:
            return _physical_counters(devices, deadline)
        except (OSError, ValueError, subprocess.SubprocessError) as fallback_error:
            raise fallback_error from mapping_error
    if device:
        return 'eic_soe', _eic_counters(device, deadline)
    return _physical_counters(devices, deadline)


def _nic_name(devices):
    names = set()
    for dev in devices:
        path = Path('/sys/class/net') / dev / 'device'
        try:
            driver = (path / 'driver').resolve(strict=True).name
            if driver == 'mlx5_core':
                pci_id = ((path / 'vendor').read_text().strip(), (path / 'device').read_text().strip())
                names.add('CX8' if pci_id == ('0x15b3', '0x1023') else 'mlx5')
            else:
                names.add({'tnic_core': 'SNIC', 'EIC': 'EIC'}.get(driver, 'unknown NIC'))
        except (OSError, RuntimeError):
            return 'unknown NIC'
    return names.pop() if len(names) == 1 else 'unknown NIC'


def _snapshot():
    deadline = monotonic() + _SNAPSHOT_TIMEOUT_SECONDS
    bonds = {}
    readonly_resources = []
    for slaves in sorted(Path('/sys/class/net').glob('*/bonding/slaves')):
        bond = slaves.parents[1].name
        devices = ()
        source = ''
        try:
            mode = slaves.with_name('mode').read_text().strip().partition(' ')[0]
        except OSError:
            mode = ''
        try:
            if monotonic() >= deadline:
                raise TimeoutError('node snapshot deadline reached')
            devices = tuple(sorted(slaves.read_text().split()))
            source, counters = _read_counters(bond, devices, deadline)
        except _ReadOnlyEicResource as exc:
            entry = (bond, exc.pci_address)
            if entry not in _reported_readonly_resources:
                readonly_resources.append(entry)
            counters = {}
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            if isinstance(exc.__cause__, OSError) and bond not in _reported_mapping_errors:
                print(f'[port_stats] {socket.gethostname()} {bond}: EIC mapping could not be read '
                      f'({exc.__cause__}); ethtool fallback also failed: {exc}', flush=True)
                _reported_mapping_errors.add(bond)
            if isinstance(exc, FileNotFoundError) and exc.filename in _missing_tool_hints:
                tool = exc.filename
                nic = 'EIC' if tool == 'ent' else _nic_name(devices)
                if (nic, tool) not in _reported_missing_tools:
                    tool_name = 'ent (Enhance NIC Tools)' if tool == 'ent' else tool
                    print(f'[port_stats] {socket.gethostname()} [{nic}] {tool_name} not found in PATH; '
                          f'skipping port statistics for bonds that require {tool}. '
                          f'{_missing_tool_hints[tool]}', flush=True)
                    _reported_missing_tools.add((nic, tool))
            else:
                print(f'[port_stats] {socket.gethostname()} {bond} read failed: {exc}', flush=True)
            counters = {}
        bonds[bond] = _BondSample(devices, mode, source, counters)
    if readonly_resources:
        affected = ', '.join(f'{bond}={pci or "PCI address unknown"}' for bond, pci in readonly_resources)
        print(f'[port_stats] {socket.gethostname()} [EIC] ent sar: PCI resource0 is read-only '
              f'({affected}). If privileged containers are allowed and the host provides /usr/bin/ent, '
              'docker run options: --privileged -v /usr/bin/ent:/usr/local/bin/ent:ro',
              flush=True)
        _reported_readonly_resources.update(readonly_resources)
    return bonds


def _balance(start, end, tolerance, assess):
    if not start or start.keys() != end.keys():
        return [('unavailable (empty or changed membership)', [], '')]
    fields = []
    for i, direction in enumerate(('TX', 'RX')):
        deltas = {dev: end[dev][i] - start[dev][i] for dev in sorted(start)}
        if min(deltas.values()) < 0:
            fields.append((direction, [], 'unavailable (counter reset)'))
            continue
        total = sum(deltas.values())
        values = []
        for dev, count in deltas.items():
            share = f'{100 * count / total:.2f}%' if total else 'n/a'
            values.append(f'{dev}={count}B({share})')
        if assess and total and len(deltas) > 1:
            expected = 100 / len(deltas)
            deviation = max(abs(100 * count / total - expected) for count in deltas.values())
            status = 'BALANCED' if deviation <= tolerance else 'IMBALANCED'
        else:
            status = 'UNASSESSED'
        fields.append((direction, values, status))
    return fields


def _read_node():
    try:
        return _snapshot()
    except OSError as exc:
        print(f'[port_stats] {socket.gethostname()} snapshot unavailable: {exc}', flush=True)
        return {}


def _tcp_connections():
    connections = set()
    for fd in os.listdir('/proc/self/fd'):
        try:
            if not os.readlink(f'/proc/self/fd/{fd}').startswith('socket:'):
                continue
        except FileNotFoundError:
            continue
        with socket.socket(fileno=os.dup(int(fd))) as sock:
            if sock.family not in (socket.AF_INET, socket.AF_INET6) or sock.type != socket.SOCK_STREAM:
                continue
            try:
                peer = sock.getpeername()
            except OSError as exc:
                if exc.errno == errno.ENOTCONN:  # Listening socket
                    continue
                raise
            connections.add((sock.getsockname()[:2], peer[:2]))
    return connections


def _route_interface(source, destination):
    # Query the established TCP flow, including the ports used by policy routing.
    route = struct.pack('=8BI', socket.AF_INET, 32, 32, 0, 0, 0, 0, 0, 0)
    route += struct.pack('=HH4s', 8, 1, socket.inet_pton(socket.AF_INET, destination[0]))  # RTA_DST
    route += struct.pack('=HH4s', 8, 2, socket.inet_pton(socket.AF_INET, source[0]))  # RTA_SRC
    route += struct.pack('=HHB3x', 5, 27, socket.IPPROTO_TCP)  # RTA_IP_PROTO
    route += struct.pack('=HH2s2x', 6, 28, struct.pack('!H', source[1]))  # RTA_SPORT
    route += struct.pack('=HH2s2x', 6, 29, struct.pack('!H', destination[1]))  # RTA_DPORT
    with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, socket.NETLINK_ROUTE) as sock:
        sock.settimeout(3)
        sock.sendto(struct.pack('=IHHII', 16 + len(route), 26, 1, 1, 0) + route, (0, 0))
        reply = sock.recv(65535)
    length, kind = struct.unpack_from('=IH', reply)
    if kind == 24:  # RTM_NEWROUTE
        offset = 28
        while offset + 4 <= min(length, len(reply)):
            size, attr = struct.unpack_from('=HH', reply, offset)
            if size < 4 or offset + size > len(reply):
                break
            if attr == 4 and size == 8:  # RTA_OIF
                return socket.if_indextoname(struct.unpack_from('=I', reply, offset + 4)[0])
            offset += (size + 3) & ~3
    raise ValueError(f'no output interface for route from {source} to {destination}')


def _independent_control_nic(path):
    # Accept a physical NIC or a VLAN stack ending on a standalone physical NIC.
    while not (path / 'master').exists() and not (path / 'bonding').exists():
        lower = list(path.glob('lower_*'))
        if not lower:
            return (path / 'device').exists()
        if len(lower) != 1 or not (Path('/proc/net/vlan') / path.name).is_file():
            return False
        path = lower[0].resolve()
    return False


def _control_address():
    # Use an explicit Gloo interface or the local IPv4 address used for rendezvous.
    interface = os.getenv('GLOO_SOCKET_IFNAME')
    if not interface:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((os.environ['MASTER_ADDR'], int(os.getenv('MASTER_PORT', '8361'))))
            local_ip = sock.getsockname()[0]
    for _, name in socket.if_nameindex():
        path = Path('/sys/class/net') / name
        if interface and name != interface:
            continue
        if not _independent_control_nic(path):
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            try:
                data = fcntl.ioctl(sock, 0x8915, struct.pack('256s', name.encode()))  # SIOCGIFADDR
            except OSError:
                continue
        address = socket.inet_ntoa(data[20:24])
        if interface or address == local_ip:
            return name, address
    raise ValueError('no independent IPv4 control interface; set GLOO_SOCKET_IFNAME to a management NIC')


def best_control_group(group, local_rank):
    import torch.distributed as dist

    peers = [None] * dist.get_world_size(group)
    for _ in range(2):
        readable = local_rank == 0 and any(sample.counters for sample in _read_node().values())
        dist.all_gather_object(peers, readable, group=group)
        if any(peers):
            break
    else:
        if local_rank == 0:
            print('[port_stats] replay skipped (no readable bond on any node)', flush=True)
        return None
    try:
        if not dist.is_gloo_available():
            raise ValueError('Gloo unavailable')
        interface, address = _control_address()
        existing = _tcp_connections()
        error = None
    except (OSError, KeyError, ValueError) as exc:
        interface, address, error = None, None, str(exc)
    dist.all_gather_object(peers, (address, error), group=group)
    peer_addresses = {ip for ip, _ in peers} - {address}
    error = next((reason for _, reason in peers if reason), None)
    if error:
        if local_rank == 0:
            print(f'[port_stats] phase=best unavailable ({error})', flush=True)
        return None

    previous = os.environ.get('GLOO_SOCKET_IFNAME')
    os.environ['GLOO_SOCKET_IFNAME'] = interface
    control_group = None
    try:
        control_group = dist.new_group(backend='gloo', timeout=timedelta(seconds=_CONTROL_TIMEOUT_SECONDS))
    except (RuntimeError, OSError) as exc:
        error = f'Gloo setup failed on rank {dist.get_rank(group)} ({interface}): {exc}'
    finally:
        if previous is None:
            del os.environ['GLOO_SOCKET_IFNAME']
        else:
            os.environ['GLOO_SOCKET_IFNAME'] = previous

    # Agree on the original group: some ranks may have created the Gloo group.
    dist.all_gather_object(peers, error, group=group)
    error = next((reason for reason in peers if reason), None)
    if not error:
        # A lazy Gloo group can defer TCP connection failures to its first collective.
        try:
            dist.barrier(group=control_group)
            # Check new flows to the management addresses advertised by the other nodes.
            verified_remote = False
            for source, destination in _tcp_connections() - existing:
                if destination[0] not in peer_addresses:
                    continue
                if source[0] != address or _route_interface(source, destination) != interface:
                    raise ValueError(f'TCP connection {source} -> {destination} does not use {interface}')
                verified_remote = True
            if peer_addresses and not verified_remote:
                raise ValueError(f'no inter-node Gloo TCP connection verified on {interface}')
        except (RuntimeError, OSError, ValueError, struct.error) as exc:
            error = f'Gloo control check failed on rank {dist.get_rank(group)} ({interface}): {exc}'
        dist.all_gather_object(peers, error, group=group)
        error = next((reason for reason in peers if reason), None)
    if error:
        if control_group is not None:
            dist.destroy_process_group(control_group)
        if local_rank == 0:
            print(f'[port_stats] phase=best unavailable ({error})', flush=True)
        return None
    return control_group


def _sampling_barrier(group):
    import torch.distributed as dist

    try:
        dist.barrier(group=group)
    except (RuntimeError, OSError) as exc:
        return f'Gloo sampling barrier failed on rank {dist.get_rank()}: {exc}'


def _node_snapshot(group, local_rank):
    import torch

    torch.cuda.synchronize()
    start_error = _sampling_barrier(group)
    counters = _read_node() if local_rank == 0 and not start_error else {}
    end_error = _sampling_barrier(group)
    return counters, start_error or end_error


def _report_window(before, after, label, tolerance):
    prefix = f'[port_stats] host={socket.gethostname()} {label}'
    bonds = sorted(before.keys() | after.keys())
    if not bonds:
        print(f'{prefix} unavailable (no visible bonds)\n', flush=True)
        return

    samples = [after.get(bond) or before[bond] for bond in bonds]
    sources = {sample.source for sample in samples}
    modes = {sample.mode or 'unknown' for sample in samples}
    header = f'{prefix} scope=port_total'
    if len(sources) == 1 and samples[0].source in ('snic_mac', 'eic_soe'):
        header += f' source={samples[0].source}'
    if len(modes) == 1:
        header += f' mode={samples[0].mode or "unknown"}'
    rows = []
    widths = []
    for bond in bonds:
        start, end = before.get(bond), after.get(bond)
        source = (end or start).source
        mode = (end or start).mode or 'unknown'
        if start is None or end is None:
            result = [('unavailable (changed membership)', [], '')]
        elif not start.counters or not end.counters or start.source != end.source:
            result = [('unavailable (missing or changed counter source)', [], '')]
        elif start.members != end.members:
            result = [('unavailable (changed membership)', [], '')]
        else:
            assess = start.mode == end.mode and mode in ('802.3ad', 'balance-xor', 'balance-rr')
            result = _balance(start.counters, end.counters, tolerance, assess)
        row = f'  {bond}'
        if len(sources) > 1:
            row += f' source={source or "unknown"}'
        if len(modes) > 1:
            row += f' mode={mode}'
        rows.append((row, result))
        for _, values, _ in result:
            for i, value in enumerate(values):
                if i == len(widths):
                    widths.append(0)
                widths[i] = max(widths[i], len(value))

    lines = [header]
    for row, result in rows:
        lines.append(row)
        for direction, values, status in result:
            if values:
                columns = [value.ljust(width) for value, width in zip(values, widths)]
                columns.extend(' ' * width for width in widths[len(values):])
                lines.append(f'    {direction}  ' + '  '.join([*columns, status]))
            else:
                lines.append(f'    {direction}  {status}'.rstrip())
    print('\n'.join(lines) + '\n', flush=True)


def sample_best(replay, control_group, group, local_rank, label, tolerance):
    import torch.distributed as dist

    before, start_error = _node_snapshot(control_group, local_rank)
    # Keep the collective order identical even if a sampling barrier failed on one rank.
    for _ in range(60):
        replay()
    after, end_error = _node_snapshot(control_group, local_rank)
    # Coordinate on the original group only after the end counters have been read.
    errors = [None] * dist.get_world_size(group)
    dist.all_gather_object(errors, start_error or end_error, group=group)
    error = next((reason for reason in errors if reason), None)
    if error:
        if local_rank == 0:
            print(f'[port_stats] {label} unavailable ({error})', flush=True)
        return False
    if local_rank == 0:
        _report_window(before, after, label, tolerance)
    return True
