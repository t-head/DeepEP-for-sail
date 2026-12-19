import os
import torch
import socket
import torch.distributed as dist
from typing import Callable, List, Tuple, Optional, Union

# noinspection PyUnresolvedReferences
import deep_ep._C as _C
# noinspection PyUnresolvedReferences
from deep_ep._C import Config, EventHandle
from ..utils.event import EventOverlap
from ..utils.comm import is_group_in_same_mnnvl_domain
from ..utils.envs import configure_eic_normal_env
def DJB2aHash(s) -> int:
    hash_value = 5381
    for char in s:
        hash_value = ((hash_value << 5) + hash_value) ^ ord(char)
    return hash_value & 0x7FFFFFFFFFFFFFFF

def get_container_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # try connect to a fake ip
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    except Exception:
        print('Get ip addr failed !')
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip


# Supported `local_ranks` values in C++ `Buffer` (`NUM_MAX_NVL_PEERS == 64`).
_VALID_INTRANODE_LOCAL_RANKS = (2, 4, 8, 16, 32, 64)
_BUFFER_ALIGNMENT_BYTES = 128
_MAX_SIGNED_INT_ALIGNED = ((2 ** 31 - 1) // _BUFFER_ALIGNMENT_BYTES) * _BUFFER_ALIGNMENT_BYTES


def _make_all_gather(group: Optional[dist.ProcessGroup], comm):
    if group is not None:
        rank = group.rank()
        group_size = group.size()
        def all_gather_object(obj):
            object_list = [None] * group_size
            dist.all_gather_object(object_list, obj, group)
            return object_list
        return rank, group_size, all_gather_object
    if comm is not None:
        return comm.Get_rank(), comm.Get_size(), comm.allgather
    raise ValueError("no communicator")


def _get_host_device_count() -> int:
    """Return physical device count matching C++ `Config::num_local_devices` (`get_hgml_device_count`)."""
    if hasattr(_C, 'get_hgml_device_count'):
        try:
            count = int(_C.get_hgml_device_count())
            if count > 0:
                return count
        except Exception:
            pass
    return 0


def _probe_all_ranks_fabric_reachable(rank: int, hosts: List[int], all_gather_object: Callable) -> bool:
    """Verify via real HG_MEM_HANDLE_TYPE_FABRIC export/import/map that all ranks share one Fabric domain.

    Every participating rank allocates and exports a minimum-granularity Fabric probe buffer (mirroring
    `hg_mem_set_access_all`), then imports one representative handle from each remote host. This validates
    every participating device and its actual allocator access requirements in O(num_nodes) per rank
    without relying on HGML static metadata or initializing sailSHMEM.
    """
    rep_rank_by_host = {}
    for r, h in enumerate(hosts):
        if h not in rep_rank_by_host:
            rep_rank_by_host[h] = r

    # Single host needs no cross-node Fabric probe.
    if len(rep_rank_by_host) <= 1:
        return True

    my_host = hosts[rank]
    probe = _C.FabricProbe()
    try:
        my_payload = None
        if probe.init():
            my_payload = (probe.get_handle_bytes(), probe.size())

        all_payloads = all_gather_object(my_payload)

        # Every participating device must successfully allocate, grant access, and export a Fabric handle.
        if any(p is None for p in all_payloads):
            return False

        local_ok = True
        for peer_host, peer_rep in rep_rank_by_host.items():
            if peer_host == my_host:
                continue
            peer_handle_bytes, peer_size = all_payloads[peer_rep]
            if not _C.FabricProbe.try_import(peer_handle_bytes, peer_size):
                local_ok = False
                break

        # Collective gather also synchronizes all remote imports before releasing `probe`.
        all_results = all_gather_object(local_ok)
        all_reachable = all(r is True for r in all_results)
    finally:
        probe.release()

    return all_reachable

class Buffer:
    """
    The core expert-parallel (EP) communication buffers for Mixture of Experts (MoE) model, which supports:
        - high-throughput intranode all-to-all (dispatch and combine, using NVLink)
        - high-throughput internode all-to-all (dispatch and combine, using RDMA and NVLink)
        - low-latency all-to-all (dispatch and combine, using RDMA)

    Attributes:
        num_sms: the SMs used in high-throughput kernels.
        rank: the local rank number.
        group_size: the number of ranks in the group.
        group: the communication group.
        num_nvl_bytes: the buffer size for intranode NVLink communication.
        num_rdma_bytes: the buffer size for internode (also for intranode with low-latency mode) RDMA communication.
        runtime: the C++ runtime.
    """

    num_sms: int = 20

    def __init__(self, group: Optional[dist.ProcessGroup],
                 num_nvl_bytes: int = 0, num_rdma_bytes: int = 0,
                 low_latency_mode: bool = False, num_qps_per_rank: int = 12,
                 allow_nvlink_for_low_latency_mode: bool = True,
                 allow_mnnvl: bool = False,
                 use_fabric: bool = False,
                 explicitly_destroy: bool = False,
                 backend: Optional[str] = None,
                 comm = None) -> None:
        """
        Initialize the communication buffer.

        Arguments:
            group: the communication group.
            num_nvl_bytes: the buffer size for intranode NVLink communication.
            num_rdma_bytes: the buffer size for internode (also for intranode with low-latency mode) RDMA communication.
            low_latency_mode: whether to enable low-latency mode.
            num_qps_per_rank: the number of QPs for RDMA, the low-latency mode requires that this number equals
                to the number of local experts.
            allow_nvlink_for_low_latency_mode: whether allow NVLink traffic for low-latency mode, you should notice
                this is somehow incompatible with the hook-based overlapping.
                Warning: PCIe connections may lead to errors due to memory ordering issues,
                please make sure all connections are via NVLink.
            allow_mnnvl: whether to allow MNNVL
            use_fabric: whether to use fabric API for memory buffers.
            explicitly_destroy: If this flag is set to True, you need to explicitly call `destroy()` to release resources;
                otherwise, the resources will be released by the destructor.
                Note: Releasing resources in the destructor may cause Python's exception handling process to hang.
            backend: the internode communication backend, `'sailshmem'` or `'pccl_gin'`. Defaults to the one this
                DeepEP was built with (see `DEEPEP_BACKEND` in `setup.py`); requesting the other one is an error,
                as only the compiled backend's kernels exist in the extension.
            comm: the mpi4py.MPI.Comm communicator if group is absent.
        """

        # Initialize the CPP runtime
        self.rank, self.group_size, all_gather_object = _make_all_gather(group, comm)
        if group is not None:
            self.group = group
        self.num_nvl_bytes = num_nvl_bytes
        self.num_rdma_bytes = num_rdma_bytes
        self.low_latency_mode = low_latency_mode
        self.local_ranks = 0
        self.num_qps_per_rank = num_qps_per_rank

        # Obtain host membership, consistent `DEEPEP_USE_INTERNODE`, and host device count across ranks.
        local_host = DJB2aHash(socket.gethostname() + get_container_ip())
        local_use_internode = os.getenv('DEEPEP_USE_INTERNODE', '0').strip().lower() in ('1', 'true', 'yes', 'on')
        local_device_count = _get_host_device_count()
        rank_init_info = all_gather_object((local_host, local_use_internode, local_device_count))
        hosts = [item[0] for item in rank_init_info]
        use_internode = any(item[1] for item in rank_init_info)
        host_device_counts = [item[2] for item in rank_init_info]
        min_host_device_count = min(host_device_counts) if all(c > 0 for c in host_device_counts) else 0

        host_rank_counts = {}
        for host in hosts:
            host_rank_counts[host] = host_rank_counts.get(host, 0) + 1
        self.local_ranks = host_rank_counts[local_host]
        assert self.local_ranks > 0 and self.local_ranks <= 16
        host_local_ranks = self.local_ranks
        min_host_local_ranks = min(host_rank_counts.values())

        # icn use status (bit 2 tracks single-host topology for LL direct path)
        self.icn_use = int(allow_nvlink_for_low_latency_mode) | (int(allow_mnnvl) << 1) | (int(self.group_size == host_local_ranks) << 2)

        # Resolve multi-node intranode (Fabric) mode:
        # 1) Explicit `DEEPEP_USE_INTERNODE=1` forces the RDMA internode path (skipping Fabric).
        # 2) Explicit `DEEPEP_NUM_MAX_ICN_PEERS` overrides auto-detection (e.g. set to host device count to force RDMA).
        # 3) Otherwise, for multi-node groups of supported intranode size with non-zero `num_nvl_bytes`
        #    (or an empty non-LL buffer for barrier/layout), probe cross-node Fabric reachability
        #    and default to multi-node intranode whenever supported (including dual-purpose
        #    `low_latency_mode=True` + `num_nvl_bytes > 0` buffers, while preserving `num_rdma_bytes`
        #    for low-latency kernels).
        env_icn_peers_str = os.getenv('DEEPEP_NUM_MAX_ICN_PEERS')
        auto_fabric_promoted = False
        manual_fabric_override = False
        if use_internode:
            use_fabric = False
        elif env_icn_peers_str is not None and env_icn_peers_str.strip() != '':
            env_icn_peers = int(env_icn_peers_str)
            if env_icn_peers == self.group_size and self.group_size <= 64 and self.group_size > host_local_ranks:
                self.local_ranks = self.group_size
                use_fabric = True
                manual_fabric_override = True
            else:
                use_fabric = False
        elif (self.group_size > host_local_ranks
              and self.group_size in _VALID_INTRANODE_LOCAL_RANKS
              and (num_nvl_bytes > 0 or (not low_latency_mode and num_rdma_bytes == 0))):
            if _probe_all_ranks_fabric_reachable(self.rank, hosts, all_gather_object):
                self.local_ranks = self.group_size
                use_fabric = True
                auto_fabric_promoted = True
            else:
                use_fabric = False
        else:
            use_fabric = False

        # Adjust buffer sizes passed to C++ for multi-node Fabric intranode:
        # - After auto-promotion, scale `num_nvl_bytes` by `ceil(local_ranks / scale_denom)` where
        #   `scale_denom` aligns with `Config::num_local_devices` (host device count) so full-node
        #   and sub-node deployments (e.g. 2x4=8 or 4x4=16 on 8-GPU hosts) scale accurately without
        #   process-global hint history or cross-rank mismatch.
        # - In non-LL multi-node intranode (auto or manual `DEEPEP_NUM_MAX_ICN_PEERS`), zero C++
        #   `num_rdma_bytes` to skip sailSHMEM/RDMA initialization and avoid asserting on callers
        #   that pass a non-zero `num_rdma_bytes`.
        # - In dual-purpose `low_latency_mode=True` buffers, keep `num_rdma_bytes` intact for LL
        #   kernels and cap auto-scaled `alloc_nvl_bytes <= INT_MAX` (128B aligned) to bound HBM
        #   when LL callers pass a fixed unused NVL pool.
        # - Keep `self.num_nvl_bytes` and `self.num_rdma_bytes` at the caller's requested values so
        #   caller buffer caches compare subsequent host-sized hints on the same scale without
        #   reusing under-sized buffers or repeatedly reallocating.
        alloc_nvl_bytes, alloc_rdma_bytes = num_nvl_bytes, num_rdma_bytes
        if auto_fabric_promoted:
            if alloc_nvl_bytes > 0:
                scale_denom = max(min_host_local_ranks, min(self.local_ranks, min_host_device_count))
                scale_ratio = max(1, (self.local_ranks + scale_denom - 1) // scale_denom)
                scaled_nvl = alloc_nvl_bytes * scale_ratio
                if low_latency_mode:
                    scaled_nvl = min(scaled_nvl, _MAX_SIGNED_INT_ALIGNED)
                alloc_nvl_bytes = ((scaled_nvl + _BUFFER_ALIGNMENT_BYTES - 1) // _BUFFER_ALIGNMENT_BYTES) * _BUFFER_ALIGNMENT_BYTES
            if not low_latency_mode and alloc_rdma_bytes > 0:
                alloc_rdma_bytes = 0
            if self.rank == 0:
                num_hosts = len(host_rank_counts)
                mode_tag = 'dual intranode + low-latency' if low_latency_mode else 'multi-node intranode'
                print(
                    f'[DeepEP] Auto-detected same-Fabric domain ({self.group_size} ranks across '
                    f'{num_hosts} hosts): enabled {mode_tag} (use_fabric=True), '
                    f'allocated num_nvl_bytes {num_nvl_bytes} -> {alloc_nvl_bytes} B, '
                    f'num_rdma_bytes {num_rdma_bytes} -> {alloc_rdma_bytes} B',
                    flush=True,
                )
        elif manual_fabric_override and not low_latency_mode and alloc_rdma_bytes > 0:
            alloc_rdma_bytes = 0

        self.explicitly_destroy = explicitly_destroy

        # Backend selection (legacy path only): 'sailshmem' | 'pccl_gin'. Fixed at build
        # time -- `_C` only carries the compiled backend's kernels -- so default to it and
        # reject a mismatch here, where the message can name the rebuild knob.
        # Env var DEEPEP_BACKEND overrides the constructor argument.
        compiled_backend = _C.get_compiled_backend()
        backend = os.getenv('DEEPEP_BACKEND', backend) or compiled_backend
        assert backend in ('sailshmem', 'pccl_gin'), f'Unknown DeepEP backend: {backend}'
        assert backend == compiled_backend, \
            f'DeepEP was built with the {compiled_backend} backend, but {backend} was requested; ' \
            f'rebuild with DEEPEP_BACKEND={backend}'
        self.backend = backend
        backend_kind = 0 if backend == 'sailshmem' else 1

        self.runtime = _C.Buffer(self.rank, self.local_ranks, self.group_size, alloc_nvl_bytes, alloc_rdma_bytes, low_latency_mode, explicitly_destroy, use_fabric, self.icn_use, backend_kind)

        # Synchronize device IDs
        local_device_id = self.runtime.get_local_device_id()
        device_ids = all_gather_object(local_device_id)

        # Synchronize IPC handles
        local_ipc_handle = self.runtime.get_local_ipc_handle()
        ipc_handles = all_gather_object(local_ipc_handle)

        # Synchronize unique IDs
        root_unique_id = None

        if self.runtime.get_num_rdma_ranks() > 1 or low_latency_mode:
            if self.backend == 'sailshmem':
                disable_network = os.getenv('DEEPEP_DISABLE_NETWORK', '0')
                if self.low_latency_mode:
                    # Enable IBGDA
                    assert num_qps_per_rank > 0
                    os.environ['SAILSHMEM_DISABLE_P2P'] = '0' if allow_nvlink_for_low_latency_mode else '1'
                    os.environ['SAILSHMEM_IB_ENABLE_IBGDA'] = '1'
                    os.environ['SAILSHMEM_IBGDA_NIC_HANDLER'] = 'gpu'
                    # LL supports only GPU-resident NIC queues, not Host queues.
                    os.environ['SAILSHMEM_IBGDA_FORCE_NIC_BUF_MEMTYPE'] = 'gpumem'
                    os.environ['SAILSHMEM_IBGDA_NUM_RC_PER_PE'] = f'{num_qps_per_rank}'
                    # Make sure QP depth is always larger than the number of on-flight WRs, so that we can skip WQ slot check
                    os.environ['SAILSHMEM_QP_DEPTH'] = '1024'
                    # NOTES: initialization requires at least 256 MiB
                    os.environ['SAILSHMEM_CUMEM_GRANULARITY'] = f'{2 ** 29}'

                else:
                    os.environ['SAILSHMEM_IB_ENABLE_IBGDA'] = '0'
                    os.environ['SAILSHMEM_IBRC_PROXY_DISABLE_FENCE'] = '1'
                    if os.getenv('SAILSHMEM_IBRC_PROXY_EP_NUM') == None:
                        os.environ['SAILSHMEM_IBRC_PROXY_EP_NUM'] = f'{num_qps_per_rank}'
                    if disable_network == '0' and os.getenv('SAILSHMEM_REMOTE_TRANSPORT', 'ibrc').lower() == 'ibrc':
                        configure_eic_normal_env()

                # Reduce gpu memory usage
                # 7 default teams (sailSHMEM v2.3) + 1 extra team
                os.environ['SAILSHMEM_MAX_TEAMS'] = '8'
                # Disable NVLink SHArP
                os.environ['SAILSHMEM_DISABLE_NVLS'] = '1'

                if not allow_mnnvl:
                    # Disable multi-node NVLink detection
                    os.environ['SAILSHMEM_DISABLE_MNNVL'] = '1'

                if disable_network != '0':
                    os.environ['SAILSHMEM_IB_ENABLE_IBGDA'] = '0'
                    os.environ['SAILSHMEM_REMOTE_TRANSPORT'] = 'none'
            else:
                if os.getenv('DEEPEP_NUM_QPS') == None:
                    os.environ['DEEPEP_NUM_QPS'] = f'{max(num_qps_per_rank // 4, 4)}'

            # Synchronize using the root ID
            if (low_latency_mode and self.rank == 0) or (not low_latency_mode and self.runtime.get_rdma_rank() == 0):
                root_unique_id = self.runtime.get_local_pccl_unique_id() if self.backend == 'pccl_gin' else self.runtime.get_local_nvshmem_unique_id()
            unique_ids = all_gather_object(root_unique_id)
            if self.backend == 'pccl_gin':
                # PCCL comm spans the whole world; every rank must initialize with
                # the same unique id (generated by global rank 0), unlike sailSHMEM
                # whose per-nvl-position RDMA sub-team uses get_root_rdma_rank.
                root_unique_id = unique_ids[0]
            else:
                root_unique_id = unique_ids[0 if low_latency_mode else self.runtime.get_root_rdma_rank(True)]
        else:
            # trigger environment init
            if self.backend == 'pccl_gin':
                self.runtime.get_local_pccl_unique_id()
            else:
                self.runtime.get_local_nvshmem_unique_id()

        # Make CPP runtime available
        self.runtime.sync(device_ids, ipc_handles, root_unique_id)
        assert self.runtime.is_available()
        if 'DEEPEP_TIMEOUT_SECONDS' in os.environ:
            self.runtime.set_timeout_seconds(int(os.environ['DEEPEP_TIMEOUT_SECONDS']))
        self.force_barrier = int(os.getenv('DEEPEP_DESYNC_BARRIER', '0'))

    def destroy(self):
        """
        Destroy the cpp runtime and release resources.

        """

        assert self.explicitly_destroy, '`explicitly_destroy` flag must be set'

        self.runtime.destroy()
        self.runtime = None

    @staticmethod
    def set_num_sms(new_num_sms: int) -> None:
        """
        Set the number of SMs to use in high-throughput kernels.

        Arguments:
            new_num_sms: the new number to be set.
        """

        assert new_num_sms % 2 == 0, 'The SM count must be even'
        Buffer.num_sms = new_num_sms

    @staticmethod
    def capture() -> EventOverlap:
        """
        Capture a CUDA event on the current stream, i.e. `torch.cuda.current_stream()`.

        Returns:
            event: the captured event.
        """
        return EventOverlap(EventHandle())

    @staticmethod
    def get_low_latency_rdma_size_hint(num_max_dispatch_tokens_per_rank: int, hidden: int, num_ranks: int, num_experts: int) -> int:
        """
        Get a minimum size requirement for the RDMA buffer. The size calculation will be done with BF16.

        Arguments:
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch, all the ranks must hold the same value.
            hidden: the hidden dimension of each token.
            num_ranks: the number of EP group ranks.
            num_experts: the number of all experts.

        Returns:
            size: the RDMA buffer size recommended.
        """
        return _C.get_low_latency_rdma_size_hint(num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts)

    def get_comm_stream(self) -> torch.Stream:
        """
        Get the communication stream.

        Returns:
            stream: the communication stream.
        """
        ts: torch.Stream = self.runtime.get_comm_stream()
        return torch.cuda.Stream(stream_id=ts.stream_id, device_index=ts.device_index, device_type=ts.device_type)

    def get_local_buffer_tensor(self, dtype: torch.dtype, size: Optional[torch.Size] = None,
                                offset: int = 0, use_rdma_buffer: bool = False) -> torch.Tensor:
        """
        Get the raw buffer (slice supported) as a PyTorch tensor.

        Argument:
            dtype: the data type (PyTorch `dtype`) for the tensor.
            size: the slice size (by elements) to get from the buffer.
            offset: the offset of the beginning element.
            use_rdma_buffer: whether to return the RDMA buffer.
        """
        tensor = self.runtime.get_local_buffer_tensor(dtype, offset, use_rdma_buffer)
        if use_rdma_buffer and tensor.numel() == 0 and self.num_rdma_bytes > 0:
            raise RuntimeError(
                'RDMA buffer was not allocated because this Buffer is running in multi-node '
                'Fabric intranode mode; set DEEPEP_USE_INTERNODE=1 if raw RDMA buffer access is required.'
            )
        if size is None:
            return tensor

        assert tensor.numel() >= size.numel()
        return tensor[:size.numel()].view(size)

    @staticmethod
    def _unpack_bias(bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]):
        bias_0, bias_1 = None, None
        if isinstance(bias, torch.Tensor):
            bias_0 = bias
        elif isinstance(bias, tuple):
            assert len(bias) == 2
            bias_0, bias_1 = bias
        return bias_0, bias_1

    _DISPATCH_BASE = {
        2:   (16, 256, 6, 128),
        4:   (16, 256, 6, 128),
        8:   (6, 256, 6, 128),
        16:  (16, 288, 20, 128),
        24:  (8, 288, 32, 128),
        32:  (8, 288, 32, 128),
        64:  (20, 288, 28, 128),
        128: (20, 560, 32, 128),
        144: (32, 720, 12, 128),
        160: (28, 720, 12, 128),
    }

    @staticmethod
    def get_dispatch_config(num_ranks: int) -> Config:
        """
        Get a recommended dispatch config.

        Argument:
            num_ranks: the number of ranks.

        Returns:
            config: the recommended config.
        """
        assert num_ranks in Buffer._DISPATCH_BASE, f'Unsupported number of EP ranks: {num_ranks}'
        return Config(Buffer.num_sms, *Buffer._DISPATCH_BASE[num_ranks])

    _COMBINE_BASE = {
        2:   (6, 256, 6, 128),
        4:   (6, 256, 6, 128),
        8:   (6, 256, 6, 128),
        16:  (2, 288, 28, 128),
        24:  (1, 288, 20, 128),
        32:  (1, 288, 20, 128),
        64:  (1, 288, 20, 128),
        128: (1, 560, 12, 128),
        144: (2, 720, 8, 128),
        160: (2, 720, 8, 128),
    }

    @staticmethod
    def get_combine_config(num_ranks: int) -> Config:
        """
        Get a recommended combine config.

        Argument:
            num_ranks: the number of ranks.

        Returns:
            config: the recommended config.
        """
        assert num_ranks in Buffer._COMBINE_BASE, f'Unsupported number of EP ranks: {num_ranks}'
        return Config(Buffer.num_sms, *Buffer._COMBINE_BASE[num_ranks])

    _INTRANODE_CHUNK_PROFILES = {
        '810':     {4: (60, 50, 32), 8: (64, 60, 28)},
        '810e':    {4: (62, 50, 32), 8: (26, 48, 27), 16: (52, 48, 12)},
        '890L':    {4: (64, 64, 32), 8: (12, 48, 16)},
        '890P':    {4: (64, 64, 32), 8: (64, 64, 31), 16: (46, 64, 13)},
        'default': {4: (60, 56, 32), 8: (40, 56, 26), 16: (48, 56, 12)},
    }
    _DEFAULT_PROFILE = 'default'
    _DEVICE_NAME_TO_PROFILE = {
        'PPU-ZW810E': '810e',   # must precede 'PPU-ZW810' (it is a substring)
        'PPU-ZW810':  '810',
        'ZW-M890L':   '890L',
        'ZW-M890P':   '890P',
    }

    @staticmethod
    def _detect_intranode_profile() -> str:
        """Pick an intranode chunk profile.

        Priority: `DEEPEP_PLATFORM` env (810/810e/890L/890P/default) > device-name
        mapping > `_DEFAULT_PROFILE`. Device capability alone cannot tell the
        platforms apart (e.g. 890L and 890P are both FP8-capable yet behave very
        differently), so any unmatched device falls back to `_DEFAULT_PROFILE`.
        """
        env = os.getenv('DEEPEP_PLATFORM')
        if env:
            key = env.strip()
            for prof in Buffer._INTRANODE_CHUNK_PROFILES:
                if prof.lower() == key.lower():
                    return prof
        try:
            name = torch.cuda.get_device_name()
        except Exception:
            name = ''
        for needle, prof in Buffer._DEVICE_NAME_TO_PROFILE.items():
            if needle and needle.lower() in name.lower():
                return prof
        return Buffer._DEFAULT_PROFILE

    @staticmethod
    def _round_chunk(value: float, lo: int, hi: int, step: int) -> int:
        v = int(round(value / step)) * step
        return max(lo, min(hi, v))

    @staticmethod
    def _recommend_intranode_chunk(num_ranks: int, hidden: int,
                                   dtype: str, is_combine: bool,
                                   profile: Optional[str] = None) -> int:
        profile = profile or Buffer._detect_intranode_profile()
        table = Buffer._INTRANODE_CHUNK_PROFILES.get(
            profile, Buffer._INTRANODE_CHUNK_PROFILES['default'])
        rank_bucket = 4 if num_ranks <= 4 else (8 if num_ranks <= 8 else 16)
        # Fall back to `default` for a rank bucket this profile did not measure.
        if rank_bucket not in table:
            table = Buffer._INTRANODE_CHUNK_PROFILES['default']
        disp_bf16, disp_quant, comb = table[rank_bucket]
        hidden_ref = 4096

        if is_combine:
            # Combine only shrinks with hidden at high ranks.
            hidden_exp = {4: 0.0, 8: 0.1, 16: 0.7}[rank_bucket]
            chunk = comb * (hidden_ref / max(hidden, 1)) ** hidden_exp
            return Buffer._round_chunk(chunk, 2, 32, 2)

        base_chunk = disp_bf16 if dtype == 'bf16' else disp_quant
        hidden_exp = {4: 0.10, 8: 0.70, 16: 1.10}[rank_bucket]
        # Quantized (int8/fp8) dispatch sends fewer bytes, so it is less
        # bandwidth-bound and less sensitive to hidden -> soften the penalty.
        if dtype != 'bf16':
            hidden_exp *= 0.7
        chunk = base_chunk * (hidden_ref / max(hidden, 1)) ** hidden_exp
        return Buffer._round_chunk(chunk, 4, 64, 4)

    @staticmethod
    def _recommend_intranode_recv_tokens(num_ranks: int) -> int:
        # Single-node (<= 8 ranks) retains 256 slots; multi-node Fabric intranode (16..64 ranks)
        # spreads traffic across more peer queues per channel, so 128 slots preserves headroom
        # while halving symmetric HBM footprint.
        return 256 if num_ranks <= 8 else 128

    @staticmethod
    def get_intranode_dispatch_config(num_ranks: int, hidden: int,
                                      dtype: str = 'bf16') -> Config:
        """Get a case-aware intranode dispatch config.

        Unlike `get_dispatch_config` (rank-only, used for internode), this also
        accounts for `hidden` and `dtype`, which shift the optimal NVL send-chunk
        for intranode dispatch. Token count is intentionally ignored.

        Arguments:
            num_ranks: the number of EP ranks (all intranode / NVLink-visible).
            hidden: per-token hidden dimension.
            dtype: `'bf16'` for the BF16 path, otherwise (`'int8'`/`'fp8'`/`'quant'`)
                the quantized path, which prefers a larger chunk.

        Returns:
            config: the recommended config.
        """
        chunk = Buffer._recommend_intranode_chunk(num_ranks, hidden, dtype, False)
        nvl_recv = max(Buffer._recommend_intranode_recv_tokens(num_ranks), chunk * 2)
        _, _, rdma_send, rdma_recv = Buffer._DISPATCH_BASE.get(num_ranks, (0, nvl_recv, 6, 128))
        return Config(Buffer.num_sms, chunk, nvl_recv, rdma_send, rdma_recv)

    @staticmethod
    def get_intranode_combine_config(num_ranks: int, hidden: int) -> Config:
        """Get a case-aware intranode combine config.

        Combine is always BF16 and empirically token-insensitive, so it only
        depends on `num_ranks` and `hidden` (internode still uses
        `get_combine_config`).

        Arguments:
            num_ranks: the number of EP ranks (all intranode / NVLink-visible).
            hidden: per-token hidden dimension.

        Returns:
            config: the recommended config.
        """
        chunk = Buffer._recommend_intranode_chunk(num_ranks, hidden, 'bf16', True)
        nvl_recv = max(Buffer._recommend_intranode_recv_tokens(num_ranks), 32 + chunk)
        _, _, rdma_send, rdma_recv = Buffer._COMBINE_BASE.get(num_ranks, (0, nvl_recv, 6, 128))
        return Config(Buffer.num_sms, chunk, nvl_recv, rdma_send, rdma_recv)

    def low_latency_config_check(self, num_local_experts):
        if (self.num_qps_per_rank < num_local_experts):
            print(f'low_latency_config_check failed! num_qps_per_rank {self.num_qps_per_rank}, num_local_experts {num_local_experts}')
            return False
        return True

    def internode_config_check(self, config):
        if (self.num_qps_per_rank * 2 < config.get_num_sms()):
            print(f'internode_config_check failed! num_qps_per_rank { self.num_qps_per_rank}, num_sms { config.get_num_sms()}')
            return False
        return True

    # noinspection PyTypeChecker
    def get_dispatch_layout(self, topk_idx: torch.Tensor, num_experts: int,
                            previous_event: Optional[EventOverlap] = None, async_finish: bool = False,
                            allocate_on_comm_stream: bool = False) -> \
            Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, EventOverlap]:
        """
        Calculate the layout required for later communication.

        Arguments:
            topk_idx: `[num_tokens, num_topk]`, dtype must be `torch.int64`, the expert indices selected by each token,
                `-1` means no selections.
            num_experts: the number of experts.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the communication stream.

        Returns:
            num_tokens_per_rank: `[num_ranks]` with `torch.int`, the number of tokens to be sent to each rank.
            num_tokens_per_rdma_rank: `[num_rdma_ranks]` with `torch.int`, the number of tokens to be sent to each RDMA
                rank (with the same GPU index), return `None` for intranode settings.
            num_tokens_per_expert: `[num_experts]` with `torch.int`, the number of tokens to be sent to each expert.
            is_token_in_rank: `[num_tokens, num_ranks]` with `torch.bool`, whether a token be sent to a rank.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """
        num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, event = \
            self.runtime.get_dispatch_layout(topk_idx, num_experts, getattr(previous_event, 'event', None),
                                             async_finish, allocate_on_comm_stream)
        return num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, EventOverlap(event)

    # noinspection PyTypeChecker
    def dispatch(self, x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                 handle: Optional[Tuple] = None,
                 num_tokens_per_rank: Optional[torch.Tensor] = None, num_tokens_per_rdma_rank: Optional[torch.Tensor] = None,
                 is_token_in_rank: Optional[torch.Tensor] = None, num_tokens_per_expert: Optional[torch.Tensor] = None,
                 topk_idx: Optional[torch.Tensor] = None, topk_weights: Optional[torch.Tensor] = None,
                 expert_alignment: int = 1, num_worst_tokens: int = 0,
                 config: Optional[Config] = None,
                 previous_event: Optional[EventOverlap] = None, async_finish: bool = False,
                 allocate_on_comm_stream: bool = False) -> \
            Tuple[Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor], Optional[torch.Tensor],
                  Optional[torch.Tensor], List[int], Tuple, EventOverlap]:
        """
        Dispatch tokens to different ranks, both intranode and internode settings are supported.
        Intranode kernels require all the ranks should be visible via NVLink.
        Internode kernels require the ranks in a node should be visible via NVLink, while the ranks with the same GPU
            index should be visible via RDMA.

        Arguments:
            x: `torch.Tensor` or tuple of `torch.Tensor`, for the first type, the shape must be `[num_tokens, hidden]`,
                and type must be `torch.bfloat16`; for the second type, it can be:
                - FP8: the first element shaped as `[num_tokens, hidden]` with `torch.float8_e4m3fn`, the second shaped as
                    `[num_tokens, hidden // quant_size]` with `torch.float`.
                - Int8: the first element shaped as `[num_tokens, hidden]` with `torch.int8`, the second shaped as
                    `[num_tokens, hidden // quant_size]` with `torch.float`.
                - MXFP4: the first element shaped as `[num_tokens, hidden]` with `torch.uint8` (packed mxfp4, 2 per byte),
                    the second is the scale tensor with type depending on scale major:
                    - If row major: `torch.uint8`
                    - If col major: `torch.uint16`
            handle: an optional communication handle, if set, the CPU will reuse the layout information to save some time.
            num_tokens_per_rank: `[num_ranks]` with `torch.int`, the number of tokens to be sent to each rank.
            num_tokens_per_rdma_rank: `[num_rdma_ranks]` with `torch.int`, the number of tokens to be sent to each RDMA
                rank (with the same GPU index), return `None` for intranode settings.
            is_token_in_rank: `[num_tokens, num_ranks]` with `torch.bool`, whether a token be sent to a rank.
            num_tokens_per_expert: `[num_experts]` with `torch.int`, the number of tokens to be sent to each expert.
            topk_idx: `[num_tokens, num_topk]` with `torch.int64`, the expert indices selected by each token,
                `-1` means no selections.
            topk_weights: `[num_tokens, num_topk]` with `torch.float`, the expert weights of each token to dispatch.
            expert_alignment: align the number of tokens received by each local expert to this variable.
            num_worst_tokens: the worst number of tokens to receive, if specified, there will be no CPU sync, and it
                will be CUDA-graph compatible. Please also notice that this flag is for intranode and internode.
            config: the performance tuning config.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the communication stream.

        Returns:
            recv_x: received tokens, the same type and tuple as the input `x`, but the number of tokens equals to the
                received token count.
            recv_topk_idx: received expert indices.
            recv_topk_weights: received expert weights.
            num_recv_tokens_per_expert_list: Python list shaped `[num_local_experts]`, the received token count by
                each local expert, aligned to the input `expert_alignment`. If `num_worst_tokens` is specified, the list
                will be empty.
            handle: the returned communication handle.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """
        # Default config
        if config is None:
            # Internode keeps the rank-only tuned config; intranode uses the
            # case-aware config (depends on hidden / dtype).
            if self.runtime.get_num_rdma_ranks() > 1:
                config = self.get_dispatch_config(self.group_size)
            else:
                x_tensor = x[0] if isinstance(x, tuple) else x
                config = self.get_intranode_dispatch_config(
                    self.group_size, x_tensor.size(1),
                    'quant' if isinstance(x, tuple) else 'bf16')

        # Internode
        if self.runtime.get_num_rdma_ranks() > 1:
            return self.internode_dispatch(x, handle, num_tokens_per_rank, num_tokens_per_rdma_rank, is_token_in_rank, num_tokens_per_expert,
                                           topk_idx, topk_weights, expert_alignment, num_worst_tokens, config, previous_event, async_finish, allocate_on_comm_stream)

        # Launch the kernel with cached or non-cached mode
        x, x_scales = x if isinstance(x, tuple) else (x, None)
        if handle is not None:
            assert topk_idx is None and topk_weights is None
            rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx, is_token_in_rank, send_head = handle
            num_recv_tokens = recv_src_idx.size(0)
            recv_x, recv_x_scales, _, _, _, _, _, _, _, _, event = self.runtime.intranode_dispatch(
                x, x_scales, None, None,
                None, is_token_in_rank, None, num_recv_tokens, rank_prefix_matrix, channel_prefix_matrix,
                expert_alignment, num_worst_tokens, config,
                getattr(previous_event, 'event', None), async_finish, allocate_on_comm_stream)
            return (recv_x, recv_x_scales) if x_scales is not None else recv_x, None, None, None, None, EventOverlap(event)
        else:
            assert num_tokens_per_rank is not None and is_token_in_rank is not None and num_tokens_per_expert is not None
            recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx, send_head, event = \
                self.runtime.intranode_dispatch(x, x_scales, topk_idx, topk_weights,
                                                num_tokens_per_rank, is_token_in_rank, num_tokens_per_expert, 0, None, None,
                                                expert_alignment, num_worst_tokens, config,
                                                getattr(previous_event, 'event', None), async_finish, allocate_on_comm_stream)
            handle = (rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx, is_token_in_rank, send_head)
            return (recv_x, recv_x_scales) if x_scales is not None else recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, EventOverlap(event)

    # noinspection PyTypeChecker
    def combine(self, x: torch.Tensor, handle: Tuple,
                topk_weights: Optional[torch.Tensor] = None,
                bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = None,
                config: Optional[Config] = None,
                previous_event: Optional[EventOverlap] = None, async_finish: bool = False,
                allocate_on_comm_stream: bool = False) -> \
            Tuple[torch.Tensor, Optional[torch.Tensor], EventOverlap]:
        """
        Combine (reduce) tokens (addition **without** weights) from different ranks, both intranode and internode
            settings are supported.
        Intranode kernels require all the ranks should be visible via NVLink.
        Internode kernels require the ranks in a node should be visible via NVLink, while the ranks with the same GPU
            index should be visible via RDMA.

        Arguments:
            x: `[num_tokens, hidden]` with `torch.bfloat16`, the tokens to send for reducing to its original ranks.
            handle: a must-set communication handle, you can obtain this from the dispatch function.
            topk_weights: `[num_tokens, num_topk]` with `torch.float`, the tokens' top-k weights for reducing to its original ranks.
            config: the performance tuning config.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the communication stream.

        Returns:
            recv_x: the reduced token from its dispatched ranks.
            recv_topk_weights: the reduced top-k weights from its dispatch ranks.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """
        # Default config
        if config is None:
            # Internode keeps the rank-only tuned config; intranode uses the
            # case-aware config (depends on hidden).
            if self.runtime.get_num_rdma_ranks() > 1:
                config = self.get_combine_config(self.group_size)
            else:
                config = self.get_intranode_combine_config(self.group_size, x.size(1))

        # Internode
        if self.runtime.get_num_rdma_ranks() > 1:
            return self.internode_combine(x, handle, topk_weights, bias, config, previous_event, async_finish, allocate_on_comm_stream)

        # NOTES: the second `_` is for the sending side, so we should use the third one
        rank_prefix_matrix, _, channel_prefix_matrix, src_idx, is_recv_token_in_rank, send_head = handle
        bias_0, bias_1 = Buffer._unpack_bias(bias)

        # Launch the kernel
        recv_x, recv_topk_weights, event = self.runtime.intranode_combine(
            x, topk_weights, bias_0, bias_1,
            src_idx, rank_prefix_matrix, channel_prefix_matrix, send_head, config,
            getattr(previous_event, 'event', None), async_finish, allocate_on_comm_stream)
        return recv_x, recv_topk_weights, EventOverlap(event)

    # noinspection PyTypeChecker
    def internode_dispatch(self, x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                           handle: Optional[Tuple] = None,
                           num_tokens_per_rank: Optional[torch.Tensor] = None, num_tokens_per_rdma_rank: Optional[torch.Tensor] = None,
                           is_token_in_rank: Optional[torch.Tensor] = None, num_tokens_per_expert: Optional[torch.Tensor] = None,
                           topk_idx: Optional[torch.Tensor] = None, topk_weights: Optional[torch.Tensor] = None, expert_alignment: int = 1,
                           num_worst_tokens: int = 0, config: Optional[Config] = None,
                           previous_event: Optional[EventOverlap] = None, async_finish: bool = False,
                           allocate_on_comm_stream: bool = False) -> \
            Tuple[Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor], Optional[torch.Tensor],
            Optional[torch.Tensor], List[int], Tuple, EventOverlap]:
        """
        Internode dispatch implementation, for more details, please refer to the `dispatch` docs.
        Normally, you should not directly call this function.
        """
        assert config is not None
        assert self.internode_config_check(config) is True

        # Launch the kernel with cached or non-cached mode
        x, x_scales = x if isinstance(x, tuple) else (x, None)
        if handle is not None:
            assert topk_idx is None and topk_weights is None
            is_token_in_rank, \
                rdma_channel_prefix_matrix, gbl_channel_prefix_matrix, \
                recv_rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum, recv_gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum, \
                recv_src_meta, send_rdma_head, send_nvl_head = handle
            num_recv_tokens = recv_src_meta.size(0)
            num_rdma_recv_tokens = send_nvl_head.size(0)
            recv_x, recv_x_scales, _, _, _, _, _, _, _, _, _, _, _, _, event = self.runtime.internode_dispatch(
                x, x_scales, topk_idx, topk_weights,
                None, None, is_token_in_rank, None,
                num_recv_tokens, num_rdma_recv_tokens,
                rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum, gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum,
                expert_alignment, num_worst_tokens, config, getattr(previous_event, 'event', None), async_finish, allocate_on_comm_stream)
            return (recv_x, recv_x_scales) if x_scales is not None else recv_x, None, None, None, None, EventOverlap(event)
        else:
            assert num_tokens_per_rank is not None and is_token_in_rank is not None and num_tokens_per_expert is not None
            recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, \
                rdma_channel_prefix_matrix, gbl_channel_prefix_matrix, \
                recv_rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum, \
                recv_gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum, \
                recv_src_meta, send_rdma_head, send_nvl_head, event = self.runtime.internode_dispatch(
                x, x_scales, topk_idx, topk_weights,
                num_tokens_per_rank, num_tokens_per_rdma_rank, is_token_in_rank, num_tokens_per_expert,
                0, 0, None, None, None, None,
                expert_alignment, num_worst_tokens, config, getattr(previous_event, 'event', None), async_finish, allocate_on_comm_stream)
            handle = (is_token_in_rank,
                      rdma_channel_prefix_matrix, gbl_channel_prefix_matrix,
                      recv_rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum, recv_gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum,
                      recv_src_meta, send_rdma_head, send_nvl_head)
            return (recv_x, recv_x_scales) if x_scales is not None else recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, EventOverlap(event)

    # noinspection PyTypeChecker
    def internode_combine(self, x: torch.Tensor, handle: Union[tuple, list],
                          topk_weights: Optional[torch.Tensor] = None,
                          bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = None,
                          config: Optional[Config] = None,
                          previous_event: Optional[EventOverlap] = None, async_finish: bool = False,
                          allocate_on_comm_stream: bool = False) -> \
            Tuple[torch.Tensor, Optional[torch.Tensor], EventOverlap]:
        """
        Internode combine implementation, for more details, please refer to the `combine` docs.
        Normally, you should not directly call this function.
        """
        assert config is not None
        assert self.internode_config_check(config) is True

        # Unpack handle and bias
        is_combined_token_in_rank, \
            _, _, \
            rdma_channel_prefix_matrix, rdma_rank_prefix_sum, gbl_channel_prefix_matrix, gbl_rank_prefix_sum, \
            src_meta, send_rdma_head, send_nvl_head = handle
        bias_0, bias_1 = Buffer._unpack_bias(bias)

        # Launch the kernel
        combined_x, combined_topk_weights, event = self.runtime.internode_combine(
            x, topk_weights, bias_0, bias_1,
            src_meta, is_combined_token_in_rank,
            rdma_channel_prefix_matrix, rdma_rank_prefix_sum, gbl_channel_prefix_matrix, gbl_rank_prefix_sum,
            send_rdma_head, send_nvl_head, config, getattr(previous_event, 'event', None),
            async_finish, allocate_on_comm_stream)
        return combined_x, combined_topk_weights, EventOverlap(event)

    def clean_low_latency_buffer(self, num_max_dispatch_tokens_per_rank: int, hidden: int, num_experts: int) -> None:
        """
        As low-latency kernels require part of the buffer to be zero-initialized, so it is vital to clean the buffer
            if the buffer is dirty at some time.
        For example, after running the normal dispatch/combine, you must run this function before executing any
            low-latency kernel.

        Arguments:
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch, all the ranks must hold the same value.
            hidden: the hidden dimension of each token.
            num_experts: the number of all experts.
        """
        self.runtime.clean_low_latency_buffer(num_max_dispatch_tokens_per_rank, hidden, num_experts)

    # noinspection PyTypeChecker
    def low_latency_dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor,
                             num_max_dispatch_tokens_per_rank: int, num_experts: int,
                             cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                             dispatch_wait_recv_cost_stats: Optional[torch.Tensor] = None,
                             use_fp8: bool = False, round_scale: bool = False, use_ue8m0: bool = False,
                             use_mxfp4: bool = False, mxfp4_scale_row_major: bool = True,
                             async_finish: bool = False, return_recv_hook: bool = False,
                             use_int8: bool = False, quant_size: int = 128) -> \
            Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, Tuple, EventOverlap, Callable]:
        """
        A low-latency implementation for dispatching with IBGDA.
        This kernel requires all the ranks (no matter intranode or internode) should be visible via RDMA
            (specifically, IBGDA must be enabled).
        Warning: as there are only two buffers, and the returned tensors reuse the buffer, you cannot hold more than 2
            low-latency kernels' result tensors at a single moment.

        Arguments:
            x: `torch.Tensor` with `torch.bfloat16`, shaped as `[num_tokens, hidden]`, only several hidden shapes are
                supported. The number of tokens to be dispatched must be less than `num_max_dispatch_tokens_per_rank`.
            topk_idx: `torch.Tensor` with `torch.int64`, shaped as `[num_tokens, num_topk]`, only several top-k shapes
                are supported. `-1` indices (not selecting any expert) are supported.
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch, all the ranks must hold the same value.
            num_experts: the number of all experts.
            cumulative_local_expert_recv_stats: a cumulative expert count tensor for statistics, which should have shape
                `[num_local_experts]` and be typed as `torch.int`. This is useful for online service EP load balance
                monitoring.
            dispatch_wait_recv_cost_stats: a cumulative time spent waiting to receive each token tensor for statistics,
                which should have shape `[num_ranks, num_ranks]` and be typed as `torch.int64`.
                This is useful for detecting and pre-cisely localizing slow anomalies.
            use_fp8: whether to enable FP8 casting, with this, the received data will be a tuple of FP8 tensor and scaling factors.
            round_scale: whether round the scaling factors into power of 2.
            use_ue8m0: whether use UE8M0 as scaling factor format (available only with `round_scale=True`).
            use_int8: whether to enable Int8 casting, with this, the received data will be a tuple of Int8 tensor and scaling factors.
            use_mxfp4: whether to enable MXFP4 casting, with this, the received data will be a tuple of MXFP4 tensor and UE8M0 scaling factors.
            mxfp4_scale_row_major: (only effective when use_mxfp4=True): when True, the scale is stored in row-major layout with shape
                [num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank, hidden // 32 // 4] and int dtype; when False, it uses column-major layout with shape
                [num_local_experts, hidden // 32 // 2, num_ranks * num_max_dispatch_tokens_per_rank] and uint16 dtype.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            return_recv_hook: return a receiving hook if set. If set, the kernel will just do the RDMA request issues,
                but **without actually receiving the data**. You must call the received hook to make sure the data's arrival.
                If you not set this flag, the kernel will ensure the data's arrival.
            quant_size: for fp8 and int8, currently we only support 128 for group-wise and hidden_size for channel-wise quant,
                for mxfp4, we only support 32 for group-wise quant.

        Returns:
            recv_x: a tensor or tuple with received tokens for each expert.
                With `use_fp8=True`: the first element is a `torch.Tensor` shaped as
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.float8_e4m3fn`.
                With `use_int8=True`: the first element is a `torch.Tensor` shaped as
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.int8`.
                With `use_mxfp4=True`: the first element is a `torch.Tensor` shaped as
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.uint8`, pack two mxfp4 into one byte.
                The second tensor is the corresponding scales for the first element with shape
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden // quant_size]` with `torch.float`.
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden // 128]` with `torch.float`,
                if `use_ue8m0=False`. With `use_ue8m0=True`, the second one is packed and shaped as
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden // 512]` with type `torch.int`.
                if `use_mxfp4=False`. With `use_mxfp4=True`,  the scale shape depends on `mxfp4_scale_row_major`:
                - if `mxfp4_scale_row_major=True`: shaped as `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden // 32 // 4]` with type `torch.int`.
                - if `mxfp4_scale_row_major=False`: shaped as `[num_local_experts, hidden // 32 // 2, num_ranks * num_max_dispatch_tokens_per_rank]` with type `torch.uint16`.
                Notice that, the last-two-dimension of the scaling tensors are in column-major for TMA compatibility.
                With `use_fp8=False or use_int8=False`, the result would be a tensor shaped as
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.bfloat16`.
                Moreover, not all tokens are valid, only some of the `num_max_dispatch_tokens_per_rank * num_ranks` are,
                as we do not synchronize CPU received count with GPU (also not incompatible with CUDA graph if synced).
            recv_count: a tensor shaped `[num_local_experts]` with type `torch.int`, indicating how many tokens each
                expert receives. As mentioned before, not all tokens are valid in `recv_x`.
            handle: the communication handle to be used in the `low_latency_combine` function.
            event: the event after executing the kernel (valid only if `async_finish` is set).
            hook: the receiving hook function (valid only if `return_recv_hook` is set).
        """
        assert self.low_latency_config_check(num_experts // self.group_size) is True
        assert x.size(1) == quant_size or quant_size == 128 or quant_size == 32, "Invalid quant size"
        if use_ue8m0 and use_int8:
            raise AssertionError('INT8 quant is incompatible with use_ue8m0')
        if use_mxfp4:
           assert quant_size == 32
           # MXFP4 inherently uses UE8M0 scaling factors (power-of-2 rounded)
           use_ue8m0 = True
           round_scale = True
        if x.size(1) == quant_size and use_fp8:
            assert not use_ue8m0, 'FP8 channel-wise quant (quant_size == hidden) is incompatible with use_ue8m0'
        if self.force_barrier:
            with torch.cuda.stream(self.get_comm_stream()):
                self.barrier()
        packed_recv_x, packed_recv_x_scales, packed_recv_count, packed_recv_src_info, packed_recv_layout_range, event, hook = \
            self.runtime.low_latency_dispatch(x, topk_idx,
                                              cumulative_local_expert_recv_stats,
                                              dispatch_wait_recv_cost_stats,
                                              num_max_dispatch_tokens_per_rank, num_experts,
                                              use_fp8, round_scale, use_ue8m0, use_mxfp4,
                                              async_finish, return_recv_hook, use_int8, quant_size, mxfp4_scale_row_major)
        handle = (packed_recv_src_info, packed_recv_layout_range, num_max_dispatch_tokens_per_rank, x.size(1), num_experts)
        tensors_to_record = (x, topk_idx,
                             packed_recv_x, packed_recv_x_scales, packed_recv_count,
                             packed_recv_src_info, packed_recv_layout_range,
                             cumulative_local_expert_recv_stats)
        return (packed_recv_x, packed_recv_x_scales) if use_fp8 or use_int8 or use_mxfp4 else packed_recv_x, packed_recv_count, handle, \
            EventOverlap(event, tensors_to_record if async_finish else None), hook

    # noinspection PyTypeChecker
    def low_latency_combine(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor,
                            handle: tuple, overlap: bool = False, packed_recv_count: torch.Tensor = None,
                            comp_signal: torch.Tensor = None, block_m: int = 64, threshold: int = 0,
                            num_sms: int = 3, zero_copy: bool = False, async_finish: bool = False,
                            return_recv_hook: bool = False, out: Optional[torch.Tensor] = None,
                            combine_wait_recv_cost_stats: Optional[torch.Tensor] = None,
                            use_fp8: bool = False, round_scale: bool = False,
                            use_int8: bool = False, quant_size: int = 128) -> \
            Tuple[torch.Tensor, EventOverlap, Callable]:
        """
        A low-latency implementation for combining tokens (reduce **with weights**) with IBGDA.
        This kernel requires all the ranks (no matter intranode or internode) should be visible via RDMA
            (specifically, IBGDA must be enabled).
        Warning: as there are only two buffers, and the returned tensors reuse the buffer, you cannot hold more than 2
            low-latency kernels' result tensors at a single moment.

        Arguments:
            x: `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.bfloat16`,
                the local calculated tokens to be sent to this original rank and reduced.
            topk_idx: `[num_combined_tokens, num_topk]` with `torch.int64`, the expert indices selected by the dispatched
                tokens. `-1` indices (not selecting any expert) are supported. Note that, `num_combined_tokens` equals
                to the number of dispatched tokens.
            topk_weights: `[num_combined_tokens, num_topk]` with `torch.float`, the expert weights selected by the dispatched
                tokens. The received tokens will be reduced with the weights in this tensor.
            handle: the communication handle given by the `dispatch` function.
            overlap: whether to overlap the down gemm with the combine send phase.
            packed_recv_count: a tensor shaped `[num_local_experts]` with type `torch.int`, indicating how many tokens
                each expert receive.
            comp_signal: `[num_local_experts * ceil_div(num_ranks * num_max_dispatch_tokens_per_rank, block_m)]` with
                `torch.int32`, each element indicates the processing progress of `block_m` tokens in DeepGEMM.
                Note that, the fixed-length tensor is used to support cuda graph, only the first
                `ceil_div(num_tokens * num_ranks, block_m)` elements of each local_expert are valid.
            block_m: set by DeepGEMM.
            threshold: set by DeepGEMM. When a valid element in comp_signal reaches this threshold, it means that all
                the tokens corresponding to this element have been computed by DeepGEMM and can be sent.
            num_sms: the number of sms used by low_latency_combine send, only needs to be set when overlap is `True`.
            zero_copy: whether the tensor is already copied into the RDMA buffer, should be cooperative
                with `get_next_low_latency_combine_buffer`.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            return_recv_hook: return a receiving hook if set. If set, the kernel will just do the RDMA request issues,
                but **without actually receiving the data**. You must call the received hook to make sure the data's arrival.
                If you do not set this flag, the kernel will ensure the data's arrival.
            out: the in-place output tensor, if set, the kernel will write the result to this tensor and return it directly.
            combine_wait_recv_cost_stats: a cumulative time spent waiting to receive each token tensor for statistics,
                which should have shape `[num_ranks, num_ranks]` and be typed as `torch.int64`.
                This is useful for detecting and pre-cisely localizing slow anomalies.
            use_fp8: whether to enable FP8 casting, with this, the transmitted data will be a tuple of FP8 tensor and scaling factors.
            round_scale: whether round the scaling factors into power of 2.
            use_int8: whether to enable Int8 casting, with this, the transmitted data will be a tuple of Int8 tensor and scaling factors.
            quant_size: the fp8 or int8 quant group size, currently we only support 128/512 for group-wise and hidden_size for channel-wise quant.


        Returns:
            combined_x: the reduced token tensor, with shape `[num_combined_tokens, num_topk]` and type `torch.bfloat16`.
            event: the event after executing the kernel (valid only if `async_finish` is set).
            hook: the receiving hook function (valid only if `return_recv_hook` is set).
        """
        src_info, layout_range, num_max_dispatch_tokens_per_rank, hidden, num_experts = handle
        assert self.low_latency_config_check(num_experts // self.group_size) is True
        if self.force_barrier:
            with torch.cuda.stream(self.get_comm_stream()):
                self.barrier()
        combined_x, event, hook = self.runtime.low_latency_combine(x, topk_idx, topk_weights, src_info, layout_range,
                                                                   overlap, packed_recv_count, comp_signal, block_m,
                                                                   threshold, num_sms,
                                                                   combine_wait_recv_cost_stats,
                                                                   num_max_dispatch_tokens_per_rank, num_experts,
                                                                   zero_copy, async_finish, return_recv_hook,
                                                                   use_fp8, round_scale, use_int8, quant_size, out)
        tensors_to_record = (x, topk_idx, topk_weights, src_info, layout_range, combined_x)
        return combined_x, EventOverlap(event, tensors_to_record if async_finish else None), hook

    def wait(self, period_us: int = 500):
        """
        Dispatch a kernel wait function

        Arguments:
            period_us: the wait time in us.

        """
        self.runtime.wait(period_us)

    def barrier(self):
        """
        Issue barrier with SAILSHMEM APIs
        """
        self.runtime.barrier()

    def get_next_low_latency_combine_buffer(self, handle: object, dtype: torch.dtype = torch.bfloat16, quant_size: int = 128):
        """
        Get the raw registered RDMA buffer tensor for next low-latency combine, so that the next combine kernel can skip the copying.

        Arguments:
            handle: the communication handle given by the `dispatch` function.

        Returns:
            buffer: the raw RDMA low-latency buffer as a BF16 PyTorch tensor with shape
                `[num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank, hidden]`, you should fill this buffer
                by yourself.
        """
        src_info, layout_range, num_max_dispatch_tokens_per_rank, hidden, num_experts = handle
        return self.runtime.get_next_low_latency_combine_buffer(num_max_dispatch_tokens_per_rank, hidden, num_experts, dtype, quant_size)

    def set_timeout_seconds(self, timeout_secs: int = 100):
        """
        Set time out seconds.

        Arguments:
            timeout_secs: the time out seconds used in dispatch and combine. If timeout_secs = -1, dispatch and combine will never time out.
        """
        if 'DEEPEP_TIMEOUT_SECONDS' not in os.environ:
            self.runtime.set_timeout_seconds(timeout_secs)

    def set_profiler(self, enable: bool = False):
        """
        On/Off clock based profiler.
        Currently only for low latency

        Arguments:
            enable: configure enable or disable
        """
        self.runtime.set_profiler(enable)

    def dump_profiler(self):
        """
        For graph mode, we can't dump data from memory by hggcMemcpy()
        so we need extra API to trigger dump outside graph range
        """
        self.runtime.dump_profiler()
