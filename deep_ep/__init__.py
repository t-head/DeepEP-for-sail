import filecmp
import glob
import torch
import os

from .utils.find_pkgs import find_sdk_home, find_hgobjdump, find_pccl_root

# Set some default environment provided at setup
try:
    # noinspection PyUnresolvedReferences
    from .envs import persistent_envs
    for key, value in persistent_envs.items():
        if key not in os.environ:
            os.environ[key] = value
except ImportError:
    pass

def check_pccl_so():
    """
    Verify that the PCCL library loaded at runtime matches the linked version.
    Aborts if duplicate PCCL libraries are found or if versions mismatch.
    """
    if int(os.environ.get('EP_SUPPRESS_PCCL_CHECK', 1)):
        return

    # PyTorch may load another PCCL library, which is different to the linked one
    with open('/proc/self/maps', 'r') as f:
        loaded_pccl_so = None
        for so in [line.strip().split(' ')[-1] for line in f if 'pccl' in line]:
            loaded_pccl_so = so if loaded_pccl_so is None else loaded_pccl_so
            assert so == loaded_pccl_so, f'Duplicate PCCL runtime found in the current system: {so} and {loaded_pccl_so}'
    linked_pccl_so_candidates = sorted(glob.glob(f'{find_pccl_root()}/lib/libpccl.so*'))
    assert linked_pccl_so_candidates, f'No libpccl.so found in {find_pccl_root()}/lib/'
    linked_pccl_so = linked_pccl_so_candidates[0]

    # So checking binary-level equalness is necessary
    # noinspection PyTypeChecker
    assert filecmp.cmp(loaded_pccl_so, linked_pccl_so, shallow=False), \
        (f'Invalid PCCL versions: {loaded_pccl_so} (loaded) v.s. {linked_pccl_so} (expected), '
         f'please contact Chenggang or Shangyan to upgrade PyTorch PCCL version')


def init_jit():
    """
    Initialize the JIT compilation runtime. Sets up PPU and PCCL root paths for the JIT compiler.
    """
    # Auto-detect vendored sailSHMEM if SAILSHMEM_DIR is not set by user
    if 'SAILSHMEM_DIR' not in os.environ:
        _vendored_sailshmem = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vendored', 'sailshmem')
        if os.path.isdir(_vendored_sailshmem) and os.path.isdir(os.path.join(_vendored_sailshmem, 'include')):
            os.environ['SAILSHMEM_DIR'] = _vendored_sailshmem

    # noinspection PyUnresolvedReferences
    import deep_ep._C as _C
    library_root_path = os.environ.get('EP_LIBRARY_ROOT_DIR') or os.path.dirname(os.path.abspath(__file__))
    _C.init_jit(library_root_path,  # Library root directory path
                find_sdk_home(),  # SDK home
                find_pccl_root(optional=True) or "",  # PCCL root (optional for legacy)
                find_hgobjdump())

# Run initialization
# Elastic (v2) and the PCCL runtime it depends on are compiled in only when
# `setup.py` found a usable PCCL/GIN environment, so a sailSHMEM-only wheel has no
# PCCL to validate here.
if find_pccl_root(optional=True):
    check_pccl_so()
init_jit()


# Import APIs after initialization
from .buffers.legacy import Buffer
# noinspection PyUnresolvedReferences
from .utils.event import EventOverlap, EventHandle

# noinspection PyUnresolvedReferences
from deep_ep._C import Config

# A legacy-only wheel skips the modules that depend on PCCL.
import deep_ep._C as _C
if _C.has_v25:
    from . import comm
    from .comm import destroy_all_managed_nccl_comm, get_physical_domain_size, get_logical_domain_size
    from .buffers.allocator import BufferAllocator
    from .buffers.base import BufferBase
    from .buffers.ep import EPBuffer, EPHandle
    from .buffers.engram import EngramBuffer
    from .buffers.bucket import BucketBuffer, BucketSession
    from .buffers.pp import PPBuffer
    from deep_ep._C import (
        get_num_allocation_alignment, get_num_rdma_alignment, get_num_tma_alignment, topk_idx_t,
    )

__version__ = '2.3.0'
