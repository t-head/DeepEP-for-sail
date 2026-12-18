# MNNVL fabric detection used by the legacy buffer, independent of the PCCL communicator.
import ctypes
import platform
import threading
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.distributed as dist
try:
    import pynvml
    _PYNVML_AVAILABLE = True
except ImportError:
    _PYNVML_AVAILABLE = False

# ---------------------------------------------------------------------------
# NVML GPU Fabric (MNNVL) query.
#
# We avoid pynvml's high-level wrappers because some versions return a struct
# with an incorrect `state` field width (uint vs uchar) which corrupts memory,
# and newer drivers require the V2 API with a `version` field. We define both
# structs and call NVML through ctypes with explicit argtypes/restype to avoid
# pointer truncation on 64-bit platforms.
# ---------------------------------------------------------------------------

_NVML_GPU_FABRIC_UUID_LEN = 16
_NVML_SUCCESS = 0
_NVML_ERROR_NOT_SUPPORTED = 3
_NVML_ERROR_FUNCTION_NOT_FOUND = 13


class _NvmlGpuFabricInfoV1(ctypes.Structure):
    _fields_ = [
        ("clusterUuid", ctypes.c_char * _NVML_GPU_FABRIC_UUID_LEN),
        ("status", ctypes.c_uint),
        ("cliqueId", ctypes.c_uint),
        ("state", ctypes.c_ubyte),
    ]


class _NvmlGpuFabricInfoV2(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("clusterUuid", ctypes.c_char * _NVML_GPU_FABRIC_UUID_LEN),
        ("status", ctypes.c_uint),
        ("cliqueId", ctypes.c_uint),
        ("state", ctypes.c_ubyte),
        ("healthMask", ctypes.c_uint),
    ]


_nvml_init_lock = threading.Lock()
_nvml_initialized = False
_nvml_lib = None


def _nvml_load():
    """Locate libnvidia-ml. Prefer pynvml's already-loaded handle to avoid dlopen twice."""
    global _nvml_lib
    if _nvml_lib is not None:
        return _nvml_lib
    if _PYNVML_AVAILABLE:
        for attr in ("_nvmlLib", "nvmlLib", "_nvml_lib"):
            lib = getattr(pynvml, attr, None)
            if lib is not None:
                _nvml_lib = lib
                return lib
    if platform.system() == "Linux":
        _nvml_lib = ctypes.CDLL("libnvidia-ml.so.1")
    else:
        raise RuntimeError(f"Unsupported platform for NVML: {platform.system()}")
    return _nvml_lib


def _nvml_ensure_init():
    """Init NVML at most once per process. We never call nvmlShutdown — process exit cleans up."""
    global _nvml_initialized
    if _nvml_initialized:
        return
    with _nvml_init_lock:
        if _nvml_initialized:
            return
        if not _PYNVML_AVAILABLE:
            raise RuntimeError("pynvml is not installed. Please install it via: pip install nvidia-ml-py")
        pynvml.nvmlInit()
        _nvml_initialized = True


def _handle_to_void_p(handle):
    if isinstance(handle, ctypes.c_void_p):
        return handle
    if isinstance(handle, int):
        return ctypes.c_void_p(handle)
    if hasattr(handle, "value") and isinstance(handle.value, int):
        return ctypes.c_void_p(handle.value)
    try:
        return ctypes.c_void_p(ctypes.addressof(handle.contents))
    except Exception:
        return ctypes.cast(handle, ctypes.c_void_p)


def _query_fabric_raw(handle, version: int):
    """Call nvmlDeviceGetGpuFabricInfo[V] with explicit argtypes. Returns dict or raises NVMLError."""
    lib = _nvml_load()
    raw_handle = _handle_to_void_p(handle)

    if version == 2:
        if not hasattr(lib, "nvmlDeviceGetGpuFabricInfoV"):
            raise pynvml.NVMLError(_NVML_ERROR_FUNCTION_NOT_FOUND)
        fn = lib.nvmlDeviceGetGpuFabricInfoV
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlGpuFabricInfoV2)]
        info = _NvmlGpuFabricInfoV2()
        info.version = ctypes.sizeof(_NvmlGpuFabricInfoV2) | (2 << 24)
        ret = fn(raw_handle, ctypes.byref(info))
    else:
        if not hasattr(lib, "nvmlDeviceGetGpuFabricInfo"):
            raise pynvml.NVMLError(_NVML_ERROR_FUNCTION_NOT_FOUND)
        fn = lib.nvmlDeviceGetGpuFabricInfo
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlGpuFabricInfoV1)]
        info = _NvmlGpuFabricInfoV1()
        ret = fn(raw_handle, ctypes.byref(info))

    if ret != _NVML_SUCCESS:
        raise pynvml.NVMLError(ret)
    return {
        "cluster_uuid": bytes(info.clusterUuid).hex(),
        "clique_id": int(info.cliqueId),
        "state": int(info.state),
    }


def get_gpu_fabric_info(device_index: int) -> Optional[Dict[str, Any]]:
    """
    Query the GPU fabric info (clusterUuid, cliqueId, state) for a given GPU device.

    Tries V2 NVML API first (required by newer drivers), falls back to V1.
    Returns None when the GPU does not support fabric (e.g. no NVLink switch).
    Raises only when NVML itself is unavailable.

    Arguments:
        device_index: the GPU device index (CUDA_VISIBLE_DEVICES ordering).

    Returns:
        A dict {'cluster_uuid': hex str, 'clique_id': int, 'state': int} or None.
    """
    if not _PYNVML_AVAILABLE:
        print("WARN: pynvml is not installed. Please install it via: pip install nvidia-ml-py", flush=True)
        return None

    _nvml_ensure_init()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)

    last_err = None
    for ver in (2, 1):
        try:
            return _query_fabric_raw(handle, version=ver)
        except pynvml.NVMLError as e:
            last_err = e
            code = getattr(e, "value", None)
            # FUNCTION_NOT_FOUND → driver too old for this version, try lower.
            # NOT_SUPPORTED → GPU lacks fabric, no point retrying.
            if code == _NVML_ERROR_NOT_SUPPORTED:
                return None
            if code == _NVML_ERROR_FUNCTION_NOT_FOUND:
                continue
            # Other errors: try the other version once, otherwise give up silently.
            continue
    return None


# nvmlGpuFabricState_t: 3 = NVML_GPU_FABRIC_STATE_COMPLETED
_NVML_GPU_FABRIC_STATE_COMPLETED = 3


def is_group_in_same_mnnvl_domain(
    group: Optional["torch.distributed.ProcessGroup"] = None,
    comm=None,
    device_indices: Optional[List[int]] = None,
    return_details: bool = False,
) -> Any:
    """
    Determine whether all GPUs participating in the communication group belong to
    the same MNNVL (Multi-Node NVLink) domain.

    Criteria (must all hold):
      - Every rank's GPU supports fabric info (NVML returned a valid struct).
      - Every rank's fabric state == COMPLETED (3).
      - Every rank shares the same (clusterUuid, cliqueId) pair.

    Usage modes:
      1. torch.distributed group: pass `group`. Each rank queries its current CUDA device.
      2. mpi4py communicator: pass `comm`.
      3. Local-only (single-process): pass `device_indices`.

    Arguments:
        group: a torch.distributed.ProcessGroup (overrides comm if both given).
        comm: an mpi4py.MPI.Comm.
        device_indices: list of local GPU indices to check (local-only mode).
        return_details: if True, also return a dict with diagnostic info.

    Returns:
        bool, or (bool, details_dict) when return_details=True.

    Example:
        ```python
        import torch.distributed as dist
        from deep_ep.utils import is_group_in_same_mnnvl_domain

        dist.init_process_group(backend="pccl")
        group = dist.new_group(list(range(dist.get_world_size())))
        ok, details = is_group_in_same_mnnvl_domain(group=group, return_details=True)
        if dist.get_rank() == 0:
            print(ok, details)
        ```
    """
    if device_indices is not None:
        infos = [get_gpu_fabric_info(idx) for idx in device_indices]
    else:
        local_info = get_gpu_fabric_info(torch.cuda.current_device())
        if group is not None:
            infos = [None] * group.size()
            dist.all_gather_object(infos, local_info, group)
        elif comm is not None:
            infos = list(comm.allgather(local_info))
        else:
            raise ValueError("Must provide one of: group, comm, or device_indices")

    ok, details = _check_same_domain(infos)
    if return_details:
        return ok, details
    return ok


def _check_same_domain(fabric_infos: List[Optional[Dict[str, Any]]]) -> Tuple[bool, Dict[str, Any]]:
    details: Dict[str, Any] = {
        "world_size": len(fabric_infos),
        "unsupported_ranks": [],
        "incomplete_ranks": [],
        "domains": {},
    }
    if not fabric_infos:
        details["reason"] = "empty group"
        return False, details

    for r, info in enumerate(fabric_infos):
        if info is None:
            details["unsupported_ranks"].append(r)
            continue
        if info["state"] != _NVML_GPU_FABRIC_STATE_COMPLETED:
            details["incomplete_ranks"].append((r, info["state"]))
            continue
        key = (info["cluster_uuid"], info["clique_id"])
        details["domains"].setdefault(key, []).append(r)

    if details["unsupported_ranks"]:
        details["reason"] = f"{len(details['unsupported_ranks'])} rank(s) lack fabric support"
        return False, details
    if details["incomplete_ranks"]:
        details["reason"] = f"{len(details['incomplete_ranks'])} rank(s) fabric state != Completed"
        return False, details
    if len(details["domains"]) != 1:
        details["reason"] = f"ranks span {len(details['domains'])} MNNVL domains"
        return False, details

    (uuid, clique), _ = next(iter(details["domains"].items()))
    details["reason"] = "all ranks share one MNNVL domain"
    details["cluster_uuid"] = uuid
    details["clique_id"] = clique
    return True, details
