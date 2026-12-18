import functools
import os
import shutil
import sys
from importlib.metadata import distributions
from typing import Optional


def _find_sdk_tool(name, env_names, default_home):
    candidates = [os.path.join(os.environ[env], 'bin', name)
                  for env in env_names if os.environ.get(env)]
    candidates.extend([shutil.which(name), os.path.join(default_home, 'bin', name)])
    for path in candidates:
        if path and os.path.isfile(path):
            return os.path.abspath(path)
    raise RuntimeError(f'Cannot find {name}; set {" or ".join(env_names)} or add it to PATH')


def _find_sdk_home(compiler, env_names, default_home):
    candidates = [os.environ[env] for env in env_names if os.environ.get(env)]
    compiler_path = shutil.which(compiler)
    if compiler_path:
        candidates.append(os.path.dirname(os.path.dirname(os.path.realpath(compiler_path))))
    candidates.append(default_home)
    for path in candidates:
        if os.path.isdir(os.path.join(path, 'include')):
            return os.path.abspath(path)
    raise RuntimeError(f'Cannot find SDK for {compiler}; set {" or ".join(env_names)} or add it to PATH')


@functools.lru_cache()
def find_sdk_home():
    return _find_sdk_home('hgcc', ('PPU_SDK', 'PPU_PATH'), '/usr/local/PPU_SDK')


@functools.lru_cache()
def find_hgobjdump():
    return _find_sdk_tool('hgobjdump', ('PPU_SDK', 'PPU_PATH'), '/usr/local/PPU_SDK')


def find_pkg_root(name: str, lib_name: Optional[str] = None, optional: bool = False):
    """
    Find the root directory of an installed NVIDIA package by inspecting Python package metadata.
    Checks environment variables `EP_{NAME}_ROOT_DIR`, `{NAME}_DIR` and `{NAME}_HOME` first,
    in that order -- the last one covers the vendor's own convention (e.g. `PCCL_HOME`, as
    exported by `pccl/envsetup.sh`).

    Arguments:
        name: the package name (e.g., `'pccl'`, `'nvshmem'`).
        lib_name: the library filename to search for within the package files.
        optional: if ``False``, raises an assertion error when the package is not found.

    Returns:
        root: the package root directory, or `None` if not found and optional.
    """
    upper = name.upper()
    # NOTES: an env var set to the empty string counts as unset. A stale `export
    # PCCL_HOME=` would otherwise short-circuit the search and hand back '', which
    # then fails much later as a confusing "not a directory" error.
    for env_name in (f'EP_{upper}_ROOT_DIR', f'{upper}_DIR', f'{upper}_HOME', f'{upper}_PATH'):
        if os.environ.get(env_name):
            return os.environ[env_name]

    path_priority = {p: i for i, p in enumerate(sys.path)}
    best, best_priority = None, len(sys.path)

    for dist in distributions():
        dist_name = (dist.metadata['Name'] or '').lower()
        if f'nvidia-{name}' not in dist_name and f'nvidia_{name}' not in dist_name:
            continue

        dist_site = str(dist._path.parent)
        priority = path_priority.get(dist_site, len(sys.path))
        if priority > best_priority:
            continue

        if lib_name is not None:
            for f in (dist.files or []):
                if lib_name in str(f):
                    lib_dir = os.path.dirname(str(f.locate()))
                    root = os.path.dirname(lib_dir) if os.path.basename(lib_dir) == 'lib' else lib_dir
                    best, best_priority = root, priority
                    break
        else:
            pkg_dir = os.path.join(dist_site, 'nvidia', name)
            if os.path.isdir(pkg_dir):
                best, best_priority = pkg_dir, priority

    # Raise error if not optional
    if not optional:
        assert best is not None, f'Cannot find package: {name}'
    return best


@functools.lru_cache()
def find_pccl_root(optional: bool = False):
    """
    Find the PCCL installation root directory, cached.

    Reads EP_PCCL_ROOT_DIR, PCCL_DIR, PCCL_HOME, and PCCL_PATH in order.
    PCCL_PATH covers the native wjy image layout, then searches installed packages for libpccl.so.

    Arguments:
        optional: if `False`, raises an assertion error when PCCL is not found.

    Returns:
        root: the PCCL root directory.
    """
    return find_pkg_root('pccl', lib_name='libpccl.so', optional=optional)


@functools.lru_cache()
def find_sailshmem_root(optional: bool = False):
    """
    Find the sailSHMEM installation root directory, cached.

    Arguments:
        optional: if `False`, raises an assertion error when sailSHMEM is not found.

    Returns:
        root: the sailSHMEM root directory.
    """
    return find_pkg_root('sailshmem', optional=optional)
