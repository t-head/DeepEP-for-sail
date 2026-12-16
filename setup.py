import os
import ast
import re
import shutil
import subprocess
import importlib.util
import setuptools
import torch

from pathlib import Path
from torch.utils.cpp_extension import BuildExtension, CppExtension
from setuptools.command.install import install
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py

current_dir = os.path.dirname(os.path.realpath(__file__))
persistent_env_names = ('EP_JIT_CACHE_DIR', 'EP_JIT_PRINT_COMPILER_COMMAND', 'EP_JIT_CPP_STANDARD',
                        'EP_NUM_TOPK_IDX_BITS', 'EP_PCCL_ROOT_DIR',
                        'EP_DEFAULT_RDMA_SL', 'EP_OVERRIDE_RDMA_SL')

# Load `find_pkgs` standalone so we don't trigger `deep_ep.__init__` at setup time
# (it imports the not-yet-built `_C` extension).
_find_pkgs_spec = importlib.util.spec_from_file_location(
    'find_pkgs', os.path.join(current_dir, 'deep_ep', 'utils', 'find_pkgs.py'))
find_pkgs = importlib.util.module_from_spec(_find_pkgs_spec)
_find_pkgs_spec.loader.exec_module(find_pkgs)

def get_topk_idx_bits():
    bits = int(os.getenv('EP_NUM_TOPK_IDX_BITS', '64'))
    if bits not in (32, 64):
        raise ValueError('EP_NUM_TOPK_IDX_BITS must be 32 or 64')
    return bits


def get_package_version():
    with open(Path(current_dir) / 'deep_ep' / '__init__.py', 'r') as f:
        version_match = re.search(r'^__version__\s*=\s*(.*)$', f.read(), re.MULTILINE)
    public_version = ast.literal_eval(version_match.group(1))

    # noinspection PyBroadException
    try:
        status_cmd = ['git', 'status', '--porcelain']
        status_output = subprocess.check_output(status_cmd).decode('ascii').strip()
        if status_output:
            print(f'Warning: Git working directory is not clean. Uncommitted changes:\n{status_output}')
            assert False, 'Git working directory is not clean'

        cmd = ['git', 'rev-parse', '--short', 'HEAD']
        revision = '+' + subprocess.check_output(cmd).decode('ascii').rstrip()
    except:
        revision = '+local'
    return f'{public_version}{revision}'

# -- so 2200 means v2.2.0.
MIN_GIN_PCCL_VERSION_CODE = 2200

def format_pccl_version(code):
    """Render a PCCL_VERSION code (X*1000 + Y*100 + Z) as `X.Y.Z`."""
    return f'{code // 1000}.{code % 1000 // 100}.{code % 100}'

def get_pccl_version_code(pccl_root):
    """Read `PCCL_VERSION_CODE` from `<pccl_root>/include/pccl.h`.

    Falls back to recomputing the code from PCCL_MAJOR/MINOR/PATCH for headers that
    predate the combined macro.

    Returns:
        (code, header_path), with `code` None when the header exists but carries
        neither spelling, or when the header itself is missing.
    """
    header = os.path.join(pccl_root, 'include', 'pccl.h')
    if not os.path.isfile(header):
        return None, header
    with open(header, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()

    match = re.search(r'^\s*#\s*define\s+PCCL_VERSION_CODE\s+(\d+)', content, re.MULTILINE)
    if match:
        return int(match.group(1)), header

    parts = []
    for name in ('MAJOR', 'MINOR', 'PATCH'):
        part = re.search(rf'^\s*#\s*define\s+PCCL_{name}\s+(\d+)', content, re.MULTILINE)
        if part is None:
            return None, header
        parts.append(int(part.group(1)))
    major, minor, patch = parts
    return major * 1000 + minor * 100 + patch, header

def probe_pccl_gin_env():
    """Locate a PCCL installation that can drive the GIN device API.

    GIN needs a pccl that actually exposes the device-comm API: an older artifact
    compiles fine (its headers declare enough) but leaves `pcclDevCommCreate`
    unresolved, which otherwise only surfaces as an `undefined symbol` when Python
    imports `_C`. Probing here turns that into a readable build-time message.

    One probe, two consumers: the legacy GIN backend (opt-in, hard error when the
    environment is unusable) and elastic v2 (auto-detected, silently skipped).

    Returns:
        (root, version_code, blocker), with `blocker` None when the environment is
        usable and a human-readable reason otherwise.
    """
    # PCCL_HOME is the canonical path (set by `pccl/envsetup.sh`); fall back to
    # find_pkgs.find_pccl_root() for environments that still use the old layout.
    # NOTES: `optional=True` -- a missing pccl is a legitimate outcome here, it just
    # means v2 is not built, so it must be reported instead of asserted.
    root = os.getenv('PCCL_HOME') or find_pkgs.find_pccl_root(optional=True)
    if not (root and os.path.isdir(root)):
        return root, None, (f'cannot locate pccl/PCCL (got {root!r}); '
                            'set PCCL_HOME or ensure find_pccl_root() works')

    version_code, version_header = get_pccl_version_code(root)
    if version_code is None:
        return root, None, (f'{version_header} is missing or defines neither '
                            'PCCL_VERSION_CODE nor PCCL_MAJOR/MINOR/PATCH')
    if version_code < MIN_GIN_PCCL_VERSION_CODE:
        return root, version_code, (
            f'{version_header} reports pccl {format_pccl_version(version_code)} '
            f'({version_code}), older than the required '
            f'{format_pccl_version(MIN_GIN_PCCL_VERSION_CODE)} '
            f'({MIN_GIN_PCCL_VERSION_CODE})')
    return root, version_code, None

class CustomBuildPy(build_py):
    def run(self):
        # Make clusters' cache setting default into `envs.py`
        self.generate_default_envs()

        build_py.run(self)
        # Keep build sources for installed-package diagnostics without a DeepJIT dependency.
        package_dir = Path(self.build_lib) / 'deep_ep' / 'csrc'
        shutil.copytree(Path(current_dir) / 'csrc', package_dir, dirs_exist_ok=True)
        self.prune_stale_sources()

    def prune_stale_sources(self):
        # Incremental packaging must not resurrect deleted APIs; keep native binaries intact.
        package_root = Path(self.build_lib) / 'deep_ep'
        source_suffixes = {'.py', '.pyc', '.pyo', '.h', '.hpp', '.cu', '.cuh', '.cpp'}
        for path in package_root.rglob('*'):
            if not path.is_file() or path.suffix not in source_suffixes:
                continue
            relative = path.relative_to(package_root)
            if path.suffix in {'.pyc', '.pyo'}:
                if path.parent.name == '__pycache__':
                    try:
                        relative = Path(importlib.util.source_from_cache(str(path))).relative_to(package_root)
                    except ValueError:
                        path.unlink()
                        continue
                else:
                    relative = relative.with_suffix('.py')
            if relative.as_posix() == 'envs.py':
                continue
            source = (Path(current_dir) / 'csrc' / Path(*relative.parts[1:]) if relative.parts[0] == 'csrc'
                      else Path(current_dir) / 'deep_ep' / relative)
            if not source.is_file():
                path.unlink()

    def generate_default_envs(self):
        code = '# Pre-installed environment variables\n'
        code += 'persistent_envs = dict()\n'
        # noinspection PyShadowingNames
        for name in persistent_env_names:
            code += f"persistent_envs['{name}'] = '{os.environ[name]}'\n" if name in os.environ else ''

        # Create temporary build directory
        build_include_dir = os.path.join(self.build_lib, 'deep_ep')
        os.makedirs(build_include_dir, exist_ok=True)
        with open(os.path.join(self.build_lib, 'deep_ep', 'envs.py'), 'w') as f:
            f.write(code)


if __name__ == '__main__':
    build_mode = os.environ.get('DEEPEP_BUILD_MODE', 'sdk')
    if build_mode == 'sdk':
        sdk_dir = find_pkgs.find_sdk_home()
    else:
        output_dir = os.getenv('OUTPUT_DIR')
        assert output_dir is not None and os.path.exists(output_dir), 'Failed to find output_dir directory'

    # Build-time communication backend selection for the legacy internode path:
    # exactly one of sailSHMEM / PCCL GIN.
    #  - Every internode dispatch/combine/notify kernel is templated on the backend,
    #    so building both doubles the AOT instantiations (compile time, wheel size).
    #  - Only the selected backend's headers and libraries are pulled in, so a
    #    sailSHMEM build needs no PCCL at all (GIN requires a very recent PCCL that
    #    exposes pcclGin / pcclDevComm / pcclWindow), and symmetrically a GIN build
    #    needs no sailSHMEM.
    # `deep_ep.Buffer` defaults to whatever is compiled here and rejects the other.
    legacy_backend = os.getenv('DEEPEP_BACKEND', 'sailshmem')
    assert legacy_backend in ('sailshmem', 'pccl_gin'), \
        f'Unknown DEEPEP_BACKEND: {legacy_backend} (expected "sailshmem" or "pccl_gin")'
    print(f'Legacy communication backend: {legacy_backend}')
    use_gin = legacy_backend == 'pccl_gin'

    sailshmem_dir = None
    if not use_gin:
        sailshmem_dir = os.getenv('SAILSHMEM_DIR', None)
        assert sailshmem_dir is not None and os.path.exists(sailshmem_dir), 'Failed to find sailSHMEM'
        print(f'sailSHMEM directory: {sailshmem_dir}')

    # A single PCCL probe drives two independent decisions:
    #  - Legacy GIN is explicitly requested through DEEPEP_BACKEND, so an unusable
    #    pccl is a hard error rather than a silent downgrade to sailSHMEM: the wheel
    #    records the backend it was built with and `deep_ep.Buffer` rejects the other
    #    one, so falling back would only defer the failure to the first run.
    #  - The non-legacy kernels are auto-detected instead: they need the very same
    #    pccl device API, so they are compiled in whenever one is available and
    #    quietly left out otherwise. That keeps DeepEP buildable on sailSHMEM-only
    #    machines, where the legacy half is all that can run anyway.
    pccl_root_dir, pccl_version_code, pccl_blocker = probe_pccl_gin_env()
    assert not use_gin or pccl_blocker is None, \
        f'DEEPEP_BACKEND={legacy_backend} was requested but GIN is not supported ' \
        f'here: {pccl_blocker}. Install a newer pccl or build with ' \
        'DEEPEP_BACKEND=sailshmem.'

    build_v2 = pccl_blocker is None
    if build_v2:
        print(f'PCCL directory: {pccl_root_dir}')
        print(f'PCCL version: {format_pccl_version(pccl_version_code)} ({pccl_version_code}), '
              f'GIN requires >= {format_pccl_version(MIN_GIN_PCCL_VERSION_CODE)} '
              f'({MIN_GIN_PCCL_VERSION_CODE})')
    else:
        print(f'V2.5 will NOT be built: {pccl_blocker}')

    # `use_gin` implies `build_v2` via the assertion above, but keep both terms so the
    # requirement stays readable if either side is ever relaxed.
    need_pccl = use_gin or build_v2
    topk_idx_bits = get_topk_idx_bits()
    topk_idx_macro = f'-DEP_NUM_TOPK_IDX_BITS={topk_idx_bits}'
    print(f'Routing-index ABI: {topk_idx_bits} bits')
    cxx_flags = ['-std=c++20', '-O3', '-Wno-deprecated-declarations', '-Wno-unused-variable',
                 '-Wno-sign-compare', '-Wno-reorder', '-Wno-attributes', topk_idx_macro]
    hgcc_flags = ['-std=c++20', '-O3', '-dopt', '3', '-Xcompiler', '-O3', '-rdc=true', topk_idx_macro]
    compat_header = Path(torch.__file__).resolve().parent / '.ppu_compat' / 'compatible_wrapper.h'
    if (not int(os.getenv('DEEPEP_DISABLE_COMPAT_HEADER', '0')) and
            getattr(torch.version, 'sail', None) is not None and compat_header.is_file()):
        cxx_flags.extend(['-include', str(compat_header)])
    if use_gin:
        cxx_flags.append('-DDEEPEP_LEGACY_BACKEND_GIN')
        hgcc_flags.append('-DDEEPEP_LEGACY_BACKEND_GIN')
    if build_v2:
        cxx_flags.append('-DDEEPEP_ENABLE_V2')
        hgcc_flags.append('-DDEEPEP_ENABLE_V2')

    sources = ['csrc/python_api.cpp',
               'csrc/kernels/legacy/intranode_aot.cu', 'csrc/kernels/legacy/internode_aot.cu',
               'csrc/kernels/legacy/internode_ll_aot.cu', 'csrc/kernels/legacy/internode_ll_direct.cu',
               # The internode_ll dispatch and per-num_topk combine template
               # families live in their own translation units so ninja compiles
               # them concurrently. Instantiated from a single .cu they serialize
               # inside one hgcc invocation and dominate the wheel build wall
               # clock, no matter how many cores the builder has.
               'csrc/kernels/legacy/internode_ll_dispatch_aot.cu',
               # Dispatch send mapping: one warp per top-k slot (above) and the
               # warp-strided fallback for geometries with fewer warps than
               # top-k slots (below). Two objects for the same reason as the
               # combine num_topk split; each instantiates the whole
               # hidden x quant_size family.
               'csrc/kernels/legacy/internode_ll_dispatch_aot_multislot.cu',
               'csrc/kernels/legacy/internode_ll_combine_aot_topk4.cu',
               'csrc/kernels/legacy/internode_ll_combine_aot_topk6.cu',
               'csrc/kernels/legacy/internode_ll_combine_aot_topk7.cu',
               'csrc/kernels/legacy/internode_ll_combine_aot_topk8.cu',
               'csrc/kernels/legacy/internode_ll_combine_aot_topk10.cu',
               'csrc/kernels/legacy/internode_ll_combine_aot_topk11.cu',
               'csrc/kernels/legacy/internode_ll_combine_aot_topk16.cu',
               # num_topk fallback (kNumTopk == 0, runtime num_topk).
               'csrc/kernels/legacy/internode_ll_combine_aot_topk_dynamic.cu',
               'csrc/kernels/legacy/internode_ll_jit_host.cpp',
               'csrc/kernels/legacy/intranode_jit_host.cpp',
               'csrc/kernels/legacy/internode_jit_host.cpp']
    if not use_gin:
        # Implements the `deep_ep::sailshmem` host API (and owns `cpu_rdma_team`);
        # nothing in a GIN build references it.
        sources.append('csrc/kernels/backend/sailshmem.cu')
    if build_v2:
        # Communication state and copy-engine sources of the non-legacy kernels; legacy backends remain independent.
        sources.extend(['csrc/kernels/comm/context.cpp',
                        'csrc/kernels/driver/driver.cpp'])

    sdk_home = Path(sdk_dir if build_mode == 'sdk' else output_dir)
    if (sdk_home / 'include/sail/cooperative_groups.h').is_file():
        cxx_flags.append('-DDEEPEP_USE_SDK_2V3')
        hgcc_flags.append('-DDEEPEP_USE_SDK_2V3')
    include_dirs = [f'{current_dir}/third-party/fmt/include', 'csrc/legacy', f'{current_dir}/csrc/',
                    f'{current_dir}/csrc/kernels/legacy', f'{current_dir}/deep_ep/include']
    library_dirs = []
    if not use_gin:
        include_dirs.append(f'{sailshmem_dir}/include')
        library_dirs.append(f'{sailshmem_dir}/lib')
    if need_pccl:
        include_dirs.append(f'{pccl_root_dir}/include')
        library_dirs.append(f'{pccl_root_dir}/lib')
    include_dirs.append(str(sdk_home / 'include'))
    include_dirs.append(str(sdk_home / 'include/hgtx3'))
    if (sdk_home / 'include/sail').is_dir():
        include_dirs.append(str(sdk_home / 'include/sail'))
    if (sdk_home / 'include/cccl').is_dir():
        include_dirs.append(str(sdk_home / 'include/cccl'))
    library_dirs.extend(str(sdk_home / name) for name in ('lib', 'lib64')
                        if (sdk_home / name).is_dir())
    # Release mode: suppress file/function name string leakage
    if int(os.environ.get('DEEPEP_RELEASE', os.environ.get('DEEPEP_STRIP', '1'))):
        cxx_flags.extend([f'-ffile-prefix-map={current_dir}=.'])
        hgcc_flags.extend(['-Xcompiler', f'-ffile-prefix-map={current_dir}=.'])

    # Disable aggressive PTX instructions
    if int(os.getenv('DISABLE_AGGRESSIVE_PTX_INSTRS', '1')):
        cxx_flags.append('-DDISABLE_AGGRESSIVE_PTX_INSTRS')
        hgcc_flags.append('-DDISABLE_AGGRESSIVE_PTX_INSTRS')

    # Bypass rdma token traffic
    if int(os.getenv('BYPASS_RDMA', '0')):
        cxx_flags.append('-DBYPASS_RDMA')
        hgcc_flags.append('-DBYPASS_RDMA')

    # Bypass icn token traffic
    if int(os.getenv('BYPASS_ICN', '0')):
        cxx_flags.append('-DBYPASS_ICN')
        hgcc_flags.append('-DBYPASS_ICN')

    # Build-time switch: when DEEPEP_DISABLE_AOT=1, skip all heavy AOT template
    # instantiations (dispatch_aot/combine_aot) for intranode, internode, and
    # internode_ll kernels.  The lightweight helpers (barrier, notify_dispatch,
    # cached_notify, get_dispatch_layout, clean_low_latency_buffer, etc.) are
    # always compiled.  At runtime the JIT path is used unconditionally.
    # This reduces compile time from ~460s to ~63s and whl size from 138M to 91M.
    if int(os.getenv('DEEPEP_DISABLE_AOT', '1')):
        cxx_flags.append('-DDEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE')
        hgcc_flags.append('-DDEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE')

    ppu_archs = os.environ.get('DEEPEP_PPU_ARCHS', 'ppu001,ppu0015')
    if ppu_archs not in ('ppu001', 'ppu0015', 'ppu001,ppu0015'):
        raise ValueError(
            f'Unsupported DEEPEP_PPU_ARCHS={ppu_archs!r}; expected one of '
            'ppu001, ppu0015, or ppu001,ppu0015'
        )

    multi_arch = ppu_archs == 'ppu001,ppu0015'
    requested_multi_arch = os.environ.get('DEEPEP_MULTI_ARCH_COMPILE')
    expected_multi_arch = str(int(multi_arch))
    if requested_multi_arch is not None and requested_multi_arch != expected_multi_arch:
        raise ValueError(
            f'Inconsistent architecture settings: DEEPEP_PPU_ARCHS={ppu_archs!r} '
            f'requires DEEPEP_MULTI_ARCH_COMPILE={expected_multi_arch}, '
            f'got {requested_multi_arch}'
        )

    print(f'PPU architectures: {ppu_archs}')
    arch_flags = {
        'ppu001,ppu0015': ['-arch=ppu_10', '-arch=ppu_15'],
        'ppu001': ['-arch=ppu_10'],
        'ppu0015': ['-arch=ppu_15'],
    }[ppu_archs]
    hgcc_flags.extend(arch_flags)
    if multi_arch:
        hgcc_flags.extend(['-t', '0'])
    hgcc_dlink = ['-dlink', '-Xhgfatbin=--compress-all', *arch_flags]
    if not use_gin:
        hgcc_dlink.extend([f'-L{sailshmem_dir}/lib', '-lsailshmem_device'])
    script_dir = os.path.dirname(os.path.abspath(__file__))
    linker_script = os.path.join(script_dir,"exports.map")
    # Keep large relocatable PPU code after Host data to avoid PC-relative
    # relocation overflow. Apply only to the Host link, not hgcc_dlink.
    host_link_script = os.path.join(script_dir, 'hggc_host_link.ld')
    # NOTES: `-lmlx5` stays unconditional -- it is a system verbs library, not part of
    # sailSHMEM, and is simply unreferenced when the ibgda path is compiled out.
    extra_link_args = ([] if use_gin else ['-l:libsailshmem_host.so', '-l:libsailshmem_device.a']) + \
                      ['-lmlx5', '-lhgml', '-lhg_wrapper', '-lhggc_wrapper',
                       '-ltorch_cuda', '-lc10_cuda', '-Wl,-rpath,$ORIGIN',
                       f'-Wl,-version-script={linker_script}',
                       f'-Wl,-T,{host_link_script}']
    if need_pccl:
        # Both the legacy GIN backend and elastic (v2) resolve their device-comm
        # symbols out of the pccl artifact.
        extra_link_args.extend(['-l:libpccl.so', f'-Wl,-rpath,{pccl_root_dir}/lib'])
    extra_compile_args = {
        'cxx': cxx_flags,
        'nvcc': hgcc_flags,
        'nvcc_dlink': hgcc_dlink
    }

    # noinspection PyBroadException
    try:
        cmd = ['git', 'rev-parse', '--short', 'HEAD']
        revision = '+' + subprocess.check_output(cmd).decode('ascii').rstrip()
    except Exception as _:
        revision = ''

    setuptools.setup(
        name='deep_ep',
        version=get_package_version(),
        zip_safe=False,
        packages=setuptools.find_packages(
            include=['deep_ep', 'deep_ep.*']
        ),
        package_data={
            'deep_ep': [
                str(path.relative_to(Path(current_dir) / 'deep_ep'))
                for root in (
                    Path(current_dir) / 'deep_ep' / 'include',
                    Path(current_dir) / 'deep_ep' / 'vendored' / 'sailshmem' / 'include',
                    Path(current_dir) / 'deep_ep' / 'vendored' / 'sailshmem' / 'lib',
                )
                if root.exists()
                for path in root.rglob('*')
                if path.is_file()
            ]
        },
        ext_modules=[
            CppExtension(
                name='deep_ep._C',
                include_dirs=include_dirs,
                library_dirs=library_dirs,
                sources=sources,
                depends=['exports.map', 'hggc_host_link.ld'],
                extra_compile_args=extra_compile_args,
                extra_link_args=extra_link_args
            )
        ],
        cmdclass={
            'build_ext': BuildExtension,
            'build_py': CustomBuildPy
        }
    )
