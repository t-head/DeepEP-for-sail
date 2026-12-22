#!/usr/bin/env bash
# Setup runs on every worker; install HPN only once during worker initialization.
set -eo pipefail
if [[ ${1:-} == install ]]; then
    bash "$SOURCE_DIR/DeepEP/.github/xtest/daily/install_hpn.sh"
fi
source /usr/local/PPU_SDK/envsetup.sh
export SAILSHMEM_DIR=/tmp/deepep-sailshmem
export PCCL_HOME=/tmp/deepep-pccl

if [[ ${1:-} == install ]]; then
    mkdir -p "$SAILSHMEM_DIR" "$PCCL_HOME"
    tar -xzf "$SOURCE_DIR/output/sailshmem/$SAILSHMEM_ARCHIVE" -C "$SAILSHMEM_DIR" --strip-components=1
    tar -xzf "$SOURCE_DIR/output/pccl/$PCCL_ARCHIVE" -C "$PCCL_HOME" --strip-components=1
fi
export LD_LIBRARY_PATH="$SAILSHMEM_DIR/lib:${LD_LIBRARY_PATH:-}"
source "$PCCL_HOME/envsetup.sh" ""
test -r "$SAILSHMEM_DIR/lib/libsailshmem_host.so"
test -r "$PCCL_HOME/lib/libpccl.so"
export HWLOC_COMPONENTS=-gl
NCCL_SOCKET_IFNAME=$(awk '$2 == "00000000" {print $1; exit}' /proc/net/route)
[[ -n $NCCL_SOCKET_IFNAME ]]
export NCCL_SOCKET_IFNAME
ulimit -l unlimited
ulimit -s 65536

if [[ ${1:-} == install ]]; then
    cd "$SOURCE_DIR/output/test-artifact"
    sha256sum -c SHA256SUMS
    read -r sha _ < <(sha256sum ./*.whl)
    test "$sha" = "$EXPECTED_WHEEL_SHA256"
    python -m pip install --index-url https://download.t-head.cn/artifactory/api/pypi/pypi_index/simple/ nvtx
    python -m pip install --no-index --no-deps --force-reinstall ./deep_ep-*.whl
    python - "$NPROC_PER_NODE" <<'PY'
import sys
import torch
import deep_ep
assert torch.cuda.device_count() == int(sys.argv[1]), 'visible PPU count differs from allocation'
PY
fi
