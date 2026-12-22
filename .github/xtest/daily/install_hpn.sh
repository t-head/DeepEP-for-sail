#!/usr/bin/env bash
# Use the HPN SDK release selected by the internal DeepEP test suite.
set -euo pipefail

readonly version=2.1.3
readonly package=hpnsdk2.1.3-ubuntu2404-202611121836-x86_64.bin
readonly sha256=9d8f5fd048c6f345e31538713ddf26471a00f64175b5cb309eb43835ea2ed1ac
readonly url="https://zone-ci.oss-cn-hangzhou.aliyuncs.com/hpn-sdk/${version}/${package}"
if [[ $(id -u) != 0 ]]; then
    echo "HPN SDK installation requires root inside the job container." >&2
    exit 1
fi
work_dir=$(mktemp -d)
trap 'rm -f -- "$work_dir/$package"; rmdir -- "$work_dir"' EXIT
installer="$work_dir/$package"

printf 'Installing HPN SDK %s (%s)\n' "$version" "$package"
if command -v curl >/dev/null 2>&1; then
    curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
        --retry 3 --connect-timeout 15 --max-time 180 --output "$installer" "$url"
else
    wget --https-only --tries=4 --timeout=45 -O "$installer" "$url"
fi
printf '%s  %s\n' "$sha256" "$installer" | sha256sum -c -
DEBIAN_FRONTEND=noninteractive bash "$installer" --install --force
printf 'Installed HPN SDK %s\n' "$version"
