#!/usr/bin/env bash
# Refuse an ordinary runner-local directory in place of the expected NAS mount.
set -euo pipefail

role=${1:?expected cpu or worker}
path=${2:?expected NAS path}
case "$role" in
    cpu|worker) ;;
    *) echo "Unknown NAS mount role: $role" >&2; exit 2 ;;
esac

# CPU runners inherit /wl_nas (or a more specific submount) from the
# runner platform. PPU workers must have an exact mount of this run's directory.
if ! awk -v role="$role" -v path="$path" '
    $5 == path || (role == "cpu" && $5 ~ /^\/wl_nas(\/|$)/ && index(path, $5 "/") == 1) { found = 1 }
    END { exit !found }
' /proc/self/mountinfo; then
    echo "Expected NAS mount is missing for $role: $path" >&2
    exit 1
fi
if [[ ! -d "$path" || ! -w "$path" ]]; then
    echo "NAS directory is not writable for $role: $path" >&2
    exit 1
fi
