#!/usr/bin/env python3
"""Build PCCL-compatible Artifactory metadata for a verified DeepEP wheel."""
import argparse
import json
import os
from pathlib import Path
import re

RELEASE_VERSION = re.compile(
    r"(?m)^[ \t]*version:[ \t]*['\"]?v?(2\.2\.2)[+-]([a-fA-F0-9]{6,40})['\"]?[ \t]*(?:#.*)?$"
)
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}")
WHEEL = re.compile(r"deep_ep-([A-Za-z0-9][A-Za-z0-9._+!]*)(?:-[^-]+){3,4}\.whl")


def package_properties(sdk_release, wheel_name, env):
    sdk = RELEASE_VERSION.findall(sdk_release)
    if len(sdk) != 1:
        raise ValueError("SDK release.yaml must identify the installed 2.2.2 SDK and build hash")
    match = WHEEL.fullmatch(wheel_name)
    if not match:
        raise ValueError("unexpected DeepEP wheel name")
    sdk_version, sdk_hash = sdk[0]
    pccl, sailshmem = env['PCCL_VERSION'], env['SAILSHMEM_VERSION']
    if not all(TOKEN.fullmatch(value) for value in (pccl, sailshmem)):
        raise ValueError("invalid or missing resolved runtime version")
    branch, sha = env['GITHUB_REF_NAME'], env['DEEPEP_REVISION']
    stamp, run_id, attempt = (env[key] for key in ('BUILD_VERSION', 'GITHUB_RUN_ID', 'GITHUB_RUN_ATTEMPT'))
    if not (re.fullmatch(r"[A-Za-z0-9._/-]{1,200}", branch)
            and re.fullmatch(r"[a-f0-9]{40}", sha) and re.fullmatch(r"comm-[0-9]{14}", stamp)
            and all(re.fullmatch(r"[1-9][0-9]{0,19}", value) for value in (run_id, attempt))):
        raise ValueError("invalid run or source identity")
    slug = re.sub(r"[^A-Za-z0-9._-]", "-", branch)[:120]
    comment = (f"deepep-{branch}-{sha[:7]}@sail-{sdk_version}-{sdk_hash.lower()}"
               f"@pccl-{pccl}@sailshmem-{sailshmem}")
    return {
        'version': f"comm.{slug}-{stamp.removeprefix('comm-')}-{run_id}-{attempt}",
        'package_version': match[1],
        'sdk_version': sdk_version,
        'extra_info': json.dumps({'comment': comment}, separators=(',', ':')),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sdk_release', type=Path)
    parser.add_argument('artifact_dir', type=Path)
    args = parser.parse_args()
    wheels = list(args.artifact_dir.glob('*.whl'))
    if len(wheels) != 1 or not wheels[0].is_file():
        parser.error('expected exactly one staged wheel')
    try:
        values = package_properties(args.sdk_release.read_text(encoding='utf-8'), wheels[0].name, os.environ)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as output:
        for key, value in values.items():
            output.write(f'{key}={value}\n')
    print(f"Package destination version: {values['version']}")
    print(f"Artifact extra_info: {values['extra_info']}")


if __name__ == '__main__':
    main()
