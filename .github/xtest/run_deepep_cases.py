#!/usr/bin/env python3
import argparse
import ast
import csv
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import re
import shlex
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

CSV_FIELDS = [
    "case ID", "name", "component", "domain", "suite", "case path",
    "labels", "cmd", "cwd", "exec_config",
]
SUITE_CONFIGS = {
    "perf_890P_CX8_single_node_plan.csv": (
        "perf_890P_CX8_single_node_suite",
        "exec_config/perf_890P_CX8/perf_890P_CX8_single_node_suite.yaml",
    ),
}
EXPECTED_CWD = "../DeepEP_test_suites/v2"
TEST_ROOT = PurePosixPath("/home/image/DeepEP/tests")
ALLOWED_SCRIPTS = {
    TEST_ROOT / "test_intranode.py",
    TEST_ROOT / "test_low_latency.py",
}
DAILY_ENV = {
    "NVSHMEM_IBRC_ENABLE_MULTI_PATH": "true",
    "SAILSHMEM_IBGDA_ENABLE_MULTI_PATH": "true",
    "SAILSHMEM_IBRC_ENABLE_MULTI_PATH": "1",
    "NVSHMEM_SHARED_RQ": "false",
    "PCCL_ALGO": "^TREE",
    "NCCL_DEBUG_SUBSYS": "INIT,PROFILE",
    "NCCL_DEBUG": "TRACE",
    "NCCL_COMM_BLOCKING": "1",
    "PCCL_STATE_MONITOR_LEVEL": "2",
    "PCCL_STATE_MONITOR_TIMEOUT_MS": "300000",
    "PCCL_DEBUG_DUMP_DIR": "/ppusw/dump/ppu1.0/deepep/",
    "PPU_TEST_UPLOAD": "false",
}


@dataclass(frozen=True)
class Case:
    case_id: str
    name: str
    suite: str
    case_path: str
    argv: tuple
    processes_per_node: int


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def safe_relative_path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not value:
        raise ValueError(f"unsafe relative path: {value!r}")
    return path


def literal_assignments(source):
    values = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        if not isinstance(node.targets[0], ast.Name):
            continue
        try:
            values[node.targets[0].id] = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            pass
    return values


def option_value(argv, option):
    indices = [index for index, value in enumerate(argv) if value == option]
    if len(indices) != 1 or indices[0] + 1 >= len(argv):
        raise ValueError(f"invalid {option} occurrences")
    return argv[indices[0] + 1]


def suite_configuration(csv_path):
    try:
        return SUITE_CONFIGS[csv_path.name]
    except KeyError:
        raise ValueError(f"unsupported native CSV: {csv_path.name}") from None


def load_cases(csv_path, suite_root, expected_cases, expected_csv_sha256):
    csv_path = csv_path.resolve()
    suite_root = suite_root.resolve()
    expected_suite, expected_exec_config = suite_configuration(csv_path)
    with csv_path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != CSV_FIELDS:
            raise ValueError(f"unexpected CSV header: {reader.fieldnames}")
        rows = list(reader)
    if len(rows) != expected_cases:
        raise ValueError(f"expected {expected_cases} cases, found {len(rows)}")

    cases = []
    seen_ids = set()
    seen_names = set()
    for row in rows:
        case_id = row["case ID"].strip()
        name = row["name"].strip()
        case_path = safe_relative_path(row["case path"].strip())
        if not case_id or not name or case_id in seen_ids or name in seen_names:
            raise ValueError(f"duplicate or empty case identity: {case_id!r}, {name!r}")
        if row["suite"] != expected_suite or row["cwd"] != EXPECTED_CWD:
            raise ValueError(f"unexpected suite or cwd for {name}")
        if row["exec_config"] != expected_exec_config:
            raise ValueError(f"unexpected exec_config for {name}")
        expected_cmd = ["xtest", "case", case_path.as_posix()]
        if shlex.split(row["cmd"]) != expected_cmd:
            raise ValueError(f"CSV cmd does not reference its case path for {name}")

        source_path = suite_root / Path(*case_path.parts)
        values = literal_assignments(source_path.read_text(encoding="utf-8"))
        if values.get("case_name") != name or values.get("work_root") != "DeepEP/tests":
            raise ValueError(f"case identity or work_root mismatch for {name}")
        argv = shlex.split(values["command"])
        if len(argv) < 2 or argv[0] != "python":
            raise ValueError(f"unsupported command for {name}: {values['command']}")
        script = PurePosixPath(argv[1])
        if script not in ALLOWED_SCRIPTS:
            raise ValueError(f"unsupported test script for {name}: {script}")
        processes = option_value(argv, "--num-pernode")
        if not processes.isdigit() or int(processes) != 8:
            raise ValueError(f"unsupported --num-pernode for {name}: {processes}")
        cases.append(Case(
            case_id=case_id,
            name=name,
            suite=row["suite"],
            case_path=case_path.as_posix(),
            argv=tuple(argv),
            processes_per_node=int(processes),
        ))
        seen_ids.add(case_id)
        seen_names.add(name)
    csv_sha256 = sha256_file(csv_path)
    if csv_sha256 != expected_csv_sha256:
        raise ValueError(f"pinned CSV SHA256 mismatch: {csv_sha256}")
    return cases, csv_sha256


def build_identity(args, csv_sha256):
    suite, exec_config = suite_configuration(args.csv)
    return {
        "schema_version": 1,
        "runner": "deepep-native-csv-single-node-v1",
        "deepep_revision": args.deepep_revision,
        "deepep_test_suites_revision": args.test_suites_revision,
        "build_version": args.build_version,
        "artifact_sha256": args.wheel_sha256,
        "csv_name": args.csv.name,
        "csv_sha256": csv_sha256,
        "suite": suite,
        "exec_config": exec_config,
        "expected_cases": args.expected_cases,
    }


def case_environment(case, index):
    env = os.environ.copy()
    env.update(DAILY_ENV)
    env.update({
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(8361 + index * 2),
        "WORLD_SIZE": "1",
        "RANK": "0",
        "DEEPEP_TEST_EXIT_TIMEOUT": "300",
        "DEEPEP_CI_CASE_TOKEN": case.case_id,
    })
    return env


def terminate_process(process):
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def run_case(case, index, output, timeout):
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", case.name)
    case_dir = output / "cases" / f"{index + 1:03d}-{slug}"
    case_dir.mkdir(parents=True, exist_ok=False)
    (case_dir / "command.txt").write_text(shlex.join(case.argv) + "\n", encoding="utf-8")
    process = None
    timed_out = False
    started = time.monotonic()
    with (case_dir / "case.log").open("w", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(
                case.argv,
                cwd=str(TEST_ROOT),
                env=case_environment(case, index),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                terminate_process(process)
        except BaseException:
            terminate_process(process)
            raise
    result = {
        "schema_version": 1,
        "case_id": case.case_id,
        "name": case.name,
        "suite": case.suite,
        "case_path": case.case_path,
        "status": "PASSED" if not timed_out and process.returncode == 0 else "FAILED",
        "timed_out": timed_out,
        "return_code": process.returncode,
        "duration_seconds": round(time.monotonic() - started, 3),
        "log": (case_dir / "case.log").relative_to(output).as_posix(),
    }
    result["result_json"] = (case_dir / "result.json").relative_to(output).as_posix()
    write_json(case_dir / "result.json", result)
    return result


def write_results(output, identity, suite_name, expected_cases, results):
    passed = sum(result["status"] == "PASSED" for result in results)
    complete = len(results) == expected_cases
    summary = {
        "schema_version": 1,
        "build": identity,
        "status": "PASSED" if complete and passed == expected_cases else "FAILED",
        "expected_cases": expected_cases,
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "cases": results,
    }
    write_json(output / "summary.json", summary)
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["case_id", "name", "status", "return_code", "duration_seconds"])
        for result in results:
            writer.writerow([
                result["case_id"], result["name"], result["status"],
                result["return_code"], result["duration_seconds"],
            ])
    suite = ET.Element("testsuite", {
        "name": suite_name,
        "tests": str(len(results)),
        "failures": str(len(results) - passed),
        "errors": "0",
        "time": str(round(sum(result["duration_seconds"] for result in results), 3)),
    })
    for result in results:
        testcase = ET.SubElement(suite, "testcase", {
            "classname": result["suite"],
            "name": result["name"],
            "time": str(result["duration_seconds"]),
        })
        if result["status"] != "PASSED":
            failure = ET.SubElement(testcase, "failure", {
                "message": f"return_code={result['return_code']} timed_out={result['timed_out']}",
            })
            failure.text = f"Log: {result['log']}"
    ET.ElementTree(suite).write(output / "junit.xml", encoding="utf-8", xml_declaration=True)
    return summary


def execute(args):
    cases, csv_sha256 = load_cases(args.csv, args.suite_root, args.expected_cases, args.expected_csv_sha256)
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"result directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    identity = build_identity(args, csv_sha256)
    suite_name = identity["suite"]
    write_json(output / "build.json", identity)
    results = []
    write_results(output, identity, suite_name, args.expected_cases, results)
    for index, case in enumerate(cases):
        print(f"[{index + 1}/{len(cases)}] {case.name}", flush=True)
        result = run_case(case, index, output, args.case_timeout)
        results.append(result)
        write_results(output, identity, suite_name, args.expected_cases, results)
        print(
            f"{result['status']}: return_code={result['return_code']} "
            f"duration={result['duration_seconds']}s",
            flush=True,
        )
    return 0 if all(result["status"] == "PASSED" for result in results) else 1


def reconcile(args):
    output = args.output.resolve()
    cases, csv_sha256 = load_cases(args.csv, args.suite_root, args.expected_cases, args.expected_csv_sha256)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    build = json.loads((output / "build.json").read_text(encoding="utf-8"))
    expected_identity = build_identity(args, csv_sha256)
    if build != expected_identity or summary.get("build") != expected_identity:
        raise ValueError("build identity or pinned CSV digest mismatch")
    if summary.get("schema_version") != 1 or summary.get("expected_cases") != args.expected_cases:
        raise ValueError("summary schema or expected case count mismatch")
    if summary.get("total") != args.expected_cases or len(summary.get("cases", [])) != args.expected_cases:
        raise ValueError(f"incomplete execution: {summary.get('total')}/{args.expected_cases}")
    if summary.get("status") != "PASSED" or summary.get("passed") != args.expected_cases or summary.get("failed") != 0:
        raise ValueError(f"hardware tests did not all pass: {summary.get('passed')}/{args.expected_cases}")

    compared_fields = (
        "case_id", "name", "suite", "case_path", "status", "timed_out",
        "return_code", "duration_seconds", "log", "result_json",
    )
    for case, item in zip(cases, summary["cases"]):
        expected_case = (case.case_id, case.name, case.suite, case.case_path)
        if tuple(item.get(key) for key in ("case_id", "name", "suite", "case_path")) != expected_case:
            raise ValueError(f"selected case identity mismatch: {item.get('name')}")
        result_path = output / Path(*safe_relative_path(item["result_json"]).parts)
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if any(result.get(key) != item.get(key) for key in compared_fields):
            raise ValueError(f"summary and case result disagree for {case.name}")
        if result["status"] != "PASSED" or result["timed_out"] is not False or result["return_code"] != 0:
            raise ValueError(f"invalid passing result for {case.name}")
        if not isinstance(result["duration_seconds"], (int, float)) or result["duration_seconds"] < 0:
            raise ValueError(f"invalid duration for {case.name}")
        log_path = output / Path(*safe_relative_path(result["log"]).parts)
        if not log_path.is_file():
            raise ValueError(f"missing case log for {case.name}")

    with (output / "results.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != args.expected_cases:
        raise ValueError("results.csv case count mismatch")
    for row, result in zip(rows, summary["cases"]):
        expected_row = {
            "case_id": result["case_id"],
            "name": result["name"],
            "status": "PASSED",
            "return_code": "0",
            "duration_seconds": str(result["duration_seconds"]),
        }
        if row != expected_row:
            raise ValueError(f"results.csv mismatch for {result['name']}")

    junit = ET.parse(output / "junit.xml").getroot()
    if junit.tag != "testsuite" or junit.get("tests") != str(args.expected_cases):
        raise ValueError("JUnit case count mismatch")
    if junit.get("name") != expected_identity["suite"]:
        raise ValueError("JUnit suite mismatch")
    if junit.get("failures") != "0" or junit.get("errors") != "0":
        raise ValueError("JUnit contains failures")
    testcases = junit.findall("testcase")
    if len(testcases) != args.expected_cases:
        raise ValueError("JUnit testcase entries mismatch")
    for case, testcase in zip(cases, testcases):
        if testcase.get("classname") != case.suite or testcase.get("name") != case.name:
            raise ValueError(f"JUnit identity mismatch for {case.name}")
        if testcase.find("failure") is not None or testcase.find("error") is not None:
            raise ValueError(f"JUnit failure entry for {case.name}")
    print(f"Reconciled {args.expected_cases}/{args.expected_cases} passed DeepEP single-node hardware cases")
    return 0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--suite-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-cases", type=int, required=True)
    parser.add_argument("--expected-csv-sha256", required=True)
    parser.add_argument("--case-timeout", type=int, default=3600)
    parser.add_argument("--deepep-revision", required=True)
    parser.add_argument("--test-suites-revision", required=True)
    parser.add_argument("--build-version", required=True)
    parser.add_argument("--wheel-sha256")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--reconcile-only", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{64}", args.expected_csv_sha256):
        parser.error("--expected-csv-sha256 must be a SHA256 digest")
    if not re.fullmatch(r"[0-9a-f]{40}", args.deepep_revision):
        parser.error("--deepep-revision must be a full lowercase Git SHA")
    if not re.fullmatch(r"[0-9a-f]{40}", args.test_suites_revision):
        parser.error("--test-suites-revision must be a full lowercase Git SHA")
    if args.wheel_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", args.wheel_sha256):
        parser.error("--wheel-sha256 must be a SHA256 digest")
    if not args.validate_only and args.wheel_sha256 is None:
        parser.error("--wheel-sha256 is required for execution and reconciliation")
    if not re.fullmatch(r"comm-[0-9]{14}", args.build_version):
        parser.error("--build-version must use comm-YYYYmmddHHMMSS")
    if args.case_timeout <= 0:
        parser.error("--case-timeout must be positive")
    if args.reconcile_only:
        if args.output is None or args.csv is None or args.suite_root is None:
            parser.error("--csv, --suite-root and --output are required for reconciliation")
    elif args.validate_only:
        if args.csv is None or args.suite_root is None:
            parser.error("--csv and --suite-root are required for validation")
    elif args.csv is None or args.suite_root is None or args.output is None:
        parser.error("execution requires --csv, --suite-root and --output")
    return args


def main():
    args = parse_args()
    if args.reconcile_only:
        return reconcile(args)
    cases, csv_sha256 = load_cases(args.csv, args.suite_root, args.expected_cases, args.expected_csv_sha256)
    if args.validate_only:
        print(f"Validated {len(cases)} DeepEP single-node cases; CSV SHA256: {csv_sha256}")
        return 0
    return execute(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, RuntimeError, ValueError, json.JSONDecodeError, subprocess.TimeoutExpired) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(2)
