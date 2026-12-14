# DeepEP Daily performance CI

`DeepEP Checkin` contains the scheduled Daily path. It reuses the checkin's
SAIL (Ubuntu 24.04 / Python 3.12) wheel build, public PCCL and sailSHMEM package
resolution, and wheel import smoke. The PR checkin's two M890P cases and commit
status are unchanged. Daily profiles test the wheel artifact of the same run,
not a prebuilt DeepEP wheel from the source test-suite environment.

The weekday cron is 19:00 (UTC+8). Monday through Thursday use `daily` (378
cases); Friday uses `full` (484 cases). Run **DeepEP Checkin** with the
`daily_profile` input to select `daily`, `full`, or `smoke` (one unchanged source
case per topology on both platforms, including eight nodes). The default
`checkin` profile keeps the original checkin behavior.

| Source CSV | Platform | Nodes × cards | Cases |
| --- | --- | --- | ---: |
| `perf_SHM_single_node_plan.csv` | M890P CX8 | 1 × 8 | 76 |
| `perf_SHM_nodes2_plan.csv` | M890P CX8 | 2 × 8 | 126 |
| `perf_SHM_nodes4_plan.csv` | M890P CX8 | 4 × 8 | 130 |
| `perf_SHM_nodes8_plan.csv` | M890P CX8 | 8 × 8 | 106 |
| `perf_EIC_nodes2_plan.csv` | OAM-810E EIC | 2 × 16 | 46 |

The five JSON definitions record the input CSV name and source revision. The
export resolves each CSV's `xtest case` reference using Python AST literals;
it does not import the source test project. It translates the source runner's
`--MODE` marker into `DEEPEP_INTERNODE_TRANSPORT_MODE`, keeps the per-case
`DEEPEP_NUM_MAX_ICN_PEERS` overrides, and maps the test entry points to
`tests/legacy`. The Actions workflow needs neither the source repository nor
xtest. To regenerate or compare against the source checkout:

```sh
python3 -B .github/xtest/daily/export_cases.py /path/to/DeepEP_test_suites
python3 -B .github/xtest/daily/export_cases.py /path/to/DeepEP_test_suites --check
python3 -B .github/xtest/daily/run_cases.py matrix full
python3 -B -m unittest discover -s .github/xtest/daily -p 'test_*.py'
```

Shards contain up to 64 cases. M890P multi-node shards use same-rack placement;
810E EIC shards stay in the same ICN segment. `cluster-run` installs the tested
wheel on every worker. The master launches each case on every node with the
scheduler-assigned node rank and waits for all ranks before launching the next
case. The test uses the worker image's RDMA stack, not the internal suite's
optional RDMA package upgrade. Public run artifacts record case status, duration
and source/wheel digests. Raw benchmark and scheduler logs stay on the run's NAS
path and are not exposed in the public artifact.
