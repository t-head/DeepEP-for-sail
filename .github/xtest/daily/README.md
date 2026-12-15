# DeepEP Daily performance CI

[DeepEP Daily](../../workflows/deepep-daily.yml) and the PR checkin are
independent workflows. Daily uses the same SAIL (Ubuntu 24.04 / Python 3.12)
wheel recipe, public PCCL and sailSHMEM packages, and wheel import smoke.
It builds and consumes artifacts in its own run, with no checkin dependency.

The weekday cron is 19:00 (UTC+8). Monday through Thursday use `daily` (378
cases); Friday uses `full` (484 cases). Manually run **DeepEP Daily** with
`profile` set to `daily`, `full`, or `smoke` (one source case per topology).
Before the workflow is on the default branch, pushes touching Daily files on
`ci/deepep-daily` or a `ci/deepep-daily-*` branch run `smoke`. To explicitly
validate `full` before the workflow is dispatchable on `main`, push a Daily
change on `ci/deepep-daily` with `[deepep-full]` in the tip commit message.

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
optional RDMA package upgrade.

The selected source plans use `DeepEPDataCollector` to parse and average
benchmark samples, then hand the result statistics to `ppu.UploadResult`.
This workflow parses each node's log exactly once after all workers finish a
case. It pools matching dispatch/combine, transport, and quantization samples
from the master and all slave nodes before taking the arithmetic mean. A
metric without samples from any expected node is marked incomplete and is not
published as an all-node average. Benchmark or performance collection failure
fails the shard, with the result snapshot retained for diagnostics.

Inside the run's NAS directory, `deepep-daily-results/<group>/summary.json`
contains uploadable per-case means, units, sample and node counts, statuses,
and build/definition digests. The runner verifies the NAS report without
printing or publishing performance data in GitHub Actions. No direct QG/ES
upload is performed. Raw benchmark logs are private under
`deepep-daily-raw/<group>/node-XX/`, with node 00 belonging to the master.
Scheduler logs remain separate and private.

Before scheduling hardware, `stage-selection` freezes the prepared matrix and
its ordered Case identities under
`cache/case-groups/<groups_sha256>/selection.json` on the run/attempt's NAS.
The digest uses the same tree framing as PCCL. The NAS selection binds the
GitHub wheel artifact ID, wheel hash, source commit and each group's definition
hash. The hardware runner checks it before starting Cases.

Each shard atomically writes an empty summary and appends one completed Case at
a time, including `groups_sha256`, without rewriting any completed Case. The
final NAS job reconciles exactly the selected IDs, order, counts, and all-node
results for every group and writes `deepep-daily-reconciliation.json` at the
attempt root. GitHub Actions does not publish these files to ES.
