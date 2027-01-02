# DeepEP Daily performance CI

[DeepEP Daily](../../workflows/deepep-daily.yml) and the PR checkin are
independent workflows. Daily uses the same SAIL (Ubuntu 24.04 / Python 3.12)
wheel recipe, public PCCL and sailSHMEM packages, and wheel import smoke.
It builds and consumes artifacts in its own run, with no checkin dependency.
Daily installs the same SHA-256-pinned HPN SDK 2.1.3 inside the build and
wheel verification containers and on each hardware worker before testing.
The base image, PPU SDK, and checkin workflow are unchanged.

At 19:00 Beijing time (11:00 UTC), the workflow runs `daily` (820 cases)
Monday through Friday and `full` (904 cases) on Saturday. `daily` includes
M890P CX8 same-rack tests through 8 nodes and the 2-node 810E EIC plan.
`full` adds the three 4-node cross-rack plans. Sunday has no scheduled run.
GitHub runs scheduled workflows from the default branch.
Manually run **DeepEP Daily** with
`profile` set to `daily`, `full`, or `smoke` (one source case per CSV plan, 16 total).
Before the workflow is on the default branch, pushes touching Daily files on
`ci/deepep-daily-nightly-sanitized` or a `ci/deepep-daily-*` branch run `smoke`. To explicitly
validate `full` before the workflow is dispatchable on `main`, push a Daily
change on `ci/deepep-daily-nightly-sanitized` with `[deepep-full]` in the tip commit message.

| Source CSV (`csv/perf`) | Nodes × cards | Placement | Cases |
| --- | ---: | --- | ---: |
| `perf_EIC_nodes2_plan.csv` | 2 × 16 | EIC: same segment | 46 |
| `perf_SHM_multi2rack_nodes4_plan.csv` | 4 × 8 | spread across 2 racks | 54 |
| `perf_SHM_nodes2_plan.csv` | 2 × 8 | same rack | 126 |
| `perf_SHM_nodes4_plan.csv` | 4 × 8 | same rack | 130 |
| `perf_SHM_nodes8_plan.csv` | 8 × 8 | same rack | 106 |
| `perf_SHM_single_node_plan.csv` | 1 × 8 | same rack | 76 |
| `perf_SHM_V2_multi2rack_nodes4_plan.csv` | 4 × 8 | spread across 2 racks | 15 |
| `perf_SHM_V2_nodes2_plan.csv` | 2 × 8 | same rack | 52 |
| `perf_SHM_V2_nodes4_plan.csv` | 4 × 8 | same rack | 40 |
| `perf_SHM_V2_nodes8_plan.csv` | 8 × 8 | same rack | 40 |
| `perf_SHM_V2_single_node_plan.csv` | 1 × 8 | same rack | 44 |
| `perf_SHM_V2_sm_multi2rack_nodes4_plan.csv` | 4 × 8 | spread across 2 racks | 15 |
| `perf_SHM_V2_sm_nodes2_plan.csv` | 2 × 8 | same rack | 40 |
| `perf_SHM_V2_sm_nodes4_plan.csv` | 4 × 8 | same rack | 40 |
| `perf_SHM_V2_sm_nodes8_plan.csv` | 8 × 8 | same rack | 40 |
| `perf_SHM_V2_sm_single_node_plan.csv` | 1 × 8 | same rack | 40 |

The sixteen JSON definitions record the input CSV name and source revision.
The M890P CX8 plans use `M890P_cx8-*.json` filenames and `M890P_cx8` in
case display names. The plan, shard, and case IDs remain stable for NAS
consumers, and the source CSV names, commands, and arguments are unchanged.
The export resolves each CSV's `xtest case` reference using Python AST literals;
it does not import the source test project. It translates the source runner's
`--MODE` marker into `DEEPEP_INTERNODE_TRANSPORT_MODE`, keeps the per-case
`DEEPEP_NUM_MAX_ICN_PEERS` overrides, and maps the test entry points to
`tests/legacy` or `tests/elastic`. The Actions workflow needs neither the source repository nor
xtest. To regenerate or compare against the source checkout:

```sh
python3 -B .github/xtest/daily/export_cases.py /path/to/DeepEP_test_suites
python3 -B .github/xtest/daily/export_cases.py /path/to/DeepEP_test_suites --check
python3 -B .github/xtest/daily/run_cases.py matrix full
python3 -B -m unittest discover -s .github/xtest/daily -p 'test_*.py'
```

Shards contain up to 64 cases. In-rack SHM shards use `same`; only the three
4-node `multi2rack` plans are selected, with `spread` and `rack_count: 2`, in
`full` and `smoke`. Every V2/V2 SM smoke shard runs `test_ep.py` to exercise
`v2.ep.*` metrics end to end through NAS write and read-back. 810E EIC shards
stay in the same ICN segment. Each EIC worker requests and limits
`hugepages-1Gi` to `8Gi` via `cluster-run`. The EIC shard has 48 hours for
scheduling and execution combined; the Actions job allows another 30 minutes
for preparation and cleanup. M890P worker resources and timeouts are unchanged.

`cluster-run` installs the tested wheel on every worker. The master launches
each case on every node with the scheduler-assigned node rank and waits for all
ranks before launching the next case. The test uses the worker image's RDMA stack, not the internal suite's
optional RDMA package upgrade.

The selected source plans use `DeepEPDataCollector` to parse and average
benchmark samples, then hand the result statistics to `ppu.UploadResult`.
This workflow parses each node's log exactly once after all workers finish a
case. It pools matching dispatch/combine, transport, and quantization samples
from the master and all slave nodes before taking the arithmetic mean. A
metric without samples from any expected node is marked incomplete and is not
published as an all-node average. Benchmark or performance collection failure
fails the shard, with the result snapshot retained for diagnostics.

Daily stores its files under `/wl_nas/github/comm/<run_id>-<run_attempt>`
using the CPU runner's existing `/wl_nas` mount. Before allocation,
`stage-selection` creates the run directory and publishes the case selection.
The workflow explicitly mounts only that run directory read-write at
`/mnt/wl_nas/github/comm/<run_id>-<run_attempt>` on every PPU worker; workers
check the mount and the selection before setup. The shared `cluster-run`
action still manages its own source staging and runtime directories. NAS
collectors must be configured to read the new Daily root; older runs are not moved.

Inside the run's NAS directory, `deepep-daily-results/<group>/summary.json`
contains uploadable per-case means, units, sample and node counts, statuses,
and build/definition digests. The runner verifies the NAS report without
printing or publishing performance data in GitHub Actions. No direct QG/ES
upload is performed. Raw benchmark logs are private under
`deepep-daily-raw/<group>/node-XX/`, with node 00 belonging to the master.
Scheduler logs remain separate and private under `deepep-daily/<group>/scheduler/`.

Before scheduling hardware, `stage-selection` freezes the prepared matrix and
its ordered Case identities under
`cache/case-groups/<groups_sha256>/selection.json` on the run/attempt's NAS.
The digest uses the same tree framing as PCCL. The NAS selection binds the
GitHub wheel artifact ID, wheel hash, source commit and each group's definition
hash. It also records each group's topology, suite revision and rack placement.
The hardware runner checks it before starting Cases. The attempt and results
roots permit independent worker UIDs to create shard directories (sticky bit);
summary directories/files are readable by the NAS collector (0755/0644),
while per-node raw logs remain private.

Each shard atomically writes an empty summary and appends one completed Case at
a time, including `groups_sha256`, without rewriting any completed Case. The
final NAS job reconciles exactly the selected IDs, order, counts, and all-node
results for every group and writes `deepep-daily-reconciliation.json` at the
attempt root. GitHub Actions does not publish these files to ES.

## Test wheel publication

Daily and Checkin build and test with the Ubuntu 24.04 / Python 3.12 image
`pytorch:2.14.1-ubuntu24.04-hggcrt3-py312-sdk2.2.2`. After the wheel import
smoke passes, the `main` and `ci/deepep-daily-nightly-sanitized` workflows send the original
Actions wheel ZIP to the same Artifactory uploader as PCCL and set its package
properties (`package_name=deepep`, `package_edition=test`). Checkin dispatches
that check out a PR head do not publish. Hardware tests and NAS/ES results
remain independent of package publication.

The `extra_info` comment records the exact source and dependency versions:
`deepep-<branch>-<sha7>@sail-<sdk>-<build-hash>@pccl-<version>@sailshmem-<version>`.
The SDK identity comes from the build image's `PPU_SDK/release.yaml`; runtime
versions are the packages selected and hash-verified by that run. The package
URL contains the run and attempt to distinguish independent builds and retries.
