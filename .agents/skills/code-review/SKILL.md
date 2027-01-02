---
name: code-review
description: Review DeepEP changes for correctness, synchronization, memory safety, HGGC kernel behavior, performance, testing, and upstream-style consistency. Use when asked to review a change, commit, patch, or pull request, or when invoking /code-review. Report only issues introduced by the selected change; do not implement fixes.
---

# DeepEP Change-Scoped Code Review

Perform an evidence-based review. Preserve correct communication, forward progress, asynchronous safety, and supported API behavior. Produce a report only; do not edit, stage, commit, amend, push, or submit review comments externally.

## 1. Select the Review Scope

1. Honor an explicitly requested commit, range, patch, staged-only scope, or pull-request base. Do not silently substitute HEAD or include unrelated local changes.
2. Otherwise inspect `git status --short` and `git diff HEAD --stat`, then assemble one local scope:
   - Include tracked staged and unstaged changes together with `git diff HEAD`.
   - Also include relevant untracked source/test files reported by status; read them as additions without staging them. Do not expose secrets or include generated artifacts accidentally.
   - Review this combined local scope when nonempty. Only when it is empty, review HEAD with `git show --format= --first-parent HEAD`; use its first-parent diff for a merge commit.
3. Stop if the selected scope contains no changes. State the chosen revision/range and number of files before reporting findings.
4. For a branch review, inspect the complete merge-base-to-HEAD diff and all included commits, not just the latest commit.

## 2. Establish Context and Evidence

- Read the full diff and complete changed files from the selected snapshot: working tree, index, or target revision. Do not mix in changes outside the review scope.
- Check relevant helpers, callers, layouts, launchers, and tests from the same snapshot; consult the base revision for removals. Identify the execution path, HGGC build mode, architecture, provider, and topology before applying rules.
- Report only issues introduced or exposed by the change. Give a verified changed-line location, trigger, impact, and actionable fix; identify commit-message issues by commit hash and field.
- Verify existing synchronization before flagging a missing fence or wait. Keep proven defects, measured regressions, style advice, and unresolved questions distinct; do not claim validation that was not performed.

## 3. Categorized Review Rules

Evaluate every category, applying only checks relevant to the diff. Prioritize incorrect results, hangs, memory corruption, and unsupported launches over performance and style.

### 3.1 Communication Semantics and Routing

**Participants and topology**
- Preserve collective phase order and matching participation across ranks, channels, warp roles, and send/receive launches. Check empty inputs and ranks with no assigned experts.
- Keep rank, scaleup-rank, scaleout-rank, node, rail, expert, and channel indexes distinct. Verify divisions, topology assumptions, and peer translations against the actual communicator.
- Match Gin team tags to the operation's peer domain: `pcclTeamTagLsa` for LSA scaleup peers, `pcclTeamTagRail` for rail peers, and `pcclTeamTagWorld` for world-scoped operations. Do not equate physical NVLink reachability with every operation's logical team.
- Preserve `comm::gpu_barrier` template arguments, dispatch/combine tags, participant counts, and storage ownership. Do not reuse a barrier tag while another phase can still observe it.

**Dispatch/combine contracts**
- Preserve token provenance, expert ownership, routing indexes, top-k weights, and the metadata consumed by combine. Verify `EPHandle`, `token_metadata_at_forward`, and channel-linked-list contracts together.
- Keep ordinary rank-compacted payloads distinct from expanded per-expert contributions. Do not rank-deduplicate expanded inputs when multiple reduction is disabled.
- Apply rank layout only when `use_rank_layout` permits it: multiple reduction enabled and rank count fitting within top-k. Preserve top-k-slot addressing otherwise, including local-bypass selection of the highest valid top-k lane.
- Select the final output before direct reduction/forwarding: local bypass writes the receive slot; remote forwarding prepares a local RDMA send slot. Do not write a remote peer pointer as though it were local staging.
- Keep hidden data and optional weights in the same destination. Fetch ordinary weights from the matching source slot without accidentally reducing them; perform collective weight-source exchanges before per-lane validity branches.

### 3.2 Synchronization, Publication, and Forward Progress

**Happens-before and completion**
- Trace initialization and payload/metadata writes through writer handoff, asynchronous-copy completion, required proxy/transport fences, signal publication, receiver acquire, consumption, and eventual slot reuse.
- Distinguish ordering from completion. A fence, warp barrier, release store, or locally completed put does not automatically drain remote operations; use the existing transport completion contract before clearing or freeing communication storage.
- Match acquire/release scope to the participants. Verify cross-device/rank visibility through the actual helper/provider; do not impose system scope on purely CTA-local state.
- Do not substitute ordinary or read-only cached loads for visibility-sensitive polling. Treat `volatile` and `__syncwarp()` as insufficient replacements for the required publication semantics.
- Join all payload and weight writers before recording pending-token state or publishing its tail. Preserve common flush synchronization and the final pending-token flush.
- Preserve SailSHMEM fencing when bypassing RDMA payload copies if it still orders credits, head updates, or other outstanding traffic.

**Progress, barriers, and reuse**
- Match participants and arrival counts for CTA, named, grid, and inter-rank barriers. Check early returns, role-specific branches, split SEND/RECV execution, and circular waits between producers and forwarders.
- For software grid synchronization, verify launch residency/cooperative-launch guarantees; a waiting resident block must not prevent an unscheduled producer from running.
- Inspect `timeout_while` predicate semantics, exit conditions, and diagnostics. Preserve useful rank/channel/token context; do not use longer timeouts to conceal a progress defect.
- Before resetting counters or alternating buffers, prove previous updates have completed and that all consumers see the reset. Moving LL receive-count clears earlier must cover every expert before the retained grid barrier and remain valid for zero tokens and repeated reuse.
- Check cleanup addresses across shape changes. A stable signaling region for fixed expert count does not prove safety for arbitrary expert-count or mode changes.
- When removing a wait, identify exactly which dependency disappeared or is satisfied elsewhere. Preserve asynchronous architecture paths even when ordinary-store or synchronous fallback paths need no equivalent wait.

### 3.3 Memory Bounds, Alignment, and Layout

**Arithmetic and access bounds**
- Widen operands before multiplying token counts, hidden dimensions, ranks, strides, and element sizes. Check byte/element conversions, signedness, narrowing, remainder coverage, and shift ranges.
- Guard the memory access itself, not only its subsequent use. Validate runtime top-k loads, source-slot indexes, destination arrays, empty masks, and partial chunks; initialize inactive contributions where they are consumed.
- Check capacities against launch geometry, simultaneous in-flight slots, and deduplicated destinations, not just total allocation size or an assumed topology maximum.
- Validate `BufferLayout` and `WorkspaceLayout` limits against supported ranks, experts, channels, SMs, and tokens. Do not extend a limit without tracing allocation and indexing users.
- Prove alignment for each effective base-plus-offset address and stride used by vector loads/stores, casts, TMA, or remote bulk instructions. Distinguish instruction alignment from transfer width and layout padding.

**Payload and shared-memory layouts**
- Keep field offsets, logical payload bytes, allocated slot stride, transfer footprint, and mbarrier location distinct. Update host sizing, sender, receiver, and all layout consumers consistently.
- For padded dispatch tails, preserve scale/metadata field offsets, include padding in token size, and place the mbarrier after the padded tail. Do not silently change combine payload layout.
- For fixed-width bulk stores, own the entire destination footprint even when the logical tail is shorter. Guard shared reads and zero-fill required excess in registers instead of reading into the mbarrier or another slot.
- Preserve fast-path eligibility and fallback coverage: full-ICN FP8 fixed-512-byte tails and hybrid 128-byte-plane tails have different predicates. A 512-byte write is not a universal 512-byte address-alignment rule.
- Do not interpret padding or uninitialized scratch as valid metadata or reduction inputs. Even semantically unused transferred bytes must lie within live, accessible allocations.
- Recompute dynamic shared memory from every selected role and branch, including alignment, staging buffers, barriers, and aliasing. Set it to zero only when all dynamic-staging accesses and unnecessary barrier initialization are removed.
- Before overlapping shared-memory regions or reusing a staging slot, prove both completion of asynchronous writers and completion of readers. Distinguish dynamic shared memory from compiler-generated static shared memory.

### 3.4 HGGC Kernel Execution and Asynchronous Data Movement

**Indexing and warp/CTA collectives**
- Derive thread, lane, warp, role, channel, and block indexes from the actual launch. Do not treat `gridDim.x` as a rank count or assume it is independent of launch tuning.
- Match `__shfl_sync`, `__ballot_sync`, votes, and `__syncwarp` masks to participating live lanes; ensure shuffled source lanes are valid. Check early exits and reconvergence instead of banning all conditionally executed warp collectives.
- Require every live lane named in a collective mask to execute the compatible operation with the same mask. Full-mask helpers must still be called by lanes with null destinations; filter destination validity inside the helper.
- Require all intended CTA participants to reach the same `__syncthreads`; use named barriers only with their verified subset and count. Do not apply full-CTA rules blindly to intentional warp-role barriers.
- Preserve warp-uniform sources/self-rank identity where bulk helpers require them, and shuffle both halves of 64-bit pointers correctly.
- Preserve PPU bulk register-plane mapping: component `c` corresponds to word `lane + 32*c`. Lane-linear `uint4` loads are not interchangeable with bulk loads/stores; use matching mappings for reduction input and output.

**TMA, async copy, and staged reductions**
- Inspect the architecture-specific implementations of `tma_store_fence`, `tma_store_wait`, and bulk-copy helpers. A fallback named "wait" may implement a thread fence rather than an asynchronous engine wait.
- Validate mbarrier initialization, arrival count, expected transaction bytes, phase flips, visibility, and reuse. Pair TMA store issue with the required fence/commit/wait protocol before consuming results or recycling its source.
- Preserve async-copy group commit/wait rules and first-consumer waits after deferred prefetch. On per-thread fallback copies, each issuer must wait for its own operations before the retained warp handoff.
- For pipelined AIU/TMA reductions, verify priming, stage indexes, wait-group depth, final drain, partial batches, completion-before-read, and readers-finished-before-reuse.
- Treat eight AIU staging ranks as batch capacity, not a top-k/rank limit. Retain complete participation metadata and reduction coverage beyond one batch.
- Preserve architecture-specific descriptor operand order, dimensions, strides, shared-address conversion, and inline-assembly constraints/memory clobbers.

**Launch and memory-access contracts**
- Match runtime block/grid sizes to template assumptions, role boundaries, and `__launch_bounds__`. A warp-multiple block size is required only when the kernel's algorithm requires full warps, not by HGGC universally.
- Check dynamic shared-memory limits, required opt-in attributes, cooperative launch support, occupancy, and zero-work behavior; do not submit an illegal zero-sized grid.
- Verify coalescing and shared-bank behavior from actual addresses, dtype, stride, and architecture. Do not require padding merely because an array length is a multiple of 32.
- Verify `const`/`__restrict__` and read-only-cache assumptions against real aliasing and mutation. Do not prescribe `__ldg` for every read-only load or use it for concurrently updated metadata.
- Preserve asynchronous launch-error checking through existing wrappers; establish completion only where callers consume results. Avoid adding device-wide synchronization as a correctness shortcut.

### 3.5 Reduction and Numerical Correctness

- Preserve the mathematical contribution set, bias handling, routing weights, and invalid-slot behavior for ordinary, expanded, weighted, and unweighted combine paths.
- Distinguish compile-time slot capacity from runtime valid-source count. Single-slot specializations must not evaluate nonexistent second/third elements; invalid bulk sources must contribute zero without issuing a load.
- Keep valid source slots compacted when termination depends on the first invalid slot. Treat expected top-k as an optimization hint, not permission to omit additional valid sources.
- Verify hidden, scale-factor, and metadata dtypes agree across quantization, transport, dequantization, and Python bindings. Cover supported FP8/INT8/MXFP4 formats, quantization-group sizes, and row/column-major scale layouts without inventing unsupported combinations.
- Preserve scale interpretation, clipping/rounding, and zero/extreme-input behavior according to the API contract. Do not change tolerances to conceal missing contributions or incorrect routing.
- Match accumulation precision and order to the chosen path. Two-source BF16 addition and general FP32 accumulation can intentionally round differently; justify changed error bounds rather than mandating FP32 everywhere.
- For batched AIU accumulation, preserve rank order and FP32 accumulation across batches before final conversion. Keep synchronous RDMA receiver/bias semantics separate from forwarder acceleration.
- Preserve explicitly supported deterministic/non-deterministic behavior, including atomic slot assignment and reduction ordering. Do not claim bitwise determinism from floating-point atomics.
- Verify exact-width metadata/weight writes; widening a four-byte weight store must not overwrite neighboring fields.

### 3.6 Transport Providers, QPs, Registration, and Counters

**Queues and transport completion**
- Match `get_qp_mode` indexes/sharing modes and QP capacity to the actual warp/channel layout. Check hybrid scaleout channels and LL local-expert/QP requirements in the selected implementation.
- Keep LL payload and terminal notification on the same selected QP when its ordering contract requires it. Close Gin/RDMA request aggregation at chunk boundaries and final/partial batches; do not leave terminal send publication pending.
- Preserve provider-specific WQE indexes, CQ consumption, doorbells, credits, and slot reuse. Check shared doorbell addresses before assuming independent lane submissions.
- For EIC, retain required endpoint completion processing and acquire of the terminal flag before data consumption/progress publication. Do not confuse safely deferred receive-credit doorbells with unflushed terminal sends.
- Select exact-QP operations from initialized QP paths; use uniform specialization only after validating uniformity, and retain per-QP dispatch for mixed paths. Do not replace this with global provider identity.
- Validate selected-device and GPU-resident-queue assumptions for the LL path. Framework-level multi-NIC support does not establish multiple selected RDMA devices per PE in every kernel; reject unsupported layouts before launch.
- Budget aggregate QP/CQ resources for the intended cluster scale, not only one rank. Do not promote a historical tuned QP count into a universal hardware limit.

**Registration and wire counters**
- Verify Gin symmetric offsets/pointers belong to the registered PCCL window and that DMA pointers, local/remote keys, translations, offsets, and lifetimes cover the full transfer.
- Split transfers at both local and remote MR boundaries using actual allocation offsets and runtime registration granularity. Bound segment counts before warp shuffles and WQE reservation; assert complete coverage before submission.
- Preserve constant-table coverage checks outside the validated uniform EIC LL path that supports global lkey lookup. Do not generalize that exception to MLX5, TROCE, or mixed paths.
- Preserve normal-counter codecs: EIC uses its absolute split representation, TROCE absolute SET, and MLX5/default incremental ADD. Keep absolute progress distinct from the submitted delta.
- Preserve EIC head-max/tail-min decoding and required acquire loads. Cached monotonic progress supplements visibility reads; do not impose EIC-specific cache clamps on native-counter providers.
- Distinguish cumulative progress from LL terminal flags. An LL SET abstraction may use provider-specific ADD-from-zero or WRITE_IMM; validate initialization, single-writer assumptions, epochs, and zero-token terminal encoding.
- Do not infer hardware atomic width from the storage type alone. Preserve provider protocol configuration before device initialization and match it to the receiver codec.

### 3.7 Python/API Contracts, Streams, and Resource Lifetime

- Validate public tensor device, dtype, shape, stride/contiguity, optional arguments, and topology-dependent dimensions at the established API boundary. Do not duplicate guarantees already enforced by callers.
- Preserve dispatch/combine return types, handle contents, completion semantics, configuration defaults, and environment-variable meaning. Report actual compatibility breaks, not hypothetical future versioning requirements.
- Carry weight presence and other specializations consistently through Python, host arguments, template generation, cache keys, and device branches. Reject unsupported configurations before launch.
- Establish compute/communication-stream dependencies through existing event/stream mechanisms. Preserve `EventOverlap`, completion-hook behavior, and ownership of inputs, outputs, handles, and intermediate buffers until all asynchronous users finish.
- Treat borrowed `from_blob` tensors and views as non-owning unless another object retains the allocation. Do not let stack arguments, temporary arrays, or Python references disappear while submitted work still accesses them.
- Preserve graph capture/replay safety, including allocation/event behavior, stable descriptors, and reusable state. Do not insert capture-unsafe host synchronization into a supported path.
- Pair AGRS session creation/destruction and honor `num_max_all_gathers_per_session`. Verify engram storage bounds and PP prev/next double-buffer offsets and phase selection when those paths change.
- Follow existing ownership conventions and matching allocation/free domains. Cover partially successful initialization and dependency-ordered cleanup without requiring an unrelated RAII conversion.
- Complete outstanding work before closing peer mappings, freeing local/backend resources, finalizing communication, and destroying the process group. Keep collective destruction explicit; do not depend on Python finalization order.
- Respect deliberately process-lifetime SailSHMEM-registered JIT libraries, but release a newly loaded library after failed registration. Distinguish intended lifetime from a newly introduced leak.

### 3.8 Hot-Path Performance and Specialization

- Avoid new per-token/per-chunk allocation, registration, host round trips, logging, heavyweight initialization, and redundant packing/staging copies. Evaluate added launches and synchronization against their actual benefit.
- Preserve overlap among producers, scaleout senders, forwarders, and receivers. Do not serialize independent channels or drain all streams to simplify local control flow.
- Prefer existing host-selected/template specialization for invariant choices such as weight presence, local versus remote stores, and eligible bulk/reduction paths. Balance saved device work against JIT/cache growth and compile cost.
- Reuse invariant shared tails in registers across destination iteration when safe, selecting bulk widths from the remaining transfer length. Assess register pressure and preserve irregular-hidden/tail fallback paths.
- Keep direct-forwarding destinations and weight sources prepared once where useful. Remove unused forwarding exchanges/fields only while preserving payload stride, transfer length, and ownership contracts.
- Tune unrolling from vector length, warp width, layout, and topology. Verify divisibility/remainders; a maximum factor of eight can select seven for BF16 H7168, and legacy copying above eight local ranks can favor unroll one.
- Assess registers, spills, local arrays, instruction-cache growth, shared memory, occupancy, and launch bounds together. Larger unroll, more stages, or more SMs are not automatically faster.
- Centralize eligibility decisions shared by launchers and kernels. Keep copy and reduction tuning independent where their helpers have different constraints.
- Choose TMA, ordinary stores, remote bulk copies, or Gin using actual architecture/workload evidence. Do not assume TMA, forced inlining, read-only-cache intrinsics, or another staging layer is always superior.
- Check downstream effects of dispatch-only changes, including FP8/BF16-preceded combine, weighted/unweighted paths, multiple reduction on/off, and repeated buffer reuse. Do not dismiss a measured regression merely because that kernel's source is unchanged.

### 3.9 C++ Safety, Error Handling, and HGGC/PPU Portability

**Host/device safety and errors**
- Follow the subsystem's existing `EP_STATIC_ASSERT`, host/device/unified assertions, exception types, and HGGC check wrappers. Do not replace diagnostic device assertions with bare traps.
- Check critical runtime, driver, transport, registration, and JIT-loader return values according to their actual interfaces. Preserve the original failure and clean up partially acquired resources.
- Keep failure paths consistent with collective participation and existing abort/timeout mechanisms; do not leave peers waiting for an unreachable notification.
- Check initialization on every branch, signed/unsigned conversions, pointer aliasing/alignment, object lifetime, bit operations, and header-definition linkage. Do not prescribe C++20 facilities when the selected build has an older baseline.
- Match constness and ownership to actual use. Preserve established casts and explicit resource management when valid; avoid style-driven rewrites unrelated to a changed defect.
- Keep multi-statement macros safe as one statement, parenthesize arguments appropriately, and avoid unintended repeated evaluation or hidden control-flow changes.

**Backend/build selection**
- Distinguish native HGGC builds from compatibility-mode builds: compiler/API family, feature guards, headers, link libraries, architecture mappings, packaging, and JIT loading must agree.
- Select SailSHMEM headers for the actual HGGC compiler/API family; do not mix compatibility-facing and native headers indiscriminately.
- Keep host JIT eligibility consistent with device guards. Native PPU AIU support at arch100/150 is distinct from asynchronous TMA selection above150; compatibility capability numbers are not proof of native hardware instruction support.
- Query the current device when choosing capabilities; avoid a process-global cached choice that can select another device's instruction path.
- Preserve unsupported-configuration assertions or established fallbacks. Verify all advertised specializations compile and that host/device dual-use helpers avoid backend-only intrinsics on the wrong side.
- Prefer supported native intrinsics over superficially equivalent emulated assembly when warranted. Preserve empty-mask results and operand preconditions when replacing instructions such as `bfind` with `__clz`.
- Publish JIT/cache/conversion outputs only after complete success. Preserve staged conversion, rollback, and incomplete-output detection; retries of RDC compilation must isolate intermediates and repeat the whole compile/device-link transaction when needed.
- Review build, dependency, packaging, or CI rules only when the diff changes their behavior. Check supported HGGC targets and runtime JIT dependencies separately. Require only the compiler and toolkit dependencies needed by the selected target.

### 3.10 Official DeepEP Style, Naming, and Maintainability

- Use four-space indentation and surrounding DeepEP brace/continuation style. Preserve legitimate single-statement unbraced branches and established long-line formatting; do not invent a column limit.
- Use `snake_case` for functions, variables, and members; PascalCase for project classes/structs; `kPascalCase` for established non-type template parameters/named constants; uppercase names for macros. Preserve lowercase type-template names such as `dtype_t`, external types, and legitimate local `constexpr` naming.
- Keep byte counts, element counts, ranks, experts, slots, offsets, phases, and channels distinguishable in names. Use clear English without pinyin or meaningless abbreviations; retain conventional short loop/lane indexes.
- Match the subsystem's namespace structure, such as `deep_ep::elastic::comm`, `layout`, `ptx`, or legacy namespaces. Preserve intentional global exceptions/bindings; do not require every declaration to be namespaced or add broad namespace imports.
- Match include grouping, quoted/angle-bracket usage, guards, and spacing to the modified file. Do not impose one PCCL-first or alphabetic include order across legacy and elastic modules.
- Keep elastic device implementations under `deep_ep/include/deep_ep/impls/` and elastic host launchers under `csrc/kernels/elastic/`. Follow existing legacy placement rather than migrating unrelated code.
- Follow elastic `jit::LaunchRuntime<Self>`/`Args`/`generate_impl`/`launch_impl` conventions for comparable new launchers. Preserve legacy checked launch/switch-template patterns where that subsystem uses them.
- Match Python annotations, four-space indentation, multiline signatures, quoting, and existing `Arguments`/`Returns`/`Attributes` docstring conventions. Preserve useful tooling directives unless the change makes them obsolete.
- Add only concise English comments explaining non-obvious ordering, ownership, topology, or hardware constraints; keep existing explanations accurate. Do not demand comments that merely restate code.
- Preserve applicable licenses and third-party notices. Do not perform unrelated renaming, formatting, container replacement, or abstraction work.
- Classify cosmetic deviations as Minor/Nit unless they demonstrably cause a functional or maintenance defect. Treat surrounding-code consistency as evidence, not an excuse to repeat a newly introduced bug.

### 3.11 Tests, Stress Coverage, and Measurement Integrity

**Targeted functional coverage**
- Use the affected tests: elastic EP in `tests/elastic/test_ep.py`; AGRS/barrier/engram/PP in their corresponding `tests/elastic/test_*.py`; legacy intranode/internode/LL in `tests/legacy/test_*.py`. Check mode enumeration and generated-template coverage where relevant.
- Cover changed boundaries: zero tokens, empty experts, partial chunks, one source, more than one staging batch, supported large rank counts, irregular/divisible hidden sizes, tail widths, top-k, and unsupported configurations.
- Exercise weighted/unweighted, ordinary/expanded, deterministic/non-deterministic, multiple reduction on/off, cached/uncached dispatch, dtype combinations, bypass/forwarding, and split/combined launch paths affected by the patch.
- For synchronization/layout changes, require repeated reuse and multi-rank stress capable of detecting hangs, stale flags, dropped contributions, and corruption. Include relevant topology/provider/architecture fallbacks rather than only the optimized case.
- Use full-rank correctness checks plus provenance/routing/weight audits when changing communication payloads. Aggregate sums alone can hide permutations, duplication, or missing contributions.
- Match reference arithmetic to kernel accumulation and BF16 rounding; rank-coded EP64 sums can exceed BF16's exact integer range. Do not loosen tolerances indiscriminately.
- Reduce reference-memory peaks with chunked generation/validation while preserving full coverage, accumulation order, invalid-assignment handling, and wide seed arithmetic. Release per-iteration tensors/argument dictionaries; keep cleanup outside timed work.
- Use real hardware and multi-rank paths for kernel/transport claims. CPU-only tests are appropriate for parsers, configuration, and tooling, but mocks, compile-only checks, and bypass runs do not prove communication or combine numerical correctness.
- Test relevant failure/partial-initialization and graph/capture behavior when changed. If hardware or fault-injection coverage is unavailable, state the concrete gap rather than inventing results or unrelated test requirements.

**Profiling and performance evidence**
- Parse supported profiler units (`us`, `ms`, `s`) without dropping slow cases: match longer suffixes first, remove only the matched suffix, reject unsupported tokens, and preserve each helper's return ordering/aggregation contract.
- Report baseline/candidate revisions, provider/SDK, topology and communication groups, dtype/shape, SM/channel/QP settings, publication intervals, unroll/stage choices, JIT cache state, warmup, repetitions, and actual correctness coverage.
- Define timing boundaries and bandwidth numerator: main-kernel versus end-to-end latency; logical versus physical bytes; local traffic inclusion; padding exclusion/inclusion. Do not present logical scaleout bandwidth as measured NIC wire bandwidth.
- Check rank launch synchronization, capture/profiler effects, and all-rank completion. Separate compilation, host models, converted builds, native execution, bypass timing, and full correctness validation.
- Preserve repeated-run regressions and unconfirmed causes alongside gains. Do not substitute intermediate-version or series-level results for an isolated A/B measurement of the reviewed revision.

### 3.12 Commit Metadata and Change Description

- Apply this category only when reviewing committed changes or an explicitly supplied commit message; skip it for ordinary uncommitted diffs.
- Inspect each included contribution commit and the applicable repository contribution instructions. Do not treat imported upstream history or merge-generated messages as newly authored contribution commits.
- For this repository's GitHub contribution workflow, check a nonempty imperative title, a blank title/body separator, a body that explains the problem, solution, and relevant limitations, an author-matching DCO sign-off, and no AI tool attribution in `Co-authored-by` or `Signed-off-by`. A type prefix (`feat`, `fix`, `docs`, `test`, `refactor`, `perf`, or `chore`) is recommended, not required.
- Accept real, relevant issue references as `Refs #123`, `Closes #123`, `Fixes #123`, their cross-repository equivalents such as `Refs owner/repo#123`, or full GitHub issue URLs. Use `Refs` for related or partial work; `Closes`/`Fixes` require resolution and intended closure. Do not reject a documented reference form merely because it differs from an example.
- Preserve existing sign-off and co-author trailers. Require additional trailers only when the applicable workflow explicitly mandates them; do not invent identities, issue IDs, certifications, or test results.
- Check that the description explains changed behavior, constraints, compatibility impact, and performance evidence accurately. Keep formatting/metadata findings distinct from code-correctness defects; do not automatically label every missing optional trailer Major.
- Suggest the necessary message correction without executing or defaulting to amend, force push, or review submission.

## 4. Report Findings

Start with the scope statement. Omit empty severity sections and avoid duplicate findings for the same root cause.

- **Blocker:** A supported path can produce wrong results, corrupt memory, hang, violate required visibility/lifetime, or fail to build/launch.
- **Major:** A demonstrated material performance regression, significant API/error-handling defect, or high-risk validation gap needs correction before acceptance.
- **Minor:** A localized maintainability, documentation, or lower-risk test deficiency should be corrected.
- **Nit:** Optional cosmetic advice; do not imply a merge blocker.
- **Questions:** Unresolved assumptions that require clarification after inspecting available code; do not present speculation as a proven defect.

Use verified `file:line` locations for source findings and `<commit-hash> subject/body/trailer` for commit-message findings. Make local source references clickable when supported. Include the triggering condition and impact, not a narration of what the code already does.

```text
Reviewing <N> files in <range>: <subject or uncommitted changes>.

## Blocker
- <file:line> — <trigger and violated invariant>; <observable impact>.
  Fix: <smallest actionable correction>.

## Questions
- <file:line> — <specific unresolved contract and evidence needed>.

## Verdict
<Ready for acceptance, needs changes, or cannot conclude because of a stated gap>.
Validation: <checks actually performed and concrete unavailable coverage>.
```

If no findings exist, say `No issues found in the reviewed change.` and briefly identify the checked paths and validation limitations. Do not claim hardware correctness or unconditional merge readiness from source inspection alone.

## 5. Review Discipline

- Stay within the selected change; do not report unrelated historical bugs or request opportunistic cleanup, redesign, or tests for untouched features.
- Keep the review read-only. Run only appropriate authorized validation; do not alter repository settings, permissions, CI, dependencies, or shared infrastructure to make checks pass.
- Prefer a small, specific fix that preserves existing contracts. Do not prescribe blanket fences, synchronization, cache intrinsics, new fallbacks, abstractions, or language upgrades without a demonstrated need.
- Disclose missing references, unavailable upstream access, unsupported test environments, and uncertain benchmark evidence. A historical commit message is not proof that its final patch or the current candidate received the claimed coverage.
