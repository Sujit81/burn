# Burn

Burn is a Rust tensor library and deep learning framework for training and inference across multiple
backends. Changes must preserve the public API's semantics across supported devices, dtypes, and
execution modes.

## Start Here

- Read [CONTRIBUTING.md](CONTRIBUTING.md) for contribution policy, change ownership, and review
  expectations.
- Use the [Contributor Book](contributor-book/src/SUMMARY.md) for architecture and development
  workflows, and the [Burn Book](burn-book/src/SUMMARY.md) for user-facing behavior and examples.
- Check API definitions, feature flags, and working examples in this checkout. APIs from an older
  release or another project may not match the code here.

## RACE workflow

The Cloud environment has sufficient hardware for planned RACE CPU development and validation (4 vCPUs and 32 GiB RAM). Use the full effective CPU allocation for parallel runs.

This workflow applies to RACE implementation and tracking. Use [WORKFLOW.yaml](docs/race/WORKFLOW.yaml)
for scope, version pins, roles and stages. Use [tasks.md](docs/race/tasks.md) for delivery order and the feasibility plan for design.
The tracker, defect log, decision ledger, state trail and work log are the canonical YAML records.

- Start or resume with `python3 -B docs/race/workflow.py status`. Use
  `python3 -B docs/race/workflow.py show <ID>` for the requirement, its design links, prerequisites
  and incoming references. Use `brief <ID>` for the focused handoff and source line ranges. Use `list requirements --phase A --status Planned` to narrow the queue.
  Work through requirements sequentially on `dev/01_race`. Agents may work in parallel on disjoint
  subtasks of the current card in this checkout, with at most four subagents concurrently. Use
  [worktree dispatch](docs/race/worktrees.md) only if the user re-enables worktrees.
- Reuse one read-only **`step_analysis`** agent pinned to **`gpt-6.2-sol` xhigh**. Give it the current
  request, revision, requirement, source and evidence pointers, and constraints before each step.
  Send changed evidence back to the same agent. It owns detailed design analysis, test planning,
  defect triage, and draft tracker conclusions. Main owns orchestration, user replies, decisions,
  and evidence checks. This agent counts toward the four-subagent limit.
- Before dispatch, use the analysis handback to verify prerequisites and refresh the brief in
  `docs/race/WORK_LOG.yaml` with current source paths, constraints, acceptance checks, and the
  requested handoff. Keep independent review with a distinct reviewer.
- Before assignment, after material changes, and at each conclusion, brief every participating
  agent on the current revision, card and stage, changed paths, conclusions and evidence, linked
  tracker updates, and the exact next action. Give each role the details relevant to its work.
- Use one source-editing owner per card. With the existing coder assigned, main owns orchestration,
  checks, tracker updates and publication, and routes source fixes back to the coder.
- Reuse **`workflow_docs`**, pinned to **`gpt-6-luna` xhigh**, to maintain the resume guide in
  [dev_workflow.md](dev_workflow.md). Send it each workflow-related change with the revision,
  changed paths, role or environment changes, and relevant tracker IDs. Coordinate guide edits
  before freezing a reviewed candidate or after its publication. Read the live policy and tracker
  when resuming from the guide.
- After each step, update the affected plans, roadmap, and YAML records with verified results,
  status, evidence, defects or decisions, and the next action. Keep the tracker and state trail in
  sync, and refresh the next brief before dispatch. When device execution is deferred, continue
  the remaining source work and CPU checks within the approved scope.
- Follow **IM → Q1/U1/I1 → RV → FX/RV2/Q2/U2/I2 when needed → CL**.
  Record a reason for an inapplicable stage. The main session can implement and run checks.
  For an independent review use a distinct reviewer when authorized and available.
  Delegation pins use `gpt-6.2-sol` (xhigh) for coding, review, and research, and `gpt-6-luna` (low) for routine runs, tests, and training.
  For handoff, record the candidate revision, changed files, checks, defects, deviations,
  decisions needed and exact next commands. Main checks the cited evidence and decides from the
  agent's handback. Send unresolved findings back to `step_analysis` for deeper investigation.
- Capture quality, unit and integration checks with
  `python3 -B docs/race/workflow.py run <ID> <stage> -- <command> [args...]`.
  Use `--release` for RACE Cargo builds, checks, Clippy, and tests. Keep Codex workflow helpers in
  `.codex/scripts/` and executable RACE checks in `race/scripts/`. Run them from the repo checkout
  and include the release profile in briefs for agents that run Cargo.
  Compile all affected backend-gated targets in release, including kernel macro expansions and test
  fixtures, on the host when supported. Use scoped strict Clippy with `--all-targets --no-deps`
  and record device execution separately. See RACEDEF067–069 for the CUDA build findings.
  Use relevant Burn feature/backend commands from the brief. File a linked defect for a failed
  check and triage it before advancing. Main routes every actionable defect found in the current
  cycle through a fix, affected checks, and independent re-review in that cycle before authorizing
  commit or push. Record any remaining verification that needs a deferred device or workload.
- Main makes decisions within the approved scope. Record material choices and rationale in
  `DECISIONS.yaml` and link affected defects, requirements, work cards, and state updates as applicable.
  If unsure, dispatch research to inspect the current code and authoritative online sources, then
  decide from the evidence. Seek user input for changes that require their authority.
  Keep live progress in the trackers and keep secrets, private data, checkpoints, and bulk logs out of commits.
  Archive only reviewed receipts and their cited logs.
- Before closing implementation, review the scoped diff and run
  `python3 -B docs/race/workflow.py check` and `python3 -B docs/race/workflow.py gate <ID>`.
  Report actual checks, unavailable checks, outstanding defects and next work.
  Main briefs a dedicated **`publisher`** pinned to the latest **`gpt-6-luna` xhigh** for each
  validated commit and authorized push. Include the remote and branch, exact reviewed revision and
  fingerprint, paths to stage, gate receipts and tracker changes, and the complete commit subject
  and body. Cover the reason, implementation, checks, results and deferrals. The publisher stages
  explicit paths, reports the commit and remote revision, and avoids destructive Git operations.
  Main independently verifies the push before starting the next step.
  These explicit checks are the workflow entry points. They work without lifecycle hooks or skill loading.

### Agent briefing

The main session assembles and passes briefs explicitly. Share file paths and relevant excerpts.
Use `workflow.py brief <ID>` as input for a full brief, and select only the fields needed for a short brief.

| Role | What to pass | Sources to include |
|---|---|---|
| `step_analysis` | Current request, requirement, card and stage, base/candidate and changed paths, prerequisites, acceptance criteria, constraints, question to resolve, and requested decision evidence. | `workflow.py brief <ID>`, relevant design and current code/tests, linked decisions, defects, and prior evidence. |
| Coder | Full brief with goal, requirement ID and stage, base revision, prerequisite status, allowed paths, acceptance criteria, constraints, exact self-checks and requested handoff. Include prior findings, defect reproducers and relevant decisions. | Requirement from `IMPLEMENTATION_TRACKER.yaml`, linked feasibility-plan sections, relevant code/tests, and applicable entries from `DECISIONS.yaml`, `DEFECTS.yaml` and `WORK_LOG.yaml`. |
| Reviewer | Full brief with requirement and acceptance criteria, candidate revision and scoped diff, test receipts, known defects and intended review focus. Ask for findings with severity, file/line, impact and evidence. | Same requirement and relevant plan sections, candidate diff, and relevant decision, defect and work-log entries. For re-review, include the original findings and fix diff. |
| Researcher | Short brief with the question, scope, target revision or runtime, sources to consult, and requested findings, alternatives, caveats and citations. | Selected plan or source excerpts and the relevant decision or defect ID when it informs the question. |
| Runner | Command-only brief with requirement ID, stage, exact command, working directory, candidate revision, backend/features, timeout, success criteria and expected receipt/log. For established training runs, include config, dataset/checkpoint IDs, seed, device, resource budget and output path. | The command and referenced config or fixture paths, plus an exact defect reproducer for a rerun. |
| `publisher` | Authorized remote/branch, expected source and reviewed fingerprint, explicit paths, exact commit subject and detailed body, and expected verification after the push. | Current gate receipts, tracker conclusion, decision and defect links, and scoped staged diff. |

Use `STATE.yaml` to select work and pass only the relevant status or blocker. For a follow-up, send
the new stage, revision, changed scope, findings or defect IDs, and next command that changed.

### Tracker-ready handback

Each brief names the requirement/card and stage, the acceptance criteria the agent owns, and the
evidence needed for the next tracker update. Require the handback to include:

- **Work log:** role, base/candidate revision, changed paths, and checks with exact commands,
  backend/config, exit/result, and receipt/log paths. State which checks did not run and why.
- **Implementation tracker:** evidence for each criterion in scope, remaining gaps, and proposed
  status. Review includes a verdict and source locations. Research cites sources and labels inferences.
- **Defects and decisions:** defect IDs or repro, severity, expected/observed behavior and impact.
  For a decision or deviation, give the proposed choice, alternatives, rationale, and affected IDs.
- **State and roadmap:** blockers, exact next action/command, next requirement if known, and any
  change to scope, sequencing, or a delivery gate.

A routine runner returns only its requirement/stage, command receipt, result, and any failure or
blocker. The main session checks the evidence and applies tracker updates.

`step_analysis` returns detailed findings with file/line or external sources, viable options and
trade-offs, a proposed sequence with agent scopes and exact checks, and tracker-ready decisions,
defects, risks, and next actions. Identify the analyzed candidate and mark verified facts and
assumptions by acceptance criterion. Record the main session's
accepted conclusions in the work card with links to affected trackers. Reuse the agent for follow-up
analysis throughout the task with the updated revision, changed evidence or scope, and next question.

## Repository Layout

- `crates/burn/`: the public entry point and feature selection for applications.
- `crates/burn-tensor/`, `burn-backend/`, and `burn-dispatch/`: the tensor API, backend contracts,
  and runtime dispatch.
- `crates/burn-core/`, `burn-nn/`, `burn-optim/`, `burn-train/`, and `burn-dataset/`: modules,
  neural network layers, optimization, training, and data handling.
- `crates/burn-cubecl/`: shared CubeCL backend operations and kernels. `burn-cuda/`, `burn-rocm/`,
  `burn-wgpu/`, and `burn-cpu/` select runtimes; `burn-flex/` is the pure-Rust CPU backend.
- `crates/burn-autodiff/`, `burn-fusion/`, `burn-cubecl-fusion/`, `burn-ir/`, and `burn-router/`:
  differentiation, fusion, operation recording, and routing.
- `crates/burn-store/` and `burn-pack/`: model weight storage, import, and the burnpack format.
- `crates/burn-backend-tests/`: shared tensor, autodiff, and fusion test suites.
- `examples/`: runnable applications and examples used by the books.
- `burn-book/` and `contributor-book/`: user and contributor documentation.
- `xtask/`: repository checks, tests, builds, and book tooling.

## Architecture and Changes

For tensor operations, trace the public API through the bridge and dispatch layers to the backend
implementation. Consider the applicable autodiff, IR, fusion, and router paths as well. The
[operation guide](contributor-book/src/guides/adding-a-new-operation-to-burn.md) explains where each
part belongs and which tests it needs. Decorator backends (autodiff, fusion, router, dispatch) fall
back to default decompositions and capability flags unless they override them. Check whether an
inherited default loses required behavior or intended acceleration; some defaults are intentional,
such as fusion keeping `linear` decomposed to preserve downstream fusion.

- Keep changes focused. Separate mechanical moves and renames from behavior changes so the diff can
  be reviewed independently.
- Preserve feature isolation and `no_std` support where the affected crates provide it.
- For backend changes, account for supported layouts, dtypes, and hardware capabilities. State
  unsupported cases explicitly rather than assuming the development machine represents every device.
- Validate user input at the `burn-tensor` API boundary with `check!(TensorCheck::...)`, naming the
  operation and the offending values. Make new backend trait methods required rather than adding
  `unimplemented!()` defaults.
- Derive dtypes and epsilons from the input (`FloatDType::finfo`) instead of hardcoding `f32` or
  `i64`; some devices lack 64-bit integers. Handle quantized inputs and zero-sized dimensions.
- Avoid host synchronization (`into_data`, `into_scalar`) in forward passes, losses, and metrics.
- Update documentation and examples in the same change when behavior or APIs change.
- Record user-visible changes in [burn-book/src/changelog.md](burn-book/src/changelog.md), following
  the [changelog policy](CONTRIBUTING.md#changelog). Keep subject groups stable, alphabetize narrow
  feature subsections within each group, and group extension-specific changes under `Extensions`.
  Keep entries concise and include migration steps for API changes. Update existing entries when
  follow-up work changes them, without reorganizing unrelated entries.

### Backends and Kernels

- `burn-cuda`, `burn-rocm`, `burn-wgpu`, and `burn-cpu` select runtimes for the shared `burn-cubecl`
  backend. Changes to shared operations generally belong in `burn-cubecl`.
- `burn-cubecl` implements Burn's backend operations, using local CubeCL kernels and reusable CubeK
  kernels.
- `burn-fusion` queues operations and coordinates fusion. `burn-cubecl-fusion` implements the fused
  kernels and optimizations, including integration with CubeK matmul and reduction kernels. Consider
  both fused and unfused execution when changing an operation.
- CubeK provides reusable kernel implementations built with CubeCL. CubeCL provides the kernel
  language, compilation, and runtime infrastructure. Some Burn kernels use CubeCL directly.
- Before adding a kernel, check existing Burn and CubeK implementations. Verify APIs against the
  dependency versions used by this checkout.

See the [backend chapter](contributor-book/src/project-architecture/backend.md#kernels-and-fusion)
for kernel integration, a matmul example, and guidance on where changes belong.

## Rust Code

- Use the simplest design that meets the requirements. Look for an existing abstraction before
  adding another representation of the same concept.
- Group code by responsibility and the state it owns. Prefer methods for operations on that state,
  and standard traits such as `From`, `TryFrom`, and `Display` where they fit.
- Keep configuration and serialized data separate from execution machinery.
- Represent meaningful cases with enums and exhaustive matches. Extract substantial branch bodies
  into named operations so the cases remain easy to read.
- Name types and methods for what they hold or do. Use newtypes when mixing up primitive values
  would be a bug, and named fields or builders when positional arguments obscure their meaning.
- Follow the surrounding module layout and visibility conventions. Keep responsibilities focused and
  public APIs small.
- Avoid unnecessary allocations and copies in hot paths. Reuse buffers where appropriate and measure
  performance changes with representative workloads.
- Document public behavior, preconditions, and failure modes. Keep comments concise and explain
  non-obvious decisions or invariants; avoid narrating the implementation or the history of a
  change.

## Validation

Start with checks and tests for the affected crates and backend. Follow the
[testing guide](contributor-book/src/getting-started/testing.md) for shared tensor and autodiff
suites, backend aliases, and fusion configurations. Include regression coverage for bug fixes.

Keep tests focused on behavior introduced or changed by the PR. Each case should catch a distinct
plausible failure, using inputs that distinguish a correct implementation from a plausible wrong
one. Numerical operations need value checks; changes to shapes, metadata, or input validation should
test that behavior directly. Avoid redundant cases, assertions that mirror the implementation, and
unrelated edge cases. Extend existing tests or shared suites (`burn-backend-tests` for behavior
shared across backends) instead of duplicating coverage across layers; test each contract once, at
the layer that owns it. Do not widen visibility or add production code only so tests can reach it.
Prefer a small, discriminating set over exhaustive combinations unless those combinations exercise
different behavior.

Check that dependency updates do not change unrelated entries in `Cargo.lock`.

Use the [release commands](docs/race/WORKFLOW.yaml) for RACE validation. The general repository
validation commands, run from the repository root, are:

```sh
cargo run-checks                       # Repository checks and tests with Flex
cargo run-checks --backend <backend>   # Select another backend for the tests
```

`cargo run-checks` is an alias for `cargo xtask validate`. It includes formatting, typo and
dependency checks, linting, feature and no-std checks, and backend tests. Inspect the resulting diff
because checks may modify files.

Report which checks actually ran and their results. Identify skipped checks and unavailable
hardware. Report failures, and verify their cause before claiming they are unrelated to the change.

## Pull Requests and AI Disclosure

Follow the [contribution policy](CONTRIBUTING.md#ai-assisted-contributions) when using AI tools. The
contributor remains responsible for understanding and validating the submitted changes.

- When preparing or updating a PR, read and use the [PR template](.github/pull_request_template.md).
- Use Conventional Commits for commit messages and PR titles, following the
  [title and commit policy](CONTRIBUTING.md#pr-titles-and-commit-messages), and keep the PR title
  aligned with the final scope of the change.
- Complete its AI Usage section accurately. Describe your involvement in implementation, tests,
  investigation, documentation, the PR description, or review, including whether you assisted with
  specific tasks or carried out most or all of the work autonomously. Explicitly say when you wrote
  the description or created the PR. Do not omit your involvement.
- Describe only usage you know about. Do not guess another contributor's tool usage or claim that a
  human reviewed the changes unless they have confirmed it.
- Keep issue and PR descriptions succinct and focused on the problem and relevant evidence. For PRs,
  include the solution, validation, and relevant limitations; a few sentences plus test results are
  enough for a simple change.
- Edit generated prose for accuracy, relevance, and brevity before submitting it. Avoid large blocks
  of unedited AI prose, repeated summaries of the diff, and unrelated background. In code and review
  comments, give the shortest complete explanation needed rather than a large explanatory block.
- Keep AI disclosure in the PR description. Do not add AI coauthor or generated-by trailers to
  commit messages.
- When writing a review, identify it as agent-generated, give concrete findings with supporting
  evidence, and distinguish confirmed problems from questions or uncertainty. Maintainers make the
  final review and merge decisions.

Keep this file aligned with the code and contribution policy. Put detailed procedures in the
contributor documentation and link to them here. Copilot code review reads this file together with
[.github/copilot-instructions.md](.github/copilot-instructions.md) and the path-specific files in
`.github/instructions/`.
