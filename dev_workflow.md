# RACE workflow resume guide

## Purpose and authority

This file is a navigable handoff for the next main session working on RACE in this checkout. It records where to resume, what the explicit workflow tools check, which paths produce and consume evidence, who owns each decision, and how to recover the common failure cases. It is a derived guide. The live policy in [AGENTS.md](AGENTS.md) and [docs/race/WORKFLOW.yaml](docs/race/WORKFLOW.yaml), plus the canonical records linked from that policy, govern the work. Re-read those files and the current Git state on every resume because this guide can lag them.

The main session owns scope decisions, user replies, record updates, evidence checks and publication approval. This guide does not authorize a card, a device run, a policy change, a commit or a push. The `workflow_docs` role maintains the guide when workflow, role, environment, CLI or configuration facts change. Main reviews the result and retains publication authority. Decision [RACEDEC057](docs/race/DECISIONS.yaml) records this maintenance rule.

## Live checkpoint

The original guide audit started from `98a5c41327bfd6816199afc722f94db4f93e691c`. The guide and RACEDEC057 were published at `30b80adb9c8c36166b21127a9bbbce542099d8e9` and main verified the remote. This versioned refresh is based on published `dev/01_race` revision `155556a2d90dd3e8b3b84f479024664752db1246`, with current state through RACEST163. The initial audit and J06/J07/J08 results remain historical evidence. Read live status and the active brief before resuming because this snapshot does not track later card progress.

At this snapshot, [RACEJ06](docs/race/IMPLEMENTATION_TRACKER.yaml), [RACEJ07](docs/race/IMPLEMENTATION_TRACKER.yaml) and [RACEJ08](docs/race/IMPLEMENTATION_TRACKER.yaml) are Verified. [RACEJ09](docs/race/IMPLEMENTATION_TRACKER.yaml) is In progress under [RACEW053](docs/race/WORK_LOG.yaml), opened by RACEST163. No second card is ready. RACEH04 remains Deferred. RACEDEF054 is Open for device qualification, RACEDEF060–061 are Fixed pending device verification, and RACEDEF075 tracks the active Flex-input behavior. Read current status and brief RACEJ09 before continuing.

J06's host validation is recorded in [HOST_VALIDATION.yaml](docs/race/evidence/RACEJ06/HOST_VALIDATION.yaml), including the passing CUDA-feature suite and CLI integration. J07 verified the shared carry kernel with a real CubeCL CPU launch. Neither result claims CUDA device execution. J08 restored the standalone optimizer no-default build and is Verified. J09 now follows [RACEDEC063](docs/race/DECISIONS.yaml): the explicit public CUDA forward operator accepts homogeneous plain FP32 Flex inputs, validates them and the logical upload budget before checked CUDA device-zero placement, then returns CUDA-resident outputs. The CUDA-resident internal cache path remains strict. Mixed devices and autodiff inputs remain invalid. Current J09 host validation checks admission, ordering and typed device-unavailable handling. Actual CUDA staging parity still requires a CUDA device. RACEDEC061's advance notice before performance work remains in force. Continue correctness work without starting performance measurement.

## Resume checklist

Run these discovery commands from the repository root after checking the current shell and branch. They are recipes for the next main session, not commands executed by this documentation task.

```sh
cd /workspace/burn
git status --short --branch
git rev-parse HEAD
python3 -B docs/race/workflow.py status
python3 -B docs/race/workflow.py check
python3 -B docs/race/workflow.py list requirements --status Planned
python3 -B docs/race/workflow.py list decisions --status Proposed
python3 -B docs/race/workflow.py list defects
```

Then read the current [workflow policy](docs/race/WORKFLOW.yaml), [state](docs/race/STATE.yaml), [implementation tracker](docs/race/IMPLEMENTATION_TRACKER.yaml), [work log](docs/race/WORK_LOG.yaml), [decisions](docs/race/DECISIONS.yaml), [defects](docs/race/DEFECTS.yaml) and [roadmap](docs/race/tasks.md). Use `show <ID>` and `brief <requirement-ID>` for the active or next requirement, and inspect its exact prerequisites, acceptance, scope, evidence and decision links. At this snapshot RACEJ09 is active and no second card is ready. Resume W053 from its latest receipt and current fingerprint. Do not open overlapping work or infer future eligibility from `tasks.md` alone.

Use these read-only queries to inspect the current J07 card and the completed J06 host-validation trail.

```sh
python3 -B docs/race/workflow.py show RACEJ09
python3 -B docs/race/workflow.py brief RACEJ09
python3 -B docs/race/workflow.py show RACEJ06
python3 -B docs/race/workflow.py brief RACEJ06
python3 -B docs/race/workflow.py list requirements --phase J
python3 -B docs/race/workflow.py list cards
```

The checked-in RACE release policy asks for Python 3.11 or newer with PyYAML, `cargo +stable`, release-profile Cargo checks and the full effective CPU allocation. This audit shell had Python 3.12.14 and PyYAML 6.0.3, a 4 CPU cgroup quota and 32 GiB memory. Rust shims were absent from its initial `PATH`, while the shared workspace toolchain was present at `/workspace/.burn-toolchain`. Setting `CARGO_HOME=/workspace/.burn-toolchain/cargo`, `RUSTUP_HOME=/workspace/.burn-toolchain/rustup` and prepending `/workspace/.burn-toolchain/cargo/bin` exposed stable Rust 1.100.1. The release commands below are saved recipes from repository evidence, not claims that this shell executed them. RACE checks use `--locked` and, where the receipt calls for it, `--offline`.

If the current Cloud shell has lost the shims from `PATH`, restore them only when these shared-workspace paths exist. This only changes the current shell environment.

```sh
if [ -x /workspace/.burn-toolchain/cargo/bin/rustup ] && [ -d /workspace/.burn-toolchain/rustup ]; then
  export CARGO_HOME=/workspace/.burn-toolchain/cargo
  export RUSTUP_HOME=/workspace/.burn-toolchain/rustup
  export PATH=/workspace/.burn-toolchain/cargo/bin:$PATH
  rustup toolchain list
  rustc +stable --version
  cargo +stable --version
fi
```

## Contents

- [Purpose and authority](#purpose-and-authority)
- [Live checkpoint](#live-checkpoint)
- [Resume checklist](#resume-checklist)
- [Instructions, checks and optional hooks](#how-workflow-instructions-checks-and-optional-hooks-fit-together)
- [File map and data flow](#file-map-and-data-flow)
- [Agent roles and handoffs](#agent-roles-and-handoffs)
- [Card lifecycle and evidence](#card-lifecycle-and-evidence)
- [Scenario runbook](#scenario-runbook)
- [Maintenance and next-session handoff](#maintenance-and-next-session-handoff)

## How workflow instructions, checks and optional hooks fit together

### Repository instructions and canonical records

[AGENTS.md](AGENTS.md) directs the RACE session and links to the canonical YAML policy and records. [CLAUDE.md](CLAUDE.md) contains only `@AGENTS.md`, so it points Claude readers at the shared repository guidance. [CONTRIBUTING.md](CONTRIBUTING.md) governs normal Burn contributions, test expectations, change ownership, changelog and AI disclosure. The GitHub review files under `.github/` add review and path-specific guidance. These are instruction documents. They do not execute commands or automatically advance a RACE card.

The current policy expects the main session to brief agents explicitly. The live `workflow.py brief <ID>` output includes the current HEAD, current state, the latest three state events, delegation profiles, source line ranges, work card, blockers and handoff requirements. The main session selects the relevant parts for each agent. No lifecycle hook is needed for this explicit path.

### The explicit CLI is the enforcement path

`python3 -B docs/race/workflow.py` is a repository script whose root is resolved from its own file location. A session runs it explicitly when it needs a status, check, brief, receipt or gate. `-B` prevents Python bytecode writes. Its read-only commands include `status`, `check`, `worktrees`, `fingerprint`, `show`, `brief`, `gate` and `list`. The only CLI action that writes receipts is `run`. The separate `.codex/scripts/race-card.py` helper edits the YAML tracker records, while the shell wrappers call those explicit helpers.

The check is enforced in layers.

| Command or module | What it checks | Responsible role or next step |
|---|---|---|
| `validate_project.py`, called by `workflow.py check` | YAML schema versions, unique IDs and keys, reference targets and relation names, source paths and Markdown anchors, acyclic requirement dependencies, legal status values and transitions, defect backlinks and verification, decision completeness and supersession, state head and next-item eligibility | Main uses the validated records to choose scope and authorizes publication separately |
| `workflow.py check` | Workflow facts against `Cargo.toml`, card and cycle structure, stage order, attempt fields, linked failed findings, receipt identity and result, matching log and SHA-256, candidate consistency at closure, reviewer independence from implementation, worktree bindings and exact evidence requirements | Runner and main inspect the recorded argv and evidence against release, feature, backend and device policy |
| `workflow.py status`, `list`, `show`, `brief` | Current records, eligibility, prerequisites, refs, blockers, source locations and current handoff context | Main reads these before opening or briefing a card |
| `workflow.py fingerprint` | HEAD plus the candidate diff and permitted untracked files | Main and reviewer use the value to identify the candidate under review |
| `workflow.py run` | Runs the supplied argv from a path inside the checkout, records the exit result, candidate fingerprint before the run, whether it changed during the run, working directory, duration and effective worker settings. It writes a log and YAML receipt below ignored `target/race-workflow/` | Runner or main selects and owns the exact authorized command. Reviewer checks the receipt and log |
| `workflow.py gate` | Requires readiness and all stages before CL, checks final receipt and review fingerprints, high or critical linked defects, current cycle evidence and worktree binding. On a worktree, a pass can return `closure_ready: false` before integration. | Main uses a pass to close records after any required worktree integration. Publisher stages only the approved paths after main authorizes commit and push |

The script enforces stage order and evidence shape. Human and agent roles enforce command intent against the card's authorized backend, feature, host and device scope, independent review, repair decisions and publication authority. A host compile with CUDA features does not authorize device execution. `run` itself accepts an explicit command line. A nonzero command still produces a failed receipt and log. It returns `124` for a timeout and `127` when it cannot start the command. `check` then requires the failed attempt to link a filed defect. The receipt must match the attempt, the stage and the candidate, and the archived or local log must match the stored digest.

### Git hooks, Codex or Claude hooks, skills and CI

At audit time `git config --show-origin --get core.hooksPath` returned no configured value. Git resolves the default hook directory to `.git/hooks`. It contained the standard `*.sample` files only. Their local executable bits do not activate them because Git looks for the hook event name, not a `.sample` file. `git hook list` showed no configured `pre-commit`, `pre-push`, `commit-msg` or `post-commit` hook. There is no repository hook configuration tracked in this checkout.

Recheck the effective setting and hook event names on resume with this probe. The `--show-origin` option is scoped to `core.hooksPath` so the output identifies only that setting if present.

```sh
git config --show-origin --get core.hooksPath || printf 'core.hooksPath is unset\n'
git rev-parse --git-path hooks
git hook list --show-scope pre-commit
git hook list --show-scope pre-push
git hook list --show-scope commit-msg
git hook list --show-scope post-commit
find "$(git rev-parse --git-path hooks)" -maxdepth 1 -type f -name '*.sample' -printf '%f\n' | sort
```

The observed local inactive sample names were `applypatch-msg.sample`, `commit-msg.sample`, `fsmonitor-watchman.sample`, `post-update.sample`, `pre-applypatch.sample`, `pre-commit.sample`, `pre-merge-commit.sample`, `pre-push.sample`, `pre-rebase.sample`, `pre-receive.sample`, `prepare-commit-msg.sample`, `push-to-checkout.sample`, `sendemail-validate.sample` and `update.sample`. These are files under `.git/hooks`, not tracked repository files.

The repository has `.codex/scripts/` but no repo-local `.codex/hooks/`, `.claude/` settings, `.agents/` skill directory or tracked `SKILL.md`. Those scripts are manually invoked helpers. `CLAUDE.md` includes AGENTS guidance but defines no Claude hook. This audit cannot establish hidden host-wide Codex or Claude lifecycle settings, so the guide makes no claim about them. No credentials or user-local configuration values were read.

The cloud skill catalog is separate from repository files and local workflow enforcement. The catalog listed three Cloud skills, and `skills__read` exposed their entry points. The executor skill catalog was empty. The table below describes when to activate each optional tool. RACE does not require these catalog packages.

| Catalog skill | `main_resource` returned by the catalog | Entry point purpose and activation |
|---|---|---|
| `cloud-environment:cloud-desktop` | `skill://plugin_connector_1p_c5b7d5df5d7081918f2c4be5a633ed5d/cloud-desktop/SKILL.md` | Use for a visible browser or desktop app, a Linux window, screenshots, visual UI checks or user handoff. No browser or desktop work is needed for RACE record and source checks. |
| `cloud-environment:cloud-environment-runtime` | `skill://plugin_connector_1p_c5b7d5df5d7081918f2c4be5a633ed5d/cloud-environment-runtime/SKILL.md` | Use for managed Cloud workspace or tool guidance, SSH or network access, service previews, or a denied GitHub push. For an actual denied push, follow the skill's verified access-recovery steps. It is a separate runtime guide and does not authorize a retry. |
| `cloud-environment-onboarding:setup` | `skill://plugin_connector_1p_ed5feb9070a08191b08c81c47947bc16/setup/SKILL.md` | Use for repository setup, installation, startup, troubleshooting and reusable onboarding configuration. Before environment or network configuration changes, its entry point directs the agent to `skill://plugin_connector_1p_ed5feb9070a08191b08c81c47947bc16/setup/references/onboarding.md`. That condition is not part of ordinary RACE card work. |

These skill resources are external to the checkout. A future main session should call the current skill catalog and resolve the package before reading it, since package identifiers or entry points can change. The repo does not pin or require the Cloud catalog.

GitHub Actions under `.github/workflows/` are a separate upstream Burn CI and release system. `test.yml` and `test-gpu.yml` run workspace checks on CI runners. The workflow files do not invoke `docs/race/workflow.py` or the `.codex` lifecycle helpers. CI can add useful build and test evidence when its results are cited, but it does not replace the RACE stage receipts, review, closure and authorized publication process.

## File map and data flow

### Canonical records and supporting plans

| Path | Role and consumers |
|---|---|
| [`docs/race/WORKFLOW.yaml`](docs/race/WORKFLOW.yaml) | Current policy for goals, authority, pins, roles, handoffs, stage order, receipt paths, runtime expectations and fingerprint scope. `workflow.py` reads it. |
| [`docs/race/IMPLEMENTATION_TRACKER.yaml`](docs/race/IMPLEMENTATION_TRACKER.yaml) | Requirements, phase graph, dependencies, acceptance evidence, status and refs. `status`, `show`, `brief`, `check` and `gate` use it. |
| [`docs/race/WORK_LOG.yaml`](docs/race/WORK_LOG.yaml) | One work card per requirement, with the current brief, cycle attempts, receipts, review fingerprints and agent handbacks. Main may refresh the brief as new evidence changes the handoff. `brief`, `check`, `gate`, and `race-card.py` consume or update it. |
| [`docs/race/STATE.yaml`](docs/race/STATE.yaml) | Current phase/status/head and ordered event trail. The last trail ID must match the current `head`. |
| [`docs/race/DECISIONS.yaml`](docs/race/DECISIONS.yaml) | Accepted, proposed or superseded decisions and linked scope. Blocking proposed decisions make affected requirements ineligible. RACEDEC057 ties the guide to the workflow policy and current state. |
| [`docs/race/DEFECTS.yaml`](docs/race/DEFECTS.yaml) | Defect reproducers, severity, owner, affected requirements, fix evidence and verification. Failed check attempts refer to filed defect IDs. |
| [`docs/race/tasks.md`](docs/race/tasks.md) | Short delivery roadmap with phase requirement IDs and evidence gates. Its Phase J summary points to current CUDA source evidence and deferrals. |
| [`docs/race/race_feasabilty.md`](docs/race/race_feasabilty.md) | Detailed design, source ownership, testing and delivery rationale. The spelling `feasabilty` is the checked-in filename. The current CUDA and matched comparator details are under section 11.3. |
| [`docs/race/operator_contract.md`](docs/race/operator_contract.md) and [`docs/race/assignment_contract.md`](docs/race/assignment_contract.md) | Versioned operator and plane-assignment semantics used by the independent numerical fixtures. |
| [`docs/race/release.md`](docs/race/release.md) | Release commands, feature matrix, verified CPU measurements and remaining work. It is a handoff guide, not an authorization to run deferred hardware work. |
| [`docs/race/worktrees.md`](docs/race/worktrees.md) | Old parallel-card worktree procedure. Use it only if the user re-enables worktrees and the card scopes are disjoint. |
| `docs/race/race_burn.md`, `burn_race_adaptation_analysis.md`, `burn_high_level_architecture.md`, `burn_repository_file_guide.md`, `temp_understanding.md` | Source-study, architecture and implementation analysis. These are design context, not the live stage or status authority. Check their cited snapshots before relying on details. |

The six canonical YAML files have schema version 1. `validate_project.py` rejects duplicate YAML keys, unsupported schemas, unresolved references, unknown relation types, missing source anchors, dependency cycles, illegal status transitions, inconsistent state heads, malformed defects and unverified evidence. Requirement IDs use `RACE<phase><number>`, work cards use `RACEW<number>`, decisions use `RACEDEC<number>`, defects use `RACEDEF<number>`, and state events use `RACEST<number>`. References have a target file, ID and relation. Requirement sources are paths relative to `docs/race/`, optionally followed by a checked Markdown anchor.

`STATE.yaml` directs selection. `IMPLEMENTATION_TRACKER.yaml` defines the dependency graph. A requirement is ready when every dependency is Verified and no applicable blocking proposed decision remains. `WORK_LOG.yaml` carries the detailed handoff for that requirement. Status transitions and state events are checked as one historical sequence. Use `status` and `check` for live counts.

### Fixtures, artifact evidence and receipt provenance

| Path group | Producer and consumer |
|---|---|
| [`docs/race/fixtures/mode_contract_v1.yaml`](docs/race/fixtures/mode_contract_v1.yaml) | Independent exact-rational readout cases consumed by `race-a01-check.py`. |
| [`docs/race/fixtures/assignment_contract_v1.yaml`](docs/race/fixtures/assignment_contract_v1.yaml) | Fixed planes, inputs and expected assignments consumed by `race-a02-verify.py` and `race-b02-fixture.py`. |
| [`docs/race/fixtures/causal_oracle_v1.yaml`](docs/race/fixtures/causal_oracle_v1.yaml) | Pinned Q/K/V, planes, expected prefix context and final summaries consumed by the scalar oracle and RACE B-stage fixture helpers. It records source revision and digest for the optional upstream comparison. |
| [`docs/race/fixtures/gradient_visibility_v1.yaml`](docs/race/fixtures/gradient_visibility_v1.yaml) | Validity, masked-gradient and later end-to-end gradient cases consumed by `verify_gradient_visibility.py`, `race-a04-autograd.py` and `race-b05-end-to-end-oracle.py`. |
| `examples/race-language-model/fixtures/` | Small checked-in document and tokenizer inputs used by release smoke helpers. The Rust example produces derived data, run directories, checkpoints, exports and reports below ignored `target/`. |
| `docs/race/evidence/<RACE-ID>/` | Reviewed, cited receipt YAML, matching logs and standalone acceptance notes. J01–J05 retain their historical source and CPU receipts. RACEJ01 I1 remains Skipped as recorded for that card. J06 host CUDA-feature compile, driver-independent tests and CLI receipts are under `docs/race/evidence/RACEJ06/`. |
| `target/race-workflow/<ID>-<STAGE>-<unique>.yaml` and `.log` | `workflow.py run` writes the local receipt and complete command log. Receipts point to the matching log and store its SHA-256. The directory is under ignored `target/`. `race-card.py archive` verifies and copies reviewed receipts and logs into `docs/race/evidence/<ID>/`, then changes the work-log receipt refs. |

The run receipt captures schema version, requirement ID, stage, exact argv, repository-relative working directory, start time, elapsed duration, candidate revision and fingerprint, whether the candidate changed during the run, worker count and environment values, exit code, result, log path and log digest. An archived receipt must still point to the log with the same basename and digest. Archive only reviewed receipts and their cited logs. Keep full build output, temporary smoke results, model checkpoints and large run artifacts local under `target/`.

The candidate fingerprint includes HEAD plus staged and unstaged tracked changes and eligible untracked files. For the main checkout, the helper excludes `docs/race/` and `AGENTS.md`. It includes the root-level `dev_workflow.md`. For a configured worktree it records the worktree path and branch and considers its full diff. Consequently, editing this guide during a frozen candidate can invalidate its receipts and review fingerprint. Send a material-change update immediately, then schedule guide edits before candidate freeze or after publication as stated in RACEDEC057. A guide edit before freeze is not forbidden while a card is active, but affected candidate evidence must reflect it.

Directory locations are deliberate. `workflow.py` derives repository root from `docs/race/`. `race-card.py` resolves root from `.codex/scripts/`. The shell helpers change to the repository root before calling Python. The `race/scripts/` helpers derive root from their own path and generally `chdir` there. YAML `sources` and requirement-relative evidence links are interpreted from `docs/race/`, while receipt `log` and work-log paths are repository-root-relative.

```mermaid
flowchart LR
  P[WORKFLOW and canonical YAML] --> W[workflow.py status brief check gate]
  W --> B[Main opens card and briefs roles]
  B --> R[workflow.py run]
  R --> T[target/race-workflow receipt and log]
  T --> C[race-card.py records attempt]
  C --> A[race-card.py archive reviewed evidence]
  A --> E[docs/race/evidence and WORK_LOG refs]
  E --> G[check and gate]
  G --> M[Main reviews and authorizes scope]
  M --> U[Publisher commits and pushes explicit paths]
  U --> V[Main verifies intended remote branch]
```

### Explicit helpers and script inventory

No `.codex/scripts/` or `race/scripts/` file is wired to automatic activation. The tracked scripts are mode `100644`; call Python files through `python3 -B` and shell helpers through `bash`. The three current `.codex/scripts/` helpers support the YAML workflow directly.

| Tracked helper | Purpose and activation |
|---|---|
| `.codex/scripts/race-card.py` | Explicit record helper with `open`, `stage`, `cycle`, `implemented`, `verified` and `archive` actions. It writes work-log and tracker records and can copy a reviewed local receipt/log pair into evidence. Main owns canonical record changes. |
| `.codex/scripts/race-run-stage.sh` | Explicit wrapper around `workflow.py run` followed by a work-log attempt. It records actor `main`. For a delegated runner, use the explicit receipt and record the correct actor in the card. |
| `.codex/scripts/race-close.sh` | Explicit shortcut for the no-repair path. It checks a supplied reviewer fingerprint, skips FX/RV2/Q2/U2/I2 with a reason, runs the gate, records CL, archives evidence and marks the requirement Verified. Use only after main confirms all its assumptions and the acceptance evidence supports Verified. |
| `.codex/scripts/historical/race-a01-stage.py` | Historical RACEA01 stage writer. |
| `.codex/scripts/historical/race-a02-stage.py` | Historical RACEA02 stage writer. |
| `.codex/scripts/historical/race-a02-transition.py` | Historical RACEA02 status and state transition writer. |
| `.codex/scripts/historical/race-a02-archive.py` | Historical RACEA02 receipt and log archiver. |
| `.codex/scripts/historical/race-a03-stage.py` | Historical RACEA03 stage writer. |
| `.codex/scripts/historical/race-a03-transition.py` | Historical RACEA03 status and state transition writer. |
| `.codex/scripts/historical/race-a03-archive.py` | Historical RACEA03 receipt and log archiver. |

The historical files hard-code early card IDs and assumptions. They are retained evidence of earlier workflow handling. Current cards use `race-card.py` and the `workflow.py` checks. Do not apply the historical writers to J cards.

All 22 tracked `race/scripts/` Python helpers are grouped below. These are explicit acceptance, smoke, benchmark or fixture checks selected by the card brief. Their filenames are the discovery index.

| Phase | Script | Purpose |
|---|---|---|
| A | `race-a01-check.py` | Independently check exact-rational mode contract fixtures. |
| A | `race-a02-verify.py` | Verify fixed plane and factorized corner assignment cases. |
| A | `race-a04-autograd.py` | Check masked causal gradients against CPU PyTorch float64. |
| B | `race-b02-fixture.py` | Check Rust assignment constants against the v1 YAML fixture. |
| B | `race-b03-fixture.py` | Check Rust PaperRatio context and final summaries against the oracle. |
| B | `race-b04-fixture.py` | Check Rust RepoBucketMean context and final summaries and A03 provenance. |
| B | `race-b05-end-to-end-oracle.py` | Compare end-to-end gradients with independent finite-difference references. |
| C | `race-c02-data-smoke.py` | Exercise prepared local data through the release Flex binary. |
| C | `race-c05-train-smoke.py` | Check one locked-release Flex training update. |
| C | `race-c06-matched-smoke.py` | Compare matched Exact and PaperRatio training and held-out metrics on Flex. |
| C | `race-c07-accumulation-smoke.py` | Compare token-weighted accumulation with large-batch training. |
| D | `race-d02-resume-smoke.py` | Compare checkpoint resume with uninterrupted release training. |
| D | `race-d03-export-smoke.py` | Compare a checkpoint with fresh-process plain-Flex inference. |
| D | `race-d04-transfer-smoke.py` | Verify Exact-to-RACE initialization from a release export. |
| E | `race-e05-generate-smoke.py` | Exercise cached generation in a fresh process from a trained export. |
| F | `race-f04-service-smoke.py` | Check a fresh loopback service against the verified generation CLI. |
| F | `race-f05-serving-bench.py` | Measure local Flex service and matched-weight cache behavior. |
| G | `race-g03-training-bench.py` | Measure matched Exact and RACE CPU Flex training updates. |
| H | `race-h03-dispatch-smoke.py` | Verify composed, native Flex and automatic readout dispatch. |
| I | `race-i01-quality.py` | Measure matched Flex perplexity and synthetic associative retrieval. |
| I | `race-i02-cache-bench.py` | Measure isolated matched Flex cache prefill and forced one-token decode. |
| I | `race-i05-cpu-scan.py` | Compare the same composed Flex training workload before and after parallel scan. |

The RACE-specific Python files outside those helper directories are [`docs/race/workflow.py`](docs/race/workflow.py), [`docs/race/validate_project.py`](docs/race/validate_project.py), [`docs/race/fixtures/verify_causal_oracle.py`](docs/race/fixtures/verify_causal_oracle.py) and [`docs/race/fixtures/verify_gradient_visibility.py`](docs/race/fixtures/verify_gradient_visibility.py). The first is the CLI and receipt manager. The second validates project records. The fixture verifiers consume the corresponding YAML and compute independent scalar or gradient checks.

### Rust, Cargo, Python, CI and contribution configuration

| Path | Scope and purpose |
|---|---|
| [`Cargo.toml`](Cargo.toml), [`Cargo.lock`](Cargo.lock) | Upstream Burn workspace membership, resolver, Rust edition, shared dependency versions and locked resolution. `workflow.py check` compares the resolver, edition, workspace version and CubeCL/CubeK pins with `WORKFLOW.yaml`. |
| [`.cargo/config.toml`](.cargo/config.toml) | Root Cargo aliases `xtask` and `run-checks`, with `run-checks` mapped to `xtask validate`. Explicit Cargo invocation is required. |
| [`xtask/Cargo.toml`](xtask/Cargo.toml) and `xtask/src/commands/` | Upstream Burn validation, build and test entry points. The `xtask validate` path backs the general `cargo run-checks` contribution command. |
| [`crates/burn-backend-tests/.cargo/config.toml`](crates/burn-backend-tests/.cargo/config.toml) | Burn backend test and benchmark aliases including CPU, Flex, CUDA, ROCm, WGPU, Vulkan, remote and Metal selections. Test aliases set `--release`. Bench aliases use Cargo's bench profile. Both require explicit invocation and remain upstream context for this RACE workflow. |
| [`.cargo/audit.toml`](.cargo/audit.toml), [`deny.toml`](deny.toml) | Upstream dependency audit and cargo-deny configuration. |
| [`rustfmt.toml`](rustfmt.toml) | Root Rust formatting rules. |
| [`examples/race-language-model/Cargo.toml`](examples/race-language-model/Cargo.toml) | RACE example package, feature gates and examples. CPU feature sets include `flex`, `native-flex`, `autodiff` and `service`. CUDA source is behind `native-cubecl-cuda`. J06 verified host release compilation and tests with CUDA features enabled. Device execution and qualification remain separate and deferred. |
| `examples/race-language-model/fixtures/` | Small local documents, tokenizer and input metadata for smoke scripts. `target/` holds outputs. |
| [`docs/race/WORKFLOW.yaml`](docs/race/WORKFLOW.yaml) | RACE-specific Python, PyYAML, CPU worker and release profile expectations. There is no tracked `rust-toolchain.toml` or `rust-toolchain` file. RACE receipts and plans name `cargo +stable`. |
| `.github/workflows/` | Upstream Burn CI, scheduled dependency/Valgrind/vulnerability jobs, staging checks, crate publication and Dependabot automation. `test.yml` runs on main pushes and pull requests, with path filters. `test-gpu.yml` is manually dispatched. `combine-dependabot-prs.yml` runs weekly or manually. `dependencies.yml` runs weekly and on version tags. `publish.yml` runs on version tags or manual dispatch. `staging.yml` runs on staging branch pushes. `stale-pr.yml` runs daily. `valgrind.yml` and `vulnerabilities.yml` run weekly, with the latter also on release tags. The tracked workflow filenames are `combine-dependabot-prs.yml`, `dependencies.yml`, `publish.yml`, `staging.yml`, `stale-pr.yml`, `test-gpu.yml`, `test.yml`, `valgrind.yml` and `vulnerabilities.yml`. The workflow files do not invoke `docs/race/workflow.py` or the `.codex` lifecycle helpers. |
| [`README.md`](README.md) | Upstream Burn project overview and general user and example entry points. It has no RACE workflow procedure or `workflow.py` command. RACE lifecycle guidance is in `AGENTS.md` and `docs/race/`. |
| `.github/copilot-instructions.md`, `.github/instructions/backend-ops.instructions.md`, `design.instructions.md`, `tests.instructions.md` | GitHub Copilot review notes and path-scoped guidance for backend operations, design and tests. |
| [`.github/dependabot.yml`](.github/dependabot.yml) | Scheduled dependency update configuration. It creates update PRs and is independent of RACE stage selection. |
| `.github/pull_request_template.md`, [`CONTRIBUTING.md`](CONTRIBUTING.md) | Upstream PR checklist, validation expectation, Conventional Commit policy, changelog rules and AI disclosure. Record implementation evidence and device deferrals in the tracker and PR description. |

Use this command to discover Cargo manifests without treating every crate as RACE policy.

```sh
git ls-files 'Cargo.toml' 'crates/**/Cargo.toml' 'examples/**/Cargo.toml' 'xtask/Cargo.toml' | sort
```

The upstream Burn workspace is the tensor framework under `crates/`, its `xtask`, and the general contribution checks. RACE is the experimental example package and its explicit `docs/race` policy and helpers. The pinned upstream author implementation cited by the oracle is an optional CPU comparison source, not a Rust workspace dependency. Keep it distinct from Burn's `cubecl` and `cubek` dependencies.

### Other tracked Python files outside the RACE workflow

`git ls-files '*.py'` found 67 tracked Python files at the audited revision. The 34 RACE-specific workflow, fixture and phase Python files are listed above, along with the two shell helpers. The remaining 33 tracked Python files are upstream Burn examples, import tools, test-data generators and checks. They are context for their owning crates and are not RACE lifecycle entry points.

| Location | Tracked paths |
|---|---|
| Hugging Face dataset import | `crates/burn-dataset/src/source/huggingface/importer.py` |
| Store benches | `crates/burn-store/benches/download_resnet18.py`, `crates/burn-store/benches/generate_unified_models.py` |
| PyTorch store fixture exports | `crates/burn-store/pytorch-tests/tests/{batch_norm,boolean,buffer,complex_nested,config,conv1d,conv2d,conv_transpose1d,conv_transpose2d,embedding,enum_module,group_norm,integer,keep_indices,key_remap,key_remap_chained,layer_norm,linear,missing_module_field,non_contiguous_indexes,top_level_key}/export_weights.py` |
| Safetensors test data | `crates/burn-store/safetensors-tests/tests/multi_layer/multi_layer.py` |
| Store enum test data | `crates/burn-store/src/pytorch/tests/store/test_data/generate_enum_test.py` |
| PyTorch reader fixtures | `crates/pytorch-reader/src/tests/{create_full_model,create_legacy_with_offsets,create_protocol4,create_tar_format,simple_legacy,test_data}.py` |
| Import-model-weights example | `examples/import-model-weights/weights/mnist_train_export.py` |

## Card lifecycle and evidence

### Select and brief an eligible requirement

Start from `status`, then filter `requirements` by phase and status if the queue is large. `ready` requires all `depends_on` requirements to be Verified and no applicable blocking Proposed decision. Read `show <ID>` for the full requirement, prerequisites and incoming refs. `brief <ID>` is requirement-specific and returns the current work card, design line ranges, delegation pins, handoff rules, blockers and recent state events. Read source and current evidence before opening or resuming a card.

The current query has RACEJ09 In progress and no second ready card. J01–J05 remain Implemented, J06–J08 are Verified for their recorded scopes, and H04 remains Deferred for device evidence. J07 was the raw shared carry CPU validation. J09 accepts homogeneous plain FP32 Flex inputs in the explicit public CUDA forward path by staging them to checked device zero. Mixed device placements and autodiff remain invalid, and the internal CUDA-resident cache entry keeps strict admission. A new scope or hardware qualification requires the applicable user authority and a corresponding tracker/decision update. Before a performance requirement starts, notify the user with its workload and hardware prerequisites under RACEDEC061. Continue correctness and compatibility checks until the next eligible performance requirement.

Main opens one work card for a ready requirement and records the selected concrete scope, prerequisites, acceptance criteria, constraints, inputs and exact handoff. The `race-card.py open` helper writes the work-log card, tracker status and state event in sequence. The argument form below uses task-specific environment variables.

```bash
set -euo pipefail
: "${requirement_id:?Set an eligible requirement ID after main verifies readiness}"
: "${card_title:?Set the brief title}"
: "${brief_goal:?Set the requirement goal}"
: "${input_paths_pipe:?Set repository-relative inputs separated by |}"
: "${scope_paths_pipe:?Set concrete repository-relative scope paths separated by |}"
: "${acceptance_criteria:?Set the verified acceptance criteria}"
: "${card_constraints:?Set the constraints}"
python3 -B .codex/scripts/race-card.py open "$requirement_id" "$card_title" \
  "$brief_goal" "$input_paths_pipe" "$scope_paths_pipe" \
  "$acceptance_criteria" "$card_constraints"
```

This is a record-writing recipe for main after readiness and scope are verified. Do not run it at the current no-ready checkpoint. The work-card ID is `RACEW<number>`. Keep one card per requirement, refresh its brief when conclusions or evidence change, and keep historical cycle attempts.

`race-card.py stage`, `cycle`, `implemented`, `verified` and `archive` read the latest work-log card and require its `requirement_id` to match the supplied ID. Use those helpers only for the sequential active card after checking `status`, the work log and the expected next stage. If an interrupted record write leaves the tracker and state out of sync, inspect `git diff` and `workflow.py check` before continuing. Main repairs the canonical records from verified evidence.

### Run the lifecycle in order

The required order is `IM → Q1 → U1 → I1 → RV → FX/RV2/Q2/U2/I2 when needed → CL`. Main and agents record each attempt in the work log. The allowed command-running stages are Q1, U1, I1, Q2, U2 and I2.

| Stage | Owner and purpose | Skip or retry handling |
|---|---|---|
| IM | Main or implementer changes only the briefed scope and performs implementation self-checks. Opening the card changes the requirement from Planned to In progress. Main records implementation evidence and changes it to Implemented when source and artifact evidence justify it. | IM is required. Do not treat a successful source-only implementation as device verification. |
| Q1 | Runner or main runs the relevant formatting, lint and source-quality commands against the stable candidate. | Retry the same stage after a failed check. Record a filed defect on the failed attempt before advancing. |
| U1 | Runner or main runs unit, numerical, oracle and targeted package checks within the card's approved host/device scope. | Use the card's feature/backend matrix. Driver-independent CUDA-feature fixtures may run with an explicit CPU client. Device-only checks are recorded as deferred with an explicit reason. |
| I1 | Runner or main runs the relevant integration, CLI or end-to-end checks. | A supported expected rejection is a passing test when exit status, output and diagnostics match the assertion. |
| RV | A distinct reviewer checks the candidate, acceptance criteria and receipts. | RV is required and its fingerprint identifies the candidate. The reviewer must differ from the IM actor. |
| FX | Main coordinates an accepted repair of an actionable review finding and records the defect/fix. | Record Skipped with a reason when RV needs no repair. If a repair is made, record FX Passed and continue to independent re-review and rechecks. |
| RV2 | A distinct reviewer checks the repair and affected contracts. | When FX is Passed, RV2 must review the repaired candidate. When FX is Skipped, record RV2 Skipped with a reason. |
| Q2, U2, I2 | Runner or main repeats affected verification after repair. The gate requires a passing corresponding Q2/U2/I2 for each previously passing Q1/U1/I1 when FX is Passed. | With no repair, record each inapplicable stage as Skipped with its reason. Do not label a deferred GPU execution as a CPU pass. |
| CL | Main reconciles records, verifies gate evidence and records the closure fingerprint. | CL follows the passing gate. `Implemented` can remain the proper status when a separately required device check is deferred. |

The checker accepts `Skipped` only for run or repair stages where it can be justified. IM, RV and CL cannot be skipped. A passing RV or RV2 needs a 64-character lowercase hex fingerprint and an actor different from IM. A passing CL also records a candidate fingerprint. Failed attempts remain in the cycle but do not complete the expected stage, which lets the same stage be retried after diagnosis.

### Record and validate checks

For a card already In progress, the main CLI recipe records a command receipt and log. `run` does not itself append the work-log attempt. A wrapper may do that for main, while delegated runner attempts must record `actor: runner` and the exact receipt path. The following is the policy’s general Flex CPU quality command. Provide an eligible `requirement_id` and set `quality_stage` to Q1 or Q2 as shown in the current card brief before invoking this recipe.

```bash
: "${requirement_id:?Set the eligible requirement ID}"
: "${quality_stage:?Set the next quality stage Q1 or Q2 from the brief}"
case "$quality_stage" in
  Q1|Q2) ;;
  *) printf 'Use the exact command from the card brief for non-quality stages.\n' >&2; exit 2 ;;
esac
python3 -B docs/race/workflow.py run "$requirement_id" "$quality_stage" -- \
  cargo +stable clippy --release --locked -p race-language-model \
  --features flex,autodiff --all-targets --no-deps -- -D warnings
```

The Clippy invocation above belongs to Q1 or Q2. For an affected backend, compile all affected targets in release with the card’s explicit feature set. The J06 quality recipe selected the CUDA feature and scoped strict lints to package targets. [J06 release quality receipt](docs/race/evidence/RACEJ06/RACEJ06-Q1-76373bfe9e0f.yaml) For U1/U2 or I1/I2, use the command and release profile from the live card brief. The `run` parser also accepts `--cwd <checkout-relative-directory>` and `--timeout <seconds>`. It resolves the working directory inside the card checkout and defaults to a 1,800-second timeout. Its environment pins Cargo, Rayon and OpenMP worker variables to the full effective CPU allocation. Use the exact command and release profile supplied by the actual card. Do not use a general alias as a substitute for a card-specific command.

For context, the RACE policy records the Burn Flex baseline as `cargo +stable test --release --locked --no-default-features -p burn-backend-tests --features flex-rayon,std --test tensor --test autodiff`, with `crates/burn-backend-tests` as the intended working directory. It records RACE `code_validation` as the release Clippy command above. Historical J05 CPU receipts also include formatting, strict release Clippy, no-default release checks, CPU tests and a matched Flex workload. Read the cited receipts for the exact candidate and current check list before reuse. General Burn contribution validation is `cargo run-checks`, backed by `cargo xtask validate`. That broad upstream command is separate from the RACE card gate.

`workflow.py run` writes `target/race-workflow/<ID>-<STAGE>-<unique>.yaml` and the matching `.log`. Read the exact receipt output. Then record the attempt with its actual actor, result and receipt path. A passed run must have exit code zero. A failed run must link to a filed defect. `check` verifies receipt/log paths and the log digest. The `gate` verifies that final passing receipts and reviews still identify the same candidate.

Before CL, inspect the scoped diff and all evidence. Run `python3 -B docs/race/workflow.py check`, then run `workflow.py gate` for the card. The gate requires every stage before CL, prerequisite eligibility, candidate evidence, reviewer independence and no blocking Critical or High defect linked to the card. For a worktree, a Passed gate may return `closure_ready: false` while the verified feature candidate awaits integration. Main integrates the candidate, records its feature commit, main revision and integration evidence, then runs the gate again. Only a Passed result with `closure_ready: true` is ready for CL and Verified status. A same-checkout card has no worktree integration field and proceeds after the gate pass. The gate is read-only. Main updates accepted records after reviewing the output.

`Implemented` means the source change and its implementation artifacts are recorded. `Verified` means the card has a closed CL cycle and passing acceptance evidence for the requirement's full scope. J01 through J05 retain `Implemented` status. J06 is `Verified` for its CUDA-feature host compilation and driver-independent acceptance criteria. CUDA device qualification and H04 measurements remain deferred.

### Archive evidence and publish the validated step

The working `target/race-workflow/` receipts and logs are local output. After the review and relevant gate checks, use `race-card.py archive <ID>` to validate each referenced receipt, confirm the matching log hash, screen the artifact/log text for credential-like paths/fields and copy the reviewed pair under `docs/race/evidence/<ID>/`. The helper rewrites the work-log path to the archive. Main checks that the files are appropriate to preserve and cited by the work card or requirement. Keep bulk build output, model weights, checkpoints, temporary bundles and generated reports under ignored `target/`.

Only main authorizes publication. The publisher receives an approved file with one exact repository-relative path per line, a file with the full authorized commit subject and body, the target remote/branch, reviewed candidate and fingerprint, and gate evidence. The Bash recipe below fails closed, aborts if the index already has staged changes, and compares the staged names against the authorized path set before committing.

```bash
set -euo pipefail
: "${approved_paths_file:?Main must provide the approved path list}"
: "${approved_message_file:?Main must provide the complete approved commit message file}"
: "${approved_base_revision:?Main must provide the reviewed base HEAD}"
: "${reviewed_fingerprint:?Main must provide the reviewed candidate fingerprint}"
: "${approved_remote:?Main must provide the approved remote name}"
: "${approved_push_url:?Main must provide the expected repository endpoint without authentication material}"
: "${target_remote:?Main must provide the authorized remote}"
: "${target_branch:?Main must provide the authorized branch}"
test -s "$approved_paths_file"
test -s "$approved_message_file"
test "$target_remote" = "$approved_remote"
mapfile -t configured_push_urls < <(git remote get-url --push --all "$target_remote")
((${#configured_push_urls[@]} == 1))
test "${configured_push_urls[0]}" = "$approved_push_url"
unset configured_push_urls
test "$(git branch --show-current)" = "$target_branch"
test "$(git rev-parse HEAD)" = "$approved_base_revision"
mapfile -t approved_paths < "$approved_paths_file"
((${#approved_paths[@]} > 0))
for approved_path in "${approved_paths[@]}"; do
  [[ -n "$approved_path" ]]
done
candidate_fingerprint=$(python3 -B docs/race/workflow.py fingerprint | awk '/^fingerprint:/ { print $2 }')
test "$candidate_fingerprint" = "$reviewed_fingerprint"

git status --short --branch
git diff --check
if ! git diff --cached --quiet; then
  printf 'The index already has staged changes. Stop and review them.\n' >&2
  exit 1
fi
git add -- "${approved_paths[@]}"
diff -u <(LC_ALL=C sort "$approved_paths_file") \
  <(git diff --cached --name-only | LC_ALL=C sort)
git diff --cached --check
git commit -F "$approved_message_file"
git push "$approved_push_url" "HEAD:refs/heads/$target_branch"
commit_id=$(git rev-parse HEAD)
remote_id=$(git ls-remote "$approved_push_url" "refs/heads/$target_branch" | awk 'NR == 1 { print $1 }')
test "$remote_id" = "$commit_id"
git status --short --branch
```

Use that recipe only after main provides authorization and the exact path and message files. Main supplies the expected repository endpoint without embedded authentication material. The script checks the remote name, configured push endpoint, branch and base revision before staging. The fingerprint includes the root guide but `candidate()` excludes `AGENTS.md` and `docs/race/`. Main separately reviews any approved edits in those excluded policy paths against the candidate. Main may use checksums as scoped review evidence, while those hashes remain a review aid rather than a universal workflow gate. The remote branch hash must equal the intended pushed commit, and the resulting worktree/branch state is reported to main. Main independently verifies the remote ref before opening dependent work. The publisher's explicit authorization step is separate from Git hooks and the `workflow.py` gate.

If `git diff --check` reports whitespace in a byte-preserved archived log that main has reviewed and approved, stop for main's scoped review and explicit resolution before publication. Preserve the reviewed receipt and log bytes. Do not rewrite the artifact or suppress whitespace checks for the whole commit.

The `.worktrees/` procedure is conditional. If the user explicitly re-enables worktrees, main first confirms two or more ready, disjoint scopes, records a concrete `worktree.path` and `worktree.branch` in the card and reserves canonical tracking files for main. The old recipe creates `.worktrees/<ID>` from the card's exact base, checks assignments with `workflow.py worktrees`, and runs checks via the main copy of `workflow.py`. The first gate can pass with `closure_ready: false` for the candidate awaiting integration. Main integrates one feature at a time, records feature commit, main revision and integration evidence, then runs the gate again. Only a pass with `closure_ready: true` permits CL and Verified. Main publishes the completed step only when authorized. Do not create a worktree now.

## Agent roles and handoffs

### Authority and model pins

The current profile in `WORKFLOW.yaml` pins `step_analysis`, implementer, reviewer and researcher to `gpt-6.2-sol` xhigh. It pins runner to `gpt-6-luna` low, and publisher and `workflow_docs` to `gpt-6-luna` xhigh. These are role profiles for delegation. They do not guarantee that a named identity is active after a thread or environment restart.

| Authority | Owns |
|---|---|
| User | Major changes to goals, public contracts, model semantics, dependencies, quality gates or agreed scope. Ask when the evidence requires authority outside the agreed scope. |
| Main session | Orchestration, user communication, routine decisions within approved scope, tracker and state changes, source and receipt checks, candidate selection, publication authorization and remote verification. Main can implement and run checks when needed. |
| `step_analysis` | Read-only detailed design analysis, test planning, defect triage and proposed tracker conclusions. It recommends options and next actions. Main verifies evidence and decides. |
| Implementer or coder | Changes only the briefed code or fixture paths, checks the requested acceptance criteria and reports exact changes, evidence and deviations. |
| Reviewer | Independently checks the candidate and acceptance criteria, reports evidence-backed findings and re-reviews repairs. It does not own implementation or publication approval. |
| Researcher | Inspects current source and authoritative online sources for a specific question, then reports citations, alternatives and caveats. |
| Runner | Executes only the exact briefed command and preserves its receipt, log, result and failure context. It does not choose scope or mark acceptance by itself. |
| Publisher | Stages explicit reviewed paths, uses the exact supplied commit subject and body, pushes only the authorized remote branch and reports the resulting commit and remote revision. Main independently verifies. |
| `workflow_docs` | Maintains this derived guide from current policy, workflow tools, role or environment changes and tracker evidence. It reports the revised sections or no guide delta. It has no policy, review or publication authority. |

The same checkout follows one requirement card at a time. Agents can work in parallel on disjoint subtasks of the current card. Use at most four active subagents concurrently. Both `step_analysis` and `workflow_docs` count toward that limit while active. Main keeps the reviewer distinct from the implementer. The old worktree procedure in `docs/race/worktrees.md` is conditional on the user re-enabling worktrees.

### Thread roster snapshot

At the observed agent-list snapshot on 2026-12-05, `/root` was running as main, `/root/reviewer` and `/root/workflow_docs` were running, `/root/runner` and `/root/publisher` were complete, and `/root/generation` and `/root/model_wire` were pending initialization. The current snapshot did not show `/root/step_analysis`, `/root/coder` or `/root/research`. Earlier task context names those identities for the corresponding analysis, implementation and research roles. Names are useful context, not proof of current availability. Resolve the live roster on resume.

The completed publisher summary described the earlier authorized 17-path commit and push at `98a5c41327bfd6816199afc722f94db4f93e691c`, which is the audited branch base for this guide. It is a historical result. The current local policy edits and guide need their own main review and publication authorization. The pending specialist names `generation` and `model_wire` have no current model pin or detailed role definition in `WORKFLOW.yaml`. Ask main for the current assignment before reusing either identity.

If the next main session can see the existing `workflow_docs` identity, reuse it with the current revision and changed paths. If the thread has reset or the identity is absent, recreate the role with the policy pin `gpt-6-luna` xhigh and brief it from the current policy, `RACEDEC057`, the latest state and this guide. Apply the same current-roster check to `step_analysis`. Never assume session-level agent persistence from a repo file.

### Role-specific briefs and required handbacks

| Role | Initial inputs | Expected handback |
|---|---|---|
| `step_analysis` | Current user objective and constraints, requirement, card and stage, base or candidate revision, changed paths, prerequisites, acceptance criteria, relevant design/source lines, previous checks, open defects and decisions, exact question and evidence request | Candidate snapshot, detailed criterion-by-criterion findings with source locations, confirmed facts versus assumptions, alternatives and trade-offs, recommended sequence, exact checks, evidence gaps, and proposed tracker, defect, decision and next-step updates. Main sends it changed evidence and reuses the same advisor for unresolved findings. |
| Implementer or coder | Full brief with goal, requirement ID and stage, base revision, prerequisites, allowed paths, acceptance criteria, constraints, exact self-checks, prior defects/reproducers and handoff format. Include the requirement, feasibility-plan section, decisions, defects and relevant work card. | Changed paths and candidate revision/fingerprint, result for each acceptance criterion, exact commands and exit status, receipt/log links, deviations, defects or decisions, unrun checks and exact next action. |
| Reviewer | Requirement and acceptance criteria, candidate revision and scoped diff, receipt and log links, known defects, decisions, intended focus and review constraints. Re-review also receives the original finding and fix diff. | Independent verdict with each finding's severity, file and line, impact and evidence. State whether a finding is actionable, what fixes it and which checks need rerun. Record the reviewed candidate fingerprint. |
| Researcher | Short question, scope, target revision/runtime, source excerpts and the authoritative repositories or online sources to check. Include a linked decision or defect when it matters. | Findings with source citations, alternatives, assumptions and caveats, plus unresolved questions. Main decides and records accepted conclusions. |
| Runner | Requirement ID, stage, exact argv, working directory, candidate revision, backend and feature set, timeout, success criteria, expected receipt/log path. For training, include configuration, data/checkpoint IDs, seed, device, resource limit and output path. | Exact command and result, exit code, receipt and log paths, candidate fingerprint and stability flag, worker limits, expected assertions and any failure or blocker. A routine runner does not propose tracker status. |
| Publisher | Main authorization, remote and branch, exact reviewed candidate revision/fingerprint, explicit staged paths, full commit subject/body, gate receipts, tracker/decision/defect links and expected post-push verification. | Staged path list, whitespace checks, resulting commit and full remote revision, branch verification and worktree status. Main compares the remote ref with the intended commit before starting dependent work. |
| `workflow_docs` | Current revision and branch, workflow-related changed files, role or environment changes, linked tracker IDs, requested timing and current main policy. Include whether a candidate is being frozen or published. | Updated guide sections with repository-relative links and verified facts, or an explicit no-delta result. Flag source changes that make an existing guide statement stale. Send material-change updates when they arrive. Main reviews and authorizes publication. |

### Shared update templates

Use a complete initial brief before assignment, a short progress update after a material change, and a tracker-ready closure update. Give each agent only the role-relevant sources while retaining the same shared snapshot.

**Initial brief**

```text
Branch and revision
Requirement, work card and stage
User objective and permitted scope
Prerequisites and current status
Allowed paths and relevant sources
Acceptance criteria and exact constraints
Command or question to handle
Expected evidence and receipt location
Required handback fields and next owner
```

**Progress update**

```text
Current candidate revision and fingerprint
Changed paths and stage
Completed commands with exit and receipt/log links
New findings, defects or decisions
Remaining checks or deferrals
Exact next action and owner
```

**Closure handback**

```text
Final candidate revision and fingerprint
Changed paths and acceptance result by criterion
Exact checks, feature/backend, exit code, receipt and log
Independent review verdict and fingerprint
Defects and decisions with linked IDs
Unrun checks and why they remain unrun
Proposed status and record links
Exact next action, owner and command
```

**Research brief**

```text
Question and decision/defect ID
Target branch, revision or runtime
Relevant current-source excerpts
Authoritative sources to consult
Requested alternatives, recommendation, citations and caveats
```

**Repair brief**

```text
Original finding, reviewer, file/line and evidence
Linked defect ID and expected behavior
Candidate revision and allowed repair paths
Acceptance criteria and exact affected checks to rerun
Independent re-review request and required handback
```

**Publication brief**

```text
Explicit authorization from main
Remote and target branch
Exact reviewed candidate revision and fingerprint
Exact paths allowed to stage
Complete commit subject and detailed body
Gate receipts and tracker, defect and decision links
Post-push checks and expected remote revision
```

The subject and body explain the reason, implementation, actual checks/results, remaining deferrals and relevant tracker IDs. The publisher stages only the listed paths, compares the staged path list with the brief, and avoids history rewriting. Main verifies the pushed branch independently.

**Guide-maintenance brief**

```text
Current base revision and current candidate state
Workflow policy or environment paths changed
Role/model pin changes and current visible agent roster
CLI, configuration or activation change
Linked requirement, card, decision, defect or state IDs
Candidate freeze/publication timing
Requested guide sections and final no-delta/report format
```

Read the live RACE policy before trusting a prior brief. The currently loaded `brief <ID>` also includes the last three state events. After accepted work, main records conclusions in the card and linked canonical records rather than treating an agent handback as an update to the tracker.

## Scenario runbook

### Resume an active correctness card

At this snapshot, W053 is active for J09. Its acceptance covers valid homogeneous Flex staging to checked CUDA device zero, pre-discovery validation and budget checks, typed unavailable-device errors on this driverless host, and retention of strict internal CUDA admission. The real CUDA staging parity fixture is prepared for later device evidence. Read the current stage and evidence from W053 before resuming. Use the live dependency graph and status before opening another card.

### Strict lint or smoke assertion fails

RACEJ03 provides a documented same-cycle example. Its first Q1 receipt [`RACEJ03-Q1-a9a4b739cf51.yaml`](docs/race/evidence/RACEJ03/RACEJ03-Q1-a9a4b739cf51.yaml) failed with exit 101. `RACEDEF065` records strict Clippy's `items_after_test_module` finding. The binary entry point was moved before the test module. The repeat Q1 receipt [`RACEJ03-Q1-361558b48f7c.yaml`](docs/race/evidence/RACEJ03/RACEJ03-Q1-361558b48f7c.yaml) passed.

The first I1 receipt [`RACEJ03-I1-334b11323dc8.yaml`](docs/race/evidence/RACEJ03/RACEJ03-I1-334b11323dc8.yaml) failed because an inline smoke assertion expected the word `unknown` for a correctly rejected generation-only flag. The actual parser diagnostic used `unexpected argument`. `RACEDEF066` records the mismatch. The smoke assertion was corrected to check the parser rejection, exit, empty stdout and flag. The repeat I1 receipt [`RACEJ03-I1-b49e649c3721.yaml`](docs/race/evidence/RACEJ03/RACEJ03-I1-b49e649c3721.yaml) passed, and U1 passed on the candidate. The independent reviewer accepted the repaired source and checked receipts before publication. The work log notes that Q1 and I1 corrections preceded final review, so FX and repair re-review stages were Skipped with reasons. A new review finding must go through FX, RV2 and the Q2/U2/I2 checks required by the current cycle policy and RACEDEC056 before publication.

For a future failure, keep the same requirement and development/publication cycle, file and link a defect, diagnose the command or assertion, fix within the brief, rerun the affected checks and obtain independent review before publication. Retry the same stage in the current technical evidence cycle when earlier accepted receipts and review fingerprints still apply. If a pre-review source repair changes the candidate and stales earlier passes, preserve those attempts and start a new technical evidence cycle on the same work card. The helper accepts this only before CL:

```bash
set -euo pipefail
: "${requirement_id:?Set the active requirement ID from the latest work card}"
python3 -B .codex/scripts/race-card.py cycle "$requirement_id"
```

Record IM Passed with the repaired implementation evidence at the start of the new cycle, then replay the ordered applicable Q1/U1/I1 checks and independent review against the new candidate. After an accepted post-review finding, use FX, RV2 and the corresponding Q2/U2/I2 checks. The helper's cycle operation preserves prior attempts. Do not use a new cycle to hide a failure or avoid applicable checks. A failed attempt remains visible and does not advance the expected stage. Never edit the receipt to turn a failed check into Passed.

### Reviewer finds an implementation defect

RACEW045 shows an initial independent review of CUDA source that found a raw-device metadata mismatch and a deferred fixture issue. The source was repaired, CPU Q1/U1 were rechecked, the deferred GPU integration remained Skipped and the independent review accepted the repaired source. RACEW046 records source findings for unavailable CUDA indices and oversized carried summaries, linked to RACEDEF063 and RACEDEF064. CPU preflight and release checks passed, while device verification remained deferred.

Use findings as source evidence and make a scoped repair. For RACEJ01, defects RACEDEF059–RACEDEF062 were recorded as Fixed pending verification. For RACEJ02, RACEDEF063–RACEDEF064 have the same pending device qualification status. The status does not permit claiming CUDA runtime correctness. A current review defect must be repaired and re-reviewed in the same cycle before commit or push, following DEC056. Preserve the candidate fingerprint and receipt links through each recheck.

### Distinguish expected rejection from a failed test

The RACEJ05 matched CPU workload checked valid but mismatched Exact export provenance. The test built a second valid Exact artifact with the same topology and tokenizer but different model/manifest digests, then asserted that the paired comparison returned the expected provenance error with no report on stdout. That negative case is a passing integration test, not a product defect. See [`RACEJ05-I1-8599d8f3c140.yaml`](docs/race/evidence/RACEJ05/RACEJ05-I1-8599d8f3c140.yaml) and [`MATCHED_CACHE_SOURCE.yaml`](docs/race/evidence/RACEJ05/MATCHED_CACHE_SOURCE.yaml).

Read the top-level workflow receipt and its log. Nested commands may intentionally return nonzero while the smoke harness asserts the exact rejection. A workflow-stage receipt is Passed only when the complete runner command exits zero and all nested assertions succeed. File a defect when the observed behavior diverges from the assertion, as in RACEDEF066.

### Candidate or receipt is stale, unstable or missing

Before review or gate, inspect `git status --short --branch`, query `workflow.py fingerprint` and compare the candidate with every final receipt and reviewer fingerprint. A receipt records the HEAD revision and candidate fingerprint. The fingerprint includes the dirty diff and eligible untracked files. `changed_during_run: true` invalidates a stable-run claim. A changed source path, added root guide or changed configuration may make older receipt evidence stale. Re-run checks against the final candidate or record an explicit reason why a stage is inapplicable.

The main-checkout fingerprint excludes `AGENTS.md` and `docs/race/`, which are reviewed separately by main. It includes `dev_workflow.md`. Schedule guide edits before candidate freeze or after publication. If a review or receipt does not match, refresh the work card and brief, rerun affected commands and obtain a review of the updated candidate. If a log is missing or its SHA-256 differs, recover a verified archived receipt/log pair or rerun an authorized command. Do not manufacture a hash or copy unrelated logs into evidence.

`workflow.py check` validates archived/local receipt file paths, result versus exit code, log path and digest. `gate` checks the candidate fingerprint and review evidence. Use those checks to locate the mismatch rather than editing the candidate reference to force a pass.

### Timeout or command cannot start

`workflow.py run` records exit 124 for timeout and exit 127 for an `OSError` when the process cannot start. It still writes the command log and YAML receipt. Keep both and record the actual failure against the next expected stage with a linked defect. For a timeout, inspect whether the command and candidate are stable, then revise the timeout or command only when the brief permits it. A missing executable may be a restored toolchain `PATH` issue. Check the toolchain paths before classifying the failure.

The shell wrapper `race-run-stage.sh` exits if its workflow command fails, so it may stop before writing a work-log attempt. In that case locate the generated `target/race-workflow/<ID>-<STAGE>-<unique>.yaml`, read its receipt path and exit result, and record a Failed stage with its linked defect. The wrapper is for main actor runs. A delegated runner records actor `runner` through the card helper. Main verifies the receipt before advancing.

### Separate CUDA host evidence from device qualification

J06 authorized CUDA-feature host compilation, selected driver-independent fixtures and CLI smoke. Its first strict Clippy run exposed dependency lint scope, followed by actual CubeCL macro and fixture compile errors. The unit suite then exposed a Flex checkpoint restore that selected the default CUDA device for AdamW moments. Main logged RACEDEF067–071 and verified the repairs in the same development cycle with refreshed receipts and independent review. [J06 host evidence](docs/race/evidence/RACEJ06/HOST_VALIDATION.yaml)

RACEH04 remains Deferred and RACEDEF054 remains Open because the workspace exposes no CUDA device for the RACE and Exact cache routes. J09 allows a host to verify Flex admission and pre-discovery errors, but it does not prove that staging or the kernel is correct on CUDA hardware. Mixed placements and autodiff remain rejected, and the internal cache path remains CUDA-resident. Device parity and any performance measurement need separate CUDA evidence. Notify the user before starting a performance requirement under RACEDEC061.

### Blocking decision or unavailable agent

A blocking Proposed decision prevents only its affected requirement from becoming ready. Main records evidence and choices in DECISIONS.yaml. If the choice changes a user-approved goal, model contract, dependency, quality gate or agreed scope, main asks the user before dependent work proceeds. Research can gather evidence while independent approved tasks continue.

Agent names do not guarantee current availability. Check the live roster. Reuse the one `step_analysis` identity and the same `workflow_docs` identity when they are visible. If an identity is absent after restart, recreate it with its exact current pin and handoff from `WORKFLOW.yaml`, `brief`, current revision and linked records. Count it toward four active subagents. If an approved model pin is unavailable, pause that assignment and report it to main. Do not silently switch models or assign publication authority to another role.

The main session can implement or run authorized checks if no coder or runner is available. If that would exceed scope or the necessary hardware/tool is absent, record the blocker and exact next action. The current `generation` and `model_wire` pending-init names have no pin or active assignment in the live policy. Main must provide their role and model before dispatch.

### Restart, worktree and push recovery

After a shell or workspace restart, verify branch, HEAD, Git status, current YAML state, policy diff, ignored output availability, and the toolchain path before assuming a previous process or target artifact survived. Use the read-only resume commands at the top of this guide. The `.burn-toolchain` directory is outside Git and may differ in a new environment. If it is present, restore the shell path as shown above. If it is absent, identify the environment limitation and continue with read-only work. Do not install tools or change environment configuration merely to complete an unrelated documentation step.

Worktrees stay disabled unless the user explicitly re-enables them. If re-enabled, use the disjoint-scope process in `docs/race/worktrees.md`. The first worktree gate can pass with `closure_ready: false`, which authorizes integration review only. Main records integration and runs the final gate to obtain `closure_ready: true` before CL.

If push fails, preserve the authorized candidate and report the exact branch, commit and error. Check the main-approved remote name and branch, then verify local status and whether the remote ref advanced. Do not force push, reset, clean or silently retarget. For an actual GitHub permission denial, main may load the Cloud runtime skill, check the actual push permission state and follow its required recovery sequence before considering a retry. Retry only the original authorized destination and command after its access check succeeds. Main verifies the remote commit with `git ls-remote` before opening dependent work.

### Policy, role or environment changes

When workflow scope, stages, checks, role pins, environment paths, receipt rules, worktree rules or publication steps change, main updates the live policy and linked decision first. Main sends the change details, current revision, changed paths and tracker IDs to `workflow_docs` promptly. The guide update should land before candidate freeze or after publication. If the policy update affects an active candidate, main refreshes its brief and candidate evidence before review. `workflow.py check` and its facts guard help detect YAML, pin or workspace drift. The guide summarizes the corrected policy after main verifies it.

## Maintenance and next-session handoff

Treat this guide as derived, timestamped context. Keep the authority links and current state summary easy to navigate, refresh the affected sections whenever a work-related workflow, role, environment, CLI or configuration change arrives, and report no guide delta when source evidence does not change the guide. Preserve compact links to canonical decisions, defects, state events, work cards, receipts and logs. Do not copy credentials, personal data, checkpoints or bulk build logs into this file.

For the next main session at the audited checkpoint:

1. Read `AGENTS.md`, `docs/race/WORKFLOW.yaml` and the current `git status`. Verify the current revision and publication state.
2. Run the read-only status, check and list queries. Use the current card and its prerequisites, latest receipt and fingerprint.
3. Preserve the recorded scope of J06 and subsequent host checks. Device parity, ownership and measurements need separate CUDA evidence. Check current defect dispositions in `DEFECTS.yaml`.
4. Do not open a new requirement while the eligible list remains empty. Main resolves the next approved scope from the roadmap and user direction.
5. Reuse or recreate `workflow_docs` at `gpt-6-luna` xhigh when this guide needs an update. Provide the current revision, changed paths, role/environment changes and linked tracker IDs. Main reviews and separately authorizes any publication.

The initial guide audit ran read-only status, check, help, brief, list, hook and skill metadata queries and read the relevant source. Later validation belongs to the linked cards and receipts. Main owns review and publication authorization.
