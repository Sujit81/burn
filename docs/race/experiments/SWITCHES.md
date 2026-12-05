# Opt-in experiment switch contract

RACEI39 implements the separate feature-gated admission example for
`inspect` and `preflight`. RACEI40 implements the supervised frozen
`probe` for the five core arms. RACEI43 adds the separate EXP05 training,
calibration and scoring switches below. Optional sampling controls, candidate
resume and serving remain contracts for later implementation. The repository gates
the experimental boundary kernel with
`paper-ratio-boundary-experiment`, uses explicit `TrialRoute` values in
`tinystories-trial`, and checks that the learned PaperRatio trial profile
has three tables and three planes per table. The campaign must preserve
those controls and DEC077's supplied PaperRatio semantics, caches and
dispatch. [Existing features](../../../examples/race-language-model/Cargo.toml) ·
[Trial route and config check](../../../examples/race-language-model/src/model/tinystories_trial.rs) ·
[Boundary diagnostic selector](../../../examples/race-language-model/src/paper_ratio_boundary_experiment/switch.rs) ·
[DEC077](../DECISIONS.yaml)

## EXP05 key-norm profile

Build with `key-norm-gate-v1` and pass both `--route
experimental-key-norm-gate-v1` and `--key-norm-calibration <file>` to
`tinystories-trial`. Generate the frozen scale file with the campaign-only
`race-key-norm-gate calibrate` example command. Use `race-key-norm-gate
evaluate` on the resulting model-only export. The export manifest and
Burnpack bind the calibration and profile. Candidate and ordinary scorers
reject the other profile's export, and the candidate rejects resume.
[Qualification and study registration](RACEEXP05-norm-information/TRAINING_REGISTRATION.md)

The frozen `query-norm-sharpness-v1` treatment uses the separate campaign
probe and its registered captures. It changes only the query assignment
temperature. The probe runs the raw reference, unchanged P3/L3, the
entropy-matched constant control and the query-dependent candidate.
[Query-sharpness spec](RACEEXP05-norm-information/query-norm-spec.json)

## EXP03 nested table capacity

The `nested-p3-l6-v1` campaign probe appends three independent tables to
the three saved tables at fixed beta, then uses one normalization. The
explicit spec binds the exact captures and eight six-table draws. Its
primary comparison uses only the three held-out stories. The packed
8,096-position training fixture is a separate numerical diagnostic.
[Nested L6 spec](RACEEXP03-sketch-capacity/nested-l6-spec.json)

## EXP11 positive Gaussian features

The `positive-gaussian-f48-v1` frozen probe requires the registered
`feature_draws` and exact held-out captures. It compares raw softmax,
saved P3/L3 and eight positive feature banks at a fixed width of 48.
Each bank uses stable log-domain affinity computation and one causal
row normalization. [Positive F48 spec](RACEEXP11-softmax-features/positive-f48-spec.json)

## EXP04 symmetric assignment beta

The `symmetric-beta-v1` frozen probe binds exact captures and uses four
arms. Raw softmax and saved P3/L3 are the references. The other two arms
apply fixed half and double multipliers to beta in both query and key
assignments while keeping the saved planes and 24-slot shape.
[Symmetric beta spec](RACEEXP04-temperature/symmetric-beta-spec.json)

For the trainable profile build with `double-beta-v1` and use
`tinystories-trial --route experimental-double-beta-v1`. The multiplier
is fixed at two on learned softplus beta for both assignments. The
distinct `race-double-beta-v1` evaluator accepts the candidate model-only
artifact. Resume remains outside this qualification.
[Trainable qualification](RACEEXP04-temperature/DOUBLE_BETA_QUALIFICATION.md)

## EXP10 final-layer recent-key attribution

The opt-in `last-layer-recency-v1` probe selects the nine registered
validation captures with the `race-quality-experiments` feature. It
scores the ordinary final layer, recombined P3/L3, raw softmax, and the
two recent-key substitutions at a fixed 64-key window. The probe checks
bitwise reinsertion of saved context through the ordinary decoder and
requires identical next-token targets. All replacements are local to the
diagnostic. [Executable spec](RACEEXP10-recency-hybrid/recency-attribution-spec.json) ·
[Registration](RACEEXP10-recency-hybrid/LAST_LAYER_ATTRIBUTION.yaml)

## EXP06 final-layer RoPE shift

The opt-in `final-layer-rope-shift-v1` probe applies common offsets of
256 and 1,024 to the frozen final-layer Q and K, preserving the saved
sketch bank and causal keys. It scores the shifted contexts through the
same decoder replay and verifies raw dot-product invariance. Use the
registered probe specification with the `race-quality-experiments`
feature. [Executable spec](RACEEXP06-plane-geometry/rope-shift-spec.json) ·
[Registration](RACEEXP06-plane-geometry/ROPE_SHIFT_REGISTRATION.yaml)

The `table-phase-bank-v1` treatment selects one static three-table plane rotation at the same 24 slot count. It measures quality at zero and shifted offsets on the registered fresh cohort, and checks full-bank co-rotation only as an algebraic control. [Executable spec](RACEEXP06-plane-geometry/table-phase-spec.json) · [Registration](RACEEXP06-plane-geometry/TABLE_PHASE_REGISTRATION.yaml)

## EXP12 frozen reciprocal readouts

The separate `race-frozen-transfer` example requires `race-quality-experiments` and the registered `frozen-reciprocal-readout-v1` specification. `preflight` verifies the archive pairs and held-out spans. `probe` scores the four complete decoder schedules on each frozen recipient. The paired sketch planes and temperatures are reused from the matching archived P3/L3 model. [Executable spec](RACEEXP12-transfer-distillation/frozen-transfer-spec.json) · [Registration](RACEEXP12-transfer-distillation/FROZEN_TRANSFER_REGISTRATION.yaml)

## Two levels of opt-in

| Level | Proposed switch | Required behavior |
| --- | --- | --- |
| Build | Cargo feature `race-quality-experiments` on a separate example `race-quality-experiment` | The example requires the feature. Existing defaults and supplied binaries retain their feature graph and ordinary route options. The campaign may reuse existing trial and diagnostic capabilities as dependencies. |
| Run | Explicit `--spec <file>` plus exactly one stage command such as `inspect`, `probe`, `train`, or `evaluate` | Load one versioned spec, resolve all defaults inside that spec, print or record resolved selectors, then admit the requested stage. An available profile runs only when explicitly selected. A disabled or unsupported profile fails before outputs or training start. |

A spec selects a known control with `attention.profile` set to
`experimental-p3-l3-v1`, `burn-exact-v1` or `supplied-paper-ratio-v1`.
Those identifiers refer to the current control semantics.
A candidate is enabled by explicitly selecting its own new semantic profile
or recipe in a spec. Presence in a build leaves it inactive. The inspect
command resolves the spec and reports availability without loading the
dataset or launching work. A misspelled ID, unavailable operation, or
incompatible parameter combination fails directly. All names and examples
for execution are proposed and stages will be added with implementation.
The shipped admission CLI takes a strict version-one JSON spec and prints
the resolved spec digest and model verification status. See the
[registered EXP01 spec](RACEEXP01-frozen-operators/INPUTS.md).

| Experiment | Where its treatment is selected |
| --- | --- |
| RACEEXP01 frozen operators | Probe spec selects a bounded set of oracle arms. Each arm consumes the same capture and carries its own name in the receipt. |
| RACEEXP02 matched controls | Baseline attention profile IDs listed above. A matched run uses one profile per process. |
| RACEEXP03–07 sketch, beta, norm, planes, readout | Versioned attention profile with typed sketch shape, temperature policy, feature equation or accumulator options. Equation changes and conservative implementation variants have distinct identity rules. |
| RACEEXP08–09 packing, optimizer and schedule | Named recipe fields on the same attention profile. One registered treatment per paired trial. |
| RACEEXP10–11 local/global and positive softmax features | Separate versioned attention profiles with explicit feature-map and cache-state parameters. |
| RACEEXP12 transfer and distillation | Explicit transfer mapping and teacher-loss recipe, with teacher artifact binding for supervision. |
| RACEEXP13 confirmation | Frozen spec from one reviewed candidate and two separate control specs. No profile promotion through a command-line default. |

## Strategy selection and scope

Use a small typed profile enum with per-variant parameter structs and an
exhaustive match at setup. Keep candidate operators under a campaign-only
module, reusing decoder projections, position handling, loss accounting
and verified loaders where their contracts fit. Resolve each approved
strategy before entering the training or evaluation loop. Keep current
`TrialRoute` and production `AttentionConfig` stable. Existing baseline
routes can be called directly through their current entry points. No
per-token switch, untyped plugin loader, or parallel boolean flags that can
enable conflicting strategies are needed.

Separate operator semantics from an implementation selection. A change in
feature equation, positivity or denominator behavior, masking, recurrence,
parameter shape/meaning, or position/cache treatment gets a new semantic
ID. A different kernel can share a semantic ID only after parity within
declared bounds. Training recipe selection is orthogonal, with baseline
and one registered treatment per comparison. An explicit confirmation
spec may combine previously reviewed treatments and retains rollback specs
for each original control. Per-lane modes are outside the first design.

Suggested shape of a resolved spec, shown for documentation only:

```yaml
schema_version: 1
experiment_id: RACEEXP01
stage: probe
attention:
  profile: experimental-p3-l3-v1
  implementation: boundary-scan
recipe:
  profile: frozen-input-v1
seed_tuple: {data: 29, weights: 42, planes: 99}
```

The final executable spec explicitly binds artifacts, inputs, budgets and
stage as well. Serialize the effective settings deterministically before
hashing. The experiment ID is a provenance key. Admission uses the actual
profile, backend, saved metadata and checked budgets. A failure leaves the
selected profile as failed. It never becomes Exact or supplied PaperRatio.
The CLI stage must match the resolved spec before work begins.

## Artifacts, resume and caches

- A campaign checkpoint records format version, semantic ID and resolved
  semantic parameters, parameter shapes, tokenizer/data IDs, training
  recipe, optimizer kind and state, committed steps and targets, input
  order and implementation/evidence fingerprints. A model-only export
  carries the metadata needed for inference and is distinct from resume.
- Preserve old model and restart formats. An existing artifact may load
  through its existing verified control path. No controller guesses a
  new profile from tensor shape or uses an old cache with new semantics.
  Explicit transfer is a separate operation with a named mapping,
  unmatched-parameter report, state initialization and fresh optimizer.
- Resume requires a compatible semantics and recipe, matching checkpoint
  binding and optimizer/work state. Changing backend or implementation
  requires a verified compatibility rule, otherwise reject resume.
  Operational output paths and additional allotted wall time can be
  separate from immutable compatibility keys.
- A cache binds model/checkpoint digest, semantic profile, feature and
  state parameters, layout/dtype/device, absolute position and any rolling
  state. A profile, weight, cache geometry or incompatible route change
  requires a fresh prefill. Keep cache serialization versioned if added.
- Commit each training step, trace boundary and checkpoint coherently. Stage
  updates and snapshot contents before publication. Rejected or interrupted
  work preserves the previous committed boundary and resumes only from a
  complete matching checkpoint. Stage cache append state and cursor updates
  together, and preserve both on failed append. On budget or deadline stop,
  stop and reap the run child, preserve partial evidence, and record the last
  committed state separately from partial work.
- A training-only profile refuses prefill/generation/evaluation modes it
  cannot execute honestly. Candidate quality scoring must use the candidate
  profile, with same-model full-path versus cache parity before serving
  qualification.

## Verification before implementation promotion

Check the feature-off build and rejection behavior, feature-on baseline
and one variant, bad-profile/unsupported backend and budget failures,
deliberate off/on reruns, ordinary CLI/default regression, exact selector
receipts, old checkpoint loading, cross-profile resume/cache rejection,
injected mid-stage failure and retry from the last committed state versus an
uninterrupted reference, and full-versus-cached parity for any implemented
serving path. Use
release locked checks and independent review. Keep the feature and
baseline defaults stable when a candidate is rejected. A rejected branch
stays off unless explicitly selected for reproduction.
