# RACE performance analysis plan

This plan measures RACE against Burn Exact in the same decoder and qualifies native,
serving, and accelerator variants under their own contracts. The initial CPU evaluation
uses the prepared-data training loop. Existing synthetic archives provide diagnostic
baselines. [Reporting specification](performance_reporting.md) · [Historical report](performance_report.html)

## Decisions the evidence must support

1. At each shape, which attention route completes more supervised tokens per measured
   hour, and which part of the training update accounts for the difference?
2. Under the same ordered training work, how do held-out loss, perplexity, accuracy, and
   retrieval compare? How much work and quality does each route reach in an equal time?
3. Where do latency, process memory, or logical workspace limits change the route choice?
   Which results are stable across repeats and which depend on the timing boundary?
4. How do checked prefill, cached decode, actual sampling, and concurrent serving differ
   under matched outputs, tensor residency, and input distributions?
5. Which results transfer to a changed precision, workload, model, or device? Record the
   tested conditions and the evidence needed for each extension.

## What Burn default means

The default of this **example** is PaperRatio. The primary baseline selects
`AttentionConfig::Exact` in the same decoder. The routes share embeddings, projection
shapes, positional encoding, normalization, residuals, FFN, vocabulary projection, and
the training pipeline. Burn supplies the exact softmax operation. RACE changes the
attention equation and introduces the sketch parameters and optional learned scale.

| Comparison | Control and candidate | Valid conclusion |
| --- | --- | --- |
| Algorithm selection | Burn Exact versus composed PaperRatio in the same decoder | Cost and quality for the measured model, workload, and backend |
| Implementation selection | Composed versus native PaperRatio using the same planes, scale, and state | Implementation benefit after forward, gradient, update and cache parity |
| Backend selection | Equivalent verified paths under the same output contract | Backend-specific costs with actual kernel dispatch and memory scope disclosed |
| Stock Burn product | Stock MHA or Transformer against a qualified RACE product route | Product comparison only with an explicit topology, output, cache, optimizer, and workload contract |
| External framework | Pinned upstream RACE or matched PyTorch Exact | External context or a separately qualified same-work comparison |

The archived Flex Exact training uses masked autodiff decomposition. Other devices and
workloads can select another attention strategy. Record the actual dispatch or label it
unavailable. Keep PaperRatio and RepoBucketMean in distinct semantic strata. For an
external parity case, verify effective mask semantics and vocabulary and copy common
weight arrays rather than inferring equality from seed values across frameworks.
[Example defaults](../../examples/race-language-model/src/config.rs#L96)
[Exact autodiff path](../../crates/burn-autodiff/src/ops/module.rs#L2277)
[Flex dispatch](../../crates/burn-flex/src/ops/attention.rs#L47)
[Operator contract](operator_contract.md)

## Experiment matrix

| ID | Workload | Compared paths | Output |
| --- | --- | --- | --- |
| T1 | Short right-padded prepared-data training, peak width 256 | Flex FP32 Exact and composed learned PaperRatio | One measured hour per route, update stages, supervised throughput, peak memory, and equal-work quality |
| T2 | Long right-padded prepared-data training, peak width 1,024 | Same pair and decoder geometry as T1 | One measured hour per route, context sensitivity, stage scaling and equal-work quality |
| T3 | Native training extension of T1 and T2 | Composed and native learned PaperRatio through the same prepared-data loop | One measured hour per route, case and seed after parity and a validated native training selector |
| Q | Quality at common ordered training work | Exact and RACE checkpoints from admitted routes | Per-seed NLL, perplexity, accuracy, retrieval and counterfactuals |
| O | Isolated operator diagnosis | Burn Exact, composed RACE and native RACE where available | Diagnostic assignment, projection, prefix, readout and backward timings with explicit shapes |
| I1 | Checked cached inference | Same-output Exact and RACE on the same device | Prefill and one-token decode, committed work, cache and memory by capacity |
| I2 | Real generation | Equivalent completion contracts on qualified routes | Cold/warm load, tokenization, prefill, sampling, transfer and delivery |
| S | HTTP/SSE serving | Matched services where available, otherwise scoped RACE serving | Load, occupancy, time to first token, inter-token latency, completion, cancellations, tail and memory |
| H04 | Actual CUDA cached generation | Exact and RACE after same-device cache and logit parity | Matched device and host timing, memory, and strategy on qualified hardware |

### Initial CPU campaign

T1 and T2 run through the checked Flex FP32 training CLI. Compare Exact and composed
learned PaperRatio separately at each shape. The first four scored runs need **at least
four productive serial CPU hours**, before setup, warm-up, checkpoint I/O, evaluation,
reporting, or interruptions. Run one full-CPU training process at a time and record actual
affinity, quota, memory limits, and worker settings.

Run the two Burn Exact baselines first, then run both composed RACE counterparts.
The initial single repeat per case-route gives a descriptive per-process result.
Resource telemetry helps identify time-order drift. Use independent repeats with a
reversed route order for reproducibility. Additional repeats keep the one-hour minimum.

| Run position | Scenario | Training route | Measured minimum |
| --- | --- | --- | --- |
| 1 | T1, 256 positions | Burn Exact baseline | 1 hour |
| 2 | T2, 1,024 positions | Burn Exact baseline | 1 hour |
| 3 | T1, 256 positions | Composed learned PaperRatio | 1 hour |
| 4 | T2, 1,024 positions | Composed learned PaperRatio | 1 hour |

| Factor | Required scenarios and controls | Separately qualified scenarios |
| --- | --- | --- |
| Context and mask | T1 and T2 each mix full-length and seven-eighths-length documents, with the same prepared windows and target masks within each pair. | Qualify 2,048, 4,096 and 8,192 with the same geometry and live fit criteria before scoring. Investigate padding density separately at fixed width and useful work. |
| Model and data | Fix the decoder size, shared initial weights, tokenizer, position encoding, corpus grammar and within-case split. Use distinct training, validation and test documents. | Use representative language data and independent seeds for claims beyond synthetic data while preserving the decoder size. |
| Update work | Match batch two, accumulation one, AdamW, constant learning rate, ordered groups and an eight-epoch quality checkpoint. Evaluate fixed-time quality at the actual cutoff separately. | Run changes in batch, accumulation, schedule and checkpoint frequency as their own paired cells. |
| Backend and route | Use one Flex FP32 release process with all effective CPU workers, from the same checked executables. | Use measured parity to qualify native PaperRatio, stock Burn product comparisons or other backends, precision and CUDA. |
| Inference and serving | Use the approved output, token, cache, service and load controls from the experiment matrix. | Establish distinct cache/latency capability at the qualified longer contexts and native or CUDA device paths. |

| Setting | First campaign |
| --- | --- |
| Decoder | One fixed model size. Two layers, width 64, four query and K/V heads, head width and rotary width 16, FFN 128, vocabulary 64, rotary base 10,000. There are 74,048 shared trainable weights. Learned PaperRatio adds two trainable scalars and 288 frozen plane values. The parameter shapes stay fixed while context capacity follows the case. |
| Data | Deterministic prepared synthetic data through the normal loader and collation. Fix tokenizer, document and split digests; use full and shorter windows; preserve the ordered target IDs and effective masks across the pair. Distinguish training and held-out datasets. |
| Execution | Flex FP32, release binary, batch size two, one microbatch per update. Record effective CPU workers; consume the full allocation for each scored process. Report useful targets, input tokens and padded positions separately. |
| Optimizer | AdamW defaults and fixed LR 0.001 with zero learning-rate warm-up updates. Keep finite-value checks, target counts and group boundaries aligned within each case. |
| Seeds and state | Data order 29, weight seed 42, plane seed 99. Verify shared initialization and report the RACE-specific learned scale. Record archive identities and loader configuration. |
| RACE | Learned PaperRatio with three tables and three planes per table, giving 24 slots. Set the shared RACE logical forward budget to 67,108,864 bytes (64 MiB). The Exact config omits this field. Verify batch-two admission at both widths; this budget describes modeled forward workspace. |
| Warm-up | Train two complete deterministic warm-up groups, retain their committed model/optimizer and data cursor, and resume measurement from that state. Count their targets in the common quality prefix and exclude their wall time from the measured hour. |
| Completion | First committed update group at or beyond 3,600 measured seconds. Record the actual boundary, overshoot and committed work. Export the exact cutoff weights before further updates and score the verified export outside the training clock. Label a later completed-epoch boundary with its own counters and continuation time. |

T1 covers the shorter regime in which data and validation costs can dominate. T2
raises context while holding topology and execution settings stable. Prepared windows
and padding can differ between the width cases, so compare routes within each case and
report the window/shape change between cases. A
representative text corpus, padding-density sweep, accumulation,
schedule, and checkpoint/recovery stress are explicit extension dimensions. Declare
each extension's control, candidate, dataset, full shape, seed, run command or missing
harness, admission, parity, success conditions and minimum hours before its formal
measurement. Each scored training use case and route receives the same one-hour
minimum per seed and repeat. Diagnostic smoke and fit checks keep their own scope.

### Longer-context admission through 8,192 positions

Keep T1 and T2 as the initial paired comparisons. Qualify longer-context candidates
at 2,048, 4,096 and 8,192 in increasing order, with 8,192 as the ceiling. Each candidate
retains the two-layer, batch-two, Flex FP32 geometry. At every candidate length,
require both routes to handle the same verified width, masks, shared initialization
and effective worker count and to finish an actual finite backward and AdamW update.
Run one process at a time and record memory, available cgroup headroom, pressure,
workspace admission, and update duration. If a route fails, record the observed
failure and check feasibility before trying the next width.

| Candidate positions | One Exact FP32 score tensor | Estimated composed RACE logical forward workspace |
| --- | ---: | ---: |
| 2,048 | 128 MiB | 104.7 MiB |
| 4,096 | 512 MiB | 209.4 MiB |
| 8,192 | 2,048 MiB | 418.8 MiB |

These calculations scope one dense Exact score tensor and the checked RACE logical
forward workspace. Record actual process peaks including both decoder layers, backward
state and optimizer. Qualify a 512 MiB logical workspace ceiling for the extended RACE
cases. The original T1/T2 campaign keeps its 64 MiB ceiling. Publish the admission
observations first. Each width selected for a formal comparison receives the same
one-hour minimum per route after the advance performance notice.
[Archived 2,048-position training evidence](evidence/RACEI02/FLEX_TRAINING.yaml)

The bounded CPU fit probe passed batch-two updates for both routes at 256, 1,024,
2,048, 4,096 and 8,192 positions with four effective CPU workers. At 8,192, each
route processed 16,384 supervised targets. Sampled process RSS reached 14.2 GiB
for Exact and 491 MiB for composed RACE, with zero cgroup OOM events during the
commands. A single committed update qualifies this geometry for longer measured-mode
preflight. Use the observed wall time to choose an attainable common checkpoint
before starting the longer scored runs. [Fit record](evidence/RACEI08/MODEL_FIT.yaml)

### Admission and parity

- Pin release artifacts, source and lockfile hashes, build features, actual backend
  and dispatch, dtype, host limits, and input and model digests.
- Confirm shared named weights, masks, position convention, input shape, supervised
  counts and ordered workload. Verify decoding and training both target the intended
  same-output or different-algorithm contract.
- Preflight finite forward and backward, valid gradients, one committed optimizer
  group, data identity, and resume counters. Record invalid configurations, typed
  limits and resource failures as outcomes with their actual scope.
- For same-equation routes compare logits or projected context, gradients, summaries,
  and a full update or decode transition with specified numeric tolerances. Cover
  padding, masked inputs, learned scale, and the proposed precision. For Exact versus
  PaperRatio use empirical quality evaluation rather than a numerical equivalence gate.

## Training instrumentation and one-hour accounting

Measure the existing verified prepared-data update loop, including collation, decoder,
NLL, backward, gradient collection and admission, accumulation and AdamW. The current
CLI uses completed epoch boundaries and retains step/window details in its final report.
A wall-clock wrapper alone cannot guarantee a committed one-hour training interval.
The evaluation code needs a monotonic update-group clock, a complete-update stop
condition, bounded output, and checkpoint/evaluation handling at compatible boundaries.
[Update loop](../../examples/race-language-model/src/training.rs#L784)
[Checkpoint boundary](../../examples/race-language-model/src/training.rs#L604)

Record controlled stage timings or separate diagnostic spans for:

- Data verification, token preparation and batching, padding, collation, and input copies.
- Decoder projections, position handling, assignment construction, prefix/readout, FFN,
  vocabulary projection and loss.
- Backward, gradient collection, reductions and finite checks, accumulation and AdamW.
- Warm-up, startup, evaluation, checkpoint pack/write/sync, report writing and downtime.

Persist counters and durations through complete updates. Keep failed or rolled-back
group time separate. For asynchronous paths, settle prior work before starting a
measured span and complete the required queued work before ending it. Match the
readback and synchronization boundary on both routes. Timing ranges are monotonic and
scoped, with nested or overlapping phases labeled. Record the instrumentation mode
and its overhead in a separate clean comparison. Use device timing, host wall time
and sampled CPU profiles as distinct signals.
[Burn device profiling](../../crates/burn-tensor/src/device.rs#L622)
[Component profiling](../../burn-book/src/performance/profiling.md)

Each formal use case, route, seed and repeat must independently reach **3,600 measured
seconds of successful training groups** after warm-up. Continue to a safe checkpoint
boundary if needed, and record that continuation and its costs. Report total end-to-end
elapsed time and throughput as well as the measured-update rate. Keep failed runs,
interruptions and partial samples labeled. Restore verified committed state when a
resume is part of the protocol, and retain provenance and elapsed accounting for each
segment.

Capture quality separately at a common ordered supervised-target prefix with identical
optimization groups. Choose attainable common checkpoint/evaluation boundaries before
comparing. Compare fixed-time quality separately from equal-work quality. For
time-to-quality, predefine the scoring metric and threshold, use a fixed held-out
split, and report a censored observation if the route fails to reach the target.

### Statistics and resource attribution

| Signal | Recording and validity |
| --- | --- |
| Throughput | Completed supervised targets divided by measured successful group wall time. Also show update rate, padded inputs, and full-process throughput. |
| Latency | p50, p95, sample count and distribution from raw values; use the declared estimator. Report between-run variation and placement/order effects. |
| Process memory | Per isolated process, including data, model, gradients, optimizer and allocator. Record startup, warmed and measured high water separately. |
| Logical memory | Workspace limit, expected and actual shape, persistent caches/summaries and typed admission. A checked budget limit is a distinct outcome from allocator failure. |
| Device memory | Separate per-route allocation and reserved/peak counters on a qualified device. Label shared allocator snapshots as pair-scoped. |
| Quality | Per-seed NLL, perplexity, token accuracy, task-level scores, retrieval and counterfactual checks at common work. Include denominators and individual seeds. |

Use route/process repeats for uncertainty; thousands of updates in one process are
dependent observations. Report variation and raw distributions before judging a small
change. Keep inference stage tokens, supervised targets and emitted serving tokens
distinct. Separate milliseconds from microseconds and byte counts from MiB.

## Inference, serving, and accelerator evaluation

The matched comparator checks paired artifact provenance, topology, tokenizer and output
shape. Use last-row logits for both routes in the paired prefill comparison. Vary prompt
length at fixed capacity and capacity at fixed prompt length. The legacy archive mixes
all-row Exact and last-row RACE prefill so it remains a scoped checked-API comparison.
Record session allocation, prefill, single-token and chunk decode, finite checks and
commit, throughput and logical cache. Compare against the full-forward reference for
each route. Reuse common forced tokens for kernel and cache timing.
[Matched comparator](../../examples/race-language-model/examples/race-cache-bench.rs#L294)
[Legacy cache evidence](evidence/RACEI02/FLEX_CACHE.yaml)

Measure real generation separately with load, tokenization, cache allocation, prefill,
logits readback, sampling, text conversion, and completion. Align stop policy and output
contract. Show cold and warm starts. In serving, fix input and generation distributions,
load shape, concurrency, transport and sample policy. Trace admission, queueing, batch
width and occupancy, cache and sampling time, backpressure, cancellation and delivery.
For offered load, divide completed tokens/requests by the same concurrent-round wall
denominator. Distinguish request tails from backend device events.
[Serving protocol](evidence/RACEF05/FLEX_SERVING.yaml)

H04 needs an exposed CUDA device, driver, and same-device verified RACE and Exact cache
parity. Record actual CUDA strategy, residency, synchronization, transfers and warmed
kernel cost. Separate the explicit public Flex-to-CUDA staging bridge from cached
CUDA-resident inference. CUDA training adds device-resident decoder/backward/optimizer
qualification, precision and state parity. A GPU serving claim needs its own qualified
batched route and load traces. [H04 hardware gate](evidence/RACEH04/HARDWARE.yaml)
[Flex-to-CUDA host verification](evidence/RACEJ09/FLEX_CUDA_HOST.yaml)

## Delivery, execution and acceptance order

1. Publish the reviewed blueprint, this plan, the historical HTML report and the Python
   renderer. Keep each archived workload in its original scope.
2. Complete and review the evaluation code before timed work. Validate its real update-loop
   clock, completed-step accounting, checkpoint/evaluation handling, machine and fixture
   provenance, report ingestion, and bounded functional smoke path. Smoke evidence
   remains scoped to harness correctness.
3. Announce the CPU use cases, routes, hardware and minimum productive duration before
   starting their evaluation. Keep one serial, full-CPU process per run and verify
   the branch and release artifact. [Performance notice](DECISIONS.yaml)
4. Verify each completed run against clock, commit and token invariants. Recompute reports
   from the archived or generated measurements, with source and resolved configuration
   for every chart and table. Attach or link the visual and detailed interpretation.
5. Rank follow-up experiments from measured stage costs. First candidates for investigation
   are collation, gradient finite scans, assignment and prefix work, vocabulary loss,
   cache copying, sampling readback, and queue/occupancy. Keep hypotheses labeled until
   measurements support an attribution.

The run record binds source revision, lockfile and binary hashes, command, features,
release profile, host limits, actual route/strategy, dtype/device, model/seed, data and
artifact digests, raw time/counters, memory scope and failure status. A comparison record
also binds the control and candidate, aligned workloads, outputs, acceptance criteria
and statistics. Final review independently recomputes representative results and
verifies units, scope and missing measurements. [Reporting review](performance_reporting.md#report-build-and-review)

## Reproducing the initial CPU campaign

Build the Flex FP32 CLI and held-out evaluator with the same locked dependencies and
release profile. Use the full effective CPU allocation for Cargo and for the training
process. Run the Python driver from the checkout.

```sh
cargo +stable build --offline --locked --release -p race-language-model \
  --no-default-features --features flex,autodiff \
  --bin race-language-model --example race-quality-eval

python3 -B race/scripts/race-performance-evaluate.py --smoke \
  --binary target/release/race-language-model \
  --evaluator target/release/examples/race-quality-eval \
  --output target/race-performance/smoke
```

The smoke uses the real 256- and 1,024-position collator widths, 12 synthetic documents
per case, two committed warm-up updates, a 20 ms active-time cutoff and one common
completed epoch. The scored mode uses 160 documents per case, eight common completed
epochs and a minimum of 3,600 active seconds per route. Each corpus inserts recurring
short token patterns and places randomized key-value facts near the start and their
queries near the end. Whole-corpus scoring covers all supervised targets. Use the
separate retrieval protocol for answer-only fidelity.

Run the same driver with `--fit` and a separate output directory to verify one complete
optimizer update for each route at every width from 256 through the conditional
8,192-position ceiling. Fit evidence checks actual batch-two shapes and finite gradients.
For longer contexts, the probe applies a Linux address-space limit based on live cgroup
headroom and records 100 ms process samples and memory events. It stops escalation at
the first mismatched or unqualified width. The model stays at 74,048 shared trainable
weights throughout. `fit-summary.json` records each outcome. Formal extension admission
still requires bounded measured-mode and checkpoint checks at its selected width.

After the performance notice and successful reviewed smoke, use `--scored` and a new
output directory in the same command. Add `--build-receipt` with the successful locked
release build receipt. The build log records `RELEASE_TRAINING_SHA256` and
`RELEASE_EVALUATOR_SHA256` followed by the executable digests. The driver removes external device overrides,
pins effective worker counts, serializes the four runs and retains each route's raw
group trace and artifact digests under `target`. Restart an interrupted campaign with
the same arguments and `--resume` to verify completed routes and retry an incomplete
route. A resumed completed route still supplies one continuous measured segment.

### Output and retention

Choose a campaign directory such as `target/race-performance/i09-cpu`. The root
`target` rule in [`.gitignore`](../../.gitignore) covers that directory and
`target/race-workflow/`. Each scenario and attempt retains its command, stdout,
stderr and process samples. Its `trained/groups.jsonl` records committed groups,
and its artifact directories retain the cutoff weights, common checkpoint and scored
exports. `campaign.json` and `performance_report.html` sit in the campaign root.
Save the reviewed, compact reports and receipt excerpts under `docs/race/` for
publication. The bulk traces, training checkpoints and process logs stay in the
ignored campaign directory.

Each run records the guest OS and kernel, CPU model, architecture, topology and visible
instruction flags, NUMA, affinity, effective quotas, memory and swap limits, toolchain,
release features and binary hashes. Linux telemetry samples process RSS and thread count
every five seconds outside the update-group timer and retains the lower-frequency trace.
Full subprocess CPU, faults, context switches and block-operation counts come from
child resource usage. CPU time sums across workers and can exceed elapsed wall time.
Cgroup throttling and memory events are shared by the environment. Compare those with
the process-specific counts before attributing a difference to either route.

The driver writes `campaign.json` after all four cases and routes have passed validation.
Rerender independently with `python3 -B race/scripts/race-performance-report.py --campaign`
followed by the campaign JSON path and `--output` with an HTML path. Add `--analysis`
with an authored HTML fragment to include reviewed interpretation. The report keeps
per-update timing, equal-work quality, cutoff quality and execution provenance distinct.
The selection and collation, forward/backward/gradient admission, and AdamW and cleanup
spans partition the successfully committed update clock. Process wall time includes
those spans and other work. A lifetime RSS high-water mark and periodic current RSS
samples describe different intervals and appear with their respective scopes. Linux
`VmHWM` readings are approximate. Preserve the raw snapshots and their maximum without
requiring the snapshots to be monotonic.
The separate [historical report](performance_report.html) is unchanged by campaign generation.
