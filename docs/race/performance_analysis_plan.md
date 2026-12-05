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

Predeclare counterbalanced order, Exact then RACE for T1, and RACE then Exact for T2.
The initial single repeat per case-route gives a descriptive per-process result. Use
additional independent repeats, including the reversed order at each shape, to
qualify reproducibility. Additional repeats keep the one-hour minimum.

| Setting | First campaign |
| --- | --- |
| Decoder | Two layers, width 64, four query and K/V heads, head width and rotary width 16, FFN 128, vocabulary 64, rotary base 10,000. Capacity equals the case width. Archive resolved configuration for each route. |
| Data | Deterministic prepared synthetic data through the normal loader and collation. Fix tokenizer, document and split digests; use full and shorter windows; preserve the ordered target IDs and effective masks across the pair. Distinguish training and held-out datasets. |
| Execution | Flex FP32, release binary, batch size two, one microbatch per update. Record effective CPU workers; consume the full allocation for each scored process. Report useful targets, input tokens and padded positions separately. |
| Optimizer | AdamW defaults and fixed LR 0.001 with zero learning-rate warm-up updates. Keep finite-value checks, target counts and group boundaries aligned within each case. |
| Seeds and state | Data order 29, weight seed 42, plane seed 99. Verify shared initialization and report the RACE-specific learned scale. Record archive identities and loader configuration. |
| RACE | Learned PaperRatio with three tables and three planes per table, giving 24 slots. Set the shared RACE logical forward budget to 67,108,864 bytes (64 MiB). The Exact config omits this field. Verify batch-two admission at both widths; this budget describes modeled forward workspace. |
| Warm-up | Train two complete deterministic warm-up groups, retain their committed model/optimizer and data cursor, and resume measurement from that state. Count their targets in the common quality prefix and exclude their wall time from the measured hour. |
| Completion | First committed update group at or beyond 3,600 measured seconds. Record the actual boundary, overshoot and committed work. Evaluate the hour-stop model in-process before further updates, or label its quality unavailable. Label a later completed-epoch checkpoint with its own counters and continuation time. |

T1 covers the shorter regime in which data and validation costs can dominate. T2
raises context while holding topology and execution settings stable. Prepared windows
and padding can differ between the width cases, so compare routes within each case and
report the window/shape change between cases. A
representative text corpus, larger vocabulary/model, padding-density sweep, accumulation,
schedule, and checkpoint/recovery stress are explicit extension dimensions. Declare
each extension's control, candidate, dataset, full shape, seed, run command or missing
harness, admission, parity, success conditions and minimum hours before its formal
measurement. Each scored training use case and route receives the same one-hour
minimum per seed and repeat. Diagnostic smoke and fit checks keep their own scope.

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
