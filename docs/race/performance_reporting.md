# RACE performance reporting specification

This document defines the analysis plan, report layout, numeric pipeline, and review gates. The
grand plan will live in `performance_analysis_plan.md`. The results and interpretation will live
in the standalone `performance_report.html`. The HTML format supports line charts, accessible data
tables, expandable configuration details, print output, and an offline reading experience.

## Scope and deliverables

1. Review this specification before drafting the analysis plan or rendering the report.
2. Write the grand plan for training, model quality, inference, serving, resource use, and the
   conditions under which RACE versus Burn Exact is a valid comparison.
3. Render an initial report from the checked-in evidence. Connect each result to its original
   configuration and timing boundary. Show missing measurements and the work needed to qualify them.

The first report covers archived measurements. The one-hour campaign is the future measurement
protocol. Announce its workload and hardware prerequisites before starting it under the existing
performance notice decision. [RACEDEC061](DECISIONS.yaml)

## Comparison contract

| Comparison | What it answers | Required controls |
| --- | --- | --- |
| Matched decoder, Burn Exact versus RACE | Cost and quality of choosing a different attention algorithm for the same model family | Shared topology and common initialization, data order and effective masks, dtype, device, build, optimizer, token budget, and output contract. Record RACE-only parameters and the actual Exact dispatch strategy. |
| Composed RACE versus native RACE | Benefit of changing the implementation of the same RACE semantics | Same mode, planes, scale, weights, inputs and outputs. Verify forward, gradient and update parity before timing. |
| Default user-facing paths | What users experience when running equivalent supported training or generation workflows | Record the commands and resolved defaults. Compare the same observable work, including projected output rows, readbacks and safety checks. Report route-specific default choices explicitly. |
| Optimized Exact versus optimized RACE | Comparison of deployable implementations on one qualified backend | Pin actual kernels, fusion, precision and hardware. Check same-route parity, aligned output contracts and quality gates. |
| Stock Burn module or external framework | Scope-specific reference beyond the matched RACE decoder | Qualify topology, outputs, features, versions, and device strategy separately. Treat upstream numbers as external evidence. |

In this project, **Burn Exact** means exact softmax attention in the same RACE example decoder,
using the selected Burn backend implementation. The example's default configuration already
selects PaperRatio. A benchmark of the stock Burn multi-head attention module or Transformer
preset therefore has its own row and measurement contract. Use Exact as an algorithm baseline.
Use composed versus native RACE for numerical parity within a RACE equation.
[Example defaults](../../examples/race-language-model/src/config.rs#L96)
[Stock Burn attention](../../crates/burn-nn/src/modules/attention/mha.rs#L224)

A baseline label must carry the effective backend, algorithm, attention strategy, dtype, and
workload scope. Historical masked Flex training is an Exact autodiff decomposition baseline.
Archive rows comparing legacy Exact all-row prefill with RACE last-row prefill remain useful for
those APIs and receive an explicit comparability flag. The matched last-row comparator is the
entry point for a same-output comparison. [Training benchmark](../../examples/race-language-model/examples/race-train-bench.rs#L50)
[Matched cache benchmark](../../examples/race-language-model/examples/race-cache-bench.rs#L294)

## One-hour training requirement

Each independently scored combination of training use case, route, seed and repeat carries
**at least 3,600 seconds of measured training**. A repeat must meet the minimum on its own,
even when the report aggregates repeats. Start after setup and warm-up. End at the first
complete successful optimizer group at or beyond the threshold. Record completed updates,
input and supervised token counts, interruptions, and boundary overrun. Use the same explicit
warm-up policy across routes. Restore the agreed model, optimizer, RNG, and data cursor
before scoring, or declare identical counted warm-up work and its starting-state effect.

Use monotonic elapsed time for the actual training update loop, including collation, forward,
loss, backward, gradient checks, accumulation, and optimizer work. On asynchronous backends,
settle prior work before starting a measured span and complete its required queued work before
stopping it. Use the same synchronization and readback boundary across routes. Credit
only completed training groups toward the duration minimum. Retain failed or rolled-back
group time separately. Record requested and committed updates and interrupted and resumed
ranges. Report evaluation, checkpoint
pack and I/O, report writing, and downtime in separate spans, alongside total elapsed
run time and end-to-end throughput. Give a shorter or failed run its own status and elapsed
time. Qualify repeats independently of diagnostic pilots.

Publish two distinct training comparisons:

- **Fixed-time performance** measures productive updates, supervised targets and wall time under
  the one-hour protocol. Completed work can differ by route.
- **Matched-work quality** uses an identical ordered supervised-target prefix, aligned optimizer
  group boundaries, and the same evaluation split. Report the valid-target and update counts.
  Use an update count as a work proxy only when groups and their target counts match.
  Compare checkpoints at the common budget. Define the quality target and evaluate
  time-to-target separately when suitable.

Old short runs stay visible as diagnostic evidence. The historical archive does not supply a
completed one-hour campaign. Each planned use case must name the candidate and control, data
identity, batch and context, precision, device, seeds, the command or missing harness prerequisite,
and admission, parity and success criteria. Show route, seed and repeat counts, per-run device
requirements, and the resulting minimum serial training hours.

## TinyStories comparison

Show learned P3/L3 RACE first, then Burn Exact, with one million identical
TinyStories training stories and a seven-hour cap per route. The scored pair is
on hold during the optimization queue. Keep the 4,096-token context and tokenizer vocabulary, three
Rayon workers, matched batch policy, and hourly recovery settings in the
configuration table. Report completed epochs and cutoffs individually. Use loss,
throughput and resource curves on both committed targets and elapsed time so the
two routes can be compared at equal work or equal time. Mark evaluation and
checkpoint intervals. When curves overlap, distinguish them with line styles and
markers and retain the underlying values in the tables.

Link corpus revision, selected-row and split digests, codec digest, observed
window widths, padding, backend and build, hardware and effective limits, seeds,
resolved model configs, and batch-order digests. Report token-weighted training
and validation loss for every completed common epoch. Select on validation NLL
and show selected-checkpoint held-out loss, perplexity, accuracy, matched prompt
outputs, latency and memory. Report separate process spans for preparation,
training, checkpoint and evaluation, and show any time-cap interruption. Python
computes tables and chart points from recorded measurements. Author interpretation
in the report next to those generated results. [TinyStories plan](performance_analysis_plan.md#next-comparison-on-tinystories)

For a completed pair, render its standalone report from the campaign directory.
Use `--analysis` with an authored HTML fragment when the interpretation is ready.

```sh
python3 -B race/scripts/race-performance-report.py \
  --tinystories target/race-performance/tinystories/summary.json \
  --output target/race-performance/tinystories/report.html
```

## Report structure

| Section | Required content | Visual and tabular output |
| --- | --- | --- |
| Findings | Scope, strongest supported claims, comparison caveats and unresolved questions | Status matrix and links to evidence |
| Experiment conditions | Build and source identity, active route, hardware, software, workload, data and seeds | Expandable per-study metadata and configuration tables |
| Training scaling | Update latency by sequence width, forward/backward/optimizer phases, supervised throughput and process memory | Line charts for step latency and throughput, phase comparison chart, exact-value table with p50, p95 and sample counts |
| Same-route optimization | Composed Flex scan before/after with paired runs and phase costs | Speedup line with a parity reference, table of time, throughput, memory and loss checks |
| Capacity and resource use | Logical workspace boundaries, process memory and persistent cache costs, with an explicit measurement boundary for each | Resource charts where measurements exist, capacity and rejection tables |
| Inference | Prefill, width-one decode, throughput and memory; show prompt length and allocated capacity separately | Prefill and decode scaling lines, cache size chart and case table |
| Serving | First-token, inter-token and completion latencies, completed load and memory | p50/p95 comparison chart, mix and throughput table |
| Model quality | Held-out NLL, perplexity and accuracy per seed, plus retrieval and counterfactual controls by length | Variant-by-seed chart, held-out table, retrieval line and denominator table |
| CUDA and other baselines | Build evidence, device parity status, and the distinction between correctness tests and timed experiments | Capability matrix with future measurements marked pending |
| Detailed interpretation | Explain observed crossovers, regressions, fairness issues, and limits of attribution per section | Authored analysis next to each generated result |
| Recommended next steps | Rank work by impact on validity and the ability to isolate a bottleneck | Dependency and experiment queue aligned with the grand plan |

## Evidence and calculations

| Evidence | Data used | Attribution |
| --- | --- | --- |
| [G03 Flex training](evidence/RACEG03/FLEX_TRAINING.yaml) | Early matched training workload and phase timing | Historical baseline context. Keep samples separate from later I02 runs. |
| [I02 Flex training](evidence/RACEI02/FLEX_TRAINING.yaml) | Raw update samples, per-case input and model configuration, process high water, and logical fit probes | CPU synthetic checked benchmark. The training CLI has additional data and validation work. |
| [I05 Flex scan](evidence/RACEI05/FLEX_SCAN.yaml) | Raw baseline and candidate runs for composed Flex | Paired same-route kernel-change comparison tied to archived binaries. |
| [I02 Flex cache](evidence/RACEI02/FLEX_CACHE.yaml) | Raw prefill and forced decode calls, capacity, hashes, strategy, cache and process memory | Single-request reference APIs with a prefill output-row difference. |
| [F05 Flex serving](evidence/RACEF05/FLEX_SERVING.yaml) | Client event percentiles, concurrent round wall time, counts, load mix, and server memory | RACE loopback serving. Its direct comparator is separate evidence. |
| [I01 Flex quality](evidence/RACEI01/FLEX_QUALITY.yaml) | Per-seed held-out and paired-retrieval outcomes | Synthetic quality evidence under a fixed training budget. |
| [G04 CubeCL CPU](evidence/RACEG04/CUBECL_CPU.yaml), [J05 comparator](evidence/RACEJ05/MATCHED_CACHE_SOURCE.yaml), [J09 CUDA host](evidence/RACEJ09/FLEX_CUDA_HOST.yaml) | Correctness, build, host smoke and bridge verification | Capability evidence with its recorded execution scope. |
| [H04 hardware](evidence/RACEH04/HARDWARE.yaml) | Accelerator admission and required parity | CUDA measurement remains deferred. |

Python reads the archived YAML and builds the chart and table values from the same in-memory data.
Use raw timings for latency and throughput when available. Calculate nearest-rank p50 and p95,
phase throughput from work divided by summed phase time, milliseconds from nanoseconds, and MiB
from bytes divided by `2**20`. Label a latency speedup as baseline time divided by candidate
time, and a throughput ratio as candidate throughput divided by baseline throughput. For
F05, divide successful requests and emitted tokens by the archived summed active
concurrent-round wall time. Keep its complete SSE frame timestamps and terminal-token
accounting. Avoid pooling unlike shapes, routes, stages, seeds, or studies.

Check sample counts, matching route fingerprints, dimensions and digest fields, time and
throughput units, and reported summaries where raw data allows recomputation. Treat F05's
archived percentiles as summary inputs and say which raw client events are unavailable. Keep
logical bytes, process RSS, and backend allocator measurements distinct. Retain typed capacity
outcomes alongside measured successes. Leave unavailable cells blank of numeric values and give
the reason in text. Use behavior claims proportional to sample count and timing scope.

## Report build and review

The report uses a tracked HTML file with authored analysis and marked generated sections.
A Python helper under `race/scripts/` replaces the generated sections with deterministic
tables and static charts from the curated YAML evidence. It checks the markers and supports a
check-only mode. The report embeds its chart assets and includes readable table equivalents,
units, series names, case counts, and source links. Relative paths keep it usable in a local
checkout. Dependencies and the regeneration command belong in the report.

- **Specification review.** Trace each requested output to a report section and source or future
  experiment. Verify the definition of Burn Exact, the one-hour minimum, comparison gates, and
  the distinction between historical data and planned measurement.
- **Numeric review.** Independently recompute representative latency, throughput, memory and
  quality values from the archived source. Check crossover direction, known output-row
  asymmetry, and scope labels.
- **Rendering review.** Regenerate and check reproducibility, local links, numeric tables,
  chart labels, accessibility text, and readability on a normal display and in print.
- **Interpretation review.** Match every recommendation to a result, a documented capability,
  or a stated evidence gap. Keep measured, capability-only, external, and deferred claims visible.
