# RACE performance analysis plan

## Next comparison on TinyStories

Run composed PaperRatio RACE first, then Burn Exact, serially. The working RACE
selection is learned P3/L3, based on validation perplexity for the language-model
task. The fixed variants remain part of the saved-checkpoint results. Both runs train
from scratch on the same 1,000,000 raw TinyStories training stories, with the
same decoder size, tokenizer, ordered batches and maximum context of 4,096 tokens.
Use AdamW with peak LR 0.003, 100 shared linear warm-up updates, and the same
epoch limit of at most five. The seven-hour wall limit applies to each route.
It requires at least 39.7 training rows per second for one pass through the
million rows, before validation and checkpoint overhead. Keep all one million
rows per route. Save recovery checkpoints hourly at committed optimizer-update
boundaries. Save and score each completed common epoch on validation.
Compare matched epochs and select each run's best saved checkpoint by validation
mean NLL. Score the held-out test partition after selection and use identical
prompts and decoding settings.

Pin `roneneldan/TinyStories` at `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`.
Select 1,000,000 eligible official training rows by deterministic source order
and retain their shard and row identities. Record malformed and blank source
rows and their rejection reasons before continuing to the million-row target.
Freeze the same sample for both runs.
Split the official validation rows into deterministic disjoint validation and
test partitions and check for overlap with training. Fit one 4,096-token byte-level
BPE tokenizer on training rows only as the starting configuration for fit testing.
Keep actual batch widths bounded by 4,096. Preserve the two-layer width-64 decoder
and vary actual batch width by story length. Report supervised tokens, padding,
and handling of any story over the cap.

At this scale, the current fixture loader and trainer need a natural-text
tokenizer, split-preserving preparation, bounded storage and logging, and
length-aware collation. Use a small release CPU preflight on the new data path
to choose a common batch and epoch count within the requested cap and estimate
elapsed time. [TinyStories source](https://huggingface.co/datasets/roneneldan/TinyStories)

### Full-context CPU fit

The proposed 4,096-token vocabulary brings the decoder to 590,144 shared
trainable parameters. An earlier shape-matched fixture verified batch size 2 at exactly
2,048 positions with four effective CPU workers, base LR 0.003, and 100 warm-up
updates. Each route completed five full-width optimizer updates and published a
one-epoch checkpoint. Sampled peak process RSS was 969.5 MiB for Burn Exact and
291.8 MiB for composed RACE. The run recorded zero cgroup memory-limit and OOM
events. This qualifies the model shape and the first five warm-up updates on
this host. Corpus ingestion, prefetch queues, and repeated full epochs require
the separate data-path verification in RACEI11. The new context cap is 4,096
for both routes. [Fit script](../../race/scripts/race-tinystories-fit.py)

### Download and batch prefetch

Burn's `HuggingfaceDatasetLoader` downloads and imports splits into SQLite before
returning a dataset handle. The importer has no revision-pinning or incremental
training interface. Burn's `DataLoaderBuilder` provides `num_workers` and a
bounded `prefetch` queue so local data reads and collation can overlap training.
Its multithreaded iterator yields batches as workers deliver them. Carry sequence
numbers and restore the agreed batch order before each update, or use one worker
until order preservation is verified. The current RACE trainer reads entire
prepared splits and uses its own batching loop.
[HF loader](../../crates/burn-dataset/src/source/huggingface/downloader.rs#L157) ·
[Parallel batch loader](../../crates/burn-core/src/data/dataloader/builder.rs#L108) ·
[RACE training loader](../../examples/race-language-model/src/training.rs#L882)

Download pinned Parquet shards concurrently with a bounded worker pool. Verify
shard hashes and use source shard and row order when selecting exactly one million
eligible training rows. Overlap download with local preparation where possible.
Fit and freeze the shared BPE tokenizer before publishing tokenized shards. Give
both runs the same local manifest, seeded batch order, and bounded queue size.
The current length-aware option shrinks padding inside each planned batch. Test
any length-bucket policy as a separate shared setting and bind it into restart
verification. The worker overlaps host collation with model updates after the
typed token windows are loaded. Remote transfer occurs during preparation.

### Prepared corpus audit

The full preparation used the first 1,003,771 official training source rows in
pinned shard order. It audited 71 blank rows and excluded 3,700 rows whose
normalized text also occurs in the official holdout. It preserved 71,408 repeat
occurrences of training-only text as distinct source rows. The full official
holdout had 21,990 usable, distinct stories. The audit rechecked content overlap,
source and artifact digests, window counts, split IDs, and target totals.

| Split | Raw stories | Supervised targets | Median width | p95 width | Longest width |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 1,000,000 | 230,044,083 | 197 | 471 | 1,496 |
| Validation | 10,995 | 2,443,888 | 194 | 443 | 1,118 |
| Test | 10,995 | 2,440,161 | 194 | 440 | 1,093 |

Every prepared story fits in one window. The full 4,096-token stress case is a
separate capacity check. The training-run token allocation starts with roughly
881 MiB of raw token IDs, plus collection overhead and training tensors.
[Corpus digests and observed widths](evidence/RACEI11/TINYSTORIES_CPU_PREFLIGHT.yaml)

Measured overhead on all 10,995 validation stories was 91.38 seconds for RACE
and 86.07 seconds for Exact with the full-corpus tokenizer. The model-only
exports each took about 0.03 seconds. The diagnostic checkpoints trained on 256
stories and support timing only. Their scores do not enter checkpoint selection.

### Real-data pilot and runtime budget

The 1,024-row pilot used three Rayon threads, batch 8, two prefetched batches,
the earlier 2,048-position cap, and one shared 4,096-token BPE vocabulary. The
longest observed story window was 984 positions. Both routes committed the same 128
groups on 242,057 targets, including the warm-up transition at step 100. The
validation-only evaluator succeeded with the test shard absent. Both exported
models decoded the same natural-language prompt.

| Pilot metric | Burn Exact | Composed RACE |
| --- | ---: | ---: |
| Training wall seconds | 55.10 | 47.07 |
| Average busy CPU cores | 1.30 | 1.22 |
| Sampled peak training RSS, MiB | 1,073 | 490 |
| Train mean cross-entropy | 6.3485 | 6.3538 |
| Validation mean cross-entropy | 4.7571 | 4.7715 |
| Validation perplexity | 116.41 | 118.10 |
| Validation token accuracy | 21.15% | 20.81% |
| Median cold CLI next-token latency, ms | 5.43 | 5.50 |
| Median 12-token greedy wrapper wall, ms | 130.84 | 138.70 |
| Greedy wrapper peak RSS, MiB | 22.4 | 22.5 |

At these observed rates, one million rows would take roughly 14.95 hours for
Exact and 12.77 hours for RACE per epoch, before dataset preparation and epoch
scoring. This extrapolates from the first 1,024 selected rows and the pilot BPE.
Random batches processed 451,648 positions for 242,057 targets, or 46.4% padding.
The 4,096-context pilot with shared seeded length buckets of 256 processed
254,592 positions for the same targets, or 4.9% padding. Validation metrics and
batch order matched between the two bucketed binaries on each route.

| Bucketed pilot | Burn Exact wall | Composed RACE wall | Exact hours per million rows | RACE hours per million rows |
| --- | ---: | ---: | ---: | ---: |
| Control | 23.90 s | 25.39 s | 6.48 | 6.89 |
| Parallel Flex mask | 23.86 s | 25.40 s | 6.47 | 6.89 |
| Parallel mask and target-only NLL | 21.71 s | 23.02 s | 5.89 | 6.24 |

The parallel row mask preserved the observed training trace and did not make
a measurable difference to elapsed time on these rows. Computing the same
full-vocabulary normalizer and gathering the target before the final subtraction
reduced pilot wall time by 9.0% for Exact and 9.4% for RACE. The per-route training
NLL, validation metrics, order hash and target counts matched the parallel-mask
control exactly. Qualify the actual corpus lengths, checkpoint writes, and epoch
validation against the seven-hour route budget before scoring. Use one common
epoch if that is what the measured budget supports. [CPU pilot evidence](evidence/RACEI11/TINYSTORIES_CPU_PREFLIGHT.yaml)

The release candidate completed matched 1,024-update prefixes on the actual
million-story bundle. Both prefixes contained 8,192 stories and 1,892,094
supervised targets with the same committed workload hash. RACE took 195.46 s
and peaked at 1,801.8 MiB RSS. Exact took 173.96 s and peaked at 2,503.3 MiB.
Neither route hit cgroup memory limits, OOM, or CPU quota throttling.

Post-warm-up projection by update count gives **6.36 hours for RACE** and
**5.74 hours for Exact**, including observed startup and warm-up once. A
two-standard-error comparison over the full measured blocks projects 6.48 and
6.03 hours before validation and the remaining run overhead. These are
descriptive estimates from a bounded prefix. The full validation diagnostics
took about 1.5 minutes each. The held full pair was not started.
[Full-prefix evidence](evidence/RACEI11/TINYSTORIES_CPU_PREFLIGHT.yaml) ·
[Run receipt](evidence/RACEI11/RACEI11-I2-7779ebd38e4f.yaml)

At a 4,096-token full-width batch of eight, Exact attention capacity scales
approximately quadratically from the 2,048-position fit, while RACE's logical
forward workspace grows roughly linearly. Batch 16 at this context risks
approaching the host limit before accounting for the resident corpus. The
comparison uses batch eight as its candidate and requires an actual 4,096-token
shape admission check for both routes. That check passed two full 4,096-token
updates with three Rayon workers. Sampled peak process RSS was **14,597.7 MiB**
for Exact and **2,052.1 MiB** for RACE, with zero cgroup OOM or memory-limit
events. Exact took 84.01 s and RACE took 7.62 s for the two-update process runs.
These probes use all 4,096 positions. The earlier natural-text pilot had shorter
actual windows even though it also used a configurable context cap.

The requested inference check is complete. It uses the saved synthetic
checkpoints and includes the stopped campaign's surviving Burn exports.
[Saved checkpoint results](checkpoint_inference.md)

### CPU implementation reference

The read-only `llm_free` comparison used `dev/rust_llm` at
`6d185ef41e439d743dc1253e82521b6ff6a6b08e`. It pins the same Burn pre-release and
enables `rayon`, `simd`, and `x86-v4`. This example enables Rayon. Burn's existing
FP32 exponential SIMD path also uses Rayon for sufficiently large contiguous
tensors. With batch eight and vocabulary 4,096, the FP32 threshold of 4,194,304
elements is reached at a batch width of 128. The cloud CPU advertises the
required AVX-512 flags. A release build with those two extra features is the
smallest independent follow-up to measure on the same data and model. Compare
committed order, target counts, loss, gradients and wall time at three workers.
[Reference features](https://github.com/Sujit81/llm_free/blob/6d185ef41e439d743dc1253e82521b6ff6a6b08e/Cargo.toml#L12-L24) ·
[Burn example features](../../examples/race-language-model/Cargo.toml#L11-L17) ·
[Flex SIMD dispatch](../../crates/burn-flex/src/ops/unary.rs#L160)

The reference also implements a chunked vocabulary head and loss, fused causal
attention, and an optional persistent worker policy. Its fused attention path
excludes supplied masks. Our padded decoder passes those masks. Its worker
policy can spend additional CPU time spin-waiting, so a higher busy-core count
alone cannot establish useful throughput. Both projects already prefetch bounded
host batches. Keep the reference kernel and worker results scoped to their
different model sizes, batch shapes and worker quotas. The current calibration
preserves the reviewed Rayon build. [Reference head and loss](https://github.com/Sujit81/llm_free/blob/6d185ef41e439d743dc1253e82521b6ff6a6b08e/crates/blm-kernels/src/head_loss.rs#L67-L170) ·
[Reference mask gate](https://github.com/Sujit81/llm_free/blob/6d185ef41e439d743dc1253e82521b6ff6a6b08e/crates/blm-model/src/lib.rs#L349-L355) ·
[Reference worker policy](https://github.com/Sujit81/llm_free/blob/6d185ef41e439d743dc1253e82521b6ff6a6b08e/experiments/PF1/README.md#L116-L151)

The follow-up scan identified these additional scoped changes. All source
inspection used the same pinned checkout. No reference code was run.

| Candidate | Applicability and first check |
| --- | --- |
| Precomputed RoPE rotation | Both routes can reuse signed sine and cosine tensors and apply pair rotation directly. Verify masked forward and gradients at zero and nonzero positions, then time matched whole updates. The reference reports gains for its tiny model from a combined RoPE and Q/K change, with no clear gain on XS. [Reference rotation](https://github.com/Sujit81/llm_free/blob/6d185ef41e439d743dc1253e82521b6ff6a6b08e/crates/blm-model/src/lib.rs#L250-L322) · [Reference experiment](https://github.com/Sujit81/llm_free/blob/6d185ef41e439d743dc1253e82521b6ff6a6b08e/experiments/perf/README.md#L39-L43) |
| Row-parallel RMSNorm | Fuse FP32 normalization and save the inverse RMS needed for backward. Leave GELU unchanged. Compare output, input gradients and gamma gradients at one and three threads. The reference measurements combine RMSNorm with SwiGLU. [Reference RMSNorm](https://github.com/Sujit81/llm_free/blob/6d185ef41e439d743dc1253e82521b6ff6a6b08e/crates/blm-kernels/src/norm.rs#L118-L176) · [Burn RMSNorm](../../crates/burn-nn/src/modules/norm/rms.rs#L88) |
| Binary token-window cache | A compact token-and-offset cache could improve startup and resume. Retain this campaign's document boundaries, exact token IDs and committed batch order. Measure loader wall and RSS on the million-row bundle. [Reference shard layout](https://github.com/Sujit81/llm_free/blob/6d185ef41e439d743dc1253e82521b6ff6a6b08e/crates/blm-data/src/shard.rs#L16-L113) · [Burn external loader](../../examples/race-language-model/src/data.rs#L763) |
| Allocator and release LTO | Test each as a separate build control. Record wall, CPU time, RSS, and faults through a sustained run before considering allocator retention. [Reference allocator](https://github.com/Sujit81/llm_free/blob/6d185ef41e439d743dc1253e82521b6ff6a6b08e/crates/blm-cli/src/main.rs#L482-L492) · [Reference release profile](https://github.com/Sujit81/llm_free/blob/6d185ef41e439d743dc1253e82521b6ff6a6b08e/Cargo.toml#L54-L69) |
| Partial top-k selection | Inference can select the top-k subset before sorting its entries. Keep the current stable ties and reserved-token rules. Test the same seeded outputs and measure when top-k is small. [Reference sampler](https://github.com/Sujit81/llm_free/blob/6d185ef41e439d743dc1253e82521b6ff6a6b08e/crates/blm-infer/src/sampler.rs#L223-L280) · [Burn inference sampler](../../examples/race-language-model/src/inference.rs#L452) |

The reference also avoids materializing random weights before checkpoint
restore and optionally writes checkpoints asynchronously. Measure our restore
and hourly saves before revising their publication guarantees. The shared
AdamW and bounded prefetch approaches are already in our path. The reference
uses a different token-window sampler, which would change the workload and
document isolation in this comparison. [Reference checkpoint path](https://github.com/Sujit81/llm_free/blob/6d185ef41e439d743dc1253e82521b6ff6a6b08e/crates/blm-train/src/trainer.rs#L331-L432) ·
[Reference block sampler](https://github.com/Sujit81/llm_free/blob/6d185ef41e439d743dc1253e82521b6ff6a6b08e/crates/blm-data/src/blocks.rs#L87-L143)

### Go/no-go checklist before the scored pair

The two decoder JSON files are the CLI model configs. The comparison manifest
records the shared data, optimizer, diagnostic batch candidate, and logging
settings. A successful shape check covers only the tested resource envelope.
[Burn Exact config](../../race/configs/tinystories/exact.json) ·
[Learned RACE config](../../race/configs/tinystories/race.json) ·
[Comparison manifest](tinystories_comparison.yaml)

- [x] **Corpus identity and leakage.** Verify the pinned HF revision, license,
  downloaded shard digests, and the exactly 1,000,000 selected raw training row
  IDs. Record the scan range, skipped rows and reasons, text duplicates, and
  cross-split content-hash check. Lock the derived validation and test manifests
  from the official validation split before training. Neither route may silently
  drop, reassign, or replace a row.
- [ ] **Tokenizer and window accounting.** Fit a single train-only BPE artifact and
  verify its encoder and decoder on punctuation, whitespace, Unicode, and a
  natural-language prompt. Keep BOS/EOS per story, mask padding from the loss, and
  verify the long-story window rule covers every supervised next-token target
  exactly once. Record actual width quantiles, tokens per story, and window counts.
  Compare route-side tokenizer, vocabulary, and prepared-data digests.
- [ ] **Same initialization and training work.** Verify the shared named-weight
  hash and decoder geometry. Record the RACE-only trainable scalars and frozen
  planes. Use the same prepared data, seed, batch plan, tail policy, actual masks,
  and accumulation schedule, including after restart. Compare batch-sequence and
  target-count digests through the pilot and every scored epoch.
- [ ] **Resources and realistic time.** Use three Rayon threads on the current
  four-CPU quota and run routes serially. Reserve capacity for ingestion and
  calibration. Verify the common batch candidate with representative real story
  lengths and a separate full 4,096-token case on each route. Record active and
  end-to-end targets per second, setup, load and prefetch wait, collation,
  forward/backward, optimizer, sampled RSS, memory pressure, and process CPU time.
  Keep RACE's logical workspace cap and process OOM events distinct. Estimate
  the common epoch count and elapsed time from the prepared batch distribution.
- [ ] **Optimizer and numerical health.** Verify finite losses and gradients on
  both routes and actual parameter update at peak LR. Confirm update 1, updates
  99–101, accumulation, successful-update count, and restored LR step agree.
  Record every rejected or rolled-back group with a reason. Use the same AdamW
  defaults and warm-up schedule through the common epoch limit.
- [ ] **Durable restart and logging.** Verify restart from a committed group
  boundary against an uninterrupted pilot using the same next batch, loss, and
  optimizer progress. Bind optimizer step, epoch, next group, seeds, tokenizer,
  dataset and batch-plan fingerprints to the latest atomic restart artifact.
  Exercise the hourly timer and keep completed-epoch model exports for scoring.
  Give each attempt a fresh restart directory and preserve trace segments from
  earlier attempts. Reconcile the trace with the committed checkpoint frontier
  before continuing. Keep identical bucket settings when resuming from an epoch.
  Stream bounded logs instead
  of retaining per-update rows in memory. Log detailed examples only on selected
  prompts and keep bulk traces and model data in the ignored run directory.
- [ ] **Scoring fairness.** Verify the evaluator can score validation independently
  of the held-out test split for epoch selection. Use summed NLL divided by
  supervised targets, then exponentiate for perplexity. Report all common epoch
  metrics and each selected model's test NLL, perplexity, token accuracy, and
  target denominator. Run the same saved unseen prompts, sampler and seed, and
  record input/output token IDs, decoded samples, and stop reason.
- [ ] **Integrity and interpretation.** Verify release source fingerprint and
  executable hashes immediately before both runs. Save resolved configs and
  evidence that the common workload actually ran. Record launch order, elapsed
  time and any quota or host changes. One seed per route gives a descriptive
  comparison. Compare results at matched work first and report the chosen
  checkpoints separately.

The user resumed bounded CPU qualification and then directed a full-run hold
during the optimization queue. Keep the scored pair held until the user
releases it. The scheduled pair runs RACE first and requires its completed
epoch before launching Exact. Poll run status at 15-minute intervals and
preserve partial artifacts if a cap is reached. [Optimization queue](cpu_optimization_plan.md)

## Historical and deferred synthetic campaigns

This plan measures RACE against Burn Exact in the same decoder and qualifies native,
serving, and accelerator variants under their own contracts. The initial CPU evaluation
used the prepared-data training loop. The one-hour commands below preserve the
deferred synthetic protocol for reproduction. [Reporting specification](performance_reporting.md) · [Historical report](performance_report.html)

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

## Three-route 15-minute CPU comparison

Run the standalone trial trainer serially with experimental RACE, Burn Exact,
then supplied native PaperRatio. Allow up to 900 wall seconds per route and
publish only committed updates. Use the pinned million-story TinyStories corpus,
the shared 4,096-token vocabulary and context limit, B8, 256-window buckets, two
prefetched batches, LR 0.003 with 100 warm-up updates, and the same seeds and
model dimensions. Keep the full scored campaign deferred.

Build one locked Flex FP32 release with SIMD, direct RoPE, native RMSNorm and
chunked vocabulary loss. Use tiled Exact, the separate RACE boundary replay,
or the supplied native PaperRatio context as selected. Preserve GELU and track
kernel eligibility. The standalone SwiGLU kernel has no call site in this
decoder. Leave the production trainer and supplied PaperRatio dispatch intact.

The precheck consumed identical 128 updates and 242,057 supervised targets in
each configuration. Three Rayon workers improved throughput by 14.7% for
composed RACE and 20.5% for Exact. Average process CPU use reached 1.25 and
1.36 cores, respectively. Retain the three-worker setting for all three trials.
[CPU precheck](evidence/RACEI30/RAYON_PREFLIGHT.yaml)

The CPU preflight traced vocabulary row processing and worker scheduling. The
reference trainer shares vocabulary normalization rows across workers. The
baseline chunked head ran those independent rows serially in forward and backward.
The row-parallel build improved composed RACE throughput by 15.5% and Exact
throughput by 25.3% with identical within-route NLL and committed work. Average
CPU use rose from 1.23 to 1.52 cores for composed RACE and from 1.35 to 1.80
for Exact. The original profiles had no cgroup throttling or OOM events. The
reference trainer's worker polling is a separate experiment. Compare it on all
three actual routes before running the 15-minute jobs.
[Vocabulary scheduling A/B](evidence/RACEI30/VOCAB_RAYON_AB.yaml)

The 128-update worker-wait pilot held each route's data order, loss, and kernel
admissions fixed. Polling moved measured usage near three busy cores. Training
throughput improved by 9.3% for experimental RACE and 5.2% for Exact, and declined
by 2.2% for supplied native PaperRatio. Treat useful throughput and CPU cost as
separate measurements. Both repositories have one bounded prefetch producer.
The reference packs fixed token blocks and often uses larger model and batch
dimensions. This trial uses whole-story windows and seeded length buckets. The
worker pilot left under 0.6% of loop time outside updates and snapshot writes.
Confirm receive wait directly on a prefix of the full prepared corpus.
[Worker policy pilot](evidence/RACEI30/WORKER_WAIT_PILOT.yaml)

The full prepared corpus probes committed the same 128 updates and 236,481
targets. Batch receipt took 0.06–0.11% of training wall time. Corpus setup took
4.3–9.7 seconds. Polling averaged 2.91–2.94 busy cores during training, improved
experimental and supplied native throughput by 6.1% and 5.1%, and changed Exact
by 0.3%. Use the same polling setting for all three runs. Each 900-second wall
cap includes loading and final publication, with five seconds reserved for the
final checkpoint. [Full-corpus CPU evidence](evidence/RACEI30/FULL_CORPUS_CPU_PREFIX.yaml)

Report both final time-limited checkpoints and the largest saved update shared
by all three runs. Score both sets on the official validation split using one
portable evaluator. Show accuracy, NLL and perplexity alongside updates,
supervised targets, work rate, process CPU time, peak RSS, system events, and
checkpoint overhead. Keep raw traces and model artifacts under the ignored
`target/race-performance/` directory.

Score eight fixed story cases in addition to the full validation split. The
cases cover short and longer stories, dialogue, everyday settings, animals,
fantasy, friendship and feelings, and cause and consequence. Select 160 disjoint
held-out stories per case using the pinned manifest and the frozen length and
keyword rules. Every route sees the same unchanged token windows. Show
per-case accuracy, NLL and perplexity for both checkpoint sets. These cases
measure next-token prediction within each cohort.
[Story scoring protocol](evidence/RACEI30/STORY_SCORE_PROTOCOL.yaml)

The three routes reached 12,929, 10,627 and 13,194 committed updates in the
declared order. Update 10,496 consumed the same 19,338,761 targets and ordered
windows in all three. The supplied native route led wall throughput at 27,144
targets/s. Exact led whole-validation and story-case accuracy. During active
training all routes averaged 2.93–2.94 busy cores. The largest training receive
wait was 0.434 seconds over a training loop longer than 887 seconds.
[Head-to-head report](three_route_15_min_report.md)

## Experimental RACE at 8,096 positions

Exercise the experimental RACE route at 8,096 supervised positions per
sequence. The pinned TinyStories split contains separate stories up to 1,496
targets, so a derived workload concatenates their original token bodies in
pinned order with newline separators. Use full 8,096-target blocks with one
BOS and EOS per block, and record the unused tail. Train with the I30 model,
optimizer, batch and three-worker CPU policy. Reserve five seconds of the
900-second wall budget for the final checkpoint. Measure full-width throughput,
training loss, sampled process RSS and checkpoint provenance. The packing
allows attention across stories and defines a different workload from I30.

The experimental route committed 410 full-width updates and 26,554,880
supervised targets in 895.80 seconds. Peak sampled process RSS was 1,901.0 MiB.
There were no cgroup OOM events. The final model and restart match the committed
trace. [8,096-position results](race_8096_15_min_report.md)

## Repeat the TinyStories inference pack

Score the 8,096-position training export at step 410 using the exact I30
portable evaluator and original held-out manifests. Run the full official
validation partition and all eight fixed, disjoint 160-story cohorts with
length-aware batches of eight and three Rayon threads. Check the tokenizer,
model export and manifest digests and compare accuracy, mean NLL and perplexity
with the earlier experimental RACE final checkpoint. Report scoring resource
use and the longest actual validation window. The checkpoints use the same
evaluation inputs and different training sequence layouts and update counts.

The step-410 export scored 24.28% accuracy, 3.8721 NLL and 48.04 perplexity
on 2,443,888 validation targets. The earlier experimental final scored 38.41%,
2.9249 and 18.63 on the same inputs. The packed run scored lower on all eight
cohorts. Actual validation windows reached 1,118 targets. [Inference replay](race_8096_inference_report.md)

## Muon at 8,096 positions

Train experimental RACE for one 900-second CPU budget with Muon on hidden
matrices and AdamW on the other trainable parameters. Use the original packed
I31 manifest, model, seeds, batch and worker settings. Share the base learning
rate and warm-up schedule. Record the Muon shape adjustment and optimizer
settings. Score the final model on the nine unchanged I32 validation inputs
and compare wall throughput, CPU use, memory and checkpoint quality.

Both runs committed 410 updates and 26,554,880 targets. Muon reached 25.55%
final validation accuracy versus 24.28% for AdamW, at 29,615 versus 29,644
targets per wall second. At step 256, Muon scored slightly lower accuracy and
slightly lower NLL. [Optimizer comparison](race_8096_muon_report.md)

## RepoBucketMean SIMD precision check

The release regression reproduced a one-ULP difference at context index 4
between plain Flex and untracked autodiff with SIMD. It now checks finite
FP32 agreement within four ULPs for this fixture. The scalar configuration
continues to require exact equality. Both configurations also verify shape,
dtype, device and autodiff context. The mixed release suite passed all 184
tests with this fixture included. The change is confined to the test.
[Targeted release evidence](evidence/RACEI34/RACEI34-U1-33953fe2e067.yaml) ·
[Mixed suite evidence](evidence/RACEI34/RACEI34-I1-a72f39b0e541.yaml)

## Experimental RACE perplexity investigation

Reconcile next-token NLL, perplexity and accuracy for I30 through I33. Separate
matched supervised work from wall-time, optimizer and sequence-packing
comparisons. Audit experimental RACE from training input and attention
through gradient flow, checkpoint export and held-out scoring. Use bounded
CPU release probes to distinguish implementation error, architectural
behavior and workload effects. Profile only to test a specific diagnosis.
Preserve the supplied PaperRatio path and record unresolved attribution.

Both PaperRatio routes reached identical checkpoint tensor values and
validation perplexity of 19.353 at matched work. Exact reached 15.944 under
the same training and scoring comparison. The packed 8,096-position run also
changed training targets per update, warm-up exposure, and story boundaries.
Its higher perplexity remains unresolved by cause. The audit records the tests
and a same-checkpoint full-width parity check for follow-up.
[Investigation report](race_experimental_perplexity_investigation.md)

## Full-width trained PaperRatio parity

Use the verified I31 AdamW step-410 model and a frozen real 8,096-position
pack. For 1,118 and 4,096 positions, take matching true input prefixes. Record
artifact and input digests, and choose comparable target masks, positions
and loss reductions for all routes. Run the experimental, supplied native
and composed PaperRatio paths sequentially in FP32 on CPU. Compare per-layer
context, logits, NLL and gradients. Check prefix causality with a suffix
change across a block boundary and record finite-value and tolerance results
by position. If the composed route exceeds checked resources, use an
independent oracle on representative positions and record the extent of
coverage. Preserve the production implementations, training and dispatch.

The three paths met the numerical bounds at all three widths. At exactly
4,096 positions they returned the same mean NLL of 3.587591887. The test
covered one real packed row and used a common dense loss. [Parity report](race_full_width_parity_report.md)

## Closing the softmax quality gap

Use contemporaneous Exact and experimental PaperRatio controls with paired
held-out NLL in nats per target as the primary metric. Separate the angular
operator, finite sketch and assignment choices from training and evaluation
effects. Prioritize frozen-input numerical probes, then matched training
ablations. Require evidence for changes to the architecture and account for
quality alongside training and inference resource costs. Record proposed
work before implementation. [Running analysis](race_softmax_quality_analysis.md)

RACEI38 specifies each experiment, its evidence and analysis directory, and
the separate versioned selector for future code. RACEEXP01 is the bounded
frozen-operator probe. The campaign index distinguishes its empty run list
from the historical comparisons. [Experiment plan](experiments/README.md) ·
[Results index](experiments/RESULTS.yaml)
