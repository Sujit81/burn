# RACE implementation roadmap

Deliver a Burn decoder-only model that trains with PaperRatio on Flex CPU, exports a reproducible checkpoint, and generates tokens through a per-layer summary cache. Keep RepoBucketMean as a distinct reference for reproducing the authors' code. Phases A–E form the first delivery. [Detailed implementation plan](race_feasabilty.md) · [Workflow policy](WORKFLOW.yaml) · [Requirements and status](IMPLEMENTATION_TRACKER.yaml)

## First delivery

All 26 Phase A–E requirements are verified. The single-request Flex CLI trains and exports a smoke model, then generates from the verified export with fixed per-layer summaries. Fresh-process generation passed for fixed PaperRatio, learned PaperRatio and RepoBucketMean. [State trail](STATE.yaml) · [Requirements](IMPLEMENTATION_TRACKER.yaml) · [Example commands](race_feasabilty.md#run-the-first-delivery-example)

| Phase | High-level task | Requirement IDs | Exit evidence |
|---|---|---|---|
| [A. Semantics and fixtures](#phase-a) | Freeze the paper and repository equations, layouts, visibility, and numerical policies. Build independent fixtures for context, final summaries, and gradients. | RACEA01–RACEA04 | Unequal-mass and multi-table cases distinguish the equations. Fixed-plane and gradient fixtures have pinned sources and tolerances. |
| [B. Flex tensor reference](#phase-b) | Build the validated Q/K/V operator using Burn tensor operations. Implement both readouts and verify causality, padding, and autodiff. | RACEB01–RACEB05 | Both modes match their oracles. Q/K/V and applicable beta gradients pass. |
| [C. Model, data, and training](#phase-c) | Add the decoder-only example, shared exact/RACE context seam, offline token fixture, batching, training, and evaluation. | RACEC01–RACEC07 | Matched exact and PaperRatio smoke runs produce finite losses, parameter updates, frozen planes, and token-weighted evaluation. Validate accumulation when enabled. |
| D. Artifacts and resume | Version the configuration and tokenizer identity, persist planes and model state, verify resume, and provide exact-weight initialization. | RACED01–RACED04 | Resume matches the next uninterrupted update. A fresh inference process loads the export and reproduces logits. |
| E. Single-request generation | Implement per-layer cache ownership, prompt prefill, chunked append, one-token decode, sampling, and failure handling. | RACEE01–RACEE06 | Cached layer states and per-token logits agree with full-prefix execution. A fresh process generates from the export, and cache bytes stay fixed with prefix length. |

## Follow-up work

| Phase | High-level task | Requirement IDs | When to proceed |
|---|---|---|---|
| F. Batched inference and serving | Add the exact cached comparator, mixed-length batching, slot lifecycle, service transport, and runtime measurements. | RACEF01–RACEF05 | After single-request parity. Require request isolation, cancellation and slot-reuse checks, and measured latency and throughput. |
| G. Streaming training kernels | Optimize Flex forward and backward, measure peak memory and throughput, and bring up CubeCL when justified. | RACEG01–RACEG04 | After the reference gradients and model path are stable. This can proceed independently of serving. Require numerical parity and measured memory improvement. |
| H. Native inference and backend coverage | Port prefill and decode, validate execution capabilities, and measure the target device. | RACEH01–RACEH04 | After cache correctness and a qualifying native backend. Require cache and logit parity before making speed or capacity claims. |
| I. Quality and release scope | Compare matched model quality, measure performance crossover, decide on features, and verify CPU follow-through. | RACEI01–RACEI29 | Begin quality evaluation after runnable training and reproducible artifacts. Cite serving and kernel results only for configurations that passed those gates. |
| J. CUDA implementation and host validation | Implement projected CUDA context, compact summaries, single-request generation and a matched Exact comparison workload. Qualify CUDA-enabled release binaries on the host. | RACEJ01–RACEJ09 | Separate source review, host build and regression evidence from CUDA device execution and measurements. |

Phase summaries show delivery order. Use each requirement's dependencies in the tracker to choose work that is ready. Deliver one requirement at a time on `dev/01_race`. Agents may work on disjoint subtasks of that requirement in the same checkout.

## Phase A

The first work card is **RACEW001**, covering **RACEA01**. Its deliverable is the [versioned operator contract](operator_contract.md) and [exact readout fixtures](fixtures/mode_contract_v1.yaml). Write the versioned causal semantics for PaperRatio and RepoBucketMean and pin the unequal-bucket-mass and multi-table expectations. **RACEW002** covers **RACEA02** and delivers the [assignment and plane contract](assignment_contract.md) and [fixed-plane fixtures](fixtures/assignment_contract_v1.yaml). **RACEW003** covers **RACEA03** with [independent numerical fixtures](fixtures/causal_oracle_v1.yaml) and a [verifier](fixtures/verify_causal_oracle.py). **RACEW004** covers **RACEA04** with [visibility and gradient fixtures](fixtures/gradient_visibility_v1.yaml) and their [verifier](fixtures/verify_gradient_visibility.py). The current selection is recorded in [STATE.yaml](STATE.yaml).

```sh
python3 -B docs/race/workflow.py status
python3 -B docs/race/workflow.py brief RACEA01
```

## Phase B

**RACEW005** covers **RACEB01** and establishes the [reference input boundary](../../examples/race-language-model/src/race.rs) for FP32 projected tensors. The Flex reference enables Rayon for eligible operations. Flex exposes one device ID in this checkout, and [RACEDEF002](DEFECTS.yaml) tracks cross-device validation under backend coverage. **RACEW006** covers **RACEB02** and implements both modes' [soft assignments](../../examples/race-language-model/src/race/assignment.rs) against the [fixed-plane fixture](fixtures/assignment_contract_v1.yaml). **RACEW007** and **RACEW008** cover **RACEB03** and **RACEB04**, the [PaperRatio and RepoBucketMean causal readouts and compact summaries](../../examples/race-language-model/src/race/readout.rs). **RACEW009** covers **RACEB05**, the [fixed and learned end-to-end gradient checks](../../examples/race-language-model/src/race/gradients.rs).

## Phase C

**RACEW010** covers **RACEC01**, the [Flex configuration CLI](../../examples/race-language-model/src/main.rs). This command saves the validated smoke config:

```sh
cargo +stable run --release --locked -p race-language-model --features flex -- \
  --run-dir target/race-smoke
```

**RACEW011** covers **RACEC02**, the [local tokenizer and prepared dataset](../../examples/race-language-model/src/data.rs). Prepare the fixture with:

```sh
cargo +stable run --release --locked -p race-language-model --features flex -- \
  prepare-data --input examples/race-language-model/fixtures/documents.jsonl \
  --tokenizer examples/race-language-model/fixtures/tokenizer.json --output target/race-smoke-data
```

**RACEW012** covers **RACEC03**, the [verified split loader](../../examples/race-language-model/src/data.rs) and [next-token batcher](../../examples/race-language-model/src/batch.rs). **RACEW013** covers **RACEC04**, the [shared decoder](../../examples/race-language-model/src/model.rs) with absolute RoPE, causal Exact and RACE routing, and the prepared-split-to-logits test. **RACEW014** covers **RACEC05**, the [masked objective and AdamW update](../../examples/race-language-model/src/training.rs). The command below runs one update after fixture preparation.

```sh
cargo +stable run --release --locked -p race-language-model --features flex,autodiff -- \
  train-step --data target/race-smoke-data/manifest.json
```

**RACEW015** covers **RACEC06**, the [matched training and held-out evaluation smoke runs](../../race/scripts/race-c06-matched-smoke.py). **RACEW016** covers **RACEC07**, the [token-weighted accumulation comparison](../../race/scripts/race-c07-accumulation-smoke.py). The `train-smoke` options `--accumulation-steps` and `--warmup-updates` control these features, and `--updates` counts actual AdamW updates.

## Phase D

**RACEW017** covers **RACED01**, the [versioned model bundle](../../examples/race-language-model/src/artifact.rs). It verifies the native FP32 record, configuration and tokenizer on load. **RACEW018** covers **RACED02**, the [completed-epoch checkpoint and resume comparison](../../race/scripts/race-d02-resume-smoke.py). Use `train-epochs --data <manifest> --epochs <count> --save <new-directory>` and `resume --checkpoint <directory> --data <manifest> --epochs <additional-count>` with the release Flex and autodiff CLI.

**RACEW019** covers **RACED03**, [checkpoint export and fresh-process logits](../../race/scripts/race-d03-export-smoke.py). Use `export-model --checkpoint <directory> --output <new-directory>` with Flex and autodiff, then use `logits --model <export> --tokens 1,3,4` with plain Flex. **RACEW020** covers **RACED04**, [native Exact-to-RACE initialization](../../race/scripts/race-d04-transfer-smoke.py). Use `init-from-exact --source <exact-export> --config <race-config> --output <new-directory> --plane-seed <seed>` with plain Flex.

## Phase E

**RACEW021** covers **RACEE01**, the [verified RACE model handle and per-request summary cache](../../examples/race-language-model/src/cache.rs). **RACEW022** covers **RACEE02**, [one-shot prefill for a fresh session](../../examples/race-language-model/src/cache.rs), with explicit BOS handling and checks against full-forward logits and per-layer summaries. **RACEW023** covers **RACEE03**, [incremental append with absolute RoPE and inclusive summaries](../../examples/race-language-model/src/race/readout.rs). **RACEW024** covers **RACEE04**, [single-token decode and teacher-forced parity](../../examples/race-language-model/src/cache.rs).

**RACEW025** covers **RACEE05**, [fresh-process generation from a verified export](../../race/scripts/race-e05-generate-smoke.py). Build with plain Flex and run `generate --model <export> --prompt "red blue" --max-new-tokens 8 --greedy`. For sampling use `--temperature 0.9 --top-k 8 --top-p 0.85 --seed 41` in place of `--greedy`. **RACEW026** covers **RACEE06**, [the cache lifecycle test](../../examples/race-language-model/src/cache.rs), including bit-exact rollback, reset and retry, sibling isolation, and 384 logical bytes at the tested context limits of 8 and 13.

## Phase F

**RACEW027** covers **RACEF01**, the [fixed-capacity Exact cache comparator](../../examples/race-language-model/src/exact_cache.rs). The two-layer fixture checks each row of uneven chunks and one-token appends against ordinary Exact forward. The comparator uses Flex's composed cache attention and reports separate logical K/V bytes.

**RACEW028** covers **RACEF02**, [mixed-offset RACE batches](../../examples/race-language-model/src/cache.rs). The fixture compares all three RACE profiles to standalone appends and checks exact inactive-state preservation, packed budget admission, and batch-wide rollback and retry.

**RACEW029** covers **RACEF03**, the [bounded request scheduler](../../examples/race-language-model/src/scheduler.rs). It validates admissions, isolates completion and cancellation by slot generation, and retains each active request's verified model across reload.

**RACEW030** covers **RACEF04**, the [loopback HTTP and SSE adapter](../../examples/race-language-model/src/service.rs). Build with `--features service` and use `serve --model <export>`. The [loopback verifier](../../race/scripts/race-f04-service-smoke.py) compares reports and streamed text with the CLI and exercises cross-token stops, request limits and slot reuse after disconnect.

**RACEW031** covers **RACEF05**, [measured Flex serving workloads](evidence/RACEF05/FLEX_SERVING.yaml) and the warmed Exact/RACE cache comparison. The report keeps loopback event latencies, process memory, per-request logical storage and in-process API latencies separate.

## Phase G

**RACEW032** covers **RACEG01**, the [opt-in native Flex FP32 forward](../../examples/race-language-model/src/race/native_flex.rs). It verifies all RACE readouts, independent streams, masked payloads, layouts, compact summaries and carried chunk parity. The composed route remains the training baseline for G02's autodiff work.

**RACEW033** covers **RACEG02**, the [native Flex backward](../../examples/race-language-model/src/race/native_flex_backward.rs) and [opt-in decoder training forward](../../examples/race-language-model/src/model.rs). With `native-flex,autodiff`, the backward uses a 16-token replay buffer and carries suffix derivatives across chunks. Release fixtures check fixed and learned PaperRatio, RepoBucketMean, partial tracking, poisoned masks, and a learned two-layer decoder. **RACEG03** measures peak process memory and step time for native RACE, composed RACE, and matched Exact.

**RACEW034** covers **RACEG03**, [matched Flex CPU training measurements](evidence/RACEG03/FLEX_TRAINING.yaml). At 1,024 positions the median native step took 40.41 ms with 38.84 MiB observed peak process RSS. Composed PaperRatio took 139.78 ms with 93.07 MiB, and masked Exact took 274.84 ms with 251.80 MiB. RACEI02 covers additional shapes and fit limits.

**RACEW035** covers **RACEG04**, the [opt-in CubeCL CPU FP32 projected training context](../../examples/race-language-model/src/race/cubecl_cpu.rs). The linked release tests check contexts and gradients across both readouts, learned scale, masked replay, storage, workspace and distinct Burn device identities. [CPU verification evidence](evidence/RACEG04/CUBECL_CPU.yaml)

## Phase H

**RACEW036** covers **RACEH01**, [native Flex prefill for verified bundles](../../examples/race-language-model/src/cache.rs). The explicit loader selects the readout for singleton and packed sessions. Tests cover layer contexts, one-shot and carried summaries, last logits, masked mixed offsets, rollback and retry, and native scheduler admission.

**RACEW037** covers **RACEH02**, the [native Flex carried one-token update](../../examples/race-language-model/src/race/native_flex.rs). Release tests compare each native decode through capacity, verify compact FP32 state and check a width-one packed failure and retry at different positions.

**RACEW038** covers **RACEH03**, [readout selection and capability coverage](evidence/RACEH03/CAPABILITIES.yaml). Use `--readout composed`, `--readout native-flex` or `--readout auto` on `generate` and `serve`. Fresh release processes exercise all three RACE profiles and native and fallback loopback generation with the same verified bundles.

**RACEW039** records the two blockers for **RACEH04**. The environment exposes no GPU. The RACE and Exact cached inference routes also require GPU parity before running the comparison. Phase I model-quality evaluation can proceed on Flex CPU. [Hardware qualification](evidence/RACEH04/HARDWARE.yaml)

## Phase I

**RACEW040** covers **RACEI01**, the matched Exact and PaperRatio quality comparison. The protocol fixes two seed sets and all training settings before scoring. It measures all-target held-out perplexity and associative retrieval, including value swaps that expose answers based on shortcuts. [Quality protocol](race_feasabilty.md#matched-synthetic-quality-protocol)

The eight Flex runs each used 128 updates and 65,536 training targets. Test perplexity ranged from 4.2927 to 4.3609 for Exact and 4.2751 to 4.3939 for PaperRatio. Across all settings and contexts, one of 1,024 original-and-swap pairs was answered correctly in both versions. RACEI02 checks performance crossover and fit under measured CPU configurations. [Quality results](evidence/RACEI01/FLEX_QUALITY.yaml)

**RACEW041** covers **RACEI02**, matched isolated training and cached inference measurements. The work records throughput, process peak RSS and typed admission failures at explicit workspace and context boundaries. [Measurement protocol](race_feasabilty.md#flex-crossover-and-fit-protocol)

At 2,048 training positions, native PaperRatio took 91.83 ms per median AdamW step with 70.13 MiB peak RSS, versus 1,080.89 ms and 939.16 MiB for masked Exact. At the 2,044-token prefill within capacity 2,048, native PaperRatio had the fastest median prefill. Composed PaperRatio had the lower median one-token append among the two RACE routes at every sampled cache shape. The archived results include the adjacent logical-budget and position checks. [Training evidence](evidence/RACEI02/FLEX_TRAINING.yaml) · [Cache evidence](evidence/RACEI02/FLEX_CACHE.yaml)

**RACEW042** covers **RACEI03**, the supported release scope and the checks required before selecting an extension. I04 uses that scope for its capability matrix and outstanding work. [Expansion decision](evidence/RACEI03/EXPANSION.yaml)

**RACEW043** covers **RACEI04**, runnable preparation, training, resume, model export, generation and loopback commands for the verified CPU release scope. It links the capability matrix, experiment artifacts and remaining defect records. [Release handoff](release.md)

**RACEW044** covers **RACEI05**, the parallel composed Flex FP32 scan. The repaired kernel preserved ordered prefixes and matched training losses. At 1,024 and 2,048 positions its median composed training steps were 14% and 12% shorter than the pre-change release. The evidence includes the short-shape timings, the slower 256-position aggregate throughput, and the initial regression. [CPU scan measurements](evidence/RACEI05/FLEX_SCAN.yaml)

**RACEI06** reviews the [performance reporting specification](performance_reporting.md), including the
one-hour measured training minimum. **RACEI07** follows with the grand measurement plan and a
reproducible historical evidence report. **RACEI08** builds and functionally verifies the timed
training and Python evaluation code. **RACEI09** completed the 256-position Burn Exact
trial and stopped at user direction during the 1,024-position Burn Exact trial. [Measurement plan](performance_analysis_plan.md) ·
[Historical HTML report](performance_report.html) · [Performance notice decision](DECISIONS.yaml)

**RACEI10** is deferred. **RACEI11** prepares the shared one-million-row TinyStories
workload and verifies the bounded CPU path. **RACEI12** is on hold during the CPU
fix. Its serial schedule is learned RACE first, then Burn Exact, with a maximum
context of 4,096, up to five common epochs, a seven-hour cap per route, and peak
LR 0.003 with warm-up. [Saved checkpoint results](checkpoint_inference.md) ·
[TinyStories plan](performance_analysis_plan.md#next-comparison-on-tinystories)

**RACEI13–RACEI29** cover the requested CPU optimization and kernel checks while
the full pair stays deferred. **RACEI18–RACEI21** and **RACEI26** verified the five
isolated kernels. **RACEI29** verified a separate opt-in RACE attention experiment
and a standalone switch between the supplied and experimental implementations.
**RACEI30** verified the three 15-minute CPU trials and the same-data scorer.
Burn native PaperRatio led useful throughput. Burn Exact led aggregate and all
eight story-case accuracy comparisons at both checkpoint sets.
**RACEI31** verified the experimental RACE-only 15-minute CPU run with every
batch at 8,096 supervised positions per sequence. [Long-context results](race_8096_15_min_report.md)
**RACEI32** rescored the step-410 export on the original full validation and
eight frozen story cohorts. [Inference pack replay](race_8096_inference_report.md)
**RACEI33** compared Muon on hidden matrices with AdamW at full 8,096-position
training. [Optimizer comparison](race_8096_muon_report.md)
**RACEI34** resolved the RepoBucketMean SIMD precision assertion and restored
the fixture to the complete mixed release suite. [Release evidence](evidence/RACEI34/RACEI34-I1-a72f39b0e541.yaml)
**RACEI35** reconciled experimental RACE perplexity against the saved
checkpoints and audited training and scoring. Same-checkpoint parity at the
full packed width remains open. [Investigation report](race_experimental_perplexity_investigation.md)
**RACEI36** verified the trained-checkpoint diagnostic at 1,118, 4,096 and
8,096 positions for the three PaperRatio paths on one preserved packed window.
[Parity report](race_full_width_parity_report.md)
**RACEI37** completed the analysis and proposed controlled experiments to close
the loss and perplexity gap with standard softmax. The first proposed check
holds Q/K/V fixed while comparing five attention controls. [Running analysis](race_softmax_quality_analysis.md)
**RACEI38** registers the quality campaign, its opt-in switch contract and
the planned evidence, analysis and results records. [Campaign plan](experiments/README.md)
**RACEI39** adds explicit spec inspection and verified-model preflight for the
first experiment. [Registered EXP01 inputs](experiments/RACEEXP01-frozen-operators/INPUTS.md)
**RACEI40** completed the bounded EXP01 five-arm comparison. Norm and scale
are the leading I30 follow-up hypothesis. The long fixture also shows a
finite-collision effect. [EXP01 findings](experiments/RACEEXP01-frozen-operators/ANALYSIS.md)
**RACEI41** reproduced the matched P3/L3 versus Exact gap across three seeds
through update 1,024. [EXP02 results](experiments/RACEEXP02-matched-baselines/ANALYSIS.md)
**RACEI42** completed the EXP05 frozen key-norm screen. Both validation
captures passed the registered context-improvement gate for a later paired
training comparison. [EXP05 results](experiments/RACEEXP05-norm-information/ANALYSIS.md)
**RACEI43** qualified the opt-in trainable key-norm profile, full-sequence
scorer and three frozen calibrations in CPU release.
**RACEI44** completed the three-seed comparison at matched work. The
key-norm gate missed the confirmation threshold and remains opt-in.
**RACEI45** completed the frozen query-sharpness screen. It improved the
three story means and missed the pooled 1% floor. **RACEI46** completed
the frozen nested capacity screen. All eight P3/L6 draws worsened in
pooled validation. The separate 8,096-position training fixture favored
seven draws. **RACEI47** screened 48 positive Gaussian features. Every
draw worsened pooled validation context error. **RACEI48** found that
doubling beta on both query and key assignments reduced pooled frozen
context error by 3.70% at the saved 24-slot capacity and cleared its
registered gate. **RACEI49** qualified the separate trainable CPU
profile and scorer at two matched updates. **RACEI50** completed three
matched pairs at 1,024 updates. Double beta increased held-out NLL on
each seed and missed the confirmation gate. **RACEI51** measured last-layer
recent-key mass and local context on three frozen models. Both substitutions
and the full raw-softmax reference raised pooled held-out NLL. **RACEI52**
verified fixed-plane sensitivity to a common RoPE shift. The primary
sketch shift changed matched NLL by 0.30185 nats per target on average in
absolute terms while the raw reference replayed exactly. **RACEI53** tested
a same-capacity plane treatment on four fresh validation spans. It raised
deployment-offset loss and reduced shift sensitivity by 11.48%, below the
25% floor. **RACEI54** verified the audited masked B8 boundary states,
precision, signed cancellation, and chunked loss on one archived batch.
The measured forward matched the archived loss within `4.51e-8` nats per
target. **RACEI55** verified that immediate frozen transfer to the Exact-trained
trunk raised NLL by 0.45634 with the same all-P3/L3 readout. **RACEI56**
qualified four matched updates of the existing experimental AdamW and Muon
options, including independent scoring of both exports. **RACEI57** records
the larger comparison, which remains on hold.
[Masked readout evidence](experiments/RACEEXP07-readout-conditioning/ANALYSIS.md) · [Frozen transfer evidence](experiments/RACEEXP12-transfer-distillation/ANALYSIS.md) · [Optimizer qualification](experiments/RACEEXP09-optimizer-schedule/ANALYSIS.md)
[Recent-key attribution](experiments/RACEEXP10-recency-hybrid/ANALYSIS.md#2026-12-05--frozen-last-layer-outcome) · [Fixed-plane experiment](experiments/RACEEXP06-plane-geometry/PLAN.md)
[Nested L6 results](experiments/RACEEXP03-sketch-capacity/ANALYSIS.md#2026-12-05--nested-six-table-frozen-result) ·
[Positive F48 results](experiments/RACEEXP11-softmax-features/ANALYSIS.md#2026-12-05--fixed-48-feature-gaussian-screen) ·
[Symmetric beta results](experiments/RACEEXP04-temperature/ANALYSIS.md#2026-12-05--frozen-symmetric-beta-result) ·
[Double-beta qualification](experiments/RACEEXP04-temperature/evidence/DOUBLE_BETA_QUALIFICATION.yaml) ·
[Double-beta paired result](experiments/RACEEXP04-temperature/evidence/DOUBLE_BETA_PAIRED_RESULTS.yaml)
[Qualification](experiments/RACEEXP05-norm-information/evidence/QUALIFICATION.yaml) ·
[Matched run analysis](experiments/RACEEXP05-norm-information/ANALYSIS.md#2026-12-05--three-seed-paired-training-result) ·
[Query-sharpness results](experiments/RACEEXP05-norm-information/evidence/QUERY_NORM_RESULTS.yaml)
**RACEI14** remains queued for x86-v4 qualification after the trials.
[Three-route results](three_route_15_min_report.md) ·
[CPU optimization plan](cpu_optimization_plan.md)

## Phase J

**RACEW045** covers **RACEJ01**, the reviewed projected CUDA context and carried summaries. **RACEW046** covers **RACEJ02**, the reviewed loader and single-request cache source. CPU formatting, tests and CLI/service regressions passed. The initial card deferred its CUDA fixtures. J06 subsequently ran the three host-safe loader checks, including unavailable index and oversized summary rejection. [Operator source](evidence/RACEJ01/CUDA_SOURCE.yaml) · [Cache source](evidence/RACEJ02/CUDA_CACHE_SOURCE.yaml)

**RACEW047** covers **RACEJ03**, the explicit single-request CUDA library and CLI selector. The selected verified loader feeds the shared generation loop, and the service uses Flex. A stable-output CUDA generation fixture is deferred. H04 still needs same-device RACE and Exact parity and a matched measurement workload. [Generation source](evidence/RACEJ03/CUDA_GENERATION_SOURCE.yaml) · [Hardware qualification](evidence/RACEH04/HARDWARE.yaml)

**RACEW048** covers **RACEJ04**, the explicit Exact CUDA cache route and last-row vocabulary projection. The all-row Flex API passed its comparator regression. The same-device uncached Exact parity and rollback fixtures remain deferred. **RACEW049** covers **RACEJ05**, the matched source and CPU workload smoke. The test checked both legacy reports and rejected independently verified exports with mismatched provenance. H04 hardware qualification and measurements remain deferred. [Exact comparator source](evidence/RACEJ04/CUDA_EXACT_SOURCE.yaml) · [Matched benchmark evidence](evidence/RACEJ05/MATCHED_CACHE_SOURCE.yaml)

**RACEW050** verified **RACEJ06** on the available host. CUDA-feature release compilation and independent review passed, followed by 142 ordinary tests and five selected driver-independent fixtures. The CUDA-enabled binaries passed Flex checkpoint resume, export, generation and matched comparison, and returned checked unavailable-device errors for both CUDA selectors. Nine fixtures, device parity and GPU measurements still require a qualified CUDA device. [CUDA host evidence](evidence/RACEJ06/HOST_VALIDATION.yaml)

**RACEW051** verified **RACEJ07** and **RACEDEF059** through both optional carry launch
specializations on a real CubeCL CPU runtime. Context and summary bits matched. At that
checkpoint, the separate admission fixture exercised public Flex rejection. J09 updates that
public API, and CUDA device qualification remains pending.
[Shared carry evidence](evidence/RACEJ07/CARRY_CPU.yaml)

**RACEW052** verified **RACEJ08** and **RACEDEF073**. The standalone no-default optimizer release
build now passes. Std scheduler and legacy restore checks passed, as did CUDA-enabled Flex
checkpoint resume and export. [Optimizer compatibility evidence](evidence/RACEJ08/OPTIMIZER_NO_STD.yaml)

**RACEW053** implemented **RACEJ09**, checked Flex input placement for the public CUDA forward
operator. Release host compilation, 145 ordinary tests, five named driverless checks and real
CubeCL CPU staging passed. On CUDA hardware, the staged-versus-resident parity fixture must
still pass before device qualification. [Flex staging evidence](evidence/RACEJ09/FLEX_CUDA_HOST.yaml)

## Keep the plan and trackers aligned

Notify the user before starting the next performance requirement. Include its workload and hardware prerequisites. Correctness and compatibility checks continue. [RACEDEC061](DECISIONS.yaml)

| When | Update |
|---|---|
| Start or resume a requirement | Confirm its dependencies, open or resume its brief in [WORK_LOG.yaml](WORK_LOG.yaml), and record the status change in [IMPLEMENTATION_TRACKER.yaml](IMPLEMENTATION_TRACKER.yaml) and [STATE.yaml](STATE.yaml). |
| Implement, test, or review | Record stage attempts and receipts in the work log. Link acceptance evidence to the requirement and file failures in [DEFECTS.yaml](DEFECTS.yaml). |
| Change scope, sequencing, semantics, or a release gate | Record the affected requirement and rationale in [DECISIONS.yaml](DECISIONS.yaml). Update this roadmap for delivery-level changes and the feasibility plan for design changes. |
| Close a requirement or move to the next phase | Validate the current evidence, update the requirement status and state trail together, and select the next eligible requirement. |

Run `python3 -B docs/race/workflow.py check` after tracking changes and `python3 -B docs/race/workflow.py gate <ID>` before closing implementation. Live statuses and stage results stay in YAML.
