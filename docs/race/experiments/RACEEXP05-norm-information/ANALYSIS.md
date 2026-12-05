# RACEEXP05 analysis

## 2026-12-05 · Plan registered

Normalized directions discard potentially useful key preference and query sharpness carried by the norms in standard scaled dot products.

Execution is pending. The entry below is the planned decision rule. Add dated interpretations, confounds, decisions and receipt links after each attempt.

Advance if norm bins and matched loss support a gain without an uncontrolled parameter-capacity effect. Record any remaining gap attributable to angular scoring.

[Plan](PLAN.md) · [Evidence](evidence/README.md) · [Results index](../RESULTS.yaml)

## 2026-12-05 · Frozen weighting screen opened

RACEI42/W078 opened after the EXP02 baselines were pushed as `53dfb038`.
EXP02 reproduced the loss gap across all three pairs, while EXP01 found
the largest mean context change on the I30 captures when moving from raw
softmax to calibrated cosine. This screen can distinguish the effect of
one fixed key-norm weight on the unchanged soft sketch before committing
time to a trained candidate. [Frozen registration](FROZEN_REGISTRATION.md) ·
[Matched baseline result](../RACEEXP02-matched-baselines/ANALYSIS.md)

## 2026-12-05 · Frozen key-norm result

The monitored run completed three development calibrations and five
measurement captures. It reproduced all 320 unweighted component rows
from EXP01 exactly. Each capture below contains 64 paired layer–head–query
observations under the same masks, donors and sampled positions. Every
calibration used 4,472 valid projected keys per source layer.

| Frozen source and input | Unchanged soft L2 to raw | Weighted soft L2 to raw | Mean reduction | Improved / worse / tied |
| --- | ---: | ---: | ---: | ---: |
| I30 Exact, validation 1,118 | 0.90792 | 0.89699 | 0.01093 | 37 / 19 / 8 |
| I30 P3/L3, validation 1,118 | 2.68105 | 2.66038 | 0.02068 | 36 / 20 / 8 |
| I30 Exact, training fixture 4,096 | 0.80528 | 0.79175 | 0.01353 | 39 / 17 / 8 |
| I30 P3/L3, training fixture 4,096 | 2.44984 | 2.43474 | 0.01510 | 33 / 23 / 8 |
| I31 P3/L3, training fixture 8,096 | 0.28797 | 0.26654 | 0.02143 | 38 / 18 / 8 |

Both validation captures improved in mean and median context distance
without losing any positive-support keys. The mean reductions relative to
the unchanged soft sketch were **1.20%** and **0.77%**. The ×2 constant
control preserved context, total variation and support in every row. All
long fixtures are numerical training rows and the two validation captures
share a single story. Many individual rows worsened despite the positive
means. Treat the result as a narrow mechanism screen, with no trained
quality or perplexity conclusion.

The release run finished in **6.03 seconds** wall at **912 MiB** observed
peak RSS, and no cap fired. Release verification passed 201 ordinary tests
and retained the opt-in EXP01 artifact fixture outside that count.
[Verified measured data](evidence/RUN_RESULTS.yaml)

### Decision

The preregistered gate passed. The next test should bind this key-only
change to a distinct training-and-scoring profile and compare its held-out
NLL on the same matched work as the EXP02 controls. Keep the scale recipe
fixed and avoid additional attention changes in that comparison. Use an
explicit candidate scorer and manifest so any trained result reflects the
candidate operator. [Registration](FROZEN_REGISTRATION.md) · [Results index](../RESULTS.yaml)

## 2026-12-05 · Trainable profile qualification

`key-norm-gate-v1` passed the 205-test mixed CPU release suite, including
analytic key-norm gradients, masked NaN and causal behavior, exact budget
admission, plain/autodiff parity and candidate Burnpack isolation. The
three registered training-only calibrations each pooled 4,472 key norms
per layer. The effective FP32 scales and file digests are frozen in the
qualification record for exact replay before paired training.

The seed-B smoke completed two B8 optimizer updates per arm, with the
same starting FP32 tensors, ordered windows and 4,094 valid training
targets. Each model scored the same 85,082 validation-cohort targets.
The feature-off unweighted run reproduced deterministic updates and
trained tensor bytes. Its scorer replayed the common-build control's
mean NLL within `1.20e-6` nats. The smoke also verified six explicit error
paths covering artifact selection, feature-off admission, tampered
scales and resume. The two-update scores qualify the routes. Quality
evidence starts at the registered three-seed, 1,024-update comparison.
[Qualification evidence](evidence/QUALIFICATION.yaml) · [Paired protocol](TRAINING_REGISTRATION.md#paired-quality-study-gate)

## 2026-12-05 · Three-seed paired training result

All six fresh TinyStories arms committed 1,024 updates at B8 with three
Flex CPU workers, AdamW, peak LR 0.003 and a 100-update warm-up. Calibration
files replayed exactly before training. Within each seed, both arms started
from identical FP32 tensors and followed the same ordered windows and
learning rates as the EXP02 anchor. Each final model scored all 2,443,888
official validation targets. Exact values below come from the reviewed
EXP02 exports at the same work boundary. The configured context cap was
4,096 positions. The maximum actual training width was 1,123.
[Frozen study](PAIRED_STUDY.yaml) · [Verified run results](evidence/PAIRED_RESULTS.yaml)

| Seed | Training targets per arm | Actual max width | Unweighted NLL | Key-norm NLL | Archived Exact NLL | NLL gain from gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1,892,094 | 1,089 | 3.678489 | 3.681456 | 3.449516 | -0.002967 |
| B | 1,892,914 | 1,119 | 3.665298 | 3.678971 | 3.442605 | -0.013674 |
| C | 1,895,152 | 1,123 | 3.675789 | 3.675283 | 3.451768 | +0.000505 |

| Route | Mean NLL | Geometric mean PPL | Top-1 accuracy |
| --- | ---: | ---: | ---: |
| Unweighted P3/L3 | 3.673192 | 39.377 | 29.388% |
| Key-norm P3/L3 | 3.678570 | 39.590 | 29.356% |
| Archived Burn Exact | 3.447963 | 31.436 | 33.635% |

The gate raised mean NLL by **0.005378 nats per target**.
The sample SD across seeds was 0.007391 nats with per-seed gains from
-0.013674 to +0.000505. Key-norm perplexity changed by
**+0.54%** versus fresh unweighted P3/L3. The mean gap
to archived Exact changed from 0.225229 to 0.230607 nats
(a 2.39% wider gap). The largest unweighted
control replay difference was 1.18e-06 nats.

### Learning trajectory

These pooled means use the frozen 160-story cohort with 85,082 valid
targets per model. It overlaps the primary split. Checkpoint selection
was fixed before any score.

| Updates | Unweighted NLL | Key-norm NLL | Mean cohort gain |
| --- | ---: | ---: | ---: |
| 0 | 8.505844 | 8.505836 | +0.000008 |
| 100 | 5.331157 | 5.334992 | -0.003835 |
| 256 | 4.373230 | 4.374010 | -0.000780 |
| 1,024 | 3.723184 | 3.718862 | +0.004322 |

At update 1,024 this cohort favored the gate by 0.004322 nats while the
full validation split favored the unweighted control. The fixed cohort
provides a length-focused diagnostic with a different sample mix.

### CPU and memory

| Fresh route | Mean training wall s | Mean CPU s | Mean training targets/s | Highest training RSS GiB | Mean scoring wall s | Highest scoring RSS GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unweighted P3/L3 | 74.88 | 208.84 | 25,286 | 1.472 | 59.25 | 0.384 |
| Key-norm P3/L3 | 75.71 | 210.99 | 25,011 | 1.483 | 45.14 | 0.392 |

The campaign completed in 13.94 minutes
including every calibration and scoring pass. Process RSS includes
model, data loading and runtime allocations. The scorer costs include
their respective attention paths and the same masked NLL reduction.
The gated scorer uses the plain boundary scan, while the ordinary control
scorer uses the composed path. Their scoring time combines the choice of
implementation with the attention treatment.

### Progression decision

The profile missed the registered gate requiring every seed to
improve by more than 1e-5 nats. Keep the profile available for
reproduction. The earlier frozen context gains came from one
held-out story and do not establish a corresponding model-quality
gain. Query-dependent assignment sharpness remains a separate
mechanism for a future frozen screen.

## 2026-12-05 · Frozen query-sharpness result

The supervised release probe completed 576 paired context observations
across three distinct validation stories, all measured on the same three
unweighted EXP02 sources. Each source/layer calibration pooled 4,472
training-only query norms. The constant query multiplier matched mean
development assignment entropy, and every measured row preserved
positive soft support. [Frozen registration](QUERY_NORM_REGISTRATION.md) ·
[Verified probe results](evidence/QUERY_NORM_RESULTS.yaml)

| Story width | Unweighted mean L2 | Entropy-matched mean L2 | Query-norm mean L2 | Reduction vs unweighted | Reduction vs entropy match |
| --- | ---: | ---: | ---: | ---: | ---: |
| 105 | 2.267495 | 2.269750 | 2.248522 | 0.837% | 0.935% |
| 485 | 2.688240 | 2.689199 | 2.684870 | 0.125% | 0.161% |
| 1,055 | 2.689488 | 2.689933 | 2.686940 | 0.095% | 0.111% |
| Pooled | 2.548408 | 2.549627 | 2.540111 | 0.326% | 0.373% |

The query-dependent multiplier improved each story mean against both
controls. Against the unchanged arm, 287 rows improved, 217 worsened and
72 tied. Against the entropy-matched arm, 291 improved, 213 worsened and
72 tied. The first visible key returned the same value in all four arms.
The prior EXP01 and EXP05 key-norm probes replayed byte for byte.
The original run took 3.63 wall seconds. A byte-identical repeat on its
original binary measured 4.88 wall seconds, 4.84 CPU seconds and 913 MiB
peak RSS for the selected process. [Telemetry correction](../../evidence/RACEI47/FROZEN_TELEMETRY.yaml)

The pooled reduction of 0.326% missed the preregistered 1% floor. Keep
query sharpness available as a frozen diagnostic. Advance to the frozen
P3/L3 versus nested P3/L6 capacity test at matched beta. Training and
held-out NLL remain unmeasured for the query-only treatment.
[Next experiment](../RACEEXP03-sketch-capacity/PLAN.md)
