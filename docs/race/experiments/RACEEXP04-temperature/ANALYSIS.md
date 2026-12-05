# RACEEXP04 analysis

## 2026-12-05 · Plan registered

Training and representation may benefit from a different degree of assignment sharpness when entropy, saturation or mass gets pathological.

Execution is pending. The entry below is the planned decision rule. Add dated interpretations, confounds, decisions and receipt links after each attempt.

Choose a single temperature intervention with measurable paired gain and stable gradients. Reject candidates that introduce nonfinite values or hide coverage loss behind aggregate quality.

[Plan](PLAN.md) · [Evidence](evidence/README.md) · [Results index](../RESULTS.yaml)

## 2026-12-05 · Frozen symmetric beta result

On the same nine validation captures and 576 frozen causal rows, double
beta reduced pooled context L2 error against raw softmax by **3.70%**.
It improved all three story means and all three source-model means. Half
beta increased pooled error by **7.03%**. Both directions preserved
positive support, finite contexts and first-visible-key equality. The
saved and raw context vectors matched the prior probe on every row.
[Registration](SYMMETRIC_BETA_REGISTRATION.md) ·
[Verified results](evidence/SYMMETRIC_BETA_RESULTS.yaml)

| Input | Saved beta mean L2 | Half beta mean L2 | Double beta mean L2 | Reduction with double beta |
| --- | ---: | ---: | ---: | ---: |
| 105 positions | 2.267495 | 2.560603 | 2.073489 | 8.56% |
| 485 positions | 2.688240 | 2.853039 | 2.632489 | 2.07% |
| 1,055 positions | 2.689488 | 2.768802 | 2.656623 | 1.22% |
| Pooled | 2.548408 | 2.727481 | 2.454200 | 3.70% |

Double beta lowered mean normalized query slot entropy from 0.485 to
0.229 and visible-key slot entropy from 0.468 to 0.216. Mean effective
readout keys decreased from 167.38 to 114.99. Compared with saved beta,
303 rows improved, 201 worsened and 72 tied. The three source-model
reductions were 2.24%, 6.21% and 2.66%.

The probe kept the same 24-slot state and 6,528 logical FP32 A/U bytes per
layer at B1, H4 and D16. The child used 0.252 wall seconds, 0.228 CPU
seconds and 89.9 MiB peak RSS. All five prior probe outputs replayed
byte for byte.

### Progression decision

Double beta cleared each preregistered condition. Qualify a distinct
trainable profile that applies the fixed `2.0` multiplier to learned
`softplus(theta)` on both sides and keeps the original initial tensors.
Then compare held-out NLL and perplexity at matched training work. The
gain observed here is for frozen contexts from the registered stories.

## 2026-12-05 · Trainable profile qualification

`double-beta-v1` passed the CPU release qualification, including the
independent Q/K/V/theta adjoint oracle and the narrow cross-path FP32
fixture. The separately verified scorer used the same doubled learned
beta, causal mask and pooled masked NLL. The same configuration uses the
existing 24-slot state and matched initial tensors.

All three real seed-B B8 runs committed the same two updates and 4,094
training targets. Main and independent review checked the 23 named
initial tensors against the archived EXP02 model. Candidate effective
beta started at 2.0 in both layers with the original theta values.
Both explicit scorers consumed the same 85,082 held-out targets. The
feature-off control reproduced the original ordered training updates,
and the unweighted cohort NLL replay agreed exactly. Nine expected
rejections covered role, factor, layer metadata, feature availability,
and resume. [Verified qualification](evidence/DOUBLE_BETA_QUALIFICATION.yaml)

The first integration attempt compared two JSON renderings of the same
FP32 values. The final run verifies the actual FP32 bits, along with
the exact profile metadata. The two-update scores verify route and
artifact correctness. The next comparison uses three fresh matched
TinyStories pairs and the predeclared full validation checkpoint.

## 2026-12-05 · Three-seed double-beta training result

All six fresh TinyStories arms completed 1,024 AdamW updates at B8
on Flex FP32 with three workers, peak LR 0.003 and 100 warm-up updates.
The pairs started from identical named FP32 tensors and matched each
other and the archived EXP02 controls in committed work. All final
models scored 2,443,888 official validation targets. Burn Exact is
the archived EXP02 anchor at the same boundary. The configured context
cap was 4,096. The sampled batches reached 1,089, 1,119 and 1,123 positions.
[Registered study](DOUBLE_BETA_STUDY.yaml) · [Paired evidence](evidence/DOUBLE_BETA_PAIRED_RESULTS.yaml)

| Seed | Matched targets | Control NLL | Double beta NLL | Archived Exact NLL | Gain from double beta |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1,892,094 | 3.678489 | 3.684545 | 3.449516 | -0.006056 |
| B | 1,892,914 | 3.665298 | 3.665808 | 3.442605 | -0.000510 |
| C | 1,895,152 | 3.675789 | 3.688102 | 3.451768 | -0.012313 |

| Route | Mean NLL | Geometric mean PPL | Top-1 accuracy |
| --- | ---: | ---: | ---: |
| Unweighted learned-beta P3/L3 | 3.673192 | 39.377 | 29.388% |
| Double-beta P3/L3 | 3.679485 | 39.626 | 29.274% |
| Archived Burn Exact | 3.447963 | 31.436 | 33.635% |

Double beta increased mean NLL by **0.006293 nats per target**.
The sample SD across seeds was 0.005905 nats, with per-seed
gains from -0.012313 to -0.000510. Geometric mean perplexity changed by
**+0.63%** versus unweighted P3/L3. The gap to archived Exact
went from 0.225229 to 0.231522 nats. The maximum
fresh-control replay difference versus EXP02 was 1.18e-06 nats.
The candidate widened this gap by 2.79%.

### Longer-story learning trajectory

The fixed 160-story cohort contains 85,082 valid targets and overlaps
the official validation split. Reported effective beta pools the two
saved layers across three seed exports at each checkpoint. The reviewer
decoded the saved control theta from the verified FP32 tensors.

| Updates | Unweighted NLL | Double beta NLL | Mean control effective beta | Mean candidate effective beta |
| --- | ---: | ---: | ---: | ---: |
| 0 | 8.505844 | 8.506028 | 1.000000 | 2.000000 |
| 100 | 5.331157 | 5.318443 | 1.093437 | 2.158298 |
| 256 | 4.373230 | 4.371953 | 1.273993 | 2.258814 |
| 1,024 | 3.723184 | 3.728868 | 1.933242 | 2.380428 |

### CPU and memory

| Fresh route | Mean train wall s | Mean train CPU s | Mean targets/s | Peak training RSS GiB | Mean scoring wall s | Peak scoring RSS GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unweighted learned-beta P3/L3 | 74.31 | 207.75 | 25,485 | 1.491 | 59.26 | 0.392 |
| Double-beta P3/L3 | 76.35 | 210.56 | 24,800 | 1.485 | 45.25 | 0.392 |

All 36 children finished in 13.73 minutes including
training, exports and scoring. The fresh candidate scorer uses the
plain boundary scan and the ordinary control scorer uses composed
attention. Timings include these implementation choices and data loading.

### Decision

The profile missed the registered all-seed improvement threshold.
Keep the explicit profile available to reproduce the result. Double beta
improved the frozen context comparison and increased final held-out NLL
on every matched training seed.

The next experiment measures actual teacher-forced token NLL after a
frozen last-layer intervention. It will separate recent-key mass from
conditional local context at a fixed causal window.
[Local attribution plan](../RACEEXP10-recency-hybrid/PLAN.md)
