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
