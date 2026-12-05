# RACEEXP11 analysis

## 2026-12-05 · Plan registered

When direct powered-angular attention misses Exact, a separable positive feature map may target the exponential dot product more directly.

Execution is pending. The entry below is the planned decision rule. Add dated interpretations, confounds, decisions and receipt links after each attempt.

Reject unstable or uneconomical estimators. Promote only if the matched candidate closes the gap enough for its stated resource budget.

[Plan](PLAN.md) · [Evidence](evidence/README.md) · [Results index](../RESULTS.yaml)

## 2026-12-05 · Fixed 48-feature Gaussian screen

The frozen probe replayed the same 576 validation rows across three
TinyStories stories and three EXP02 models. Raw softmax and saved P3/L3
contexts matched the prior screens on all shared rows. It compared
each row against eight fixed 48-feature Gaussian draws with FP64
log-domain normalization. All 4,608 comparisons had finite context and
common positive causal support. [Registration](POSITIVE_F48_REGISTRATION.md) ·
[Verified results](evidence/POSITIVE_F48_RESULTS.yaml)

| Input | P3/L3 mean context L2 | Positive F48 mean context L2 | Change with F48 | Improved draw means |
| --- | ---: | ---: | ---: | ---: |
| Validation, 105 positions | 2.267495 | 2.757444 | +21.61% | 0/8 |
| Validation, 485 positions | 2.688240 | 3.150700 | +17.20% | 0/8 |
| Validation, 1,055 positions | 2.689488 | 3.078301 | +14.46% | 0/8 |
| Pooled validation | 2.548408 | 2.995482 | +17.54% | 0/8 |

Every draw worsened pooled context error by 13.99–22.40%. The earlier
48-slot nested L6 comparison reached mean L2 of 2.617466 over the same
validation rows. At B1, four heads and head dimension 16, the logical
FP32 A/U payload for positive F48 and nested L6 is 13,056 bytes per layer,
compared with 6,528 for P3/L3.

| Arm | Mean effective keys | Mean largest key probability |
| --- | ---: | ---: |
| Raw softmax | 37.85 | 43.05% |
| Saved P3/L3 | 167.38 | 16.61% |
| Positive F48 | 33.41 | 32.27% |

The positive map concentrated more mass than P3/L3 by both diagnostics.
Its average concentration moved toward the raw reference while the
actual context error increased. An estimator of the unnormalized
kernel can still produce biased normalized weights at finite width.

The probe reproduced byte-for-byte output in 0.654 wall seconds at
0.621 CPU seconds and 89.7 MiB observed peak RSS. The original combined
shell receipt inherited CPU and peak RSS from earlier replays. The
repaired supervisor measures each child directly and rechecked all
three affected probes. [Telemetry correction](../../evidence/RACEI47/FROZEN_TELEMETRY.yaml)

### Progression decision

The fixed F48 profile missed all three context-error thresholds.
Finite and causal-support checks passed.
Retain the frozen evidence and skip training qualification for this
width and draw policy. This screen leaves larger feature counts and
different estimators unmeasured. A symmetric assignment temperature
sweep at fixed P3/L3 can test the remaining sharpness hypothesis without
adding state.
