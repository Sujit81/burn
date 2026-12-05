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
