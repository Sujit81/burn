# RACEEXP02 analysis

## 2026-12-05 · Plan registered

The archived gap may change with seeds or execution conditions. Reproduce it with contemporary controls before measuring a candidate.

Execution is pending. The entry below is the planned decision rule. Add dated interpretations, confounds, decisions and receipt links after each attempt.

Advance when both routes are admitted and the primary work boundary and scorer are matched. Report baseline gap and uncertainty. If the new gap is near zero or changes sign, use absolute NLL gains and omit closure ratio.

[Plan](PLAN.md) · [Evidence](evidence/README.md) · [Results index](../RESULTS.yaml)

## 2026-12-05 · Paired design locked

RACEI41/W077 uses three seed pairs, a shared individual-story corpus, and
a primary full-validation score at update 1,024. The fixed I30 longer-story
subset is scored separately at initialization, end of warm-up, update 256,
and update 1,024. Using this subset for trajectory checks keeps the six
full-validation primary passes independent of interim results. The primary
analysis reports the loss difference for each pair, their mean, sample
standard deviation and range. Three seeds support a screening decision and
do not establish a population-level effect. [Locked study](STUDY.yaml)

## 2026-12-05 · Release tests and real-corpus preflight

The mixed release suite passed 196 tests, with one opt-in fixture ignored.
Both routes passed the full-corpus preflight with the second seed tuple.
The first update was matched across the pair. Within each route, the
one-update restart followed by the second update reproduced the direct
two-update ordered trace, loss and fixed validation-cohort metrics.
Independent verification also found matching named model and optimizer
moment tensor bytes between resumed and uninterrupted runs within each
route. The archive parameter IDs differed across independent launches.
Peak sampled RSS in the training preflight was about 1.37 GiB.
The official six-arm study then started from fresh initial weights.
[Preflight receipt](../../evidence/RACEI41/RACEI41-U1-d9bf7b946206.yaml)

## 2026-12-05 · Full matched baseline result

All six training runs finished at update 1,024. Within each seed pair the
initial shared FP32 tensor payloads and every ordered training window,
input/target count, scheduled/padded count and applied LR matched. The
primary validation score uses the same 2,443,888 valid targets for each
arm. Only the attention route and its own parameters differ within a pair.

| Seed | Matched training targets per arm | P3/L3 NLL | Exact NLL | P3/L3 − Exact NLL | P3/L3 PPL | Exact PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1,892,094 | 3.67849 | 3.44952 | 0.22897 | 39.586 | 31.485 |
| B | 1,892,914 | 3.66530 | 3.44261 | 0.22269 | 39.068 | 31.268 |
| C | 1,895,152 | 3.67579 | 3.45177 | 0.22402 | 39.480 | 31.556 |

The mean paired gap was **0.22523 nats per target**, with sample standard
deviation **0.00331** and range **0.22269–0.22897**. Exponentiating the mean
gap yields the geometric mean P3/L3-to-Exact perplexity ratio of **1.25261**.
These three paired trajectories reproduce the sign of the historical gap
at an earlier training horizon. They support screening an intervention
within this recipe and leave broader seed and later-checkpoint behavior open.

The fixed longer-story trajectory set contains 85,082 targets and overlaps
the full validation split. The table shows means across seeds. Both routes
learn over the four checkpoints, with Exact improving faster on this subset.
No subset metric was used to select a primary checkpoint.

| Updates | P3/L3 subset NLL | Exact subset NLL |
| ---: | ---: | ---: |
| 0 | 8.50584 | 8.50580 |
| 100 | 5.33116 | 5.32694 |
| 256 | 4.37323 | 4.28590 |
| 1,024 | 3.72318 | 3.42682 |

The six training runs took 74.0–79.7 wall seconds per P3/L3 arm and
90.7–91.1 per Exact arm. Peak sampled training RSS was 1.48 GiB. The
full campaign took 19.1 minutes, including scoring and artifact checks.
Maximum actual context widths were 1,089, 1,119 and 1,123 across the
three pairs. All measurements use three workers within the registered caps.
[Verified scores and runtime](evidence/RUN_RESULTS.yaml)

### Decision

Use these baselines to evaluate a norm-information treatment under RACEEXP05.
First compare a fixed key-norm weight against the same soft sketch on frozen
Q/K/V. That checks whether it recovers any lost context with no optimizer
effect. A consistent context improvement is a gate for a later paired
training test. EXP02 trained unchanged controls, so it has no candidate
quality improvement to report. [Campaign results](../RESULTS.yaml)
