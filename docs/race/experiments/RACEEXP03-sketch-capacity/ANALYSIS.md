# RACEEXP03 analysis

## 2026-12-05 · Plan registered

Additional independent tables may reduce finite sketch error if the target kernel is already a good approximation on the chosen tensors.

Execution is pending. The entry below is the planned decision rule. Add dated interpretations, confounds, decisions and receipt links after each attempt.

Promote a larger sketch only if it improves validation NLL with supported resource cost. More tables alone shrinking kernel error earns no quality claim.

[Plan](PLAN.md) · [Evidence](evidence/README.md) · [Results index](../RESULTS.yaml)

## 2026-12-05 · Nested six-table frozen result

The release probe evaluated the saved P3/L3 and eight nested P3/L6 draws
on 640 layer–head–query rows. The original tables, beta and causal
positions stayed fixed. The 576 validation rows come from three stories
across three unweighted EXP02 sources. The remaining 64 rows come from
the I31 packed training fixture. [Registration](NESTED_L6_REGISTRATION.md) ·
[Verified results](evidence/NESTED_L6_RESULTS.yaml)

| Input | L3 mean context L2 | Nested L6 mean context L2 | Change with L6 | Improved draw means |
| --- | ---: | ---: | ---: | ---: |
| Validation, 105 positions | 2.267495 | 2.398822 | +5.79% | 0/8 |
| Validation, 485 positions | 2.688240 | 2.747881 | +2.22% | 0/8 |
| Validation, 1,055 positions | 2.689488 | 2.705694 | +0.60% | 1/8 |
| Pooled validation | 2.548408 | 2.617466 | +2.71% | 0/8 |
| Packed training diagnostic, 8,096 positions | 0.287971 | 0.277806 | -3.53% | 7/8 |

Each draw's pooled validation error increased by 1.35–3.80%. The
sample SD of the eight absolute paired validation effects was 0.024803
L2 units. The packed diagnostic used a different trained source and
sequence layout. These results show a regime difference and leave the
effect of context length alone unresolved.

All 5,120 comparisons retained positive soft support, and the duplicate
tail and first-visible value checks passed. The raw reference and L3
contexts matched the previous query screen exactly on the shared 576
rows. The three prior complete probe outputs also replayed byte for
byte. Logical FP32 A/U state at B1, four heads and head dimension 16
increased from 6,528 to 13,056 bytes per layer. The frozen CPU probe took
5.38 wall seconds. A byte-identical repeat on its original binary
measured 4.23 wall seconds, 4.21 CPU seconds and 916 MiB peak RSS for the
selected process. [Telemetry correction](../../evidence/RACEI47/FROZEN_TELEMETRY.yaml)

### Decision

The nested L6 profile missed the registered validation gate. Keep the
probe available with its frozen draw set. The 8,096-position result
supports a separate long-context hypothesis. Candidate training and
held-out NLL remain unmeasured for nested L6.
