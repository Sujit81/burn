# RACEEXP10 analysis

## 2026-12-05 · Plan registered

If short-range evidence is lost or distant unrelated keys absorb mass, a recency or local/global operator may recapture quality at bounded cost.

Advance only if local loss improves without an unacceptable observed long-context or resource trade-off under predeclared criteria.

## 2026-12-05 · Frozen last-layer outcome

RACEI51 evaluated the same 17 sampled positions in three held-out stories on three learned P3/L3 checkpoints at step 1,024. The 51 primary observations had older keys beyond the fixed 64-key recent window. The 21 all-local observations were controls. Every arm scored the same next token through the frozen decoder suffix. [Registration](LAST_LAYER_ATTRIBUTION.yaml) · [Structured results](evidence/LAST_LAYER_ATTRIBUTION_RESULTS.yaml)

| Final-layer context | Mean NLL | NLL increase vs native | Top-1 | Mean context L2 to raw |
| --- | ---: | ---: | ---: | ---: |
| Native P3/L3 | 4.1103 | 0 | 29.41% | 4.8793 |
| Recombined P3/L3 | 4.1103 | 0.00000004 | 29.41% | 4.8793 |
| Raw softmax | 6.0259 | 1.91556 | 15.69% | 0 |
| Recent mass only | 4.1824 | 0.07207 | 27.45% | 4.7278 |
| Recent content only | 4.6091 | 0.49880 | 23.53% | 3.3236 |

The raw reference put an average 55.50% of its mass on the 64 recent keys, versus 37.59% for the native model. Moving recent mass toward raw softmax reduced context L2 by 3.10% and raised NLL on two seeds. Replacing recent conditional content reduced context L2 by 31.88% and raised NLL on all three seeds and stories. The mass-only arm improved the nine EOS observations by 0.07355 nats and worsened the other 42 observations by 0.10328 nats. The raw reference raised loss on every seed and story. Both interventions missed the registered gate.

The frozen decoder followed its native context most successfully on these reused spans. The sharp loss increase for direct raw-softmax substitution measures compatibility with the already-trained RACE decoder. A separately trained Burn Exact model remains a distinct comparison. The sample contains 17 distinct token positions and establishes a diagnostic result for the last layer at widths 105, 485, and 1,055. Keep local/global qualification pending and proceed to the separate fixed-plane position-sensitivity test. [EXP06 plan](../RACEEXP06-plane-geometry/PLAN.md)

Saved-context reinsertion reproduced native logits bit for bit. Recombination differed by at most `1.816e-6` nats per target, with all-local score identities exact. The first report rejected a legitimate recent probability rounded to `1.0`. The corrected receipt records an independently normalized older share of `5.664e-19` and reproduces all original score and context fields. The probe process used 0.704 s wall time, 0.860 CPU s, and 89.67 MiB peak RSS on Flex FP32 with three workers. Those figures describe diagnostic execution. [Integration receipt](../../evidence/RACEI51/RACEI51-I1-c43f1be9fec1.yaml) · [RACEDEF118](../../DEFECTS.yaml)

[Plan](PLAN.md) · [Evidence](evidence/README.md) · [Results index](../RESULTS.yaml)
