# RACEEXP06 analysis

## 2026-12-05 · Plan registered

Finite fixed planes can be redundant across tables or sensitive to an absolute position shift even when standard relative-position scores are invariant.

Advance a geometry change only if it reduces repeatable shift or redundancy error and improves matched held-out quality. Separate seed variation from gain.

## 2026-12-06 · Frozen common-shift result

RACEI52 used three step-1,024 RACE checkpoints and the 51 primary next-token observations inherited from RACEI51. A common rotation moved the final-layer Q and K relative to the fixed planes while preserving V, all earlier activations and causal visibility. The downstream decoder remained frozen. [Registration](ROPE_SHIFT_REGISTRATION.yaml) · [Structured results](evidence/ROPE_SHIFT_RESULTS.yaml)

| Arm | Mean NLL | Mean signed change | Mean absolute paired change | Top-1 |
| --- | ---: | ---: | ---: | ---: |
| Native P3/L3 | 4.1103 | 0 | 0 | 29.41% |
| P3/L3 shifted +256 | 4.0624 | −0.04788 | 0.28438 | 29.41% |
| P3/L3 shifted +1,024 | 3.9980 | −0.11233 | 0.30185 | 31.37% |
| Raw softmax at zero offset | 6.0259 | Reference | Reference | 15.69% |
| Raw softmax shifted +1,024 | 6.0259 | 0 | 0 | 15.69% |

The primary shift exceeded the 0.01-nat sensitivity floor. Every seed and story exceeded the group floor. Signed effects varied. Seed B worsened by 0.01980 nats at +1,024, and the longest story worsened by 0.00909. The nine EOS observations improved by 0.43618 nats on average, compared with 0.04293 across the other 42 observations. Mean absolute movement alongside this directional variation supports a geometry sensitivity result on these captures. Qualification of a geometry treatment requires a separate test on fresh spans at zero offset and a repeatable reduction in shift sensitivity.

Across all 72 targets, the raw +1,024 NLL matched its own zero-offset value exactly. The maximum scaled FP64 raw dot error was `2.145e-14` across both offsets. The largest scaled raw context error was `7.687e-15`. Each native score matched its sealed RACEI51 counterpart, all nine first-key logit checks passed bitwise, and the three legacy probe files were byte-identical. The three-worker CPU probe took 0.764 s wall, 0.899 CPU s, and 89.96 MiB peak RSS. These are diagnostic resource figures from the selected child. [Integration receipt](../../evidence/RACEI52/RACEI52-I1-579916482861.yaml)

[Plan](PLAN.md) · [Evidence](evidence/README.md) · [Results index](../RESULTS.yaml)
