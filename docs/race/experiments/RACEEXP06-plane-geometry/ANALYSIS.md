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

## 2026-12-06 · Fixed table-phase bank outcome

RACEI53 tested one bank with phases 0, 256, and 1,024 at the same 24-slot capacity. Four fresh-for-intervention stories at widths 99, 201, 365, and 547 yielded 32 distinct primary next-token positions. Each was scored on three archived models for 96 paired observations. The full official validation split had previously been scored in aggregate. [Cohort and rules](TABLE_PHASE_REGISTRATION.yaml) · [Structured results](evidence/TABLE_PHASE_RESULTS.yaml)

| Bank | Zero-offset NLL | Zero-offset top-1 | Shifted NLL | Shifted top-1 | Mean absolute paired shift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Saved P3/L3 | 3.7392 | 29.17% | 3.7474 | 29.17% | 0.18841 |
| Fixed table phases | 3.7573 | 27.08% | 3.7410 | 27.08% | 0.16677 |

The candidate raised deployment-offset NLL by 0.01814 nats per target and worsened two of three seed means and three of four story means. It reduced mean absolute NLL movement by 11.48%, below the registered 25% floor. Shifted NLL improved by 0.00641 and cleared that individual criterion. The candidate missed three of four progression criteria. Keep the geometry nomination closed for this bank. The separate I52 sensitivity finding still stands. [Decision ledger](../../DECISIONS.yaml)

The 12 first-key controls matched the ordinary logits bitwise, and the paired raw and exact co-rotation context errors stayed at or below `4.38e-15` and `5.37e-16` respectively. All three FP64 candidate bank digests matched the independently derived hashes from archived planes. The probe took 0.603 s wall and 0.694 CPU s with 90.12 MiB peak RSS. The measured treatment is frozen and the cohort is small. Continue with a separate readout conditioning diagnostic before nominating another quality change. [Integration receipt](../../evidence/RACEI53/RACEI53-I1-0a986d732522.yaml) · [EXP07 plan](../RACEEXP07-readout-conditioning/PLAN.md)

[Plan](PLAN.md) · [Evidence](evidence/README.md) · [Results index](../RESULTS.yaml)
