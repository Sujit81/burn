# RACEEXP09 analysis

## 2026-12-05 · Plan registered

Early effective optimization work, rather than attention width alone, may explain a portion of the packed model's quality gap.

Select an optimization setting that improves paired held-out NLL across predeclared checkpoints. Do not infer recipe effects from equal wall time.

## 2026-12-06 · Matched four-update qualification

RACEI56 independently created the EXP02 seed-A initial model for both optimizer arms. Both whole Burnpack tensor payloads matched the archived 23-tensor initialization. Each arm replayed the first four official TinyStories B8 updates in the same archived order, with 6,492 supervised tokens, widths 185, 225, 231 and 178, and a common linear warm-up from `0.00003` to `0.00012`. Both layers used the experimental P3/L3 boundary path and every update admitted the chunked vocabulary loss. [Registration](OPTIMIZER_QUALIFICATION.yaml) · [Structured results](evidence/OPTIMIZER_QUALIFICATION_RESULTS.yaml)

| Optimizer | AdamW tensors | Muon tensors | Frozen tensors | Step-four export | Validation NLL | Top-1 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| AdamW | 21 | 0 | 2 | Model and verified restart | 8.50167 | 0.06229% |
| Hidden-matrix Muon plus AdamW | 9 | 12 | 2 | Verified model only | 8.50885 | 0.06229% |

The first pre-update NLL matched bitwise across the arms. Independent comparison of the step-one model records found differences in exactly the 12 designated hidden matrices. The 11 remaining tensors matched bitwise, including the two frozen plane tensors, which also matched initialization at step four. The final tensor payloads differed and both independent model loads scored all 85,082 registered validation targets with the same evaluator. The Muon arm matched the existing policy, applying Muon to 65,536 parameters and AdamW to the other 524,610 trainable parameters. [Integration receipt](../../evidence/RACEI56/RACEI56-I1-7d6abcebf900.yaml)

The four-update result verifies matched work, parameter grouping, and scorer compatibility while both models remain in warm-up. It serves as the technical prerequisite for a larger matched comparison. The larger run remains on hold. [Decision ledger](../../DECISIONS.yaml)

[Plan](PLAN.md) · [Evidence](evidence/README.md) · [Results index](../RESULTS.yaml)
