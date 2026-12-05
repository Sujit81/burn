# RACEEXP10 Recency and local Exact plus global sketch

**Hypothesis.** If short-range evidence is lost or distant unrelated keys absorb mass, a recency or local/global operator may recapture quality at bounded cost.

**Arms.** Compare unchanged P3/L3 with either one geometric decay rule or
one disjoint causal local-softmax window plus a sketch accounting for
older keys. Select the branch from frozen distance/error strata. Use
fixed window W and define split, empty-branch normalization, promotion
from local ring to global state, position gaps and rollback.

**Controls.** Same target order and width distribution, no double-counted
keys, matched context and cache visibility. Test whether a local gain
reduces useful long-range evidence. Full-history Exact layers/heads are a
distinct alternative with growing state rather than the fixed-window arm.

**Evidence.** Distance-binned NLL, local/global mass, ring and summary size, prefill/append parity and costs, and long retrieval with a working Exact control.

**Decision gate.** Advance only if local loss improves without an unacceptable observed long-context or resource trade-off under predeclared criteria.

## RACEI51 frozen last-layer attribution

Key-norm weighting and doubled temperature improved frozen context distance before worsening loss in matched training. Measure the downstream effect directly on the unchanged learned P3/L3 decoder. Use the last layer of each of the three archived EXP02 step-1,024 checkpoints on the same three held-out TinyStories spans and sampled query rows as the symmetric beta screen. The input binding includes the next token for every sampled query. [Double-beta result](../RACEEXP04-temperature/ANALYSIS.md#2026-12-05--three-seed-double-beta-training-result) · [Registration](LAST_LAYER_ATTRIBUTION.yaml) · [Executable spec](recency-attribution-spec.json)

Split the inclusive causal prefix at a fixed window of 64 keys, including the query position. The P3/L3 affinity is the sum of the three same-table assignment overlaps. Normalize over the same visible prefix for every comparison. Calculate raw softmax from the frozen projected Q and K, scaled by the square root of head width. Use the same V vectors in both branches. For a distribution with recent mass `m`, recent conditional context `R`, and older conditional context `O`, the recombined context is `m R + (1 − m) O`.

| Arm | Last-layer input to the attention output projection |
| --- | --- |
| Native | Ordinary composed learned P3/L3 context |
| Recombined | Native mass and both native conditional contexts |
| Raw softmax | Raw dot-product softmax over the whole visible prefix |
| Recent mass only | Raw-softmax recent mass and both native conditional contexts |
| Recent content only | Native mass and older conditional, raw-softmax recent conditional |

Pass the selected replacements through the frozen attention output projection, residual and FFN, final normalization, and vocabulary projection. Score identical query/target pairs in all arms. Verify ordinary forward replay, finite normalized branches, recombination, past-only visibility, and the all-local case. When the older prefix is empty, the mass-only arm must reproduce the native recombination and the content-only arm must reproduce the raw-softmax context. Report primary NLL and top-1 correctness, recent mass, context-distance changes, seed and story effects, and the per-child CPU and memory receipt.

The primary set is the 51 sampled query/target pairs with a nonempty older prefix. The 21 all-local pairs serve as controls. Evaluate the preregistered directional screen before advancing. These are reused diagnostic spans with dependent observations. A passing result can nominate a separately registered treatment for broader frozen validation and eventual training qualification. Serving state, parity, latency, long-range retrieval, and trained quality need separate tests.

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [race_softmax_quality_analysis](../../race_softmax_quality_analysis.md) · [operator_contract](../../operator_contract.md)
