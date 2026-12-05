# RACEEXP02 Contemporary Exact and PaperRatio controls

**Hypothesis.** The archived gap may change with seeds or execution conditions. Reproduce it with contemporary controls before measuring a candidate.

**Arms.** Burn Exact and the boundary-scan experimental P3/L3 baseline.
Optionally verify supplied PaperRatio at one matched checkpoint before
relying on it as an additional parity control. Use the I30 individual-story
regime for the first study. Pin initial common tensors, actual ordered
groups, tokenizer, masks, valid token counts, model size, AdamW and LR
schedule. Pair each seed tuple across arms.

**Checkpoints.** Capture initialization, end of warm-up, preregistered
post-warm-up boundaries and one primary final common update-and-target
boundary. Three paired seeds are a budget proposal. Admission caps and
sample count must be set in this run's own card before launch.

**Evidence.** Exact run specs, initial tensor digest, ordered-group trace digest per arm, matched counts and held-out per-seed scores at each checkpoint.

**Decision gate.** Advance when both routes are admitted and the primary work boundary and scorer are matched. Report baseline gap and uncertainty. If the new gap is near zero or changes sign, use absolute NLL gains and omit closure ratio.

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [three_route_15_min_report](../../three_route_15_min_report.md) · [THREE_WAY_RESULTS](../../evidence/RACEI30/THREE_WAY_RESULTS.yaml)
