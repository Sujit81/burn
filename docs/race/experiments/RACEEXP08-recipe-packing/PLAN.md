# RACEEXP08 Packing, effective batch and context curriculum

**Hypothesis.** The packed 8,096 run changed targets per update, boundary semantics and warm-up exposure. Isolate them from attention mechanism effects.

**Arms.** Start with individual stories and an equivalent packed layout
with segment-local visibility, BOS/EOS targets and position resets. Compare
the logits/loss and ordered targets before training. Then vary one axis
at a time: cross-story visibility, reset/position policy, special-target
policy, effective tokens per update, or context curriculum. Hold optimizer
and schedule in common token units where applicable.

**Controls.** Fix actual supervised target groups and count accumulation.
For a true effective-batch change, use both matched-token and matched-update
views with separate boundaries. For interactions run the same treatment
on Exact and unchanged PaperRatio. Use separate original-story and packed
holdouts with source-split and segment provenance.

**Evidence.** Segment and target digests, actual widths/positions, update and token counts, warm-up exposure, gradients, original/packed holdout NLL and cost.

**Decision gate.** Attribute a change only where the paired design preserves other axes. Stop if boundary handling is not equivalent in the parity control.

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [race_8096_inference_report](../../race_8096_inference_report.md) · [race_experimental_perplexity_investigation](../../race_experimental_perplexity_investigation.md)
