# RACEEXP05 frozen key-norm registration

RACEI42 screens a single positive weight on each key's existing soft
PaperRatio affinity. On a frozen query row the same finite soft weights
and values are used in both arms. The treatment multiplies each visible
key's weight by `0.5 + r²/(r²+r0²)` before normalization, where `r` is its
raw post-RoPE L2 norm. It introduces no new trainable parameters in this
probe. The scale `r0` is the median of the valid projected key norms pooled
across heads and positions of the source's disjoint development capture,
computed separately for each layer. The scale must be positive and finite.
No scored row enters calibration.

Use the exact registered EXP01 captures, masks, sampled query positions,
actual same-layer donors and FP64 comparisons. The numerical control is
the identical soft sketch without weighting. A constant positive key
multiplier is a normalization no-op control. The runtime experiment
identity explicitly enables the treatment and the existing EXP01 spec
continues to select the unchanged behavior. [Frozen EXP01 inputs](../RACEEXP01-frozen-operators/INPUTS.md)

The primary improvement for each layer–head–query is the control's context
L2 distance to raw dot-product softmax minus the treatment's distance. Positive
values indicate closer context. Reuse the raw reference and common support.
Record means, medians, improved/worse/tie counts, calibration and weight
ranges. Treat absolute differences at most `1e-12` in context L2 as ties.
Both original validation captures at width 1,118 must have mean improvement
above that roundoff floor with no loss of soft support to justify a later paired
training test of this treatment. The 4,096 and 8,096 training fixtures are
secondary diagnostics. A mixed result withholds progression for this
specific treatment. The comparison gives no trained NLL or perplexity.

Limit execution to the eight registered captures, five existing arms plus
the one treatment, one batch lane on CPU, three Rayon/OMP workers, at most
600 wall seconds and 8 GiB monitored child RSS. The signed decision applies
only to this one sampled story and fixed candidate. [Mechanism plan](PLAN.md)

[Opt-in probe spec](probe-spec.json)
