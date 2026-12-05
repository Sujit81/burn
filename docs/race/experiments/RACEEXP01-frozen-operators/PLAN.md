# RACEEXP01 Frozen Q/K/V operator comparisons

**Hypothesis.** Norm removal, the angular kernel and the finite soft sketch can produce different errors. Isolate them before choosing an architecture change.

**Arms.** On each frozen post-RoPE Q/K/V capture, score the same chosen query rows
with raw scaled dot-product softmax, development-calibrated cosine softmax,
exact powered-angular P3, finite P3/L3 hard collisions, and the current finite
soft sketch. Keep V, query indices, masks and visibility constant. Compare
the finite variants on the checkpoint planes. Use nested additional planes
only for the preregistered sampling control. State zero-vector rules and
report hard zero-hit coverage separately from normalized context error.

**Inputs.** Use matched I30 controlled models through their saved 4,096 cap;
original held-out stories reach 1,118. A literal 4,096 capture from these
models needs a predeclared, provenance-bound derived pack, or a clearly
labeled numerical training fixture. At 8,096 use I31's trained RACE source
with its preserved real input and a raw softmax oracle on the same tensors.
The archived Exact-trained model cannot supply an 8,096 activation. Do not
infer one by changing its config or present an I36 training row as held-out
quality. Require disjoint members when deriving held-out pack data.

**Budget.** Maximum two sequences per width per source checkpoint and 12
captures in total, at most 32 queries per layer per capture, five core
operators plus three registered controls, and eight extra deterministic
plane draws of at most 12 tables. Use serial B1 FP32 model calls, FP64
references, three Rayon and OMP workers, 10 minutes total, and monitored
child RSS stop at 8 GiB. All captures, loads and optional layer substitutions
count toward those limits. Register the inputs and runtime scope first.

**Evidence.** Capture IDs, source split and actual width, per-layer/head Q/K norms, context error and support, entropy, mass, hit rates, logits/KL and sampled NLL where available. Preserve FP64 oracle and position/mask evidence.

**Decision gate.** Use the raw-to-cosine delta to nominate norm treatment, the cosine-to-angular delta to test the kernel family, the angular-to-hard delta to test sketch sampling and the hard-to-soft delta plus entropy/mass to test temperature. Freeze one supported training candidate or report insufficient evidence.

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [race_softmax_quality_analysis](../../race_softmax_quality_analysis.md) · [race_full_width_parity_report](../../race_full_width_parity_report.md)
