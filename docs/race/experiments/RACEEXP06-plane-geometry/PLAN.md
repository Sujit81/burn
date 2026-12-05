# RACEEXP06 Plane geometry and position sensitivity

**Hypothesis.** Finite fixed planes can be redundant across tables or sensitive to an absolute position shift even when standard relative-position scores are invariant.

**Arms.** Freeze pre-RoPE Q/K/V, common causal visibility, relative gaps
and token IDs. Apply a common allowed absolute shift to Q/K and compare
Exact and the sketch against their own unshifted baselines. Separate a
deterministic seed sweep from changing the number of planes or tables.
Test one head-specific frozen bank, trained normalized planes, or
decorrelation treatment only if the baseline shows a persistent effect.

**Controls.** Preserve initialization and compare against paired seeds.
Document that learned planes do not inherit the independent isotropic
collision expectation. Recompute cache state after any projection change.

**Evidence.** Shift response, Exact residual, effective occupancy, cross-table correlation, plane/parameter identities and quality by absolute position.

**Decision gate.** Advance a geometry change only if it reduces repeatable shift or redundancy error and improves matched held-out quality. Separate seed variation from gain.

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [assignment_contract](../../assignment_contract.md) · [race_softmax_quality_analysis](../../race_softmax_quality_analysis.md)
