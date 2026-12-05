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

## RACEI52 frozen common-shift diagnostic

Freeze the captured final-layer Q, K and V from the same nine RACEI51 inputs. Rotate every Q and K by the same FP64 RoPE offset, with zero as the reference, 1,024 as the primary offset, and 256 as auxiliary. Earlier activations, the current key and causal prefix visibility, V, planes and learned beta stay fixed. Use each archived model's verified rotary configuration. The operator should preserve FP64 raw dot scores and raw softmax contexts under both shifts. The existing decoder replay scores the native context and four counterfactuals on identical next tokens. [Registration](ROPE_SHIFT_REGISTRATION.yaml) · [RACEI51 evidence](../RACEEXP10-recency-hybrid/evidence/LAST_LAYER_ATTRIBUTION_RESULTS.yaml)

Require bitwise native reinsertion and invariant raw downstream loss. Evaluate mean absolute paired NLL change at shift 1,024 on the same 51 primary observations. Report signed effects as well, including 21 separate technical control observations. A repeatable change above the registered threshold establishes position sensitivity and can nominate a later geometry treatment. The treatment would need its own held-out improvement checks.

## RACEI53 frozen table-wise phase bank

Rotate the three saved tables by phases 0, 256, and 1,024 respectively, using the same resulting bank for Q and K. Preserve 24 slots, the saved learned beta, and the full causal prefix. Compare the distinct bank with native P3/L3 at deployment offset zero and at the common shift of 1,024. Evaluate these contexts through the fixed last-layer replay. Verify invariant raw softmax and the algebraic co-rotation control. [Registration and sealed data selection](TABLE_PHASE_REGISTRATION.yaml) · [Sensitivity evidence](evidence/ROPE_SHIFT_RESULTS.yaml)

Use one previously unnamed official validation story in each of four width bands, selected by the fixed hash rule. Each model scores eight primary rows in each story, yielding 96 paired observations over 32 distinct positions. Require a pooled zero-offset NLL gain of at least 0.01 nats, consistent gains above numerical tolerance across seeds and stories, at least 25% less mean absolute shift response, and no pooled deterioration beyond tolerance at the shifted offset. A passing candidate warrants a broader validation cohort.

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [assignment_contract](../../assignment_contract.md) · [race_softmax_quality_analysis](../../race_softmax_quality_analysis.md)
