# RACEEXP12 Exact initialization and teacher supervision

**Hypothesis.** An Exact-trained trunk or teacher signal may help RACE recover quality under the same student attention equation.

**Arms.** Keep the unchanged scratch P3/L3 reference. Compare a checked
transfer-only student with a transferred student using one frozen-Exact
teacher objective, and an Exact continuation control using the common
source checkpoint. Within transferred arms, match post-transfer work.
Initialize unmatched RACE weights and a fresh optimizer explicitly.

**Controls.** Separate transfer from distillation, and choose either
vocabulary KL or a feature-level objective first. Freeze teacher and
targets, use train-only examples for teacher outputs, and account for
pretraining, teacher forward time and cache storage separately and in
total. Evaluate student with its ordinary candidate route and NLL.

**Evidence.** Transfer mapping and missing tensors, teacher and student hashes, loss components, teacher compute/store, student-only metrics and end-to-end cost.

**Decision gate.** A transfer-only gain and a teacher gain are separate findings. Advance only if the relevant comparison remains competitive with teacher costs accounted for.

## RACEI55 reciprocal frozen readout diagnostic

Evaluate matched archived Exact and P3/L3 trunks at steps 0, 100, 256, and 1,024. Use all four layer schedules on each frozen recipient through its ordinary forward, so changing the first layer influences projections in the second. Keep the same learned P3/L3 planes and theta available to both recipients within each pair. Use the same official validation targets across every cell. Compare the fully P3/L3 schedules at step 1,024 for the primary transfer nomination. [Registration](FROZEN_TRANSFER_REGISTRATION.yaml) · [Executable spec](frozen-transfer-spec.json)

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [race_softmax_quality_analysis](../../race_softmax_quality_analysis.md)
