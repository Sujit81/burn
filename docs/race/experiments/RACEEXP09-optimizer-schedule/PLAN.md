# RACEEXP09 Optimizer and learning-rate exposure

**Hypothesis.** Early effective optimization work, rather than attention width alone, may explain a portion of the packed model's quality gap.

**Arms.** Keep the same ordered data and attention route. Compare update-
versus token-keyed warm-up under identical AdamW first, then AdamW versus
the recorded Muon/AdamW group policy under a common warm-up. Test one
alternative LR schedule after these comparisons if the evidence supports it.
Calculate both LR trajectories on the frozen ordered target groups before
training. If they coincide, record an equivalent control or predeclare a
comparison where the independent schedule intervention actually differs.

**Controls.** Independent pairing by data and weights seeds, exact effective
targets per update, shared peak LR in the warm-up comparison, and predeclared
optimizer grouping. Record the effective LR and bytes/format for resume or
model-only outputs. Include both attention algorithms before claiming an
optimizer–architecture interaction.

**Evidence.** Per-group LR and gradient summaries, warm-up targets, named state fingerprints, matched checkpoints and held-out NLL and accuracy.

**Decision gate.** Select an optimization setting that improves paired held-out NLL across predeclared checkpoints. Do not infer recipe effects from equal wall time.

## RACEI56 four-update optimizer qualification

Run the existing experimental P3/L3 trainer from the original EXP02 seed-A configuration with plain AdamW and with Muon for hidden matrices plus AdamW for the remaining trainable parameters. Use the same four B8 updates, the same archived scratch initialization and warm-up, and a single common held-out score. Verify the distinct optimizer partition, checkpoint evidence and executable route admission before registering a larger quality comparison. [Qualification registration](OPTIMIZER_QUALIFICATION.yaml)

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [race_8096_muon_report](../../race_8096_muon_report.md) · [MUON_COMPARISON](../../evidence/RACEI33/MUON_COMPARISON.yaml)
