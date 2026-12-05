# RACEEXP07 Readout stability and value information

**Hypothesis.** Small mass, cancellation or a shared equation difference can affect context and gradients independently of sketch capacity.

**Arms.** Expand token weights in a FP64 oracle and compare reference
numerator, denominator, context and selected gradients with the FP32
prefix. Cover first valid token, masked rows, zero hard-hit cases, long
prefixes and small positive mass separately. Verify dense/chunked
vocabulary loss on identical logits. Only after localizing a problem,
compare precision-preserving rescaling or wider accumulators first.

**Controls.** Treat clipping/epsilon, per-table normalization or learned
V projection/gates as different semantics. Change one at a time, using a
capacity-matched control for new value parameters. Check full versus
prefill/append parity before any serving use.

**Evidence.** Oracle mass/outputs, nonfinite and zero-mass counts, signed cancellation, gradient outliers, parity receipts and recipe-matched held-out NLL if run.

**Decision gate.** File and isolate a reproduced correctness defect before reading quality. Admit a new equation only with evidence of better loss and valid cache semantics.

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [operator_contract](../../operator_contract.md) · [race_full_width_parity_report](../../race_full_width_parity_report.md)
