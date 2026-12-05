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

## RACEI54 masked B8 and signed cancellation

Replay the eight official TinyStories windows from EXP02 seed A immediately after its archived update-256 snapshot. The original update-257 batch has 3,111 valid targets and 185 padded positions at width 412. Verify exact order and artifact digests. Evaluate the existing experimental decoder and chunked loss forward with no update. Check actual slot mass, weighted value summaries and sampled context against an independent inclusive FP64 prefix expansion. Compare dense and chunked objectives on the same hidden and vocabulary weights and verify the archived loss. [Fixture, inputs, and bounds](MASKED_BATCH_REGISTRATION.yaml)

Run a separate cancellation fixture with a hole inside the sequence, a fully masked lane, and signed values spanning two blocks. Verify exact mask zeros and compare state with contribution-aware error bounds. Test the same synthetic input with one and three worker threads. A clean bounded result closes this diagnostic without a change to trained or serving behavior.

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [operator_contract](../../operator_contract.md) · [race_full_width_parity_report](../../race_full_width_parity_report.md)
