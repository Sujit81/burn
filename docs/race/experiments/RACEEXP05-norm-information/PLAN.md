# RACEEXP05 Norm information in the implicit kernel

**Hypothesis.** Normalized directions discard potentially useful key preference and query sharpness carried by the norms in standard scaled dot products.

**Arms.** Compare raw Exact with cosine softmax at a scalar gain fit only on
development, then frozen. If the gate indicates a norm effect, test a
bounded positive key-amplitude gate and query-norm-based sharpness as
separate treatments versus unchanged P3/L3. Give each new rule a distinct
semantic profile and record its initial parameters.

**Controls.** Stratify by Q/K norm bins fixed from training/development.
A global multiplier on a query cancels in a normalized positive readout.
Ensure the tested feature actually changes relative mass, keeps K updates
separable by token and agrees during prefill and generation.

**Evidence.** Norm distributions, context error and NLL by norm bins, parameter count, saturation and state/throughput costs, and paired aggregate NLL.

**Decision gate.** Advance if norm bins and matched loss support a gain without an uncontrolled parameter-capacity effect. Record any remaining gap attributable to angular scoring.

The frozen key-only weight passed its context gate. The
[trainable registration](TRAINING_REGISTRATION.md) fixes the next qualification
and paired quality protocol. Query sharpness remains a separate treatment.

The key-norm training profile missed the confirmation gate. The
[query-sharpness registration](QUERY_NORM_REGISTRATION.md) keeps keys
unweighted and compares query-dependent temperature with a fixed
entropy-matched control on three held-out stories.

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [assignment_contract](../../assignment_contract.md)
