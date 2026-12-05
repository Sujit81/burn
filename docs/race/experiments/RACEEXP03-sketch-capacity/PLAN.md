# RACEEXP03 Table count and bits per table

**Hypothesis.** Additional independent tables may reduce finite sketch error if the target kernel is already a good approximation on the chosen tensors.

**Arms.** P3/L3 versus a nested P3/L6 with the original three tables as a
strict prefix. Replay both at identical numerical beta. In training keep
the same learned-beta initialization and policy in both arms. A pure fixed
beta test freezes both. Use a P3/L12 replay only if the first comparison
shows a capacity effect. If changing P is warranted, compare P2/L12,
P3/L6 and P4/L3 at 48 slots under a separate matched capacity sweep.

**Controls.** Hold masks, norms, Q/K/V, and other recipe settings fixed.
Separate changes in angular exponent from changes in projection count and
A/U state. Record independent seeds and overlap between nested planes.

**Evidence.** Kernel/context error, table variance and cross-table correlation, beta trajectory, admitted shape, logical/cache bytes and paired NLL/RSS.

**Decision gate.** Promote a larger sketch only if it improves validation NLL with supported resource cost. More tables alone shrinking kernel error earns no quality claim.

[The nested L6 registration](NESTED_L6_REGISTRATION.md) fixes the saved
plane prefix, eight appended draws, context comparison and validation
progression threshold before the frozen run.

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [assignment_contract](../../assignment_contract.md)
