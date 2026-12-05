# RACEEXP10 Recency and local Exact plus global sketch

**Hypothesis.** If short-range evidence is lost or distant unrelated keys absorb mass, a recency or local/global operator may recapture quality at bounded cost.

**Arms.** Compare unchanged P3/L3 with either one geometric decay rule or
one disjoint causal local-softmax window plus a sketch accounting for
older keys. Select the branch from frozen distance/error strata. Use
fixed window W and define split, empty-branch normalization, promotion
from local ring to global state, position gaps and rollback.

**Controls.** Same target order and width distribution, no double-counted
keys, matched context and cache visibility. Test whether a local gain
reduces useful long-range evidence. Full-history Exact layers/heads are a
distinct alternative with growing state rather than the fixed-window arm.

**Evidence.** Distance-binned NLL, local/global mass, ring and summary size, prefill/append parity and costs, and long retrieval with a working Exact control.

**Decision gate.** Advance only if local loss improves without an unacceptable observed long-context or resource trade-off under predeclared criteria.

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [race_softmax_quality_analysis](../../race_softmax_quality_analysis.md) · [operator_contract](../../operator_contract.md)
