# RACEEXP11 Positive features for dot-product softmax

**Hypothesis.** When direct powered-angular attention misses Exact, a separable positive feature map may target the exponential dot product more directly.

**Arms.** On frozen Q/K/V compare analytic exponentiated dot product,
current PaperRatio and one dimension- and strength-pinned positive feature
estimator. Evaluate a predeclared small feature-count sweep with fixed
draw seeds. Train at most one stable candidate against matched Exact and
P3/L3. This is a separate semantic family.

**Controls.** Preserve Q/K norm information, causal support and value
representation. Require finite overflow-safe projection and normalization.
A stabilization that rescales keys differently changes the kernel.
Start with a fixed known projection and account for estimator variance,
output sensitivity and cost before adding trainable parameters.

**Evidence.** Kernel/context error and variance by norm/length, mass and nonfinite checks, cache/workspace bytes, measured runtime and paired held-out NLL.

**Decision gate.** Reject unstable or uneconomical estimators. Promote only if the matched candidate closes the gap enough for its stated resource budget.

The [first frozen registration](POSITIVE_F48_REGISTRATION.md) binds one
48-feature Gaussian estimator, eight deterministic draws and the same
held-out inputs as the prior sketch-capacity screen.

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [race_softmax_quality_analysis](../../race_softmax_quality_analysis.md)
