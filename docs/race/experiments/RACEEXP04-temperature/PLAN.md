# RACEEXP04 Assignment sharpness and beta

**Hypothesis.** Training and representation may benefit from a different degree of assignment sharpness when entropy, saturation or mass gets pathological.

**Arms.** Keep P3/L3 and planes fixed. On frozen inputs compare the saved
beta with finite preregistered alternatives. Then compare unchanged
learned per-layer beta with a single treatment, such as fixed beta 1
or one different learned initialization or schedule. Evaluate a learned
per-head beta only when the diagnostics show a systematic head effect.

**Controls.** Specify positive parameterization, inference-time rule,
saved shape and any token/step-dependent schedule. Preserve the same
optimization settings for other weights. A replay with identical numerical
beta is a separate implementation control. Handle zero hard-hit support
separately when testing very sharp assignments.

**Evidence.** Assignment entropy, denominator/tiny-mass frequency, effective beta by checkpoint, theta gradients, head/position deltas and held-out NLL.

**Decision gate.** Choose a single temperature intervention with measurable paired gain and stable gradients. Reject candidates that introduce nonfinite values or hide coverage loss behind aggregate quality.

The [symmetric beta registration](SYMMETRIC_BETA_REGISTRATION.md) binds
the saved, half and double beta arms for the frozen screen before any
training comparison.

[Campaign protocol](../README.md#common-protocol) · [Switch contract](../SWITCHES.md) · [Evidence](evidence/README.md) · [Running analysis](ANALYSIS.md) · [race_experimental_perplexity_investigation](../../race_experimental_perplexity_investigation.md)
