# RACEEXP11 positive Gaussian feature screen

RACEI47 tests whether a separable positive feature map brings frozen
contexts closer to raw scaled dot-product softmax. Use the same nine
held-out captures and causal query rows as RACEI45, with three verified
EXP02 P3/L3 source models. Keep all model weights and captured Q/K/V
fixed, use raw FP64 softmax as the reference, and replay saved P3/L3 as
the control. The norm and nested sketch treatments stay off. Use the
registered EXP03 L6 results as a descriptive comparison at the same
48-slot logical summary capacity. [Inputs](positive-f48-spec.json) ·
[L6 study](../RACEEXP03-sketch-capacity/evidence/NESTED_L6_RESULTS.yaml)

## Estimator and numerics

Let `x = q / d^(1/4)` and `y = k / d^(1/4)`, where `d` is the head
dimension. For each independently drawn `g ~ N(0, I)` use
`log_phi_g(x) = g·x - ||x||²/2`. Average the 48 feature products per
visible key. For a fixed pair the expectation is the exponential of the
scaled dot product. Estimate that kernel with
`logsumexp_g(log_phi_g(x) + log_phi_g(y)) - log(48)`, then normalize once
across the visible key prefix. Compute the dots, norms, log sums and
context in FP64. Do not use local key rescaling without an exact log
correction. Require finite context, identical positive causal support
and the first-visible-value invariant. Verify a direct independent FP64
feature-product oracle on bounded inputs and log-domain arithmetic on
inputs that would overflow a direct exponential.

## Draws and measurements

Use width 48 and eight registered Gaussian banks. The seeds are the
first four SHA-256 bytes, as little-endian integers, of
`RACEEXP11-positive-gaussian-f48-v1-draw-N` for `N=1..8`. Use a local
deterministic RNG with separate domains for layers. Reuse the same
draw/layer/head-width combination across captures and record actual
little-endian FP32 bank digests. The saved P3/L3 planes and beta are the
control. The positive map uses its own Gaussian bank and fixed width.
It needs no fitted scale or development capture.

Measure L2 context error to the raw reference for all 576 sampled
layer–head–query rows and all eight draws. Record maximum key
probability and effective key count `1/sum(p²)` for the reference,
P3/L3 and each draw. Report per-story and per-draw gains, dispersion
and worst draw. Logical FP32 summary storage is
`4 * B * H * features * (head_dim + 1)` bytes for the positive map.
Report capacity alongside the saved 24-slot sketch. The frozen CPU
probe does not measure training or serving cost.

## Progression gate

Advance only if every held-out story improves over P3/L3 by more than
`1e-12` mean L2, pooled mean L2 improves at least 1%, at least six of
eight pooled draw means improve and finite/support checks pass on
all rows. Pool each draw and row equally and preserve unfavorable
draws. A passing result nominates the fixed-width profile for a
separately qualified training path.

Execute release, CPU batch one, three Rayon and OMP workers, at most
600 wall seconds and 8 GiB observed child RSS. Verify earlier probes
with the same release binary and preserve all raw logs under ignored
`target`.
