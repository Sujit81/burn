# RACEEXP05 trainable key-norm profile

## Qualification

RACEI43 adds `key-norm-gate-v1` as an explicit CPU experiment. Use the
experimental P3/L3 boundary scan and multiply each key's post-softmax
assignment vector by `0.5 + r²/(r²+r₀²)`. The scan uses the weighted
assignment for both bucket mass and value accumulation. The raw post-RoPE
key norm `r` contributes a gradient to the decoder. A positive finite
per-layer `r₀` stays fixed throughout training. No model parameters are
added. Mask invalid keys before computing their norms. Use the same
positive weighting and causal visibility in the scorer.

The [calibration registration](CALIBRATION.yaml) pins one training window
and each seed's unweighted EXP02 step-1,024 source. Capture keys during the
source model's own forward pass. Derive each scale from the median of the
4,472 valid FP64 L2 norms in its layer and record its effective FP32 value.
The trained source informs the scale at the target horizon. Candidate
training uses fresh weights and fresh optimizer state from the matched
EXP02 initialization. This study will measure the gate and this scale
calibration policy together. Official validation enters only scoring.

Qualify the isolated feature, the analytical forward and gradient oracle,
masking and causality, the checked workspace limit, and an actual per-story
TinyStories update. The campaign artifact binds its profile, frozen scales
and calibration provenance to a verified decoder export. Scoring must
consume that explicit profile and reproduce the candidate's loss reduction.
Exercise both wrong-profile rejection directions, ordinary feature-off
behavior and candidate resume rejection. Artifacts for this step support
full-sequence scoring. Resume, cache/serving use, CUDA and long-context
measurements require separate qualification.

## Paired quality study gate

RACEI44 can start after RACEI43 is independently reviewed, verified and
pushed. Register exact executables, inputs and caps before the first
measured training run. Use the [EXP02 recipe](../RACEEXP02-matched-baselines/STUDY.yaml)
with seed tuples A, B and C. Compare the candidate with a freshly run
unweighted P3/L3 control for each seed. Alternate order by seed. Use the
verified EXP02 Exact score as an anchored reference and verify the fresh
unweighted control against the archived work and quality evidence before
interpreting movement toward Exact.

Reproduce all three qualification calibration files byte-for-byte before
training any seed. Use the same release feature set for the candidate and
fresh control scorers. Qualify the fresh control scorer on the same
export and cohort as the feature-off legacy scorer. The unweighted
primary score must replay the archived mean NLL within `1e-5` nats to
use the Exact anchor. Record any numerical scorer differences.

Use the same batch of eight individual stories, the 4,096 configured cap,
three Flex CPU workers, AdamW, peak learning rate `0.003`, 100-update
warm-up and 1,024 committed updates. Match initial FP32 tensor contents,
ordered windows, input and target counts, scheduled and padded counts,
and applied learning rates. Score 2,443,888 official validation targets
per final export with the same length-aware batch order and pooled
token reduction. If available, report the fixed 160-story subset at
updates 0, 100, 256 and 1,024 as descriptive trajectory evidence. It
overlaps the primary split. Report observed context widths separately
from the configured cap and record wall time, CPU seconds and peak RSS.

The primary effect is unweighted P3/L3 mean NLL minus candidate mean NLL
at update 1,024. Report each seed, the paired mean and sample standard
deviation, the range, and `exp(-mean effect)` as the geometric mean
candidate/control perplexity ratio. Include candidate-to-Exact gaps and
the fraction of the reproduced mean gap closed when the denominator is
positive. Advance to confirmation only if all three seeds improve by
more than the `1e-5`-nat scorer replay tolerance. Report the magnitude
even when small, and retain mixed or worse results as campaign evidence.
Omit a complete paired conclusion if any seed lacks matched work or a
verified score. Three seeds support this screening decision within the
registered recipe.
