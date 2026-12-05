# RACEEXP04 trainable double-beta qualification

RACEI49 qualifies the frozen screen's selected direction as explicit
`double-beta-v1` training and scoring. Use the standalone Flex FP32
experimental P3/L3 boundary path. Compute `2.0 * softplus(theta)` from
the original learned layer parameter before both query and key slot
softmax. Keep the original theta parameter, seeded planes, decoder
tensors, optimizer recipe and 24-slot state. The factor is fixed. It
introduces no calibration or trainable parameter. [Frozen results](evidence/SYMMETRIC_BETA_RESULTS.yaml)

The legacy unweighted profile uses its saved effective beta. Both
profiles retain the same parameter shapes and identical seeded step-zero
tensor contents, including theta and frozen planes. Qualification checks
that the multiplier participates in differentiation through theta and
enters both query and key assignments. Verify the causal prefix and
mask, checked attention budget, first valid key and plain Flex against
tracked evaluation. An independent composed-oracle fixture can use
`theta_ref = theta + log(2 + exp(theta))` on moderate values, which gives
the doubled softplus and preserves the derivative to the underlying
theta leaf.

Use a distinct versioned model-only manifest and Burnpack role. Bind
the fixed multiplier and model member digests. The scorer explicitly
loads the candidate and shares the ordinary pooled masked loss and
length-aware batching. Exercise rejection in both directions for
ordinary and candidate model bundles, and verify that a stripped or
changed outer manifest cannot silently route the candidate through an
ordinary loader. Preserve the existing key-norm artifact semantics.
Reject candidate resume before creating trial output. A request for this
profile with the feature off fails at admission.

## CPU correctness run

Reuse EXP02 seed B `(data 31, weights 43, planes 101)`, the original
individual-story TinyStories manifest, config, AdamW, B8, LR `0.003`,
100-update warm-up and three workers. Run two fresh updates per arm.
Compare all 23 named initial FP32 tensors against the matched control
and the archived EXP02 initialization. Match ordered work, learning
rates, and admitted route counters. Verify the final candidate's
teacher-forced score on the same fixed 160-story validation cohort with
85,082 targets as the unweighted control. Record artifact identity,
loss arithmetic and measured resource bounds. [EXP02 study](../RACEEXP02-matched-baselines/STUDY.yaml) ·
[Prior qualification pattern](../RACEEXP05-norm-information/evidence/QUALIFICATION.yaml)

Use CPU Flex release, offline locked dependencies and no GPU. Cap the
complete qualification at 360 seconds with 8 GiB per child. Keep all
bulk files under ignored `target` and archive scoped receipts. After
independent review and publication, a separate card can register the
three-seed matched-work quality comparison and record effective beta
at its predetermined checkpoints. The frozen and two-update results
qualify scope and semantics for that study.
