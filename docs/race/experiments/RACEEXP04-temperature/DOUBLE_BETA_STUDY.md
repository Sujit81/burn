# RACEEXP04 matched double-beta training study

RACEI50 measures the qualified `double-beta-v1` profile against freshly
trained unweighted experimental P3/L3. Both use the same learned theta
parameterization, AdamW recipe and 24-slot scan. The candidate applies
the fixed factor `2.0` outside softplus in both assignments. Use the same
step-zero tensors and compare at the predeclared checkpoint. [Released qualification](evidence/DOUBLE_BETA_QUALIFICATION.yaml) ·
[Immutable study inputs](DOUBLE_BETA_STUDY.yaml)

## Work and scores

Train the three EXP02 data, weight and plane seed tuples serially,
alternating which arm starts each pair. Use the same prepared
individual-story TinyStories corpus, B8, LR 0.003, a 100-update warm-up,
and 1,024 committed updates. Keep the 4,096 configured cap and report
actual widths. Compare initial FP32 tensor bytes including theta and
planes, exact committed windows, useful and padded work, and LR from
both traces. Require the same ordered work as the matched EXP02 anchors.

Score the final verified exports against all 2,443,888 official
validation targets using length-aware B8. Compare pooled mean NLL,
perplexity and top-1 accuracy. Report per-seed effects, mean and sample
SD, range and gap to archived Burn Exact. Use the unchanged fresh
control scorer and replay the reviewed EXP02 control loss within
`1e-5` nats before interpreting the anchor gap. Use the fixed 160-story
longer-story cohort to describe updates 0, 100, 256 and 1,024. It overlaps
the primary split. Record the candidate's saved theta and effective beta
at those updates. [EXP02 recipe](../RACEEXP02-matched-baselines/STUDY.yaml)

## Decision and resource limits

Define gain as unweighted NLL minus double-beta NLL. Require a gain
above `1e-5` nats per target in all three pairs before advancing to
confirmation. Report its magnitude and uncertainty even if it is small.
The longer-story scores and runtime figures describe the registered
workload. They do not select the primary checkpoint. Any incomplete or
mismatched arm withholds a complete paired conclusion.

Use release Flex FP32 on the four-vCPU, 32-GiB CPU host, with three
Rayon and OpenMP workers and spin waiting for both training arms.
Only one child runs at a time. Use the registered per-stage wall caps,
8 GiB observed RSS per child and 2,400 seconds overall. Capture CPU
time, peak RSS and wall targets per second with per-child telemetry.
Retain raw data, checkpoints and logs beneath ignored `target`. Archive
only reviewed run evidence. The ground-truth Exact entries come from the
previous matched study at this update count. Fresh throughput ratios
apply to the two current CPU arms.
