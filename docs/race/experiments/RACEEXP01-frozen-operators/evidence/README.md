# RACEEXP01 evidence

Prior evidence provides the baselines below. The measured campaign run and its
exact invocation are linked separately.

[race_softmax_quality_analysis](../../../race_softmax_quality_analysis.md) · [race_full_width_parity_report](../../../race_full_width_parity_report.md)

**Collect on execution.** Capture IDs, source split and actual width, per-layer/head Q/K norms, context error and support, entropy, mass, hit rates, logits/KL and sampled NLL where available. Preserve FP64 oracle and position/mask evidence.

[Plan](../PLAN.md) · [Analysis](../ANALYSIS.md) · [Receipt protocol](../../EVIDENCE.md)

[Proposed registered inputs](../INPUTS.md)

RACEI39 verified the registered eight-capture spec and three model bundles.
The resolved spec digest is
`2791106911c54d96310229f4cbb8def30787d7085b513d68d41b2b7246789883`.
Neither the input rows nor any operator results were produced during admission.
[Runner admission receipt](../../../evidence/RACEI39/RACEI39-I1-9237d817e100.yaml)

The official supervised release run is `RACEEXP01-operators-seed29-1`.
Its [execution receipt](../../../evidence/RACEI40/RACEI40-I1-ff27257d9191.yaml)
contains the exact process monitor, command, and log hash. The monitor
starts its wall timer before launching the standalone child, checks RSS,
reaps the child on cutoff, and preserves the raw output. Use the supervised
invocation for campaign evidence and select a fresh run ID for any rerun.
Direct CLI invocation only has cooperative phase-level wall checks. The
large verified input shard is loaded before retaining the selected rows.
[Compact verified results](RUN_RESULTS.yaml) · [Interpretation](../ANALYSIS.md)
