# RACEEXP04 symmetric assignment beta screen

RACEI48 varies the saved numerical beta in **both** query and key soft
assignments. Use `symmetric-beta-v1` with saved beta, half beta and double
beta as the three P3/L3 arms. Leave the source model, width, saved planes,
projected Q/K/V, unit directions, values and causal prefix unchanged.
Raw scaled dot-product softmax supplies the FP64 reference on the same
visible keys. Query-norm weighting, key-norm weighting, nested tables and
positive Gaussian features stay off. [Bound spec](symmetric-beta-spec.json)

The treatment uses two fixed positive multipliers, `0.5` and `2.0`, on
saved beta before each table softmax, symmetrically for Q and K. A
multiplier of `1.0` must agree with the saved P3/L3 context. Verify both
candidate arms against explicit eight-slot table softmax, ensure
the first-visible key always returns its value, and check causal suffix
invariance and finite positive support. The screen fits no calibration
parameters and introduces no random draw.

Use the nine RACEI47 held-out captures and the same 576 layer–head–query
rows. They cover three distinct TinyStories stories at 105, 485 and
1,055 positions across three verified EXP02 checkpoints. Record absolute
beta, context L2 against raw softmax, mean normalized query slot entropy,
mean normalized key slot entropy over visible keys, positive soft mass
and the effective visible-key count for each arm. Normalize slot entropy
by `ln(8)` for each table. Compute effective key count as
`1 / sum(p_key²)` on the final normalized visible-key weights. Report per-story and
per-source means, coverage, and the change from saved beta. The
24-slot logical FP32 A/U state remains fixed at 6,528 bytes per layer
at B1, H4 and D16. [Prior concentration result](../RACEEXP11-softmax-features/ANALYSIS.md#2026-12-05--fixed-48-feature-gaussian-screen)

Advance an arm only if it reduces mean context L2 by more than `1e-12`
on each held-out story, reaches at least 1% pooled reduction and
improves at least two of the three source-model means by more than
`1e-12` L2. Require finite
weights, contexts and positive support on every tested row. If both
arms pass, select the larger pooled relative reduction and use half beta
for a tie within `1e-12` in that ratio. Preserve every arm and story outcome. A pass
nominates a subsequent trainable study. The current screen has no
training loss or serving qualification.

Use locked CPU release, batch one, three Rayon and OMP workers, 600
wall seconds and 8 GiB observed child RSS. Supervise each execution
with the per-child monitor from RACEDEF112 and check earlier raw probe
outputs byte-for-byte.
