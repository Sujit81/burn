# RACEEXP03 nested six-table screen

RACEI46 compares the saved P3/L3 soft sketch with nested P3/L6 on the
same frozen FP32 projections. Keep the original three tables in saved
order and append three independent Gaussian tables. Use the same saved
numerical beta for the saved and appended tables, with P fixed at three.
Hold raw Q/K/V, unit directions, causal visibility and readout fixed.
The two norm treatments stay off. [Scope and hypothesis](PLAN.md)

For L6 add the two three-table affinity sums before normalizing once.
Repeating the original block as a tail is a numerical control. The
normalized L6 context must match the original L3 context within `1e-12`
for that control. Verify an independent six-table reference, finite and
positive soft support, first-key causality and unweighted FP64 context
agreement with the original FP32 source.

## Inputs and draws

The [registered spec](nested-l6-spec.json) binds the same nine measured
validation captures as the query-sharpness screen. They cover three
distinct TinyStories stories at 105, 485 and 1,055 positions, each replayed
on three verified unweighted EXP02 step-1,024 models. Reuse the exact
sampled query indices. Add the registered 8,096-position I31 packed
training fixture as a descriptive diagnostic. The long capture has a
different source, packing and length. It stays out of the validation gate.
This study fits no scales and needs no development capture.

The eight draw seeds in the spec are the first four SHA-256 bytes, as
little-endian integers, of `RACEEXP03-nested-p3-l6-v1-draw-N` for `N=1..8`.
Each draw has six total tables and generates only the three appended
tables. Use a local deterministic RNG, distinct seeds per layer and
standard normal FP32 plane entries. Reuse each appended bank for the
same draw, layer and head dimension across captures. Record the actual
little-endian FP32 digests of saved prefix and appended banks. The draw
seed set and the treatment are frozen before inspecting measurements.

## Metrics and gate

For each of 640 layer–head–query rows, record the raw scaled dot-product
softmax reference and the context L2 distance for saved L3 and each of
the eight L6 draws. Report L6 minus L3 for mass per table, soft support,
and per-story and per-draw paired distance gains. Weight each draw and
sampled row equally for the validation aggregate. Report the spread of
L6 outcomes across draws conditional on the saved prefix. Also report
logical FP32 A/U summary bytes per layer as
`4 * batch * heads * tables * 2^3 * (head_dim + 1)`. Actual training and
serving costs require a separate workload.

Advance the nested treatment only if all three validation story means
improve versus L3 by more than `1e-12`, the pooled mean L2 reduction
versus L3 reaches 1% and at least six of the eight draw-level pooled
means improve. Require unchanged positive soft support and finite results
throughout. Do not use the packed training result in this decision.
A pass nominates the treatment for a separately qualified training path.

Run batch one on CPU release with three Rayon and OMP workers. Cap the
whole probe at 600 wall seconds and 8 GiB observed child RSS. Keep raw
captures under ignored `target`, verify prior probe identities and archive
compact independently reviewed results.
