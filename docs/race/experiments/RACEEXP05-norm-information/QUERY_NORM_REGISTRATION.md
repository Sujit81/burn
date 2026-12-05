# RACEEXP05 query-dependent sharpness screen

RACEI45 tests query-dependent assignment temperature on frozen model
projections. Use `query-norm-sharpness-v1` in the campaign probe. Start
from the three verified unweighted EXP02 P3/L3 exports at step 1,024.
Each model runs its ordinary plain Flex source forward once per capture.
All compared contexts use the same post-RoPE Q, K and V and the source's
learned beta and sketch planes. Training weights, key temperature, key
assignments, causal visibility and values are fixed. The key-norm gate
from RACEI44 stays off. [Matched key-norm result](ANALYSIS.md#progression-decision)

## Intervention and control

Use `beta_q = beta * (0.5 + r²/(r²+r0²))` before the query softmax over
each table's slots. Let `r` be the raw post-RoPE query norm in FP64.
Freeze `r0` at the per-source, per-layer median of the 4,472 valid query
norms on the registered development prefix. Use real saved P3/L3 planes
and learned beta for every arm. This temperature changes the relative
query slot probabilities, which then change key affinity.

The first control is unchanged P3/L3. The second uses a constant
per-source, per-layer query temperature multiplier. Solve for it on
`[0.5, 1.5]` so that mean normalized query assignment entropy on all valid
development positions matches the treatment. Pool queries over heads and
tables. Use a deterministic monotonic fit with at most 48 bisection
steps. In a flat fit choose `1.0` when it matches the target. Record the
residual and require absolute error at most `1e-10`. Both branches keep
key temperature at saved beta. [Assignment contract](../../assignment_contract.md)

## Frozen inputs

Use the [registered spec](query-norm-spec.json), including all artifact
and token digests. Each source has one development capture and one
measurement capture per held-out story. The 1,118-position development
prefix is the existing packed training row used in EXP05. Use its
valid queries for calibration. Never fit from official validation.

To choose held-out stories, verify the original validation shard from
the EXP02 manifest. Restrict to offset-zero rows and exclude the story
used in the earlier EXP05 screen. In each of the inclusive width bands
64–127, 256–511 and 768–1,117 select the row with the smallest SHA-256 of
the manifest's lowercase hex digest, newline and document ID. Cover the
whole selected row. For width `T`, sample `floor(i*(T-1)/7)` at each
`i=0..7`, for both layers and all four heads. Every arm sees the same
prefix ending at that query position. The three actual widths are 105,
485 and 1,055. The spec uses 12 model captures and 576 measured rows.

## Decision gate

For each measured row, use the L2 distance to raw scaled dot-product
softmax context over the same visible keys and values. Aggregate by
story across the three source models, layers, heads and positions. Record
row-level and aggregate distances, improved/worse/tied counts, query
norms, fitted scales, entropies and support. Treat differences in L2
distance of at most `1e-12` as ties. Verify finite weights and contexts plus unchanged
positive soft support on every row. The first visible key must produce
the same context in all four arms.

Advance only if the treatment has lower mean L2 than both controls by
more than `1e-12` on every distinct story and reduces pooled mean L2 at
least 1% versus unchanged P3/L3. Otherwise archive the result and move
to the frozen finite-sketch-capacity mechanism. A passing result supports
registration of a separate matched training study. The frozen screen
measures operator contexts at these inputs.

Use CPU-only release execution, three Rayon/OMP workers, batch one,
FP32 source projection and FP64 oracle calculations. Cap the whole
run at 600 wall seconds and 8 GiB child RSS. Keep raw logs under ignored
`target`. Verify that the prior EXP01 and EXP05 key-norm probe identities
and default behavior remain stable.
