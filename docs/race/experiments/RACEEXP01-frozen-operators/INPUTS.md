# RACEEXP01 proposed input registration

These identities were checked during runner work, before any probe scores
were observed. The execution card must bind them to its final spec and verify
the model, data, tokenizer and token identities before capturing activations.
Paths in this file are relative to the repository root. The artifacts remain
in the ignored workspace.

## Checkpoints and sketch donors

| Source | Artifact and SHA-256 of `manifest.json` | Finite hard/soft donor |
| --- | --- | --- |
| I30 Exact at update 10,496 | `target/race-performance/tinystories-three-way.dMPWN6/burn-exact/trial/snapshots/step-0000010496/model` · `51ea6059fa5dc2b9af8c92e24c3025da5722ab4cf0fefb9b13d13d58a4cf1ddf` | Matched I30 experimental export below |
| I30 experimental at update 10,496 | `target/race-performance/tinystories-three-way.dMPWN6/experimental-paper-ratio/trial/snapshots/step-0000010496/model` · `353111061a1807abb14349da8d33550ae1428e06da709e38cde6854e68b1f8d9` | Same artifact |
| I31 experimental AdamW at update 410 | `target/race-performance/race8096.rQ9hna/timed/trial/snapshots/step-0000000410/model` · `50e443457951a13c3742a84ecad76dd53a07d3d5cee875106da92b803ea6563b` | Same artifact |

Exact has no sketch planes or learned beta. Use the donor's matching layer
plane tensors and effective `softplus(theta)` when scoring the finite arms
on Exact-captured Q/K/V. The source decoder still advances through its own
attention. At 8,096, standard softmax is a reference over a RACE source
capture. [I30 evidence](../../evidence/RACEI30/THREE_WAY_RESULTS.yaml) ·
[I36 packed input](../../race_full_width_parity_report.md#frozen-input)

## Rows and positions

All rows start at stored offset 0. Token hashes cover `width + 1` exact
stored IDs as little-endian unsigned 32-bit integers. Model positions start
at zero. The extra ID is the true next-token label. The original manifest is
`target/race-performance/tinystories-data/manifest.json` with SHA-256
`ec743747b590a8a493ca7000409d7a085459b0b44f131f570abb2356fd419417`.
The packed manifest is `target/race-performance/race8096.rQ9hna/packed/manifest.json`
with SHA-256 `37e4cdc45192995f42570fc919ed72469996fd5a2ef57d8050efa4fa6b63cf77`.
Both use tokenizer SHA-256 `773799eedfe3bca48ad97c763dac99bf801a59c7d6d50868e81728697ef00d46`.

| Role | Source model(s) | Width | Split and row | Token SHA-256 |
| --- | --- | ---: | --- | --- |
| Fit cosine gain only | Each selected source | 1,118 | Packed train `0-train-packed8096-00002748` | `c195797665b8a4fb64e6d17aaf573c9f2217b0fbda8110b0636b70b4d61336df` |
| Held-out operator probe | Both I30 sources | 1,118 | Original validation `1-validation-00007068` | `5ab586614555b72577020cae6833d47ffe9fb88dcfaed573165714b1e3252508` |
| Long numerical fixture | Both I30 sources | 4,096 | Packed train `0-train-packed8096-00007626` | `c1305dad6bb56888a09b17b1cbd20a5c887248f5056682db3a85964fb344501c` |
| Long numerical fixture | I31 source | 8,096 | Packed train `0-train-packed8096-00007626` | `039483be181fc4b676fedd97e96c0733651b0325f6958b58d970a8f629eda866` |

Use the same query indices across comparable arms. The proposed selection is
0, 15, 16, 127, 255, 511, `width/2`, and `width-1` per layer. Fit a positive
cosine gain against the raw softmax distribution using only the disjoint
development row. Freeze the gain before scoring measurement rows. Record the
fit objective, bounds and gain in the receipt. The longer captures are
numerical training fixtures. The one validation row supports a scoped
operator comparison, with corpus-level quality left for matched training.

The [versioned probe spec](probe-spec.json) binds all eight captures and
the five core arms. Run the admission example from the repository root so
relative artifact paths resolve against this checkout.

```bash
cargo +stable run --release --locked --no-default-features \
  -p race-language-model --features race-quality-experiments \
  --example race-quality-experiment -- \
  --spec docs/race/experiments/RACEEXP01-frozen-operators/probe-spec.json inspect
```

Use `preflight` in place of `inspect` to verify the three stored model bundles
and model-level capture compatibility. Both modes emit JSON and leave data
rows and result output untouched. Preflight verifies the artifact and matching
semantics rather than the historical execution backend. The wall and RSS
limits in the probe spec govern future probe execution. The `probe` stage and
its runtime monitoring belong to RACEI40.
