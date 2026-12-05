# RACE CPU optimization plan

The full TinyStories pair is on hold at the user's direction. Release-only,
bounded CPU diagnostics and numerical parity checks can proceed. The million-row
corpus, tokenizer, model geometry, seeds, optimizer and committed batch order
remain fixed. Use the runnable Rayon baseline and the pinned `llm_free` reference
as evidence. Keep reference code out of the implementation.
[Baseline and reference](performance_analysis_plan.md#cpu-implementation-reference)

After the in-flight I13 feature check, implement and verify I18, I19, I20,
I21, I26 and I29 before returning to other tuning work. At this step use
kernel-level release correctness checks for both relevant routes. Schedule
the Burn Exact versus PaperRatio timing comparison after kernel qualification.
The full scored pair remains held.

For later measurements, run one scoped candidate at a time against the latest verified control. On this
host use three Rayon workers, batch eight, pool 256 and prefetch two, with one
route active at a time. Record binary and data digests, accepted trace and target
counts, warm-up and measurement intervals, wall, CPU seconds per supervised
target, sampled RSS, and pressure events. Repeat or reverse the order when
variation makes the comparison inconclusive. Require numerical parity at the
affected layer and check the matched training trace before attributing a gain.
Keep a default change contingent on measured benefit and unchanged contracts.

## I13 Flex SIMD and benchmark controls

Build the same Flex training and evaluator with and without the example's
opt-in SIMD feature. Reuse the same bucketed pilot and full-corpus prefix.
Compare FP32 forward, gradients, warm-up and supervised metrics. Identify
which paths change at the vocabulary operation threshold. Record the exact
feature set and per-route timing, including an inconclusive or negative result.

Each release arm committed the same 128 groups and 242,057 targets. The optional
SIMD build took 17.19 s versus 23.45 s for Exact and 19.81 s versus 25.81 s for
composed RACE in one small feature comparison. Validation correct counts matched
and mean NLL differed by less than 0.000002. Keep the portable default. This
isolated result does not establish full-run throughput. [I13 evidence](evidence/RACEI13/SIMD_AB.yaml)

## I14 x86-v4 GEMM

Add x86-v4 to the verified SIMD control as a separate experiment on a host that
advertises the required features. Keep the portable package build available.
Verify release compilation and parity. Measure the GEMM feature's incremental
effect while retaining the same Rayon policy and workload.

## I15 Allocator

Compare the existing allocator with an optional alternative under the same
release build and approved dependency constraints. Compare faults, peak RSS,
CPU time and steady throughput. Include a sustained full-corpus-prefix check
before considering a configuration that retains more freed memory.

## I16 Release link-time optimization

Measure build time, artifact size and training throughput with isolated release
LTO settings. Preserve default workspace release behavior unless a measured
candidate warrants a dedicated profile. Verify lockfile and backend compatibility.

## I17 Worker scheduling and phase measurements

Record per-thread scheduling and phase timings without counting profiler
overhead as a throughput result. Compare scoped worker spin and yield behavior
with the current wait policy, using the same three workers and bounded queue.
Measure useful work per wall and CPU second to expose busy-wait cost.

## I18 Precomputed rotary positions

Replace repeat rotation setup in the example with precomputed sine and cosine
tables and direct adjacent-pair rotation where supported. Retain the same
absolute positions, rotary dimension, dtype, cache behavior and artifact
policy. Verify Q and K outputs and gradients at nonzero offsets and on padded
batches for both routes. Whole-update and inference timing belong to the later
measurement phase.

The opt-in `direct-rope` path passed 143 release tests. The portable control
passed 141. The direct kernel matched Burn's forward and masked adjoint checks,
and both release binaries produced identical numerical logits from the same
Exact or learned PaperRatio export at absolute starts 0, 37 and 4,090. Both
rejected the out-of-context probe. [Unit checks](evidence/RACEI18/RACEI18-U1-a9616689d54e.yaml) ·
[Saved-export checks](evidence/RACEI18/RACEI18-I1-2025947bc0cd.yaml)

## I19 Row-parallel RMSNorm

Prototype a shared FP32 RMSNorm path with one inverse RMS per row and fixed
gradient reduction order. Preserve epsilon, affine scale, precision and GELU.
Check forward output, input and scale gradients, common initial model behavior,
and deterministic results at one and three workers. Preserve a portable
fallback and defer performance timing to the later measurement phase.

Opt-in `native-rmsnorm` passed 146 release library tests. The portable build
passed 141, plain Flex passed both focused forward and fallback tests, and
12 decoder tests passed with RMSNorm and direct RoPE combined. Native versus
portable logits differed by at most 0.0000016 on saved exports. Each native
route returned identical numerical logits at one and three workers on a
130-token prompt. [I19 unit checks](evidence/RACEI19/RACEI19-U1-4ac822cc9fbb.yaml) ·
[Worker-count check](evidence/RACEI19/RACEI19-I2-1a1ef5b17607.yaml)

## I20 Chunked vocabulary projection and exact NLL

Bound intermediate vocabulary storage by chunking over supervised positions
with an exact full-vocabulary normalizer for each valid row. Preserve untied
weights, invalid-row sanitization, full-vocabulary derivatives, accumulation
and existing failure behavior. Measure peak RSS and time separately. Verify
loss and parameter gradients with dense, padded and extreme-input fixtures.

The implementation candidate tiles at most 256 original token rows. At V4096
this bounds each vocabulary-shaped temporary to 4 MiB, with separate hidden,
weight and gradient storage. Keep only the inputs and compact active-row and
target indices on the custom backward tape. Recompute a tile, apply the group's
actual upstream loss scale before the gradient products, and accumulate weight
gradients in tile order. Keep the same training error and AdamW boundaries and
test a 260-row input so the stock tile size actually reaches its tail.
For supported finite operands, process projected overflow in the tile.
Preserve a negative-infinity non-target as zero probability, and retain
nonfinite supervised loss rejection without allocating dense logits.

The opt-in kernel passed 146 release tests, including finite operands producing
a negative-infinity non-target with native `ln(2)` loss and matching dense
gradients. The portable build passed 141 tests and the combined kernel build
passed six focused checks. A same-route update on 512 targets matched the
portable result within 0.0000075 mean NLL for Exact and exactly for RACE.
[Unit checks](evidence/RACEI20/RACEI20-U1-7c43f3413e0d.yaml) ·
[One-update checks](evidence/RACEI20/RACEI20-I1-5fc23720862a.yaml)

## I21 Mask-aware Exact attention

Prototype a checked tiled path only where its mask and layout semantics match
the existing Exact route. Test causal visibility, internal and padded invalid
positions, absolute offsets, outputs and gradients. Preserve fallback for other
layouts and accelerator source behavior. Keep this test separate from composed
RACE because changing Exact alone changes its performance profile.

Start with query tiles of at most 64 rows attending to their causal key prefix.
Apply the existing key validity together with the causal boundary and keep the
decoder's query-row zeroing. Save or replay stable row statistics, and accumulate
key and value gradients in query-tile order. At B8, H4 and T4096, each FP32
score-shaped tile is at most 32 MiB. Avoid forming a full mask or retaining tiles
in the gradient tape. Test past two full tiles and a tail, including an empty
causal prefix and internal holes. Existing inference caches and composed RACE
keep their own attention paths.

Check a visible row whose scores overflow to negative infinity and whose
exponential partition is zero. Preserve the established gradient admission
behavior in the tiled arithmetic. Separately test genuinely blocked rows and
assert that the explicit U8 mask fixture uses U8 storage.

The opt-in tiled build passed 147 release library tests, the portable build
passed 141, and five focused checks passed with the prior kernels enabled.
The enabled feature preserved each route's own mean NLL and gradient tensor
count on one matched 512-target update. The coverage includes visible overflow
and blocked masks. RACE's independent attention implementation remains I29.
[Unit checks](evidence/RACEI21/RACEI21-U1-a7c90bb3602d.yaml) ·
[One-update checks](evidence/RACEI21/RACEI21-I1-605da549e5a3.yaml)

## I22 Compact prepared-window cache

Bind a compact token-and-offset cache to the verified manifest, tokenizer,
window policy and source digest. Reuse the exact ordered document IDs, windows
and targets, retaining the JSONL loader and compatibility with existing data.
Verify warm and cold starts, malformed cache rejection and restored order.

## I23 Restore-only initialization

Avoid drawing fresh weights or planes that a verified artifact immediately
replaces. Preserve device, shape, record identity and validation for complete,
partial and corrupt artifacts. Verify deterministic inference and continuation
and measure cold startup by route.

## I24 Asynchronous durable checkpoints

Prototype bounded snapshot publication only if synchronous timing warrants it.
Bind each snapshot to the committed update and a durable trace prefix before
visibility. Preserve earlier valid checkpoints on failure and enforce queue
backpressure. Verify process-interruption replay, cumulative progress, no
partial adoption and memory overhead.

## I25 Partial top-k inference selection

Select eligible top-k candidates before sorting. Preserve ordering of ties,
reserved tokens, temperature, top-p and RNG draws. Compare serialized output
IDs with the existing sampler and measure representative k values, including
empty and full candidate limits. Training remains unaffected.

## I26 Fused SwiGLU kernel

Implement and test a scoped, opt-in fused SwiGLU operator against decomposed
SwiGLU for FP32 output, both gradients, tail lengths and strided inputs. Check
one- and three-worker results and defer timing. Use Burn's `SwiGlu` activation
as the portable oracle for separate matching decoder fixtures. Preserve FP32
operation order for saturated values, signed zero and nonfinite inputs. Keep
GELU and the existing feed-forward geometry in the held TinyStories comparison.
[Portable SwiGLU](../../crates/burn-nn/src/activation/swiglu.rs)

The standalone `native-swiglu` feature passed 147 release library tests, with
141 passing in the portable build. All six focused tests also passed on plain
Flex and with SIMD and the previously verified kernels enabled. The one- and
three-worker fixture produced bitwise identical results and gradients. Separate
test projections on Exact and learned PaperRatio decoder outputs matched the
portable SwiGLU output and both projection weight gradients. Source checks
confirmed the existing GELU, PaperRatio and cache implementations were preserved.
[Unit checks](evidence/RACEI26/RACEI26-U1-35bdf0a31d4d.yaml) ·
[Integration checks](evidence/RACEI26/RACEI26-I1-6f7ed9300270.yaml)

## I29 Native PaperRatio kernel adaptation

Use the existing native Flex projected-context, masked causal scan and compact
A/U cache as read-only references for learned P3/L3 PaperRatio. Preserve their
source, current composed and native entry points, state and default dispatch.
Put the projected readout in a separate `paper-ratio-boundary-experiment`
feature. Enable `native-flex` explicitly when running the reference fixtures
so the experiment alone preserves the cache's existing automatic selection.
Use a standalone diagnostic with an explicit `supplied` or `experiment` kernel
selector and identical inputs for both modes. Default that diagnostic to
`supplied` and keep existing trainer and inference dispatch intact.
Run the fixed fixture from the repository root. Use `--kernel supplied` for
Burn's implementation and `--kernel experiment` for the separate readout.

```sh
cargo run --release --locked -p race-language-model --no-default-features \
  --features paper-ratio-boundary-experiment --example paper-ratio-boundary-check \
  -- --kernel experiment
```

The diagnostic reports context and Q/K/V/beta adjoints as JSON.
Verify the source scope before closing the card. Test Q/K/V and learned beta gradients,
positive denominators, near-zero normalization, validity holes, nonzero
absolute positions, and full forward, prefill, append and rollback parity at
one and three workers. Tiled softmax remains an Exact implementation.

First call the existing `forward_native_training` path from a separate
diagnostic. Record the readout and preserve current training and restart fields.
The experiment takes projected assignments and values as inputs. It saves
exclusive 16-token context boundaries during forward and uses its own adjoint.
Its FP32 boundary tape uses 12.75 MiB per layer at B8, H4, D16, 24 slots and T4096.
Account for its lifetime in the workspace admission check and keep inference
free of backward tape. Include lengths around the replay boundary, masked NaN
payloads, parked lanes, and a valid key that affects later queries even when its
own query has zero overlap. Check bitwise preservation of parked A/U carries
and unchanged cursor/state after a rejected append. [Native training](../../examples/race-language-model/src/model.rs#L318) ·
[Backward replay](../../examples/race-language-model/src/race/native_flex_backward.rs#L187) ·
[Compact cache paths](../../examples/race-language-model/src/cache.rs#L467)

The release diagnostic produced identical context in both modes. The largest
absolute gradient difference was `1.19e-7` across Q, K, V and beta. The default
selected `supplied`, and an invalid selector exited with status 2. The supplied
decoder update and cache lifecycle passed as independent controls. The experiment
passed mixed-offset, rollback, tiny-denominator and strided-adjoint tests, with
forward and gradient agreement at one and three workers. The boundary tape
size is a checked allocation bound. Timing and peak RSS measurements are deferred.
[Unit checks](evidence/RACEI29/RACEI29-U1-34e48bd98ea9.yaml) ·
[Selector and controls](evidence/RACEI29/RACEI29-I1-86dedad66b5a.yaml)

## I28 Retained optimization stack

Rerun the retained CPU controls and kernels as a combined bounded candidate.
Verify checked fallbacks, matched work, signed release provenance and the
complete report path. Confirm each kernel's scoped tests and hardware deferrals.
Wait for the user's release before any full scored training.

The five selected reference paths are direct RoPE, RMSNorm, FP32 vocabulary
head and NLL, tiled causal attention, and SwiGLU. Exercise exponential helpers
with the paths that use them. Q/K/V and MLP projections use ordinary GEMMs.
[Reference modules](https://github.com/Sujit81/llm_free/blob/6d185ef41e439d743dc1253e82521b6ff6a6b08e/crates/blm-kernels/src/lib.rs#L38-L46)

Shared kernels must exercise both Exact and learned PaperRatio training.
Test inference or cache paths on both routes when the changed kernel is used
there. Use separate matching SwiGLU fixtures while the scored decoder retains
GELU. The RACE attention-specific work is I29.

The current bounded prefetch, separate Q/K/V projection, single-microbatch
optimizer shortcut and last-row inference projection are already present.
Keep the existing document boundaries and AdamW trajectory. Evaluate any
different objective, cross-document sampler or unmasked attention as a separate
workload. The full scored pair remains deferred until the user releases it.
