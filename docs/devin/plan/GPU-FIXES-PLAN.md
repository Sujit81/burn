# GPU Fixes Plan — `dev/02_devin_gpu_fixes`

Base: `dev/01_race` @ `718dd7532` (fork `Sujit81/burn`, Burn 0.23.0-pre.2, cubecl `=0.12.0-pre.2`, cubek `0.4.0-pre.2`).
Companion tracker: [`GPU-FIXES-TRACKER.yaml`](./GPU-FIXES-TRACKER.yaml).

## 1. Scope and method

Adversarial review of the GPU-executed surfaces of this fork: the cubecl attention op family
(new in this fork), its autodiff/fusion/IR/router plumbing, the `backend_extension` Cube target,
the `race-language-model` CUDA example, and the loss path relevant to GPU training.

| Surface | Files reviewed | Notes |
| --- | --- | --- |
| Attention dispatch + tile glue | `crates/burn-cubecl/src/kernel/attention/{base,tile,backward,cache}.rs` (464 LoC) | fused fwd+bwd via cubek tile-DSL + autotune + KV cache |
| Backend ops + defaults | `crates/burn-backend/src/backend/ops/modules/{attention.rs,base.rs}` | decomposed fallback, LSE forward, default backward, GQA grouping |
| Autodiff integration | `crates/burn-autodiff/src/ops/module.rs` (attention ~2268-2367) | tracked → fused pair; mask/bias/cache → decomposed |
| Fusion + IR | `crates/burn-fusion/src/ops/module.rs` 1825-1994; `crates/burn-ir/src/operation.rs` 339-345, 2102-2200 | opaque IR nodes, serde defaults present |
| API boundary | `crates/burn-tensor/src/tensor/api/check.rs` 1698-1815; `crates/burn-tensor/src/tensor/module.rs` 1269-1351 | window/causal/cache validation present |
| NN module + loss | `crates/burn-nn/src/modules/attention/mha.rs`; `crates/burn-nn/src/loss/cross_entropy.rs` | adoption + memory findings below |
| Extension bridge | `crates/burn-backend-extension/src/{catalog,extension}.rs` | `Cube` target covers all cubecl runtimes |
| RACE CUDA example | `examples/race-language-model/src/race/{cubecl_cuda.rs,cubecl_cuda/forward.rs}` | verified vs RACEDEF060/061/075 |
| Trackers | `docs/race/{DEFECTS,IMPLEMENTATION_TRACKER,STATE}.yaml` | open GPU items folded in |

Explicitly **not** re-audited (flagged as assumptions, not cleared): cubek's internal validation
(`AttentionTuneInputs::new`, `AttentionBackwardTensors::new`, routine reset contracts — external
crate, sources not vendored), the remaining ~250 files of `burn-cubecl` kernels,
`burn-cubecl-fusion` internals, `burn-wgpu`/`burn-rocm`/`burn-router` internals beyond the
attention hooks, and anything requiring real GPU execution (this host has no accelerator).

## 2. Findings — fixes

### GPUFX-01 — Fused/chunked cross-entropy for vocab-scale training (perf gap, the K1 port)

- **Severity/Priority:** High (GPU memory+time) / P1
- **Category:** perf gap (missing fused path)
- **Files:**
  - `crates/burn-nn/src/loss/cross_entropy.rs` — `forward_default` (`log_softmax(logits, 1).gather(1, target_indices)`, ~line 171-180), `forward_smoothed` (~138-146), weight-decayed variants (~331, 471).
  - `crates/burn-tensor/src/tensor/loss/mod.rs` — reduction wrappers.
- **Analysis:** cross-entropy materializes `[n, vocab]` logits, then `[n, vocab]` log-probs,
  then gathers one element per row. On GPU that is ≥ 3 full-vocab tensors in flight plus
  softmax temporaries — the dominant activation memory of an LM step and a bandwidth-bound
  chain that `fusion` cannot collapse (it cannot fuse across the producer matmul; log_softmax
  itself fuses but still materializes `[n, v]`). This is the problem llm_free's `head_loss`
  kernel solves on CPU, and what Liger-style kernels solve on CUDA.
- **Impact:** for vocab 32k-150k the logits path alone is ~`n·v·4B×3` per micro-step
  (e.g. n=8192, v=128k → ~12.6 GB); a chunked/fused path removes it almost entirely.
- **Surgical fix (two stages, keep both):**
  1. `chunked_cross_entropy`: compute `logsumexp` online over vocab chunks
     (`max`/`sum` per chunk, combine) + a second pass gathering the target logit —
     pure Burn tensor ops, no new kernel, works on every backend and under autodiff
     (backprop still materializes grad wrt logits — chunked the same way via a custom
     `Backward` node that recomputes per chunk). Optional `chunk_size` knob, default on
     when `n·v` exceeds a threshold.
  2. Later: a `#[backend_extension(Cube, Fusion)]` op implementing single-pass fused CE
     over `CubeTensor` (the `Cube` target already exists — `catalog.rs:21`), one impl
     covering CUDA/ROCm/wgpu/burn-cpu.
- **Tests:**
  - Unit: chunk-boundary sizes (`v % chunk != 0`, `v < chunk`), label-smoothing and weight
    parity vs `forward_default`, ignore-index/`-inf` logits, `f16`/`bf16` input with f32
    accumulation.
  - Integration: numerical parity vs `nn::loss::CrossEntropy` on `burn-cpu` (the cubecl CPU
    runtime — exercises the same kernel path GPU backends use) and Flex; autodiff gradcheck
    vs the decomposed path on tiny shapes.
  - Regression: new fixtures pin the chunked result to the existing outputs bit-for-bit
    within dtype tolerance.
- **Risk:** reduction-order numerics differ from the one-pass softmax → assert tolerance
  `atol=1e-5` (f32) in tests, document in changelog.

### GPUFX-02 — `kept_arrivals` arrival-counter cache keyed by (device, stream) only (defect)

- **Severity/Priority:** Medium / P1 (silent cross-client corruption)
- **Category:** defect
- **File:** `crates/burn-cubecl/src/kernel/attention/cache.rs` (whole file, 48 LoC).
- **Analysis:** `ARRIVALS` is a global `Mutex<Vec<(CubeDevice, StreamId, CubeTensor)>>`.
  `kept_arrivals(client, device, count)` returns the stored buffer whenever the entry's
  `meta.shape()[0] >= count`. Three hazards:
  1. **Client collision:** the key ignores `client`. A second `ComputeClient` bound to the
     same `CubeDevice` on the same `StreamId` (distinct runtime instances, test re-init,
     remote re-attach) is handed a `CubeTensor` allocated on the *other* client → the launch
     reads a foreign handle → crash or silent garbage.
  2. **Reset contract brittleness:** reuse assumes "every launch leaves them at zero"
     (comment line 11-13). If a routine bails mid-launch, panics after partial enqueue, or a
     future cubek routine changes the protocol, stale nonzero counters silently corrupt the
     next decode — nothing re-validates the buffer is zeroed.
  3. **Retention:** entries are never evicted (only replaced when undersized) → unbounded
     device-buffer retention across runtimes/tests.
- **Surgical fix:** store the `Client` (or its `service_id`) in the key and require
  `counters.client` equality on hit; bound the map (small LRU or clear-on-mismatch); where
  cubek exposes a reset routine, prefer explicit zeroing on checkout — otherwise assert the
  documented contract in a debug check. ~30-40 LoC delta, no API change.
- **Tests:**
  - Unit: two distinct clients/streams on one device → distinct buffers; growth replaces and
    returns zeroed counters; entry reuse after a smaller→larger `count`.
  - Integration: two sequential cached decodes on one stream on `burn-cpu` — second decode's
    attention output equals a fresh counter buffer's output.
  - Regression: simulated non-zeroed buffer → detect/handle (once defensive path exists).

### GPUFX-03 — Panic-on-decline inside fused attention dispatch (robustness defect)

- **Severity/Priority:** Medium / P2
- **Category:** defect (fatal panic where fallback is the contract)
- **Files:**
  - `crates/burn-cubecl/src/kernel/attention/tile.rs` — `unwrap_or_else(panic)` at ~152-153,
    ~174-176, assert at ~124-127, ~136-139.
  - `crates/burn-cubecl/src/kernel/attention/backward.rs` — `unwrap_or_else(panic)` at ~75,
    ~120-122.
  - `crates/burn-cubecl/src/ops/module.rs` — call sites ~472-518.
  - `crates/burn-cubecl/src/kernel/attention/base.rs` — dispatch at ~46-66.
- **Analysis:** `forward_serves`/`backward_serves` *re-implement* cubek's admission rules
  (VERIFIED dtypes, `type_usage`, grouped heads, visibility, no bias/softcap/masked-cache).
  `AttentionTuneInputs::new`/`AttentionBackwardTensors::new` may enforce more (head-dim caps,
  layout requirements, mask restrictions — not inspectable offline). Any divergence, today or
  after a cubek bump, turns an admissible-by-`serves` input into a **panic inside dispatch**
  instead of the decomposed fallback the architecture already provides.
- **Impact:** a panic aborts the process mid-training; the fallback path exists and is used
  everywhere else — the panic is only an assertion style choice.
- **Surgical fix:** keep `serves()` as the cheap pre-filter, but make the dispatch fallible:
  return `Option`/`Result` from `attention_autotune`/`attention_with_logsumexp`/
  `attention_backward` (or probe `new()` once and carry the built `inputs` forward to avoid
  double work); on `Err`/`None` the call sites in `ops/module.rs` already have the `_default`
  and `attention_fallback*` paths to delegate to. Document the contract change in the fns'
  `# Panics` docs (which currently promise panics). Keep a `debug_assert`-equivalent signal so
  a predicate drift is still observable in tests.
- **Tests:**
  - Unit: table of (dtype, heads/grouping, seq_q vs seq_k, causal alignment, window, mask,
    bias, softcap, cache) cases asserting *no panic* — either fused or fallback, and fused
    ⇔ `serves` parity (a case `serves` admits must produce fused output; if it declines it
    must fall back, not panic).
  - Integration: fused-vs-fallback output parity on admissible shapes; backward parity vs
    `attention_backward_default` on `burn-cpu`/`Flex`.
  - Regression: lock in one declining-but-admitted case if a concrete divergence is found
    (or a cfg-gated forced-decline test hook).

### GPUFX-04 — `MultiHeadAttention` never reaches the fused attention op (adoption gap)

- **Severity/Priority:** Medium-High (perf) / P2
- **Category:** perf gap
- **File:** `crates/burn-nn/src/modules/attention/mha.rs` — `attend()` ~374-389,
  `attn_weights` ~412-450.
- **Analysis:** `attend` always computes `attn_scores = q·kᵀ/√d → mask_fill → softmax →
  weights → weights·v` and returns `(weights, context)`. The fused op
  (`module::attention`, `burn-tensor/src/tensor/module.rs:1269`) does not return weights,
  so MHA cannot route through it — **every user of the standard attention block gets the
  materialized path on GPU and CPU**, even though `burn-cubecl` + cubek + autodiff support a
  fused fwd/bwd and Flex has `attention_flash` (1864 LoC, `burn-flex/src/ops/attention.rs`).
- **Impact:** the most common attention call site in Burn misses flash-attention memory/time
  benefits entirely; downstream consumers (incl. llm_free) must call `module::attention`
  directly to benefit.
- **Surgical fix (API addition, no behavior change to `attend`):** add a context-only path,
  e.g. `attend_context(query, key, value, mask_pad, mask_attn) -> Tensor<4>` that builds the
  broadcast bool mask exactly as `attn_weights` does and calls `module::attention` with
  `is_causal`/options matching the module's semantics (dropout unsupported — documented; keep
  `attend` unchanged for weight consumers). Optional `MhaConfig::fused(bool)` default-on when
  no weights are requested.
- **Tests:**
  - Unit: `attend_context` == `attend().1` across mask_pad/mask_attn/causal combos, GQA
    `n_kv_heads`, custom scale, `quiet_softmax` parity policy (quiet softmax ≠ standard —
    gate fused to standard softmax or document the delta).
  - Integration: autodiff backward parity (context path grads vs decomposed) on Flex and
    `burn-cpu`; `burn-backend-tests/tests/autodiff/attention.rs` covers the op already —
    add an MHA-level equivalence test.
  - Regression: existing `mha.rs` tests unchanged must still pass (no behavior change).

### GPUFX-05 — Per-call device fill kernels for `lengths` (and U32 casts) (perf)

- **Severity/Priority:** Low-Medium / P3
- **Category:** perf
- **Files:** `tile.rs` ~157-163 (lengths fill) + ~147-149 (`cast(pages|lengths, U32)` per
  decode step); `backward.rs` ~58-64 (same fill on every tracked forward).
- **Analysis:** every non-cached forward launches a `[batch]` fill kernel whose contents are
  a compile-time constant (`seq_kv`), and each cached decode issues two `int_cast` launches +
  an arrivals lookup. Under `burn-fusion` these also puncture fusion segments. On a training
  step with L layers this is 2L+ extra launches and allocations.
- **Surgical fix:** cache the filled `lengths` buffer per (client, device, stream, batch,
  seq_kv) — the same pattern `kept_arrivals` already uses — or better, key on a small map of
  (batch, seq_kv) values; accept `U32` `lengths`/`pages` natively so the casts only run for
  non-U32 inputs.
- **Tests:** unit — cache hit returns identical buffer, distinct keys don't alias;
  integration — no functional change, covered by existing attention suites; a kernel-launch
  count assertion if instrumentation allows.

### GPUFX-06 — Silent permanent fallback when `autotune` feature is off (observability)

- **Severity/Priority:** Low / P3
- **Category:** defect-adjacent (silent degradation)
- **File:** `base.rs` 22-31 (`AttentionStrategy::default` → `Fallback` w/o `autotune`).
- **Analysis:** correct by contract, but a build without `autotune` never runs tile kernels
  with no signal — users see a 2-4× attention regression that looks like "GPU is slow".
- **Surgical fix:** one-line `log::warn_once`-style notice on first Fallback dispatch where
  `forward_serves` would have admitted (behind `feature = "std"`/available log), plus a doc
  line in `burn-cuda`/`burn-wgpu` feature tables.
- **Tests:** unit asserting `AttentionStrategy::default()` matches feature flags; log
  capture optional.

### GPUFX-07 — cubek admission/mask contract verification + predicate-parity regression suite

- **Severity/Priority:** Medium (latent) / P2
- **Category:** verification debt (unverifiable offline; feeds GPUFX-03)
- **Files:** `tile.rs` `routines_take`/`forward_serves`; `with_mask(expand(mask, scores))`
  ~183-188; `backward.rs` `backward_serves`.
- **Analysis:** two things could not be verified against source here:
  (a) everything `AttentionTuneInputs::new`/`AttentionBackwardTensors::new` validate vs what
  `serves()` checks — the divergence window that makes GPUFX-03 reachable;
  (b) whether the mask binding tolerates stride-0 broadcast views (the comment says it is
  "read at stride zero there, never copied" — cubek must accept a non-contiguous mask).
  Also unverified: `cast(pages|lengths, U32)` behavior on out-of-range values (truncation vs
  saturation) — irrelevant below u32-range but undocumented.
- **Action:** pin-read cubek `0.4.0-pre.2` sources (vendor or `cargo fetch` with network);
  enumerate its `Refusal` conditions into a predicate-parity test that asserts
  `serves() == new().is_ok()` over a shape/dtype/options matrix; confirm mask stride
  requirements and int-cast semantics; fold divergences into GPUFX-03's fix.
- **Tests:** the parity matrix becomes the regression suite.

### GPUFX-08 — RACE GPU verification debt (RACEDEF054/060/061/075)

- **Severity/Priority:** Medium / P2
- **Category:** verification debt
- **Files:** `examples/race-language-model/src/race/{cubecl_cuda.rs,cubecl_cuda/{forward,flex,tests}.rs}`; `docs/race/DEFECTS.yaml` entries 054, 060, 061, 075.
- **Analysis:** RACEDEF054 (Open, Medium) — no accelerator on this host blocks GPU generation
  qualification (also gates RACEH04). RACEDEF060/061/075 are "Fixed pending verification":
  the U32 backing-handle check (`cubecl_cuda.rs:318-320`), the raw-extension device-identity
  check (303-315), and the Flex staging admission (`cubecl_cuda/flex.rs`). Host-side compile
  and CPU checks passed; device-side execution never ran.
- **Action:** (a) host-verifiable subset — run the same kernels on `burn-cpu` (cubecl CPU
  runtime) to execute the tile/launch logic without a GPU; add a `cubecl-cpu` feature run of
  `cubecl_cuda/tests.rs` fixtures where the code isn't `CubeDevice::Cuda`-gated, or mirror
  the kernel for the CPU runtime; (b) true-device subset stays deferred — record explicitly
  as deferred items with the repro commands already in the defect entries.
- **Tests:** the existing `cubecl_cuda/tests.rs` (592 LoC) + RACEDEF regression commands.

### GPUFX-09 — GPU CI wiring for the fork's custom ops (infra)

- **Severity/Priority:** Low-Medium / P2
- **Category:** infra
- **File:** `.github/workflows/test-gpu.yml` (GCP self-hosted cuda/wgpu runners, lines ~85-192).
- **Analysis:** upstream GPU CI exists (`cargo xtask test --ci gcp-cuda-runner` etc.) and
  `burn-backend-tests` already ships `tests/{tensor/float/module,autodiff}/attention*.rs`
  covering the fused op — but the runners are self-hosted pools this fork may not have, and
  no job compiles `native-cubecl-cuda` example targets. A compile-only host CI step is
  possible without GPUs (RACEDEF067-070 already did this manually via scoped clippy).
- **Surgical fix:** add a host CI job: `cargo clippy --release --all-targets --no-deps` for
  `burn-cubecl`/`burn-cuda`/example with `native-cubecl-cuda`, plus a `burn-cpu` run of the
  attention test suites (GPU kernels on the CPU runtime); leave runner jobs optional/queued.
- **Tests:** CI itself is the test.

## 3. Items verified clean (no action)

- `AttentionShapes::new` + `TensorCheck::attention{,_cache}`: 4D/batch/head/GQA/dim/window=0/
  TopLeft-cache checks all present — `sliding_window=Some(0)` cannot reach `visibility()`'s
  `expect` (check.rs:1723 fires first).
- `attention_fallback` / `hidden_keys` / `Softmax`: NaN-safe (clamped max+sum), GQA grouping
  via `grouped_rows` consistent between forward and both backwards; `attention_scores` order
  (softcap→bool mask→causal→window→bias) matches documented order.
- `autodiff` gating: cache/mask/bias → decomposed (taped) path; fused pair only recorded when
  `has_attention_backward` — and cubecl self-gates again via `backward_serves` before using
  cubek, so a softcap/TopLeft+window tracked call still lands on consistent `_default` pair.
  Untracked arm correctly drops `None` mask/bias/cache (they are `None` by that point).
- Fusion/IR: attention ops are opaque IR nodes; `AttentionOptionsIr` has serde defaults for
  `causal_alignment`/`sliding_window`; remote/shard paths registered.
- `backend_extension`: `Cube` target exists — one impl covers CUDA/ROCm/wgpu/burn-cpu
  (catalog.rs:17-27); `Fusion` + router codegen present.
- Race example `causal_forward`: per-unit stream ownership, disjoint writes, inclusive-read
  carry, all-invalid `inserted` handling, U32 bound checks, and the RACEDEF060/061 hardening
  (backing-size + device-identity checks) all verified present and consistent.
- `CausalAlignment`/`AttentionModuleOptions` serde back-compat and `check.rs` boundary.

## 4. Downstream (llm_free) consumption — informational, not committed here

- `blm-ops` `#[backend_extension(Autodiff, Flex)]` ops port to `#[backend_extension(Cube,
  Fusion)]` — one impl per op covers all cubecl runtimes; Flex impls stay for CPU reference.
- `module::attention` (+`AttentionCache`) replaces llm_free's custom attention kernel on GPU —
  fused fwd/bwd, GQA, cache, sliding window, softcap already implemented here.
- llm_free DEFD-07 (`cuda:N` index dropped in `blm-cli/src/device.rs`) — burn's
  `Device::cuda(index)` honors index; the fix is llm-side (pass `index` into `CudaDevice`).
- Trajectory hash: GPU attention/loss kernels will not bit-match CPU Flex — llm_free's
  trajectory-hash needs a documented fork (same policy as `head_loss_amx`).
- llm_free CI GPU build job (cuda/wgpu features) remains a llm-side item.

## 5. Execution order and gates

1. **GPUFX-02, GPUFX-03** (correctness in dispatch) — together, small diffs, host-testable.
2. **GPUFX-07** (cubek contract verification) — unblocks 03's edge cases and confirms 04/05.
3. **GPUFX-01** chunked CE (biggest perf) — then GPUFX-04 (adoption), GPUFX-05 (launch diet).
4. **GPUFX-06, GPUFX-08, GPUFX-09** (observability + verification + CI).
5. Hardware-gated items stay open until a qualified CUDA/wgpu device exists (RACEDEF054).

Quality gates per fix: `cargo fmt` + scoped `clippy --all-targets --no-deps` clean; new code
≤ the lines it replaces where possible; each defect ships its regression test in the same
commit; `burn-backend-tests` attention + autodiff suites pass on `Flex` and `burn-cpu`;
`burn-book/src/changelog.md` entry for user-visible changes (repo policy).
