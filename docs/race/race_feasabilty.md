# RACE attention feasibility in Burn

- [Operator semantics, model boundary, and measurements](#1-define-the-operator)
- [Implementation blueprint and module ownership](#7-implementation-blueprint-and-module-ownership)
- [Data, model forward, and training](#8-data-model-forward-and-training-work-packages)
- [Artifact layout, weight conversion, and resume](#9-artifact-conversion-and-resume-procedure)
- [End-to-end inference, batching, and serving](#10-end-to-end-inference-implementation)
- [Kernel engineering and capacity](#11-kernel-engineering-details-and-capacity-model)
- [Delivery sequence and command contracts](#12-delivery-sequence-evidence-and-gono-go-points)

See the [high-level task roadmap](tasks.md) for delivery sequencing. Track work in [IMPLEMENTATION_TRACKER.yaml](IMPLEMENTATION_TRACKER.yaml), file issues in [DEFECTS.yaml](DEFECTS.yaml), and record changes to the plan in [DECISIONS.yaml](DECISIONS.yaml). [STATE.yaml](STATE.yaml) holds the current phase and status trail. Use [WORKFLOW.yaml](WORKFLOW.yaml) for execution policy and [WORK_LOG.yaml](WORK_LOG.yaml) for briefs and stage evidence. Run `python3 -B docs/race/workflow.py check` before committing updates to these records.

## Decision

Implement RACE as an opt-in causal self-attention strategy in a small decoder-only Burn model on `dev/01_race`. Use the paper's causal equation as the first model target and keep the authors' repository equation as a reference mode for reproduction. Start with FP32 on Flex, validate training through Burn autodiff, then implement summary-cache generation and optimize the bottlenecks measured on the target backend. A new public Burn primitive is a follow-up decision after the model, gradients, and kernels have demonstrated value.

This plan is based on Burn `656169cb1` (source snapshot `cc3a1d405`), arXiv `2510.04008v5`, and the RACE repository at `87219986b515ad77a865709186c8888f9a7a17b3`. It covers causal training, checkpointing, generation, backend performance, and the work involved in extending supported model features. [Working notes](temp_understanding.md) · [Paper](https://arxiv.org/html/2510.04008v5) · [Authors' code](https://github.com/sahiljoshi515/RACE_Attention/tree/87219986b515ad77a865709186c8888f9a7a17b3)

| Deliverable | Feasibility | Main dependency |
|---|---|---|
| Correct causal forward and end-to-end autodiff | High | Freeze the equations, give both modes independent fixtures, and keep initial sequences short. |
| Trainable decoder-only LM | High | Own the projection/context boundary and persist the attention configuration and planes. |
| Incremental generation on one device | High for causal MHA | Implement per-layer summary state, absolute positions and parity against full-prefix logits. |
| Faster or larger-context training | Conditional | A streaming forward and backward must reduce live tensors and beat optimized exact attention on the intended workload. |
| Competitive model quality | Empirical | Evaluate against a matched exact model. The authors' nanochat report shows lower CORE for its RACE model. |
| Broad serving or framework support | Substantial follow-up | Mixed requests, GQA, masks, precision, kernel and decorator coverage, and compatibility tests. |

## 1. Define the operator

Use `B` batch items, `H` ordinary attention heads, `T` token positions, head width `D`, `L` hash tables, `P` hyperplanes per table, `R = 2^P` buckets per table, and `S = L R`. Start with equal head counts and head widths for Q, K and V. For each layer, sample a fixed Gaussian plane tensor of shape `[L,P,D]`, shared across batch items and heads by design. Different tables and layers receive independent draws. Q and K use the same planes. Define the `[P,R]` corner matrix using the lexicographic order of `{-1,+1}^P`, with the last coordinate changing fastest, which matches the pinned reference.

For one projected query or key vector $x$, the table distribution is

$$
p_{\ell,r}(x) =
\operatorname{softmax}_{r}\left(\beta\,\tanh(W_\ell x)^\top c_r\right).
$$

Softmax runs separately within each table. The powered angular target is $(1-\arccos(\langle \hat q,\hat k\rangle)/\pi)^P$ for unit-normalized Q/K. The soft bucket overlap approximates it, so compare three quantities independently: sketch output, exact powered-angular output, and scaled dot-product softmax output. The paper's guarantee is for the non-causal angular target under its assumptions, including normalization and conditioning. Causal accuracy and the gap to softmax require empirical evaluation. [Paper, Sections 3 and 6](https://arxiv.org/html/2510.04008v5)

For each batch item and head, flatten table and bucket into $s=(\ell,r)$, and write $m_t$ for key validity, $k_{t,s}$ for the key assignment, $q_{t,s}$ for the query assignment, and $v_t$ for the value.

$$
A_{t,s} = A_{t-1,s} + m_t k_{t,s},
\qquad
U_{t,s} = U_{t-1,s} + m_t k_{t,s}v_t.
$$

Read the state after adding the current token.

| Mode | Readout for a valid query | Initial configuration |
|---|---|---|
| `PaperRatio` | `n_t = sum_s(q[t,s] × U[t,s])`, `d_t = sum_s(q[t,s] × A[t,s])`, `y_t = n_t / d_t`. A common table average cancels. | Primary model path. Start with `P=3`, `L=3`, fixed `beta=1` for the first fixture and smoke run. Add one learned positive beta per layer via softplus of a scalar with effective initial value 1 for research runs. Start with post-position unit-L2 Q/K using a safe norm at zero. These are explicit Burn prototype choices. |
| `RepoBucketMean` | `y_t = sum_s(q[t,s] × U[t,s] / (A[t,s] + eps))`. The table outputs sum. | Reference for the pinned causal implementation. Use `eps=1e-6`, fixed post-tanh `1/sqrt(D)`, `M=1`, and supplied Q/K/V and planes for operator parity. For a nanochat reproduction fixture, include its RoPE, RMS-normalized Q/K and extra 1.2 scaling upstream of the operator. |

An unequal bucket-mass fixture must distinguish the modes. With one table, query masses `[0.5,0.5]`, key masses `[10,1]` and bucket means `[0,10]`, PaperRatio produces approximately `0.90909` and RepoBucketMean produces approximately `5`. A multi-table constant-value fixture catches an accidental table average in RepoBucketMean. The app should record equation, normalization, scale, and denominator policy together. It should reject incoherent combinations when loading a checkpoint.

PaperRatio uses the direct positive denominator for finite supported inputs. Represent a zero-mass row with a safe denominator selected before division, then select zero context and zero adjoints for that row. Canonicalize masked Q/K/V with boolean selection before operations that can propagate NaN, including the value outer product. An invalid key contributes zero mass and value, and an invalid query has zero context before output projection. A nonempty valid prefix that underflows to zero is a numerical failure to track in stress tests. Retain FP32 accumulation and fixed test fixtures before exploring sharper assignments or reduced precision. [Paper Algorithm 2](https://arxiv.org/html/2510.04008v5#S6.SS4) · [Repository causal oracle](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_common.py)

### Tensor reference on Flex

Use `Tensor<4>` Q/K/V `[B,H,T,D]` and optional `Tensor<2,Bool>` validity `[B,T]`. Burn's existing padding mask uses true for padding, so adapt it once at the batch-to-model boundary. Return `[B,H,T,D]` context. Reserve `T=0` for an explicit empty prefill no-op, and reject malformed shapes, nonmatching devices, invalid head widths, unsupported dtypes and sketch configurations with overflowing dimensions before allocating. Start kernel support with one CPU device per model.

The reference boundary checks runtime rank, dimensions, element type, and Burn device identity from metadata. Its checked byte estimate covers logical forward buffers for corners, planes, projections, logits, assignments, prefixes, and readout. Backend temporaries, allocator overhead, and gradient storage require separate memory measurements. The example's `flex` feature enables Rayon so eligible kernels can use the workflow's CPU worker count. Cross-device rejection coverage is tracked in [RACEDEF002](DEFECTS.yaml). [Reference boundary](../../examples/race-language-model/src/race.rs) · [Flex device implementation](../../crates/burn-flex/src/backend.rs)

The standalone assignment call admits Q/K directly and charges for hashing buffers, including the stable PaperRatio normalization and projection transforms. The full reference adds its readout buffers to the same estimate. Both calls use the same rank, shape, dtype and device checks. [Assignment implementation](../../examples/race-language-model/src/race/assignment.rs) · [RACEDEC007](DECISIONS.yaml)

1. Flatten the planes as `[D,L*P]` for projection. Reshape the projected Q/K to `[B,H,T,L,P]`. Apply tanh, scale, and multiply by the corner matrix. Apply softmax over the last axis and reshape to `[B,H,T,S]` with the table axis outermost in `S`.
2. Scan masked key probabilities along `T` to obtain `[B,H,T,S]` mass. Multiply key probabilities `[B,H,T,S,1]` by values `[B,H,T,1,D]` and scan along `T` to obtain `[B,H,T,S,D]` weighted values.
3. Apply the selected readout with reductions along `S`, then join heads and apply the model's output projection. Causality is intrinsic to the scan. The reference can expose only the final A/U statistics for parity tests and prefill.
4. Use normal Burn autodiff through projections, normalization, tanh, softmax, cumsum, and readout. Burn already implements the reverse scan for `cumsum`. Keep this implementation readable and use a configurable, dimension-checked reference allocation limit. At `B=1,H=8,T=8192,D=64,L=3,P=3`, one FP32 `[B,H,T,S,D]` tensor alone uses 384 MiB before gradients or any other activations. [Tensor cumsum](../../crates/burn-tensor/src/tensor/api/numeric.rs) · [Autodiff cumsum](../../crates/burn-autodiff/src/ops/tensor.rs)

Flex distributes large FP32 `cumsum` tensors over independent outer blocks with Rayon. The composed RACE prefix sums use those blocks for independent batch and head streams. Small inputs and each individual stream keep the serial addition order. [Composed FP32 prefix scan](#composed-fp32-prefix-scan) · [RACEDEF006](DEFECTS.yaml)

The PaperRatio forward applies visibility before scan and readout, returns zero context for invalid or zero-overlap rows, and materializes compact final mass `[B,H,S]` and weighted values `[B,H,S,D]`. Flex uses an I64 selection index for those copies. The returned summaries use storage proportional to the summary shapes. Backward may retain prefix intermediates for the training graph. [PaperRatio forward](../../examples/race-language-model/src/race/readout.rs) · [RACEDEC008](DECISIONS.yaml)

The RepoBucketMean forward shares admission, prefix updates and summary extraction. Its byte estimate accounts for normalized bucket means and their query-weighted values. The PaperRatio estimate accounts for its scalar denominator and division. [Causal reference](../../examples/race-language-model/src/race/readout.rs) · [RACEDEC009](DECISIONS.yaml)

The composed reference exposes a learned PaperRatio forward with one FP32 theta per layer and computes the effective beta on the Burn graph. Flex autodiff tests compare Q/K/V for both fixed modes and for learned PaperRatio using the pinned finite-difference tolerance. They also check the theta derivative and the gradients of valid and padded tokens. [Gradient tests](../../examples/race-language-model/src/race/gradients.rs) · [Scalar gradient verifier](../../race/scripts/race-b05-end-to-end-oracle.py)

A later optimization can compute the exact same soft assignments by factorizing the corner softmax. For `z_p = beta × tanh((W x)_p)`, the partition function is `product_p(exp(z_p) + exp(-z_p))`. The probability of corner `c` is `product_p(sigmoid(2 × c_p × z_p))`. Generate the buckets by successively doubling each table distribution, use stable computation, and test value and gradient parity against the explicit softmax. This eliminates the dense corner matmul but still emits `2^P` probabilities and keeps the same numerical contract within measured tolerance.

## 2. Integrate one decoder-only language model

The current [text-generation model](../../examples/text-generation/src/model.rs) adds token and learned positional embeddings, builds a dense causal mask, and calls a `TransformerEncoder`. Its `InferenceStep` uses targets and reports teacher-forced metrics. The stock `MultiHeadAttention` owns Q/K/V/O, its context calculation is private, and its output includes dense attention weights. Burn's `TransformerDecoder` implements encoder-decoder cross-attention as well. For the RACE experiment, build an app-owned decoder-only block with a shared exact/RACE context seam. [MHA](../../crates/burn-nn/src/modules/attention/mha.rs) · [Encoder](../../crates/burn-nn/src/modules/transformer/encoder.rs) · [Decoder](../../crates/burn-nn/src/modules/transformer/decoder.rs)

```mermaid
flowchart LR
    X["Token IDs and positions"] --> EMB["Token embeddings"]
    EMB --> PROJ["Pre-norm, Q/K/V, head split and RoPE"]
    PROJ --> ATTN{"Attention strategy"}
    ATTN --> EXACT["Burn exact causal attention"]
    ATTN --> RACE["RACE hash, scan and readout"]
    EXACT --> OUT["Join heads, output projection and residual"]
    RACE --> OUT
    OUT --> FFN["Pre-norm, feed-forward and residual"]
    FFN --> HEAD["Final norm and vocabulary logits"]
    HEAD --> LOSS["Shifted cross-entropy and optimizer"]
    HEAD --> SAMPLE["Last valid logits and sampler"]
```

### Proposed files and existing code to reuse

All paths are repository-relative. New paths below describe the proposed implementation, so the project can land it in small reviewable changes.

| Proposed path | Responsibility and existing entry point |
|---|---|
| `examples/race-language-model/Cargo.toml` | Add a publish-disabled workspace example, using existing `burn` features `std`, `train` and a local `flex` feature mapping to `burn/flex`. The workspace already includes `examples/*`. Later add independent CPU CubeCL/CUDA and `extension` features where exercised. Keep dependency resolution on this branch's existing release pins. |
| `examples/race-language-model/src/config.rs` | Derive Burn `Config` for model, training and attention choices. Validate width/head divisibility, RoPE dimensions and context, feature combinations, mode parameters, and checked sketch size. Save a versioned run config with the checkpoint. |
| `examples/race-language-model/src/attention.rs` and `src/race.rs` within the example | Own one set of linear Q/K/V/O projections and one head layout. Select `Exact` or `Race` at construction. Exact uses the existing rank-4 `burn::tensor::module::attention` with the causal option and optional key-padding mask. RACE owns planes and implements the projected Q/K/V context and prefill math. Both branches return a context tensor. |
| `examples/race-language-model/src/model.rs` | Stack pre-norm decoder-only blocks using Burn embeddings, rotary encoding, LayerNorm or RMSNorm (pick one for both strategies), a feed-forward path, residuals and vocabulary projection. Reuse `RotaryEncoding::apply` with its start position for decode. Keep position transforms and any model-wide normalization identical across matched baselines before applying RACE-specific Q/K normalization at the context boundary. |
| `examples/race-language-model/src/data.rs` | Assemble shifted targets and right-padding validity using the conventions in `examples/text-generation/src/data/batcher.rs`. First use a deterministic local token dataset for tests and smoke training. Add tokenizer and corpus selection for research runs, and record tokenizer identity, data split and pad/EOS IDs. |
| `examples/race-language-model/src/training.rs` | Reuse `TrainStep`, `InferenceStep` for teacher-forced validation, `SupervisedTraining`, `Learner`, a shared optimizer/scheduler, gradient clipping/accumulation as configured, checkpointing, and loss/perplexity/throughput metrics. The train device is `Device::flex().autodiff()` initially. |
| `examples/race-language-model/src/inference.rs` | Own inference-only `RaceCache`, model prefill/append/decode and the application sampler. Allow deterministic greedy decode first and keep the sampler independent of the attention engine. |
| `examples/race-language-model/tests/` and `benches/` | Keep small numerical fixtures, checkpoint/optimizer and cache regressions, and operator versus model benchmarks with documented execution routes. Use the existing attention bench and test patterns. |
| `examples/race-language-model/src/extension/` | Add experimental native prefix forward/backward and cache kernels after profiling. Move the extension to a reusable crate only once other model consumers share it. |

The exact arm can use the same gated key mask in padded training. Its implementation route depends on options and backend. In particular, the current exact autodiff code takes the decomposed path when a mask or additive bias is supplied or the underlying backend lacks native backward. Benchmark both the actual padded workload and unpadded inputs that can select native paths. Keep attention-weight dropout at zero for the comparison. Block-level dropout, if used by the experiment, uses the same policy in both models. [Exact tensor attention](../../crates/burn-tensor/src/tensor/module.rs) · [Exact autodiff admission](../../crates/burn-autodiff/src/ops/module.rs) · [Rotary encoding](../../crates/burn-nn/src/modules/rope_encoding.rs)

### Checkpoints and reproducibility

- Persist a model/run schema version, operator mode, `P,L`, plane layout and sharing policy, Q/K normalization, beta configuration, numeric policy, model topology and position configuration, and tokenizer/vocabulary identity. Store actual plane values at full precision, so research parity is independent of Rust or PyTorch RNG internals. Include an independent experiment seed for parameter initialization and data order.
- Use a frozen `Param<Tensor<3>>` for planes if the round-trip, optimizer and device lifecycle tests pass. In this snapshot a bare tensor held as a constant module is nonpersistent. Deterministic corners can regenerate from `P`. Use a trainable scalar `Param<Tensor<1>>` only when the mode enables learned beta. Check that validation and a resumed optimizer keep planes frozen and preserve their values. [Constant module behavior](../../crates/burn-core/src/module/param/constant.rs) · [Parameter implementation](../../crates/burn-core/src/module/param/base.rs)
- Save config and full-precision model state together with the optimizer, schedule and run position for training resume. Include enough deterministic loader/RNG state to replay a defined resume boundary, or explicitly validate replay at epoch boundaries first. Load on a clean instance, check missing/incompatible state up front, compare the first replayed loss/update, and check held-out logits on the same backend.
- Exact-attention weights may initialize a RACE model where Q/K/V/O tensors, position logic, and block dimensions match. Document name, shape, layout and bias mapping, initialize planes/beta explicitly, and start a new adaptation run with fresh optimizer state by default. Model behavior changes with the context function. The authors' checkpoint also depends on its model topology, tokenizer, norms, value gates and preprocessing. Loading it faithfully is a separate RepoBucketMean reproduction project. Preserve the authors' MIT notice and update Burn notices if upstream code is copied. [Author license](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/LICENSE)

## 3. Incremental inference

Use one summary per layer and active sequence, independent of Burn's token K/V formats. High-level `MhaCache` stores projected token Q/K/V and outputs. Low-level `AttentionCache` conveys lengths and optional pages for token-addressed K/V tensors. A RACE summary holds mass `[B,H,S]`, weighted values `[B,H,S,D]`, and position and sequence identity metadata. Keep the cache owned by the decoded request and associate it with the exact model/plane configuration and device that created it. [MHA cache](../../crates/burn-nn/src/modules/attention/mha.rs) · [Low-level cache](../../crates/burn-tensor/src/tensor/module.rs)

| Interface | Behavior |
|---|---|
| `prefill(prompt)` | Start from zero state, process the prompt causally, return the last valid vocabulary logits and each layer's final A/U. Gather the final valid hidden state before projecting logits in the inference path. Define zero-length behavior explicitly. |
| `append(chunk, &mut state)` | Apply each layer's update/readout starting from the existing summary. Use position offsets from the valid count and process each token only once. Later support variable chunk lengths across requests. |
| `decode_one(token, &mut state)` | The token's Q/K use the current position. Append its K/V before reading its own query. Return next-token logits and advance the position after success. The sampler consumes the logits, selects the next token, and tests EOS or the token budget. |
| `reset` and `fork` | Reset summaries and position together. If adding beam/speculative branching, ensure logical copies or copy-on-write isolate siblings. Start with one request and ephemeral cache. Validate capacities, model identity, device and position before a mutation so an invalid call leaves usable state. |

In the demo, compare full-sequence logits with `prefill` plus one-token decode and differently chunked appends, including the first generated position. Test reset, replay, refusal at the RoPE context bound, and equivalence of continuous and chunked positions. Bounded attention state does not itself extend RoPE frequencies or the model's trained context.

For FP32 and ordinary MHA, state is `4 B H L R (D+1)` bytes per layer before metadata. At `B=1,H=8,L=3,P=3,D=64`, this is 49,920 bytes (about 49 KiB) per layer. Raw exact BF16 K/V with eight heads costs `2 × 2 × B × H × D` bytes per retained token (2,048 bytes here), so the simple memory crossover is about 25 retained tokens. Fewer exact KV heads, quantization, page slack, and runtime workspace change that comparison. Whole-model decode still pays for projections, feed-forward layers and vocabulary logits.

Serving comes after single-request parity. Introduce per-request slot ownership, batch gather/scatter, chunked prefill scheduling, mixed-length offsets, cancellation and slot reuse. Later add copy-on-write branching and prefix-cache sharing with a model/configuration and position key. Ensure failed appends and cancelled requests leave state reusable and keep one request's summaries isolated from other requests. Measure throughput and tail latency under the intended concurrency. The pinned nanochat model is useful for full-prefix reference behavior. It rejects incremental K/V and samples by rerunning the growing prefix. [Nanochat model](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/chat/nanochat/gpt.py)

## 4. Optimize training and backend execution

### Streaming operator and backward

Make the first custom training operator accept key/query assignments and values, with validity metadata and separate mode metadata. Keep hashing and beta on the ordinary Burn graph so gradients from this operator flow back through tanh, softmax, Q/K and learned beta. Expose inference summary updates separately from autograd-managed output buffers. On Flex, parallelize over independent batch/head streams, keeping tokens sequential within a stream and values contiguous for vectorization. Materialize strided inputs once when measurements justify it, or handle their strides explicitly. Keep dtype/device checks at the wrapper and use safe output metadata in the backend.

For each token, run the readout adjoint before reversing the prefix update. With upstream vector $g_t$, output $y_t=n_t/d_t$, and bucket index $s$, the PaperRatio local gradients for valid rows are

$$
\begin{aligned}
\partial q_{t,s} &= \langle g_t,U_{t,s}-A_{t,s}y_t\rangle/d_t,\\
\partial A_{t,s} &= -q_{t,s}\langle g_t,y_t\rangle/d_t,\\
\partial U_{t,s} &= q_{t,s}g_t/d_t .
\end{aligned}
$$

For RepoBucketMean, let $e_{t,s}=A_{t,s}+\epsilon$. The local gradients are

$$
\begin{aligned}
\partial q_{t,s} &= \langle g_t,U_{t,s}\rangle/e_{t,s},\\
\partial A_{t,s} &= -q_{t,s}\langle g_t,U_{t,s}\rangle/e_{t,s}^2,\\
\partial U_{t,s} &= q_{t,s}g_t/e_{t,s}.
\end{aligned}
$$

Reverse scan the local A/U adjoints inclusively to get suffix adjoints `GA[t,s]` and `GU[t,s]`. Then `dK[t,s] = m[t] × (GA[t,s] + dot(GU[t,s], V[t]))` and `dV[t] = m[t] × sum_s(K[t,s] × GU[t,s])`. Apply the same validity and zero-output rule as the forward implementation. If the denominator policy changes, derive its backward and add independent fixtures with edge cases for that policy.

The [RACEA04 fixture](fixtures/gradient_visibility_v1.yaml) records masking and zero-overlap cases, the assignment/value central-difference policy, and FP32 tolerances for later Q/K/beta gradient checks.

An initial memory-controlled schedule is to save the state at chunk starts, recompute forward within each chunk, then process that chunk in reverse with the suffix from the following chunk. Rebuild local prefixes from a saved offset so the reverse step avoids repeatedly subtracting nearly equal values. Store Q/K probabilities `O(BHTS)`, Q/K/V inputs and ordinary activations as needed, boundary summaries `O(BH ceil(T/C) S(D+1))` for chunk size `C`, and scratch for only the chunks being processed concurrently. A straightforward chunk replay uses up to `O(C S(D+1))` prefix scratch per worker. Track gradient and output buffers as well. Recomputation time, scratch and boundary memory determine the chunk-size tradeoff.

### Burn extension and CubeCL

1. Use a feature-gated `#[backend_extension(Autodiff, Flex)]` route modeled on the backend-extension guide. Wrap with `into_dispatch` and `Tensor::from_dispatch` and validate shapes, dtype, device and autodiff context before entering the extension. Register custom backward only for tracked tensors and report support per execution route. The wrapper can choose a bounded reference on explicitly supported inputs. Fail unsupported routes before dispatch and report when a reference route is selected.
2. For CubeCL, use the current custom-kernel example for device dispatch and autotune integration. Implement chunk totals, scan over chunk offsets, local prefix replay and token readout. Backward reconstructs local prefixes and scans chunk adjoint totals in reverse before producing query/key/value gradients. PaperRatio must reduce numerator and denominator across all tables and buckets before dividing. Use staged reductions or a tile owner per query so division sees the completed cross-bucket reduction. Benchmark alternative tilings and workspaces. The authors' CUDA forward atomic-adds bucket means, which is a schedule reference for its mode. [CubeCL example](../../examples/custom-cubecl-kernel/src/lib.rs) · [CUDA forward](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/kernels/gpu/forward_kernel.cu) · [CUDA backward](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/kernels/gpu/backward_kernels.cu)
3. Start with unfused execution. Add explicit fusion metadata for output shapes/dtypes and test the fused decorator path when a supported kernel exists. Use functional inputs/outputs for lazily scheduled cache work, or keep updates on the eager path until dependencies and aliasing are validated. Router, remote, capture and sharding each need explicit coverage or an intentional bounded decomposition. A remote extension also needs server registration. Supply the derivative and any fallback in the implementation. [Extension guide](../../burn-book/src/advanced/backend-extension/README.md)
4. If multiple projects need a core operation, design a separate named RACE API with checks in `burn-tensor`, bridge/dispatch changes in `burn-dispatch`, required backend contracts in `burn-backend`, and implementations in Flex and CubeCL. Cover `burn-autodiff`, `burn-ir`, `burn-fusion`, and applicable capture/router/remote/shard lowering. Add shared numerical tests in `burn-backend-tests`, feature/no-std checks and a changelog entry. Use the existing exact operations as integration examples. [Adding a Burn operation](../../contributor-book/src/guides/adding-a-new-operation-to-burn.md)

FP32 comes first on Flex. CubeCL CPU (`Device::cpu()`) and CUDA are separate measurement targets. This branch pins CubeCL `=0.12.0-pre.2` and CubeK `=0.4.0-pre.2` in `Cargo.toml` and `Cargo.lock`. Keep the release pins unless kernel work independently requires a documented upgrade. Keep reduced-precision input/storage, f32 accumulation, ROCm and WGPU admission as separately tested combinations. [Workspace manifest](../../Cargo.toml) · [Feature selection](../../crates/burn/Cargo.toml) · [Device routes](../../crates/burn-tensor/src/device.rs)

## 5. Feature boundaries and expansion

| Feature | First deliverable | Expansion work |
|---|---|---|
| Causal MHA, query/key/value aligned | Full-prefix training and single-request generation with inclusive update | Add chunked and mixed-length batching, with parity across state updates. |
| Right padding | Validity gate for key insertions, zero invalid query context and ignore pad targets in loss | Add packed sequence resets to both prefix and backward suffix scans. Test two independently evaluated sequences against a packed batch. |
| GQA/MQA | Config admits equal head counts | Share summaries only when all queries in a KV group use compatible fixed planes and key assignments. Validate head mapping, state memory and summation of grouped gradients. |
| Sliding window | Full-prefix only | Maintain a ring of recent assignments/values or recompute expired contributions, subtract them on eviction and monitor numeric drift. Define corresponding training/gradient visibility. |
| Arbitrary mask, cross-attention, additive bias/ALiBi | Causal self-attention contract with explicit rejection of unsupported options | Non-causal fixed memory may use a static key summary. Arbitrary query-dependent visibility or bias can require new summaries or an exact route chosen by the model config. |
| Attention-weight dropout or weights output | No pairwise probability surface | Define any new regularizer explicitly. Return bounded diagnostics such as entropy or bucket mass. Keep dense pairwise inspection in tiny debug fixtures. |
| Context length, quantization and AMP | Configured position range and FP32 inputs/accumulation | Measure rotary scaling and long-context quality, keep stable accumulators, and compare lower-precision gradients and logits with FP32. |
| Serving and advanced runtime | One device and one request cache | Add device kernels and lifecycle support for batching, branch/beam state, and each serving backend. |

### Current scope and expansion checks

The verified scope is causal, full-prefix, equal-head FP32 model execution on Flex. It includes composed and native cache readouts, independent-request batching and native Exact-to-RACE transfer. The CubeCL CPU route verifies the projected training context. RACEH04 is deferred during CPU-only work and retains its GPU qualification criteria. [Supported configurations](evidence/RACEH03/CAPABILITIES.yaml) · [GPU qualification](evidence/RACEH04/HARDWARE.yaml)

GQA and MQA require an explicit head map and a shared plane and key-assignment domain before a KV group can share summaries. Packed training requires forward and backward resets at sequence boundaries. Sliding windows require explicit eviction, retained state and drift checks. Reduced precision requires a dtype contract and comparison to FP32. External import requires a selected source topology and tokenizer, complete tensor mapping and source-model layer parity. [Expansion checks and disposition](evidence/RACEI03/EXPANSION.yaml)

Keep the present inclusive-prefix semantics for the handoff. Use a frozen retrieval workload with a successful Exact control before ranking sketches for long-context quality. Select execution from measured shape and phase behavior. The current sample favored native Flex for long prefill and composed Flex for one-token appends among the RACE routes. [Quality benchmark](evidence/RACEI01/FLEX_QUALITY.yaml) · [Cache benchmark](evidence/RACEI02/FLEX_CACHE.yaml)

## 6. Acceptance tests, benchmarks and rollout

| Stage | Work and exit condition |
|---|---|
| 1. Freeze numerical contract | Generate small fixtures using an independent scalar/f64 implementation of Algorithm 2 and a pinned PyTorch reference run for RepoBucketMean. Store arrays for projected Q/K/V, planes, assignments, outputs, final summaries and gradients. Confirm unequal-mass, multi-table, one-token, all-pad and padding-invariance cases. Start with nominal FP32 reference tolerances of `atol=1e-5, rtol=1e-4` for outputs and `atol=1e-4, rtol=1e-3` for gradients on moderate-valued fixtures. Set separate near-zero/long-context stress criteria using f64 error bounds and measured behavior. |
| 2. Train a tiny model | Use a deterministic synthetic next-token task with a small vocab, sequence length around 32 to 64 and two decoder blocks. Run forward/backward and multiple optimizer steps on Flex. Assert finite loss, expected Q/K/V/O gradients and beta gradients in the learned-scale run, a parameter update, unchanged planes, and improved held-out loss on a learnable task. Verify checkpoint reload and resume and preserve existing exact attention suites. |
| 3. Add generation | Compare every valid full-sequence logit with cached prefill/decode and chunked append, use identical sampled input tokens, and verify reset and position alignment. Demonstrate greedy generation for a RACE checkpoint. Measure cache bytes with fixed batch/head/sketch settings and increasing prefix length. |
| 4. Optimize the attention layer | Require forward/backward parity across shapes, noncontiguous inputs, odd lengths around chunk boundaries, cutoff and mask cases, and multiple heads and tables. Check finite differences on weighted outputs under both modes with f64 fixtures. Demonstrate lower peak training workspace than the composed path and publish matched throughput and memory curves. |
| 5. Benchmark a realistic model | Train both strategies with matched architecture, data split/tokenizer, optimizer, LR schedule, batch token count, context curriculum and seed sets. Report validation loss/perplexity and long-context retrieval or recall. A speed result should show the quality/time trade-off, including results at ordinary contexts. |
| 6. Expand only where supported | Add CubeCL kernels, reduced precision, GQA and serving independently with operation and model-level regression coverage. Consider a reusable crate or core operation after demand and capability coverage justify the public contract. |

Measurement should separate the composed reference, the optimized RACE implementation, and exact attention on the same backend. Use Burn's low-level exact operation and record whether it chose native/tiled or decomposed execution. Give unpadded, padded and cached cases separate results. An external PyTorch SDPA/FlashAttention comparison can add context with matched settings and precise version information. Record hardware, backend, dtype, thread count, batch/head dimensions, context, mask, `L,P,beta`, seed and chunk size. Prewarm and sync device timing, report variance and peak allocated or resident memory with the measurement method, and include out-of-memory cutoffs. Start context sweeps at 128, 512, 2,048 and 8,192 tokens, then extend while feasible. Profile assignment construction, prefix/readout and backward separately. Report operator-level timings and full-model tokens/s, step memory, prefill latency, decode latency and throughput separately. For cached exact decode, preload K/V with the prompt and append each token to the cache buffers before invoking the low-level exact readout with the updated lengths. Time the K/V writes and RACE summary updates in their respective decode runs. [Burn attention benchmarks](../../crates/burn-backend-tests/benches/attention.rs)

For fixed sketch configuration, prefix work is linear in `T`, with a leading aggregation cost `O(B H T L R D)`. Explicit hashing adds plane projection `O(B H T L P D)` and corner logits `O(B H T L P R)`. Increasing `P` doubles the buckets for each added plane. Exact tiled attention avoids a dense score allocation while retaining quadratic pairwise work. Training and decoding have different crossover points. The paper's extreme-context runs are attention-layer measurements. The authors' nanochat README reports CORE 0.098 for RACE and 0.263 for its softmax baseline, so use separate quality and performance gates before recommending deployment. [Paper experiments](https://arxiv.org/html/2510.04008v5) · [Nanochat quality](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/chat/README.md)

### Experiment comparisons

The [RACEA03 scalar verifier](fixtures/verify_causal_oracle.py) uses Python and PyYAML. Its optional CPU PyTorch run checks the authors' pinned reference with [fixed inputs and expected outputs](fixtures/causal_oracle_v1.yaml). Burn training and inference use the Rust implementation.

Run the scalar check from the repo root with `python3 -B docs/race/fixtures/verify_causal_oracle.py`.
To reproduce the upstream comparison, use PyTorch `2.8.0+cpu` in an isolated environment and pass
`--upstream <path-to-race_common.py>` with the source file from the fixture's pinned URL. The
verifier checks the source digest before executing it.

- **Paper equation:** Compare the composed and optimized PaperRatio operators against the independent Algorithm 2 fixture. On small inputs compute explicit pairwise soft-assignment overlaps as well. This catches index, table-weighting and prefix errors without depending on the scan implementation.
- **Authors' artifact:** Run the pinned PyTorch causal reference using the same input tensors and planes as RepoBucketMean. Compare assignments, output, final summaries and gradients. If reproducing a reported benchmark, pin the upstream wrapper, hardware, precision and model hyperparameters as a separate run.
- **Model quality:** Start exact and RACE runs from identical shared model weights with the same data order and update budget. Report the operator-matched comparison with common normalization if practical, and the comparison with each strategy's canonical configuration. Sweep sketch size and fixed or learned beta independently, comparing multiple seeds. Define a held-out quality target and latency or maximum-context target for the chosen workload before selecting a deployment mode.

### Commands and first change

Run the Flex backend regressions from the workspace root with Rayon enabled:

```sh
cargo +stable test --release --locked --no-default-features -p burn-backend-tests \
  --features flex-rayon,std --test tensor --test autodiff
```

Run the example regressions with `cargo +stable test --release --locked -p race-language-model --features flex,autodiff` from the workspace root. Use a local dataset fixture in CI. When the kernel stage adds a CUDA feature, use a dedicated CUDA runner for parity and benchmarks and keep the CPU job independent. [Testing guide](../../contributor-book/src/getting-started/testing.md) · [CI configuration](../../.github/workflows/test.yml)

The first code change should establish the example package, implement the projected-Q/K/V reference and independent fixtures for both modes, and wire the paper mode into the tiny decoder's train/eval path. The initial exit criterion is a reproducible Flex optimizer step with numerical parity and a successful checkpoint reload. Incremental decode, native kernels, and claims about long-context performance each have their own acceptance tests above.


## 7. Implementation blueprint and module ownership

Use one non-published workspace package until the model-facing interface has a second consumer. The directories below are proposed paths relative to `examples/race-language-model/`. Existing files used as patterns are linked after the relevant work package. The initial code can keep small parent modules in one file and use the listed submodules when those responsibilities grow.

| Path | Owns | Main contract | Depends on |
|---|---|---|---|
| `Cargo.toml` and `src/lib.rs` | Feature flags and crate entry | The same model API can run on the compiled CPU/GPU device routes. Export model/config/artifact APIs and keep kernel internals private. | Workspace Burn version and lockfile |
| `src/bin/race-lm.rs` | CLI, device selection, artifact paths | `prepare-data`, `train`, `evaluate`, and `generate`. Add `serve` only after batched inference passes. Load and validate the run or model config before selecting a device and allocating parameters. | Config, data, training, inference |
| `src/config.rs` | Serializable model, token, and run configuration | Decode versioned values, validate once, and derive dimensions and limits used by the rest of the package. | No model or device execution |
| `src/data.rs` and `src/data/{tokenizer,corpus,batch}.rs` | Local tokenizer, document splits, windowing, padding and target construction | Deterministic document IDs and sample order, explicit valid input and target counts, reserved special-token IDs. | Token config and Burn data loaders |
| `src/model.rs` and `src/model/block.rs` | Embedding, decoder layers, residuals, feed-forward, normalization, vocabulary projection | Training returns logits/loss. Inference projects only requested positions to vocabulary logits. The transformer loop accepts layer-aligned context/cache capabilities. | Model config, attention, position logic |
| `src/attention.rs` and `src/attention/{projection,exact,position}.rs` | Project and join heads, exact adapter, position transform | Reuse the same Q/K/V/O module fields and tensor layouts for both strategies. Keep trained parameter names stable across exact/RACE weight transfer for this model. | Burn Linear, rotary encoding, tensor attention |
| `src/race.rs` and `src/race/{assignments,reference}.rs` | Plane ownership, soft hashes, visibility, prefix equations | Validated FP32 input in v1. Shared readout math for training, prefix reference, and summary inference. | Burn tensor ops |
| `src/race/cache.rs` | One-layer A/U state and valid-length handling | Functional append over local state. A failed wrapper validation leaves the original state usable. | Assignments and readout |
| `src/training.rs` and `src/training/metrics.rs` | Batch processing, optimizer, validation, reporting | Run matched exact/RACE experiments. Aggregate held-out NLL by the number of valid target tokens. | Training model entry, Burn learner/optimizer |
| `src/artifact.rs` | Manifest, compatibility checks, and resume/export policy | Readers distinguish a complete training checkpoint, an inference export, and a weight initialization. | Configuration, Burn records, tokenizer identity |
| `src/inference.rs` and `src/inference/{session,sampling}.rs` | Request lifecycle, model-level prefill/append, logits selection | Own prompt normalization, positions, RNG, stopping and model instance identity. | Model inference entry and layer caches |
| `src/inference/{batch,slots}.rs` | Batched scheduler-facing state and work queues | Maintain stable request identity across lane reassignment, retries and releases. | Single-request parity and tested device copy/update |
| `src/bin/race-serve.rs` or a feature-gated `serve` command | Transport, admission, streaming and cancellation | Invoke the same inference API as the CLI. Keep the service adapter independent of the Burn remote-backend protocol. | Session and batched scheduler |
| `src/extension/{mod,flex,cube,autodiff}.rs` | Native prefix, readout and gradient execution, plus dedicated summary update kernels | Expose capability-aware lowering and metadata. Keep tensor composition as the reference. | Numerically validated operator contracts |
| `tests/fixtures/` and `tests/{reference,training,artifact,inference,serve}.rs` | Offline, reproducible validation | Exercise normal crate entry points with committed small fixtures. Gate hardware-specific tests behind corresponding features. | Fixture manifests and independent expected outputs |
| `benches/{attention,model,decode}.rs` | Operator, training and generation benchmarks | Record realized implementation, memory, device, input shape, and sampling scope. | Both tested implementations |
| `README.md` and example configs | User-facing usage and compatibility | Document commands, artifact contracts, example defaults, and the feature matrix at each milestone. | Successful tested CLI commands |

### Public boundaries within the example

The pseudocode below specifies the planned interfaces. Use the actual Burn types and trait signatures during implementation, and keep the shapes checked at the entry that owns the contract.

~~~rust
struct TokenBatch {
    input_ids: Tensor<2, Int>,       // [B, T], vocabulary indices
    target_ids: Tensor<2, Int>,      // [B, T], shifted targets
    valid_input: Tensor<2, Bool>,   // true for a real current token
    valid_target: Tensor<2, Bool>,  // true for a supervised prediction
    input_lengths: Vec<usize>,     // right-padding metadata known at collation
    target_count: usize,          // count known at collation
}

struct ProjectedQkv {
    q: Tensor<4>,                  // [B, Hq, Tq, D]
    k: Tensor<4>,                  // [B, Hkv, Tk, D]
    v: Tensor<4>,                  // [B, Hkv, Tk, Dv]
}

struct LayerRaceState {
    mass: Tensor<3>,               // [B, Hkv, L * R]
    value_sum: Tensor<4>,          // [B, Hkv, L * R, Dv]
}

enum LayerCache {
    Exact(ExactKvState),
    Race(LayerRaceState),
}
~~~

- `project(hidden, positions) -> ProjectedQkv` performs the learned projections and RoPE. `context_full(projected, visibility) -> Tensor<4>` selects the attention strategy. `join_and_project(context) -> Tensor<3>` handles the single common output projection.
- `forward_logits(batch) -> Tensor<3>` returns `[B,T,Vocab]` for a training/eval caller. Keep `forward_loss` as a wrapper that selects supervised positions and forms loss. Avoid using the training API for inference because it requires targets and retains logits for every row.
- `prefill(prompt, model_handle) -> PrefillResult` returns the next-token logits plus a session. `append(session, tokens, output_positions) -> AppendResult` accepts a validated nonempty chunk and returns requested logits. `decode_one` is the length-one use of append. The prompt uses a separate zero-state initial condition. Internal empty append may be a no-op, while a public empty prompt follows an explicit BOS or error policy.
- `sample(logits, sampling_config, sequence_rng) -> TokenId` uses only the latest next-token logits. `generate` owns terminal conditions and token-to-text streaming. Attention code receives IDs or tensors and knows nothing about text, EOS, temperature, or sampling policy.
- Kernel selection is separate from attention semantics. A PaperRatio model may run the tensor or native PaperRatio implementation within its supported shape and memory budget. A native allocation failure or unsupported RACE mask must surface clearly. Switching to exact softmax requires an explicit exact model/configuration. A partially filled A/U state cannot reconstruct a token K/V history.
- Reuse the existing accessor and shape-check helpers. Errors exposed by the CLI/serving layer should preserve the failing input name and reason. Distinguish invalid config, artifact mismatch, token range, context limit, unavailable implementation, stale session, and backend execution failure. Keep device tensor readback out of per-layer checks.

### Configuration and compatibility

| Domain | Proposed fields | Validation and versioning |
|---|---|---|
| Model | `vocab_size`, `pad_id`, `bos_id`, `eos_ids`, `width`, `layers`, `heads`, `kv_heads`, `head_dim`, `ffn_width` | Positive and checked dimensions. `width = heads × head_dim`. First RACE version requires `heads = kv_heads` and `Dv = D`. Keep token IDs in range and reserve distinct pad and EOS IDs for pad-based loss. |
| Position | `rotary_base`, `rotary_dim`, `max_positions`, `position_encoding_version` | First version rotates the whole even-width head. Positions start at zero for a new sequence. Validate bounds using checked addition before launch. Record the configured model range and trained length separately. |
| Attention | tagged `exact`, `race_paper_ratio`, `race_repo_bucket_mean` and an operator schema version | Mode determines readout and denominator policy. RACE stores table count, bits, layout, plane sharing, Q/K normalization, assignment scale and padding policy. An older record with missing RACE semantics needs an explicit migration. |
| Execution | `device`, requested `reference` or `native` strategy, reference byte budget, chunk length, inference batch cap | Machine-specific values belong in run settings. They may vary on load while the model's meaning remains fixed. Validate the actual support tuple of device, dtype, phase, layout and implementation before allocating the hot path. |
| Training | seed set, data manifest identity, sequence schedule, microbatch policy, learning rate/schedule, accumulation and termination | Count scheduler steps by actual optimizer updates. Record both actual tokens and scheduled updates. Any changed objective or data order is a new run rather than a transparent resume. |
| Generation | seed, `max_new_tokens`, sampling type, temperature, `top_k`, `top_p`, EOS policy and optional stop strings | Validate at request admission. Temperature zero selects greedy. Treat generation settings independently from the learned assignment scale. |

Use one stable smoke configuration such as width 64, 4 heads of width 16, 2 decoder layers, FFN width 128, vocabulary 64 and context 64. This is a local quality/correctness fixture. Clone logically identical common weights for both strategies. Use untied token/vocabulary weights initially and evaluate tying as a model option separately. Keep zero dropout for numerical tests and exact/RACE smoke comparisons. Report the actual saved configuration alongside every benchmark.

## 8. Data, model forward, and training work packages

### 8.1 Prepare data and make the loss contract explicit

1. Implement an offline token dataset first. Use fixed document IDs and seeded samples with a learnable next-token relationship, such as repeated patterns and a separate small retrieval task with several keys and a queried value. Keep the held-out seed and document IDs disjoint. Include input/target fixtures with EOS and short rows.
2. For corpus runs, accept a local tokenizer artifact and UTF-8/JSONL input with a declared source revision, text field, license or citation, filtering rules and deduplication policy. Assign train/validation/test splits before forming windows so overlapping windows or duplicated documents cannot cross splits. Record output token counts, excluded documents and invalid rows. Hash tokenizer bytes and dataset manifests. Keep tokenizer assets local after preprocessing and use the same assets at inference.
3. For a target length `T`, read up to `T+1` original tokens. Form `input = tokens[0..T]` and `target = tokens[1..T+1]` over valid positions. Right-pad each independently and derive booleans from lengths on the host. Insert BOS/EOS only where the tokenizer and whole-document policy call for them. Train EOS when it is a real target. Avoid introducing BOS/EOS at every interior window boundary.
4. First represent one sequence per row without packing and call the collator with deterministic example selection. Length-bucket or fixed-token batches can follow. For a batch with zero supervised targets, skip or reject it before computing the loss and record the skipped count. Burn's padded mean cross-entropy can return NaN for entirely padded batches. Invalid target indexes must be replaced by the legal pad index before tensor gather. Query/key validity and supervised-target validity are distinct.
5. Export an immutable prepared-data manifest with schema version, hashes, lengths and split mapping. Use small JSONL token sequences for fixtures. Use bounded, indexed binary shards only for corpus scale, with explicit integer width, endianness, length/offset checks and shard checksums. Train and evaluate by referencing the manifest. Keep dataset bytes out of regular training checkpoints.

**Concrete collation case.** A document with IDs `[BOS, a, b, EOS]` and a batch width of five gives inputs `[BOS,a,b,PAD,PAD]` and targets `[a,b,EOS,PAD,PAD]`. The first three positions participate in attention and loss. An extra terminal input can be valid for attention without a valid next-token target if an evaluation batch includes it. That path should report three supervised tokens, not five. [Current text-generation batcher](../../examples/text-generation/src/data/batcher.rs) · [Cross-entropy source](../../crates/burn-nn/src/loss/cross_entropy.rs)

**Exit checks.** Rebuild the token fingerprint twice, prove deterministic split/window assignment under a recorded seed, and test EOS, short input, all-pad batch handling, and out-of-range IDs before taking an optimizer step. Keep a synthetic integration fixture fully local so dataset/tokenizer service access is independent of CI.

The offline preparer reads a fixed local vocabulary and schema-v1 JSONL documents. It ranks unique documents by the SHA-256 of the split seed and identifier before assigning the three splits. Each document gets BOS and EOS once. Windows hold up to `T+1` tokens at stride `T`, so each adjacent pair contributes once. The manifest records raw tokenizer and input digests, split membership and shard digests. [Offline preparation](../../examples/race-language-model/src/data.rs) · [Data verification script](../../race/scripts/race-c02-data-smoke.py)

The split loader verifies the dataset manifest, tokenizer, and selected shard before returning windows. The batcher returns I32 inputs and shifted targets, pads both with the verified PAD ID, and supplies separate true-is-valid input and target masks. Paired batches use positions with a next-token target. Terminal-input batches can keep a final visible token with an invalid target. A batch with zero supervised targets fails before tensor allocation. [Batcher](../../examples/race-language-model/src/batch.rs) · [RACEDEC014](DECISIONS.yaml)

### 8.2 Implement the model in execution order

| Step | Proposed computation | Verification |
|---|---|---|
| Embedding | Gather `[B,T,width]` from integer IDs. Use one embedding table and the same scale in the exact and RACE models. | Verify input range and known embeddings on a tiny deterministic table. |
| Attention pre-norm | Apply RMSNorm before the attention projection with one documented epsilon and dtype policy. | Verify per-token application and no sequence leakage. |
| Q/K/V | Three projections with stable module names. Reshape `[B,T,width]` to `[B,T,H,D]`, then transpose to `[B,H,T,D]`. | Catch head/token transposition with non-square tensors and distinguish every head in the fixture. |
| RoPE | Rotate Q and K using their own token positions and leave V untouched by RoPE. Use the same position transform for both strategies. | Verify offset zero, nonzero start, end boundary, and split-prompt parity. |
| Strategy-specific Q/K processing | PaperRatio initially applies a safe unit-L2 norm post-RoPE. The repository-parity preset explicitly selects upstream-normalized input or the nanochat-specific RMS/1.2 preprocessing. Exact uses its configured scaling. | Verify zero-norm behavior, finite gradients and the benchmark's recorded preprocessing. |
| Context | Exact uses causal SDPA with the smallest supported mask representation. RACE gates keys and queries via `[B,T]` and has implicit prefix causality. | Perturb a later token and confirm earlier outputs and attention gradients are invariant. Verify no RACE `[T,T]` allocation in profiles. |
| Head output and residual | Merge `[B,H,T,D]` to `[B,T,width]`, apply output linear, then add the residual. Explicitly decide how to gate padded output when output bias or residual is present. | Compare padded and trimmed runs at every valid position, including downstream layer outputs. |
| Feed-forward and residual | Second RMSNorm, two linear maps with GELU, residual add. Keep width and activation identical across strategies. | Check numerical reference on tiny fixed weights and train/inference consistency. |
| Final norm and head | Normalize hidden states and project to vocabulary. Use all valid training positions and only requested rows during inference. | Verify the selective vocabulary projection returns the same rows as full logits. |
| Objective | Take supervised next-token cross-entropy over valid targets, optionally with a shared task-specific label policy later. | Compare hand-computed logits/NLL, token count and gradients. |

The miniature model provides a Burn-native proving ground. Adapting an existing model is a separate wiring pass at its context seam. For each adopted decoder, inventory its RoPE variant, GQA, attention scale/bias, value gating, residual order, weight names, vocab and tied parameters before carrying over its weights. In particular, parity with the authors' nanochat checkpoint also requires its tokenizer and special tokens, layer-specific value embeddings/gates, Q/K RMS normalization and scaling, and the embedding smear path. Cached nanochat parity would need previous-embedding state alongside A/U. Use source fixtures to check any port one block at a time. [Burn RoPE](../../crates/burn-nn/src/modules/rope_encoding.rs) · [Author model](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/chat/nanochat/gpt.py)

Use separate local RNG streams for common weights and per-layer RACE planes. The same common seed initializes matching weights across modes. RACE planes stay frozen, and the artifact stores their actual values. [RACEDEC015](DECISIONS.yaml)

Validate token IDs on the host when constructing a batch or admitting an inference request. Use the decoder's vocabulary size in the collator, and verify the prepared tokenizer identity before training. The raw tensor forward checks metadata and absolute position bounds and expects every ID, including PAD, to be in range. [RACEDEC016](DECISIONS.yaml)

The FP32 Flex decoder uses a shared embedding, RMS pre-normalization with epsilon `1e-5`, bias-free projections, GELU, and an untied vocabulary head. Exact uses a blocked-key mask and Burn causal SDPA. Flex may expand the Exact mask inside the backend. RACE uses the compact true-valid mask and the existing sketch readouts. The decoder returns zero logits at invalid positions, and the prepared offline split exercises the path through collation and logits. [Decoder](../../examples/race-language-model/src/model.rs) · [Fixture integration](../../examples/race-language-model/src/data.rs)

### 8.3 Wire the optimizer and evaluation

- **Training entry.** Resolve the manifest and capabilities, seed data order and model initialization separately, load or construct the model on the chosen autodiff device, and print the actual architecture and semantic config. Invoke the same `TrainStep` and loss path in the exact and RACE runs. Use the Burn backward map and check in tests that gradients reach Q/K/V/O, embeddings and the MLP. Exercise learned beta in a separate configuration. Verify plane contents are stable across the optimizer update.
- **Optimizer.** Start with a shared AdamW configuration, accumulation of one, clipping if requested, and a fixed warmup/schedule keyed by optimizer step. Log learning rate, valid target tokens, optimizer steps, grad-norm instrumentation at a bounded cadence, and train/eval wall times separately. For research runs, expose batch size, token budget and accumulation settings in config.
- **Accumulation.** Burn's supervised accumulation documentation describes a sum of gradients. For equivalent token-mean updates, keep accumulation at one initially. With equal-token microbatches, scale each loss by the accumulation factor and test the effective gradient against a single large batch. With unequal lengths, implement a valid-token-weighted update using a known group total. Sum each microbatch's NLL, divide by the group's supervised token count, then accumulate those gradients before a single clipping and optimizer step. Test short final groups and accumulation/resume boundaries. Avoid compensating only with learning-rate scaling when using adaptive optimizers or clipping.
- **Evaluation.** Run the model in validation mode using the held-out manifest. Aggregate NLL sum and valid-target count across batches, then compute token-weighted NLL and `exp(NLL)` once. Report teacher-forced accuracy and task metrics separately from generated outputs. A different padding distribution must leave corpus NLL invariant within numerical tolerance.
- **Training performance.** Profile the prefix workspace, ordinary activation tape, vocabulary logits and optimizer state separately. First optimize attention. If vocabulary logits become the bottleneck, evaluate a differentiable chunked loss with numerically verified reduction and backprop. Keep gradient checkpointing as an independent switch and validate recomputation preserves deterministic plane usage and seeded training behavior.
- **Stage exits.** A deterministic CPU smoke run must execute a defined number of updates, preserve frozen state and reduce loss on a learnable holdout. Then sweep `P,L,beta` and longer lengths over matched tokens and seeds. Record the reference budget failures separately from training quality. [Supervised learner configuration](../../crates/burn-train/src/learner/supervised/paradigm.rs) · [AdamW](../../crates/burn-optim/src/optim/adamw.rs) · [Existing model step](../../examples/text-generation/src/model.rs)

The `train-step` entry point runs one AdamW update on verified local training windows. It reports their document IDs and offsets, dataset and tokenizer digests, architecture, learning rate, loss sum and mean, supervised count, and the three seeds. The objective masks logits and target IDs before scoring and uses the host collation count. The optimizer checks target/input consistency and finite gradients before updating. The fixture exercises both PaperRatio scale profiles and Exact on matched inputs. [Training implementation](../../examples/race-language-model/src/training.rs) · [Release verifier](../../race/scripts/race-c05-train-smoke.py) · [RACEDEC017](DECISIONS.yaml)

The `train-smoke` entry point retains one AdamW state and uses a new seeded training permutation each epoch, including its short tail. It compares initial and trained models on the same verified validation windows. The release fixture used split seed 17, window width 4, and data, weight and plane seeds 29, 42 and 99. Both profiles took 16 updates over the same 456 supervised training targets at learning rate `0.001`. Across 11 held-out targets, Exact reduced mean NLL from `4.22937` to `2.16208` and perplexity from `68.67372` to `8.68916`. Fixed PaperRatio reduced mean NLL from `4.21746` to `2.16577` and perplexity from `67.86068` to `8.72131`. Regrouping held-out windows reproduced the token-weighted metrics. [Evaluation](../../examples/race-language-model/src/evaluation.rs) · [RACEDEC018](DECISIONS.yaml) · [Matched release receipt](evidence/RACEC06/RACEC06-I1-972e3023ec39.yaml)

Optional accumulation divides each microbatch's summed NLL by the actual target count of its update group. Burn accumulates the resulting gradients locally, and AdamW runs once after the group passes validation. A short final group ends at its epoch boundary. Three-update warmup advances from one-third of the base learning rate to the base rate according to committed updates. On the seed-17 fixture, five accumulation groups of sizes `4, 2, 4, 2, 4` used the same 456 targets and matched the equivalent large batches in per-step NLL and held-out scores. Regression tests also compare all active gradients and two updates for Exact and learned PaperRatio and verify that rejected groups preserve the previous optimizer state. [RACEDEC019](DECISIONS.yaml) · [Accumulator verifier](../../race/scripts/race-c07-accumulation-smoke.py)

#### Matched synthetic quality protocol

RACEI01 compares Exact with fixed PaperRatio at two planes and two tables, fixed PaperRatio at three planes and three tables, and learned PaperRatio at three planes and three tables. Every cell uses Flex FP32, width 32, two 16-wide heads, two decoder layers, FFN width 64, the same 64-token vocabulary, and configured capacity of 256 positions. For each of two seed tuples, the routes share the order of training windows, common initial weights and AdamW configuration. The plane seed is also held constant within each comparison. Changing both planes and tables at once measures their combined effect.

The prepared corpus contains 160 unique 64-target documents with four key–value facts and four query–answer examples each. The fixed document split produces 128 training, 16 validation and 16 test documents. Eight epochs at batch size eight produce 128 optimizer updates and 65,536 supervised targets per cell. Each held-out partition contributes 1,024 targets. Corpus perplexity weights all valid targets equally, including filler and document boundaries.

The separate retrieval workload scores the last logit row of 32 prompts at each of 32, 64, 128 and 256 tokens, counting BOS. The final query is unanswered and its mapped value appears only in the earlier fact. The workload reports full-vocabulary and four-observed-value top-1 accuracy. Each paired prompt swaps two observed values while keeping the queried key, positions and fillers fixed. The score records whether the model answers both versions correctly. The 128- and 256-token prompts extrapolate beyond the 64-token training windows. Predeclared settings and per-seed scores scope this result to the synthetic task. [RACEDEC042](DECISIONS.yaml)

On the completed eight-run comparison, Exact test perplexity was 4.3609 and 4.2927 across the two seeds. PaperRatio test perplexity ranged from 4.2751 to 4.3939. Learned scale lowered test perplexity for the three-plane, three-table configuration within both seeds. The ordering between PaperRatio and Exact changed by seed. The only pair with both answers correct was one of 32 at 64 tokens for the two-plane, two-table fixed run under seed A. All eight models scored zero paired successes at 128 and 256 tokens, even when restricted to the four observed facts. The experiment establishes a comparison at this fixed budget and gives no model a robust retrieval result. [Matched results by seed and context](evidence/RACEI01/FLEX_QUALITY.yaml)

## 9. Artifact, conversion and resume procedure

### 9.1 Bundle layout and publication within a run

~~~text
run/
  resolved-config.json
  tokenizer.json
  data-manifest.json
  metrics.jsonl
  checkpoint/
    epoch-000004/
      model.bpk
      optim.bpk
      scheduler.bpk
      progress.json
      manifest.json
  export/
    model.bpk
    config.json
    tokenizer.json
    manifest.json
~~~

The layout above is a proposed app-level format. Burn's current `FileCheckpointer` writes per-record files such as `model-4.bpk` and `optim-4.bpk`. For the initial learner-backed smoke test, reuse those names and add a verified sidecar manifest once the complete epoch has been written. For bundled checkpoints, write records into a temporary sibling directory, validate the complete manifest and atomically rename it into place on the same filesystem. Force the device work and async writes required by the checkpoint to complete before marking the bundle resumable. A partially written bundle must never replace the last complete one. [Burn file checkpointer](../../crates/burn-train/src/checkpoint/file.rs) · [Burn async wrapper](../../crates/burn-train/src/checkpoint/async_checkpoint.rs)

The Flex CLI validates the model, attention mode, and execution settings before publishing `resolved-config.json`. Supply `--config <json>` to load an explicit configuration. The smoke defaults use fixed PaperRatio with three tables, three planes per table, and a 16 MiB logical RACE forward budget. The mode and semantics version identify the v1 preprocessing, bucket layout and numeric policy. [Config implementation](../../examples/race-language-model/src/config.rs) · [RACEDEC012](DECISIONS.yaml)

| Item | Inference export | Training resume |
|---|---|---|
| Model config and schema | Required | Required |
| Model record, exact planes and learned beta when present | Required | Required |
| Tokenizer identity, artifact version and special IDs | Required | Required |
| Data manifest fingerprint, completed epoch, update count, target-token count and schedule phase | Useful provenance | Required |
| Optimizer/scheduler records and data-order seed/epoch | Omit | Required |
| Dataloader cursor and pending accumulation | Omit | Initially save only at completed epoch/update boundaries. If adding mid-epoch resume, persist cursor, member order, RNG and pending gradients or checkpoint only at a completed update. |
| Request A/U and RNG state | Ephemeral runtime state | Outside training checkpoint |

Use a manifest that binds the configured mode and model identity to the actual artifact bytes. Verify schema, expected tensor names/shapes/dtypes, planes, and tokenizer compatibility before serving or resuming. When using derived module records, test loading on a fresh model and verify `valid()` preserves plane values and learned scalar values while removing autodiff. Save full-precision plane values and opt into any reduced-precision export only after tests cover its resulting model behavior.

The version-one model bundle writes `config.json`, `tokenizer.json`, and the native FP32 `model.bpk` into a new directory. The manifest commits the bundle and records member digests, architecture, attention semantics, tokenizer special IDs, and zero-based position policy. Burn Pack metadata binds the config and tokenizer digests to the record. Loading checks those exact bytes, parameter identities, tensor types and the strict decoder record before returning a plain Flex model. The current model-only writer assembles the pack in memory. [Artifact implementation](../../examples/race-language-model/src/artifact.rs) · [RACEDEC020](DECISIONS.yaml)

The epoch checkpoint adds `optim.bpk` and `progress.json`, linked by the outer manifest and the optimizer's model and progress digests. Progress stores the default AdamW settings, the verified data and tokenizer identities, actual completed counters, and the warmup parameters and committed update index. Resume validates native moments against the restored active parameter IDs and shapes before loading. It replays the pinned seed stream through completed epochs to recover the next permutation. The fixture matched two uninterrupted epochs against one saved epoch plus one resumed epoch. Both ran four updates over 332 targets. The first resumed update used the independently reconstructed ordered group and learning rate `0.00075`. The in-process regression also matched optimizer tensors, scalars, path metadata, and logits for 11 held-out targets. [Checkpoint implementation](../../examples/race-language-model/src/checkpoint.rs) · [RACEDEC021](DECISIONS.yaml) · [Resume verifier](../../race/scripts/race-d02-resume-smoke.py)

The checkpoint export verifies the stored training record and publishes its weights and tokenizer as a model-only bundle. The plain Flex `logits` command checks optional mode and tokenizer expectations and validates every prompt ID and position before scoring. The supplied prompt starts with empty attention history, and the command returns the final row of finite FP32 logits. A separately built plain Flex process reproduced all 64 source logits bit for bit on a trained learned PaperRatio export at offset 2. It rejected an altered plane shape even after the manifest digest was recomputed. [Inference implementation](../../examples/race-language-model/src/inference.rs) · [RACEDEC022](DECISIONS.yaml) · [Fresh-process verifier](../../race/scripts/race-d03-export-smoke.py)

### 9.2 Weight import and conversion

1. Add a separate `init-from-exact` workflow only after the ordinary RACE checkpoint path works. Verify each mapped tensor comes from the intended model, report matched/missing/shape-mismatched names, and require a complete mapping for the common layers before the new run starts. Use Burn's storage adapters for SafeTensors when needed.
2. Verify orientation by applying imported Q/K/V/O projections to tiny known inputs and comparing outputs with the source model. Shape agreement alone cannot catch square-matrix transposition. Verify tokenizer/vocab order, normalization weights, position convention, and tied-weight handling.
3. Instantiate the RACE config, actual planes and beta, preserve common weights, and record the source checkpoint digest in the new manifest. Start a new adaptation experiment and new optimizer state. Compare initial RACE behavior with its intended equation and fine-tune under the exact/RACE experiment protocol.
4. Add a dedicated author-checkpoint converter only when full-model parity is in scope. Pin the author commit and exact checkpoint identity, map additional nanochat parameters and preprocessing, and verify layer contexts and complete logits against the source on fixed prompts. Preserve code and weight licensing requirements where relevant. [SafeTensors storage adapter](../../crates/burn-store/src/safetensors/mod.rs) · [Authors' model](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/chat/nanochat/gpt.py)

The native conversion requires a verified Exact export and a RACE config with matching model topology. It maps all common FP32 paths and preserves native row-major layout, the exact tokenizer bytes, and the RACE target's new parameter IDs. The converter checks finite Q/K/V/O projections bitwise before evaluating any RACE context. The version-two manifest and Burn Pack metadata bind the source export digests and plane seed. The release fixture transfers 19 shared tensors and initializes two layers of frozen planes and learned theta. [Transfer implementation](../../examples/race-language-model/src/transfer.rs) · [RACEDEC023](DECISIONS.yaml) · [Transfer verifier](../../race/scripts/race-d04-transfer-smoke.py)

**Acceptance.** Compare uninterrupted and resumed smoke runs at the same completed epoch including first replayed batch IDs, learning rate, plane tensors, next optimizer update and held-out logits. Test manifest version mismatch, wrong mode, stale tokenizer, missing file, incorrect plane shape and interrupted write. For transfer, verify common projection parity before changing the attention context.

## 10. End-to-end inference implementation

### 10.1 Session and model invariants

Keep one model instance and an explicit logical session ID. A session binds a model export digest, tokenizer/config version, device, dtype, and expected decoder layer count. Its authoritative position is the count of valid, committed input tokens, which includes the prompt and previously consumed generated tokens. Each layer state means exactly the prefix at that position. Sampling a token and consuming it in the decoder are separate transitions. Keep the sequence-generated token count and RNG state alongside the cache, and never advance an inactive lane. Do not reconstruct prefix length from the physical capacity of an exact cache or from A/U tensor shapes.

For the first implementation, use one request per session and all-RACE or all-exact mode. Once single-request parity is established, allow a per-layer attention schedule at model initialization if an experiment calls for it. Represent each layer's state with the corresponding cache variant and run one token position clock across the entire model. Changing a layer's strategy for an active request requires replay from token history into a compatible new state.

Use `model.valid()` or initialize directly on the inference device and load the record there. Validate there is no autodiff association on inference tensors. Keep model parameters and tokenizer read-only across requests. Scratch and caches are request-owned or scheduler-owned; reuse device buffers only behind a valid lifetime boundary.

The initial Flex cache loads a verified RACE export and gives each session its own `[1,H,S]` mass and `[1,H,S,D]` weighted-value tensor per layer. The logical FP32 payload is `4 × layers × H × S × (1 + D)` bytes. The two-layer fixture used 384 bytes at context limits 8 and 13. Append proposals check the live model, session, generation and absolute position before any state change. Reset replaces all summaries with zero and starts a new generation at position zero. [Cache implementation](../../examples/race-language-model/src/cache.rs) · [RACEDEC024](DECISIONS.yaml)

The public lifecycle test reads both FP32 summaries in every layer and measures 384 logical bytes at empty, partial, reset and full positions for limits 8 and 13. A valid-ID append producing nonfinite output preserves both summaries bit for bit and leaves its stamp usable for a valid retry. A reset rejects the old generation and produces exact zero state, and a sibling with the same logical ID can independently continue from its committed prefix. [Lifecycle test](../../examples/race-language-model/src/cache.rs)

### 10.2 Prompt path

The plain Flex one-shot API takes a pretokenized, unpadded prompt and a stamp for a fresh session. `AsProvided` requires at least one ID. `PrependIfMissing` uses the verified tokenizer's BOS ID, so an empty prompt explicitly becomes BOS-only. Admission checks the verified PAD and vocabulary IDs and the context limit after any BOS insertion. The decoder uses its ordinary traversal, selects the last hidden row for logits, and commits the position and all layer summaries after checking their shapes, device, FP32 dtype and finiteness. The two-layer artifact fixtures compare against full and masked full forward for fixed and learned PaperRatio and RepoBucketMean. [Prefill implementation and tests](../../examples/race-language-model/src/cache.rs) · [RACEDEC025](DECISIONS.yaml)

With `native-flex`, `VerifiedRaceModel::load_native_flex` selects the native FP32 readout for the same verified RACE bundle. The selection is fixed on the live model and applies to every session, including scheduler batches. The model calls the native readout between the shared Q/K/V projection and residual path, and passes each layer's final A/U to the existing transactional commit. Admission uses the selected workspace estimate with the actual mask and carried-prefix conditions. `VerifiedRaceModel::load` selects the composed readout. [Model loader and cache routing](../../examples/race-language-model/src/cache.rs) · [RACEDEC038](DECISIONS.yaml)

The native release fixtures compare first-layer contexts at nonzero rotary positions and verify all layer summaries and last logits from the same bundle across fixed and learned PaperRatio and RepoBucketMean. At uneven prefill boundaries, maximum absolute differences were `1.192e-7` for logits, `3.576e-7` for mass and `1.490e-7` for weighted values. The mixed-offset fixture preserved the parked lane and selected the last valid row of each active prompt. Its largest difference was `2.384e-7`. [Native cache parity tests](../../examples/race-language-model/src/cache.rs) · [Layer context test](../../examples/race-language-model/src/model.rs)

At a cap of 11,592 logical bytes, the scheduler grouped five-token and one-token chunks in a 2×5 rectangle on native Flex at an estimate of 9,962 bytes. The composed estimate of 16,536 bytes led to two singleton jobs. The native estimate for the 2×6 rectangle containing six-token and one-token chunks was 11,788 bytes. Admission preserved both requests' summaries and positions when that proposal failed, so the same stamps could retry at width five. [Packed budget and scheduler test](../../examples/race-language-model/src/cache.rs)


1. Load the exported bundle, verify it, instantiate the model, and reserve availability on the selected backend. Run a short warmup using a disposable cache so compile/autotune timing and generation timing can be reported independently.
2. Normalize input using the checkpoint's tokenizer and selected prompt format. The smoke model is a base LM, so the initial prompt API accepts raw completion text or pretokenized IDs. Check empty-prompt policy, special tokens, input vocabulary and configured context before allocation. Reject an overflow explicitly or apply a documented truncation mode selected by the caller. Reposition retained tokens according to that policy and rebuild the summaries for the retained prefix.
3. Create per-layer zero A/U states with the configured head and bucket layouts. For each prompt chunk, embed the chunk IDs once, run it through the model using start position `n`, and promote each layer's final chunk summary to the next chunk. For a right-padded batch, append only valid positions and gather the last valid row for each request. Intermediate chunk vocabulary projections can be omitted when collecting only the final prompt logits.
4. At each layer, compute new Q/K/V from this chunk's incoming hidden states. Use positions `[n,n+u)` for a chunk of `u` valid tokens. Feed the layer's existing state to its context operator. The operator reads the updated state after the current position's insert, returns the chunk's contexts, and emits final state. Apply the output projection, residual and FFN, then hand the resulting hidden states to the next layer. This preserves causality through depth as well as inside one attention layer.
5. After the last layer and final norm, gather the last valid hidden row and apply the vocabulary head to produce `[B,Vocab]` logits. If an evaluation test asks for all chunk logits, apply the head to those rows and compare with full-forward logits. Commit coherent layer summaries and the new position together before exposing the continuation result.

For RACE, implement the reference chunk with `cumsum(new)` plus the incoming A/U broadcast over the chunk's time axis. Applying one final prefix summary to all queries in the chunk would expose future tokens. For the exact benchmark adapter, maintain contiguous K/V tensors `[B,Hkv,capacity,D]` and explicit post-append lengths. Write each new rotated K and raw V at the correct logical offset first. Call low-level attention with `is_causal` and `BottomRight` alignment so each newly appended query sees the right causal prefix within the chunk. First exercise the supported unmasked, fixed-capacity case. Verify backend/cache availability on the branch before claiming native cached exact performance. [Burn attention options](../../crates/burn-std/src/ops.rs) · [Cache API](../../crates/burn-tensor/src/tensor/module.rs)

`VerifiedExactModel` loads a native Exact export and gives each borrowed session its own fixed-capacity K/V tensors. `append` writes the new span, scores each row with bottom-right causal alignment and the post-write length, and commits the staged tensors and cursor after validation. The two-layer parity fixture reads 512 bytes of logical K/V storage at capacity eight. Flex's cached attention fallback composes operations over the allocated capacity. Staging can copy shared K/V storage, and the comparator projects vocabulary logits for every appended row. These costs matter when comparing to the RACE interface, which returns the last row of a chunk. [Exact comparator](../../examples/race-language-model/src/exact_cache.rs) · [Flex dispatch](../../crates/burn-flex/src/ops/module.rs) · [RACEDEC029](DECISIONS.yaml)

`VerifiedRaceModel::append` accepts a nonempty unpadded chunk as supplied and returns its last-row logits. Each layer rotates Q and K from the checked absolute position and adds its own committed A/U to each local inclusive prefix. The reference budget for an append with an existing prefix includes an additional logical `[B,H,T,S]` mass result and `[B,H,T,S,D]` weighted-value result. The current prefix and stamp remain usable after a rejected append, including a valid context span that exceeds this workspace budget. [Chunk API](../../examples/race-language-model/src/cache.rs) · [Prefix readout](../../examples/race-language-model/src/race/readout.rs) · [RACEDEC026](DECISIONS.yaml)

### 10.3 Decode and stream tokens

`VerifiedRaceModel::decode_one` consumes one supplied ID at the current absolute position through the checked append path. Its `[1,V]` logits predict the following token. A five-token prompt followed by three teacher-forced IDs exercises positions 5 through 7 at exact capacity. In the two-layer fixture, fixed and learned PaperRatio and RepoBucketMean had zero measured absolute error against the corresponding full-forward logits and one-shot summaries. [Decode API and parity test](../../examples/race-language-model/src/cache.rs) · [RACEDEC027](DECISIONS.yaml)

On a native Flex handle, an admitted one-token chunk with carried state forms the final FP32 mass and weighted values in one update pass and reads the current query from those summaries. The local addition precedes the carry merge to match the regular prefix scan. An invalid lane copies its carry bits and produces a zero context. The same branch applies to width-one packed batches. The model keeps summaries as compact device tensors and reads a single finite-status flag before committing the next state. [One-token kernel](../../examples/race-language-model/src/race/native_flex.rs) · [RACEDEC039](DECISIONS.yaml)

The native release fixture measured zero absolute differences in logits and every layer's mass and weighted values through capacity eight for fixed and learned PaperRatio and RepoBucketMean. The two-layer state occupied 384 logical bytes at each tested position, with plain Flex FP32 backing. A packed width-one retry advanced the two requests from positions 2 and 7 to positions 3 and 8. Its first attempt hit a nonfinite row and preserved both requests' state bits and stamps. The direct kernel fixture also verifies the valid signed-zero addition order and bitwise preservation of masked carries. [Decode and rollback tests](../../examples/race-language-model/src/cache.rs) · [Primitive parity test](../../examples/race-language-model/src/race/native_flex_tests.rs)

The plain Flex `generate` command accepts `--prompt` for artifact-tokenized text with leading BOS, or `--tokens` for IDs with optional `--prepend-bos`. Greedy chooses the lower ID on a tie. Temperature sampling requires a seed and supports top-k followed by top-p over the eligible token distribution. PAD and BOS are excluded. The report includes output IDs, decoded text, emitted EOS when applicable, the stop reason, actual committed cursor and logical cache bytes. The terminal token is returned from the closed request without a final decoder step. [Generation implementation](../../examples/race-language-model/src/inference.rs) · [RACEDEC028](DECISIONS.yaml)

~~~text
session, next_logits = prefill(prompt)
while budget remains:
    token, updated_rng = sample(next_logits, session.sampling_state)
    accept token into output and sampler state
    if EOS, stop sequence, or application aborts:
        finish request
        break
    if no subsequent token is requested:
        finish at budget
        break
    next_logits = decode_one(session, token)
~~~

A CLI invocation that closes the request can omit the final decode computation. A resumable session must account for the latest emitted token: consume it before a resume boundary or persist it explicitly as a pending input. Never expose a resume state that loses or double-consumes the pending token. The first sampled token comes from the final prompt logits, so the model's first `decode_one` receives that sampled token at position `prompt_len`.

For each decode step, produce Q/K/V for `[B,1]` inputs, update A/U at every layer using the token's K/V, and read with the token's query. RACE state and attention work per current token are independent of prefix length for fixed sketch parameters. End-to-end compute still includes per-token projections, FFN and vocabulary head. Profile sampler readback separately from model compute. Begin with CPU greedy decode and a consistent tie break by token ID. Add temperature, top-k and top-p with stable sorting, deterministic per-sequence RNG, and tests for invalid requests and pathological logits. CPU sampler readback is acceptable initially for the last logits only. Evaluate a device sampler when sampling becomes a measured bottleneck.

The shared generation cursor checks EOS by verified ID and applies stop strings to generated text. It keeps only a proper suffix that could become a stop marker and emits stable text on UTF-8 character boundaries. A completed marker is omitted from text, while `generated_ids` includes its completing token and the committed cursor stays at the last consumed input. If generation ends naturally, the cursor flushes any incomplete marker. [Shared cursor](../../examples/race-language-model/src/inference.rs)

### 10.4 Worked position and state example

Use the actual prompt IDs `[BOS, 14, 29, 8, 41]` with chunk widths `2, 2, 1`. Test with at least two layers and hashes that differ by layer.

| Event | Q/K positions processed during the event | Logical tokens stored after event | Which logits are consumed |
|---|---|---:|---|
| First chunk | `0, 1` | 2 | No intermediate vocab projection required. |
| Second chunk | `2, 3` | 4 | No intermediate vocab projection required. |
| Final chunk | `4` | 5 | Position 4 predicts generated token `g0`. |
| First incremental call with `g0` | `5` | 6 | Position 5 predicts `g1`. |
| Second incremental call with `g1` | `6` | 7 | Position 6 predicts `g2`. |
| EOS sampled or generation ended | No new evaluation required for a closed request | Last committed position unchanged | Report stop reason and detach slot after work is safe to reclaim. |

Compare three paths: one-shot evaluation of the full token list, chunked prefill plus forced-token decode, and a series of one-token appends. Compare the layer states after positions 1, 3, and 4 and logits at positions 4, 5, and 6. Use teacher-forced token inputs for numerical comparisons so one sampling tie cannot change all later inputs. After logit parity passes, run seeded sampling/greedy generation as an integration test. Repeat for the exact cache adapter and for RepoBucketMean reference inference if that mode is exposed.

### 10.5 Position scaling and batching

`VerifiedRaceModel::append_batch` accepts an ordered list of stamped session chunks. It validates each lane, packs the active rows with right padding for one decoder traversal, and rotates each row's valid tokens from its own cursor. The existing causal readout carries each lane's A/U. Last-valid logits and A/U are materialized separately for each request after one packed validation, then active sessions are advanced together. Empty lanes return no logits and retain their exact state. One active lane uses ordinary `append` execution. The configured reference budget applies to the actual active batch width and row count. [Batch API](../../examples/race-language-model/src/cache.rs) · [RACEDEC030](DECISIONS.yaml)

`RotaryEncoding::apply` takes one `start: usize` and slices a precomputed frequency tensor. The mixed-position Flex route applies it to the valid span of each row inside the batched decoder, including a short row that reaches its own context limit. A native optimization can group compatible positions or use a per-row frequency gather. For longer deployments, bound the frequency storage separately and check equivalence at ordinary and large absolute positions. [Rotary encoding implementation](../../crates/burn-nn/src/modules/rope_encoding.rs)

`RequestScheduler` admits requests into a fixed slot array, allows one pending bounded chunk per slot, and scans queued slots in round-robin order. It groups compatible requests by their live model owner and the packed workspace limit. Start transfers sessions into one worker job. Finish verifies the scheduler, slot generation and dispatch lease before publishing each returned update. The lifecycle fixture pauses A, admits B at a different position, cancels A during the batch, then reuses its slot for C and compares the B/C batch with independent sessions. [Scheduler implementation and tests](../../examples/race-language-model/src/scheduler.rs) · [RACEDEC031](DECISIONS.yaml)

### 10.6 State changes and failures

Queued cancellation frees the slot. In-flight cancellation suppresses that request's result and retains its slot until the job returns or is discarded. Dropping an owned job or completion invalidates the affected requests and releases their slots for reclamation after the work-owned resources are gone. Healthy sessions from a failed batch retain their previous committed prefix and can explicitly requeue. Reload changes new admissions, while existing sessions retain their original verified model instance.

| Failure or event | Required behavior | Test |
|---|---|---|
| Wrong device, stale model identity, invalid token, or out-of-range position | Return an error before mutating any layer state. | Snapshot state and compare every layer and position before/after. |
| Failure partway through a decoder call | For the initial functional path, publish new cache handles only after all layers have produced valid results. For fused in-place paths, stage changes or invalidate the request on failure and replay from accepted tokens. | Inject a failure after the first layer and verify retry or correct invalidation by policy. |
| Asynchronous device fault after enqueue | Keep state and work tied to the submitting session generation. Check completion at the API/result boundary and release or recreate affected state on failure. Avoid synchronizing after each model layer. | Inject a late failure and ensure the session is not reused as if the step succeeded. |
| Cancelled or slow-streaming client | Stop admission of new work for that request, bound queued output, and hold the slot until its last event completes. | Cancel a queued and a running request, then assert safe slot reuse. |
| Cache reset/reuse | Zero both A and U, reset position and session nonce, and initialize a fresh sampler state. | The next request matches running on a newly allocated cache. |
| Branching or speculative decode | Stage from the accepted prefix and use immutable or copy-on-write buffers. Commit only accepted tokens. Treat subtractive rollback as a separate algorithm with drift/position tests. | Advance siblings differently and compare with independent canonical prefixes. |
| Hot reload | Attach new sessions to the new model. Let existing sessions retain their old model/config handle or terminate with explicit reload behavior. | A model rollout cannot silently pair old A/U with new planes or learned weights. |

### 10.7 Service adapter and runtime acceptance

The optional `service` feature adds a loopback HTTP adapter backed by the scheduler and one preloaded verified RACE model. `GET /health` reports readiness. `POST /generate` accepts a JSON prompt or token IDs, a positive token budget, optional seeded sampling, and optional stop strings. It returns a generation report or, with `stream: true`, SSE `delta` events and one terminal `done` or `error` event. Successful `done` carries the final text delta and full report. Axum bounds the body, the worker bounds ingress and admitted sessions, and each stream has its own bounded event channel.

~~~sh
cargo +stable run --release --offline --locked -p race-language-model --features service -- \
  serve --model target/race-demo-export --listen 127.0.0.1:3000
~~~

The worker reserves output capacity before queuing another model step. A full stream stays parked while other requests continue. Receiver closure cancels its request and the scheduler retains in-flight ownership until work returns. [Service adapter](../../examples/race-language-model/src/service.rs) · [Loopback verifier](../../race/scripts/race-f04-service-smoke.py) · [RACEDEC032](DECISIONS.yaml)

The context-64 CPU fixture used width 64, four heads, two layers and fixed PaperRatio with three tables and three planes per table. On the AMD EPYC 9V45 host with a four-CPU cgroup quota, the benchmark completed 216 HTTP 200 requests and emitted 2,568 tokens. It timed 24 rounds of each mix after one warm round. Event latencies start at the client and use complete SSE frames, including the terminal frame when it carries an emitted token. The four-way mixes report offered concurrency.

| Loopback mix | HTTP 200 / emitted tokens | First token p50 / p95 (ms) | Inter-token p50 / p95 (ms) | Finish p95 (ms) | Emitted tokens/s | Peak observed server VmHWM (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short solo | 24 / 192 | 0.388 / 0.614 | 0.095 / 0.150 | 1.399 | 6,956 | 8,364 |
| Heterogeneous four-way | 96 / 1,344 | 1.985 / 2.567 | 0.199 / 0.426 | 7.149 | 9,416 | 10,112 |
| Near-context four-way | 96 / 1,032 | 3.776 / 4.714 | 0.205 / 0.503 | 7.509 | 6,286 | 14,380 |

The separate in-process comparison used immediate D04 transfer from the same trained Exact export. Across prompt lengths 4, 16, 32 and 56, Exact median checked one-token latency ranged from 51.1 to 51.7 µs and RACE from 67.3 to 69.3 µs. The persistent logical payload was 65,536 bytes for Exact K/V and 13,056 bytes for RACE A/U. Server RSS includes model, workspace and allocator costs. Exact prefill projects every row and cached Flex attention composes over its full capacity, with possible copy-on-write during staging. The benchmark reports these reference paths on a small local fixture. [Measured YAML](evidence/RACEF05/FLEX_SERVING.yaml) · [Workload driver](../../race/scripts/race-f05-serving-bench.py) · [Comparator](../../examples/race-language-model/examples/race-cache-bench.rs) · [RACEDEC033](DECISIONS.yaml)

## 11. Kernel engineering details and capacity model

### Flex crossover and fit protocol

RACEI02 extends the matched training sweep to 64, 128, 256, 512, 1,024 and 2,048 positions. Exact, composed learned PaperRatio and native learned PaperRatio use the same two-lane training shape, geometry, masks, input IDs and optimizer. Record wall time, supervised tokens per second and the process RSS high-water mark in each fresh run. In separate runs, exercise adjacent shapes on either side of explicitly configured logical workspace limits. Record whether configuration validation or batched forward rejects the shape.

For cached inference, use Exact exports and immediate PaperRatio transfers at capacity boundaries from 64 through 2,048. The composed and native routes reuse each capacity's same verified RACE export. Use one active checked request at a time and time prefill plus four forced single-token appends. Each cache process runs two warmup sessions and 12 measured sessions for one route and shape. Read process RSS separately from logical K/V or A/U bytes and verify the rejected extra append after reaching capacity. Exact prefill returns every prompt row and scores over the configured cache capacity. RACE prefill returns the last row. Serving concurrency remains covered by F05. [RACEDEC043](DECISIONS.yaml)

#### Measured Flex crossover and fit

The training median changed order between Exact and native PaperRatio at the sampled 64- and 128-position shapes, and between Exact and composed PaperRatio at 512 and 1,024. The five measured AdamW updates per process give the following median full-step time and observed process peak RSS. Each timed RACE run used a 512 MiB logical workspace budget. [Training measurements and raw samples](evidence/RACEI02/FLEX_TRAINING.yaml)

| Positions | Exact ms / MiB | Composed PaperRatio ms / MiB | Native PaperRatio ms / MiB |
| ---: | ---: | ---: | ---: |
| 64 | 2.57 / 9.98 | 7.85 / 13.18 | 3.38 / 9.53 |
| 128 | 7.56 / 13.72 | 15.99 / 18.80 | 6.82 / 12.07 |
| 256 | 21.68 / 26.74 | 33.51 / 31.00 | 11.77 / 16.72 |
| 512 | 57.73 / 74.20 | 61.43 / 50.53 | 20.28 / 25.48 |
| 1,024 | 273.15 / 252.05 | 138.75 / 93.30 | 40.32 / 38.77 |
| 2,048 | 1,080.89 / 939.16 | 279.16 / 177.39 | 91.83 / 70.13 |

At 2,048 positions, Exact processed 3,517 supervised targets/s, composed PaperRatio 13,666 targets/s, and native PaperRatio 41,940 targets/s. The comparator uses masked Flex autodiff decomposition. It differs from the paper's GPU tiled baseline. The table reports sampled medians. The evidence also records p95, aggregate throughput and the composed/native loss comparison. [Training evidence](evidence/RACEI02/FLEX_TRAINING.yaml)

The separate workspace probes ran real masked batched forwards and caught typed `BudgetExceeded` errors between adjacent shapes. At 512 KiB, composed admitted 9 positions and rejected 10 at 549,760 estimated bytes. Native admitted 14 and rejected 15 at 528,116 bytes. At 16 MiB, composed admitted 312 and rejected 313 at 16,790,560 bytes. Native admitted 625. At 626 the batch-one composed configuration estimate reached 16,784,032 bytes and rejected the configuration before native execution. Each admitted probe returned finite logits. These bounds describe logical admission under the quoted settings. [Workspace evidence](evidence/RACEI02/FLEX_TRAINING.yaml)

The cache median prefill and checked one-token append measurements are in microseconds. Each row compares a matched transferred model pair at one capacity. [Cache measurements and raw samples](evidence/RACEI02/FLEX_CACHE.yaml)

| Capacity / prompt | Exact prefill / append | Composed PaperRatio prefill / append | Native PaperRatio prefill / append |
| ---: | ---: | ---: | ---: |
| 64 / 60 | 365.72 / 52.01 | 1,088.17 / 70.09 | 814.38 / 182.65 |
| 512 / 508 | 8,177.86 / 88.41 | 6,252.41 / 70.30 | 3,176.40 / 167.61 |
| 1,024 / 1,020 | 27,640.73 / 143.05 | 12,201.84 / 70.88 | 5,756.91 / 158.56 |
| 2,048 / 2,044 | 125,229.79 / 264.46 | 30,070.45 / 73.46 | 11,564.54 / 185.40 |
| 2,048 / 16 | 1,873.54 / 450.86 | 419.06 / 72.38 | 346.43 / 133.34 |

The near-capacity prefill median changed order between Exact and both PaperRatio routes at the sampled 64- and 512-capacity shapes. Composed PaperRatio had the lower append median of the two RACE routes at every shape. At the largest near-capacity shape, Exact, composed PaperRatio and native PaperRatio respectively recorded 97.52, 35.55 and 11.67 MiB observed peak RSS, with 14,914, 66,619 and 169,359 prefill tokens/s. The persistent logical cache was 2,097,152 bytes for Exact and 13,056 bytes for either RACE route. At each tested full capacity, every route rejected another token and preserved the cursor. Both RACE routes also preserved the append stamp and the complete A/U bits. The typed probes followed timing and RSS collection. [Cache evidence](evidence/RACEI02/FLEX_CACHE.yaml)

### 11.1 Flex path implementation order

#### Composed FP32 prefix scan

Composed PaperRatio and RepoBucketMean use Flex sums over the prefix axis for bucket mass and weighted values. RACEI05 distributes complete independent outer blocks across Rayon once an FP32 cumsum reaches the existing Flex dispatch threshold of 262,144 elements. The order of additions within each stream stays chronological. Width-one scans, single outer blocks, smaller tensors and builds without Rayon use the serial path. [Flex scan](../../crates/burn-flex/src/ops/cumulative.rs) · [Composed readout](../../examples/race-language-model/src/race/readout.rs)

Autodiff flips the input along the scan axis for its reverse prefix. When the view covers its full backing and its other nonsingleton strides match row-major order, the parallel scan reads the rows in reverse directly. Other views still materialize a contiguous input first. The serial implementation, prefix math and logical admission estimates are unchanged. [Decision ledger](DECISIONS.yaml) · [Autodiff cumsum](../../crates/burn-autodiff/src/ops/tensor.rs)

The same-feature CPU comparison reuses the masked training fixture at 64, 256, 1,024 and 2,048 positions. Its batch-two weighted-value tensor has 196,608 elements at 64 positions and reaches the Rayon threshold at 86 positions. The measured model step also covers the projections, assignment, loss, backward and optimizer. Treat runtime results as end-to-end results for those shapes. [CPU comparison driver](../../race/scripts/race-i05-cpu-scan.py)

Each build ran three fresh processes per width and contributed 15 measured optimizer steps. The baseline and patched builds reported identical per-step NLL and gradient counts. The repaired kernel cut median step time from 140.99 to 121.18 ms at 1,024 positions and from 297.37 to 262.30 ms at 2,048. Backward median improved at both widths while forward median increased. At 64 positions the pooled median was 8.01 versus 8.25 ms with mixed round-by-round timing. At 256 positions the median was 34.57 versus 34.11 ms, with aggregate throughput falling from 13,679 to 11,082 targets/s. Two long candidate samples contributed to that difference. [Paired measurements](evidence/RACEI05/FLEX_SCAN.yaml) · [Initial regression](evidence/RACEI05/INITIAL_FLEX_SCAN.yaml)

The `native-flex` feature exposes `race::native_flex_forward` for plain Flex FP32. It uses the existing fixed or learned PaperRatio or RepoBucketMean assignment pipeline. Each worker scans an independent batch/head stream in token order, using compact A/U as its running totals. A carried chunk adds the incoming state to the local prefix before readout and finalization. Native/U8 masks skip invalid rows before value accumulation. Checked Flex view bounds precede assignment execution, and strided readout inputs can be materialized within the native logical budget. The opted-in forward avoids expanded time-by-slot prefix arrays. [Native kernel](../../examples/race-language-model/src/race/native_flex.rs) · [RACEDEC034](DECISIONS.yaml)

With `native-flex,autodiff`, `race::native_flex_training_context` registers a Flex backward operation for the projected context. The assignment graph still differentiates the query, key, and learned scale using Burn operations. The backward pass saves exclusive A/U states at 16-token boundaries, replays the inclusive prefixes for one chunk at a time, and accumulates suffix adjoints in reverse. An invalid row passes the derivative suffix through without reading its value or upstream gradient. A valid PaperRatio row with zero overlap has zero local readout derivative, and its key and value can still receive gradients from later queries. [Autodiff registration](../../examples/race-language-model/src/race/native_flex_autodiff.rs) · [Backward kernel](../../examples/race-language-model/src/race/native_flex_backward.rs) · [RACEDEC035](DECISIONS.yaml)

`Decoder::forward_native_training` uses this context with the shared projection, RoPE, residual, FFN, and vocabulary paths. It requires a RACE decoder on Flex FP32 autodiff with Burn checkpointing disabled. Admission checks the native logical per-layer estimate for the submitted shape. Config validation retains its existing batch-one composed estimate at configured maximum positions. The default `Decoder::forward` and training commands continue to use the composed operator. The native workspace estimate includes logical assignment and readout buffers, worst-case layout materialization, and scratch for all batch/head streams. The estimate excludes the caller's model graph and allocator overhead, which the CPU benchmark measures at process scope. [Decoder entry point](../../examples/race-language-model/src/model.rs) · [Training memory requirement](IMPLEMENTATION_TRACKER.yaml)

The release fixtures observed a maximum absolute Q/K/V gradient error of `1.559e-7` against pinned FP64 finite differences and `4.584e-8` for learned theta. On the masked 21-token replay fixture, native and composed contexts matched exactly. The maximum Q/K/V gradient difference was `2.9802322e-8`, and the theta difference was `9.313226e-10`. A separate two-layer learned decoder test compared logits and gradients, checked frozen planes and output zeros on invalid rows, and exercised a native workspace cap below the composed estimate for the batch. [Combined release receipt](evidence/RACEG02/RACEG02-U1-c8d131ea09c1.yaml) · [Native and plain Flex release receipt](evidence/RACEG02/RACEG02-I1-10312007d158.yaml)

| Step | Files and work | Exit evidence |
|---|---|---|
| Prefix forward | In `race/native_flex.rs`, select valid contiguous input ranges and materialize strides as needed. Scan each independent batch/head stream and reuse the final A/U buffers for local prefix state. | Verify against composition and independent fixtures across readout modes, `T=1`, carried chunks, varied geometry, noncontiguous input, padding and malformed storage. |
| Autodiff wiring | In `race/native_flex_autodiff.rs`, select the tracked or untracked Burn path. Save input primitives with mode, visibility and replay metadata. Register gradients for Q/K assignment and V parents as applicable. | Match scalar fixtures and verify partial tracking and all-untracked cases. |
| Replay and backward | In `race/native_flex_backward.rs`, checkpoint A/U at chunk boundaries, replay one chunk for query gradients, and carry derivative suffixes to the preceding chunk. Process independent batch/head streams with Rayon. | Check parity across an uneven chunk end, masked and all-invalid rows, and zero-overlap behavior. Compare measured peak memory and runtime against the composed path separately in RACEG03. |
| Inference update | Implement a separate append-and-read operation taking old summaries and new projected assignments/values. Start functional and batch over independent heads. Use a dedicated one-token path if profiling calls for it. | Full/prefix/append parity and state reuse tests. Memory remains fixed with context for one-token calls. |
| Layout tuning | Try value-contiguous tables and reusable per-worker aligned state, compare per-table reductions and streaming memory bandwidth across thread counts. Keep the preferred layout and a conversion count in benchmark output. | A repeatable advantage on specified workloads with measured short-context overhead. |

An inference-cache dtype is a separate capability from the training operator. If BF16 Q/K/V is added, specify projection dtype, probability dtype, accumulator dtype and output cast point. Require FP32 comparison for logits and gradients and test underflow/overflow at learned scale boundaries. A fully finite input may still produce near-zero overlap at very sharp scales; check the denominator policy or add a separately versioned numeric variant before claiming stable long-context use.

#### CPU training measurements

The G03 benchmark runs Exact, composed learned PaperRatio and native learned PaperRatio through the same two-layer Flex FP32 decoder and default AdamW at a learning rate of 0.001. It holds the shared weight seed at 42 and RACE plane seed at 99. Each batch has two paired windows with deterministic token IDs, a shared validity mask pattern, and 120, 480 or 1,920 supervised tokens at sequence lengths 64, 256 or 1,024. Masked Exact uses Burn's autodiff decomposition. Each route and length starts a fresh process, runs two optimizer warmup updates, then collects five measured updates. [Benchmark example](../../examples/race-language-model/examples/race-train-bench.rs) · [Measurement driver](../../race/scripts/race-g03-training-bench.py) · [RACEDEC036](DECISIONS.yaml)

The phase timers cover decoder logits and masked next-token NLL, backward and collecting parameter gradients, and AdamW. Full-step time includes checking and reading the finite loss. The dedicated benchmark uses checked collation and omits the ordinary training entry point's separate mask/count and finite-gradient scans. The driver preserves two Linux process `VmHWM` readings and compares their maximum in bytes. Observed RSS includes startup, warmup, models, allocator and workspaces. Native and composed loss comparisons check numerical agreement for these workloads. Phase I measures held-out quality separately.

| Context | Exact p50 step / RSS | Composed PaperRatio p50 step / RSS | Native PaperRatio p50 step / RSS |
|---:|---:|---:|---:|
| 64 | 2.48 ms / 9.93 MiB | 7.86 ms / 13.06 MiB | 6.54 ms / 9.32 MiB |
| 256 | 21.35 ms / 26.71 MiB | 34.41 ms / 30.90 MiB | 11.69 ms / 16.74 MiB |
| 1,024 | 274.84 ms / 251.80 MiB | 139.78 ms / 93.07 MiB | 40.41 ms / 38.84 MiB |

On four effective AMD EPYC 9V45 CPU workers, native PaperRatio reached 47,069 supervised tokens/s at 1,024 positions, compared with 13,287 for composed PaperRatio and 6,608 for Exact. The largest measured native/composed mean NLL difference was `7.153e-7`. Exact had the fastest 64-position result, and the native p95 step time of 13.05 ms there exceeded the composed p95 of 7.92 ms. The report includes raw timings, p50/p95 by phase, both RSS readings and the checked inputs. This is one run per route and shape. RACEI02 covers broader crossover and fit limits. [Measured YAML](evidence/RACEG03/FLEX_TRAINING.yaml) · [Release receipt](evidence/RACEG03/RACEG03-I1-98a34dabd14c.yaml)

### 11.2 CubeCL schedule and lowering

G04 selects the direct CubeCL CPU FP32 projected training context under `native-cubecl-cpu`. `race::cubecl_cpu_training_context` keeps the shared query and key assignment graph and registers a custom backward node for the two assignments and values. It checks the physical runtime, dtype, layout bounds, checkpointing strategy and logical workspace before kernel launch. Optional Bool U8 or U32 validity becomes a contiguous FP32 mask on the selected runtime. Q/K/V, scratch, context and gradients use CubeCL buffers. The entry point accepts plain CPU tensors and CPU autodiff with Burn checkpointing disabled. [CPU boundary](../../examples/race-language-model/src/race/cubecl_cpu.rs) · [RACEDEC037](DECISIONS.yaml)

The CPU schedule maps independent batch/head streams to absolute unit positions. Its cube width uses the available runtime units up to the stream count, and spill lanes exit before accessing data. The forward walks tokens in order and reuses one packed A/U state per stream. Backward checkpoints the exclusive state at 16-token intervals, replays one chunk's inclusive prefixes, and distributes the reverse suffix to earlier keys and values. Both kernels use FP32 and skip masked input rows before reading their values. The 32-bit flattened index cap and the logical byte budget guard allocation. G04 exposes projected context training. Decoder training and generation use the verified Flex routes in this branch. [Prefix kernel](../../examples/race-language-model/src/race/cubecl_cpu/forward.rs) · [Replay kernel](../../examples/race-language-model/src/race/cubecl_cpu/backward.rs)

The pinned CubeCL 0.12.0-pre.2 CPU backend links Tracel LLVM 23.1.0-4. The upstream bundle installer checks the archive and the extracted file tree. The Cloud run kept the installed bundle under the task data directory and pinned CPUs 0 through 3 for runtime tests. [Pinned LLVM asset](https://github.com/tracel-ai/tracel-llvm/releases/tag/v23.1.0-4)

The six-stream release parity fixture exercised both cube groups, an all-masked batch, a hole and suffix padding, and transposed input and mask layouts. Across fixed and learned PaperRatio and RepoBucketMean, maximum absolute differences from the composed Flex reference were `2.384e-7` for context and `8.941e-8` for Q/K/V gradients. The learned theta difference was `5.960e-8`. The separate 17-token raw fixture checked exact suffix gradients across a masked chunk boundary. The checked workspace threshold was 92,792 logical bytes for the 21-token fixture. A real Flex key among CubeCL CPU tensors returned `DeviceMismatch` at both operator entry points. The linked Fusion build returned `UnsupportedCubeclCpuDevice` for the native training call. [CPU evidence](evidence/RACEG04/CUBECL_CPU.yaml) · [RACEDEF002](DEFECTS.yaml)

1. Lower a reference-visible logical shape into a target kernel layout with explicit strides or a contiguous preparation pass. Compile-time parameters can include tile widths for bucket and value dimensions. Runtime parameters include batch, heads, sequence lengths, valid ranges, device capabilities and mode.
2. Produce partial mass/value totals per `(batch, head, chunk, bucket/value tile)`. Exclusive-scan them along the chunk axis so readout sees the state before its chunk. Prefer owner-based accumulation or hierarchical reduction to reduce atomics; record order and dtype in reproducibility tests.
3. Within each chunk, replay the inclusive prefix and collect the token readout contributions. PaperRatio reads global numerator and denominator and divides after combining partials. RepoBucketMean has a per-bucket divide before sum and requires its own reference parity. For cache-prefill mode, materialize the final A/U state using existing totals before leaving the device execution.
4. For backward, compute local readout adjoints by replaying forward chunks, scan the totals in reverse for incoming suffix gradients, and distribute results to the query/key assignment and value tensors. Preserve gradient contributions to shared inputs, including reuse of one value across buckets. Benchmark checkpoint storage vs recomputation.
5. Put only backend-neutral capability checks and shapes in the example wrapper. Restrict initial launch to the CubeCL runtime and hardware exercised. Add device tests for CPU/CUDA, odd shape tilings or padding, fused/unfused parity where available, and bounded reference fallback only with the same semantic mode.
6. Add separate cache decode kernels with in-flight ordering that the model runtime can track. The native one-token path should keep A/U and current token tensors on the device. Verify no repeated host transfer of summaries or full model state. A performance sample should include model forward, sampler and the actual output event boundary.

For typical scratch accounting, count two FP32 assignment arrays at `8BHTS` bytes, one final context at `4BHTDv`, boundary A/U at `4BH ceil(T/C) S(Dv+1)`, and the per-active-worker replay scratch and output gradients. At `B=1,H=8,T=8192,S=24,Dv=64,C=128`, those first three terms are approximately 12 MiB, 16 MiB and 3.05 MiB. This is a partial storage budget. Measure the actual peak with autograd saves, temporary conversions and each backend's allocator. Inference A/U is independent of `T`, while the model's RoPE storage, tokenizer/prompt, accumulated output, and prefill workspace may grow separately.

### 11.3 Engine compatibility progression

The Flex `generate` and `serve` commands accept `--readout composed`, `--readout native-flex`, or `--readout auto`. The default is composed. Auto chooses native Flex when the build includes `native-flex` and composed Flex otherwise. Each verified live model keeps one readout and the attention profile from its export. An explicit native request on the ordinary Flex build returns `NativeFlexUnavailable`. Artifact verification, request admission and computation errors propagate from the selected route. [Capability matrix](evidence/RACEH03/CAPABILITIES.yaml) · [RACEDEC040](DECISIONS.yaml)

Fresh processes with and without `native-flex` produced matching CLI reports on fixed PaperRatio, learned PaperRatio and RepoBucketMean exports. Learned PaperRatio loopback JSON and SSE matched the CLI for greedy and seeded requests and the cross-token stop fixture. The packed boundary test distinguishes actual native selection from composed fallback, and both builds rejected changed tokenizer bytes in Auto. [Dispatch smoke and release receipt](evidence/RACEH03/RACEH03-I1-3f3be7270e61.yaml)

RACEH04 qualification found no exposed GPU. The verified RACE and Exact caches both require plain Flex FP32. Qualify a real GPU and check prefill and decode parity for both algorithms on it before measuring matched latency, throughput, cache and workspace. Reuse the F05 workload design for any GPU batching claim. Model-quality evaluation proceeds with the verified CPU training and bundle routes. [Hardware qualification](evidence/RACEH04/HARDWARE.yaml)

#### CUDA projected implementation

`native-cubecl-cuda` gates the source of a direct plain FP32 CUDA operator for projected inputs. The checked boundary reuses the v1 assignment path, validates one device, mask storage, carried summaries and logical workspace, and bounds the backing and launch indexes for the initial U32 route. Each CUDA unit owns one batch/head stream and writes fresh context and compact A/U. The ordered local scan inserts valid updates before the query readout and merges prior state into the local prefix. Without a valid update, it copies the carried bits directly. [Host boundary](../../examples/race-language-model/src/race/cubecl_cuda.rs) · [CUDA kernel](../../examples/race-language-model/src/race/cubecl_cuda/forward.rs)

Deferred fixtures cover the three attention profiles, U8 and U32 masks, strided poisoned input, irregular chunks, cancellation-sensitive carry, bitwise all-invalid state and typed shape and budget limits. The one-unit-per-stream schedule is a correctness baseline for later GPU profiling. CUDA compilation, device execution and measurements are deferred. [Deferred tests](../../examples/race-language-model/src/race/cubecl_cuda/tests.rs) · [GPU source evidence](evidence/RACEJ01/CUDA_SOURCE.yaml)

#### CUDA single-request cache source

With `flex,native-cubecl-cuda`, `VerifiedRaceModel::load_cuda` verifies the native RACE export on Flex and retains the original manifest, tokenizer and run configuration. It checks the carried one-token workspace and CUDA index, then discovers the requested device before moving the model parameters and rotary tensors. The live handle exposes the selected device and keeps the projected CUDA readout for its lifetime. [Loader and admission](../../examples/race-language-model/src/cache.rs) · [Decoder dispatch](../../examples/race-language-model/src/model.rs)

The existing session path handles prefill, chunked append, one-token decode and reset. It validates positions, owner and stamp, keeps candidate summaries private, and checks logits and summaries for finite values before committing. A batch with two active CUDA requests returns a typed error before packing. Deferred fixtures compare all three RACE profiles against Flex and exercise ownership, capacity, reset, rollback, index discovery and rolling-summary limits. [Deferred cache tests](../../examples/race-language-model/src/cache/cuda_tests.rs) · [Cache source evidence](evidence/RACEJ02/CUDA_CACHE_SOURCE.yaml)

#### CUDA generation source

`generate --cuda-device <INDEX>` and `generate_model_bundle_cuda` select the single-request CUDA handle explicitly. The CLI rejects an explicit Flex `--readout` with that option. A CPU build reports the missing CUDA feature before reading the bundle. Both routes validate sampling settings first and share tokenizer handling, one-shot prefill, host sampling, token decode and the generation report. Device-to-host logits and the finite-state barrier remain per-step costs to measure on CUDA. The HTTP service uses its existing Flex readouts. [Generation source](../../examples/race-language-model/src/inference.rs) · [Generation source evidence](evidence/RACEJ03/CUDA_GENERATION_SOURCE.yaml)

#### Exact CUDA comparator source

The Exact CUDA loader verifies the same native export contract and discovers the requested device before decoder transfer. Each cache session keeps fixed-capacity K/V and a checked position. Append uses Burn's cached attention with bottom-right alignment and the post-write length. The existing finite-state check gates commit. Sharing the committed K/V through that check can copy full capacity during an append. [Exact cache](../../examples/race-language-model/src/exact_cache.rs) · [Burn cached attention](../../crates/burn-backend/src/backend/ops/modules/attention.rs)

The original Exact all-row append supports scoring and parity. The comparison route takes the final hidden row before final normalization and vocabulary projection, matching the RACE generation output contract while processing the complete prompt in each decoder layer. The current CUDA feature selection uses the decomposed Exact attention strategy. GPU measurements must identify the actual strategy and record host and device memory separately. [Decoder source](../../examples/race-language-model/src/model.rs) · [CubeCL attention strategy](../../crates/burn-cubecl/src/kernel/attention/base.rs)

#### Matched last-row comparison

The explicit matched comparator loads related Exact and RACE exports on one selected device. Both routes see the same BOS-led prompt and forced token IDs, project the same number of logit rows, and reach the same checked final position. Each trial opens a new session and settles device work before timing prefill. Per-call timings run through the finite-checked return. The older positional and isolated commands preserve their report contracts. [Comparator source](../../examples/race-language-model/examples/race-cache-bench.rs)

The report attributes logical K/V or A/U cache bytes to each route. Process high-water memory and device allocator snapshots apply to both models in the process. A device qualification run still needs route-specific runtime strategy evidence when autotuning is enabled and independent peak and workspace measurements. [GPU qualification](evidence/RACEH04/HARDWARE.yaml)

Start with direct dispatch plus the Flex/autodiff route. Add CubeCL/CUDA inference and training as distinct tested rows. Bring up fusion after output metadata, option typing, ordering and alias semantics are verified. Consider joining native hash assignment and aggregation after a profile shows intermediate memory or launches dominate. Keep the compositional operator available for moderate-size reference validation. Evaluate further routes one at a time with capability tests for each claimed decorator. The existing causal exact backend and its admission path serve as a baseline, including a decomposed exact configuration when required by masks. [Burn CubeCL attention base](../../crates/burn-cubecl/src/kernel/attention/base.rs) · [Custom CubeCL example](../../examples/custom-cubecl-kernel/src/lib.rs) · [Contributor backend guide](../../contributor-book/src/project-architecture/backend.md)

## 12. Delivery sequence, evidence and go/no-go points

Stages below are ordered by dependencies. The cache correctness work can proceed after stable operator and model contracts, before performance kernel work.

| Change | Main deliverable | Predecessor | Required evidence to advance |
|---|---|---|---|
| A. Spec and fixtures | Versioned mode contract and independent fixture inputs/outputs. Check paper ratio, author parity, validity and chunk behavior. | This design | Fixture generator and source commits documented. The explicit pairwise bucket-overlap oracle agrees with the PaperRatio scan. The separate exact angular oracle measures approximation error. Finite differences cover Q/K assignment, V, and beta once implemented at the original inputs. |
| B. Reference operator | Burn Flex implementation using ordinary tensor operations. Add loss/gradient tests and clear capability errors. | A | CPU test suite passes expected shape/dtype and masked-prefix cases. Validate layout and padding leakage boundaries. |
| C. Runnable training | New package with model, tokenizer/data fixture, shared exact strategy, CLI and metrics. | B | One real training/eval run in exact and PaperRatio modes with matched inputs and recorded loss curves. Confirm frozen planes and an optimizer update. |
| D. Reproducible bundle | Epoch checkpoint, safe export, validated load and weight initialization procedure. | C | Deterministic checkpoint/resume evidence including next step and logits. Fresh inference process can load the bundle. |
| E. Correct cached inference | Single-request prefill, chunked append, decode, sampler and CLI. | B, C, D | Layer summary and logits parity for every tested position, set of public validation errors and successful local sample generation. Fixed size summary state. |
| F. Flexible shape and scheduler support | Mixed-length batching, request isolation, verified exact cached comparator and service adapter. | E | Individual versus batched logits agree, position bound/error tests pass, cancellation/reload/slot reuse survive integration tests. |
| G. Streaming training kernels | Native Flex forward/autodiff and chunked backward, followed by CUDA if justified. | A, B, C | Route-by-route numeric parity plus measured lower peak memory. Compare forward+backward and end-to-end model performance against optimized exact. |
| H. Efficient GPU inference and optimization | Native prefill and decode, backend fallback policy, stable workspaces and applicable batching. | E, G or equivalent kernel capability | Re-run cache parity on GPU and report first-token/inter-token latency, throughput and memory under realistic request mixtures. |
| I. Quality and expansion decision | Matched-budget comparison, long-context evaluation, go/no-go for additional model families and backend support. | C–H as applicable to claims | Document hardware, fit limits, quality gap, supported combinations, reproducible benchmarks and unresolved issues for each target. |

Use the example package's Flex, formatting, Clippy and offline integration checks in every change. Run the current shared exact tensor/autodiff suite after each change that touches common code. Extend backend tests only where a shared public contract is introduced. Native CUDA parity belongs in a hardware-enabled CI job and is conditional on the CUDA feature. Keep worker-only or unsupported hardware outcomes visible rather than reporting them as passing.

### Run the first-delivery example

Use the [release handoff](release.md) for the full sequence through two training epochs, verified model export, generation and loopback serving. The shorter example below shows the first-delivery commands.

Run these commands from the repository root with fresh output directories. The fixture is a small whitespace vocabulary. `train-epochs` uses the default PaperRatio configuration and publishes a resumable checkpoint, and `export-model` publishes the model-only input to plain Flex generation.

~~~sh
cargo +stable run --release --offline --locked -p race-language-model --features flex -- \
  prepare-data --input examples/race-language-model/fixtures/documents.jsonl \
  --tokenizer examples/race-language-model/fixtures/tokenizer.json \
  --output target/race-demo-data --window 4 --seed 17
cargo +stable run --release --offline --locked -p race-language-model --features flex,autodiff -- \
  train-epochs --data target/race-demo-data/manifest.json --epochs 1 \
  --batch-size 8 --accumulation-steps 4 --save target/race-demo-checkpoint
cargo +stable run --release --offline --locked -p race-language-model --features flex,autodiff -- \
  export-model --checkpoint target/race-demo-checkpoint --output target/race-demo-export
cargo +stable run --release --offline --locked -p race-language-model --features flex -- \
  generate --model target/race-demo-export --prompt "red blue" --max-new-tokens 8 --greedy
~~~

`train-smoke` measures held-out loss before and after a fixed number of updates. The generation verifier compares each tested cached greedy result to an ordinary full-prefix baseline from the same export. F05 and I02 report the Exact cache comparison and runtime measurements. [Training fixture](../../race/scripts/race-c06-matched-smoke.py) · [Generation verifier](../../race/scripts/race-e05-generate-smoke.py) · [Serving evidence](evidence/RACEF05/FLEX_SERVING.yaml) · [Cache evidence](evidence/RACEI02/FLEX_CACHE.yaml)

## Review verification

- The branch's existing Flex suites completed with 1,951 tensor and 748 autodiff tests passed, 20 ignored and zero failures.
- An independent small scalar check compared the two equations with full and chunked evaluation, finite-differenced the prefix backward in both modes, and checked the factored corner distribution against explicit softmax.
- These checks record the original design verification. The release handoff links the current implementation, training, cache and service checks. [Release handoff](release.md)
