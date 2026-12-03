# Adapting Burn for RACE with Minimal Pipeline Impact

**Purpose:** design analysis only. No implementation changes are included.

**Burn snapshot reviewed:** v0.23.0-pre.2, source commit cc3a1d4052fc72ee96dfb9664530c837cca7a88b; analysis branch dev/01_race.

**RACE snapshot reviewed:** sahiljoshi515/RACE_Attention commit 87219986b515ad77a865709186c8888f9a7a17b3; paper arXiv 2510.04008v5.

## 1. Executive answer

Yes. Burn can host RACE with little impact on the LLM pipeline if RACE replaces only the attention computation between Q/K/V preparation and the attention output projection. Tokenization, batching, embeddings, position handling, residuals, feed-forward layers, loss, optimizer, and most of the training flow can remain unchanged.

The least disruptive design is a separate model-level RACE attention module or strategy, selected by model configuration. Leave Burn's exact MultiHeadAttention and low-level Tensor::attention behavior unchanged. Start with a tensor-composed RACE reference in the application/model crate. Add an optimized backend extension only after the math and interface are fixed.

There are two important qualifications:

1. **Framework work is not zero.** Burn's stock high-level MHA owns projections and attention together. A model using it cannot replace only the internal attention calculation without a seam in that model block. For a custom LLM block, add that seam locally; avoid changing Burn core first.
2. **The easiest prototype is not the final long-context implementation.** Current RACE CPU training code materializes bucket-expanded values and prefix means. A tensor-composed Burn reference will also create sequence-sized intermediates. Long-context CPU training needs a streaming forward/backward implementation.

## 2. Meaning of “minimal impact”

| Meaning | What should stay stable | What must change |
|---|---|---|
| Model pipeline | Input tokens, embedding, normalization order, Q/K/V projection weights, RoPE, output projection, residual path, MLP, loss and optimizer | The function that computes the attention context |
| Burn public APIs | Existing exact MHA and Tensor::attention contracts | A separately named RACE module or extension |
| Checkpoints | Existing non-attention model weights; Q/K/V/O weights when shapes and layouts match | RACE planes/configuration and possibly an explicit mapping for attention parameter names |
| Training behavior | Batching, shifted targets, cross-entropy, optimizer, scheduler and checkpoint orchestration | Attention outputs and gradients; possibly the attention-dropout policy |
| Inference behavior | Model token loop and sampler can stay at application level | RACE needs a compatible full-context call; efficient decode additionally needs a new summary cache |
| Runtime support | Public model code can remain backend-generic | A custom kernel must be implemented and registered for every backend/decorator route it claims to support |

“Minimal pipeline impact” does **not** mean identical outputs, checkpoint equivalence, mask compatibility, or a guaranteed speedup. RACE changes the attention function and therefore the learned model behavior.

## 3. Recommended insertion point

The desired boundary is the context calculation. The surrounding decoder block can remain unchanged:

```mermaid
flowchart TD
    X["Hidden state x"] --> Norm["Existing attention normalization"]
    Norm --> QKV["Existing Q/K/V projections"]
    QKV --> Pos["Existing RoPE or position transform"]
    Pos --> Choice{"Attention strategy"}
    Choice --> Exact["Burn exact attention"]
    Choice --> Race["RACE context calculation"]
    Exact --> Context["Per-head context"]
    Race --> Context
    Context --> Out["Existing output projection"]
    Out --> Residual["Existing residual, MLP and next block"]
```

The RACE module should take already projected and position-processed Q/K/V, plus only supported visibility metadata, and return a context tensor with the same head layout expected by the existing output projection. It should not construct an \(N\times N\) attention-weight tensor.

### Where the stock Burn modules create friction

Burn has two distinct exact-attention surfaces:

- burn-nn MultiHeadAttention owns the learned projections and composes score, softmax and value operations. Its usual call returns context and dense attention weights.
- Tensor::attention is a lower-level exact primitive with backend dispatch and options such as GQA, masks, bias, causal alignment, windows and K/V cache. It does not mean “any attention algorithm.”

RACE should not be substituted by silently changing the math behind Tensor::attention: that would alter an exact operator's contract and would still leave the high-level projection/dropout/weights behavior unresolved. Nor can an application simply select a new backend for stock MHA if MHA still constructs exact scores.

For a project-owned LLM, the smallest safe change is one of these:

| Model situation | Smallest reasonable change | Cost / caveat |
|---|---|---|
| Project owns its decoder block and Q/K/V projections | Add an attention strategy at the call that turns Q/K/V into context. Keep all later block code as is. | Lowest disruption and easiest to test. |
| Project uses Burn MultiHeadAttention directly | Add a parallel RaceMultiHeadAttention module with matching projection dimensions and output shape, then select it when building the block. | Some module plumbing is duplicated. Copy/map Q/K/V/O weights deliberately; stock MHA's internal attend path is not a custom-op hook. |
| Many models need swappable attention | Refactor a project-owned attention interface or block to accept an attention implementation. | More up-front abstraction; still does not require changing Burn's exact-attention API. |
| Burn core should officially expose RACE | Propose a separate named primitive/module after semantics and backend behavior are established. | Highest framework and compatibility cost; not needed for a first experiment. |

Use the first or second row depending on where the current model owns its projections. Keep this adapter in the model/application crate.

## 4. RACE computation behind the boundary

For one head, \(Q,K,V\in\mathbb{R}^{N\times d_h}\). For table \(\ell\), draw or checkpoint a projection \(W^{(\ell)}\), with \(P\) hyperplanes and \(R=2^P\) corner labels \(v_r\in\{-1,+1\}^P\). The paper's differentiable feature is

$$
\phi_r^{(\ell)}(x)=\operatorname{softmax}_{r}\!\left(\beta\,\tanh(W^{(\ell)}x)^\top v_r\right).
$$

Key assignments form per-bucket mass and value sums. In causal mode, these are prefix sums:

$$
A^{(\ell)}_{t,r}=\sum_{u\le t}\phi_r^{(\ell)}(k_u),\qquad
B^{(\ell)}_{t,r,:}=\sum_{u\le t}\phi_r^{(\ell)}(k_u)v_u^\top.
$$

The query assignments read the summaries. This returns a context to the same output-projection stage used after exact attention. It does not replace projections, RoPE, residuals, MLP, vocabulary logits or sampling.

### The semantic choice that must be frozen first

There are two different output definitions in the source materials.

**PaperRatio** combines weighted value sums and key mass, then divides once per query:

$$
n_t=\sum_s p^Q_{t,s}B_{t,s},\qquad
d_t=\sum_s p^Q_{t,s}A_{t,s},\qquad
o_t=\frac{n_t}{d_t},
$$

where \(s\) indexes table and bucket.

**RepoBucketMean** first divides within each bucket, then sums the query-weighted bucket means:

$$
E_{t,s,:}=\frac{B_{t,s,:}}{A_{t,s}+\epsilon},\qquad
\widetilde{o}_t=\sum_s p^Q_{t,s}E_{t,s,:}.
$$

These are not generally equivalent. With one table, query masses \((0.5,0.5)\), key masses \((10,1)\), and bucket means \((0,10)\), RepoBucketMean yields \(5\); PaperRatio yields \(5/5.5\approx0.909\). Existing RACE CPU/CUDA parity tests compare against the repository reference; they do not prove parity with the paper equation.

**Recommendation:** implement and test both definitions as small reference modes before choosing one for training. Label saved runs/checkpoints with the selected mode. Do not call RepoBucketMean “paper-faithful,” and do not attach the paper's theorem to RepoBucketMean without a separate proof.

### Assignments, normalization and randomness

| Detail | Paper | Current RACE paths reviewed | Burn design consequence |
|---|---|---|---|
| Assignment scale | Trainable \(\beta\) appears in the feature definition and experiments. | Causal race_common.py and misc/race.py use fixed post-tanh scaling by \(1/\sqrt{d_h}\); some other scripts learn positive temperature \(\tau\), equivalent to \(\beta=1/\tau\). | Expose the parameterization explicitly. Do not call every dimension scale “temperature.” |
| Q/K norm | The theorem proof setup assumes unit-L2 Q and K, in addition to other normalization/conditioning requirements. | Nanochat RMS-normalizes Q/K and applies a 1.2 scale, not unit-L2 normalization; smaller LM/ViT paths pass projected Q/K. | Record whether Q/K are unit-normalized. Treat theorem applicability as unresolved until assumptions match or a result is proved. |
| Random planes | Independent random tables reduce estimator variance. | Planes/prototypes are module buffers; paths and seeds vary across experiments. | Save planes in model state or make seed derivation deterministic and checkpointed. |
| Extra ensemble \(M\) | Not a paper parameter. | Some code paths add \(M\); share_planes=true repeats the same planes and inputs. | Shared copies are not independent sketches; avoid redundant work or make independence explicit. |

The angular target is invariant to rescaling Q/K, but finite-temperature soft assignments depend on the magnitude of \(\tanh(Wx)\). Q/K normalization is therefore part of the model's attention contract, not incidental preprocessing.

## 5. Feature compatibility: start narrow

RACE's summary state naturally represents full-prefix visibility. Exact attention's mask features do not automatically carry over.

| Feature | Exact Burn path | RACE status / design | Initial integration recommendation |
|---|---|---|---|
| Causal self-attention | Supported by exact paths. | Prefix mass/value summaries implement causal visibility. | First target. |
| Ordinary MHA | Supported. | Current nanochat requires query-head count equal to K/V-head count. | First target; fix layout and projection mapping. |
| Padding masks | Exact attention can mask keys. | Invalid padded keys must contribute zero mass/value. | Support valid lengths or key-validity gating before supporting packing. |
| Packed sequences | Exact masks can express boundaries. | Prefix state must reset at every segment boundary. | Defer until reset semantics are tested. |
| GQA/MQA | Low-level exact attention maps query heads to fewer K/V heads. | Current nanochat path asserts ordinary MHA. Shared RACE summaries require a consistent plane/head mapping. | Defer; define if summaries are per KV head and how query heads share planes. |
| Sliding window | Exact primitive has a window option. | Current RACE chat path ignores the configured window; a global prefix retains expired keys. | Defer or implement subtractable/ring summaries with separate correctness tests. |
| Arbitrary masks and cross-attention | Exact path supports richer masks/unequal query-key lengths. | One running summary cannot represent arbitrary per-query visibility. | Defer; use exact attention for unsupported patterns if the model contract allows. |
| Additive bias / ALiBi | Exact primitive accepts bias. | Not represented by current bucket summaries. | Defer until a feature-compatible formulation exists. |
| Attention-weight dropout | High-level MHA drops exact per-key weights. | RACE does not produce those weights; output/block dropout is not mathematically identical. | Specify RACE training behavior; preserve block dropout only when it is independent of attention-weight dropout. |
| Dense attention weights | High-level MHA can return them. | Constructing them would restore \(N^2\) storage. | Return context and optional bounded diagnostics, not dense weights. |
| Dtypes | Burn support depends on backend/op. | Reviewed RACE causal CPU/CUDA kernels require FP32; nanochat casts Q/K/V to FP32. | Start FP32; add lower precision only after numerical and quality comparisons. |

An initial RACE mode should state its supported subset in configuration and documentation. Unsupported masks must not be silently ignored.

## 6. Training flow and memory

Training can retain the existing outer sequence: data batch → model forward → shifted cross-entropy → backward → optimizer update. RACE replaces the attention output and adds gradients through feature projection, tanh, corner softmax, prefix mass and prefix weighted-value sums. Loss, target shifting, optimizer, scheduler and checkpoint orchestration need not change.

For a tensor-composed reference, ordinary Burn autodiff can differentiate constituent operations. This is the easiest semantic prototype, but causal prefix tensors have sequence-sized storage on the order of \(O(MBHLNRd_h)\). In the reviewed RACE CPU wrapper, both a bucket-expanded value tensor and prefix means of that scale are materialized and saved for backward. This memory profile does not support the paper's largest context claims by itself.

An optimized training op needs a fused/streaming forward and a matching backward. Since \(A,B\) are prefix sums, key-side gradients collect contributions from later query positions; a reverse/suffix scan is natural. Backward must also propagate through query/key soft assignments to Q/K and through their projections. Derivatives differ between PaperRatio and RepoBucketMean, so one kernel cannot claim both modes without mode-specific math and tests.

| Training stage | Minimal prototype | Long-context implementation requirement |
|---|---|---|
| Forward | Burn tensor composition for projections, tanh, corner softmax, prefix statistics and readout | Fused hashing/aggregation; tiled or chunked prefix scan; avoid retaining all bucket-prefix values where possible |
| Autodiff | Burn reverse-mode autodiff through primitive tensors | Custom backward/recomputation or bounded workspace; reverse scans for key contributions |
| Precision | FP32 reference and gradient checks | Accumulation policy and tolerance study before BF16/FP16 storage or compute |
| Checkpoint | Save Q/K/V/O parameters, RACE configuration and random planes | Versioned state format and deterministic continuation after resume |
| Model objective | Existing next-token loss and optimizer | Same data/token budget/seeds as exact-attention baseline for quality claims |

The repository CUDA implementation is a scheduling reference—chunk partial sums, scans of chunk offsets, token readout, and reverse-scan backward—not a Burn kernel to copy unchanged. It uses FP32 and floating-point atomic accumulation, so cross-device bitwise determinism is not guaranteed.

## 7. Inference and cache strategy

For a first integration, RACE can compute full causal prefixes on each forward call. That provides a functional model path but not efficient incremental decode. The reviewed nanochat integration rejects a KV cache and recomputes the prefix during generation.

An incremental RACE cache is separate from Burn's raw K/V cache. For each layer/table/bucket, it stores key mass and weighted-value sum:

$$
A^{(\ell)}_r\in\mathbb{R},\qquad
B^{(\ell)}_{r,:}\in\mathbb{R}^{d_h}.
$$

Appending one token updates the state using its key assignment and value. A new query reads the updated summaries with the same selected PaperRatio or RepoBucketMean semantics as training. For ordinary MHA, state is approximately \(O(MBHLRd_h)\) per layer and fixed with respect to context length. GQA requires a deliberate plane/head-sharing rule before state can be shared across query heads.

The cache lifecycle needs explicit handling for prompt prefill, sequence reset, batch-slot reuse, cloning/beam branching, serialization, and position tracking. Burn's exact KV-cache API does not make RACE cache-compatible.

```mermaid
flowchart TD
    Prompt["Prompt tokens"] --> Prefill["RACE causal prefill"]
    Prefill --> State["Per-layer A/B summary state"]
    State --> Query["Next-token query and assignment"]
    Query --> Read["Read context; continue model forward"]
    Read --> Select["Sampler selects next token"]
    Select --> Update["Append token and update each layer state"]
    Update --> Query
```

## 8. Burn integration choices

| Route | What changes | Benefits | Limits | Use when |
|---|---|---|---|---|
| Application tensor composition | New RaceAttention module in model crate; no Burn core changes | Smallest engineering footprint; clear math; Burn autodiff/device dispatch reused | Many kernels/intermediates; CPU memory growth; may be slow and unsuitable for extreme context | First correctness prototype and short-sequence integration |
| Backend extension | New extension trait/wrapper and implementation for selected backends | Keeps RACE outside Burn core API; permits target-specific optimized forward/backward | The backend-extension macro routes implementations; it does not generate kernels, gradients, fusion IR or remote handlers. Unsupported routes may fail instead of fall back. | Optimize one target behind the same app-level contract |
| Burn core operation | Public API, checks, bridge/dispatch, backend contract/implementations, autodiff, IR/fusion, routing and shared tests | Broad reusable framework feature | Highest maintenance and compatibility surface; unnecessary for one model experiment | Only after semantics, performance and demand justify framework support |

Burn's exact attention has conditional specialized paths and decomposed fallbacks depending on backend and options. Benchmark both relevant CPU routes: Device::cpu() (CubeCL CPU) and Device::flex() (Flex). If a custom op supports only one route, state that limitation and measure the exact baseline on that same route.

### Recommended implementation boundary

1. Keep Burn's existing exact MHA and Tensor::attention unchanged.
2. Give the model an attention choice at construction time; use a separate named RACE module.
3. Make the module consume post-RoPE Q/K/V and return context in the expected head layout.
4. Keep output projection, residual, feed-forward block, objective and training loop unchanged.
5. Start with ordinary causal MHA and a narrow mask/dtype contract.
6. Use a composed Burn reference first; move to a backend extension when profiling shows materialization or dispatch cost is a blocker.
7. Add the RACE summary cache as a distinct inference milestone.

## 9. Work plan and decision gates

| Gate | Work | Exit condition |
|---|---|---|
| A — semantic freeze | Choose PaperRatio or RepoBucketMean as the initial required behavior; specify scale, Q/K norm, planes, \(M\), epsilon, causal convention, masks and dropout. Keep both references available. | Written, versioned attention contract and independent small-shape reference for each mode |
| B — model seam | Add only the model-level module/strategy and route Q/K/V through it. Preserve exact branch. | Same tensor shapes and block wiring; exact path unchanged; RACE returns expected context |
| C — correctness | Compare outputs and Q/K/V/scale gradients to an independent reference; verify no future-token leakage, padding behavior, deterministic planes and checkpoint reload. | Tolerance and feature matrix pass on selected backend |
| D — training prototype | Train/evaluate a small model with fixed data, tokens, optimizer and seeds against exact attention. | Stable loss and reproducible checkpoint; no unsupported speed/quality claims |
| E — backend optimization | Implement streaming CPU forward/backward in a backend extension; profile Flex and CubeCL CPU separately. Consider GPU after CPU semantics stabilize. | Lower peak memory and measured throughput benefit over composed reference and exact Burn baselines on named shapes |
| F — incremental inference | Implement RaceCache and compare token logits with full-prefix RACE. | Prefill/decode parity, correct resets/batching, documented state size and latency |
| G — feature expansion | Add GQA/MQA, packed sequences, windows, bias, reduced precision and more backends one at a time. | Separate correctness and quality evidence for each extension |

## 10. Evaluation plan

Separate mathematical approximation, kernel performance and model quality.

| Question | Comparison | Measurements |
|---|---|---|
| Does implementation match its definition? | Burn RACE vs independent PaperRatio or RepoBucketMean reference | Forward max/RMS error; gradients for Q/K/V, scale and trainable planes |
| How far is the sketch from its target? | RACE vs exact powered-angular attention | Output error as \(P,L,\beta\) vary; test theorem assumptions separately |
| How far is the target from standard attention? | Powered-angular target vs exact scaled-dot-product softmax | Context/logit error and validation loss/perplexity |
| Does it improve the primitive? | Burn RACE vs Burn exact attention on same backend | Forward/backward latency, peak memory, length, width, batch, dtype and thread count |
| Does it improve the model? | Matched RACE and exact models | Throughput, validation loss/perplexity, long-context retrieval and downstream metrics |
| Is decode useful? | RaceCache vs full-prefix RACE and exact KV-cache decode | Per-token logit parity, state size, prefill time, decode latency and batch-slot behavior |

The paper's largest reported lengths—12M GPU and 75M CPU tokens—are isolated one-attention-layer forward/backward tests at batch 1, four heads and head width 128. They are not full-model context measurements. The repository's historical full-model CPU sweep reports RACE slower than PyTorch SDPA through 8192 tokens, with the gap narrowing. Benchmark Burn exact CPU paths at intended model shapes instead of inferring a crossover from asymptotic complexity.

## 11. Main risks and mitigations

| Risk | Why it matters | Mitigation before expanding |
|---|---|---|
| Paper and repository readouts differ | Same inputs can produce different contexts and gradients | Keep named references; choose the contract |
| Theorem assumptions do not match Q/K preprocessing | A proof cannot be claimed because a code path is called RACE | Enforce unit-L2 Q/K or mark proof applicability open |
| Soft-assignment temperature differs by path | Assignment sharpness varies across experiments | Record fixed scale vs learned reciprocal temperature in config/checkpoint |
| Tensor-composed path materializes prefixes | Memory can bottleneck before asymptotic savings matter | Use composition for correctness; profile; implement streaming forward/backward |
| Masks/windows are ignored | Outputs violate model visibility rules | Reject unsupported options or explicitly route them to exact attention |
| Dropout placement changes | RACE does not expose exact per-key weights | Define and evaluate a RACE dropout policy |
| Random planes change after resume | The model function changes despite identical learned weights | Store planes/config with model state; test reload determinism |
| CPU reports conflate backends | CubeCL CPU and Flex have different implementation/performance | Name backend, device, threads, dtype and exact baseline |
| Fast primitive does not ensure good LLM | MLP, vocabulary projection and data movement remain; approximation can reduce quality | Evaluate full models with matched token/compute budgets |
| Exact cache is assumed compatible | Exact KV cache stores tokens; RACE requires bucket summaries | Implement and test RaceCache independently |

## 12. Final recommendation

Adapt Burn at the **model attention boundary**, not by changing Burn's exact-attention primitive. For a project-owned LLM, this should preserve almost all data, model and optimizer pipeline stages. The unavoidable model change is selecting a RACE module/strategy in the block and ensuring Q/K/V and output layouts match.

Keep the first milestone modest: ordinary causal MHA, post-RoPE Q/K/V, FP32, explicit output equation, saved random planes, no arbitrary masks/windows, and no claim of fast incremental decode. Use a composition for correctness, then optimize with a backend extension if performance requires it. A core Burn operation is a later product decision, not a prerequisite for testing RACE in Burn.

This is a low-impact integration plan, **not** evidence that RACE will be faster or preserve exact-softmax quality in Burn. The main unresolved decision is paper-faithful output and theorem assumptions versus repository-compatible behavior.

## Sources reviewed

### Burn

- burn_high_level_architecture.md and race_burn.md in this branch.
- contributor-book/src/guides/adding-a-new-operation-to-burn.md
- contributor-book/src/project-architecture/backend.md
- burn-book/src/advanced/backend-extension/
- crates/burn-nn/src/modules/attention/mha.rs
- crates/burn-tensor/src/tensor/module.rs
- crates/burn-backend/src/backend/ops/modules/attention.rs
- crates/burn-cubecl/src/kernel/attention/
- crates/burn-flex/src/ops/attention.rs
- examples/text-generation/src/model.rs and Transformer cache APIs

### RACE

- [Paper, arXiv v5](https://arxiv.org/html/2510.04008v5)
- [Repository at reviewed commit](https://github.com/sahiljoshi515/RACE_Attention/tree/87219986b515ad77a865709186c8888f9a7a17b3)
- [Causal reference and soft-hash code](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_common.py)
- [CPU causal path](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_causal_cpu.py)
- [CUDA causal wrapper](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_causal_cuda.py)
- [Nanochat integration notes](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/chat/README.md)

## Validation

This is analysis/design documentation only. Its Mermaid diagrams are parsed with Python mermaid-parser-py. No Rust code, kernels, tests, or benchmarks were added or run for this document.

