# Adapting Burn for RACE: Adversarial Pipeline Impact Review

**Purpose:** design analysis only. No implementation changes are included.

**Burn snapshot reviewed:** v0.23.0-pre.2, source commit cc3a1d4052fc72ee96dfb9664530c837cca7a88b; analysis branch dev/01_race.

**RACE snapshot reviewed:** sahiljoshi515/RACE_Attention commit 87219986b515ad77a865709186c8888f9a7a17b3; paper arXiv 2510.04008v5.

**Adversarial re-review:** 2026-12-03. No implementation changes are included.

## 1. Executive answer — revised after adversarial review

The earlier phrase **“little impact on the LLM pipeline” was too broad unless “pipeline” means only the training loss/optimizer loop and the decoder block's surrounding math.** The better conclusion is split:

| Scope | Revised assessment | Why |
|---|---|---|
| Training loop and non-attention model stages | Low-to-moderate change | Tokenization, embeddings, residual/MLP structure, next-token targets, loss, optimizer, scheduler, and run orchestration can stay. The model must still select a new attention module, and long-context training needs purpose-built forward/backward kernels. |
| Decoder block and checkpoint wiring | Moderate change | Burn's stock MHA combines projections, exact attention, output projection, attention-weight dropout, and a dense-weight return contract. There is no public attention-strategy hook to replace only its inner context calculation. A project-owned/custom block or parallel module is needed. |
| Reusing an existing exact-attention checkpoint | Moderate-to-high change | Q/K/V/O tensors may be shape-compatible and mappable, but replacing softmax changes the model function. Those weights are an initialization for RACE fine-tuning, not behavior-preserving conversion. RACE planes/configuration must also be saved. |
| Functional generation | Moderate-to-high change | The RACE chat path can generate by recomputing the whole prefix on every token. This is a correctness/demo path, not a practical incremental decode path. |
| Efficient inference and serving | High change | RACE requires per-layer summary-state prefill/decode APIs and request-scoped state management. Burn's built-in autoregressive and paged caches store token-level K/V (and high-level caches retain other outputs); they cannot be passed to RACE as-is. |

So the defensible claim is: **RACE can preserve most of the training objective and non-attention block stages, but adopting it as a production LLM attention implementation requires substantial inference/cache/serving work.**

This distinction is supported by the reviewed code: RACE's nanochat attention explicitly raises `NotImplementedError` when an engine KV cache is supplied, while its `GPT.generate` calls the full-prefix model each step. Burn's `MhaCache` retains projected Q/K/V and outputs, while low-level `Tensor::attention` accepts fixed-capacity or paged K/V buffers with token lengths. Those cache contracts encode different state from RACE's bucket summaries.

The least disruptive training experiment remains a separate model-level RACE module/strategy, leaving Burn's exact attention APIs unchanged. The smallest *usable inference* design is larger: a distinct `RaceCache`, a prefill/decode model interface, and adapter/runtime changes that manage that state alongside positions and request lifecycle. A backend kernel is only one part of that work.

The RACE paper and repository describe the contribution as long-sequence **training**; the repository characterizes itself as a research artifact, and its largest scaling measurements are single-attention-layer forward/backward runs. That is strong evidence for the training claim, but does not establish a production cached-decoding implementation. See the [paper](https://arxiv.org/abs/2510.04008) and the [reviewed repository README](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/README.md).

## 2. Meaning of “minimal impact”

| Meaning | What should stay stable | What must change |
|---|---|---|
| Training model pipeline | Input tokens, embeddings, normalization order, position transforms, Q/K/V/O weights when mapped, residual path, MLP, loss and optimizer | New attention module, attention outputs/gradients, config/checkpoint metadata, and possibly dropout semantics |
| Burn public APIs | Existing exact MHA and Tensor::attention contracts | A separately named RACE module or extension |
| Checkpoints | Non-attention model weights; Q/K/V/O shapes may permit a tensor mapping | Parameter-name/layout conversion, RACE plane/configuration state, and RACE fine-tuning/evaluation; softmax behavior is not preserved by weight conversion |
| Training behavior | Batching, shifted targets, cross-entropy, optimizer, scheduler and checkpoint orchestration | Attention outputs and gradients; possibly the attention-dropout policy |
| Inference behavior | Tokenizer, logits processing and sampler can remain | A full-context call supports functional generation only. Practical decode needs RACE-aware prefill/decode, per-layer summary state, model/cache interfaces, and serving lifecycle integration |
| Runtime support | Public model code can remain backend-generic | A custom kernel must be implemented and registered for every backend/decorator route it claims to support |

“Minimal training-loop impact” does **not** mean identical outputs, checkpoint equivalence, mask compatibility, or a guaranteed speedup. “Minimal inference impact” is not a supported claim for efficient generation: the reviewed RACE path lacks incremental cache decode. RACE changes the attention function and therefore the learned model behavior.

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

For a first integration, RACE can compute full causal prefixes on each forward call. That provides a functional model path but not efficient incremental decode. The reviewed nanochat integration rejects a KV cache and recomputes the prefix during generation. Its `GPT.generate` calls `forward(ids)` on the entire growing token sequence at every step. If the prompt has $N$ tokens and generation adds $G$, repeated full-prefix model calls process

$$
\sum_{t=0}^{G-1}(N+t)=GN+\frac{G(G-1)}{2}
$$

token positions per layer, rather than processing the prompt once and then one new position per step. This repeats not just attention but also Q/K/V/O projections, normalization, MLP, and logits work. RACE reduces the attention cost *inside each call*; without a cache it does not remove this repeated-prefix cost.

An incremental RACE cache is separate from Burn's raw K/V cache. The summary update below follows mathematically from RACE's causal prefix sums, but the reviewed RACE implementation does not expose an incremental decode/cache API. A first implementation would have to derive, code, and validate that path. For each layer/table/bucket, it stores key mass and weighted-value sum:

$$
A^{(\ell)}_r\in\mathbb{R},\qquad
B^{(\ell)}_{r,:}\in\mathbb{R}^{d_h}.
$$

Appending one token updates the state using its key assignment and value. A new query reads the updated summaries with the same selected PaperRatio or RepoBucketMean semantics as training. For ordinary MHA, state is approximately \(O(MBHLRd_h)\) per layer and fixed with respect to context length. GQA requires a deliberate plane/head-sharing rule before state can be shared across query heads.

The cache lifecycle needs explicit handling for prompt prefill, sequence reset, batch-slot reuse, cloning/beam branching, serialization, and position tracking. It also needs a chunked-prefill contract and a defined update order: position transform and any value transform (including value residual/gating) must be applied exactly once before the corresponding key assignment/value sum is committed. Training and cached inference must use the same feature scale, normalization, table/plane state, ensemble reduction, epsilon placement, and output equation or their logits can diverge.

### 7.1 What Burn's existing cache APIs actually assume

The source makes the integration gap concrete:

| Burn surface | Existing state and call shape | Why it is not a RACE cache |
|---|---|---|
| `burn-nn::MultiHeadAttention::forward_cache_context` and `MhaCache` | High-level API expects the full growing query/key/value prefix on each call; it retains projected token Q/K/V and cached projected outputs, and evaluates only the newest query when possible. | It owns projection/cache behavior and returns a cached prefix-shaped context. Replacing its exact `attend` calculation requires a custom/parallel MHA or a refactor of the model block. A RACE summary is not the token K/V tensors this cache concatenates. |
| `burn-tensor::attention` with `AttentionCache` | Inference API accepts key/value storage at fixed capacity, optional page tables, per-sequence token lengths, and current query tensors; options define causal alignment and sliding windows. | Its cache geometry and backend contract are token-addressed K/V. RACE has fixed-size bucket mass/value summaries, no token dimension, and a different append/read operation. Reusing its `pages` field for summary memory would misstate the API and likely require new kernel dispatch semantics. |
| Transformer encoder/decoder autoregressive caches | Construct one cache per layer, including the attention cache and cached normalization/feed-forward intermediates; model methods iterate these layer caches. | A RACE inference route needs the attention-cache type and its initialization/update path changed per layer. Existing exact MHA cache behavior cannot transparently serve it. |

Therefore the previous recommendation “add RaceCache as a separate milestone” understated the production integration. The cache entails at least a new layer-local state type, model-level prefill/decode API, and runtime adapter. If using Burn's low-level engine cache, it also entails new backend/cache operations or an app-owned path outside that API. It is not merely another tensor passed into the existing attention call.

### 7.2 State size and the short-context tradeoff

For $B$ requests, $H$ independently summarized heads, $L$ tables, $R=2^P$ buckets, $M$ retained ensemble copies, and head width $d_h$, a direct FP32 cache of mass and value sum is approximately

$$
S_{\text{RACE}}=4B M H L R(d_h+1)\quad\text{bytes per layer}.
$$

An exact K/V cache with $H_{kv}$ heads and $b$ bytes per stored scalar is approximately

$$
S_{KV}=2b B H_{kv} T d_h\quad\text{bytes per layer},
$$

where $T$ is the retained token count. Under these simplified assumptions, the RACE state becomes smaller only when

$$
T > \frac{2MHLR(d_h+1)}{bH_{kv}d_h}.
$$

For ordinary MHA ($H=H_{kv}$) and an FP32 RACE state compared with an FP16/BF16 K/V cache ($b=2$), the rough crossover is about $MLR$ tokens when $d_h$ is large. This is only a storage estimate: allocator/table metadata, padding, independent-plane design, shared planes, batching, quantized K/V, and scratch workspace can shift it. It exposes a crucial product question: RACE's asymptotic advantage does not imply that its inference state is smaller at typical context lengths. For a modest context, Burn's existing fixed/paged K/V path may use less memory and offers an already-defined decode cache contract. Quantized K/V should be included only if the target runtime supports it.

At inference, the cache update is sequential across time but can batch across heads/requests. A production implementation must decide whether to store each ensemble copy or algebraically collapse copies when planes are shared. It must validate the exact cache-state update against full-prefix RACE before claiming parity.

### 7.3 Inference pipeline work beyond the attention kernel

| Required layer | Work for a practical RACE-enabled decoder |
|---|---|
| Attention math | Implement prefix prefill and one-token/chunked decode reads/updates for the chosen RACE equation; handle current-token inclusion, masking and stable accumulation. |
| Model module | Expose a cache-aware attention call returning only current query outputs; preserve the model's Q/K/V/O projections, RoPE, Q/K normalization, value transforms, residuals and logits path. Add explicit RACE-vs-exact config selection. |
| Per-layer state | Allocate, initialize, update, reset, clone/fork, and release (A/B) state; track sequence lengths and any per-layer random planes/config. Define serialization or intentionally disallow persisted cache state. |
| Model-specific state | Carry non-attention recurrent state when the chosen model needs it. For example, the reviewed nanochat model's smear path uses the previous token embedding during cached decode; a RACE attention summary does not replace that state. |
| Scheduler/runtime | Support prompt prefill, chunked prefill, per-request batch slot changes, variable lengths, cancellation and reuse. Continuous batching needs a stable mapping from active sequence IDs to summary states; exact token paging cannot be assumed. |
| Backend and dispatch | Implement inference kernels for the intended device/dtype and ensure the cache-update path can run under the chosen Burn backend/decorator stack. A training autodiff kernel alone does not provide an inference engine implementation. |
| Feature parity | Reject or implement GQA/MQA, sliding windows, packed sequences, padding, arbitrary masks, speculative branches, reduced precision, and any model-specific value residual/gating. |
| Validation | Compare per-token logits between full-prefix RACE and cached prefill/decode; test reset/reuse/branching and mixed-length batches; then measure latency, state bytes and throughput against Burn exact cached attention. |

Do not promise generic LLM inference support from a standalone RACE tensor op. The minimum useful target should be named precisely, for example: **single-sequence causal MHA, one-token decode, no windowing, no arbitrary mask, fixed FP32 cache, one backend**. Expand from there based on measured use cases.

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
| Application tensor composition | New RaceAttention module in model crate; no Burn core changes | Smallest training correctness prototype; Burn tensor/autodiff/device APIs reused | Sequence-sized intermediates; does not provide efficient decode or a serving cache; may not handle extreme context | Freeze math and verify a training path |
| App-owned incremental inference path | Custom RaceCache, prefill/decode methods, per-layer state and runtime adapter in the model/application | Avoids changing Burn core; can target one model/backend quickly | Still a substantial model/runtime implementation; not a drop-in MHA or compatible with existing token-K/V engine cache; scheduler/feature support remains app-owned | Prove cached decode on one constrained target |
| Backend extension | New extension wrapper and target backend forward/backward/cache kernels | Keeps model-facing RACE contract stable while optimizing selected devices | The extension API routes implementations; it does not generate kernels, gradients, fusion IR, cache allocation or remote handlers. Unsupported routes may fail instead of fall back. | Optimize a measured training or inference bottleneck behind the app-level contract |
| Burn core operation | Public API, checks, bridge/dispatch, backend contract/implementations, autodiff, IR/fusion, routing and shared tests | Broad reusable framework feature | Highest maintenance and compatibility surface; requires explicit training and inference cache semantics | Only after semantics, feature matrix, performance and reuse demand justify framework support |

Burn's exact attention has conditional specialized paths and decomposed fallbacks depending on backend and options. Benchmark both relevant CPU routes: Device::cpu() (CubeCL CPU) and Device::flex() (Flex). If a custom op supports only one route, state that limitation and measure the exact baseline on that same route.

### Recommended implementation boundary

1. Keep Burn's existing exact MHA and Tensor::attention unchanged.
2. Give the model an attention choice at construction time; use a separate named RACE module.
3. Make the module consume post-RoPE Q/K/V and return context in the expected head layout.
4. Keep output projection, residual, feed-forward block, objective and training loop unchanged.
5. Start with ordinary causal MHA and a narrow mask/dtype contract.
6. Use a composed Burn reference first; move to a backend extension when profiling shows materialization or dispatch cost is a blocker.
7. Treat a model-level `RaceCache`, prefill/decode API, and request-state adapter as a separate inference project milestone; do not count a training attention module as inference support.

## 9. Work plan and decision gates

| Gate | Work | Exit condition |
|---|---|---|
| A — semantic freeze | Choose PaperRatio or RepoBucketMean as the initial required behavior; specify scale, Q/K norm, planes, \(M\), epsilon, causal convention, masks and dropout. Keep both references available. | Written, versioned attention contract and independent small-shape reference for each mode |
| B — model seam | Add only the model-level module/strategy and route Q/K/V through it. Preserve exact branch. | Same tensor shapes and block wiring; exact path unchanged; RACE returns expected context |
| C — correctness | Compare outputs and Q/K/V/scale gradients to an independent reference; verify no future-token leakage, padding behavior, deterministic planes and checkpoint reload. | Tolerance and feature matrix pass on selected backend |
| D — training prototype | Train/evaluate a small model with fixed data, tokens, optimizer and seeds against exact attention. | Stable loss and reproducible checkpoint; no unsupported speed/quality claims |
| E — backend optimization | Implement streaming CPU forward/backward in a backend extension; profile Flex and CubeCL CPU separately. Consider GPU after CPU semantics stabilize. | Lower peak memory and measured throughput benefit over composed reference and exact Burn baselines on named shapes |
| F — inference prototype | Implement a per-layer RaceCache plus model prefill/decode calls for one named backend and one-sequence causal MHA; compare token logits with full-prefix RACE. | Prefill/decode parity; correct state updates and reset; measured state size and latency against exact cached decode |
| G — inference runtime integration | Add batch-slot mapping, mixed-length requests, chunked prefill, cache reuse/release, and the chosen runtime/serving adapter. | Multi-request lifecycle is correct; scheduling does not mix or leak request states; throughput and tail latency are measured |
| H — feature expansion | Add GQA/MQA, packed sequences, windows, bias, reduced precision and more backends one at a time. | Separate correctness and quality evidence for each extension |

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
| Cache work is understated as a kernel task | Burn caches include projection/output/model-level behavior and engine cache layouts | Specify module, per-layer state, prefill/decode API and runtime lifecycle before estimating effort |
| Full-prefix generation is mistaken for efficient decode | RACE attention is linear per call, but the no-cache sampler repeats the whole model prefix at every output token | Report end-to-end generation latency and add cached decode before claiming inference throughput |
| RACE state is assumed cheaper at all lengths | FP32 summaries have table/bucket/ensemble overhead; exact K/V may use lower precision and paging | Calculate state bytes for target (L,P,M,H,d_h); measure crossover including allocator and scratch costs |

## 12. Final recommendation

Adapt Burn at the **model attention boundary**, not by silently changing the exact-attention primitive. For a project-owned LLM, the training objective and most non-attention stages can remain stable. The decoder block still needs an explicit RACE module, and efficient generation needs a separate cache-aware path that Burn's existing token-K/V cache APIs do not provide.

Keep the first training milestone modest: ordinary causal MHA, post-RoPE Q/K/V, FP32, explicit output equation, saved random planes, no arbitrary masks/windows, and a composed reference. Treat efficient inference as a separately scoped milestone with a `RaceCache`, prefill/decode parity, state-size analysis, and one named backend/runtime target. Only after that should performance claims compare against Burn exact attention in both training and decode. A core Burn operation is a later product decision, not a prerequisite for testing the training math in Burn.

**Revised conclusion:** low impact on the optimizer/loss pipeline; moderate model integration; high impact on production-style incremental inference and serving. This remains a design analysis, not evidence that RACE will be faster or preserve exact-softmax quality in Burn. The semantic choice between paper-faithful and repository-compatible outputs is still unresolved and must be fixed before a kernel or cache can be validated.

## Sources reviewed

### Burn

- burn_high_level_architecture.md and race_burn.md in this branch.
- contributor-book/src/guides/adding-a-new-operation-to-burn.md
- contributor-book/src/project-architecture/backend.md
- burn-book/src/advanced/backend-extension/
- crates/burn-nn/src/modules/attention/mha.rs
- crates/burn-nn/src/modules/cache/autoregressive.rs
- crates/burn-nn/src/modules/transformer/encoder.rs and decoder.rs
- crates/burn-tensor/src/tensor/module.rs
- crates/burn-backend/src/backend/ops/modules/attention.rs
- crates/burn-cubecl/src/kernel/attention/
- crates/burn-flex/src/ops/attention.rs
- examples/text-generation/src/model.rs and Transformer cache APIs
- [Burn MHA source at the reviewed commit](https://github.com/Tracel-AI/burn/blob/cc3a1d4052fc72ee96dfb9664530c837cca7a88/crates/burn-nn/src/modules/attention/mha.rs)
- [Burn Tensor attention/cache source at the reviewed commit](https://github.com/Tracel-AI/burn/blob/cc3a1d4052fc72ee96dfb9664530c837cca7a88/crates/burn-tensor/src/tensor/module.rs)
- [Burn backend paged-cache source at the reviewed commit](https://github.com/Tracel-AI/burn/blob/cc3a1d4052fc72ee96dfb9664530c837cca7a88/crates/burn-backend/src/backend/ops/modules/attention.rs)

### RACE

- [Paper, arXiv v5](https://arxiv.org/html/2510.04008v5)
- [Repository at reviewed commit](https://github.com/sahiljoshi515/RACE_Attention/tree/87219986b515ad77a865709186c8888f9a7a17b3)
- [Causal reference and soft-hash code](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_common.py)
- [CPU causal path](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_causal_cpu.py)
- [CUDA causal wrapper](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_causal_cuda.py)
- [Nanochat integration notes](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/chat/README.md)
- [Nanochat RACE attention and explicit KV-cache rejection](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/chat/nanochat/gpt.py)
- [Repository README: long-sequence training scope and single-layer scaling study](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/README.md)

## Validation

This is analysis/design documentation only. Its Mermaid diagrams are parsed with Python mermaid-parser-py. No Rust code, kernels, tests, or benchmarks were added or run for this document.

