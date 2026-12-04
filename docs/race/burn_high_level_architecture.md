# Burn at a glance: components, math, training and inference

**Code snapshot:** Sujit81/burn, tag `v0.23.0-pre.2`, commit `cc3a1d4052fc72ee96dfb9664530c837cca7a88b` (checked out locally as `dev/01_race`). This is a source-oriented guide to the repository at that snapshot; module names and performance paths can change on later commits.

## What Burn is

Burn is a Rust tensor library and deep-learning framework. It provides tensor operations, neural-network modules, reverse-mode autodiff, optimizers, data and training utilities, weight storage, and multiple execution backends. A model is composed by the application: Burn does not force every model through one fixed architecture or one framework-owned inference graph.

The main design choice is that model code uses a backend-neutral Tensor and Module API. Each tensor carries a runtime device/backend identity. At execution, Burn routes each operation to the selected backend and may compose decorators such as autodiff and fusion around it. This lets a model use the same Rust module code for training and inference on supported devices, while backend coverage and optimization differ by operation and device.

This distinction matters for language models: the repository includes Transformer encoder/decoder layers, attention, masks and caches, and a text-generation training example. It does not, by itself, prescribe a tokenizer, sampling policy, chat template, serving protocol or complete LLM application. Those remain model/application responsibilities or live in separate projects such as Burn-LM.

## Overall component flow

The diagram shows the usual application-to-hardware path. The order of decorator backends is conceptual: an application enables and composes features through Cargo and device configuration, and not every backend supports every decorator combination.

```mermaid
flowchart TD
    App["Rust application and model config"] --> Model["User Module and nn layers"]
    Data["Dataset, transforms, batcher"] --> Train["Learner and TrainStep"]
    Train --> Model
    Model --> Tensor["Tensor API and module operations"]
    Tensor --> Bridge["BridgeTensor representation"]
    Bridge --> Dispatch["Runtime dispatch by device"]
    Dispatch --> Decorators["Autodiff, fusion, router, remote"]
    Decorators --> Contract["Backend operation contract"]
    Contract --> Impl["Selected backend implementation"]
    Impl --> Kernels["Kernel selection and execution"]
    Kernels --> Device["CPU, GPU, WebGPU or supported target"]
```

The path through a single operation is roughly: public tensor/module call → bridge representation → dispatch → backend operation → backend kernel or decomposition. The repository’s contributor guide calls out this boundary explicitly because a new operation may need API checks, a backend contract, implementations or defaults, autodiff/fusion behavior and shared tests.

## Component classification and source map

The levels below stop at four. Paths are relative to the repository root. The “type” column classifies each part by its role in the framework.

| Level 1 | Level 2 | Level 3 | Level 4 | Main files or directories and responsibility |
|---|---|---|---|---|
| Application | Public entry | Facade and feature selection | — | `crates/burn/src/lib.rs`, `crates/burn/Cargo.toml`: exports and Cargo feature gates for consumers. |
| Application | Model | Configuration and module tree | Parameters | `crates/burn-core/src/module/`, `crates/burn-derive/`, `crates/burn-nn/src/`: `Config`/`Module` patterns, parameter traversal, layers and model composition. |
| Execution | Tensor | Typed API | Bridge and dispatch | `crates/burn-tensor/src/tensor/api/`, `crates/burn-tensor/src/tensor/module.rs`, `crates/burn-tensor/src/bridge/`, `crates/burn-dispatch/`: operations, validation, runtime tensor representation and backend selection. |
| Execution | Operation contract | Backend traits | Shared defaults | `crates/burn-backend/src/backend/ops/`: operation signatures, shape/device contracts and fallback decompositions. |
| Execution | Decorators | Differentiation | Reverse-mode graph | `crates/burn-autodiff/src/`: records differentiable operations and returns gradients from `backward()`. |
| Execution | Decorators | Fusion and IR | Kernel generation | `crates/burn-fusion/src/`, `crates/burn-ir/src/`, `crates/burn-cubecl-fusion/src/`: queues and analyzes operations, represents them as IR, then generates fused kernels where supported. |
| Execution | Decorators | Routing and remote | Device or host choice | `crates/burn-router/`, `crates/burn-remote/`, `crates/burn-communication/`: route operations or communicate with remote execution services. |
| Execution | Backends | CubeCL family | CPU and accelerators | `crates/burn-cubecl/`, `burn-cpu/`, `burn-cuda/`, `burn-rocm/`, `burn-wgpu/`: shared operations/kernels with runtime-specific CPU, CUDA, ROCm, Metal, Vulkan or WebGPU configurations. |
| Execution | Backends | Flex | Pure Rust | `crates/burn-flex/`: eager pure-Rust backend; README describes support for Wasm and `no_std`, and composition with autodiff. |
| Models | Neural modules | Dense and sequence | Attention and Transformers | `crates/burn-nn/src/modules/linear.rs`, `embedding.rs`, `attention/`, `transformer/`, `rnn/`: reusable modules and their forward math. |
| Models | Neural modules | Spatial and signal | Convolution, pooling, transforms | `crates/burn-nn/src/modules/conv/`, `pool/`, `interpolate/`, `unfold.rs`, `fold.rs`; domain operations also live in `burn-vision/` and `burn-signal/`. |
| Models | Objectives | Loss functions | Classification, regression, sequence | `crates/burn-nn/src/loss/`: cross entropy, MSE, BCE, CTC, RNNT, ranking, margin, KL-divergence and related losses. |
| Training | Data pipeline | Dataset and batching | Loaders and transforms | `crates/burn-dataset/src/`, `crates/burn-core/src/data/`: dataset abstractions, sources, transformations, sampling and data loaders; the application supplies model-specific batching/tokenization. |
| Training | Optimization | Optimizer and schedule | Parameter state | `crates/burn-optim/src/`: Adam/AdamW, SGD, Adagrad, Adafactor, Adan, LAMB, LBFGS, Lion, Momentum, Muon, RMSProp, gradient accumulation, clipping, decay and learning-rate schedulers. |
| Training | Orchestration | Learner and strategies | Metrics and checkpoints | `crates/burn-train/src/learner/`, `metric/`, `checkpoint/`: supervised and RL loops, evaluation, metrics, logging, checkpoint cadence, multi-device and distributed strategies. |
| Persistence | Records and weights | Burnpack | Import/export adapters | `crates/burn-pack/`, `crates/burn-store/`: compact records, module/optimizer/scheduler state, SafeTensors and PyTorch checkpoint readers/import. |
| Domains | Higher-level building blocks | Vision, signal, RL | Examples | `crates/burn-vision/`, `burn-signal/`, `burn-rl/`, `examples/`: image/vision, signal-processing and reinforcement-learning capabilities plus runnable workflows. |

## The tensor and backend execution model

Burn’s public Tensor has a rank/type at compile time, while its extents and device are runtime values. This gives the Rust API shape-rank checks and device portability without putting a concrete backend type on every user model. For example, `Tensor<3>` can represent `[batch, sequence, features]`; the exact batch and sequence lengths are discovered at runtime.

Conceptual operation path:

1. A module calls a Tensor operation, such as `matmul`, `softmax`, convolution or a module-level attention primitive.
2. Public API validation checks the shapes and constraints that belong at the boundary.
3. `BridgeTensor` carries a type-erased runtime backend tensor. `Dispatch` selects the operation implementation for that tensor’s device/backend.
4. Decorators may record autodiff, defer work for fusion, route the call, or forward it to a remote device. These are wrappers around backend behavior, not separate model definitions.
5. The backend executes a native operation, an optimized kernel, or a decomposition into simpler tensor operations.

The concrete runtime has two important branches. The CubeCL family shares operation code and kernel logic across CPU/GPU runtimes, with CubeCL compiling and launching kernels; fusion and autotuning are available on supported paths. Flex is a separate eager, pure-Rust CPU backend with a smaller optimization stack and portability advantages. In this source snapshot, `Device::cpu()` selects CubeCL CPU and `Device::flex()` selects Flex, so benchmark reports should name the route. Burn’s README identifies CUDA, ROCm, Metal, Vulkan and WebGPU accelerator routes, plus CubeCL CPU and Flex CPU; check the feature matrix for the exact target/device combination you need.

### Where a new tensor operation belongs

Burn's contributor guide separates a model-level composition from a new backend primitive. An
experimental or domain-specific operation can live in an application or extension crate and compose
existing Tensor operations. When a custom kernel is needed, Burn's backend-extension API can expose
a backend-independent function while routing to selected implementations such as CubeCL or Flex.
That route keeps an experimental operator outside the core Tensor API.

| Implementation choice | Main integration path | What it provides and what still needs work |
|---|---|---|
| Tensor composition | Function/module in the app or extension crate, built from existing Tensor ops | Uses existing dispatch and autodiff rules. It is the clearest reference, but may materialize large intermediates and many kernels. |
| Backend extension | New backend trait and `#[backend_extension]` dispatch, plus a backend-independent wrapper | Can route to selected backends. The macro does not create kernels or custom gradients; implement the concrete backend and, when needed, `Autodiff`, `Fusion`, and `Remote` behavior and output metadata. |
| Core Burn operation | Public API and checks → bridge → dispatch → backend operation contract → concrete backends | Also requires applicable autodiff, IR, fusion, router/remote/capture handling and shared backend tests. Follow the operation guide and preserve fallback behavior. |

For an attention research port, keep the existing exact-attention APIs unchanged. Start with a named
compositional reference, then move the chosen semantics into a backend extension or core operation
only when its memory and performance requirements demand a custom kernel. The local guides are
[`adding-a-new-operation-to-burn.md`](../../contributor-book/src/guides/adding-a-new-operation-to-burn.md),
[`backend.md`](../../contributor-book/src/project-architecture/backend.md), and the
[backend-extension guide](../../burn-book/src/advanced/backend-extension/README.md).

## Example model: data through training and inference

The repository’s `examples/text-generation/` provides a concrete flow. It uses a tokenizer and batcher to make token IDs and masks; the model adds token and learned position embeddings, averages those embeddings, applies a causal Transformer encoder, then projects each sequence position to vocabulary logits. Its training loss is cross entropy with padding tokens ignored.

```mermaid
flowchart TD
    Source["Text dataset"] --> Tokenize["Tokenizer and batcher"]
    Tokenize --> Batch["Token IDs, targets, padding mask"]
    Batch --> Embed["Token plus learned position embedding"]
    Embed --> Encoder["Causally masked TransformerEncoder"]
    Encoder --> Head["Linear vocabulary projection"]
    Head --> Logits["Per-position vocabulary logits"]
    Logits --> Loss["Cross entropy; ignore pad token"]
    Loss --> Backward["Reverse-mode backward"]
    Backward --> Gradients["Gradient map"]
    Gradients --> Update["Optimizer and learning-rate schedule"]
    Update --> Checkpoint["Model and training-state checkpoint"]
    Logits --> Eval["Teacher-forced evaluation batch"]
    Prompt["Prompt token IDs"] --> Decode["Application prefill and decode loop"]
    Decode --> Cache["Optional autoregressive KV cache"]
    Cache --> Decode
    Decode --> Select["Application selects or streams token"]
```

Relevant example files: `examples/text-generation/src/data/` handles data structures, tokenizer and batcher; `src/model.rs` defines embeddings, Transformer, vocabulary head, loss, `TrainStep` and `InferenceStep`; `src/training.rs` assembles loaders, metrics, optimizer, scheduler and checkpoints; `examples/text-generation/examples/text-generation.rs` chooses a device/backend. That example’s `InferenceStep` returns model outputs for a batch; it does not implement a generic text sampling policy. The Transformer APIs separately expose autoregressive cache methods for an application to use in a decode loop.

In this snapshot, the example's `InferenceStep::step` calls the same `forward_training` method as
training. It therefore expects targets and a padding mask and computes cross-entropy for a
teacher-forced evaluation batch. It is not a prompt-prefill or token-by-token generation loop; use
the separate Transformer cache APIs when building autoregressive decoding.

### One Transformer layer

Burn’s encoder layer consists of self-attention and a position-wise feed-forward network, each wrapped with residual addition, dropout and layer normalization. The configuration selects pre-norm or post-norm placement. A decoder layer adds a second attention sublayer that attends from target states into encoder memory.

```mermaid
flowchart TD
    Input["Hidden states x"] --> NormA["Optional attention norm"]
    NormA --> Self["Self-attention; decoder also applies causal mask"]
    Self --> ResidualA["Dropout and residual add"]
    Input --> ResidualA
    ResidualA --> Cross["Decoder only: cross-attend to encoder memory"]
    Cross --> ResidualC["Dropout and residual add"]
    ResidualA --> ResidualC
    ResidualC --> NormF["Optional feed-forward norm"]
    NormF --> FFN["Linear, activation, dropout, linear"]
    FFN --> ResidualF["Dropout and residual add"]
    ResidualC --> ResidualF
    ResidualF --> Output["Next layer hidden states"]
```

Source: `crates/burn-nn/src/modules/transformer/encoder.rs`, `decoder.rs`, and `pwff.rs`. In encoder-only models, the cross-attention branch is absent. In decoder layers the sequence is masked self-attention → cross-attention over memory → feed-forward, with a residual path and normalization around each sublayer.

## Attention: the math and the implementation layers

Let batch be `B`, sequence lengths be `Tq` and `Tk`, model width be `D`, number of query heads be `H`, and head width be `dh = D/H`. High-level multi-head attention in `crates/burn-nn/src/modules/attention/mha.rs` follows this flow:

1. **Project:** `Q = Xq Wq`, `K = Xk Wk`, `V = Xv Wv` (plus optional bias). Self-attention sets all three inputs to the same tensor; cross-attention uses a separate query and context.
2. **Split heads:** reshape each projection to `[B,H,T,dh]` and move the head axis before the sequence axis.
3. **Score:** `S = Q Kᵀ / √dh`, giving `[B,H,Tq,Tk]`. The division keeps dot-product magnitude from growing with head width.
4. **Apply visibility:** combine padding and caller attention masks. Masked score positions become `−∞`; causal masks prevent attending to future tokens. Then `P = softmax(S)` over keys. Optional quiet-softmax and dropout are supported by the high-level MHA. Fully masked rows are guarded and their final weights are zeroed to avoid NaNs.
5. **Mix values:** `C = P V`. Transpose/reshape concatenates head contexts back to model width, then `Y = C Wout` maps to the output features.

```mermaid
flowchart TD
    X["Input query, key and value"] --> Proj["Learned Q, K, V linear projections"]
    Proj --> Heads["Reshape and split into heads"]
    Heads --> Scores["Q times K transpose"]
    Scores --> Scale["Scale by 1 over square root of head width"]
    Scale --> Masks["Padding and causal visibility masks"]
    Masks --> Softmax["Softmax over visible keys"]
    Softmax --> Drop["Optional dropout on weights"]
    Drop --> Values["Weights times V"]
    Values --> Combine["Join heads and output projection"]
    Combine --> Result["Context output"]
```

#### A lower-level attention primitive

The code has two layers that should not be conflated:

- `MultiHeadAttention` in `burn-nn` expresses projections, scores, softmax, masks, dropout and value mixing as ordinary tensor operations. This is clear and differentiable, and can benefit from backend fusion where supported.
- `burn::tensor::module::attention` is a separate low-level 4-D attention primitive. It accepts query heads and fewer K/V heads (GQA; one K/V head is MQA), boolean masks, additive bias, custom scale, softcap, causal alignment, sliding windows and an optional fixed-capacity/paged K/V cache. It is intended for inference or cases without attention dropout. The code-level backend contract explicitly notes that this primitive does not support dropout.

The low-level operation computes `softmax(QKᵀ × scale + bias, after visibility rules) × V`. The default scale is `1/√head_dim`; softcap, when set, transforms scores as `c × tanh(score/c)` before masks. Burn’s CubeCL route autotunes CubeK tiled attention only for admitted dtypes/shapes/options; unsupported combinations or disabled autotuning fall back to separate operations that materialize scores, softmax them, then multiply by values. Therefore “Burn has a tiled attention kernel” does not mean every high-level MHA or every device/configuration uses it.

Useful source files: `crates/burn-tensor/src/tensor/module.rs` (public low-level primitive), `crates/burn-backend/src/backend/ops/modules/attention.rs` (shape checks, fallback, cache semantics and math), `crates/burn-cubecl/src/ops/module.rs` (CubeCL dispatch), `crates/burn-cubecl/src/kernel/attention/{base.rs,tile.rs,backward.rs,cache.rs}` (strategy and kernels), `crates/burn-nn/src/modules/attention/mha.rs` (high-level MHA), and `cross_attention.rs` (asymmetric/context attention, including GQA configuration).

### Attention backward pass

Autodiff records operations whose inputs require gradients and traverses their graph in reverse from the loss. For decomposed MHA, the normal tensor backward rules propagate through output projection, `PV`, softmax, masks, score products and Q/K/V projections. The low-level primitive also defines an attention backward path for backends that implement it; its default formula uses `logsumexp` to reconstruct probabilities rather than retaining the full probability matrix. Query-head contributions that share a K/V head are summed into K/V gradients. Exact optimized paths depend on backend support, masks, bias, cache and dtype.

## Training math and control flow

For a supervised model the application implements a `TrainStep`: forward pass → scalar loss → `loss.backward()` → `TrainOutput` containing gradients and metrics/output. Gradients are returned as a separate value rather than stored as mutable `.grad` fields on parameters. `burn-train`’s Learner coordinates data iteration, training and validation, metrics, scheduler advancement and checkpointing; `burn-optim` maps gradients back onto module parameters using stable parameter IDs.

For Adam, the update is the familiar moving-average rule:

`mₜ = β₁ mₜ₋₁ + (1−β₁)gₜ`

`vₜ = β₂ vₜ₋₁ + (1−β₂)gₜ²`

After bias correction, parameters move approximately as `θₜ = θₜ₋₁ − lr × m̂ₜ/(√v̂ₜ + ε)`. Burn exposes optimizer state, schedules, optional weight decay, gradient clipping and gradient accumulation as separate configurable pieces. The learning rate is passed into optimizer steps from the scheduler rather than being owned as mutable optimizer configuration.

```mermaid
flowchart TD
    Data["Dataset records"] --> Load["Transform, sample and load batches"]
    Load --> Step["TrainStep: forward model"]
    Step --> Loss["Task loss"]
    Loss --> Grad["backward returns gradients"]
    Grad --> Accum["Optional gradient accumulation or clipping"]
    Accum --> Optim["Optimizer applies per-parameter update"]
    Schedule["Learning-rate scheduler"] --> Optim
    Optim --> Metric["Metrics and progress"]
    Metric --> Next["Next batch or epoch"]
    Next --> Load
    Optim --> Save["Checkpoint model, optimizer and scheduler"]
    Load --> Eval["Validation InferenceStep"]
    Eval --> Metric
```

In the example text-generation configuration, `src/training.rs` uses Adam, a Noam schedule with warmup, six-item batches, gradient accumulation, accuracy/perplexity/loss/speed/learning-rate metrics, and default checkpointers. Its inline comment says `6 * 6 = 32`; the multiplication is 36, so treat 32 as a comment typo, not the configured effective batch size (assuming full-sized batches).

## Inference flow

Inference uses the same model and backend-neutral tensor operations, but normally initializes/runs the model without autodiff. The application loads configuration and weights, converts raw input into the expected tensor representation, calls `InferenceStep` or the module’s forward method, and interprets the output. For autoregressive Transformer decoding, the caller maintains a cache: a prompt is prefetched, then each call adds the new token’s K/V projections and attends against cached keys and values. Burn’s MHA and Transformer encoder/decoder expose autoregressive cache APIs; the low-level attention primitive additionally describes fixed-capacity and paged-cache forms.

The logits-to-token policy is outside the generic module: argmax, temperature, top-k/top-p, stopping rules and streaming are application-level choices unless a higher-level library supplies them. Burn provides tensor/model execution, not a universal serving loop. The repository’s `examples/text-generation` example trains and computes per-position logits; its `InferenceStep` is not itself a complete generation API.

## Capability inventory

This list classifies what the checkout contains; a capability being present in the repository does not guarantee that every operation has an optimized implementation on every backend.

| Area | Capabilities at summary level |
|---|---|
| Tensor and numeric core | Float, integer, boolean and quantized tensor kinds; dynamic extents and devices; arithmetic, broadcasting, reshape/permute, reductions, indexing, sorting, random generation, activation functions, matrix operations and einsum/linear algebra support. |
| Neural networks | Linear and embedding layers; dropout; activation functions; batch/group/instance/layer/RMS and local-response normalization; 1-D/2-D/3-D convolutions, transposed and deformable convolution; pooling, interpolation, fold/unfold and pixel-shuffle operations; RNN/LSTM; Transformer encoders/decoders; multi-head and cross-attention. |
| Attention and decoding | Padding and attention masks, autoregressive/causal masks, attention weights and contexts, quiet softmax, cross-attention, grouped-query/multi-query low-level attention, softcap and additive-bias options in the primitive, sliding windows, autoregressive MHA/Transformer caches, and fixed-capacity/page-indexed low-level K/V caches. |
| Losses | Cross entropy, binary cross entropy, MSE, Huber/smooth-L1, Gaussian NLL, KL divergence, CTC/RNNT, cosine, hinge/margin, triplet and ranking-style objectives, plus reductions. |
| Differentiation | First-order reverse-mode autodiff via a backend decorator; explicit gradient request and backward result; checkpoint strategies for graph memory; custom backend extension hooks. |
| Optimizers | Adam, AdamW, SGD, Adagrad, Adafactor, Adan, LAMB, LBFGS, Lion, Momentum, Muon and RMSProp; parameter groups, optimizer state records, optional clipping/decay and gradient accumulation. |
| Training and evaluation | Supervised learner strategies, train/validation phases, custom loops, metrics/loggers/renderers, learning-rate schedules, early stopping, checkpointing, multi-device and distributed training strategies, and RL training support. |
| Data | Dataset abstraction and iterators; in-memory, dataframe and SQLite-oriented datasets; built-in NLP, vision and audio dataset sources; Hugging Face dataset download/import support; composable sampling, shuffle, selection, mapping and window transforms; threaded data loaders. Tokenization and batch assembly can be supplied by the application. |
| Backend and deployment | CubeCL-based CPU/GPU paths; Flex pure-Rust CPU path; runtime device choice and multiple enabled backends; CUDA, ROCm, Metal, Vulkan and WebGPU configurations; WebAssembly examples; Flex `no_std`; remote execution and remote training examples. |
| Optimization and observability | Kernel fusion on supported CubeCL routes, autotuning, low-level custom kernels, quantization utilities, IR/capture facilities, tracing/instrumentation, and operation bounds that estimate FLOPs and tensor/parameter reads and writes. These are capability paths, not a promise that all model graphs fuse. |
| Model storage and interop | Backend-neutral module records; burnpack files for model/optimizer/scheduler state; SafeTensors and PyTorch checkpoint import through `burn-store`; weight dtype policy, filtering and key remapping. ONNX import is described as a separate ecosystem project (`burn-onnx`), not a crate in this checkout. |
| Domain crates | `burn-vision` image operators/transforms/losses, `burn-signal` signal/audio operations, `burn-rl` reinforcement-learning building blocks, and `burn-linalg` higher-level linear algebra. |

## Burn and PyTorch: a practical comparison

This compares the design visible in this repository with the PyTorch ecosystem, not benchmark performance. Performance depends on the model, kernel coverage, hardware, dtype and tuning; this report did not benchmark either framework.

| Topic | Burn in this checkout | PyTorch | Trade-off |
|---|---|---|---|
| Language and safety | Rust APIs, compile-time rank/type information, ownership and Rust compiler checks; runtime backend/device selection. | Python-first user API with mature C++/CUDA internals and a broad scripting ecosystem. | Burn fits Rust systems and deployment code; Rust types/ownership raise the learning and iteration cost for Python-centric research. |
| Model portability | One backend-neutral Rust model can execute on supported Burn devices; backend features are selected through Cargo. | Models are generally backend-neutral at the Python API level, with broad CPU/GPU support and large third-party integrations. | Both offer portability. Burn gives a Rust-native path; PyTorch currently has the much larger community, model zoo and surrounding tooling. |
| Training and inference | Same module/Tensor API can be used for both; explicit returned gradient maps and composable learner/optimizer/scheduler APIs. | Mature autograd, optimizers, distributed training and training utilities, with extensive external libraries. | Burn’s unified Rust story is attractive for compact applications; PyTorch offers more ready-made workflows and integrations. |
| Compute performance strategy | CubeCL backends use shared kernels, with fusion/autotune on supported paths; Flex is eager pure Rust. | PyTorch uses native backend libraries and offers compilation/graph optimization paths; actual results depend on workload. | Burn’s cross-device kernel strategy is a merit, but users need to verify operation coverage and benchmark their target. PyTorch usually offers a broader set of highly tuned production kernels and external runtimes. |
| Hardware targets | CUDA, ROCm, Metal, Vulkan, WebGPU; CPU variants; WebAssembly and `no_std` via the Flex route, with feature-specific constraints. | Broad mature CPU and accelerator support, commonly CUDA/ROCm/MPS and related deployment formats/runtimes. | Burn has an interesting Rust/Web/Wasm range; exact support is less uniform, and ecosystem support is smaller. |
| Model import | `burn-store` imports PyTorch weights and SafeTensors into Burn module records; external `burn-onnx` provides ONNX import. | PyTorch models are native to the ecosystem; many upstream libraries publish directly usable checkpoints. | Burn can reuse weights, but import still requires matching module structure, names/shapes and conversion support. It is not a drop-in execution environment for arbitrary PyTorch models. |
| Production constraints | Rust binary and dependency feature selection can fit embedded, WebAssembly, `no_std` or service applications; pre-release APIs may still change. | Large, established deployment paths and export/runtime options; Python or LibTorch runtime constraints depend on packaging. | Burn may reduce language/runtime boundaries for a Rust product. PyTorch usually reduces model implementation effort for teams already using Python and its libraries. |
| Maturity in this snapshot | `0.23.0-pre.2`; the README says LibTorch backend was removed and names CubeCL plus Flex as the supported routes. | Mature release and large user/research base. | Treat Burn as an actively evolving framework; confirm API stability, backend support and model coverage for a production decision. |

## Notes from the code that affect interpretation

1. **A module is not automatically a fused kernel.** `burn-fusion` coordinates deferred/queued operations and `burn-cubecl-fusion` can generate optimized fused kernels, but a particular op may fall back to separate kernels or operations. Backend support checks and operation implementation determine the route.
2. **There are two attention surfaces.** The standard `MultiHeadAttention` layer is built from tensor projections, matmuls, masking and softmax. The newer lower-level `Tensor::attention` primitive has backend-specific tiled/autotuned paths and broader inference options, but no dropout. They should not be described as the same dispatch path.
3. **Cache APIs have different shapes and purposes.** High-level MHA/Transformer caches support autoregressive module use. The lower-level attention cache can keep a fixed capacity and optional pages; paging metadata is a backend operation contract, not a claim that every high-level model exposes a production KV manager.
4. **The sample text model is not a full GPT runtime.** It demonstrates a causal Transformer encoder, token/position embeddings, logits and cross-entropy training. Decoding policy and application-level generation are not part of its `InferenceStep`.
5. **Backend coverage is intentionally conditional.** README matrices and feature flags describe supported combinations; do not infer that every layer, dtype, fusion path or cache form works identically on all backends.
6. **A comment has an arithmetic error.** The text-generation training example sets batch size 6 and accumulation 6, while a nearby comment says the effective size is 32. Six times six is 36 when batches are full.

## File map for further reading

| If you want to inspect… | Start here |
|---|---|
| Public API and backends | `README.md`, `crates/burn/Cargo.toml`, `crates/burn/src/lib.rs`, `burn-book/src/building-blocks/backend.md` |
| Tensor-to-backend route | `burn-book/src/basic-workflow/model.md`, `contributor-book/src/project-architecture/tensor.md`, `crates/burn-tensor/src/bridge/kind.rs`, `crates/burn-tensor/src/tensor/module.rs`, `crates/burn-dispatch/`, `crates/burn-backend/src/backend/ops/` |
| Adding an operator or custom kernel | `contributor-book/src/guides/adding-a-new-operation-to-burn.md`, `contributor-book/src/project-architecture/backend.md`, `burn-book/src/advanced/backend-extension/` |
| Autodiff and fusion | `crates/burn-autodiff/src/`, `crates/burn-fusion/src/`, `crates/burn-ir/src/`, `crates/burn-cubecl-fusion/src/`, `contributor-book/src/project-architecture/backend.md` |
| Attention math and caches | `crates/burn-nn/src/modules/attention/mha.rs`, `cross_attention.rs`, `crates/burn-backend/src/backend/ops/modules/attention.rs`, `crates/burn-cubecl/src/kernel/attention/` |
| Transformer blocks | `crates/burn-nn/src/modules/transformer/encoder.rs`, `decoder.rs`, `pwff.rs` |
| Training and optimization | `examples/text-generation/src/model.rs`, `src/training.rs`, `crates/burn-train/src/learner/`, `crates/burn-optim/src/optim/adam.rs` |
| Saving and importing weights | `contributor-book/src/project-architecture/serialization.md`, `crates/burn-pack/`, `crates/burn-store/` |

## Validation

All five Mermaid flowcharts in this document were parsed successfully with the Python `mermaid-parser-py` library. No Rust build or framework tests were run; the validation requested here was diagram syntax validation, and the content review was source inspection at the commit listed above.
