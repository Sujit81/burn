# Burn Repository: Workflow, Modules and File Guide

**Source snapshot:** Sujit81/burn branch dev/01_race, Burn v0.23.0-pre.2 source at tag commit cc3a1d4052fc72ee96dfb9664530c837cca7a88b.
**Repository inventory:** 40 crate manifests and 2,438 tracked files before this guide is added. The exact file inventory changes as the branch changes.

## Reading scope

This guide starts with the workflow through source files, explains repository structure, lists all 40 workspace crates, and gives detailed summaries of the high-impact public interfaces and execution files. Appendix A enumerates every tracked file with a concise purpose summary under 500 words. Rust entries use file-level documentation and declared API symbols; documentation, tests, manifests and assets use their headings, contents or repository role. The main execution files receive deeper analysis in Section 4; the appendix is a searchable map, not a replacement for reading implementation details before changing behavior.

A source file can be an API boundary, a backend implementation, a test harness, or an example. Its location determines which contract it owns. For operations, trace from the public tensor/module API through the bridge, dispatch/decorators, backend contract, and concrete implementation. Do not assume that similarly named files in different backend crates contain the same optimization or feature support.

## 1. Summary workflow through files

### Tensor operation path

```mermaid
flowchart TD
    App["Application or example"]
    Facade["crates/burn/src/lib.rs"]
    Model["crates/burn-core and burn-nn"]
    API["crates/burn-tensor/src/tensor/api"]
    Bridge["crates/burn-tensor/src/bridge"]
    Dispatch["crates/burn-dispatch/src"]
    Decorators["burn-autodiff, burn-fusion, burn-router"]
    Contract["crates/burn-backend/src/backend/ops"]
    Implementations["burn-cubecl or burn-flex"]
    Runtime["CPU, CUDA, ROCm, WGPU or other enabled runtime"]

    App --> Facade --> Model --> API --> Bridge --> Dispatch
    Dispatch --> Decorators --> Contract
    Contract --> Implementations --> Runtime
```

The diagram is a conceptual route, not a promise that every operation traverses every decorator. Cargo features and the selected device determine available backends. Autodiff records operations for gradient computation; fusion can queue compatible operations; router/remote can redirect work. Some paths use backend defaults or decomposition instead of a specialized kernel.

### Training and example path

```mermaid
flowchart TD
    Data["examples or burn-dataset"]
    Batch["Batcher and tensors"]
    Model["Model modules in burn-nn"]
    Ops["Tensor API and backend execution"]
    Loss["Model loss"]
    Grad["burn-autodiff graph and backward"]
    Optim["burn-optim update"]
    Loop["burn-train learner"]
    Store["burn-store and burn-pack"]

    Data --> Batch --> Model --> Ops --> Loss --> Grad --> Optim --> Loop
    Loop --> Batch
    Loop --> Store
```

A training loop repeatedly requests batches, computes model outputs/loss, obtains gradients through the selected autodiff backend, updates parameters, and emits metrics/checkpoints. The text-generation example is a teacher-forced training/validation example: its InferenceStep calls a forward path requiring targets and computes loss. It is not a complete prompt-prefill/token-sampling engine. An application owns the decode loop and sampler.

## 2. Repository file structure

| Path | Contents and role |
|---|---|
| Cargo.toml, Cargo.lock | Workspace membership, shared dependencies, versions, lints and dependency resolution. The workspace uses resolver 3 and edition 2024 in this snapshot. |
| crates/ | 40 packages, from the public facade to tensor operations, backends, decorators, training, storage, testing and domain operations. |
| examples/ | Runnable and illustrative models/apps. They show integration patterns and backend feature selection; an example is not necessarily a production serving stack. |
| burn-book/src/ | User-facing concepts, workflows, backend setup, performance and API guides. |
| contributor-book/src/ | Contributor architecture, operation implementation, backend, testing and release guidance. |
| xtask/ | Repository task runner and validation/build/book tooling. |
| .github/ | CI workflows, pull-request templates, automation and review instructions. |
| assets/ | Images and other documentation/example assets. |
| root Markdown/config files | README, contribution policies, license, formatting, typos, benchmark and citation metadata. |

### Major crate families

- **Public model/application layer:** burn, burn-core, burn-derive, burn-nn, burn-tensor, burn-std.
- **Operation execution and backends:** burn-backend, burn-dispatch, burn-cubecl, burn-cubecl-fusion, burn-flex, burn-cpu, burn-cuda, burn-rocm, burn-wgpu, burn-einsum, burn-linalg, burn-signal, burn-vision, burn-shard, burn-backend-extension.
- **Execution decorators and transport:** burn-autodiff, burn-fusion, burn-ir, burn-router, burn-remote, burn-capture, burn-communication.
- **Training and data:** burn-dataset, burn-optim, burn-train, burn-rl.
- **Model persistence and interoperability:** burn-store, burn-pack, pytorch-reader.
- **Observability and validation:** burn-instrument, burn-instrument-macros, burn-instrument-report, burn-backend-tests, burn-no-std-tests.

## 3. Workspace module catalogue

The word “module” below means a workspace crate/package. Each entry names the crate's main responsibility and the files or directories to read first.

| Crate/module | Responsibility | First files to inspect |
|---|---|---|
| burn | Consumer-facing facade, feature gates and re-exports for tensor, nn, training, storage and backends. | crates/burn/src/lib.rs, crates/burn/Cargo.toml |
| burn-core | Core module/config/parameter abstractions that neural-network and user modules build on. | crates/burn-core/src/lib.rs, module/, config.rs, backend.rs |
| burn-derive | Procedural derives/macros for Burn module/config patterns. | crates/burn-derive/src/lib.rs, derive implementations under src/ |
| burn-nn | Neural-network layers, attention, Transformer blocks, losses, embeddings and initialization. | crates/burn-nn/src/lib.rs, modules/attention/, modules/transformer/ |
| burn-tensor | Typed tensor API, shapes/dtypes/devices, bridge operations and module-level tensor primitives. | crates/burn-tensor/src/lib.rs, tensor/api/, tensor/module.rs, bridge/ |
| burn-std | Shared core types, distributions, random operations, IDs, device settings and runtime utilities. | crates/burn-std/src/lib.rs, distribution.rs, random.rs, device_settings.rs |
| burn-backend | Backend traits, primitive tensors, devices, execution metadata, operation contracts and shared fallbacks. | crates/burn-backend/src/lib.rs, backend/base.rs, backend/ops/ |
| burn-dispatch | Runtime backend dispatch and device/decorator selection for type-erased tensors. | crates/burn-dispatch/src/lib.rs, backend.rs, device.rs, tensor.rs |
| burn-backend-extension | Procedural support for routing extension operations to backend implementations. | crates/burn-backend-extension/src/lib.rs, extension.rs, dispatch.rs, fusion.rs, remote.rs |
| burn-cubecl | Shared CubeCL backend operation implementations and kernels, compiled for supported runtimes. | crates/burn-cubecl/src/lib.rs, ops/, kernel/ |
| burn-cubecl-fusion | Fusion support and optimized kernels/inspection for CubeCL-based backends. | crates/burn-cubecl-fusion/src/lib.rs, base.rs, tune.rs |
| burn-flex | Eager, pure-Rust CPU backend with tensor layouts and operation implementations. | crates/burn-flex/src/lib.rs, backend.rs, layout.rs, ops/ |
| burn-cpu | CubeCL CPU runtime/backend selection glue. | crates/burn-cpu/src/lib.rs |
| burn-cuda | CUDA runtime/backend selection glue for shared CubeCL operations. | crates/burn-cuda/src/lib.rs |
| burn-rocm | ROCm/HIP runtime/backend selection glue for shared CubeCL operations. | crates/burn-rocm/src/lib.rs |
| burn-wgpu | WGPU runtime/backend selection glue, enabling supported graphics APIs. | crates/burn-wgpu/src/lib.rs |
| burn-autodiff | Reverse-mode differentiation backend, operation records, graph traversal, gradient maps and checkpoint strategies. | crates/burn-autodiff/src/lib.rs, backend.rs, graph/, ops/, checkpoint/ |
| burn-fusion | Fusion decorator/backend: operation client/server, queued operations, custom ops and inspection. | crates/burn-fusion/src/lib.rs, backend.rs, client.rs, server.rs, op.rs |
| burn-ir | Operation graph/intermediate representation and tensor/scalar metadata consumed by fusion/capture routes. | crates/burn-ir/src/lib.rs, operation.rs, graph.rs, builder.rs |
| burn-router | Routes operations across backend choices and interprets/captures routed graphs. | crates/burn-router/src/lib.rs, backend.rs, graph.rs, interpreter.rs |
| burn-remote | Remote backend runtime, credentials, telemetry and transport-facing execution. | crates/burn-remote/src/lib.rs, runtime.rs, credential.rs, telemetry.rs |
| burn-capture | Non-executing graph capture backend for recording operation flows. | crates/burn-capture/src/lib.rs, capture.rs |
| burn-communication | Communication primitives and external communication support used by distributed/remote flows. | crates/burn-communication/src/lib.rs, base.rs, external_comm.rs |
| burn-dataset | Dataset interfaces, transforms, batching/loaders and dataset integrations. | crates/burn-dataset/src/lib.rs, source tree by dataset/loader |
| burn-optim | Optimizers and learning-rate schedules, including parameter update logic. | crates/burn-optim/src/lib.rs, optim/ |
| burn-train | Learner orchestration, TrainStep/ValidStep loop, metrics, checkpointing and progress. | crates/burn-train/src/lib.rs, learner/, metric/, checkpoint/ |
| burn-rl | Reinforcement-learning components built on Burn model/training abstractions. | crates/burn-rl/src/lib.rs, agent/environment modules |
| burn-store | Model-record collection, filtering, key remapping, applying weights, SafeTensors/PyTorch/burnpack bridges. | crates/burn-store/src/lib.rs, collector.rs, applier.rs, bridge.rs |
| burn-pack | Burnpack binary format, reader/writer and atomic persistence primitives. | crates/burn-pack/src/lib.rs, reader.rs, writer.rs, tensor.rs |
| pytorch-reader | PyTorch .pt/.pth pickle/storage reader independent of PyTorch runtime. | crates/pytorch-reader/src/lib.rs, reader.rs, pickle_reader.rs |
| burn-einsum | Shared einsum parsing/planning logic used by tensor einsum APIs. | crates/burn-einsum/src/lib.rs, plan.rs |
| burn-linalg | Linear-algebra operations and host/CubeCL implementations for decompositions and solves. | crates/burn-linalg/src/lib.rs, ops.rs, cholesky*, solve*, svd_host.rs |
| burn-signal | Signal-processing tensor operations, including custom ops and backend-aware implementations. | crates/burn-signal/src/lib.rs, ops.rs, custom.rs |
| burn-vision | Image/vision tensor helpers such as color transforms and filters. | crates/burn-vision/src/lib.rs, tensor.rs, color.rs, filter.rs |
| burn-shard | Experimental tensor sharding and per-operation sharding/resharding rules. | crates/burn-shard/src/lib.rs, sharding.rs, resharding.rs |
| burn-instrument | Component-level runtime measurements, observer events, labels and peak metrics. | crates/burn-instrument/src/lib.rs, observer.rs, observed.rs, peaks.rs |
| burn-instrument-macros | Attribute macro for marking/arming instrumentable compute components. | crates/burn-instrument-macros/src/lib.rs, compute.rs |
| burn-instrument-report | Reads instrumentation output and reports component/device timing. | crates/burn-instrument-report/src/lib.rs, main.rs, reading.rs, components.rs |
| burn-backend-tests | Shared backend behavior, tensor, autodiff and fusion suites used to compare backend contracts. | crates/burn-backend-tests/tests/, benches/ |
| burn-no-std-tests | Compile/test targets that verify selected APIs and models under no_std constraints. | crates/burn-no-std-tests/src/lib.rs and model-specific tests |

## 4. File summaries along the main execution path

These are the high-signal files behind the workflow. Each summary explains the role of the file, the contract it owns and what it delegates. Paths are repository-relative.

### Public facade and model abstractions

| File | Summary |
|---|---|
| crates/burn/src/lib.rs | The consumer entry point. It documents the feature-gated API, common imports, backend selection, quantization and crate map, then re-exports the modules applications use. It is the best first read for understanding what Burn promises at the package boundary. It does not implement tensor kernels or prescribe a model; feature flags determine which backend/runtime types are available. |
| crates/burn-core/src/lib.rs | Collects and exposes core model/config/parameter abstractions. It connects module traits and configuration conventions used by burn-nn and user-defined models. Read this alongside module/ and config.rs to understand how models are represented, traversed, initialized and serialized. |
| crates/burn-core/src/module/base.rs | Defines the common Module behavior and parameter traversal/reconstruction model. Its contract lets Burn transform modules for devices, gradients and records without requiring each model to invent those operations. |
| crates/burn-core/src/config.rs | Implements configuration conventions and serialization-related support used by derive-generated Config types. It separates declarative model construction settings from initialized runtime tensors. |
| crates/burn-derive/src/lib.rs | Registers and exposes procedural macro implementations. The derives reduce boilerplate for Module and Config but generate code whose behavior must still satisfy the traits in burn-core. |
| crates/burn-nn/src/lib.rs | Public neural-network layer and loss exports. Module subtrees contain layer-specific behavior, so this file is an index rather than the implementation of each layer. |
| crates/burn-nn/src/initializer.rs | Initialization algorithms and dispatch for parameter creation. Initialization affects training stability and checkpoint reproducibility but is separate from forward kernels. |
| crates/burn-nn/src/modules/transformer/encoder.rs | Encoder and decoder Transformer layer/block assembly, including attention sublayers, residual/dropout/norm ordering, masks and caches. It is the main place to inspect how attention composes into a block. |
| crates/burn-nn/src/modules/transformer/decoder.rs | Decoder-side composition including causal self-attention, cross-attention to memory, feed-forward stages and cache-aware incremental calls. |
| crates/burn-nn/src/modules/transformer/pwff.rs | Position-wise feed-forward layer implementation used between attention blocks. The linear/activation/linear path is model work that remains even when attention changes. |
| crates/burn-nn/src/modules/attention/mha.rs | High-level MultiHeadAttention. It owns Q/K/V/output projections and combines score computation, masks, softmax, dropout and value aggregation. Its return includes attention weights, which can imply quadratic storage. It is not the same implementation surface as Tensor::attention. |
| crates/burn-nn/src/modules/attention/cross_attention.rs | Cross-attention module connecting query/target states to encoder key/value memory. Its separate query/key-value lengths and cache contract matter for encoder-decoder models. |
| crates/burn-nn/src/modules/attention/mask.rs | High-level attention mask construction/representation. Mask semantics at this layer should not be assumed identical to every lower-level backend mask option. |

### Tensor API, bridge, dispatch and backend contracts

| File | Summary |
|---|---|
| crates/burn-tensor/src/lib.rs | Defines the tensor crate's public surface and common types. It connects tensor APIs, devices, shapes, kinds, backend aliases and extension paths. |
| crates/burn-tensor/src/device.rs | Public runtime device identities and constructors. Device selection is how an otherwise backend-neutral model reaches CPU/GPU/runtime implementations. |
| crates/burn-tensor/src/tensor/api/base.rs | Shared Tensor API foundations: rank/type wrappers, shape/device access and common validation entry points. Other API files specialize numeric and typed operations. |
| crates/burn-tensor/src/tensor/api/float.rs | Floating tensor operations and public methods, mapping user-facing calls to bridge/backend primitives. This is a key audit point for floating math and differentiation coverage. |
| crates/burn-tensor/src/tensor/api/numeric.rs | Numeric and reduction-style operations shared across tensor kinds; operation behavior and shape rules begin at this API boundary. |
| crates/burn-tensor/src/tensor/api/check.rs | Public API validation helpers and checks. It is the natural location to confirm shape/option preconditions before dispatch. |
| crates/burn-tensor/src/tensor/module.rs | Public module-level Tensor operations, including low-level attention. It validates the high-level tensor contract and dispatches module ops without owning their concrete kernel implementation. |
| crates/burn-tensor/src/bridge/kind.rs | Type-erased BridgeTensor kind representation connecting public tensor wrappers to backend primitives. It is central to backend-neutral API dispatch. |
| crates/burn-tensor/src/bridge/ops/base.rs | Common bridge operation plumbing. Typed public calls are translated into backend-dispatchable operation requests through these bridge traits. |
| crates/burn-tensor/src/bridge/ops/float.rs | Bridge layer for floating tensor operations. It links the floating API to dispatch and backend implementations. |
| crates/burn-tensor/src/bridge/ops/autodiff.rs | Autodiff-aware bridge behavior that carries gradient-capable tensors through the public operation route. |
| crates/burn-tensor/src/execution.rs | Public execution-mode guard and statistics reader. It opens/closes execution modes through dispatch and exposes backend execution/compilation statistics; it is not the tensor operation submission path. |
| crates/burn-dispatch/src/lib.rs | Public dispatch crate exports and core aliases. |
| crates/burn-dispatch/src/backend.rs | Backend dispatch implementation/selection. It maps type-erased tensor/device requests to concrete backend operation calls. |
| crates/burn-dispatch/src/device.rs | Runtime device/backend association used by dispatch to select an implementation. |
| crates/burn-dispatch/src/tensor.rs | Type-erased tensor-side dispatch representation and operation forwarding. |
| crates/burn-backend/src/lib.rs | Exposes backend traits, primitive tensor contracts and shared operation definitions to concrete implementations. |
| crates/burn-backend/src/backend/base.rs | Core Backend trait composition and associated primitive types. This is the central backend contract: implementations must provide compatible primitive operations and device behavior. |
| crates/burn-backend/src/backend/ops/modules/base.rs | Module-operation trait contracts. Specialized model-level tensor operations such as attention are declared here and may have defaults/decompositions. |
| crates/burn-backend/src/backend/ops/modules/attention.rs | Shared exact-attention fallback/logic and cache semantics. It is important for defining what backend attention means when specialized kernels are unavailable. |
| crates/burn-backend/src/backend/primitive.rs | Primitive tensor interfaces and lower-level storage/operation expectations beneath the public tensor type. |

### Autodiff, fusion, graph IR and runtime routing

| File | Summary |
|---|---|
| crates/burn-autodiff/src/lib.rs | Public autodiff backend and gradient exports. It is the entry point to the decorator that adds reverse-mode tracking around a backend. |
| crates/burn-autodiff/src/backend.rs | Autodiff backend wrapper and operation delegation. It selects graph-recording behavior for differentiable operations and forwards primitive work to the inner backend. |
| crates/burn-autodiff/src/graph/base.rs | Graph/operation-node foundations that hold backward-relevant dependencies and execution state. |
| crates/burn-autodiff/src/graph/traversal.rs | Backward graph traversal and ordering of operation gradients. |
| crates/burn-autodiff/src/ops/tensor.rs | Differentiable tensor operation implementations and backward formulas. For a composed RACE prototype, primitive autodiff support determines whether each path has gradients. |
| crates/burn-autodiff/src/ops/module.rs | Autodiff handling for module-level backend operations; custom attention ops need an explicit gradient/recomputation contract here or a decomposition. |
| crates/burn-autodiff/src/checkpoint/strategy.rs | Checkpoint strategy selection for storing/recomputing activation state. Relevant to long-context activation memory. |
| crates/burn-fusion/src/lib.rs | Fusion backend exports and types. |
| crates/burn-fusion/src/backend.rs | Fusion decorator backend that queues eligible work and coordinates execution with its client/server. |
| crates/burn-fusion/src/client.rs | Client-side operation submission and synchronization interface used by tensors. |
| crates/burn-fusion/src/server.rs | Server-side processing/execution of queued operations. |
| crates/burn-fusion/src/op.rs | Fusion operation representation and metadata. New custom ops require a compatible representation or must stay outside the fused route. |
| crates/burn-ir/src/lib.rs | Exposes operation intermediate representation and graph types. |
| crates/burn-ir/src/operation.rs | Operation nodes/variants recorded in the IR and metadata passed to interpreters or kernel-generation paths. |
| crates/burn-ir/src/graph.rs | Graph structure and dependency tracking for operation IR. |
| crates/burn-cubecl-fusion/src/base.rs | CubeCL fusion implementation entry and backend-specific fusion behavior. |
| crates/burn-capture/src/capture.rs | Records operations in a capture-oriented backend without normal execution, supporting inspection/replay workflows. |
| crates/burn-router/src/backend.rs | Routes execution across configured backend choices; routing may wrap other decorators. |
| crates/burn-router/src/interpreter.rs | Interprets routed/captured graph operations against selected runtime backends. |
| crates/burn-remote/src/runtime.rs | Remote execution runtime and operation forwarding setup. |
| crates/burn-communication/src/base.rs | Shared communication abstractions used by remote/distributed components rather than model math itself. |

### Concrete backends and attention implementations

| File | Summary |
|---|---|
| crates/burn-cubecl/src/lib.rs | Exposes the shared CubeCL backend implementation used by multiple runtime adapters. |
| crates/burn-cubecl/src/backend.rs | Defines the CubeCL-backed backend type and its primitive/device bindings. |
| crates/burn-cubecl/src/ops/module.rs | CubeCL implementations of module-level operations such as attention and other neural-network primitives; dispatch often selects optimized kernels or a fallback. |
| crates/burn-cubecl/src/ops/numeric.rs | Numeric and cumulative operations used in tensor composition, including scans that may support a small reference implementation. A cumulative op does not guarantee a fused low-memory RACE scan. |
| crates/burn-cubecl/src/kernel/attention/ | Specialized attention kernels and selection/autotune support. These implement exact attention contracts and cannot be reused as a RACE kernel without changing the math. |
| crates/burn-cubecl/src/ops/tensor.rs | General tensor primitive implementations that connect backend contracts to CubeCL kernels/runtime. |
| crates/burn-flex/src/lib.rs | Exposes Flex backend types and feature-dependent runtime behavior. Flex is a separate pure-Rust CPU route, not an alias for CubeCL CPU. |
| crates/burn-flex/src/backend.rs | Flex backend type, primitive association and operation implementation registration. |
| crates/burn-flex/src/layout.rs | Flex tensor layout/striding representation, relevant to storage views and operation kernels. |
| crates/burn-flex/src/ops/attention.rs | Exact CPU attention implementation. It chooses naive or tiled online-softmax paths based on supported conditions; dtype/layout handling is specific to Flex. |
| crates/burn-flex/src/ops/cumulative.rs | CPU cumulative operations. Useful for a tensor-composed prefix reference, but the resulting intermediate tensors can still be large. |
| crates/burn-cpu/src/lib.rs | Selects/wires the CubeCL CPU runtime. It is distinct from the Flex backend. |
| crates/burn-cuda/src/lib.rs | CUDA runtime registration/selection glue for CubeCL operations; shared kernel logic lives primarily in burn-cubecl. |
| crates/burn-rocm/src/lib.rs | ROCm/HIP runtime glue and supported device configuration for CubeCL. |
| crates/burn-wgpu/src/lib.rs | WGPU runtime setup and backend aliases for supported graphics/device paths. |
| crates/burn-flex/src/ops/matmul.rs | Flex CPU matrix multiplication path and layout/dispatch behavior; central for LLM projections and attention score/reference throughput. |
| crates/burn-flex/src/ops/reduce.rs | Flex reductions. Softmax and normalization cost may depend on reductions and surrounding operation fusion. |

### Data, training, optimizer and model state

| File | Summary |
|---|---|
| crates/burn-dataset/src/lib.rs | Public dataset interfaces and loaders. The crate supplies data access abstractions; model-specific tokenization/packing often belongs in the example/application. |
| crates/burn-dataset/src/ | Dataset implementations, transforms, batching/loading helpers and format integrations. |
| crates/burn-train/src/lib.rs | Exposes learner, step traits, metrics, checkpointing and training components. |
| crates/burn-train/src/learner/ | Training loop orchestration: obtain batches, invoke training/validation steps, collect metrics, update optimizers/schedulers and trigger checkpoints. |
| crates/burn-train/src/metric/ | Metric types and aggregation used to report train/eval behavior. |
| crates/burn-optim/src/lib.rs | Optimizer and scheduler exports. |
| crates/burn-optim/src/optim/ | Parameter update algorithms such as Adam/AdamW variants; consumes gradients from autodiff and mutates module parameters. |
| examples/text-generation/src/model.rs | End-to-end example model definition, forward path, language-model loss and TrainStep/InferenceStep. The example demonstrates training and teacher-forced evaluation, not a full decoding runtime. |
| examples/text-generation/src/data/ | Tokenization/batching structures and target/mask creation for the example. |
| examples/text-generation/src/training.rs | Loader, optimizer, scheduler, metrics and checkpoint assembly for the example run. |
| examples/text-generation/examples/text-generation.rs | Command-line/device/backend selection for the example executable. |

### Checkpoints, instrumentation and domain extensions

| File | Summary |
|---|---|
| crates/burn-store/src/lib.rs | Public model-record and storage tooling exports. It connects module records to file formats/adapters. |
| crates/burn-store/src/collector.rs | Collects module parameters/records for save or conversion operations. |
| crates/burn-store/src/applier.rs | Applies stored tensor records back to a module while checking expected names/shapes/types. |
| crates/burn-store/src/keyremapper.rs | Renames/maps checkpoint keys for module compatibility and importer conversion. |
| crates/burn-store/src/bridge.rs | Bridges storage records and tensor/data representations. |
| crates/burn-pack/src/lib.rs | Public burnpack format types and serialization entry points. |
| crates/burn-pack/src/reader.rs | Reads burnpack structures and tensor payload metadata. |
| crates/burn-pack/src/writer.rs | Writes burnpack content; atomic.rs provides safer file replacement behavior. |
| crates/pytorch-reader/src/lib.rs | Exposes a standalone reader for PyTorch checkpoint files without requiring Python/PyTorch runtime. |
| crates/pytorch-reader/src/pickle_reader.rs | Decodes pickle-level structures used by PyTorch file metadata. |
| crates/pytorch-reader/src/storage.rs | Reads/represents tensor storage payloads referenced by checkpoint metadata. |
| crates/burn-instrument/src/lib.rs | Instrumentation API for component-level timing/observation. |
| crates/burn-instrument/src/observer.rs | Observer interface and event handling for measured components. |
| crates/burn-instrument-macros/src/compute.rs | Procedural annotation support for compute instrumentation. |
| crates/burn-instrument-report/src/main.rs | CLI entry point for turning collected measurement data into a report. |
| crates/burn-instrument-report/src/components.rs | Report-side grouping and presentation of component measurements. |
| crates/burn-linalg/src/ | Linear-algebra entry points and host/CubeCL implementations for supported factorizations and solves. |
| crates/burn-signal/src/ | Signal-processing ops and custom integration points. |
| crates/burn-vision/src/ | Vision and image tensor operations; color/filter submodules hold operation-specific behavior. |
| crates/burn-shard/src/ | Experimental tensor sharding and operation rules for split tensors/devices. |
| crates/burn-rl/src/ | Reinforcement-learning abstractions, agents and environment-facing utilities. |
| crates/burn-einsum/src/plan.rs | Parses/normalizes einsum expressions into an execution plan shared by tensor einsum operations. |
| crates/burn-backend-extension/src/ | Macro parsing, extension catalog and generated routing for custom backend operations. This scaffolding does not itself supply concrete kernels or gradients. |
| crates/burn-backend-tests/tests/ | Shared contract suites that exercise backend tensor semantics and applicable autodiff/fusion behavior; benches/ contains operation benchmarks. |
| crates/burn-no-std-tests/src/ | Compile-oriented tests/examples to catch accidental standard-library dependencies in supported configurations. |

## 5. Module summaries: how responsibilities fit together

### Public interface and model structure

The application normally depends on the burn facade, selects Cargo features, chooses a Device, and defines model structs from Module-compatible components. burn-core provides the shared module/config/parameter machinery; burn-derive reduces boilerplate; burn-nn provides layers and losses. These crates are intentionally separate: the facade is consumer convenience, core defines model conventions, and nn provides reusable neural computations.

For an LLM, application code still owns tokenizer choice, vocabulary, data packing, positional scheme, model-specific block order and decoding policy. Burn's text-generation example supplies an integration pattern, not a general LLM package. The model calls tensor operations; it does not name a concrete backend in every layer.

### Tensor API, bridge and backend contract

burn-tensor is the public tensor layer: rank-typed tensors, shapes, dtypes, device identity, validation and user-facing operations. The bridge erases concrete backend types into a dispatchable representation. burn-dispatch uses device/backend identity to forward calls. burn-backend defines the contracts and shared operation behavior concrete backends must implement.

This separation is what allows one model to use multiple backends, but it also means a custom op is a vertical feature. An operation may need a public API and boundary checks, bridge method, dispatch route, backend trait/operation, concrete kernels, autodiff behavior, fusion/IR representation, router/remote handling and shared tests. A tensor expression composed from existing operations avoids much of this plumbing but may create large intermediates or many launches.

### Differentiation, fusion and routing

burn-autodiff wraps a backend and records differentiable operations, constructs a graph, traverses it during backward, and returns gradients. Checkpoint strategies trade saved activations for recomputation. burn-fusion is a decorator that queues compatible operations; burn-cubecl-fusion supplies CubeCL-specific fused execution. burn-ir represents operations/graphs for interpreter and fusion routes. burn-router and burn-remote address backend routing and remote execution; burn-capture records a graph without normal execution. They are related decorators but not interchangeable features.

When adding an op, a mathematically correct default decomposition can provide gradients through existing primitives. A custom optimized op requires a correct backward path or recomputation contract. Fusion requires operation metadata/IR support; remote/capture routes require their operation handlers or an explicit unsupported boundary.

### Backend implementations

burn-cubecl contains shared operations/kernels for several accelerator/runtime adapters. burn-cuda, burn-rocm, burn-wgpu and burn-cpu largely select/configure runtimes for this shared backend; a file in those adapter crates is often registration glue rather than the attention kernel. Flex is its own eager pure-Rust CPU backend. Therefore “CPU” has at least two relevant paths: CubeCL CPU through Device::cpu() and Flex through Device::flex().

Backend support is per operation, shape, layout, dtype and option set. An exact attention primitive may use a specialized tiled path for eligible cases and a decomposition/default elsewhere. A backend's existence does not imply that every operation has the same feature coverage or performance.

### Training, data and state

burn-dataset gives loader and data interfaces; applications add their task-specific preparation. burn-train manages learner/step orchestration, metrics, scheduler/optimizer coordination and checkpoint triggers. burn-optim implements parameter updates. burn-store and burn-pack handle model records/formats; pytorch-reader helps import PyTorch checkpoint data. For a model change, training mechanics may stay the same while the math, gradient distribution, hyperparameter behavior and resulting model quality change.

### Specialized and engineering crates

burn-einsum and burn-linalg provide equation/planning and linear-algebra capabilities. burn-signal and burn-vision add domain operations. burn-shard is experimental multi-device tensor partitioning. burn-rl adds RL components. Instrumentation crates measure and report component/device time. burn-backend-tests and burn-no-std-tests validate shared behavior and portability constraints. These support the framework but are not normally on every model's forward path.

## 6. How to read file summaries correctly

1. Start from the public crate facade and its Cargo features.
2. Follow a specific operation from Tensor API to bridge/dispatch to backend contract.
3. Check whether autodiff, fusion, router, remote and capture paths override defaults or rely on decomposition.
4. Read the concrete operation file and kernel selection for the device you intend to run.
5. Use shared backend tests as contract evidence; do not infer support from one implementation alone.
6. Separate model/data/training flow from device execution. Example training files do not automatically define production inference.
7. For performance work, name the device route, backend, dtype, layout and eligible options in the measurement.

## 7. Relevance to the RACE attention work

The most local model change is at the context-producing attention boundary. Preserve tokenization, batch construction, embeddings, existing Q/K/V projections, RoPE, output projection, residual/MLP path, loss and optimizer. Add a separately named RACE module in the application/model layer; do not redefine Tensor::attention or silently change stock MHA.

A first tensor-composed reference can reuse Tensor operations and autodiff, but causal prefix materialization grows with sequence length and bucket count. The reviewed RACE CPU wrapper materializes both bucket-expanded values and prefix means. A long-context implementation would need a streaming/custom backend path and backward. Burn's two CPU baselines must be named separately: CubeCL CPU and Flex.

Before optimizing, freeze PaperRatio versus RepoBucketMean, assignment scale, Q/K normalization, random-plane checkpointing, masks and dropout. The RACE proof setup assumes unit-L2 Q/K, whereas current nanochat preprocessing uses RMSNorm plus scaling. Repository kernel parity is not paper-equation parity. The detailed comparison and adaptation analysis live in race_burn.md and burn_race_adaptation_analysis.md.

## 8. Fresh-eye review findings and limitations

- The workspace manifest count is 40 packages; tracked-file count at this snapshot is 2,438. The repository includes source, tests, examples, books, assets and automation, so a single prose paragraph per every file would obscure the architecture.
- This guide focuses its file-level summaries on public entry points and high-impact execution files, and identifies whole source subtrees where individual tests/ops are numerous. Use the path lists as navigation; inspect the file for the exact implementation before changing it.
- Crate labels are based on Cargo package descriptions and source entry points. Nested modules can be private implementation details and may move between releases.
- The Mermaid diagrams depict a conceptual route; not every operation traverses every decorator.
- This document is a source map, not a guarantee that an API works on every backend/feature/dtype combination.

## Appendix A. Complete tracked-file index

This appendix lists 2,439 tracked paths from the reviewed tree. Every path appears once. Each entry is a concise file-level summary (well below the 500-word ceiling); main architecture files have fuller treatment in Section 4. For source files without module documentation, the summary identifies the implementation role and declared public symbols so the file can be located and audited.

### .cargo

- **.cargo/audit.toml** — Tracked .toml file under .cargo; supports the crate, example, documentation or repository tooling in that directory.
- **.cargo/config.toml** — Tracked .toml file under .cargo; supports the crate, example, documentation or repository tooling in that directory.

### .github

- **.github/ISSUE_TEMPLATE/bug_report.md** — Documentation page. ---
- **.github/ISSUE_TEMPLATE/doc_request.md** — Documentation page. ---
- **.github/ISSUE_TEMPLATE/feature_request.md** — Documentation page. Feature description — ---
- **.github/copilot-instructions.md** — Documentation page. Copilot Code Review — See [AGENTS.md](../AGENTS.md) for layout, architecture, and conventions. These notes cover review.
- **.github/dependabot.yml** — YAML workflow/configuration.
- **.github/instructions/backend-ops.instructions.md** — Documentation page. Backend Operations — ---
- **.github/instructions/design.instructions.md** — Documentation page. Design and Scope — ---
- **.github/instructions/tests.instructions.md** — Documentation page. Tests — ---
- **.github/pull_request_template.md** — Documentation page. Pull Request Template — changelog policy in CONTRIBUTING.md.
- **.github/workflows/combine-dependabot-prs.yml** — YAML workflow/configuration named Combine Dependabot PRs; jobs/sections: schedule, workflow_dispatch, combine-prs.
- **.github/workflows/dependencies.yml** — YAML workflow/configuration named dependencies; jobs/sections: schedule, push, dependencies.
- **.github/workflows/publish.yml** — YAML workflow/configuration named publish; jobs/sections: push, workflow_dispatch, publish-burn-rl, publish-burn-vision, publish-burn-linalg, publish-burn-signal.
- **.github/workflows/staging.yml** — YAML workflow/configuration named Staging; jobs/sections: push, pins-on-main.
- **.github/workflows/stale-pr.yml** — YAML workflow/configuration named Stale Pull Requests; jobs/sections: schedule, stale-pr.
- **.github/workflows/test-gpu.yml** — YAML workflow/configuration named CI GPU; jobs/sections: workflow_dispatch, prepare-checks, linux-std-cuda-tests, linux-std-vulkan-tests, linux-std-wgpu-tests.
- **.github/workflows/test.yml** — YAML workflow/configuration named CI; jobs/sections: push, pull_request, prepare-checks, code-quality, documentation, linux-std-tests.
- **.github/workflows/valgrind.yml** — YAML workflow/configuration named valgrind; jobs/sections: schedule, valgrind.
- **.github/workflows/vulnerabilities.yml** — YAML workflow/configuration named vulnerabilities; jobs/sections: schedule, push, cargo-careful, address-sanitizer, thread-sanitizer, memory-sanitizer.

### assets

- **assets/backend-chip.png** — Binary/resource asset (.png) stored under assets; consumed by its surrounding docs, tests or examples.
- **assets/burn-symbol-colour.svg** — Image/diagram asset used by assets.
- **assets/burn-train-tui.png** — Binary/resource asset (.png) stored under assets; consumed by its surrounding docs, tests or examples.
- **assets/ci-powered-by-blaze.svg** — Image/diagram asset used by assets.
- **assets/ember-blazingly-fast.png** — Binary/resource asset (.png) stored under assets; consumed by its surrounding docs, tests or examples.
- **assets/ember-community.png** — Binary/resource asset (.png) stored under assets; consumed by its surrounding docs, tests or examples.
- **assets/ember-walking.png** — Binary/resource asset (.png) stored under assets; consumed by its surrounding docs, tests or examples.
- **assets/ember-wall.png** — Binary/resource asset (.png) stored under assets; consumed by its surrounding docs, tests or examples.
- **assets/logo-burn-full.png** — Binary/resource asset (.png) stored under assets; consumed by its surrounding docs, tests or examples.
- **assets/logo-burn-neutral.webp** — Binary/resource asset (.webp) stored under assets; consumed by its surrounding docs, tests or examples.
- **assets/logo-burn-small.png** — Binary/resource asset (.png) stored under assets; consumed by its surrounding docs, tests or examples.

### burn-book

- **burn-book/.gitignore** — Git ignore rules for local build products and workspace-generated files.
- **burn-book/.prettierrc.json** — Structured JSON data/configuration with top-level keys: printWidth, proseWrap.
- **burn-book/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **burn-book/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **burn-book/book.toml** — Tracked .toml file under burn-book; supports the crate, example, documentation or repository tooling in that directory.
- **burn-book/src/SUMMARY.md** — Documentation page; see its headings and surrounding book/navigation.
- **burn-book/src/advanced/README.md** — Documentation page. Advanced — In this section, we will go into advanced topics that extend beyond basic usage. Given Burn's
- **burn-book/src/advanced/backend-extension/README.md** — Documentation page. Backend Extension — Burn aims to be the most flexible deep learning framework. While it's crucial to maintain
- **burn-book/src/advanced/backend-extension/custom-cubecl-kernel.md** — Documentation page. Custom CubeCL Kernel — This example fuses matrix multiplication, bias addition, and ReLU into one custom operation.
- **burn-book/src/advanced/backend-extension/custom-wgpu-kernel.md** — Documentation page. Custom WGPU Kernel — This example fuses matrix multiplication, bias addition, and ReLU into one custom operation.
- **burn-book/src/advanced/no-std.md** — Documentation page. No Standard Library — In this section, you will learn how to run an ONNX inference model on an embedded system, with no
- **burn-book/src/advanced/runtime-configuration.md** — Documentation page. Runtime Configuration — Burn provides runtime configuration for matmul precision, autotuning, profiling, logging, operation
- **burn-book/src/advanced/web-assembly.md** — Documentation page. WebAssembly — Burn supports WebAssembly (WASM) execution using the `Flex` and `WebGpu` backends, allowing models
- **burn-book/src/basic-workflow/README.md** — Documentation page. Guide — This guide will walk you through the process of creating a custom model built with Burn. We will
- **burn-book/src/basic-workflow/backend.md** — Documentation page. Backend — We have effectively written most of the necessary code to train our model. However, we have not
- **burn-book/src/basic-workflow/data.md** — Documentation page. Data — Typically, one trains a model on some dataset. Burn provides a library of very useful dataset
- **burn-book/src/basic-workflow/inference.md** — Documentation page. Inference — Now that we have trained our model, the next natural step is to use it for inference.
- **burn-book/src/basic-workflow/model.md** — Documentation page. Model — The first step is to create a project and add the different Burn dependencies. Start by creating a
- **burn-book/src/basic-workflow/training-output.png** — Binary/resource asset (.png) stored under burn-book/src/basic-workflow; consumed by its surrounding docs, tests or examples.
- **burn-book/src/basic-workflow/training.md** — Documentation page. Training — We are now ready to write the necessary code to train our model on the MNIST dataset. We shall
- **burn-book/src/building-blocks/README.md** — Documentation page. Building Blocks — In this section, we'll guide you through the core elements that make up Burn. We'll walk you through
- **burn-book/src/building-blocks/autodiff.md** — Documentation page. Autodiff — Burn tensors support automatic differentiation, which is essential for training neural networks.
- **burn-book/src/building-blocks/backend.md** — Documentation page. Backend and Device — Burn's user-facing API is centered on `Tensor`, `Module`, and `Device`. These types are not generic
- **burn-book/src/building-blocks/config.md** — Documentation page. Config — For process-wide settings such as logging and fusion in `burn.toml`, see
- **burn-book/src/building-blocks/dataset.md** — Documentation page. Dataset — At its core, a dataset is a collection of data typically related to a specific analysis or
- **burn-book/src/building-blocks/dataset.png** — Binary/resource asset (.png) stored under burn-book/src/building-blocks; consumed by its surrounding docs, tests or examples.
- **burn-book/src/building-blocks/learner.md** — Documentation page. Learner — The [burn-train](https://github.com/tracel-ai/burn/tree/main/crates/burn-train) crate encapsulates
- **burn-book/src/building-blocks/lr-scheduler.md** — Documentation page. Learning Rate Scheduler — Learning rate schedulers control how the learning rate evolves during training. A scheduler is built
- **burn-book/src/building-blocks/metric.md** — Documentation page. Metric — When working with the learner, you have the option to record metrics that will be monitored
- **burn-book/src/building-blocks/module.md** — Documentation page. Module — The `Module` derive allows you to create your own neural network modules, similar to PyTorch. The
- **burn-book/src/building-blocks/optimizer.md** — Documentation page. Optimizer — Optimizers update a module's trainable parameters from their gradients. Burn provides common
- **burn-book/src/building-blocks/record.md** — Documentation page. Record — Records are how training state is saved and loaded with Burn. A record holds plain tensor data
- **burn-book/src/building-blocks/tensor.md** — Documentation page. Tensor — As previously explained in the [model section](../basic-workflow/model.md), `Tensor` has a const
- **burn-book/src/changelog.md** — Documentation page. Changelog — Changes for the next release. For published releases, see
- **burn-book/src/custom-training-loop.md** — Documentation page. Custom Training Loops — Even though Burn comes with a project dedicated to simplifying training, it doesn't mean that you
- **burn-book/src/examples.md** — Documentation page. Examples — In the [next chapter](./basic-workflow) you'll have the opportunity to implement the whole Burn
- **burn-book/src/getting-started.md** — Documentation page. Getting Started — Burn is a deep learning framework in the Rust programming language. Therefore, it goes without
- **burn-book/src/models-and-pretrained-weights.md** — Documentation page. Models and Pre-Trained Weights — The [`models`](https://github.com/tracel-ai/models) repository contains definitions of different
- **burn-book/src/motivation.md** — Documentation page. Why Burn? — Why bother with the effort of creating an entirely new deep learning framework from scratch when
- **burn-book/src/onnx-import.md** — Documentation page. ONNX Import — As deep learning evolves, interoperability between frameworks becomes crucial. Burn provides robust
- **burn-book/src/overview.md** — Documentation page. Overview — Welcome to The Burn Book 👋
- **burn-book/src/performance/README.md** — Documentation page. Performance — This section covers the key concepts you need to understand to get the most out of Burn and your
- **burn-book/src/performance/distributed-computing.md** — Documentation page. Distributed Computing — Burn supports data-parallel training across multiple devices, splitting one model across several
- **burn-book/src/performance/good-practices/README.md** — Documentation page. Performance - Best Practices — This section provides valuable insights into the performance characteristics of Burn and guides
- **burn-book/src/performance/good-practices/asynchronous-execution.md** — Documentation page. Asynchronous Execution — Most Burn backends execute tensor operations in an asynchronous manner. However, the async notation
- **burn-book/src/performance/good-practices/kernel-fusion.md** — Documentation page. Kernel Fusion — An interesting property of async execution is that it allows performance optimizations like kernel
- **burn-book/src/performance/good-practices/kernel-selection.md** — Documentation page. Kernel Selection — As mentioned earlier, complex compute-bound operations are highly non-trivial and require many
- **burn-book/src/performance/profiling.md** — Documentation page. Profiling — `burn::instrument` breaks a run of a model down by component: which parts of the model the device
- **burn-book/src/performance/quantization.md** — Documentation page. Quantization — Quantization techniques perform computations and store tensors in lower precision data types like
- **burn-book/src/saving-and-loading.md** — Documentation page. Saving and Loading Models — Saving your trained machine learning model is quite easy. As mentioned in the

### contributor-book

- **contributor-book/.gitignore** — Git ignore rules for local build products and workspace-generated files.
- **contributor-book/.prettierrc.json** — Structured JSON data/configuration with top-level keys: printWidth, proseWrap.
- **contributor-book/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **contributor-book/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **contributor-book/book.toml** — Tracked .toml file under contributor-book; supports the crate, example, documentation or repository tooling in that directory.
- **contributor-book/src/SUMMARY.md** — Documentation page; see its headings and surrounding book/navigation.
- **contributor-book/src/frequently-encountered-issues/README.md** — Documentation page. Frequently Encountered Issues — This is a collection of issues people have encountered and asked about on the
- **contributor-book/src/frequently-encountered-issues/issues-while-adding-ops.md** — Documentation page. Issues encountered while adding ops — Below are some of the issues that were encountered while adding ops to the project. If you encounter
- **contributor-book/src/getting-started/README.md** — Documentation page. Getting Started — This section is for setting up the environment and how to do basic development tasks such as running
- **contributor-book/src/getting-started/configuring-your-editor.md** — Documentation page. Configuring your editor — These steps are not required, and most of this isn't specific to Burn, but it's definitely helpful
- **contributor-book/src/getting-started/debug-options-vscode.png** — Binary/resource asset (.png) stored under contributor-book/src/getting-started; consumed by its surrounding docs, tests or examples.
- **contributor-book/src/getting-started/setting-up-the-environment.md** — Documentation page. Setting up the environment — Depending on what part of the project you plan on contributing to, there are a couple of tools to
- **contributor-book/src/getting-started/testing.md** — Documentation page. Testing — Shared tensor tests live in
- **contributor-book/src/guides/README.md** — Documentation page. Guides for Contributors — The following guides are meant to help contributors accomplish specific tasks, such as adding new operations to Burn.
- **contributor-book/src/guides/adding-a-new-operation-to-burn.md** — Documentation page. Adding a New Operation to Burn — First consider the operation's intended users and scope:
- **contributor-book/src/guides/submitting-examples.md** — Documentation page. Submitting Examples to Burn — This guide explains how to create and submit new examples to the Burn repository. Examples are a great way to demonstrate Burn's capabilities and help users understand how to use the framework effectively.
- **contributor-book/src/how-to-read-this-book.md** — Documentation page. How to read this book — Throughout this book, we maintain the following structure.
- **contributor-book/src/overview.md** — Documentation page. Overview — Welcome to The Burn Contributor's Book 👋
- **contributor-book/src/project-architecture/README.md** — Documentation page. Project Architecture — This section documents most major architectural decisions with the reasoning behind them.
- **contributor-book/src/project-architecture/backend.md** — Documentation page. Backend — The low-level `Backend` trait defines the implementation contract for tensor operations. Its
- **contributor-book/src/project-architecture/module-serialization.png** — Binary/resource asset (.png) stored under contributor-book/src/project-architecture; consumed by its surrounding docs, tests or examples.
- **contributor-book/src/project-architecture/module.md** — Documentation page. Module — Modules organize parameters into structures that can be optimized, saved, and loaded.
- **contributor-book/src/project-architecture/serialization.md** — Documentation page. Serialization — An important aspect of a deep learning framework is the ability to save and load training state to
- **contributor-book/src/project-architecture/tensor.md** — Documentation page. Tensor — The public tensor type is `Tensor<const D: usize, K = Float>`: `D` is its rank and `K` is `Float`,

### crates/burn

- **crates/burn/Cargo.toml** — Cargo package manifest for burn: Flexible and Comprehensive Deep Learning Framework in Rust
- **crates/burn/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **crates/burn/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **crates/burn/README.md** — Documentation page. Rust for Research? — <div align="center">
- **crates/burn/src/lib.rs** — crate entry point and exports # Burn Burn is a deep learning framework written in Rust. It covers tensors, automatic differentiation, neural network modules, optimizers, training and model storage, and runs Declares mod linalg, mod module, mod tensor, mod signal, mod train, mod rl, mod store, mod nn.
- **crates/burn/tests/backend_extension_remote.rs** — test source Verifies that `#[backend_extension(Remote)]` expands into a valid `impl ... for Dispatch`, including for operations with no tensor inputs (where the backend can't be selected from an input tensor — the single declared backend is used directly). Declares struct Pair, struct TupleInputs, enum Operand, struct Coords, struct Stats, trait Backend, trait SignatureBackend, trait AdGatedBackend. Representative tests: remote_backend_extension_dispatch_compiles, backend_extension_preserves_method_signatures, nested_extension_type_dispatch_compiles, enum_and_tuple_input_dispatch_compiles.
- **crates/burn/tests/backend_extension_remote_codegen.rs** — test source Runs a backend extension on the remote backend with no handwritten remote code: listing `Remote` beside `Fusion` generates the client, which ships each call as a `CustomOpIr`, and the server handlers, which rebuild the call and run it on the backend the server hosts. Declares enum Join, struct Factor, enum Operand, struct Summary, struct Weighted, enum Picked, trait LayoutBackend, enum Signed. Representative tests: generated_remote_extension_matches_local, generated_remote_extension_returns_structured_outputs, metadata_naming_self_runs_remotely, an_output_in_another_variant_than_the_ir_records_is_refused.
- **crates/burn/tests/backend_extension_runtime.rs** — test source Runtime (executing) tests for enum/struct backend extension inputs, using the CPU `Flex` backend through `Dispatch`. The `backend_extension_remote` tests are compile-only (stubbed impls, function-pointer coercions). Declares enum Operand, trait RtBackend, trait DoubleBackend, struct FloatPair, trait GradBackend. Representative tests: enum_input_runs_on_selected_backend, mixed_input_selects_backend_from_bare_tensor_when_enum_is_tensorless, all_tensorless_input_panics, associated_integer_to_float_lifts_the_concrete_result.
- **crates/burn/tests/backend_extension_shard.rs** — test source Runs a backend extension on a sharded compute device from the client and handlers `ShardedCompute` beside `Fusion` generates, with the handlers given to its Flex members. Every call is compared with the same call on one Flex device. Declares trait CenterBackend. Representative tests: a_custom_op_without_a_rule_gathers_a_split_input, a_custom_op_of_a_kind_runs_on_each_members_rows, a_custom_op_along_a_dim_broadcasts_its_further_inputs, a_collective_custom_op_runs_once_over_every_member.
- **crates/burn/tests/initializer_memory.rs** — test source Representative tests: orthogonal_initialization_uses_dynamic_pools_for_qr.
- **crates/burn/tests/profile.rs** — test source Profiling windows on a device. What these defend is the window's contract: it measures the work a closure puts on the stream, in device time, without waiting for it — so windows Declares fn one_at_a_time, fn median_of_three. Representative tests: read_inside_window_is_measured, windows_nest, later_work_stays_out, flush_runs_the_queue_inside_the_window.
- **crates/burn/tests/profile_remote.rs** — test source Profiling windows on a remote device, served in-process by the local cubecl device. Its own test binary: hosting a server declares the whole process an async Representative tests: flush_reaches_the_server_queue, a_panicking_closure_abandons_the_server_window.
- **crates/burn/tests/public_api_linalg.rs** — test source Representative tests: linalg_and_initializer_compatibility_paths_compile.
- **crates/burn/tests/public_api_signal.rs** — test source Representative tests: signal_compatibility_paths_compile.
- **crates/burn/tests/training_pipeline.rs** — test source A split model trained as a pipeline updates as one step on the whole batch does. Two fixed CPU backends stand in for two cards. Run with `cargo test -p burn --features flex,cpu --test training_pipeline`. Representative tests: a_pipelined_step_with_sgd_updates_as_a_full_batch_step, a_pipelined_step_with_adam_updates_as_a_full_batch_step, two_parts_with_no_stage_between_them_train_as_one_device, a_parameter_group_selected_by_path_matches_as_in_the_whole_model.

### crates/burn-autodiff

- **crates/burn-autodiff/Cargo.toml** — Cargo package manifest for burn-autodiff: Automatic differentiation backend for the Burn framework
- **crates/burn-autodiff/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **crates/burn-autodiff/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **crates/burn-autodiff/README.md** — Documentation page. Burn Autodiff — > Reverse-mode automatic differentiation for [Burn](https://github.com/tracel-ai/burn), as a backend decorator
- **crates/burn-autodiff/src/backend.rs** — backend contract or execution implementation Declares struct Autodiff.
- **crates/burn-autodiff/src/checkpoint/base.rs** — Rust source unit Declares struct NodeTree, fn parents, struct Checkpointer, fn retrieve_node_output, fn is_empty.
- **crates/burn-autodiff/src/checkpoint/builder.rs** — Rust source unit Declares enum CheckpointingAction, fn id, struct CheckpointerBuilder, enum ActionType, fn checkpoint, fn extend, fn build.
- **crates/burn-autodiff/src/checkpoint/mod.rs** — Rust source unit Declares mod base, mod builder, mod retro_forward, mod state, mod strategy.
- **crates/burn-autodiff/src/checkpoint/retro_forward.rs** — Rust source unit Declares trait RetroForward, struct RetroForwards, fn execute_retro_forward, fn is_empty.
- **crates/burn-autodiff/src/checkpoint/state.rs** — Rust source unit Declares type StateContent, enum State, fn to_state_content, fn into_state_content, fn n_required, struct BackwardStates, fn get_state, fn get_state_ref.
- **crates/burn-autodiff/src/checkpoint/strategy.rs** — Rust source unit Declares trait CheckpointStrategy, enum CheckpointingError, struct NoCheckpointing, struct BalancedCheckpointing.
- **crates/burn-autodiff/src/distributed.rs** — Rust source unit Declares struct DistributedGradientRegistration, fn new.
- **crates/burn-autodiff/src/grads.rs** — Rust source unit Declares type GradID, struct GradSyncContext, trait DistributedRegistration, enum BackwardMode, struct Gradients, fn new, fn new_distributed, fn consume.
- **crates/burn-autodiff/src/graph/base.rs** — Rust source unit Declares trait Step, type StepBoxed.
- **crates/burn-autodiff/src/graph/mod.rs** — Rust source unit Declares mod traversal.
- **crates/burn-autodiff/src/graph/node.rs** — Rust source unit Declares enum ComputingProperty, struct Node, type NodeRef, struct Parent, fn from_parents, fn clone_if_require_grad, struct NodeId, fn new.
- **crates/burn-autodiff/src/graph/requirement.rs** — Rust source unit Declares enum Requirement, fn is_none, fn from_nodes.
- **crates/burn-autodiff/src/graph/traversal.rs** — Rust source unit Declares struct GraphTraversal, trait TraversalItem, fn collect_steps.
- **crates/burn-autodiff/src/lib.rs** — crate entry point and exports # Burn Autodiff Reverse-mode automatic differentiation as a backend decorator. [`Autodiff`] wraps any backend `B` and records the operations needed to compute gradients. Declares mod checkpoint, mod distributed, mod grads, mod ops, mod graph, mod tensor, mod utils, mod runtime.
- **crates/burn-autodiff/src/ops/activation.rs** — operation implementation
- **crates/burn-autodiff/src/ops/backward.rs** — operation implementation Declares trait Backward, fn binary, fn unary.
- **crates/burn-autodiff/src/ops/base.rs** — operation implementation Declares struct NodeGuard, fn new, fn id, fn node_ref, fn register_step, struct OpsPrep, struct Init, struct MemoryBound.
- **crates/burn-autodiff/src/ops/bool_tensor.rs** — operation implementation
- **crates/burn-autodiff/src/ops/collective.rs** — operation implementation
- **crates/burn-autodiff/src/ops/distributed.rs** — operation implementation
- **crates/burn-autodiff/src/ops/int_tensor.rs** — operation implementation
- **crates/burn-autodiff/src/ops/maxmin.rs** — operation implementation Declares struct MaxMinDim.
- **crates/burn-autodiff/src/ops/mod.rs** — operation implementation Declares mod maxmin, mod sort.
- **crates/burn-autodiff/src/ops/module.rs** — operation implementation
- **crates/burn-autodiff/src/ops/qtensor.rs** — operation implementation
- **crates/burn-autodiff/src/ops/sort.rs** — operation implementation Declares struct SortDim.
- **crates/burn-autodiff/src/ops/tensor.rs** — operation implementation
- **crates/burn-autodiff/src/ops/transaction.rs** — operation implementation
- **crates/burn-autodiff/src/ops/transfer.rs** — operation implementation Declares trait DifferentiableTransfer, fn to_backend.
- **crates/burn-autodiff/src/runtime/client.rs** — Rust source unit Declares trait AutodiffClient, type AutodiffClientImpl.
- **crates/burn-autodiff/src/runtime/graph.rs** — Rust source unit Declares struct GraphMutexClient, struct GraphLocator, struct Graph, fn select.
- **crates/burn-autodiff/src/runtime/memory_management.rs** — Rust source unit Declares struct GraphMemoryManagement, fn extend, fn register, fn consume_node, fn free_unavailable_nodes, fn free_unused_roots, fn maybe_useful.
- **crates/burn-autodiff/src/runtime/mod.rs** — Rust source unit Declares mod graph.
- **crates/burn-autodiff/src/runtime/server.rs** — Rust source unit Declares struct AutodiffServer, trait NodeCleaner, fn extend, fn register, fn backward, fn free_unused_roots, fn maybe_useful.
- **crates/burn-autodiff/src/tensor.rs** — Rust source unit Declares struct AutodiffTensor, fn node, fn id, fn primitive, fn into_primitive, fn into_parts, type NodeRefCount, struct RootStep.
- **crates/burn-autodiff/src/utils.rs** — Rust source unit Declares fn duplicate.

### crates/burn-backend

- **crates/burn-backend/Cargo.toml** — Cargo package manifest for burn-backend: Core backend interfaces and data structures for executing tensor operations in Burn.
- **crates/burn-backend/README.md** — Documentation page. Burn Backend — > The contract between [Burn](https://github.com/tracel-ai/burn)'s tensor API and the backends that execute it
- **crates/burn-backend/src/alias.rs** — Rust source unit Declares mod tensor, type Device, type FloatTensor, type IntTensor, type BoolTensor, type QuantizedTensor.
- **crates/burn-backend/src/backend/base.rs** — backend contract or execution implementation Declares trait BackendTypes, type BackendGraph, enum GraphUnsupported, trait Backend, trait AutodiffBackend, enum DTypeUsage, type DTypeUsageSet, fn general.
- **crates/burn-backend/src/backend/description.rs** — backend contract or execution implementation What a device is, as its driver states it: the answers that cost nothing to run. Declares struct DeviceDescription, enum HardwareKind.
- **crates/burn-backend/src/backend/device.rs** — backend contract or execution implementation Declares trait DeviceOps, fn get_or_init_device_settings, fn get_device_settings, fn set_default_dtypes, struct TestDeviceA, struct TestDeviceB.
- **crates/burn-backend/src/backend/distributed/api.rs** — backend contract or execution implementation Declares fn get_backend_client_map, fn get_distributed_sync_client, fn remove_distributed_sync_client, fn start_distributed_sync_server, fn close_distributed_sync_server.
- **crates/burn-backend/src/backend/distributed/client.rs** — backend contract or execution implementation Declares enum ActionMessage, enum DistributedSyncMessage, struct DistributedSyncClient, fn new, fn register_sync_parameters, fn submit_gradient_sync, fn submit_sync_collective, fn close.
- **crates/burn-backend/src/backend/distributed/mod.rs** — backend contract or execution implementation Types and helpers for inter-device operations. Declares mod api, mod client, mod server, type DistributedParamId, struct DistributedParams.
- **crates/burn-backend/src/backend/distributed/ops.rs** — backend contract or execution implementation Declares struct TensorRef, trait DistributedOps.
- **crates/burn-backend/src/backend/distributed/server.rs** — backend contract or execution implementation Declares struct DistributedSyncServer, fn new, fn process_message.
- **crates/burn-backend/src/backend/environment.rs** — backend contract or execution implementation Where a device's compiled kernels and autotune answers are kept. A compute environment holds what a device's work compiles and tunes, so the next run reuses it rather than paying for it again. It lives in the storage Declares enum EnvironmentError, fn unsupported.
- **crates/burn-backend/src/backend/execution.rs** — backend contract or execution implementation What a device does with the work it is asked to run. A pass that only wants a workload's kernels compiled, or its autotune keys tuned, does not want the workload's results: it runs the workload once under Declares enum ProcessMode, enum StreamMode, enum ExecutionMode, struct ExecutionModeToken, struct ExecutionStatistics, struct CompilationStatistics, fn settled, struct AutotuneStatistics.
- **crates/burn-backend/src/backend/measurement.rs** — backend contract or execution implementation What a device is doing, or can do: the answers that have to run something — read its counters, look through its allocator, launch probes. Declares struct DeviceTelemetry, enum PeakKey, enum MemoryAccess, struct MatmulTile, struct Peak, enum PeakError.
- **crates/burn-backend/src/backend/memory_pools.rs** — backend contract or execution implementation What a device's dynamic memory pools held. An allocator that only grows keeps whatever page it ever needed, so a long-running workload reserves its worst moment for life. These types read Declares struct SlicedPoolReport, struct MemoryPoolUsage, struct MemoryReport.
- **crates/burn-backend/src/backend/mod.rs** — backend contract or execution implementation Declares mod ops, mod distributed.
- **crates/burn-backend/src/backend/ops/activation.rs** — operation implementation Declares trait ActivationOps.
- **crates/burn-backend/src/backend/ops/argwhere.rs** — operation implementation Declares fn argwhere_data.
- **crates/burn-backend/src/backend/ops/bool_tensor.rs** — operation implementation Declares trait BoolTensorOps.
- **crates/burn-backend/src/backend/ops/cat.rs** — operation implementation Declares fn cat_with_slice_assign.
- **crates/burn-backend/src/backend/ops/collective.rs** — operation implementation Declares trait CollectiveOps, struct EmulatedCollectives, fn float_all_reduce, fn float_all_gather, fn float_reduce_scatter, fn float_all_to_all, fn float_broadcast, fn int_all_reduce.
- **crates/burn-backend/src/backend/ops/int_tensor.rs** — operation implementation Declares trait IntTensorOps.
- **crates/burn-backend/src/backend/ops/mod.rs** — operation implementation Declares mod argwhere, mod cat, mod repeat_dim, mod sort.
- **crates/burn-backend/src/backend/ops/modules/attention.rs** — operation implementation Declares struct AttentionShapes, fn groups, fn new, fn attention_fallback, struct AttentionCache, fn attention_fallback_over_cache, fn attention_with_logsumexp_default, fn attention_backward_default.
- **crates/burn-backend/src/backend/ops/modules/base.rs** — operation implementation Declares struct AttentionBackward, struct Conv2dBackward, struct DeformConv2dBackward, struct Conv3dBackward, struct MaxPool1dBackward, struct MaxPool1dWithIndices, struct MaxPool2dBackward, struct BatchNormTrain.
- **crates/burn-backend/src/backend/ops/modules/conv.rs** — operation implementation Declares fn pad_asymmetric_conv_input, fn calculate_pool_output_shape, fn calculate_conv_output_shape, fn calculate_conv_transpose_output_shape, fn calculate_conv_padding, fn calculate_conv_output_size, fn calculate_conv_output_size_asymmetric, fn calculate_conv_output_sizes.
- **crates/burn-backend/src/backend/ops/modules/ctc.rs** — operation implementation Declares fn ctc_loss_default, fn ctc_grad_from_alpha_beta_default, fn ctc_loss_backward_default.
- **crates/burn-backend/src/backend/ops/modules/grid_sample.rs** — operation implementation Declares fn float_grid_sample_2d_ref.
- **crates/burn-backend/src/backend/ops/modules/linear.rs** — operation implementation Declares fn linear, fn linear_x_backward, fn linear_weight_backward, fn linear_bias_backward.
- **crates/burn-backend/src/backend/ops/modules/mod.rs** — operation implementation Declares mod conv, mod linear, mod attention, mod ctc, mod unfold, mod pool, mod grid_sample.
- **crates/burn-backend/src/backend/ops/modules/pool.rs** — operation implementation Declares fn avg_pool1d_from_2d, fn avg_pool1d_backward_from_2d, fn adaptive_avg_pool1d_from_2d, fn adaptive_avg_pool1d_backward_from_2d, fn max_pool1d_from_2d, fn max_pool1d_with_indices_from_2d, fn max_pool1d_with_indices_backward_from_2d.
- **crates/burn-backend/src/backend/ops/modules/unfold.rs** — operation implementation Declares fn create_unfolding_weight, fn unfold4d_using_conv2d, fn calculate_unfold_windows, fn calculate_unfold_shape.
- **crates/burn-backend/src/backend/ops/pad.rs** — operation implementation Declares fn validate_padding, fn float_pad, fn int_pad.
- **crates/burn-backend/src/backend/ops/qtensor.rs** — operation implementation Declares trait QTensorOps.
- **crates/burn-backend/src/backend/ops/repeat_dim.rs** — operation implementation Declares fn repeat_with_slice_assign.
- **crates/burn-backend/src/backend/ops/sort.rs** — operation implementation Declares fn sort, fn sort_data, fn sort_with_indices, fn argsort.
- **crates/burn-backend/src/backend/ops/tensor.rs** — operation implementation Declares trait FloatTensorOps.
- **crates/burn-backend/src/backend/ops/transaction.rs** — operation implementation Declares struct TransactionPrimitive, struct TransactionPrimitiveData, trait TransactionOps, fn new, fn execute_async, fn register_float, fn register_int, fn register_bool.
- **crates/burn-backend/src/backend/primitive.rs** — backend contract or execution implementation Declares enum TensorPrimitive, fn tensor, fn get_mut_ref, trait TensorMetadata.
- **crates/burn-backend/src/backend/profile.rs** — backend contract or execution implementation Declares struct ProfileOptions, fn flush, fn flushes, struct ProfileToken, fn profile_system_time, fn profile_with_tokens, fn profile_unsupported.
- **crates/burn-backend/src/backend/router_device_type.rs** — backend contract or execution implementation Declares enum RouterDeviceType.
- **crates/burn-backend/src/cubecl.rs** — Rust source unit Conversion helpers between burn's [`DType`] and cubecl's `ElemType` / `StorageType`, and between their `ReduceOperation`s. These are exposed as plain named functions (rather than `From`/`Into` Declares mod autotune, struct CubeCapabilities, fn elem_type_to_dtype, fn dtype_to_elem_type, fn dtype_to_storage_type, fn reduce_operation_to_cubecl.
- **crates/burn-backend/src/cubecl/autotune.rs** — Rust source unit Roofline bounds for autotune tables, shared by every cubecl-backed table so the fraction of peak a level settles for is decided in one place. Declares fn with_roofline_bounds.
- **crates/burn-backend/src/cubecl/device.rs** — Rust source unit A device's description and measurements in cubecl's words, for a backend that answers them on cubecl.
- **crates/burn-backend/src/cubecl/execution.rs** — Rust source unit The execution vocabulary in cubecl's words, for a backend that applies it on cubecl.
- **crates/burn-backend/src/lib.rs** — crate entry point and exports The contract between Burn's tensor API and the backends that execute it. Application code does not use this crate directly: it works with `burn::tensor::Tensor` and `Device`, and dispatch picks a backend at runtime. This crate is for code below that Declares mod backend, mod shape, mod slice, mod indexing, mod quantization, mod cubecl.
- **crates/burn-backend/src/quantization/mod.rs** — Rust source unit
- **crates/burn-backend/src/quantization/parameters.rs** — Rust source unit Declares struct QuantizationParametersPrimitive.
- **crates/burn-backend/src/quantization/scheme.rs** — Rust source unit Declares fn compute_range, fn compute_q_params.

### crates/burn-backend-extension

- **crates/burn-backend-extension/Cargo.toml** — Cargo package manifest for burn-backend-extension: Burn backend extension proc macro
- **crates/burn-backend-extension/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **crates/burn-backend-extension/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **crates/burn-backend-extension/README.md** — Documentation page. Burn Backend Extension — > [Burn](https://github.com/tracel-ai/burn) backend extension generation
- **crates/burn-backend-extension/src/catalog.rs** — Rust source unit Runtime backend catalog shared by generated and handwritten dispatch paths. Declares struct BackendSpec, const BACKENDS, fn expand.
- **crates/burn-backend-extension/src/derive.rs** — Rust source unit `ExtensionType` derive implementation for structs and enums crossing the dispatch boundary. Declares struct DeriveCase, struct CaseField, fn scalar_annotation, fn is_nested_extension, fn collect_cases, fn gen_case_pattern, fn gen_case_ctor, fn expand.
- **crates/burn-backend-extension/src/dispatch.rs** — Rust source unit Implementation of `#[backend_dispatch]`. This frontend validates impl blocks and lowers their methods to the operation IR shared with backend extensions. Device-selected creation remains specialized here because it has no tensor Declares fn expand.
- **crates/burn-backend-extension/src/extension.rs** — Rust source unit `#[backend_extension]` parsing, validation, and frontend-specific dispatch generation. Declares fn expand.
- **crates/burn-backend-extension/src/fusion.rs** — Rust source unit Emit an extension trait's `Fusion<B>` implementation from its parsed [`LazyTrait`], and the Fusion adapters of derived extension values. Metadata runs on the calling thread before registration; the inner backend call is deferred. Declares fn expand, fn derive, struct Outer, struct Store, enum Store.
- **crates/burn-backend-extension/src/ir.rs** — Rust source unit Normalized operation model shared by backend dispatch and backend extensions. Declares enum TensorKind, fn from_type, fn variant, fn accessor, enum InputKind, struct OperationInput, fn dispatch, fn owned_tensor.
- **crates/burn-backend-extension/src/lib.rs** — crate entry point and exports Procedural macros for Burn's runtime backend dispatch. The crate has two frontends backed by one code-generation pipeline: ```text Declares fn backend_catalog, fn backend_dispatch, fn backend_extension, fn derive_extension_type.
- **crates/burn-backend-extension/src/parse.rs** — Rust source unit The model of an extension trait's lazily executed methods, read once from their `#[fusion(...)]` annotations. `fusion` and `remote` emit from this one model: the `Fusion<B>` implementation, and the remote Declares struct LazyTrait, fn new, struct MalformedMethod, fn reported, fn unreported, struct LazyMethod, fn metadata, fn attrs.
- **crates/burn-backend-extension/src/remote.rs** — Rust source unit Emit, from an extension trait's parsed [`LazyTrait`], custom operations that travel as IR alone. The remote backend runs an operation on a server that has nothing but its `CustomOpIr`, so the IR carries every argument: tensors as inputs in declaration order (leaf order inside extension Declares fn expand, fn register, struct RemoteAdapterDerive, fn new, fn adapted_field, fn ordinary_field, fn end_case, fn finish.
- **crates/burn-backend-extension/src/routing.rs** — Rust source unit Shared routing code generation for backend dispatch and backend extensions. Both attribute macros normalize a method into [`Operation`] and use this module for the routing contract. Generated code selects a concrete backend from one routing tensor, merges the autodiff Declares enum OutputRoute, enum AutodiffFloatInputPresence, struct RoutingPaths, fn dispatch, fn extension, struct AutodiffKindMatch, struct BackendKindArms, fn backend_kind_arms.

### crates/burn-backend-tests

- **crates/burn-backend-tests/.cargo/config.toml** — Tracked .toml file under crates/burn-backend-tests/.cargo; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-backend-tests/Cargo.toml** — Cargo package manifest for burn-backend-tests: Tensor tests for Burn backends
- **crates/burn-backend-tests/README.md** — Documentation page. Burn Backend Tests — This crate provides a comprehensive suite of tests for Burn backends, covering:
- **crates/burn-backend-tests/benches/attention.rs** — Rust source unit Scaled dot-product attention benchmarks. Run with: ```bash
- **crates/burn-backend-tests/benches/binary_ops.rs** — Rust source unit Benchmarks for binary operations. Run with: ```bash
- **crates/burn-backend-tests/benches/cat_max_min_ops.rs** — Rust source unit Benchmarks for cat, max, min, int power, bool select, and grid_sample_2d. Run with: ```bash
- **crates/burn-backend-tests/benches/common/mod.rs** — Rust source unit Shared setup for benches. Mirrors `tests/common/backend.rs`: `Device::default()`, with a `#[ctor]` that pins the default float/int dtypes to `f32`/`i32` so backends that advertise a different Declares type FloatElem, type IntElem, fn sync, fn try_setup, fn report_failures, trait BencherExt.
- **crates/burn-backend-tests/benches/comparison_ops.rs** — Rust source unit Benchmarks for comparison and broadcasting operations. Run with: ```bash
- **crates/burn-backend-tests/benches/conv_ops.rs** — Rust source unit Benchmarks for convolution operations. Run with: ```bash
- **crates/burn-backend-tests/benches/conv_transpose_ops.rs** — Rust source unit Benchmarks for transposed convolution operations. Run with: ```bash
- **crates/burn-backend-tests/benches/cross_unfold_ops.rs** — Rust source unit Benchmarks for cross and unfold operations. Run with: ```bash
- **crates/burn-backend-tests/benches/cumulative_ops.rs** — Rust source unit Benchmarks for cumulative operations. Run with: ```bash
- **crates/burn-backend-tests/benches/default_ops.rs** — Rust source unit Benchmarks for default ops. These ops previously used burn's default trait implementations (TensorData round-trips, slice_assign loops, etc.) and now have direct implementations.
- **crates/burn-backend-tests/benches/deform_conv_ops.rs** — Rust source unit Benchmarks for deformable convolution. Run with: ```bash
- **crates/burn-backend-tests/benches/gather_scatter_ops.rs** — Rust source unit Benchmarks for gather/scatter operations. Run with: ```bash
- **crates/burn-backend-tests/benches/int_ops.rs** — Rust source unit Benchmarks for integer operations: cast and random. Run with: ```bash
- **crates/burn-backend-tests/benches/interpolate_ops.rs** — Rust source unit Benchmarks for interpolation operations. Run with: ```bash
- **crates/burn-backend-tests/benches/matmul.rs** — Rust source unit Benchmarks for matrix multiplication. Run with: ```bash
- **crates/burn-backend-tests/benches/norm_ops.rs** — Rust source unit Benchmarks for normalization ops. Covers `burn::nn::LayerNorm::forward`'s decomposed primitive-ops path (what you get by default from burn-nn), the backend `layer_norm` fast
- **crates/burn-backend-tests/benches/pool_ops.rs** — Rust source unit Benchmarks for pooling operations. Run with: ```bash
- **crates/burn-backend-tests/benches/quantization_ops.rs** — Rust source unit Benchmarks for quantized tensor operations. Run with: ```bash
- **crates/burn-backend-tests/benches/reduce_ops.rs** — Rust source unit Benchmarks for reduction operations. Run with: ```bash
- **crates/burn-backend-tests/benches/slice_ops.rs** — Rust source unit Benchmarks for slice operations. Run with: ```bash
- **crates/burn-backend-tests/benches/softmax_ops.rs** — Rust source unit Benchmarks comparing `B::softmax` against a manual decomposition baseline. Covers last-axis and non-last-axis cases. Run with:
- **crates/burn-backend-tests/benches/unary_ops.rs** — Rust source unit Benchmarks for unary operations. Run with: ```bash
- **crates/burn-backend-tests/cubecl.toml** — Tracked .toml file under crates/burn-backend-tests; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-backend-tests/tests/autodiff.rs** — test source Burn autodiff tests. Declares type FloatElem, type IntElem.
- **crates/burn-backend-tests/tests/autodiff/abs.rs** — test source Representative tests: should_diff_abs, should_diff_abs_no_nans, should_diff_abs_of_nan.
- **crates/burn-backend-tests/tests/autodiff/adaptive_avgpool1d.rs** — test source Representative tests: test_avg_pool1d_simple.
- **crates/burn-backend-tests/tests/autodiff/adaptive_avgpool2d.rs** — test source Representative tests: test_avg_pool2d_simple, test_avg_pool2d_output_1.
- **crates/burn-backend-tests/tests/autodiff/adaptive_avgpool3d.rs** — test source Representative tests: test_adaptive_avg_pool3d_backward_simple, test_adaptive_avg_pool3d_backward_multi_channel, test_adaptive_avg_pool3d_backward_output_1, test_adaptive_avg_pool3d_backward_dyn_filter.
- **crates/burn-backend-tests/tests/autodiff/add.rs** — test source Representative tests: should_diff_add, should_diff_add_scalar, test_add_complex_1.
- **crates/burn-backend-tests/tests/autodiff/aggregation.rs** — test source Representative tests: should_diff_mean, should_diff_sum_1, should_diff_sum_2, should_diff_mean_dim.
- **crates/burn-backend-tests/tests/autodiff/attention.rs** — test source Representative tests: attention_grads_match_composed_ops, attention_grouped_query_grads_match_repeated_kv, attention_backward_matches_autodiff_over_the_decomposed_attention.
- **crates/burn-backend-tests/tests/autodiff/avgpool1d.rs** — test source Representative tests: test_avg_pool1d_simple, test_avg_pool1d_complex, test_avg_pool1d_complex_dont_count_pad.
- **crates/burn-backend-tests/tests/autodiff/avgpool2d.rs** — test source Representative tests: test_avg_pool2d_ceil_mode_nonuniform_gradient, test_avg_pool2d_simple, test_avg_pool2d_complex, test_avg_pool2d_complex_dont_include_pad.
- **crates/burn-backend-tests/tests/autodiff/avgpool3d.rs** — test source Representative tests: test_avg_pool3d_simple_gradient, test_avg_pool3d_count_exclude_pad_gradient, test_avg_pool3d_dilation_gradient.
- **crates/burn-backend-tests/tests/autodiff/backward.rs** — test source Representative tests: test_embedding_backward.
- **crates/burn-backend-tests/tests/autodiff/batch_norm.rs** — test source Representative tests: test_batch_norm_train_gradients_match_the_decomposed_statistics, test_batch_norm_train_f16_input_gradient_with_large_reductions.
- **crates/burn-backend-tests/tests/autodiff/bridge.rs** — test source Representative tests: test_full_precision, one_hot_preserves_autodiff_device.
- **crates/burn-backend-tests/tests/autodiff/broadcast.rs** — test source Representative tests: mul_broadcast, div_broadcast, sub_broadcast, add_broadcast.
- **crates/burn-backend-tests/tests/autodiff/cast.rs** — test source Representative tests: cast_keeps_gradient_flow.
- **crates/burn-backend-tests/tests/autodiff/cat.rs** — test source Representative tests: should_diff_cat, should_diff_cat_more_than_1_dim, should_slice_grads_correctly_when_some_inputs_not_tracked.
- **crates/burn-backend-tests/tests/autodiff/ceil.rs** — test source Representative tests: should_diff_ceil.
- **crates/burn-backend-tests/tests/autodiff/checkpoint.rs** — test source Representative tests: test_autodiff_checkpoint_complicated_computation, test_autodiff_checkpoint_with_missing_requirement, test_autodiff_checkpoint_with_many_duplicates, test_autodiff_checkpoint_with_long_chain_of_eager_memory_bound.
- **crates/burn-backend-tests/tests/autodiff/complex.rs** — test source Representative tests: should_diff_full_complex_1, should_diff_full_complex_2, should_diff_full_complex_3.
- **crates/burn-backend-tests/tests/autodiff/context.rs** — test source Runtime tests for merging concrete and autodiff dispatch contexts. Included in both checkpointing variants of the shared autodiff suite, using the backend selected by `Device::default()` / `BURN_DEVICE`. Representative tests: gradient_flows_to_enabled_operand_but_not_disabled_constant, autodiff_and_tracking_states_follow_graph_transitions, tracked_state_does_not_report_consumed_tape_availability, tensor_autodiff_conversions_are_idempotent.
- **crates/burn-backend-tests/tests/autodiff/conv1d.rs** — test source Representative tests: test_conv1d_basic, test_conv1d_different_channels, test_conv1d_with_padding, test_conv1d_with_stride.
- **crates/burn-backend-tests/tests/autodiff/conv2d.rs** — test source Representative tests: test_conv2d_basic, test_conv2d_different_channels, test_conv2d_different_kernel_size, test_conv2d_different_padding.
- **crates/burn-backend-tests/tests/autodiff/conv3d.rs** — test source Representative tests: test_conv3d_basic, test_conv3d_complex, test_conv3d_groups_stride_2_no_pad, test_conv3d_asymmetric_padding_matches_explicit_padding_backward.
- **crates/burn-backend-tests/tests/autodiff/conv_transpose1d.rs** — test source Representative tests: test_conv_transpose1d_basic, test_conv_transpose1d_padding, test_conv_transpose1d_stride, test_conv_transpose1d_stride_padding_out.
- **crates/burn-backend-tests/tests/autodiff/conv_transpose2d.rs** — test source Representative tests: test_conv_transpose2d_basic, test_conv_transpose2d_padding, test_conv_transpose2d_stride, test_conv_transpose2d_stride_padding_out.
- **crates/burn-backend-tests/tests/autodiff/conv_transpose3d.rs** — test source Representative tests: test_conv_transpose3d_basic, test_conv_transpose3d_complex_groups.
- **crates/burn-backend-tests/tests/autodiff/cross.rs** — test source Representative tests: backward_basic, backward_after_sum, different_dim, backward_non_last_dim.
- **crates/burn-backend-tests/tests/autodiff/cross_entropy.rs** — test source Representative tests: test_cross_entropy_loss_grad.
- **crates/burn-backend-tests/tests/autodiff/ctc.rs** — test source Representative tests: test_ctc_loss_long_empty_target_precision, test_ctc_loss_long_sequence_grad_precision, test_ctc_loss_grad, test_ctc_loss_grad_mixed_input_lengths.
- **crates/burn-backend-tests/tests/autodiff/cummax.rs** — test source Representative tests: should_diff_cummax, should_diff_cummax_2d, should_diff_cummax_duplicate_values, should_diff_cummax_all_same.
- **crates/burn-backend-tests/tests/autodiff/cummin.rs** — test source Representative tests: should_diff_cummin, should_diff_cummin_2d, should_diff_cummin_duplicate_values, should_diff_cummin_all_same.
- **crates/burn-backend-tests/tests/autodiff/cumprod.rs** — test source Representative tests: should_diff_cumprod, should_diff_cumprod_2d, should_diff_cumprod_zero_in_middle, should_diff_cumprod_zero_at_start.
- **crates/burn-backend-tests/tests/autodiff/cumsum.rs** — test source Representative tests: should_diff_cumsum_dim0, should_diff_cumsum_dim1, should_diff_cumsum_complex.
- **crates/burn-backend-tests/tests/autodiff/deform_conv2d.rs** — test source Representative tests: test_deform_conv2d_basic, test_deform_conv2d_batched, test_deform_conv2d_different_kernel_size, test_deform_conv2d_different_padding.
- **crates/burn-backend-tests/tests/autodiff/div.rs** — test source Representative tests: should_diff_div, should_diff_div_scalar, test_div_complex_1, test_div_complex_2.
- **crates/burn-backend-tests/tests/autodiff/einsum.rs** — test source Representative tests: einsum_backward_matrix_contraction, einsum_backward_singleton_contracted_axis, einsum_backward_nonadjacent_diagonal, einsum_backward_triple_diagonal.
- **crates/burn-backend-tests/tests/autodiff/erf.rs** — test source Representative tests: should_diff_erf.
- **crates/burn-backend-tests/tests/autodiff/exp.rs** — test source Representative tests: should_diff_exp.
- **crates/burn-backend-tests/tests/autodiff/expand.rs** — test source Representative tests: should_diff_expand.
- **crates/burn-backend-tests/tests/autodiff/flip.rs** — test source Representative tests: should_diff_flip.
- **crates/burn-backend-tests/tests/autodiff/floor.rs** — test source Representative tests: should_diff_floor.
- **crates/burn-backend-tests/tests/autodiff/fmod.rs** — test source Representative tests: should_diff_fmod, should_diff_fmod_scalar.
- **crates/burn-backend-tests/tests/autodiff/gather_scatter.rs** — test source Representative tests: test_gather_grad, test_scatter_grad, test_scatter_assign_grad, test_scatter_mul_grad.
- **crates/burn-backend-tests/tests/autodiff/gather_scatter_nd.rs** — test source Representative tests: test_scatter_nd_add_grad, test_scatter_nd_assign_grad, test_gather_nd_grad, test_scatter_nd_add_grad_k_equals_d.
- **crates/burn-backend-tests/tests/autodiff/gelu.rs** — test source Representative tests: should_diff_gelu, should_diff_gelu_elementwise.
- **crates/burn-backend-tests/tests/autodiff/gradients.rs** — test source Representative tests: should_update_tensor_when_grad_replace.
- **crates/burn-backend-tests/tests/autodiff/graph_reuse.rs** — test source Backward validates consumed intermediates without rejecting reusable parameter leaves. Representative tests: backward_rejects_a_new_loss_with_consumed_ancestors, consumed_graph_is_rejected_before_an_incorrect_parameter_update, rejection_preserves_a_fresh_branch, existing_losses_cannot_reuse_a_shared_intermediate.
- **crates/burn-backend-tests/tests/autodiff/hypot.rs** — test source Representative tests: should_diff_hypot.
- **crates/burn-backend-tests/tests/autodiff/linear.rs** — test source Representative tests: should_diff_linear_with_bias, should_diff_linear_matches_matmul_decomposition.
- **crates/burn-backend-tests/tests/autodiff/log.rs** — test source Representative tests: should_diff_log.
- **crates/burn-backend-tests/tests/autodiff/log1p.rs** — test source Representative tests: should_diff_log1p.
- **crates/burn-backend-tests/tests/autodiff/log_sigmoid.rs** — test source Representative tests: should_diff_log_sigmoid.
- **crates/burn-backend-tests/tests/autodiff/mask.rs** — test source Representative tests: should_diff_mask_fill, should_diff_mask_where.
- **crates/burn-backend-tests/tests/autodiff/mask_select.rs** — test source Representative tests: test_mask_select_grad, test_mask_select_grad_empty_mask, test_mask_select_int, test_mask_select_bool.
- **crates/burn-backend-tests/tests/autodiff/matmul.rs** — test source Representative tests: should_diff_matmul, test_matmul_complex_1, test_matmul_complex_2.
- **crates/burn-backend-tests/tests/autodiff/maxmin.rs** — test source Representative tests: should_diff_max_dim, should_diff_min_dim, should_diff_min_dim_3d_dim1, dim_with_indices_grads_match_dim.
- **crates/burn-backend-tests/tests/autodiff/maxpool1d.rs** — test source Representative tests: test_max_pool1d_simple, test_max_pool1d_with_dilation, test_max_pool1d_complex, test_max_pool1d_complex_with_padding.
- **crates/burn-backend-tests/tests/autodiff/maxpool2d.rs** — test source Representative tests: test_max_pool2d_simple_1, test_max_pool2d_simple_2, test_max_pool2d_with_dilation, test_max_pool2d_complex.
- **crates/burn-backend-tests/tests/autodiff/maxpool3d.rs** — test source Representative tests: test_max_pool3d_gradient_single_winner, test_max_pool3d_with_indices_gradient, test_max_pool3d_gradient_multibatch_multichannel_scatter.
- **crates/burn-backend-tests/tests/autodiff/memory_management.rs** — test source Representative tests: test_mm_independent_trees, test_mm_crossover_trees_root_unavailable, test_mm_crossover_trees_with_referred_subtree, test_mm_three_crossover_trees_last_still_usable.
- **crates/burn-backend-tests/tests/autodiff/mod.rs** — test source
- **crates/burn-backend-tests/tests/autodiff/mul.rs** — test source Representative tests: should_diff_mul, should_diff_mul_scalar, test_mul_complex_1.
- **crates/burn-backend-tests/tests/autodiff/multithread.rs** — test source
- **crates/burn-backend-tests/tests/autodiff/nearest_interpolate.rs** — test source Representative tests: test_upsample_interpolation, test_downsample_interpolation, test_nearest_downsample_f64_precision_backward, test_nearest_asymmetric_14_to_18_backward_scatter.
- **crates/burn-backend-tests/tests/autodiff/neg.rs** — test source Representative tests: should_diff_neg.
- **crates/burn-backend-tests/tests/autodiff/nonzero.rs** — test source Representative tests: should_diff_nonzero.
- **crates/burn-backend-tests/tests/autodiff/permute.rs** — test source Representative tests: should_diff_permute.
- **crates/burn-backend-tests/tests/autodiff/pow.rs** — test source Representative tests: should_diff_powi_scalar_positive_exponent, should_diff_powi_scalar_negative_exponent, should_diff_powf_scalar, should_diff_powf.
- **crates/burn-backend-tests/tests/autodiff/quantization.rs** — test source Representative tests: should_diff_composition_over_dequantized_base, should_diff_matmul_with_quantized_rhs, should_quantize_dequantize_on_autodiff_device.
- **crates/burn-backend-tests/tests/autodiff/recip.rs** — test source Representative tests: should_diff_recip.
- **crates/burn-backend-tests/tests/autodiff/relu.rs** — test source Representative tests: should_diff_relu, should_keep_grad_for_nan_relu_output.
- **crates/burn-backend-tests/tests/autodiff/remainder.rs** — test source Representative tests: should_diff_remainder.
- **crates/burn-backend-tests/tests/autodiff/repeat_dim.rs** — test source Representative tests: should_diff_repeat_non_uniform_grad, should_diff_repeat, should_diff_repeat_multi_dim.
- **crates/burn-backend-tests/tests/autodiff/reshape.rs** — test source Representative tests: should_diff_reshape.
- **crates/burn-backend-tests/tests/autodiff/round.rs** — test source Representative tests: should_diff_round.
- **crates/burn-backend-tests/tests/autodiff/select.rs** — test source Representative tests: test_select_grad, test_select_add_grad, test_select_assign_grad, test_select_assign_mul_grad.
- **crates/burn-backend-tests/tests/autodiff/sigmoid.rs** — test source Representative tests: should_diff_sigmoid, small_neg_val_should_not_cause_grad_overflow.
- **crates/burn-backend-tests/tests/autodiff/sign.rs** — test source Representative tests: should_diff_sign.
- **crates/burn-backend-tests/tests/autodiff/slice.rs** — test source Representative tests: should_diff_matmul_with_slice, should_diff_matmul_with_slice_stepped.
- **crates/burn-backend-tests/tests/autodiff/slice_assign.rs** — test source Representative tests: should_diff_matmul_with_slice_assign, should_diff_matmul_with_slice_assign_complex, slice_assign_diff_should_give_same_results_as_cat, should_diff_slice_assign_with_step.
- **crates/burn-backend-tests/tests/autodiff/softmax.rs** — test source Representative tests: test_softmax_grad, test_log_softmax_grad, test_quiet_softmax_grad.
- **crates/burn-backend-tests/tests/autodiff/softplus.rs** — test source Representative tests: should_diff_softplus, should_diff_softplus_saturated.
- **crates/burn-backend-tests/tests/autodiff/sort.rs** — test source Representative tests: should_diff_sort, should_diff_sort_with_indices, should_diff_sort_3d_dim1.
- **crates/burn-backend-tests/tests/autodiff/sqrt.rs** — test source Representative tests: should_diff_sqrt.
- **crates/burn-backend-tests/tests/autodiff/sub.rs** — test source Representative tests: should_diff_sub, should_diff_sub_scalar, test_sub_complex_1.
- **crates/burn-backend-tests/tests/autodiff/topk.rs** — test source Representative tests: should_diff_topk, should_diff_topk_along_non_final_dim, should_diff_topk_when_k_equals_dimension_size.
- **crates/burn-backend-tests/tests/autodiff/transpose.rs** — test source Representative tests: should_diff_transpose, should_diff_swap_dims.
- **crates/burn-backend-tests/tests/autodiff/trig.rs** — test source Representative tests: should_diff_cos, should_diff_sin, should_diff_tanh, should_diff_cosh.
- **crates/burn-backend-tests/tests/autodiff/unfold.rs** — test source Representative tests: unfold_backward_accumulates_overlaps.
- **crates/burn-backend-tests/tests/autodiff_f16.rs** — test source Burn autodiff tests. Declares type FloatElem, type IntElem.
- **crates/burn-backend-tests/tests/autodiff_transfer.rs** — test source Gradients and tensor context across compute-backend transfers. This integration test uses two fixed CPU backends and covers both transfer directions and checkpointing strategies. Unlike the shared autodiff suite, it Representative tests: transfers_preserve_values_and_source_context, backward_crosses_transfer_and_accumulates_local_and_remote_branches, round_trip_and_untracked_transferred_constants_support_checkpointing, backward_rejects_an_untracked_transfer.
- **crates/burn-backend-tests/tests/bool_transfer.rs** — test source Boolean storage across CubeCL devices with different dtype support. Run with `--no-default-features --features std,cpu,wgpu --test bool_transfer`, and again with `fusion` enabled. The wgpu validation and CI suites run both configurations. Representative tests: bool_move_preserves_supported_storage_despite_destination_default, bool_move_from_cpu_preserves_strided_nonzero_values, bool_move_to_another_backend_uses_configured_fallback_for_unsupported_storage, bool_move_can_convert_to_explicitly_requested_storage_on_destination.
- **crates/burn-backend-tests/tests/common/autodiff.rs** — test source Declares struct AutodiffDevice, fn new.
- **crates/burn-backend-tests/tests/common/backend.rs** — test source Declares mod prelude, type TestTensor, type TestTensorInt, type TestTensorBool.
- **crates/burn-backend-tests/tests/common/tensor.rs** — test source
- **crates/burn-backend-tests/tests/compute_environment.rs** — test source Tests of the compute environments a device keeps its compiled kernels and autotune answers in: [`ComputeEnvironment`]. Kept in its own test binary because the cubecl runtimes keep one active Declares type FloatElem, type IntElem. Representative tests: a_saved_environment_holds_its_work_and_loads_back, activating_answers_the_environment_it_replaces, the_active_environment_is_not_replaced, an_environment_is_not_forked_into_itself.
- **crates/burn-backend-tests/tests/cubecl.rs** — test source CubeCL kernel tests. Declares struct ReferenceDevice, fn new.
- **crates/burn-backend-tests/tests/cubecl/avg_pool2d.rs** — test source Representative tests: avg_pool2d_should_match_reference_backend, avg_pool2d_backward_should_match_reference_backend.
- **crates/burn-backend-tests/tests/cubecl/bernoulli.rs** — test source Representative tests: number_of_1_proportional_to_prob, wald_wolfowitz_runs_test.
- **crates/burn-backend-tests/tests/cubecl/broadcast.rs** — test source Representative tests: broadcast_add_zero_against_one_trailing, broadcast_add_one_against_zero_trailing, broadcast_add_zero_against_one_leading, broadcast_add_zero_against_zero.
- **crates/burn-backend-tests/tests/cubecl/cast.rs** — test source Representative tests: should_cast_int_to_float, should_cast_bool_to_int, should_cast_bool_to_float.
- **crates/burn-backend-tests/tests/cubecl/cat.rs** — test source Representative tests: cat_should_match_reference_backend_dim0, cat_should_match_reference_backend_dim1, cat_should_support_uneven_launch.
- **crates/burn-backend-tests/tests/cubecl/clamp.rs** — test source Representative tests: clamp_should_match_reference.
- **crates/burn-backend-tests/tests/cubecl/contiguous.rs** — test source Declares fn into_contiguous_match_reference_backend_1.
- **crates/burn-backend-tests/tests/cubecl/conv1d.rs** — test source Representative tests: conv1d_end_padding_should_match_reference_backend.
- **crates/burn-backend-tests/tests/cubecl/conv2d.rs** — test source Representative tests: conv2d_should_match_reference_backend, conv2d_end_padding_should_match_reference_backend, conv2d_depthwise_end_padding_should_match_reference_backend, conv2d_depthwise_weight_backward_batch_one_should_match_reference_backend.
- **crates/burn-backend-tests/tests/cubecl/conv3d.rs** — test source Representative tests: conv3d_should_match_reference_backend.
- **crates/burn-backend-tests/tests/cubecl/conv_backward_data.rs** — test source Convolution data-gradient reference comparisons and half-precision accuracy tests. Only the input is tracked in the reference comparisons, so no weight gradient is mixed in. Representative tests: conv1d_dgrad_should_match_reference_backend, conv1d_dgrad_dense_im2col_should_match_reference_backend, conv1d_dgrad_strided_dilated_grouped_should_match_reference_backend, conv1d_dgrad_end_padding_should_match_reference_backend.
- **crates/burn-backend-tests/tests/cubecl/conv_transpose2d.rs** — test source Representative tests: conv_transpose2d_should_match_reference_backend, conv_transpose2d_stride_beyond_kernel_extent_should_match_reference_backend, conv_transpose2d_half_precision_should_preserve_small_contributions.
- **crates/burn-backend-tests/tests/cubecl/conv_transpose3d.rs** — test source Representative tests: conv_transpose3d_should_match_reference_backend, conv_transpose3d_every_option_should_match_reference_backend.
- **crates/burn-backend-tests/tests/cubecl/cross.rs** — test source Representative tests: test_cross_product, test_cross_product_zeros, test_cross_product_batch, test_cross_product_invalid_dimension.
- **crates/burn-backend-tests/tests/cubecl/gather.rs** — test source Representative tests: gather_should_work_with_multiple_workgroups_dim0, gather_should_work_with_multiple_workgroups_dim1.
- **crates/burn-backend-tests/tests/cubecl/interpolate_nearest.rs** — test source Declares fn nearest_interpolate_should_match_reference_backend.
- **crates/burn-backend-tests/tests/cubecl/mask_fill.rs** — test source Representative tests: mask_fill_should_broadcast_to_empty_output, mask_fill_should_match_reference_backend, mask_fill_inplace_should_match_reference_backend, mask_fill_should_broadcast_scalar_to_larger_mask.
- **crates/burn-backend-tests/tests/cubecl/mask_where.rs** — test source Representative tests: mask_where_should_broadcast_rows_and_columns, mask_where_should_match_reference_backend, mask_where_inplace_lhs_should_match_reference_backend, mask_where_inplace_rhs_should_match_reference_backend.
- **crates/burn-backend-tests/tests/cubecl/matmul.rs** — test source Representative tests: matmul_double_unit_transposed_rhs_should_match_reference, matmul_vec_mat_transposed_rhs_should_match_reference, matmul_transposed_operands_single_row_should_match_reference, matmul_tall_matrix_should_not_overflow_stack.
- **crates/burn-backend-tests/tests/cubecl/max_pool2d.rs** — test source Declares fn max_pool2d_should_match_reference_backends, fn max_pool2d_with_indices_should_match_reference_backend.
- **crates/burn-backend-tests/tests/cubecl/max_pool2d_backward.rs** — test source Declares fn max_pool2d_with_indices_backward_should_match_reference_backend.
- **crates/burn-backend-tests/tests/cubecl/mod.rs** — test source
- **crates/burn-backend-tests/tests/cubecl/normal.rs** — test source Representative tests: empirical_mean_close_to_expectation, normal_respects_68_95_99_rule.
- **crates/burn-backend-tests/tests/cubecl/quantization/bytes.rs** — test source Representative tests: bytes_packed_along_an_outer_axis_load_on_flex_unchanged, flex_quantizes_to_the_bytes_a_device_writes.
- **crates/burn-backend-tests/tests/cubecl/quantization/mod.rs** — test source
- **crates/burn-backend-tests/tests/cubecl/quantization/quantize_dequantize.rs** — test source Representative tests: should_quantize_dequantize_symmetric_arange_q8s_packed, should_quantize_dequantize_symmetric_arange_q8f_packed, should_quantize_dequantize_symmetric_arange_q4s_packed, should_quantize_dequantize_symmetric_arange_q4f_packed.
- **crates/burn-backend-tests/tests/cubecl/quantization/reshape.rs** — test source Representative tests: should_quantize_dequantize_per_block_reshaped_1d_q8s_native, should_quantize_dequantize_per_block_unsqueezed_q8s_packed, q8s_reshape_matches_dequantize_then_reshape, q4s_reshape_matches_dequantize_then_reshape.
- **crates/burn-backend-tests/tests/cubecl/quantization/slice.rs** — test source Representative tests: should_slice_1d_full, should_slice_1d_range, should_slice_2d_rows, should_slice_2d_cols.
- **crates/burn-backend-tests/tests/cubecl/reduce.rs** — test source Representative tests: reduction_argmax_should_match_reference_backend, reduction_argtopk_simple, reduction_argtopk_1d, reduction_argtopk_3d_dim0.
- **crates/burn-backend-tests/tests/cubecl/repeat_dim.rs** — test source Representative tests: repeat_dim_0_few_times, repeat_dim_1_few_times, repeat_dim_2_few_times, repeat_dim_2_many_times.
- **crates/burn-backend-tests/tests/cubecl/scatter.rs** — test source Representative tests: scatter_add_handles_nan_and_infinity, scatter_add_should_match_reference_2d_dim0, scatter_add_should_match_reference_2d_dim1, scatter_add_should_match_reference_3d_dim0.
- **crates/burn-backend-tests/tests/cubecl/scatter_nd.rs** — test source Representative tests: scatter_nd_should_work_with_leading_batch_dim_one, scatter_nd_should_work_with_non_contiguous_values.
- **crates/burn-backend-tests/tests/cubecl/select.rs** — test source Representative tests: select_should_work_with_multiple_workgroups.
- **crates/burn-backend-tests/tests/cubecl/select_assign.rs** — test source Representative tests: select_add_should_match_reference_2d_dim0, select_add_should_match_reference_2d_dim1, select_add_should_match_reference_3d_dim0, select_add_3d_dim1_with_strided_values.
- **crates/burn-backend-tests/tests/cubecl/slice.rs** — test source Representative tests: slice_should_work_with_multiple_workgroups, slice_with_32b_aligned_end_remains_a_view.
- **crates/burn-backend-tests/tests/cubecl/slice_assign.rs** — test source Representative tests: slice_assign_should_work_with_multiple_workgroups.
- **crates/burn-backend-tests/tests/cubecl/unary.rs** — test source Representative tests: tanh_should_not_have_numerical_bugs_on_macos.
- **crates/burn-backend-tests/tests/cubecl/uniform.rs** — test source Representative tests: values_all_within_interval_default, values_all_within_interval_uniform, at_least_one_value_per_bin_uniform, runs_test.
- **crates/burn-backend-tests/tests/device_queries.rs** — test source Tests of what a device answers about itself: its description, its capabilities, and its measurements. Run with the `remote` feature, the server answers them. Declares type FloatElem, type IntElem. Representative tests: a_device_describes_itself, the_default_wgpu_selector_has_no_description, a_telemetry_reading_answers, the_memory_report_holds_a_live_tensor.
- **crates/burn-backend-tests/tests/execution_mode.rs** — test source Tests of the execution modes a device opens with [`Device::mode`]. Kept in its own test binary because a process mode that discards launches applies to the whole process on the cubecl runtimes, including the launches Declares type FloatElem, type IntElem. Representative tests: a_stream_in_execute_runs_inside_a_discarding_pass, tuning_statistics_include_the_compile_pass, work_registered_before_the_mode_opens_runs, work_registered_under_the_mode_counts_whoever_closes_it.
- **crates/burn-backend-tests/tests/fusion/cat.rs** — test source Tests that `Cat` fuses with following element-wise operations into a single kernel and computes correct values, including along the vectorization axis — which is the last dimension only while the block's reference is in logical dimension order. Representative tests: cat_then_elementwise_fuses_into_single_kernel, cat_last_dim_with_unaligned_segments_fuses_and_computes_correctly, cat_three_inputs_middle_dim_computes_correctly, cat_of_computed_input_splits_but_computes_correctly.
- **crates/burn-backend-tests/tests/fusion/dequantize.rs** — test source Representative tests: dequantize_is_unchanged_by_input_drop.
- **crates/burn-backend-tests/tests/fusion/fusion_f16_broadcast.rs** — test source Regression test for fusion broadcast bug with conv + manual BN. Bug: When two parallel branches each do conv(64→256) followed by manual batch-norm (sub, div-by-sqrt, mul, add with [1,C,1,1] broadcast params), Representative tests: fusion_f16_two_branch_conv_manual_bn.
- **crates/burn-backend-tests/tests/fusion/fusion_f16_write_vectorization.rs** — test source Regression test for fusion kernel vector_size mismatch on output writes. Bug: When a fused kernel's computation width (config.width) differs from an output tensor's registered vector_size, the SPIR-V store uses the wrong type Representative tests: fusion_f16_two_branch_conv_bn_add_matches_reference.
- **crates/burn-backend-tests/tests/fusion/fusion_shape.rs** — test source Tests that assert on *which* operations were fused together, not just output values. These tests install a [`FusionInspector`], run a sequence of tensor ops, and then inspect the captured [`FusionReport`]s to check that the expected operations ended Representative tests: elementwise_add_then_exp_fuses_into_single_kernel, sync_between_ops_splits_into_separate_kernels, chained_elementwise_ops_fuse_together, elementwise_and_creation_into_single_kernel.
- **crates/burn-backend-tests/tests/fusion/gather.rs** — test source Representative tests: smaller_gather_indices_with_strided_operands_fuse, smaller_gather_indices_on_last_axis_fuse, smaller_gather_indices_broadcast_in_fused_epilogue.
- **crates/burn-backend-tests/tests/fusion/inplace.rs** — test source Tests that fused kernels actually write in-place (`HandleOutput::Alias`) when they can. Aliasing produces identical values to allocating a fresh output, so value-based tests cannot catch a regression — the whole mechanism silently died for over a year without a Representative tests: consuming_elemwise_chain_writes_inplace, broadcast_elemwise_writes_inplace_and_computes_correctly, zero_stride_singleton_with_broadcast_computes_correctly, read_only_input_is_not_written_inplace.
- **crates/burn-backend-tests/tests/fusion/int_bitwise.rs** — test source Representative tests: int_bitwise_chain_and_float_cast_fuse_into_single_kernel.
- **crates/burn-backend-tests/tests/fusion/matmul.rs** — test source Representative tests: matvec_then_add_should_compute_every_row, matmul_then_add_owned_tensor_should_write_the_sum.
- **crates/burn-backend-tests/tests/fusion/matmul_epilogue_view.rs** — test source A fused matmul whose element-wise epilogue reads a transposed view. The matmul loads a transposed operand along its contiguous dimension, the second to last. When the epilogue reads the same operand, it shares the input's vector size but applies it Representative tests: matmul_epilogue_reads_transposed_view_last.
- **crates/burn-backend-tests/tests/fusion/mod.rs** — test source Declares fn test_stream.
- **crates/burn-backend-tests/tests/fusion/nhwc_relayout.rs** — test source Representative tests: fusion_test_elementwise_operation_followed_by_max_pool2d, fusion_test_elementwise_max_pool2d_vectorized_widths, fusion_test_elementwise_max_pool2d_noncontiguous_input, fusion_test_elementwise_operation_followed_by_interpolate_nearest.
- **crates/burn-backend-tests/tests/fusion/padded_layout.rs** — test source Representative tests: padded_channels_last_input_fuses_and_computes_correctly.
- **crates/burn-backend-tests/tests/fusion/reduce_broadcasted.rs** — test source Representative tests: test_reduce_broadcasted_1, test_reduce_broadcasted_2, test_reduce_broadcasted_empty_axis, test_reduce_broadcasted_3.
- **crates/burn-backend-tests/tests/fusion/reduce_logical.rs** — test source Fusion-path correctness for `any`/`all` reductions. Under `Fusion<CubeBackend>` these route through the recorded `AnyDim`/`AllDim` IR into cubek's dedicated Any (max-of-flags) / All (min-of-flags) instruction, Representative tests: bool_any_dim_fused, bool_all_dim_fused, float_any_dim_fused, float_all_dim_fused.
- **crates/burn-backend-tests/tests/fusion/select.rs** — test source Tests that a fused `select` reads its input at the coordinates of its own output. Representative tests: select_then_wider_elementwise_reads_the_selected_index, singleton_select_is_independent_of_unrelated_wide_operations.
- **crates/burn-backend-tests/tests/gather_tune.rs** — test source Tests that tuning a fused gather never reads through indices a discarded launch left. Kept in its own test binary because `CompileAndAutotune` discards ordinary launches on every thread and device, including those of unrelated tests. Declares type FloatElem, type IntElem. Representative tests: tuning_a_fused_gather_never_reads_through_unwritten_indices.
- **crates/burn-backend-tests/tests/graph_capture.rs** — test source Graph capture/replay integration tests for the closure-based [`capture`](burn_tensor::capture) API. On a backend with hardware graph support (CUDA/HIP) the capture records the Declares type FloatElem, type IntElem. Representative tests: capture_replay_matches_eager, capture_output_is_stable, capture_reports_why_it_falls_back.
- **crates/burn-backend-tests/tests/ir_capture.rs** — test source Tests for capturing operation graphs and declaring their inputs and outputs. Representative tests: test_capture_scope_boundary_helpers_single_io, test_capture_scope_boundary_helpers_tuple_multi_io, test_capture_scope_inner_tensor_as_input_fails, test_capture_scope_boundary_helpers_flex_transfer.
- **crates/burn-backend-tests/tests/memory_cleaning.rs** — test source Tests that the fusion backend releases every tensor handle once the corresponding [`FusionTensor`](burn_fusion::FusionTensor) wrappers are dropped; both for tensors that live on a single stream and for tensors that are shared across streams. Declares type FloatElem, type IntElem, fn test_stream. Representative tests: single_stream_drop_frees_all_handles, into_data_releases_source_handle, clone_then_drop_frees_handle_once, cross_stream_shared_tensor_released.
- **crates/burn-backend-tests/tests/tensor.rs** — test source Burn backend tensor tests. Declares type FloatElem, type IntElem.
- **crates/burn-backend-tests/tests/tensor/bool/mod.rs** — test source
- **crates/burn-backend-tests/tests/tensor/bool/ops/all.rs** — test source Representative tests: test_all, test_all_dim, test_all_with_bool_from_lower_equal.
- **crates/burn-backend-tests/tests/tensor/bool/ops/any.rs** — test source Representative tests: test_any, test_any_dim.
- **crates/burn-backend-tests/tests/tensor/bool/ops/argwhere_nonzero.rs** — test source Representative tests: test_argwhere_1d, test_argwhere_2d, test_argwhere_3d, test_nonzero_1d.
- **crates/burn-backend-tests/tests/tensor/bool/ops/cast.rs** — test source Representative tests: cast_bool_to_int_with_dtype, cast_bool_to_float_with_dtype, test_bool_into_int_flipped, test_bool_into_float_flipped.
- **crates/burn-backend-tests/tests/tensor/bool/ops/cat.rs** — test source Representative tests: should_support_cat_ops_bool, should_support_cat_with_empty_tensor_bool.
- **crates/burn-backend-tests/tests/tensor/bool/ops/comparison.rs** — test source Representative tests: should_support_bool_equal, should_support_bool_not_equal, should_support_bool_equal_broadcast, should_support_bool_not_equal_broadcast.
- **crates/burn-backend-tests/tests/tensor/bool/ops/create_like.rs** — test source Representative tests: should_support_empty_like, should_support_zeros_like, should_support_ones_like.
- **crates/burn-backend-tests/tests/tensor/bool/ops/expand.rs** — test source Representative tests: expand_2d_bool, expand_bool_after_flip.
- **crates/burn-backend-tests/tests/tensor/bool/ops/flip.rs** — test source Representative tests: flip_bool.
- **crates/burn-backend-tests/tests/tensor/bool/ops/full.rs** — test source Representative tests: test_tensor_full.
- **crates/burn-backend-tests/tests/tensor/bool/ops/gather_scatter.rs** — test source Representative tests: should_scatter_1d_bool, should_gather_1d_dim0_bool, should_scatter_assign_bool, should_scatter_or_bool_for_add_and_max.
- **crates/burn-backend-tests/tests/tensor/bool/ops/gather_scatter_nd.rs** — test source Representative tests: test_bool_gather_nd_elements, test_bool_gather_nd_slices, test_bool_scatter_nd_assign, test_bool_scatter_nd_or_for_add_and_max.
- **crates/burn-backend-tests/tests/tensor/bool/ops/init.rs** — test source Representative tests: should_support_bool_empty, should_support_bool_zeros, should_support_bool_ones, should_load_bool_from_data_forcing_native_store.
- **crates/burn-backend-tests/tests/tensor/bool/ops/logical.rs** — test source Representative tests: test_bool_and, test_bool_or, test_bool_xor, test_bool_or_vec.
- **crates/burn-backend-tests/tests/tensor/bool/ops/mask.rs** — test source Representative tests: should_support_bool_mask_where_ops, should_support_bool_mask_fill_broadcast_input_smaller_than_mask, should_support_bool_mask_fill_ops.
- **crates/burn-backend-tests/tests/tensor/bool/ops/mask_select.rs** — test source Representative tests: test_mask_select_bool.
- **crates/burn-backend-tests/tests/tensor/bool/ops/mod.rs** — test source
- **crates/burn-backend-tests/tests/tensor/bool/ops/movedim.rs** — test source Representative tests: movedim_bool, vec_input_bool.
- **crates/burn-backend-tests/tests/tensor/bool/ops/permute.rs** — test source Representative tests: permute_bool.
- **crates/burn-backend-tests/tests/tensor/bool/ops/repeat.rs** — test source Representative tests: should_support_bool_repeat_ops_one_dimension, should_support_bool_repeat_on_many_dimension.
- **crates/burn-backend-tests/tests/tensor/bool/ops/repeat_dim.rs** — test source Representative tests: should_support_bool_repeat_ops, should_support_bool_repeat_on_dims_larger_than_1, should_keep_dtype_on_repeat_dim_0_times.
- **crates/burn-backend-tests/tests/tensor/bool/ops/reshape.rs** — test source Representative tests: should_support_reshape_bool.
- **crates/burn-backend-tests/tests/tensor/bool/ops/select.rs** — test source Representative tests: should_select_bool_tensor_1d, should_select_bool_tensor_2d, should_select_add_bool_tensor, should_select_add_bool_overlapping_indices.
- **crates/burn-backend-tests/tests/tensor/bool/ops/stack.rs** — test source Representative tests: should_support_stack_ops_bool.
- **crates/burn-backend-tests/tests/tensor/bool/ops/take.rs** — test source Representative tests: should_take_bool_tensor, should_take_bool_tensor_with_2d_indices.
- **crates/burn-backend-tests/tests/tensor/bool/ops/transpose.rs** — test source Representative tests: should_support_transpose_bool, should_support_swap_dims_bool.
- **crates/burn-backend-tests/tests/tensor/bool/ops/tri_mask.rs** — test source Representative tests: square_diag, square_diag_offset, square_tri_upper, square_tri_upper_offset.
- **crates/burn-backend-tests/tests/tensor/bool/ops/unfold.rs** — test source Representative tests: test_unfold_bool.
- **crates/burn-backend-tests/tests/tensor/clone_invariance.rs** — test source Declares trait CloneInvarianceTest.
- **crates/burn-backend-tests/tests/tensor/collective.rs** — test source Representative tests: should_all_reduce, should_all_gather, should_reduce_scatter, should_all_to_all.
- **crates/burn-backend-tests/tests/tensor/extract_inplace.rs** — test source Representative tests: test_extract_swap, test_inplace, test_extract_swap, test_inplace.
- **crates/burn-backend-tests/tests/tensor/float/activation/celu.rs** — test source Representative tests: test_celu_d2, test_celu_with_alpha.
- **crates/burn-backend-tests/tests/tensor/float/activation/elu.rs** — test source Representative tests: test_elu, test_elu_alpha.
- **crates/burn-backend-tests/tests/tensor/float/activation/gelu.rs** — test source Representative tests: test_gelu, test_gelu_d1.
- **crates/burn-backend-tests/tests/tensor/float/activation/glu.rs** — test source Representative tests: test_glu_d3, test_glu_negative_dim.
- **crates/burn-backend-tests/tests/tensor/float/activation/hard_sigmoid.rs** — test source Representative tests: test_hard_sigmoid, test_hard_sigmoid_overflow.
- **crates/burn-backend-tests/tests/tensor/float/activation/hardtanh.rs** — test source Representative tests: test_hardtanh_default_d2, test_hardtanh_custom_range.
- **crates/burn-backend-tests/tests/tensor/float/activation/leaky_relu.rs** — test source Representative tests: test_leaky_relu_d2, test_leaky_relu_d1.
- **crates/burn-backend-tests/tests/tensor/float/activation/log_sigmoid.rs** — test source Representative tests: test_log_sigmoid, test_log_sigmoid_d1, test_log_sigmoid_numerical_stability.
- **crates/burn-backend-tests/tests/tensor/float/activation/log_softmax.rs** — test source Representative tests: test_log_softmax_d2, test_log_softmax_negative_dim.
- **crates/burn-backend-tests/tests/tensor/float/activation/mish.rs** — test source Representative tests: test_mish.
- **crates/burn-backend-tests/tests/tensor/float/activation/mod.rs** — test source
- **crates/burn-backend-tests/tests/tensor/float/activation/prelu.rs** — test source Representative tests: test_prelu_2_dimension, test_prelu_2_dimension_scalar_weight, test_prelu_positives, test_prelu_zero_weight.
- **crates/burn-backend-tests/tests/tensor/float/activation/quiet_softmax.rs** — test source Representative tests: test_quiet_softmax_d2, test_quiet_softmax_negative_dim, test_quiet_softmax_all_negative_infinity_last_dim, test_quiet_softmax_all_negative_infinity_first_dim.
- **crates/burn-backend-tests/tests/tensor/float/activation/relu.rs** — test source Representative tests: test_relu_d2, test_relu_d1, test_relu_nan_propagation, test_relu_nan_propagation_large_input.
- **crates/burn-backend-tests/tests/tensor/float/activation/relu6.rs** — test source Representative tests: test_relu6_d2, test_relu6_at_boundaries.
- **crates/burn-backend-tests/tests/tensor/float/activation/selu.rs** — test source Representative tests: test_selu, test_selu_zero.
- **crates/burn-backend-tests/tests/tensor/float/activation/sigmoid.rs** — test source Representative tests: test_sigmoid, test_sigmoid_d1, test_sigmoid_overflow.
- **crates/burn-backend-tests/tests/tensor/float/activation/silu.rs** — test source Representative tests: test_silu.
- **crates/burn-backend-tests/tests/tensor/float/activation/softmax.rs** — test source Representative tests: test_softmax_d2, test_softmax_negative_dim, test_softmax_d1, test_softmax_d2_varied.
- **crates/burn-backend-tests/tests/tensor/float/activation/softmin.rs** — test source Representative tests: test_softmin_d2, test_softmin_negative_dim.
- **crates/burn-backend-tests/tests/tensor/float/activation/softplus.rs** — test source Representative tests: test_softplus_large_values_do_not_overflow, test_softplus_small_values_do_not_underflow, test_softplus_with_threshold, test_softplus_d2.
- **crates/burn-backend-tests/tests/tensor/float/activation/softsign.rs** — test source Representative tests: test_softsign, test_softsign_zero.
- **crates/burn-backend-tests/tests/tensor/float/activation/tanh_activation.rs** — test source Representative tests: test_tanh.
- **crates/burn-backend-tests/tests/tensor/float/activation/tanhshrink.rs** — test source Representative tests: test_tanhshrink_d2.
- **crates/burn-backend-tests/tests/tensor/float/activation/threshold.rs** — test source Representative tests: test_threshold_d2, test_threshold_zero_matches_relu.
- **crates/burn-backend-tests/tests/tensor/float/activation/thresholded_relu.rs** — test source Representative tests: test_thresholded_relu_d2, test_thresholded_relu_d2_alpha.
- **crates/burn-backend-tests/tests/tensor/float/grid/affine_grid.rs** — test source Representative tests: test_affine_grid_identity, test_affine_grid_scaling, test_affine_grid_translation.
- **crates/burn-backend-tests/tests/tensor/float/grid/meshgrid.rs** — test source Representative tests: test_meshgrid, test_meshgrid_stack.
- **crates/burn-backend-tests/tests/tensor/float/grid/mod.rs** — test source Declares mod affine_grid, mod meshgrid.
- **crates/burn-backend-tests/tests/tensor/float/mod.rs** — test source
- **crates/burn-backend-tests/tests/tensor/float/module/adaptive_avgpool1d.rs** — test source Representative tests: test_adaptive_avg_pool1d_simple, test_adaptive_avg_pool1d_dyn_filter_size, test_adaptive_avg_pool1d_bigger_output.
- **crates/burn-backend-tests/tests/tensor/float/module/adaptive_avgpool2d.rs** — test source Representative tests: test_adaptive_avg_pool2d_simple, test_adaptive_avg_pool2d_dyn_filter_size, test_adaptive_avg_pool2d_bigger_output, test_adaptive_avg_pool2d_global.
- **crates/burn-backend-tests/tests/tensor/float/module/adaptive_avgpool3d.rs** — test source Representative tests: test_adaptive_avg_pool3d_simple, test_adaptive_avg_pool3d_output_1, test_adaptive_avg_pool3d_asymmetric, test_adaptive_avg_pool3d_multichannel_divisible_asymmetric.
- **crates/burn-backend-tests/tests/tensor/float/module/attention.rs** — test source Representative tests: test_attention_no_mask, test_attention_custom_scale, test_attention_attn_bias, test_attention_softcap.
- **crates/burn-backend-tests/tests/tensor/float/module/attention_cache.rs** — test source Representative tests: test_attention_cache_prompt_chunk_per_sequence_lengths, test_attention_cache_windowed_decode_twice, test_attention_cache_paged_matches_contiguous, test_attention_cache_refuses_top_left.
- **crates/burn-backend-tests/tests/tensor/float/module/avgpool1d.rs** — test source Representative tests: test_avg_pool1d_simple, test_avg_pool1d_complex, test_avg_pool1d_complex_dont_count_pad, test_avg_pool1d_ceil_mode.
- **crates/burn-backend-tests/tests/tensor/float/module/avgpool2d.rs** — test source Representative tests: test_avg_pool2d_simple, test_avg_pool2d_complex, test_avg_pool2d_complex_dont_include_pad, test_avg_pool2d_ceil_mode.
- **crates/burn-backend-tests/tests/tensor/float/module/avgpool3d.rs** — test source Representative tests: test_avg_pool3d_simple, test_avg_pool3d_count_include_pad, test_avg_pool3d_ceil_mode, test_avg_pool3d_discard_branch.
- **crates/burn-backend-tests/tests/tensor/float/module/batch_norm.rs** — test source Representative tests: test_batch_norm_forward, test_batch_norm_train_normalizes_with_the_statistics_it_returns, test_batch_norm_train_large_batch_statistics.
- **crates/burn-backend-tests/tests/tensor/float/module/bicubic_interpolate.rs** — test source Representative tests: test_upsample_interpolation, test_downsample_interpolation, test_1d_bicubic, test_upsample_half_pixel.
- **crates/burn-backend-tests/tests/tensor/float/module/bilinear_interpolate.rs** — test source Representative tests: test_upsample_interpolation, test_downsample_interpolation, test_1d_bilinear, test_interpolate_coord_float_precision_boundary.
- **crates/burn-backend-tests/tests/tensor/float/module/conv1d.rs** — test source Representative tests: test_conv1d_simple, test_conv1d_dilation, test_conv1d_groups, test_conv1d_complex.
- **crates/burn-backend-tests/tests/tensor/float/module/conv2d.rs** — test source Representative tests: test_conv2d_bias_backward_channels_last, test_conv2d_bias_backward_bf16, test_conv2d_bias_backward_cancels_large_spatial_sums, test_conv2d_simple.
- **crates/burn-backend-tests/tests/tensor/float/module/conv3d.rs** — test source Representative tests: test_conv3d_simple, test_conv3d_groups, test_conv3d_complex, test_conv3d_depth_padding_only_slice.
- **crates/burn-backend-tests/tests/tensor/float/module/conv_transpose1d.rs** — test source Representative tests: test_conv_transpose1d_diff_channels, test_conv_transpose1d_stride, test_conv_transpose1d_dilation, test_conv_transpose1d_groups.
- **crates/burn-backend-tests/tests/tensor/float/module/conv_transpose2d.rs** — test source Representative tests: test_conv_transpose2d_simple_1, test_conv_transpose2d_simple_2, test_conv_transpose2d_simple_3, test_conv_transpose2d_stride_2.
- **crates/burn-backend-tests/tests/tensor/float/module/conv_transpose3d.rs** — test source Representative tests: test_conv_transpose3d_simple_1, test_conv_transpose3d_simple_2, test_conv_transpose3d_stride_2, test_conv_transpose3d_dilation_2.
- **crates/burn-backend-tests/tests/tensor/float/module/ctc.rs** — test source Representative tests: test_ctc_loss_unreachable_target_is_inf, test_ctc_loss_empty_target, test_ctc_loss_uniform, test_ctc_loss_long_sequence.
- **crates/burn-backend-tests/tests/tensor/float/module/deform_conv2d.rs** — test source Representative tests: test_deform_conv2d_simple, test_deform_conv2d_batched, test_deform_conv2d_weight_groups, test_deform_conv2d_offset_groups.
- **crates/burn-backend-tests/tests/tensor/float/module/fold4d.rs** — test source Representative tests: test_fold4d_shape, test_fold4d_stride_padding, test_fold4d_stride_no_padding, test_fold4d_multiple_channels.
- **crates/burn-backend-tests/tests/tensor/float/module/forward.rs** — test source Representative tests: test_embedding_forward.
- **crates/burn-backend-tests/tests/tensor/float/module/lanczos3_interpolate.rs** — test source Representative tests: test_upsample_interpolation, test_downsample_interpolation, test_upsample_2x, test_upsample_half_pixel.
- **crates/burn-backend-tests/tests/tensor/float/module/linear.rs** — test source Representative tests: test_linear_1d, test_linear_1d_one_element_output, test_linear_forward_no_bias, test_linear_forward_with_bias.
- **crates/burn-backend-tests/tests/tensor/float/module/maxpool1d.rs** — test source Representative tests: test_max_pool1d_simple, test_max_pool1d_different_padding_stride_kernel, test_max_pool1d_with_neg, test_max_pool1d_with_dilation.
- **crates/burn-backend-tests/tests/tensor/float/module/maxpool2d.rs** — test source Representative tests: test_max_pool2d_simple, test_max_pool2d_different_padding_stride_kernel, test_max_pool2d_with_neg, test_max_pool2d_with_dilation.
- **crates/burn-backend-tests/tests/tensor/float/module/maxpool3d.rs** — test source Representative tests: test_max_pool3d_padding_with_dilation, test_max_pool3d_simple, test_max_pool3d_with_indices, test_max_pool3d_ceil_mode.
- **crates/burn-backend-tests/tests/tensor/float/module/mod.rs** — test source
- **crates/burn-backend-tests/tests/tensor/float/module/nearest_interpolate.rs** — test source Representative tests: test_upsample_interpolation, test_downsample_interpolation, test_1d_nearest, test_nearest_downsample_f64_precision_coordinate_mapping.
- **crates/burn-backend-tests/tests/tensor/float/module/unfold4d.rs** — test source Representative tests: test_unfold4d_shape, test_unfold4d_simple, test_unfold4d_complex.
- **crates/burn-backend-tests/tests/tensor/float/ops/abs.rs** — test source Representative tests: should_support_abs_flipped, should_support_abs_ops_float, should_preserve_order_for_shared_selected_tensor.
- **crates/burn-backend-tests/tests/tensor/float/ops/add.rs** — test source Representative tests: test_add_d2, test_add_broadcast, test_add_different_strides_rhs, test_add_different_strides_lhs.
- **crates/burn-backend-tests/tests/tensor/float/ops/aggregation.rs** — test source Representative tests: test_should_mean, test_should_sum, test_should_sum_dim_maybe_fused, test_should_mean_last_dim.
- **crates/burn-backend-tests/tests/tensor/float/ops/all.rs** — test source Representative tests: test_all, test_all_dim, test_all_dim_large, test_all_empty.
- **crates/burn-backend-tests/tests/tensor/float/ops/any.rs** — test source Representative tests: test_any, test_any_dim, test_any_dim_large, test_any_empty.
- **crates/burn-backend-tests/tests/tensor/float/ops/arg.rs** — test source Representative tests: test_argmax_2d_dim0, test_argmin_2d_dim0, test_argmax_2d_dim1, test_argmin_2d_dim1.
- **crates/burn-backend-tests/tests/tensor/float/ops/cast.rs** — test source Representative tests: cast_float_to_bool, cast_float_to_int, cast_int_to_float_tensor, cast_bool_to_float_tensor.
- **crates/burn-backend-tests/tests/tensor/float/ops/cat.rs** — test source Representative tests: should_support_cat_ops_2d_dim0, should_support_cat_ops_2d_dim1, should_support_cat_ops_3d, should_panic_when_dimensions_are_not_the_same.
- **crates/burn-backend-tests/tests/tensor/float/ops/categorical.rs** — test source Representative tests: categorical_output_shape, categorical_1d, categorical_3d, categorical_deterministic_single_category.
- **crates/burn-backend-tests/tests/tensor/float/ops/ceil.rs** — test source Representative tests: should_support_ceil_ops.
- **crates/burn-backend-tests/tests/tensor/float/ops/chunk.rs** — test source Representative tests: test_chunk_evenly_divisible, test_chunk_not_evenly_divisible, test_chunk_not_evenly_divisible_remains_several, test_chunk_not_divisible.
- **crates/burn-backend-tests/tests/tensor/float/ops/clamp.rs** — test source Representative tests: clamp_min, clamp_max, clamp_min_max, clamp_min_max_vec_should_compile.
- **crates/burn-backend-tests/tests/tensor/float/ops/close.rs** — test source Representative tests: test_is_close, test_all_close.
- **crates/burn-backend-tests/tests/tensor/float/ops/comparison.rs** — test source Representative tests: test_equal_inf, test_not_equal_inf, test_equal, test_not_equal.
- **crates/burn-backend-tests/tests/tensor/float/ops/create_like.rs** — test source Representative tests: should_support_empty_like, should_support_zeros_like, should_support_ones_like, should_support_randoms_like.
- **crates/burn-backend-tests/tests/tensor/float/ops/cross.rs** — test source Representative tests: test_cross_3d_last_dim, test_cross_3d_non_contiguous_last_dim, test_cross_3d_dim0, test_cross_4d_middle_dim.
- **crates/burn-backend-tests/tests/tensor/float/ops/cumulative.rs** — test source Representative tests: test_cumsum_float_dim_0, test_cumsum_float_dim_1, test_cumsum_float_negative_dim, test_cumsum_non_contiguous.
- **crates/burn-backend-tests/tests/tensor/float/ops/div.rs** — test source Representative tests: should_support_div_ops, test_div_broadcast, should_support_div_scalar_ops.
- **crates/burn-backend-tests/tests/tensor/float/ops/dot.rs** — test source Representative tests: test_float, test_int, test_panics_for_different_sizes.
- **crates/burn-backend-tests/tests/tensor/float/ops/einsum.rs** — test source Representative tests: einsum_matrix_multiply_runtime, einsum_macro_accepts_different_operand_ranks, einsum_macro_scalar_output, einsum_outer_product_output_order.
- **crates/burn-backend-tests/tests/tensor/float/ops/erf.rs** — test source Representative tests: should_support_erf_ops, should_support_erf_ops_with_negative_number.
- **crates/burn-backend-tests/tests/tensor/float/ops/exp.rs** — test source Representative tests: should_support_exp_transposed, should_support_exp_on_row_slice, should_support_exp_ops.
- **crates/burn-backend-tests/tests/tensor/float/ops/expand.rs** — test source Representative tests: expand_2d, expand_3d, expand_higher_dimensions, expand_sum_3d.
- **crates/burn-backend-tests/tests/tensor/float/ops/finite.rs** — test source Representative tests: is_finite.
- **crates/burn-backend-tests/tests/tensor/float/ops/flatten.rs** — test source Representative tests: should_flatten_to_1d, should_flatten_middle, should_flatten_begin, should_flatten_end.
- **crates/burn-backend-tests/tests/tensor/float/ops/flip.rs** — test source Representative tests: flip_float, flip_duplicated_axes, flip_out_of_bound_axis.
- **crates/burn-backend-tests/tests/tensor/float/ops/floor.rs** — test source Representative tests: should_support_floor_ops.
- **crates/burn-backend-tests/tests/tensor/float/ops/fmod.rs** — test source Representative tests: should_support_fmod_ops, should_support_fmod_scalar, should_handle_positive_dividend_positive_divisor, should_handle_negative_dividend.
- **crates/burn-backend-tests/tests/tensor/float/ops/full.rs** — test source Representative tests: test_data_full, test_tensor_full, test_tensor_full_options.
- **crates/burn-backend-tests/tests/tensor/float/ops/gather_scatter.rs** — test source Representative tests: should_gather_1d_dim0, should_gather_2d_dim0, should_gather_2d_dim1, should_gather_3d_dim1.
- **crates/burn-backend-tests/tests/tensor/float/ops/gather_scatter_nd.rs** — test source Representative tests: test_gather_nd_2d_k_equals_d, test_gather_nd_3d_k1_slices, test_gather_nd_3d_k_equals_d, test_gather_nd_batch.
- **crates/burn-backend-tests/tests/tensor/float/ops/grid_sample.rs** — test source Representative tests: should_grid_sample_2d_default, should_grid_sample_2d_align_corners_border, should_pad_zeros_grid_sample_2d, should_pad_border_grid_sample_2d.
- **crates/burn-backend-tests/tests/tensor/float/ops/hypot.rs** — test source Representative tests: should_panic_hypot_incompatible_shapes, should_support_hypot_basic, should_support_hypot_broadcast, should_support_hypot_zero.
- **crates/burn-backend-tests/tests/tensor/float/ops/inf.rs** — test source Representative tests: is_inf.
- **crates/burn-backend-tests/tests/tensor/float/ops/init.rs** — test source Representative tests: should_support_float_empty, should_support_float_empty_options, should_support_float_zeros, should_read_float_zeros_with_empty_dimensions.
- **crates/burn-backend-tests/tests/tensor/float/ops/iter_dim.rs** — test source Representative tests: test_1d_iter_last_item, test_too_high_dimension, test_transposed, test_2d_iter_dim.
- **crates/burn-backend-tests/tests/tensor/float/ops/log.rs** — test source Representative tests: should_support_log_3d_transposed, should_support_log_ops.
- **crates/burn-backend-tests/tests/tensor/float/ops/log1p.rs** — test source Representative tests: should_support_exp_log1p.
- **crates/burn-backend-tests/tests/tensor/float/ops/mask.rs** — test source Representative tests: should_support_mask_fill_swap_dims, should_support_mask_where_ops, should_support_mask_where_broadcast, should_support_mask_where_broadcast_value_small.
- **crates/burn-backend-tests/tests/tensor/float/ops/mask_select.rs** — test source Representative tests: test_mask_select_1d, test_mask_select_2d, test_mask_select_3d, test_mask_select_single_element.
- **crates/burn-backend-tests/tests/tensor/float/ops/matmul.rs** — test source Representative tests: test_float_matmul_d2, test_float_matmul_d3, test_float_matmul_broadcast_1, test_float_matmul_broadcast_4d.
- **crates/burn-backend-tests/tests/tensor/float/ops/maxmin.rs** — test source Representative tests: test_max_dim_2d, test_max_dims_2d, test_max_dim_with_indices_2d_with_dim_0th, test_max_dim_with_indices_2d.
- **crates/burn-backend-tests/tests/tensor/float/ops/mod.rs** — test source Declares fn build_logical_mask, fn mask_to_floats, fn mask_to_ints.
- **crates/burn-backend-tests/tests/tensor/float/ops/movedim.rs** — test source Representative tests: movedim_float, vec_input_float, different_input_types, edge_different_sizes.
- **crates/burn-backend-tests/tests/tensor/float/ops/mul.rs** — test source Representative tests: should_support_mul_ops, test_mul_broadcast, test_mul_broadcast_2_dims, test_mul_both_transposed.
- **crates/burn-backend-tests/tests/tensor/float/ops/nan.rs** — test source Representative tests: is_nan, contains_nan.
- **crates/burn-backend-tests/tests/tensor/float/ops/narrow.rs** — test source Representative tests: test_narrow_1, test_narrow_2, test_narrow_3, test_narrow_invalid_dim.
- **crates/burn-backend-tests/tests/tensor/float/ops/neg.rs** — test source Representative tests: should_support_neg_ops.
- **crates/burn-backend-tests/tests/tensor/float/ops/negative_dims.rs** — test source Representative tests: shape_operations_support_negative_dims, flip_and_movedim_support_all_index_types, indexing_operations_support_negative_dims, concatenation_and_repeat_support_negative_dims.
- **crates/burn-backend-tests/tests/tensor/float/ops/one_hot.rs** — test source Representative tests: float_should_support_one_hot, float_should_support_one_hot_index, float_one_hot_should_panic_when_index_exceeds_number_of_classes, float_one_hot_should_panic_when_number_of_classes_is_zero.
- **crates/burn-backend-tests/tests/tensor/float/ops/padding.rs** — test source Representative tests: padding_constant_2d_test, padding_constant_4d_test, padding_constant_asymmetric_test, padding_reflect_2d_test.
- **crates/burn-backend-tests/tests/tensor/float/ops/permute.rs** — test source Representative tests: permute_float_a, permute_float.
- **crates/burn-backend-tests/tests/tensor/float/ops/permuted_operands.rs** — test source The elementwise kernels on an operand that is not in logical dimension order — a channels-last tensor presented in NCHW, as a convolution hands one on. Each case runs the same operation on a contiguous copy and asks for Representative tests: binary_with_both_operands_alive_matches_the_contiguous_answer, binary_consuming_a_permuted_operand_matches_the_contiguous_answer, binary_with_a_broadcast_operand_matches_the_contiguous_answer, a_permuted_and_a_contiguous_operand_together_match_the_contiguous_answer.
- **crates/burn-backend-tests/tests/tensor/float/ops/powf.rs** — test source Representative tests: should_support_powf_ops, should_support_neg_power, should_support_neg_values_with_even_power, should_support_neg_values_with_odd_power.
- **crates/burn-backend-tests/tests/tensor/float/ops/powf_scalar.rs** — test source Representative tests: should_support_powf_ops, should_support_neg_power, should_support_neg_values_with_even_power, should_support_neg_values_with_odd_power.
- **crates/burn-backend-tests/tests/tensor/float/ops/powi_scalar.rs** — test source Representative tests: powi_scalar_cube_matches_multiplication, powi_scalar_negative_exponent, powi_scalar_supports_i32_max_exponent, powi_scalar_supports_i32_min_exponent.
- **crates/burn-backend-tests/tests/tensor/float/ops/prod.rs** — test source Representative tests: test_prod_float, test_prod_dim_2d, test_prod_dims_2d.
- **crates/burn-backend-tests/tests/tensor/float/ops/random.rs** — test source Representative tests: rand_default, rand_uniform, rand_bernoulli.
- **crates/burn-backend-tests/tests/tensor/float/ops/recip.rs** — test source Representative tests: should_support_recip_ops, should_preserve_order_and_precision_for_shared_selected_tensor.
- **crates/burn-backend-tests/tests/tensor/float/ops/reduce_dims.rs** — test source Multi-axis reductions preserve logical values across memory layouts. Representative tests: sum_dims_reduces_non_channel_dimensions_in_channels_last_memory, sum_dims_reduces_separated_axes, sum_dims_preserves_permuted_broadcast_values, dimensions_that_are_not_adjacent_in_any_order_still_sum_correctly.
- **crates/burn-backend-tests/tests/tensor/float/ops/remainder.rs** — test source Representative tests: should_support_remainder_broadcast, should_panic_remainder_incompatible_shapes, should_support_remainder_basic, should_support_remainder_basic_scalar.
- **crates/burn-backend-tests/tests/tensor/float/ops/repeat.rs** — test source Representative tests: should_support_repeat_ops_one_dimension, should_support_float_repeat_repeating_on_many_dimensions, should_repeat_0_times_empty, should_keep_dtype_on_repeat_0_times.
- **crates/burn-backend-tests/tests/tensor/float/ops/repeat_dim.rs** — test source Representative tests: should_support_repeat_ops, should_support_float_repeat_on_dims_larger_than_1, repeat_dim_swap_dims_1, repeat_dim_swap_dims_2.
- **crates/burn-backend-tests/tests/tensor/float/ops/reshape.rs** — test source Representative tests: should_support_rank, should_support_reshape_1d, should_support_reshape_2d, should_resolve_reshape_dimensions.
- **crates/burn-backend-tests/tests/tensor/float/ops/round.rs** — test source Representative tests: should_support_round_ops, should_round_ties_even, should_support_round_to_decimals, should_support_round_to_negative_values.
- **crates/burn-backend-tests/tests/tensor/float/ops/select.rs** — test source Representative tests: should_select_1d, should_select_2d_dim0_same_num_dim, should_select_2d_dim0_more_num_dim, should_select_2d_dim0_vec.
- **crates/burn-backend-tests/tests/tensor/float/ops/sign.rs** — test source Representative tests: should_support_sign_ops_float, should_support_sign_ops_float_negative_zero, should_support_sign_ops_float_nan.
- **crates/burn-backend-tests/tests/tensor/float/ops/slice.rs** — test source Representative tests: should_support_select_dim, should_support_slice_dim_1d, should_panic_when_slice_dim_1d_bad_dim, should_panic_when_slice_dim_negative_dim_is_out_of_bounds.
- **crates/burn-backend-tests/tests/tensor/float/ops/slice_assign.rs** — test source Representative tests: should_support_slice_assign_1d, should_support_slice_assign_2d, should_support_slice_assign_vec, slice_assign_now_supports_non_unit_step.
- **crates/burn-backend-tests/tests/tensor/float/ops/sort_argsort.rs** — test source Representative tests: test_sort_1d_float, test_argsort_1d_float, test_sort_with_indices_descending_float, test_sort_float.
- **crates/burn-backend-tests/tests/tensor/float/ops/split.rs** — test source Representative tests: test_split_evenly_divisible, test_split_not_evenly_divisible, test_split_along_dim1, test_split_split_size_larger_than_tensor_size.
- **crates/burn-backend-tests/tests/tensor/float/ops/sqrt.rs** — test source Representative tests: should_support_sqrt_narrowed, should_support_sqrt_flipped_2d, should_support_sqrt_ops.
- **crates/burn-backend-tests/tests/tensor/float/ops/square.rs** — test source Representative tests: should_support_sqrt_ops.
- **crates/burn-backend-tests/tests/tensor/float/ops/squeeze.rs** — test source Representative tests: should_squeeze_dim, should_squeeze, should_squeeze_first, should_squeeze_last.
- **crates/burn-backend-tests/tests/tensor/float/ops/stack.rs** — test source Representative tests: should_support_stack_ops_2d_dim0, should_support_stack_ops_2d_dim1, should_support_stack_ops_3d, should_panic_when_dimensions_are_not_the_same.
- **crates/burn-backend-tests/tests/tensor/float/ops/sub.rs** — test source Representative tests: should_support_sub_ops, test_sub_broadcast, should_support_sub_scalar_ops.
- **crates/burn-backend-tests/tests/tensor/float/ops/take.rs** — test source Representative tests: should_take_1d, should_take_2d_dim0, should_take_2d_dim1, take_and_select_should_be_equivalent.
- **crates/burn-backend-tests/tests/tensor/float/ops/topk.rs** — test source Representative tests: test_topk_with_indices_3d, test_topk_supports_negative_dim_float, test_topk_supports_k_dim_size, test_topk_with_indices_supports_k_dim_size.
- **crates/burn-backend-tests/tests/tensor/float/ops/transaction.rs** — test source Representative tests: should_support_transaction.
- **crates/burn-backend-tests/tests/tensor/float/ops/transpose.rs** — test source Representative tests: should_support_transpose_ops, should_support_transpose_maybe_fused_with_one, should_support_swap_dims_no_op, should_support_swap_dims.
- **crates/burn-backend-tests/tests/tensor/float/ops/tri.rs** — test source Representative tests: test_triu, test_triu_positive_diagonal.
- **crates/burn-backend-tests/tests/tensor/float/ops/trig.rs** — test source Representative tests: should_support_cos_flipped_axis1, should_support_sin_step_sliced, should_support_cos_step_sliced_3d, should_support_cos_ops.
- **crates/burn-backend-tests/tests/tensor/float/ops/trunc.rs** — test source Representative tests: should_support_trunc_ops, should_truncate_positive_values_like_floor, should_truncate_negative_values_like_ceil, should_handle_special_cases.
- **crates/burn-backend-tests/tests/tensor/float/ops/unfold.rs** — test source Representative tests: test_unfold_float, test_unfold_reshape_overlap, test_unfold_unaligned_rows.
- **crates/burn-backend-tests/tests/tensor/float/primitive.rs** — test source Representative tests: should_support_float_dtype, explicit_dtype_is_preserved_after_default_dtype_is_locked, should_support_into_data_from_data, flex32_from_data_should_round_trip_and_compute.
- **crates/burn-backend-tests/tests/tensor/float/quantization/accuracy.rs** — test source Quantization accuracy measurement. Reports dequantization error against bits per element, so a scheme can be judged on the accuracy it buys for the memory it costs rather than on either number alone. Representative tests: narrow_scale_dtype_degrades_without_normalization, error_responds_to_scale_dtype, report_quantization_accuracy.
- **crates/burn-backend-tests/tests/tensor/float/quantization/calibration.rs** — test source Representative tests: min_max_calibration_range_per_tensor, min_max_calibration_range_per_block, abs_mean_calibration_range_per_tensor, abs_mean_calibration_range_per_block.
- **crates/burn-backend-tests/tests/tensor/float/quantization/data.rs** — test source Representative tests: should_support_per_tensor_symmetric_int8, should_support_per_block_symmetric_int8.
- **crates/burn-backend-tests/tests/tensor/float/quantization/mod.rs** — test source Declares mod qtensor, struct QTensor, fn int8, fn int8_block, fn int8_symmetric.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/abs.rs** — test source Representative tests: should_support_abs_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/add.rs** — test source Representative tests: test_add_d2, test_add_broadcast, test_add_different_strides_rhs, test_add_different_strides_lhs.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/aggregation.rs** — test source Representative tests: test_should_mean, test_should_sum, test_should_mean_last_dim, test_should_sum_last_dim.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/all.rs** — test source Representative tests: test_all, test_all_dim.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/any.rs** — test source Representative tests: test_any, test_any_dim.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/arg.rs** — test source Representative tests: test_argmax_2d_dim0, test_argmin_2d_dim0, test_argmax_2d_dim1, test_argmin_2d_dim1.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/cat.rs** — test source Representative tests: should_support_cat_ops_2d_dim0, should_support_cat_ops_2d_dim1, should_support_cat_ops_3d, should_panic_when_dimensions_are_not_the_same.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/ceil.rs** — test source Representative tests: should_support_ceil_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/chunk.rs** — test source Representative tests: test_chunk_evenly_divisible, test_chunk_not_evenly_divisible, test_chunk_not_divisible, test_chunk_multi_dimension.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/clamp.rs** — test source Representative tests: clamp_min, clamp_max, clamp_min_max.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/cos.rs** — test source Representative tests: should_support_cos_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/cosh.rs** — test source Representative tests: should_support_cosh_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/div.rs** — test source Representative tests: should_support_div_ops, test_div_broadcast, should_support_div_scalar_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/erf.rs** — test source Representative tests: should_support_erf_ops, should_support_erf_ops_with_negative_number.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/exp.rs** — test source Representative tests: should_support_exp_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/expand.rs** — test source Representative tests: expand_2d, expand_3d, expand_higher_dimensions, broadcast_single.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/flip.rs** — test source Representative tests: flip_float, flip_duplicated_axes, flip_out_of_bound_axis.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/floor.rs** — test source Representative tests: should_support_floor_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/gather_scatter.rs** — test source Representative tests: should_gather_1d_dim0, should_gather_2d_dim0, should_gather_2d_dim1, should_gather_3d_dim1.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/log.rs** — test source Representative tests: should_support_log_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/log1p.rs** — test source Representative tests: should_support_exp_log1p.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/map_comparison.rs** — test source Representative tests: test_equal, test_not_equal, test_equal_elem, test_not_equal_elem.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/mask.rs** — test source Representative tests: should_support_mask_where_ops, should_support_mask_fill_ops, should_support_mask_select_ops, should_support_mask_select_ops_empty_mask.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/maxmin.rs** — test source Representative tests: test_max_dim_2d, test_max_dim_with_indices_2d_with_dim_0th, test_max_dim_with_indices_2d, test_min_dim_2d.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/mod.rs** — test source
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/mul.rs** — test source Representative tests: should_support_mul_ops, test_mul_broadcast, test_mul_broadcast_2_dims, should_support_mul_scalar_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/narrow.rs** — test source Representative tests: test_narrow, test_narrow_invalid_dim, test_narrow_invalid_start, test_narrow_invalid_zero_length.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/neg.rs** — test source Representative tests: should_support_neg_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/permute.rs** — test source Representative tests: permute_float, edge_repeated_axes, edge_out_of_bound_axis.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/powf.rs** — test source Representative tests: should_support_powf_ops, should_support_neg_power, should_support_neg_values_with_even_power, should_support_neg_values_with_odd_power.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/powf_scalar.rs** — test source Representative tests: should_support_powf_ops, should_support_neg_power, should_support_neg_values_with_even_power, should_support_neg_values_with_odd_power.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/recip.rs** — test source Representative tests: should_support_recip_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/remainder.rs** — test source Representative tests: should_support_remainder_basic, should_support_remainder_basic_scalar, should_support_remainder_float, should_support_remainder_float_scalar.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/repeat_dim.rs** — test source Representative tests: should_support_repeat_ops, should_support_repeat_on_dims_larger_than_1, should_repeat_dim_0_times_empty.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/reshape.rs** — test source Representative tests: should_support_reshape_1d, should_support_reshape_2d, should_reshape_with_zero_dim_placeholders, should_not_corrupt_after_slice.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/round.rs** — test source Representative tests: should_support_round_ops, should_round_ties_even.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/select.rs** — test source Representative tests: should_select_1d, should_select_2d_dim0_same_num_dim, should_select_2d_dim0_more_num_dim, should_select_2d_dim1.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/sin.rs** — test source Representative tests: should_support_sin_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/sinh.rs** — test source Representative tests: should_support_sinh_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/slice.rs** — test source Representative tests: should_support_full_sliceing_1d, should_support_partial_sliceing_1d, should_support_full_sliceing_2d, should_support_partial_sliceing_2d.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/sort_argsort.rs** — test source Representative tests: test_sort_1d_float, test_argsort_1d_float, test_sort_with_indices_descending_float, test_sort_float.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/split.rs** — test source Representative tests: test_split_evenly_divisible, test_split_not_evenly_divisible, test_split_along_dim1, test_split_split_size_larger_than_tensor_size.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/sqrt.rs** — test source Representative tests: should_support_sqrt_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/stack.rs** — test source Representative tests: should_support_stack_ops_2d_dim0, should_support_stack_ops_2d_dim1, should_support_stack_ops_3d, should_panic_when_dimensions_are_not_the_same.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/sub.rs** — test source Representative tests: should_support_sub_ops, test_sub_broadcast, should_support_sub_scalar_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/tan.rs** — test source Representative tests: should_support_tan_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/tanh.rs** — test source Representative tests: should_support_tanh_ops.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/ternary_matmul.rs** — test source Representative tests: q2s_ternary_matmul_matches_dequantized, q2s_ternary_matmul_all_zero_weight_is_zero.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/topk.rs** — test source Representative tests: test_topk_1d, test_topk, test_topk_with_indices, test_topk_with_indices_3d.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/extended/transpose.rs** — test source Representative tests: should_support_transpose_ops, should_support_swap_dims.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/like.rs** — test source Representative tests: empty_like_should_panic_on_quantized, zeros_like_should_panic_on_quantized, ones_like_should_panic_on_quantized, full_like_should_panic_on_quantized.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/matmul.rs** — test source Representative tests: test_matmul_vectors, test_matmul_2d, test_matmul_2d_aligned, test_matmul_2d_aligned_fused.
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/mod.rs** — test source
- **crates/burn-backend-tests/tests/tensor/float/quantization/ops/quantize.rs** — test source Representative tests: should_support_quantize_symmetric_int8, should_support_quantize_dynamic_int8, should_quantize_dequantize_symmetric_single_with_transform, should_quantize_dequantize_symmetric_arange_16x16.
- **crates/burn-backend-tests/tests/tensor/float/quantization/scheme.rs** — test source Representative tests: per_tensor_symmetric_int8, per_block_symmetric_int8, block_tensor_symmetric_int8, block_tensor_symmetric_int8_all_zero.
- **crates/burn-backend-tests/tests/tensor/float/stats/cov.rs** — test source Representative tests: test_cov_1, test_cov_4, test_cov_2, test_cov_3.
- **crates/burn-backend-tests/tests/tensor/float/stats/display.rs** — test source Representative tests: test_display_2d_int_tensor, test_display_2d_float_tensor, test_display_2d_bool_tensor, test_display_3d_tensor.
- **crates/burn-backend-tests/tests/tensor/float/stats/eye.rs** — test source Representative tests: test_eye_float, test_eye_int.
- **crates/burn-backend-tests/tests/tensor/float/stats/median.rs** — test source Representative tests: test_median_even, test_median_odd, test_median_with_indices, test_median_all_elements.
- **crates/burn-backend-tests/tests/tensor/float/stats/mod.rs** — test source
- **crates/burn-backend-tests/tests/tensor/float/stats/var.rs** — test source Representative tests: test_var, test_var_mean, test_var_bias, test_var_mean_bias.
- **crates/burn-backend-tests/tests/tensor/int/mod.rs** — test source
- **crates/burn-backend-tests/tests/tensor/int/ops/abs.rs** — test source Representative tests: should_support_abs_ops_int, should_support_abs_ops_int_signed_min.
- **crates/burn-backend-tests/tests/tensor/int/ops/add.rs** — test source Representative tests: test_add_d2_int, test_add_broadcast_int, should_support_add_scalar_ops_int, scalar_add_not_contiguous.
- **crates/burn-backend-tests/tests/tensor/int/ops/aggregation.rs** — test source Representative tests: test_should_mean_int, test_should_mean_last_dim_int, test_should_sum_last_dim_int, test_should_sum_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/all.rs** — test source Representative tests: test_all, test_all_dim.
- **crates/burn-backend-tests/tests/tensor/int/ops/any.rs** — test source Representative tests: test_any, test_any_dim.
- **crates/burn-backend-tests/tests/tensor/int/ops/arange.rs** — test source Representative tests: test_arange.
- **crates/burn-backend-tests/tests/tensor/int/ops/arange_step.rs** — test source Representative tests: test_arange_step, should_panic_when_step_is_zero.
- **crates/burn-backend-tests/tests/tensor/int/ops/arg.rs** — test source Representative tests: test_argmax_2d_dim0_int, test_argmin_2d_dim0_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/bitwise.rs** — test source Representative tests: should_apply_bitwise_and_2d, should_apply_bitwise_and_1d, should_apply_bitwise_and_scalar_2d, should_apply_bitwise_not_2d.
- **crates/burn-backend-tests/tests/tensor/int/ops/cartesian_grid.rs** — test source Representative tests: test_cartesian_grid.
- **crates/burn-backend-tests/tests/tensor/int/ops/cast.rs** — test source Representative tests: cast_int_to_bool, cast_bool_to_int_tensor, cast_int_precision, cast_int_to_float_with_dtype.
- **crates/burn-backend-tests/tests/tensor/int/ops/cat.rs** — test source Representative tests: should_support_cat_ops_int, should_support_cat_with_empty_tensor_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/chunk.rs** — test source Representative tests: test_chunk_multi_dimension.
- **crates/burn-backend-tests/tests/tensor/int/ops/clamp.rs** — test source Representative tests: should_support_clamp_ops_int, should_support_clamp_min_max_ops_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/comparison.rs** — test source Representative tests: test_equal, test_not_equal, test_equal_elem, test_not_equal_elem.
- **crates/burn-backend-tests/tests/tensor/int/ops/create_like.rs** — test source Representative tests: should_support_empty_like, should_support_zeros_like, should_support_ones_like.
- **crates/burn-backend-tests/tests/tensor/int/ops/cumulative.rs** — test source Representative tests: test_cumsum_int_dim_0, test_cumsum_int_dim_1, test_cumsum_int_negative_dim, test_cumprod_int_dim_0.
- **crates/burn-backend-tests/tests/tensor/int/ops/div.rs** — test source Representative tests: should_support_div_ops_int, test_div_broadcast_int, should_support_div_scalar_ops_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/einsum.rs** — test source Representative tests: einsum_integer_matrix_multiply, einsum_integer_diagonal_then_contract, einsum_integer_broadcasts_contracted_axis, einsum_integer_delays_reduction_until_last_operand.
- **crates/burn-backend-tests/tests/tensor/int/ops/expand.rs** — test source Representative tests: expand_2d_int, should_all_negative_one, should_panic_negative_one_on_non_existing_dim, inplace_op_after_expand.
- **crates/burn-backend-tests/tests/tensor/int/ops/flip.rs** — test source Representative tests: flip_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/full.rs** — test source Representative tests: test_tensor_full.
- **crates/burn-backend-tests/tests/tensor/int/ops/gather_scatter.rs** — test source Representative tests: should_gather_1d_dim0_int, should_gather_indices_broadcasted, should_scatter_add_1d_int, should_scatter_assign_1d_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/gather_scatter_nd.rs** — test source Representative tests: test_int_gather_nd_2d, test_int_scatter_nd_add, test_int_scatter_nd_mul, test_int_scatter_nd_assign.
- **crates/burn-backend-tests/tests/tensor/int/ops/init.rs** — test source Representative tests: should_support_int_empty, should_support_int_zeros, should_support_int_ones.
- **crates/burn-backend-tests/tests/tensor/int/ops/mask.rs** — test source Representative tests: should_support_mask_where_broadcast_int, should_support_int_mask_where_ops, should_support_int_mask_fill_ops, should_support_int_mask_fill_broadcast_input_smaller_than_mask.
- **crates/burn-backend-tests/tests/tensor/int/ops/mask_select.rs** — test source Representative tests: test_mask_select_int_1d, test_mask_select_int_2d.
- **crates/burn-backend-tests/tests/tensor/int/ops/matmul.rs** — test source Representative tests: test_int_matmul_d2, test_int_matmul_d3, test_int_matmul_broadcast_1, test_int_matmul_broadcast_4d.
- **crates/burn-backend-tests/tests/tensor/int/ops/maxmin.rs** — test source Representative tests: test_max_dim_with_indices_2d_int, test_min_dim_with_indices_2d_int, test_max_min_dim_with_indices_ties_int, test_max_min_dim_with_indices_3d_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/mod.rs** — test source
- **crates/burn-backend-tests/tests/tensor/int/ops/movedim.rs** — test source Representative tests: movedim_int, vec_input_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/mul.rs** — test source Representative tests: should_support_mul_ops_int, test_mul_broadcast_int, should_support_mul_scalar_ops_int, test_int_mul_flipped_2d.
- **crates/burn-backend-tests/tests/tensor/int/ops/one_hot.rs** — test source Representative tests: int_should_support_one_hot, int_one_hot_should_panic_when_index_exceeds_number_of_classes, int_one_hot_should_panic_when_number_of_classes_is_zero, one_hot_fill_with_positive_axis_and_indices.
- **crates/burn-backend-tests/tests/tensor/int/ops/permute.rs** — test source Representative tests: permute_int, edge_repeated_axes, edge_out_of_bound_axis.
- **crates/burn-backend-tests/tests/tensor/int/ops/powi.rs** — test source Representative tests: should_support_powi_broadcast, should_support_powi_scalar, should_support_powi_negative_exponent, should_support_powi_scalar_negative_exponent.
- **crates/burn-backend-tests/tests/tensor/int/ops/random.rs** — test source Representative tests: rand_uniform_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/remainder.rs** — test source Representative tests: should_support_int_remainder_basic, should_support_int_remainder_broadcast, should_support_int_remainder_basic_scalar, should_support_int_remainder_near_limits.
- **crates/burn-backend-tests/tests/tensor/int/ops/repeat.rs** — test source Representative tests: should_support_int_repeat_ops_one_dimension, should_support_int_repeat_on_many_dims.
- **crates/burn-backend-tests/tests/tensor/int/ops/repeat_dim.rs** — test source Representative tests: should_support_int_repeat_ops, should_support_int_repeat_on_dims_larger_than_1.
- **crates/burn-backend-tests/tests/tensor/int/ops/reshape.rs** — test source Representative tests: should_support_reshape_maybe_fused_1, should_support_reshape_maybe_fused_2, should_support_reshape_maybe_fused_3, should_support_reshape_maybe_fused_4.
- **crates/burn-backend-tests/tests/tensor/int/ops/roll.rs** — test source Representative tests: test_roll_empty, test_roll, test_roll_matches_torch_direction, test_roll_dim_too_big.
- **crates/burn-backend-tests/tests/tensor/int/ops/select.rs** — test source Representative tests: should_select_1d_int, should_select_add_1d_int, should_select_assign_2d_dim0_int, should_select_assign_2d_dim1_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/sign.rs** — test source Representative tests: should_support_sign_ops_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/slice.rs** — test source Representative tests: slice_should_not_corrupt_potentially_inplace_operations, test_slice_int_tensor_with_steps, should_keep_dtype_on_empty_slice.
- **crates/burn-backend-tests/tests/tensor/int/ops/slice_assign.rs** — test source Representative tests: slice_assign_should_not_corrupt_potentially_inplace_operations, test_slice_assign_int_tensor_with_steps, should_support_slice_assign_empty_range_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/sort_argsort.rs** — test source Representative tests: test_sort_1d_int, test_argsort_1d_int, test_sort_with_indices_descending_int, test_sort_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/square.rs** — test source Representative tests: should_support_square_ops.
- **crates/burn-backend-tests/tests/tensor/int/ops/stack.rs** — test source Representative tests: should_support_stack_ops_int, should_generate_row_major_layout.
- **crates/burn-backend-tests/tests/tensor/int/ops/sub.rs** — test source Representative tests: should_support_sub_ops_int, test_sub_broadcast_int, should_support_sub_scalar_ops_int, test_int_sub_flipped.
- **crates/burn-backend-tests/tests/tensor/int/ops/take.rs** — test source Representative tests: should_take_int_tensor, should_take_int_tensor_with_2d_indices.
- **crates/burn-backend-tests/tests/tensor/int/ops/topk.rs** — test source Representative tests: test_topk_with_indices_1d, test_topk_1d, test_topk, test_argtopk_1d.
- **crates/burn-backend-tests/tests/tensor/int/ops/transpose.rs** — test source Representative tests: should_support_transpose_ops_int, should_support_swap_dims_int.
- **crates/burn-backend-tests/tests/tensor/int/ops/tri.rs** — test source Representative tests: test_triu_negative_diagonal, test_triu_batch_tensors, test_triu_too_few_dims, test_tril.
- **crates/burn-backend-tests/tests/tensor/int/ops/unfold.rs** — test source Representative tests: test_unfold_int.
- **crates/burn-backend-tests/tests/tensor/int/primitive.rs** — test source Representative tests: should_support_int_dtype.
- **crates/burn-backend-tests/tests/tensor/mod.rs** — test source
- **crates/burn-backend-tests/tests/tensor/multi_threads.rs** — test source Representative tests: should_handle_multi_threads_dropped, should_handle_multi_threads_consumed, should_handle_multi_threads_drop_no_wait, should_handle_multi_threads_consumed_no_wait.
- **crates/burn-backend-tests/tests/tensor_f16.rs** — test source Declares type FloatElem, type IntElem.

### crates/burn-capture

- **crates/burn-capture/Cargo.toml** — Cargo package manifest for burn-capture: Graph capture backend for the Burn framework
- **crates/burn-capture/README.md** — Documentation page. Burn Capture — > A [Burn](https://github.com/tracel-ai/burn) backend that records operation graphs instead of executing them
- **crates/burn-capture/src/capture.rs** — Rust source unit Non-executing router channel used to capture Burn operation graphs. Declares type CaptureBackend, struct CaptureDevice, fn capture_scope, struct CapturedGraph, struct CaptureScope, trait CaptureTensor, trait IntoCaptureOutputs, fn input.
- **crates/burn-capture/src/lib.rs** — crate entry point and exports A backend that records Burn operation graphs instead of executing them. Tensors moved to a [`CaptureDevice`] are recorded rather than computed. Each [`CaptureDevice::capture_scope`] call delimits one capture: the closure runs ordinary tensor

### crates/burn-communication

- **crates/burn-communication/Cargo.toml** — Cargo package manifest for burn-communication: Abstractions for network communication for Burn
- **crates/burn-communication/README.md** — Documentation page. Burn Communication — > Client/server networking used by [Burn](https://github.com/tracel-ai/burn)'s remote backend
- **crates/burn-communication/src/base.rs** — Rust source unit Declares struct Address, fn scheme, fn host, fn port, trait Protocol, trait CommunicationError, trait ProtocolClient, struct Message.
- **crates/burn-communication/src/external_comm.rs** — Rust source unit This module enables direct data transfer between servers without blocking the client or any server. It eliminates the need for intermediate data transfer through the client, avoiding the process of downloading data from one server and reuploading it to another. The module provides an optimized mechanism for servers to communicate directly, streamlining data movement between them without involving the client. Declares struct TensorTransferId, fn next, struct ExternalCommService, struct TensorExposeState, trait ExternalCommServer, fn new, fn expose, fn expose_data.
- **crates/burn-communication/src/lib.rs** — crate entry point and exports Client/server networking used by Burn's remote backend. [`Protocol`] abstracts a transport with a [`ProtocolServer`] that routes connections to handlers and a [`ProtocolClient`] that opens [`CommunicationChannel`]s to an [`Address`]. Declares mod util, mod websocket, mod external_comm.
- **crates/burn-communication/src/util.rs** — Rust source unit Declares fn os_shutdown_signal.
- **crates/burn-communication/src/websocket/base.rs** — Rust source unit Declares struct WebSocket, fn parse_ws_address, const MAX_MESSAGE_SIZE, trait DeadPeerTimeout.
- **crates/burn-communication/src/websocket/client.rs** — Rust source unit Declares struct WsClient, struct WsClientChannel, fn split, struct WsClientSink, fn send, fn close, struct WsClientStream, fn recv.
- **crates/burn-communication/src/websocket/mod.rs** — Rust source unit
- **crates/burn-communication/src/websocket/server.rs** — Rust source unit Declares struct WsServer, struct WsServerChannel, fn new, fn serve_on, fn route_with_max_message_size, fn peer_addr, fn split, struct WsServerSink.
- **crates/burn-communication/tests/websocket_server.rs** — test source Integration tests for the websocket [`WsServer`] channel implementation. These drive a real `WsServer` (bound to an ephemeral `127.0.0.1:0` port read back from the listener) with a real `tokio-tungstenite` client, exercising the concurrency and

### crates/burn-core

- **crates/burn-core/Cargo.toml** — Cargo package manifest for burn-core: Flexible and Comprehensive Deep Learning Framework in Rust
- **crates/burn-core/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **crates/burn-core/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **crates/burn-core/README.md** — Documentation page. Burn Core — > Modules, configuration, records and data loading for [Burn](https://github.com/tracel-ai/burn)
- **crates/burn-core/src/backend.rs** — backend contract or execution implementation Declares trait ExtensionType.
- **crates/burn-core/src/config.rs** — Rust source unit Declares enum ConfigError, trait Config, fn config_to_json.
- **crates/burn-core/src/data/dataloader/base.rs** — Rust source unit Declares struct Progress, fn new, fn resolve_total, fn aggregate, trait DataLoaderIterator, trait DataLoader.
- **crates/burn-core/src/data/dataloader/batch.rs** — Rust source unit Declares struct BatchDataLoader, fn new.
- **crates/burn-core/src/data/dataloader/batcher.rs** — Rust source unit Declares trait Batcher, struct TestBatcher.
- **crates/burn-core/src/data/dataloader/builder.rs** — Rust source unit Declares struct DataLoaderBuilder, fn new, fn batch_size, fn drop_last, fn shuffle, fn num_workers, fn prefetch, fn set_device.
- **crates/burn-core/src/data/dataloader/mod.rs** — Rust source unit Declares mod batcher, mod split.
- **crates/burn-core/src/data/dataloader/multithread.rs** — Rust source unit Declares struct MultiThreadDataLoader, enum Message, fn new, fn with_prefetch.
- **crates/burn-core/src/data/dataloader/split.rs** — Rust source unit Declares fn split_dataloader, struct TestBatcher.
- **crates/burn-core/src/data/dataloader/strategy.rs** — Rust source unit Declares trait BatchStrategy, struct FixBatchStrategy, fn new, fn with_drop_last.
- **crates/burn-core/src/data/mod.rs** — Rust source unit Declares mod dataloader, mod dataset, mod network.
- **crates/burn-core/src/lib.rs** — crate entry point and exports The core of Burn: modules, configuration, records and data loading, on top of the tensor API. Applications should depend on [`burn`](https://docs.rs/burn), which re-exports everything here together with neural network layers, optimizers and training. This crate is the dependency for Declares mod config, mod data, mod module, mod store, mod tensor, mod backend, fn test_device, struct SimpleLinear.
- **crates/burn-core/src/module/base.rs** — Rust source unit Declares type Devices, trait Module, trait ModuleVisitor, trait ModuleMapper.
- **crates/burn-core/src/module/display.rs** — Rust source unit Declares trait ModuleDisplayDefault, trait ModuleDisplay, struct DisplaySettings, fn new, fn with_show_param_id, fn with_show_all_attributes, fn with_show_num_parameters, fn with_new_line_after_attribute.
- **crates/burn-core/src/module/lora.rs** — Rust source unit Declares struct Lora, fn new, fn set_param_group, fn set_dtype, struct QLora.
- **crates/burn-core/src/module/mod.rs** — Rust source unit Declares mod parallel.
- **crates/burn-core/src/module/parallel/base.rs** — Rust source unit Declares trait LayerParallelism, type InputSignal, type HiddenSignal, type OutputSignal, struct LayerSequence.
- **crates/burn-core/src/module/parallel/layer.rs** — Rust source unit Declares trait DistributedLayer.
- **crates/burn-core/src/module/parallel/mod.rs** — Rust source unit Layer parallelism: a model split by whole layers across devices.
- **crates/burn-core/src/module/parallel/model.rs** — Rust source unit Declares struct DistributedLayeredModel, fn new, fn placement, fn forward, fn model, fn into_inner, fn into_stages, struct StagedLayers.
- **crates/burn-core/src/module/parallel/parts.rs** — Rust source unit Declares struct PipelineParts, fn new, fn layers, fn set_layers, fn on_one_device, fn valid, struct InputPart, fn forward.
- **crates/burn-core/src/module/parallel/pipeline.rs** — Rust source unit Declares struct InferencePipeline, fn new, fn from_parts, fn forward.
- **crates/burn-core/src/module/parallel/placement.rs** — Rust source unit Declares struct LayerPlacement, fn new, fn devices, fn stages, fn even, fn by_memory, struct LayerStage, struct LayerMemory.
- **crates/burn-core/src/module/parallel/schedule.rs** — Rust source unit Declares enum PipelineSchedule, struct PipelineShape, enum StagePass, fn passes.
- **crates/burn-core/src/module/parallel/signal.rs** — Rust source unit Declares trait AutodiffSignal, fn sum_products.
- **crates/burn-core/src/module/param/base.rs** — Rust source unit Declares struct LazyInitState, struct Param, struct ParamMapper, fn on_load, fn on_save, mod sealed, trait Sealed, trait ParameterValue.
- **crates/burn-core/src/module/param/constant.rs** — Rust source unit Declares struct Ignored.
- **crates/burn-core/src/module/param/flag.rs** — Rust source unit Declares struct Flag, fn new, fn is_enabled, fn with, fn from_bool, fn with_value.
- **crates/burn-core/src/module/param/group.rs** — Rust source unit Declares enum ParamGroupError, fn ids, struct ParamGroup, fn matches, fn ids_from_module, fn from_path, fn from_paths, fn from_predicate.
- **crates/burn-core/src/module/param/id.rs** — Rust source unit
- **crates/burn-core/src/module/param/lora.rs** — Rust source unit Declares struct LoraAdapter, fn delta.
- **crates/burn-core/src/module/param/mod.rs** — Rust source unit
- **crates/burn-core/src/module/param/primitive.rs** — Rust source unit
- **crates/burn-core/src/module/param/reparameterization.rs** — Rust source unit Declares trait Reparameterization, trait Reparameterizer, struct ApplyReparameterization, fn new.
- **crates/burn-core/src/module/param/reparameterization_dyn.rs** — Rust source unit Type-erased storage and module traversal for parameter reparameterizations. The public [`Reparameterization`] and [`Reparameterizer`](crate::module::Reparameterizer) traits are statically typed. However, Declares trait DynReparameterization, fn boxed, struct DynParamRef, struct DynParam, trait DynModuleVisitor, trait DynModuleMapper, fn visit, fn map.
- **crates/burn-core/src/module/param/running.rs** — Rust source unit Declares fn get_thread_current_id, struct RunningState, fn new, fn with_id, fn from_record, fn update, fn value, fn value_sync.
- **crates/burn-core/src/module/param/sync_once_cell.rs** — Rust source unit A `Sync`-compatible single-initialization cell for both `std` and `no_std`. Wraps `std::sync::OnceLock` (with `std`) or `spin::Once` (without `std`) behind a unified API. This makes `Param<T>` `Sync` so models can be shared across threads Declares struct SyncOnceCell, fn new, fn initialized, fn get, fn get_or_init.
- **crates/burn-core/src/module/param/tensor.rs** — Rust source unit Declares fn from_tensor, fn from_data, fn with_reparameterization.
- **crates/burn-core/src/module/param/visitor.rs** — Rust source unit Declares fn list_param_ids.
- **crates/burn-core/src/module/quantize.rs** — Rust source unit Declares struct Quantizer, fn new, fn set_param_group, fn map_float_at_path.
- **crates/burn-core/src/store/mod.rs** — Rust source unit Minimal, non-generic record system for saving and loading module parameters. A [`ModuleRecord`](crate::store::ModuleRecord) holds a module's parameters (path + [`ParamId`](crate::module::ParamId) + [`TensorData`](crate::tensor::TensorData)) and Declares enum DTypePolicy, enum RecordError, struct ModuleRecord, fn len, fn is_empty, fn with_dtype_policy, fn cast_to_module_dtype, fn allow_partial.
- **crates/burn-core/src/tensor.rs** — Rust source unit
- **crates/burn-core/tests/autodiff_signal.rs** — test source A derived `AutodiffSignal` cuts, reads and weighs its float tensors and carries the rest. Run with `cargo test -p burn-core --features flex,autodiff --test autodiff_signal`. Representative tests: a_cut_signal_tracks_its_float_tensors_and_carries_the_rest, a_signal_weighs_each_float_tensor_by_its_gradient, a_tensor_made_without_autodiff_is_cut_into_a_tracked_one, a_signal_of_two_float_types_weighs_both.
- **crates/burn-core/tests/backend_extension_fusion.rs** — test source Declares struct Inner, struct Outputs, trait TestOps, enum Packet, struct Counted, trait StructuredOps. Representative tests: nested_metadata_resolves_renamed_imports, field_expressions_copy_and_compute_shapes, nested_mixed_borrowed_aliases_streams_and_options, incorrect_dtype_metadata_is_an_execution_error.
- **crates/burn-core/tests/backend_extension_scalars.rs** — test source Scalar inference, aliases, integer limits, and bindings across repeated calls. Representative tests: scalars_preserve_types_order_and_values_across_calls.
- **crates/burn-core/tests/layer_placement.rs** — test source Where the layers of a split model must be, and what the split forward computes. Two fixed CPU backends stand in for two cards, so a split is observable without one. Run with `cargo test -p burn-core --features flex,cpu,autodiff --test layer_placement`. Representative tests: a_layer_built_off_its_placed_device_is_refused, a_device_returned_to_later_starts_a_stage_of_its_own, each_stage_holds_the_layers_placed_on_its_device, a_model_split_across_two_devices_computes_what_one_device_does.
- **crates/burn-core/tests/lazy_param_device.rs** — test source Where a lazy parameter initializes once it has moved. Two fixed CPU backends stand in for two cards, so the placement is observable without one. Run with `cargo test -p burn-core --features flex,cpu --test lazy_param_device`. Representative tests: a_lazy_parameter_initializes_on_the_device_it_moved_to, a_record_loaded_after_a_move_lands_on_the_new_device.
- **crates/burn-core/tests/module_state.rs** — test source Representative tests: stateless_modules_transition_without_autodiff, nested_transitions_preserve_specialized_state_hooks, training_enables_nested_adapter_parameters_without_unfreezing_the_base.
- **crates/burn-core/tests/reparameterization.rs** — test source Representative tests: preserves_effective_weight_when_attached, exposes_magnitude_as_parameter, record_roundtrip_preserves_direction_and_magnitude, materialize_traverses_nested_modules_and_preserves_skipped_fields_and_flags.
- **crates/burn-core/tests/test_derive_config.rs** — test source Declares struct TestEmptyStructConfig, struct TestStructConfig, enum TestEnumConfig. Representative tests: struct_config_should_impl_serde, struct_config_should_impl_clone, struct_config_should_impl_display, enum_config_no_value_should_impl_serde.
- **crates/burn-core/tests/test_derive_module.rs** — test source Declares struct ModuleBasic, struct ModuleComposed, enum PaddingConfig, struct ModuleWithAttributes, fn test_device, fn run_peer_sharded. Representative tests: should_accept_primitive_constants, should_accept_standard_containers_of_constants, should_visit_generic_modules_with_primitive_arguments, named_fields_are_nested_under_the_variant_and_tuple_variants_keep_their_path.
- **crates/burn-core/tests/test_derive_module_composition.rs** — test source Representative tests: generic_state_does_not_require_module, generic_module_can_also_be_used_in_skipped_state, module_bounds_apply_to_fields_instead_of_all_type_arguments, recursive_children_are_visited_and_mapped.
- **crates/burn-core/tests/test_record.rs** — test source Integration test for the non-generic record system (`burn_core::store`). Saves a (nested) module to a burnpack record, loads it back into a freshly initialized module, and checks the parameters round-trip — exercising the public API exactly as a user Representative tests: save_and_load_module_via_file, save_and_load_module_via_bytes, missing_parameters_require_allow_partial.

### crates/burn-cpu

- **crates/burn-cpu/Cargo.toml** — Cargo package manifest for burn-cpu: LLVM-based CPU backend for the Burn framework
- **crates/burn-cpu/README.md** — Documentation page. Burn CPU Backend — [Burn](https://github.com/tracel-ai/burn) CubeCL CPU backend
- **crates/burn-cpu/src/lib.rs** — crate entry point and exports The CubeCL CPU runtime for [Burn](https://github.com/tracel-ai/burn): the GPU backends' kernels, compiled for the CPU through LLVM. Applications enable Burn's `cpu` feature and create a device with `Device::cpu()`; they do not Declares type Cpu.

### crates/burn-cubecl

- **crates/burn-cubecl/Cargo.toml** — Cargo package manifest for burn-cubecl: Generic backend that can be compiled just-in-time to any shader language target
- **crates/burn-cubecl/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **crates/burn-cubecl/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **crates/burn-cubecl/README.md** — Documentation page. Burn CubeCL Backend — > The [Burn](https://github.com/tracel-ai/burn) backend for every [CubeCL](https://github.com/tracel-ai/cubecl) runtime
- **crates/burn-cubecl/src/backend.rs** — backend contract or execution implementation Declares fn server_err, struct CubeGraph, struct CubeBackend.
- **crates/burn-cubecl/src/element.rs** — Rust source unit Declares trait CubeElement, trait MatmulElement, trait FloatElement, trait IntElement, trait BoolElement.
- **crates/burn-cubecl/src/execution.rs** — Rust source unit The execution modes a [`CubeBackend`](crate::CubeBackend) device opens, on cubecl's. Cubecl applies a process mode to the whole process, so every device of Declares struct OpenModes, static OPEN_MODES, fn open, fn statistics, fn close.
- **crates/burn-cubecl/src/fusion.rs** — Rust source unit Declares struct FusionCubeRuntime.
- **crates/burn-cubecl/src/fusion/registry.rs** — Rust source unit Declares struct CubeFuser, fn new, trait OptimizationProvider, const BUILTIN_NAMES, enum RegistryError, fn register, fn remove, fn restore.
- **crates/burn-cubecl/src/kernel/attention/backward.rs** — kernel implementation Attention's forward pass with each query's logsumexp, and its backward pass, through cubek's tile-DSL routines: what autodiff records instead of the decomposed attention, for the attentions [`backward_serves`] admits. Declares fn backward_serves, fn attention_with_logsumexp, fn attention_backward.
- **crates/burn-cubecl/src/kernel/attention/base.rs** — kernel implementation Declares enum AttentionStrategy, fn attention.
- **crates/burn-cubecl/src/kernel/attention/cache.rs** — kernel implementation The arrival counters of a single query's tile routines over a key/value cache. Declares fn kept_arrivals.
- **crates/burn-cubecl/src/kernel/attention/mod.rs** — kernel implementation
- **crates/burn-cubecl/src/kernel/attention/tile.rs** — kernel implementation Attention's forward pass through cubek's autotune over its tile-DSL routines ([`launch_tuned`]), for the attentions [`forward_serves`] admits. Declares fn routines_take, fn scoring, fn visibility, fn visibility_serves, fn forward_serves, fn attention_autotune.
- **crates/burn-cubecl/src/kernel/binary.rs** — kernel implementation Declares trait BinaryOpFamily, trait BinaryOp, struct AddOp, struct SubOp, struct MulOp, struct DivOp, struct RemainderOp, struct AndOp.
- **crates/burn-cubecl/src/kernel/binary_float.rs** — kernel implementation Declares trait BinaryOpFloatFamily, trait BinaryOpFloat, struct ArcTan2Op, struct FmodOp, struct GeluBackwardOp, struct SigmoidBackwardOp, fn kernel_binop, fn launch_binop_float.
- **crates/burn-cubecl/src/kernel/binary_int.rs** — kernel implementation Declares trait BinaryOpIntFamily, trait BinaryOpInt, struct BitwiseAndOp, struct BitwiseOrOp, struct BitwiseXorOp, struct BitwiseShrOp, struct BitwiseShlOp, struct PowiOp.
- **crates/burn-cubecl/src/kernel/cast/base.rs** — kernel implementation Declares fn cast_element, fn cast.
- **crates/burn-cubecl/src/kernel/cast/bool_cast.rs** — kernel implementation Declares fn bool_cast.
- **crates/burn-cubecl/src/kernel/cast/mod.rs** — kernel implementation
- **crates/burn-cubecl/src/kernel/clamp.rs** — kernel implementation Declares fn clamp_float, fn clamp_int.
- **crates/burn-cubecl/src/kernel/comparison.rs** — kernel implementation Declares trait ComparisonOpFamily, trait ComparisonOp, fn kernel_scalar_cmp, fn kernel_cmp, fn launch_cmp, fn launch_scalar_cmp, fn equal, fn not_equal.
- **crates/burn-cubecl/src/kernel/contiguous.rs** — kernel implementation Declares fn untile, fn into_contiguous, fn copy_contiguous, fn into_contiguous_aligned.
- **crates/burn-cubecl/src/kernel/conv/backward_data/fallback.rs** — kernel implementation Declares fn conv_data_backward_fallback.
- **crates/burn-cubecl/src/kernel/conv/backward_data/implicit_gemm/launch.rs** — kernel implementation Declares fn dgrad_gemm_simple_sync, fn dgrad_gemm_simple_async, fn dgrad_gemm_simple_tma, fn launch_backwards_data.
- **crates/burn-cubecl/src/kernel/conv/backward_data/implicit_gemm/mod.rs** — kernel implementation Declares mod launch.
- **crates/burn-cubecl/src/kernel/conv/backward_data/mod.rs** — kernel implementation Declares mod fallback, mod implicit_gemm, mod tune.
- **crates/burn-cubecl/src/kernel/conv/backward_data/stride_phases.rs** — kernel implementation Declares fn dgrad_stride_phases.
- **crates/burn-cubecl/src/kernel/conv/backward_data/tune.rs** — kernel implementation Declares fn dgrad_autotune, fn create_dgrad_input.
- **crates/burn-cubecl/src/kernel/conv/backward_weight/depthwise.rs** — kernel implementation Declares fn wgrad_depthwise.
- **crates/burn-cubecl/src/kernel/conv/backward_weight/fallback.rs** — kernel implementation Declares fn conv_weight_backward_fallback.
- **crates/burn-cubecl/src/kernel/conv/backward_weight/implicit_gemm/launch.rs** — kernel implementation Declares fn wgrad_gemm_simple_sync, fn wgrad_gemm_simple_async, fn wgrad_gemm_simple_tma, fn launch_backwards_weight.
- **crates/burn-cubecl/src/kernel/conv/backward_weight/implicit_gemm/mod.rs** — kernel implementation Declares mod launch.
- **crates/burn-cubecl/src/kernel/conv/backward_weight/mod.rs** — kernel implementation Declares mod depthwise, mod fallback, mod implicit_gemm, mod tune.
- **crates/burn-cubecl/src/kernel/conv/backward_weight/split_implicit.rs** — kernel implementation Declares fn wgrad_split_implicit.
- **crates/burn-cubecl/src/kernel/conv/backward_weight/tune.rs** — kernel implementation Declares fn wgrad_autotune, fn create_wgrad_input.
- **crates/burn-cubecl/src/kernel/conv/base.rs** — kernel implementation Declares enum ConvStrategy, fn conv_forward, fn conv_forward_nhwc, fn conv_weight_backward, fn conv_data_backward.
- **crates/burn-cubecl/src/kernel/conv/conv_transpose2d/base.rs** — kernel implementation Declares enum ConvTranspose2dStrategy, fn conv_transpose2d.
- **crates/burn-cubecl/src/kernel/conv/conv_transpose2d/col2im.rs** — kernel implementation Declares fn conv_transpose2d_col2im, fn index.
- **crates/burn-cubecl/src/kernel/conv/conv_transpose2d/mod.rs** — kernel implementation
- **crates/burn-cubecl/src/kernel/conv/conv_transpose2d/transpose_direct.rs** — kernel implementation Declares fn conv_transpose2d_direct, fn conv_transpose2d_direct_nhwc.
- **crates/burn-cubecl/src/kernel/conv/conv_transpose2d/tune.rs** — kernel implementation Declares fn conv_transpose2d_autotune, fn create_transpose2d_input.
- **crates/burn-cubecl/src/kernel/conv/conv_transpose3d/base.rs** — kernel implementation Declares enum ConvTranspose3dStrategy, fn conv_transpose3d.
- **crates/burn-cubecl/src/kernel/conv/conv_transpose3d/col2im.rs** — kernel implementation Declares fn conv_transpose3d_col2im.
- **crates/burn-cubecl/src/kernel/conv/conv_transpose3d/mod.rs** — kernel implementation
- **crates/burn-cubecl/src/kernel/conv/conv_transpose3d/transpose_direct.rs** — kernel implementation Declares fn conv_transpose3d_direct.
- **crates/burn-cubecl/src/kernel/conv/conv_transpose3d/tune.rs** — kernel implementation Declares fn conv_transpose3d_autotune, fn create_transpose3d_input.
- **crates/burn-cubecl/src/kernel/conv/deform_conv2d.rs** — kernel implementation Declares fn bilinear_interpolate, fn deform_im2col, fn deform_conv2d.
- **crates/burn-cubecl/src/kernel/conv/deform_conv_transpose2d.rs** — kernel implementation Declares fn deform_conv2d_backward.
- **crates/burn-cubecl/src/kernel/conv/direct.rs** — kernel implementation Declares fn conv_direct.
- **crates/burn-cubecl/src/kernel/conv/forward/depthwise.rs** — kernel implementation The burn side of the depthwise convolution routine. `launch_convolution_forward` rejects `groups != 1` outright, so every depthwise layer in a model autotunes against `conv_direct` alone — the accelerated candidates all decline before Declares fn conv_depthwise.
- **crates/burn-cubecl/src/kernel/conv/forward/implicit_gemm/launch.rs** — kernel implementation Declares fn conv_gemm_simple_sync, fn conv_gemm_simple_async, fn conv_gemm_simple_tma, fn launch_convolution_forward.
- **crates/burn-cubecl/src/kernel/conv/forward/implicit_gemm/mod.rs** — kernel implementation Declares mod launch.
- **crates/burn-cubecl/src/kernel/conv/forward/mod.rs** — kernel implementation Declares mod depthwise, mod implicit_gemm, mod tune.
- **crates/burn-cubecl/src/kernel/conv/forward/tune.rs** — kernel implementation Declares fn conv_autotune, fn create_conv_input.
- **crates/burn-cubecl/src/kernel/conv/im2col.rs** — kernel implementation Declares fn batches_per_run, fn conv_im2col_1x1, fn conv_im2col, fn dgrad_im2col, fn dgrad_im2col_1x1, fn wgrad_im2col_1x1, fn wgrad_im2col_1x1_split, fn wgrad_im2col.
- **crates/burn-cubecl/src/kernel/conv/mod.rs** — kernel implementation
- **crates/burn-cubecl/src/kernel/conv/tune_key.rs** — kernel implementation Declares struct ConvAutotuneKey, struct ConvTranspose2dAutotuneKey, struct ConvTranspose3dAutotuneKey.
- **crates/burn-cubecl/src/kernel/conv/unit.rs** — kernel implementation F32 implicit convolution candidates for devices without a suitable matrix accelerator. Declares fn conv_unit, fn dgrad_unit, fn wgrad_unit.
- **crates/burn-cubecl/src/kernel/cross.rs** — kernel implementation Declares fn cross.
- **crates/burn-cubecl/src/kernel/ctc.rs** — kernel implementation Declares fn ctc_loss, fn ctc_alpha_beta.
- **crates/burn-cubecl/src/kernel/fft/base.rs** — kernel implementation Declares fn rfft, fn irfft.
- **crates/burn-cubecl/src/kernel/fft/mod.rs** — kernel implementation
- **crates/burn-cubecl/src/kernel/grid_sample/base.rs** — kernel implementation Declares fn grid_sample, enum PaddingMode, fn fetch_value, fn fetch_with_zeros, fn fetch_with_border, fn fetch_with_reflection, fn reflect_coord.
- **crates/burn-cubecl/src/kernel/grid_sample/bilinear.rs** — kernel implementation Declares fn grid_sample_bilinear_launch.
- **crates/burn-cubecl/src/kernel/grid_sample/mod.rs** — kernel implementation
- **crates/burn-cubecl/src/kernel/index/flip.rs** — kernel implementation Declares fn flip, fn flip_on_output.
- **crates/burn-cubecl/src/kernel/index/gather.rs** — kernel implementation Declares fn gather.
- **crates/burn-cubecl/src/kernel/index/gather_nd.rs** — kernel implementation Declares fn gather_nd.
- **crates/burn-cubecl/src/kernel/index/mod.rs** — kernel implementation
- **crates/burn-cubecl/src/kernel/index/repeat_dim.rs** — kernel implementation Declares fn repeat_dim.
- **crates/burn-cubecl/src/kernel/index/scatter.rs** — kernel implementation Declares fn adds_atomically, fn scatter, fn scatter_mul, fn scatter_assign, fn scatter_min, fn scatter_max.
- **crates/burn-cubecl/src/kernel/index/scatter_nd.rs** — kernel implementation Declares fn scatter_nd, fn bool_scatter_nd.
- **crates/burn-cubecl/src/kernel/index/select.rs** — kernel implementation Declares fn select.
- **crates/burn-cubecl/src/kernel/index/select_assign.rs** — kernel implementation Declares fn select_assign, fn select_assign_mul, fn select_assign_replace, fn select_assign_min, fn select_assign_max.
- **crates/burn-cubecl/src/kernel/index/slice.rs** — kernel implementation Declares fn slice, fn slice_on_output, fn slice_with_steps.
- **crates/burn-cubecl/src/kernel/index/slice_assign.rs** — kernel implementation Declares fn slice_assign, fn slice_assign_with_steps.
- **crates/burn-cubecl/src/kernel/interpolate/base.rs** — kernel implementation Declares enum InterpolateStrategy, fn interpolate, fn execute_interpolate, fn interpolate_backward, fn map_mode, fn map_options.
- **crates/burn-cubecl/src/kernel/interpolate/mod.rs** — kernel implementation
- **crates/burn-cubecl/src/kernel/interpolate/tune.rs** — kernel implementation Declares fn interpolate_autotune.
- **crates/burn-cubecl/src/kernel/mask/base.rs** — kernel implementation Declares fn mask_fill_auto, fn mask_where_auto.
- **crates/burn-cubecl/src/kernel/mask/mask_fill.rs** — kernel implementation Declares enum MaskFillStrategy, fn mask_fill.
- **crates/burn-cubecl/src/kernel/mask/mask_where.rs** — kernel implementation Declares enum MaskWhereStrategy, fn mask_where.
- **crates/burn-cubecl/src/kernel/mask/mod.rs** — kernel implementation
- **crates/burn-cubecl/src/kernel/matmul/base.rs** — kernel implementation Declares enum MatmulStrategy, fn matmul.
- **crates/burn-cubecl/src/kernel/matmul/mod.rs** — kernel implementation Declares mod utils.
- **crates/burn-cubecl/src/kernel/matmul/tile.rs** — kernel implementation Matmul over cubek's tile-DSL routines ([`cubek::matmul::kernels`]). cubek's selection plans the product: under autotune, the few-rows or the many-rows autotune its rows go to; by rule otherwise. A quantized input is read as stored by the routines listed for it or decoded first, and a scheme Declares fn launch.
- **crates/burn-cubecl/src/kernel/matmul/utils.rs** — kernel implementation Declares fn init_matmul_output.
- **crates/burn-cubecl/src/kernel/memory_order.rs** — kernel implementation Walking an elementwise kernel in the order its operands occupy memory. The elementwise kernels take every operand through a linear view that walks the *logical* dimension order, and allocate their output contiguous in that Declares fn in_memory_order.
- **crates/burn-cubecl/src/kernel/mod.rs** — kernel implementation Declares mod attention, mod conv, mod ctc, mod fft, mod grid_sample, mod interpolate, mod matmul, mod pool.
- **crates/burn-cubecl/src/kernel/pool/avg_pool3d.rs** — kernel implementation Declares fn avg_pool3d, fn avg_pool3d_backward.
- **crates/burn-cubecl/src/kernel/pool/base.rs** — kernel implementation Declares fn max_pool2d, fn max_pool2d_with_indices, fn max_pool2d_with_indices_backward, fn avg_pool2d, fn avg_pool2d_backward, fn adaptive_avg_pool2d, fn adaptive_avg_pool2d_backward, fn adaptive_avg_pool3d.
- **crates/burn-cubecl/src/kernel/pool/max_pool3d.rs** — kernel implementation Declares fn max_pool3d_with_indices, fn max_pool3d_with_indices_backward.
- **crates/burn-cubecl/src/kernel/pool/mod.rs** — kernel implementation
- **crates/burn-cubecl/src/kernel/prng/bernoulli.rs** — kernel implementation Declares fn random_bernoulli.
- **crates/burn-cubecl/src/kernel/prng/mod.rs** — kernel implementation
- **crates/burn-cubecl/src/kernel/prng/normal.rs** — kernel implementation Declares fn random_normal.
- **crates/burn-cubecl/src/kernel/prng/uniform.rs** — kernel implementation Declares fn random_uniform, fn random_like_uniform.
- **crates/burn-cubecl/src/kernel/quantization/dequantize.rs** — kernel implementation Declares fn dequantize.
- **crates/burn-cubecl/src/kernel/quantization/mod.rs** — kernel implementation
- **crates/burn-cubecl/src/kernel/quantization/quantize.rs** — kernel implementation Declares fn quantize.
- **crates/burn-cubecl/src/kernel/reduce/base.rs** — kernel implementation Declares struct SumAutotuneKey, fn sum_fallback, fn sum, enum SumStrategy, fn reduce, fn reduce_dims, fn reduce_dims_folded, fn reduce_dims_copy.
- **crates/burn-cubecl/src/kernel/reduce/bounds.rs** — kernel implementation Declares fn with_reduce_bounds, fn with_reduce_with_indices_bounds, fn with_sum_bounds.
- **crates/burn-cubecl/src/kernel/reduce/mod.rs** — kernel implementation
- **crates/burn-cubecl/src/kernel/reduce/tune.rs** — kernel implementation Declares struct ReduceDimAutotuneKey, fn autotune_reduce_dims_plan, fn create_key, fn input_gen, fn folded, fn copy_single, fn autotune_reduce, fn autotune_reduce_with_indices.
- **crates/burn-cubecl/src/kernel/unary_float.rs** — kernel implementation Declares trait FloatUnaryOpFamily, trait FloatUnaryOp, fn unary_float, fn launch_unary_float, mod unary_basic, fn launch, enum BasicFloatUnaryKind.
- **crates/burn-cubecl/src/kernel/unary_int.rs** — kernel implementation Declares trait IntUnaryOpFamily, trait IntUnaryOp, fn unary_int, fn launch_unary_int, mod unary_basic_int, fn launch, enum BasicIntUnaryKind.
- **crates/burn-cubecl/src/kernel/unary_numeric.rs** — kernel implementation Declares trait NumericUnaryOpFamily, trait NumericUnaryOp, fn unary_numeric, fn launch_unary_numeric.
- **crates/burn-cubecl/src/kernel/utils.rs** — kernel implementation Declares fn shape_divmod, fn shape_divmod_range, fn split_dim, fn broadcast_shape, fn decompose_linear, trait RequiredAddrType.
- **crates/burn-cubecl/src/lib.rs** — crate entry point and exports The Burn backend for every [CubeCL](https://github.com/tracel-ai/cubecl) runtime. [`CubeBackend`] implements Burn's tensor operations as CubeCL kernels, compiled just in time for the device they run on. CUDA, ROCm, Metal, Vulkan, WebGPU, wgpu and the CubeCL CPU Declares mod ops, mod kernel, mod tensor, mod element, mod fusion, mod template, type Cube, const FUSED.
- **crates/burn-cubecl/src/ops/activation.rs** — operation implementation
- **crates/burn-cubecl/src/ops/base.rs** — operation implementation Declares fn from_data, fn into_data, fn into_data_sync, fn to_device, fn empty, fn swap_dims, fn permute, fn permute_nchw_to_nhwc.
- **crates/burn-cubecl/src/ops/bool_tensor.rs** — operation implementation
- **crates/burn-cubecl/src/ops/collective.rs** — operation implementation A member is one of the tensors a collective is given, as [`CollectiveOps`](burn_backend::ops::CollectiveOps) defines it: member `i` is position `i` of the input, on its own device, and receives position `i` of the output. Declares fn collective_parts.
- **crates/burn-cubecl/src/ops/distributed.rs** — operation implementation
- **crates/burn-cubecl/src/ops/int_tensor.rs** — operation implementation
- **crates/burn-cubecl/src/ops/mod.rs** — operation implementation Declares mod distributed, mod base, mod numeric.
- **crates/burn-cubecl/src/ops/module.rs** — operation implementation
- **crates/burn-cubecl/src/ops/numeric.rs** — operation implementation Declares fn full, fn full_client, fn full_device_dtype, fn fill_device_dtype, fn full_kernel, fn zeros, fn ones, fn zeros_client.
- **crates/burn-cubecl/src/ops/qtensor.rs** — operation implementation Declares fn empty_qtensor_optimized, fn empty_qtensor.
- **crates/burn-cubecl/src/ops/tensor.rs** — operation implementation
- **crates/burn-cubecl/src/ops/transaction.rs** — operation implementation
- **crates/burn-cubecl/src/template/base.rs** — Rust source unit Declares trait KernelSource, struct SourceKernel, fn build_info.
- **crates/burn-cubecl/src/template/mod.rs** — Rust source unit
- **crates/burn-cubecl/src/template/source.rs** — Rust source unit Declares struct SourceTemplate, fn new, fn register, fn add_template, fn complete.
- **crates/burn-cubecl/src/tensor/base.rs** — Rust source unit Declares struct CubeTensor, fn new, fn new_contiguous, fn to_client, fn binding, fn untile_quantized, fn stored_binding, fn elem_size.
- **crates/burn-cubecl/src/tensor/mod.rs** — Rust source unit
- **crates/burn-cubecl/src/tensor/quantization.rs** — Rust source unit Declares type QParams, fn new_quantized, fn quantized_handles, fn scales, fn global.
- **crates/burn-cubecl/src/tensor/stored.rs** — Rust source unit A tensor as cubek's tile-DSL routines read it: its values bound as they are, or, quantized, packed under its scales. Declares fn plain, fn stored.
- **crates/burn-cubecl/src/tune_key.rs** — Rust source unit Declares enum CubeAutotuneKey.

### crates/burn-cubecl-fusion

- **crates/burn-cubecl-fusion/Cargo.toml** — Cargo package manifest for burn-cubecl-fusion: Provide optimizations that can be used with cubecl based backends.
- **crates/burn-cubecl-fusion/README.md** — Documentation page. Burn CubeCL Fusion — > Fused [CubeCL](https://github.com/tracel-ai/cubecl) kernels for [Burn](https://github.com/tracel-ai/burn)
- **crates/burn-cubecl-fusion/src/base.rs** — Rust source unit Declares trait FallbackOperation, type QParams, struct CubeFusionHandle, struct Tiles, fn binding, fn physical_shape, fn metadata, fn untile.
- **crates/burn-cubecl-fusion/src/engine/codegen/base.rs** — Rust source unit Declares type DynVector.
- **crates/burn-cubecl-fusion/src/engine/codegen/io.rs** — Rust source unit This module declares input-output primitives to read and write values during kernel expansion. Declares enum Transform, fn read, fn read_quantized, fn read_quantized_scalar, fn read_scalar, fn read_scalar_shape, fn read_input, fn read_input_window.
- **crates/burn-cubecl-fusion/src/engine/codegen/ir.rs** — Rust source unit Declares enum FuseArg, struct MultiBlockPos, enum LayoutInfo, fn precision, enum FuseOp, struct QuantSchemeFuse, fn cmp_elem, fn cmp_storage_ty.
- **crates/burn-cubecl-fusion/src/engine/codegen/kernel.rs** — Rust source unit Declares fn fuse_on_write, fn fuse_on_read, fn init_locals.
- **crates/burn-cubecl-fusion/src/engine/codegen/mod.rs** — Rust source unit Declares mod io, mod ir, mod kernel, mod tensor, mod view.
- **crates/burn-cubecl-fusion/src/engine/codegen/tensor.rs** — Rust source unit Declares struct GlobalTensor, struct GlobalTensorCompilationArg, struct GlobalTensorArg.
- **crates/burn-cubecl-fusion/src/engine/codegen/view.rs** — Rust source unit Declares struct GlobalInput, fn new, struct FusedOutput.
- **crates/burn-cubecl-fusion/src/engine/fuser.rs** — Rust source unit Declares struct TraceOperationFuser, fn can_fuse, fn new, fn close, fn input_unhandled, fn input_quantized_unhandled, fn output_unhandled, fn next_block.
- **crates/burn-cubecl-fusion/src/engine/launch/base.rs** — Rust source unit Declares struct FuseTraceLauncher, fn new, fn launch.
- **crates/burn-cubecl-fusion/src/engine/launch/executor.rs** — Rust source unit Declares struct LaunchPlanExecutor, struct ExecutionError, fn new, fn execute.
- **crates/burn-cubecl-fusion/src/engine/launch/input.rs** — Rust source unit Declares struct InputPlanner, fn new, fn run.
- **crates/burn-cubecl-fusion/src/engine/launch/layout.rs** — Rust source unit Choosing which layout a fused block iterates in. A block's reference layout decides how a global index maps to coordinates, and therefore which tensors are read linearly and which are read strided. Declares fn permuted_innermost_axis, fn strides_for.
- **crates/burn-cubecl-fusion/src/engine/launch/mod.rs** — Rust source unit Declares mod executor, mod input, mod layout, mod output, mod runner, mod vectorization, mod plan.
- **crates/burn-cubecl-fusion/src/engine/launch/output.rs** — Rust source unit Declares struct OutputPlanner, fn new, fn run.
- **crates/burn-cubecl-fusion/src/engine/launch/plan.rs** — Rust source unit Declares struct LaunchPlan, struct BlockPlan, enum InputReference, enum ReferenceSelection, fn new, struct HandleOutputAliasDebugInfo, enum HandleOutput, struct NormalHandleInput.
- **crates/burn-cubecl-fusion/src/engine/launch/runner.rs** — Rust source unit Declares trait TraceRunner, enum VectorizationHandle, fn is_from_tensor, struct VectorizationAxis, fn get, fn insert, trait Vectorization.
- **crates/burn-cubecl-fusion/src/engine/launch/vectorization/axis.rs** — Rust source unit Deciding which axis each tensor's vectorized accesses run along. A vector of `width` elements is only a vector if those elements are adjacent in memory. Which axis that holds along is a property of the layout the block Declares enum VectorAxisAction, fn merged_with, struct VectorAxisAnalysis, fn read, fn written, enum VectorAxisPolicy, fn of_plan, fn action.
- **crates/burn-cubecl-fusion/src/engine/launch/vectorization/base.rs** — Rust source unit Declares enum Vect, fn vector_size, fn is_broadcast, struct VectorSizeOverrides, fn overrides, fn overrides_default, fn mapping, fn tensor.
- **crates/burn-cubecl-fusion/src/engine/launch/vectorization/mod.rs** — Rust source unit
- **crates/burn-cubecl-fusion/src/engine/launch/vectorization/planner.rs** — Rust source unit Declares struct VectorizationPlanner, fn new, fn run.
- **crates/burn-cubecl-fusion/src/engine/mod.rs** — Rust source unit Declares mod codegen, mod fuser, mod launch, mod scoring, mod settings, mod trace.
- **crates/burn-cubecl-fusion/src/engine/scoring.rs** — Rust source unit Declares struct Scoring, fn reset, fn register, fn evaluate.
- **crates/burn-cubecl-fusion/src/engine/settings.rs** — Rust source unit Declares struct FuseSettings, enum VectorizationSetting, enum RefLayoutSetting.
- **crates/burn-cubecl-fusion/src/engine/trace/base.rs** — Rust source unit Declares struct FuseTrace, fn max_relative_shape_id, fn traffic, fn index_inputs, enum TuneOutput, fn merge, struct FuseResources, struct RuntimeLayout.
- **crates/burn-cubecl-fusion/src/engine/trace/block.rs** — Rust source unit Declares struct FuseBlock, struct FuseBlockBuilder, enum QuantInput, fn new, fn output, fn multi_block_variable, fn input, fn input_quant.
- **crates/burn-cubecl-fusion/src/engine/trace/fuser.rs** — Rust source unit Declares struct TraceFuser, fn new, fn num_previous_blocks, fn fuse_dropped, fn fuse_operation, fn num_ops_fused, fn next_block, fn estimate_bindings.
- **crates/burn-cubecl-fusion/src/engine/trace/mod.rs** — Rust source unit Declares mod block.
- **crates/burn-cubecl-fusion/src/inspect.rs** — Rust source unit Test-only introspection into launch-level decisions. Some launch decisions — like whether a fused kernel wrote its output in-place into an input buffer — produce identical results either way, so value-based tests cannot catch Declares fn inplace_alias_count, fn record_inplace_alias.
- **crates/burn-cubecl-fusion/src/lib.rs** — crate entry point and exports Fused CubeCL kernels for `burn-fusion`. This crate is the CubeCL side of kernel fusion. `burn-fusion` decides which queued operations can be grouped; this crate generates and launches the fused kernels for them on Declares mod optim, mod inspect, mod engine, mod tune.
- **crates/burn-cubecl-fusion/src/optim/base.rs** — Rust source unit Declares trait FusedOperation, struct CubeOptimization, fn new, fn name, fn num_ops_fused, fn run, fn to_state, struct CubeOptimizationState.
- **crates/burn-cubecl-fusion/src/optim/elemwise/fuser.rs** — Rust source unit Declares struct ElementWiseFuser, fn shape_id, fn new.
- **crates/burn-cubecl-fusion/src/optim/elemwise/mod.rs** — Rust source unit
- **crates/burn-cubecl-fusion/src/optim/elemwise/optimization.rs** — Rust source unit Declares struct ElemwiseOptimization, struct ElemwiseOptimizationState, fn execute, fn num_ops_fused, fn from_state, fn to_state, struct ElemwiseRunner, const NAME.
- **crates/burn-cubecl-fusion/src/optim/matmul/args.rs** — Rust source unit Declares enum MatmulArg, fn data, fn scheme, fn precision.
- **crates/burn-cubecl-fusion/src/optim/matmul/fuser.rs** — Rust source unit Declares struct MatmulFuser, fn new.
- **crates/burn-cubecl-fusion/src/optim/matmul/mod.rs** — Rust source unit Declares mod args.
- **crates/burn-cubecl-fusion/src/optim/matmul/optimization.rs** — Rust source unit Declares struct MatmulOptimization, struct MatmulOptimizationTuneArg, struct MatmulOptimizationInfo, struct MatmulOptimizationState, fn num_output_buffers, fn num_ops_fused, fn execute_fallback, fn new.
- **crates/burn-cubecl-fusion/src/optim/matmul/tile/mod.rs** — Rust source unit The fused matmul on cubek's tile routines. A routine stores its product through a destination the caller chooses, so the fused one is the unfused routine's own kernel storing into the trace's element-wise block ([`TraceSink`](sink::TraceSink)) Declares enum TileFusedMatmulError, struct TileFusedMatmulAutotuneKey, fn execute.
- **crates/burn-cubecl-fusion/src/optim/matmul/tile/operand.rs** — Rust source unit A fused product's operand as the trace holds it ([`TraceOperand`]). Declares struct TraceOperand, fn new, fn key, fn call_input.
- **crates/burn-cubecl-fusion/src/optim/matmul/tile/runner.rs** — Rust source unit Declares struct SinkRunner, fn new.
- **crates/burn-cubecl-fusion/src/optim/matmul/tile/sink.rs** — Rust source unit Declares struct TraceSink, struct TraceSinkArg, fn of.
- **crates/burn-cubecl-fusion/src/optim/mod.rs** — Rust source unit Declares mod elemwise, mod matmul, mod nhwc_relayout, mod reduce, mod reduce_broadcasted.
- **crates/burn-cubecl-fusion/src/optim/nhwc_relayout/fuser.rs** — Rust source unit Declares struct NHWCRelayoutFuser, fn shape_id, fn new.
- **crates/burn-cubecl-fusion/src/optim/nhwc_relayout/mod.rs** — Rust source unit
- **crates/burn-cubecl-fusion/src/optim/nhwc_relayout/optimization.rs** — Rust source unit Declares struct NHWCRelayoutOptimization, struct RelayoutOptimizationState, fn execute, fn num_ops_fused, fn from_state, fn to_state, const NAME.
- **crates/burn-cubecl-fusion/src/optim/reduce/args.rs** — Rust source unit Declares struct FusedReduceArgs, struct FusedReduceInput, struct FusedReduceOutput, struct FusedReduceState, struct FusedReduceStateExpand, fn new.
- **crates/burn-cubecl-fusion/src/optim/reduce/bounds.rs** — Rust source unit Declares fn with_fused_reduce_bounds.
- **crates/burn-cubecl-fusion/src/optim/reduce/fuser.rs** — Rust source unit Declares struct ReduceFuser, enum ReduceFuserInfo, fn new, fn reduce_info, fn finish_reduce.
- **crates/burn-cubecl-fusion/src/optim/reduce/mod.rs** — Rust source unit Declares mod args, mod tune.
- **crates/burn-cubecl-fusion/src/optim/reduce/optimization.rs** — Rust source unit Declares struct ReduceOptimization, struct ReduceOptimizationInfo, fn from_state, fn to_state, enum ReduceSettings, struct ReduceOptimizationTuneArg, enum ReduceInstruction, trait ReduceFallbackFn.
- **crates/burn-cubecl-fusion/src/optim/reduce/tune.rs** — Rust source unit Declares struct FusedReduceAutotuneKey, fn fused_reduce_autotune, fn create_key.
- **crates/burn-cubecl-fusion/src/optim/reduce_broadcasted/fuser/base.rs** — Rust source unit Declares struct ReduceBroadcastedFuser, fn new.
- **crates/burn-cubecl-fusion/src/optim/reduce_broadcasted/fuser/block.rs** — Rust source unit Declares struct ReduceBlockFuser, enum ReduceBroadcastedStatus, enum ReduceBlockFusionAnalysis, fn new, fn is_elemwise, fn analyze, fn fuse, fn properties.
- **crates/burn-cubecl-fusion/src/optim/reduce_broadcasted/fuser/full.rs** — Rust source unit Declares struct ReduceBroadcastedFullFuser, fn new, fn num_ops_fused, fn finish, fn register.
- **crates/burn-cubecl-fusion/src/optim/reduce_broadcasted/fuser/full_analyzer.rs** — Rust source unit Declares struct FullFuserAnalyzer, fn new, fn retrieve_next, struct FullFuserAnalysis.
- **crates/burn-cubecl-fusion/src/optim/reduce_broadcasted/fuser/mod.rs** — Rust source unit
- **crates/burn-cubecl-fusion/src/optim/reduce_broadcasted/launch.rs** — Rust source unit Declares struct ReduceBroadcastedFuseBlock, struct FusedReduceBroadcastedLaunch.
- **crates/burn-cubecl-fusion/src/optim/reduce_broadcasted/mod.rs** — Rust source unit Declares mod launch, mod tune, mod unit.
- **crates/burn-cubecl-fusion/src/optim/reduce_broadcasted/optimization.rs** — Rust source unit Declares struct ReduceBroadcastedOptimization, struct ReduceBroadcastedOptimizationInfo, struct ReduceBroadcastedInfo, enum ReduceBlockOptimInfo, fn from_state, fn to_state, struct ReduceBroadcastedOptimizationTuneArg, enum ReduceBlockOptimArg.
- **crates/burn-cubecl-fusion/src/optim/reduce_broadcasted/tune.rs** — Rust source unit Declares struct FusedBroadcastedReduceAutotuneKey, fn fused_broadcasted_reduce_autotune, fn create_key.
- **crates/burn-cubecl-fusion/src/optim/reduce_broadcasted/unit.rs** — Rust source unit Declares struct ReduceFuseBlock, struct ElemwiseFuseBlock, fn reduce_kernel_broadcasted.
- **crates/burn-cubecl-fusion/src/tune.rs** — Rust source unit Declares struct FusionTuneInputs, trait TunedTrace, struct FusionInputGen, struct HandleCollector, struct TuneInput, fn new, fn is_original, fn context.

### crates/burn-cuda

- **crates/burn-cuda/Cargo.toml** — Cargo package manifest for burn-cuda: CUDA backend for the Burn framework
- **crates/burn-cuda/README.md** — Documentation page. Burn CUDA Backend — [Burn](https://github.com/tracel-ai/burn) CUDA backend
- **crates/burn-cuda/src/lib.rs** — crate entry point and exports The CUDA runtime for [Burn](https://github.com/tracel-ai/burn)'s CubeCL backend, for NVIDIA GPUs. Applications enable Burn's `cuda` feature and create a device with `Device::cuda(index)`; Declares type Cuda.

### crates/burn-dataset

- **crates/burn-dataset/Cargo.toml** — Cargo package manifest for burn-dataset: Library with simple dataset APIs for creating ML data pipelines
- **crates/burn-dataset/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **crates/burn-dataset/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **crates/burn-dataset/README.md** — Documentation page. Burn Dataset — > Datasets, transformations and data sources for [Burn](https://github.com/tracel-ai/burn)
- **crates/burn-dataset/examples/hf_dataset.rs** — Rust source unit
- **crates/burn-dataset/examples/speech_commands.rs** — Rust source unit
- **crates/burn-dataset/src/audio/mod.rs** — Rust source unit
- **crates/burn-dataset/src/audio/speech_commands.rs** — Rust source unit Declares enum SpeechCommandClass, struct SpeechItemRaw, struct SpeechItem, struct SpeechCommandsDataset, fn new, fn train, fn test, fn validation.
- **crates/burn-dataset/src/dataset/base.rs** — Rust source unit Declares trait Dataset.
- **crates/burn-dataset/src/dataset/dataframe.rs** — Rust source unit Declares enum DataframeDatasetError, struct DataframeDataset, fn new.
- **crates/burn-dataset/src/dataset/error.rs** — Rust source unit Declares struct DatasetError, fn new.
- **crates/burn-dataset/src/dataset/fake.rs** — Rust source unit Declares struct FakeDataset, fn new.
- **crates/burn-dataset/src/dataset/in_memory.rs** — Rust source unit Declares struct InMemDataset, fn new, fn from_dataset, fn from_json_rows, fn from_csv, struct Sample, struct SampleCsv, fn from_dataset_out_of_bounds.
- **crates/burn-dataset/src/dataset/iterator.rs** — Rust source unit Declares struct DatasetIterator, fn new.
- **crates/burn-dataset/src/dataset/mod.rs** — Rust source unit
- **crates/burn-dataset/src/dataset/sqlite/de.rs** — Rust source unit Deserialization of a database row into a user type. Turso has no serde integration, so this reimplements the mapping `serde_rusqlite` used to provide: a row is handed to serde as a map from column name to column value. That is what lets Declares enum RowError, fn from_row_with_columns.
- **crates/burn-dataset/src/dataset/sqlite/mod.rs** — Rust source unit Declares type Result, enum SqliteDatasetError, struct SqliteDataset, fn from_db_file, fn db_file, fn split, struct SqliteDatasetStorage, fn from_name.
- **crates/burn-dataset/src/lib.rs** — crate entry point and exports # Burn Dataset Datasets, transformations and data sources for Burn. Applications enable the `dataset` feature of `burn` (also enabled by `train`) and use this crate as Declares mod source, mod transform, mod audio, mod vision, mod nlp, mod network, fn string_items.
- **crates/burn-dataset/src/nlp/ag_news.rs** — Rust source unit AG NEWS Dataset Module This module provides functionality for loading the AG NEWS text classification dataset. AG NEWS is a collection of news articles categorized into different topics. Declares struct AgNewsItem, struct AgNewsDataset, fn new, fn train, fn test.
- **crates/burn-dataset/src/nlp/mod.rs** — Rust source unit
- **crates/burn-dataset/src/nlp/text_folder.rs** — Rust source unit Declares struct TextData, struct TextDatasetItem, enum TextLoaderError, struct TextFolderDataset, fn new_classification, fn new_classification_with, fn new_classification_with_items.
- **crates/burn-dataset/src/source/huggingface/downloader.rs** — Rust source unit Declares enum ImporterError, struct HuggingfaceDatasetLoader, fn new, fn with_subset, fn with_base_dir, fn with_huggingface_token, fn with_huggingface_cache_dir, fn with_huggingface_data_dir.
- **crates/burn-dataset/src/source/huggingface/importer.py** — Tracked .py file under crates/burn-dataset/src/source/huggingface; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-dataset/src/source/huggingface/mod.rs** — Rust source unit Declares mod downloader.
- **crates/burn-dataset/src/source/mod.rs** — Rust source unit Declares mod huggingface.
- **crates/burn-dataset/src/transform/composed.rs** — Rust source unit Declares struct ComposedDataset.
- **crates/burn-dataset/src/transform/mapper.rs** — Rust source unit Declares trait Mapper, struct MapperDataset, fn mapper, fn given_mapper_dataset_when_iterate_should_iterate_though_all_map_items.
- **crates/burn-dataset/src/transform/mod.rs** — Rust source unit # Dataset Transformations This module provides a collection of [`crate::Dataset`] composition wrappers; providing composition, subset selection, sampling, random shuffling, and windowing.
- **crates/burn-dataset/src/transform/options.rs** — Rust source unit Declares enum RngSource, enum SizeConfig, fn source, fn resolve.
- **crates/burn-dataset/src/transform/partial.rs** — Rust source unit Declares struct PartialDataset, fn split, fn split_chunks.
- **crates/burn-dataset/src/transform/sampler.rs** — Rust source unit Declares struct SamplerDatasetOptions, fn with_replace_samples, fn with_replacement, fn without_replacement, fn with_size, fn with_source_size, fn with_fixed_size, fn with_size_ratio.
- **crates/burn-dataset/src/transform/selection.rs** — Rust source unit Declares fn iota, fn shuffled_indices, struct SelectionDataset, fn from_indices_checked, fn from_indices_unchecked, fn new_select_all, fn new_shuffled, fn shuffle.
- **crates/burn-dataset/src/transform/shuffle.rs** — Rust source unit Declares struct ShuffledDataset, fn new, fn with_seed.
- **crates/burn-dataset/src/transform/window.rs** — Rust source unit Declares trait Window, trait Windows, struct WindowsIterator, fn new, struct WindowsDataset, fn windows_should_be_equal_to_vec_windows, fn windows_dataset_should_be_equal_to_vec_windows, fn cloned_iterator_should_be_equal.
- **crates/burn-dataset/src/vision/cifar.rs** — Rust source unit CIFAR Dataset Module This module provides functionality for loading the CIFAR-10 and CIFAR-100 image classification datasets. CIFAR (Canadian Institute For Advanced Research) datasets are widely used benchmarks in computer vision, Declares enum CifarType, struct CifarDataset, fn new, fn train, fn test.
- **crates/burn-dataset/src/vision/image_folder.rs** — Rust source unit Declares enum PixelDepth, enum PixelData, fn len, fn is_empty, fn iter, enum Annotation, struct SegmentationMask, struct BoundingBox.
- **crates/burn-dataset/src/vision/mnist.rs** — Rust source unit Declares struct MnistItem, struct MnistDataset, fn train, fn test.
- **crates/burn-dataset/src/vision/mod.rs** — Rust source unit
- **crates/burn-dataset/tests/data/dataset-fmt.csv** — Tracked .csv file under crates/burn-dataset/tests/data; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-dataset/tests/data/dataset.csv** — Tracked .csv file under crates/burn-dataset/tests/data; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-dataset/tests/data/dataset.json** — Structured JSON data/configuration.
- **crates/burn-dataset/tests/data/dataset_coco.json** — Structured JSON data/configuration with top-level keys: images, width, height, id, file_name.
- **crates/burn-dataset/tests/data/image_folder/orange/dot.jpg** — Binary/resource asset (.jpg) stored under crates/burn-dataset/tests/data/image_folder/orange; consumed by its surrounding docs, tests or examples.
- **crates/burn-dataset/tests/data/image_folder/red/dot.JPG** — Binary/resource asset (.JPG) stored under crates/burn-dataset/tests/data/image_folder/red; consumed by its surrounding docs, tests or examples.
- **crates/burn-dataset/tests/data/image_folder/red/dot.png** — Binary/resource asset (.png) stored under crates/burn-dataset/tests/data/image_folder/red; consumed by its surrounding docs, tests or examples.
- **crates/burn-dataset/tests/data/image_folder_coco/dot_triangle.jpg** — Binary/resource asset (.jpg) stored under crates/burn-dataset/tests/data/image_folder_coco; consumed by its surrounding docs, tests or examples.
- **crates/burn-dataset/tests/data/image_folder_coco/one_dot.jpg** — Binary/resource asset (.jpg) stored under crates/burn-dataset/tests/data/image_folder_coco; consumed by its surrounding docs, tests or examples.
- **crates/burn-dataset/tests/data/image_folder_coco/two_dots_and_triangle.jpg** — Binary/resource asset (.jpg) stored under crates/burn-dataset/tests/data/image_folder_coco; consumed by its surrounding docs, tests or examples.
- **crates/burn-dataset/tests/data/segmask_folder/annotations/mask_checkerboard.png** — Binary/resource asset (.png) stored under crates/burn-dataset/tests/data/segmask_folder/annotations; consumed by its surrounding docs, tests or examples.
- **crates/burn-dataset/tests/data/segmask_folder/annotations/mask_checkerboard.txt** — Tracked .txt file under crates/burn-dataset/tests/data/segmask_folder/annotations; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-dataset/tests/data/segmask_folder/annotations/mask_random_2colors.png** — Binary/resource asset (.png) stored under crates/burn-dataset/tests/data/segmask_folder/annotations; consumed by its surrounding docs, tests or examples.
- **crates/burn-dataset/tests/data/segmask_folder/annotations/mask_random_2colors.txt** — Tracked .txt file under crates/burn-dataset/tests/data/segmask_folder/annotations; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-dataset/tests/data/segmask_folder/annotations/mask_random_3colors.png** — Binary/resource asset (.png) stored under crates/burn-dataset/tests/data/segmask_folder/annotations; consumed by its surrounding docs, tests or examples.
- **crates/burn-dataset/tests/data/segmask_folder/annotations/mask_random_3colors.txt** — Tracked .txt file under crates/burn-dataset/tests/data/segmask_folder/annotations; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-dataset/tests/data/segmask_folder/images/image_checkerboard.png** — Binary/resource asset (.png) stored under crates/burn-dataset/tests/data/segmask_folder/images; consumed by its surrounding docs, tests or examples.
- **crates/burn-dataset/tests/data/segmask_folder/images/image_random_2colors.png** — Binary/resource asset (.png) stored under crates/burn-dataset/tests/data/segmask_folder/images; consumed by its surrounding docs, tests or examples.
- **crates/burn-dataset/tests/data/segmask_folder/images/image_random_3colors.png** — Binary/resource asset (.png) stored under crates/burn-dataset/tests/data/segmask_folder/images; consumed by its surrounding docs, tests or examples.
- **crates/burn-dataset/tests/data/sqlite-dataset.db** — Binary/resource asset (.db) stored under crates/burn-dataset/tests/data; consumed by its surrounding docs, tests or examples.
- **crates/burn-dataset/tests/data/text_folder/negative/sample1.txt** — Tracked .txt file under crates/burn-dataset/tests/data/text_folder/negative; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-dataset/tests/data/text_folder/negative/sample2.txt** — Tracked .txt file under crates/burn-dataset/tests/data/text_folder/negative; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-dataset/tests/data/text_folder/positive/sample1.txt** — Tracked .txt file under crates/burn-dataset/tests/data/text_folder/positive; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-dataset/tests/data/text_folder/positive/sample2.txt** — Tracked .txt file under crates/burn-dataset/tests/data/text_folder/positive; supports the crate, example, documentation or repository tooling in that directory.

### crates/burn-derive

- **crates/burn-derive/Cargo.toml** — Cargo package manifest for burn-derive: Derive crate for the Burn framework
- **crates/burn-derive/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **crates/burn-derive/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **crates/burn-derive/README.md** — Documentation page. Burn Derive — > Derive macros for [Burn](https://github.com/tracel-ai/burn)
- **crates/burn-derive/src/autodiff_signal/mod.rs** — Rust source unit Declares fn derive_impl.
- **crates/burn-derive/src/config/analyzer.rs** — Rust source unit Declares struct ConfigAnalyzerFactory, trait ConfigAnalyzer, fn new, fn create_analyzer.
- **crates/burn-derive/src/config/analyzer_enum.rs** — Rust source unit Declares struct ConfigEnumAnalyzer, fn new.
- **crates/burn-derive/src/config/analyzer_struct.rs** — Rust source unit Declares struct ConfigStructAnalyzer, fn new.
- **crates/burn-derive/src/config/base.rs** — Rust source unit Declares fn derive_impl.
- **crates/burn-derive/src/config/mod.rs** — Rust source unit
- **crates/burn-derive/src/einsum/mod.rs** — Rust source unit Compile literal equations into tensor operations. The public macro wrapper in burn-tensor forwards `$crate`, keeping the expansion independent of dependency renaming. Declares struct EinsumInput, fn expand.
- **crates/burn-derive/src/lib.rs** — crate entry point and exports Derive and procedural macros for Burn. Use these through `burn`, which re-exports them; this crate is not meant to be a direct dependency. Declares mod autodiff_signal, mod config, mod einsum, mod module, mod record_state, mod shape, mod shared, fn module_derive.
- **crates/burn-derive/src/module/base.rs** — Rust source unit Declares fn derive_impl.
- **crates/burn-derive/src/module/codegen.rs** — Rust source unit Declares trait ModuleCodegen, fn generate_module_standard, fn generate_module_stateless.
- **crates/burn-derive/src/module/codegen_enum.rs** — Rust source unit Declares struct EnumModuleCodegen, fn from_ast, fn has_module_fields, struct EnumVariant, enum VariantFields, fn parse_variants.
- **crates/burn-derive/src/module/codegen_struct.rs** — Rust source unit Declares struct StructModuleCodegen, fn from_ast, fn has_module_fields, struct ModuleField, enum ModuleFieldAttribute, struct ModuleFieldType, fn parse_module_fields, fn parse_module_field_type.
- **crates/burn-derive/src/module/display.rs** — Rust source unit Declares fn display_fn.
- **crates/burn-derive/src/module/generics.rs** — Rust source unit Declares fn module_generics.
- **crates/burn-derive/src/module/mod.rs** — Rust source unit Declares mod codegen, mod codegen_enum, mod codegen_struct, mod display, mod generics.
- **crates/burn-derive/src/record_state/mod.rs** — Rust source unit Declares fn derive_impl.
- **crates/burn-derive/src/shape/mod.rs** — Rust source unit Implementation of `assert_shape!` and `debug_assert_shape!`. The public macros and their documentation live in burn-tensor, whose `macro_rules!` wrappers forward `$crate` so the expansion can name `Tensor::dims` by path. Declares struct ShapeInput, enum Mode, fn expand.
- **crates/burn-derive/src/shared/attribute.rs** — Rust source unit Declares struct AttributeAnalyzer, struct AttributeItem, fn new, fn item, fn has_name.
- **crates/burn-derive/src/shared/enum_variant.rs** — Rust source unit Declares fn map_enum_variant.
- **crates/burn-derive/src/shared/field.rs** — Rust source unit Declares struct FieldTypeAnalyzer, fn new, fn ident, fn is_of_type, fn first_generic_field, fn path_generic_argument, fn docs, fn attributes.
- **crates/burn-derive/src/shared/mod.rs** — Rust source unit Declares mod attribute, mod enum_variant, mod field.

### crates/burn-dispatch

- **crates/burn-dispatch/Cargo.toml** — Cargo package manifest for burn-dispatch: Backend dispatch for the Burn framework
- **crates/burn-dispatch/README.md** — Documentation page. Burn Backend Dispatch — > Runtime backend selection for [Burn](https://github.com/tracel-ai/burn)
- **crates/burn-dispatch/build.rs** — Rust source unit
- **crates/burn-dispatch/src/backend.rs** — backend contract or execution implementation Declares enum DispatchGraph, struct Dispatch, fn is_tracked, fn enumerate, fn enumerate_cube, fn cube_devices.
- **crates/burn-dispatch/src/device.rs** — Rust source unit Declares enum DispatchDevice, const CAPABILITIES_QUERY, fn capabilities, struct AutodiffDevice, fn new, fn inner, fn gradient_checkpointing_strategy, enum GradientCheckpointingStrategy.
- **crates/burn-dispatch/src/lib.rs** — crate entry point and exports Burn multi-backend dispatch. # Available Backends The dispatch backend supports the following variants, each enabled via cargo features: Declares mod backend, mod device, mod tensor, mod remote_server, struct NoBackend, fn unreachable, mod backends, mod router_extension.
- **crates/burn-dispatch/src/macros.rs** — Rust source unit
- **crates/burn-dispatch/src/ops/activation.rs** — operation implementation
- **crates/burn-dispatch/src/ops/bool_tensor.rs** — operation implementation
- **crates/burn-dispatch/src/ops/collective.rs** — operation implementation
- **crates/burn-dispatch/src/ops/distributed.rs** — operation implementation
- **crates/burn-dispatch/src/ops/int_tensor.rs** — operation implementation
- **crates/burn-dispatch/src/ops/mod.rs** — operation implementation Declares mod transfer.
- **crates/burn-dispatch/src/ops/module.rs** — operation implementation
- **crates/burn-dispatch/src/ops/qtensor.rs** — operation implementation
- **crates/burn-dispatch/src/ops/tensor.rs** — operation implementation
- **crates/burn-dispatch/src/ops/transaction.rs** — operation implementation
- **crates/burn-dispatch/src/ops/transfer.rs** — operation implementation Declares fn float_transfer, struct HostTransfer.
- **crates/burn-dispatch/src/remote_server.rs** — Rust source unit Serving Burn's own backends: the backend is the one the devices belong to. Lives in `burn-dispatch` because matching on [`DispatchDevice`] requires the local `cube_backend` cfg set by this crate's `build.rs`, plus visibility of every in-tree `BackendIr` Declares fn serve, fn serve_async, fn into_protocol.
- **crates/burn-dispatch/src/shard.rs** — Rust source unit Declares fn from_shards, fn into_shards, fn sharding.
- **crates/burn-dispatch/src/tensor.rs** — Rust source unit Declares enum BackendTensor, fn float, fn as_float, fn int, fn bool, fn quantized, fn autodiff, fn as_autodiff.

### crates/burn-einsum

- **crates/burn-einsum/Cargo.toml** — Cargo package manifest for burn-einsum: Shared equation parsing and execution planning for Burn's einsum APIs
- **crates/burn-einsum/README.md** — Documentation page. burn-einsum — [![Current Crates.io Version](https://img.shields.io/crates/v/burn-einsum.svg)](https://crates.io/crates/burn-einsum)
- **crates/burn-einsum/src/lib.rs** — crate entry point and exports Shape-independent equation parsing and planning shared by Burn's einsum interfaces. Named labels use the range `0..52`: uppercase letters first, followed by lowercase letters. [`ELLIPSIS`] represents the dimensions matched by `...`. Declares const ELLIPSIS, struct Equation, fn parse, fn inputs, fn output, fn plan, fn input_rank, fn output_rank.
- **crates/burn-einsum/src/plan.rs** — Rust source unit Equation-dependent execution planning, with symbolic ellipsis dimensions. Declares enum Axis, struct Diagonal, struct InputPlan, struct MatmulPlan, struct ContractionPlan, struct Plan, fn new.

### crates/burn-flex

- **crates/burn-flex/ACKNOWLEDGMENTS.md** — Documentation page. Acknowledgments — burn-flex draws on ideas and techniques from several open-source projects.
- **crates/burn-flex/ARCHITECTURE.md** — Documentation page. burn-flex Architecture — A pure-Rust CPU backend for [Burn](https://github.com/tracel-ai/burn).
- **crates/burn-flex/BENCHMARKS.md** — Documentation page. Flex Benchmarks — Flex CPU backend timings on an Apple M3 Max, with the default features (`std`, `simd`, `rayon`).
- **crates/burn-flex/COMPARISON.md** — Documentation page. burn-flex vs burn-ndarray: Comprehensive Comparison — > Historical comparison with `burn-ndarray`, deprecated in 0.22 and removed after the 0.22 release.
- **crates/burn-flex/Cargo.toml** — Cargo package manifest for burn-flex: A fast, portable CPU backend for the Burn framework
- **crates/burn-flex/README.md** — Documentation page. burn-flex — [![Current Crates.io Version](https://img.shields.io/crates/v/burn-flex.svg)](https://crates.io/crates/burn-flex)
- **crates/burn-flex/src/backend.rs** — backend contract or execution implementation Declares type FlexRng, static SEED, fn get_seeded_rng, struct FlexDevice, struct Flex.
- **crates/burn-flex/src/layout.rs** — Rust source unit Declares struct Layout, fn contiguous_strides_usize, fn slice_base_offset, fn contiguous, fn new, fn shape, fn strides, fn start_offset.
- **crates/burn-flex/src/lib.rs** — crate entry point and exports # burn-flex A fast, portable CPU backend for [Burn](https://github.com/tracel-ai/burn). ## Features Declares mod ops, mod simd.
- **crates/burn-flex/src/ops/activation.rs** — operation implementation Activation function operations for the Flex backend. Each activation is implemented as a single-pass unary operation, replacing the default multi-op compositions from Burn's trait defaults. Declares fn softmax, fn layer_norm.
- **crates/burn-flex/src/ops/attention.rs** — operation implementation Attention (scaled dot-product) for CPU. Computes: softmax(Q @ K^T * scale + bias) @ V Two strategies, auto-selected by `attention()` based on sequence length: Declares fn attention, fn attention_flash, fn attention_naive.
- **crates/burn-flex/src/ops/binary.rs** — operation implementation Binary tensor operations (add, sub, mul, div). Declares enum BinaryOp, fn binary_op, fn simd_zip_map, fn binary_op_typed, fn apply_2d_strided, fn scalar_op, fn scalar_op_typed, fn int_binary_op.
- **crates/burn-flex/src/ops/bool.rs** — operation implementation Bool tensor operations for the Flex backend.
- **crates/burn-flex/src/ops/cat.rs** — operation implementation Concatenation operations for FlexTensor. Declares fn cat.
- **crates/burn-flex/src/ops/collective.rs** — operation implementation
- **crates/burn-flex/src/ops/comparison.rs** — operation implementation Comparison operations returning boolean tensors. Declares fn compare, fn compare_elem, fn make_bool_tensor, fn greater, fn greater_elem, fn greater_equal, fn greater_equal_elem, fn lower.
- **crates/burn-flex/src/ops/conv.rs** — operation implementation Forward convolution operations using tiled im2col + gemm approach. All convolutions (1D, 2D, 3D) use a unified 3D implementation: - conv1d: adds two size-1 dimensions, calls conv3d, squeezes output
- **crates/burn-flex/src/ops/conv_common.rs** — operation implementation Shared macros and helpers for forward and transposed convolution. Declares fn squeeze_3d_to_1d, fn squeeze_3d_to_2d, fn convert_bf16_to_f32, fn convert_f32_to_bf16, fn add_bias.
- **crates/burn-flex/src/ops/conv_transpose.rs** — operation implementation Transposed convolution operations using GEMM + col2im approach. All transposed convolutions (1D, 2D, 3D) use a unified 3D implementation: - conv_transpose1d: adds two size-1 dimensions, calls conv_transpose3d, squeezes output
- **crates/burn-flex/src/ops/cumulative.rs** — operation implementation Cumulative operations along a dimension. Declares fn cumsum, fn cumprod, fn cumsum_f32, fn cumsum_f64, fn cumprod_f32, fn cumprod_f64, fn cummin, fn cummin_f32.
- **crates/burn-flex/src/ops/deform_conv.rs** — operation implementation Deformable convolution implementation using im2col + GEMM. Deformable convolution applies learned offsets to the sampling grid, allowing the network to adaptively adjust its receptive field. Declares fn deform_conv2d_f32, fn deform_conv2d_backward_f32, fn deform_conv2d_f64.
- **crates/burn-flex/src/ops/expand.rs** — operation implementation Expand operation for broadcasting tensors to larger shapes. Declares fn broadcast_shape, fn broadcast_binary, fn expand.
- **crates/burn-flex/src/ops/fft.rs** — operation implementation Real FFT (rfft) via Cooley-Tukey with aggressive optimization. Key optimizations: - Real FFT via complex packing: pack N real values as N/2 complex, Declares fn radix4_simd, fn rfft_f32, fn rfft_f64, fn rfft_f16, fn rfft_bf16, fn irfft_f32, fn irfft_f64, fn irfft_f16.
- **crates/burn-flex/src/ops/flip.rs** — operation implementation Flip operation for reversing tensor elements along axes. With signed strides, flip is a zero-copy operation that simply negates the stride and adjusts the start offset for each flipped axis. Declares fn flip.
- **crates/burn-flex/src/ops/float.rs** — operation implementation Float tensor operations for the Flex backend.
- **crates/burn-flex/src/ops/gather_scatter.rs** — operation implementation Gather and scatter operations for indexed tensor access. Declares fn gather, fn scatter_add, fn scatter_assign, fn scatter_mul, fn scatter_min, fn scatter_max, fn select, fn select_add.
- **crates/burn-flex/src/ops/grid_sample.rs** — operation implementation Grid sampling operations for FlexTensor. Supported dtypes: f32, f64, f16, bf16. All dtypes share a single f64 compute path. This is required for f16/bf16 correctness (so coordinate Declares fn grid_sample_2d.
- **crates/burn-flex/src/ops/int.rs** — operation implementation Int tensor operations for the Flex backend.
- **crates/burn-flex/src/ops/interpolate.rs** — operation implementation Interpolation operations for image resizing. Supported modes: - Nearest: Floor-based coordinate mapping (fastest) Declares fn map_coordinate.
- **crates/burn-flex/src/ops/mask.rs** — operation implementation Mask operations for conditional element replacement. Declares fn mask_fill, fn mask_fill_f32, fn mask_fill_f64, fn mask_fill_f16, fn mask_fill_bf16, fn mask_fill_i64, fn mask_fill_u64, fn mask_fill_bool.
- **crates/burn-flex/src/ops/matmul.rs** — operation implementation Matrix multiplication via gemm crate. Optimizations: - Strided gemm for f32/f64/f16 avoids copying non-contiguous tensors Declares fn matmul, fn int_matmul.
- **crates/burn-flex/src/ops/mod.rs** — operation implementation Backend operations implementations. Declares const INDEX_DTYPE, const PARALLEL_THRESHOLD, struct SendMutPtr, fn new, fn write, fn ptr_add, fn float_storage_as_f32, mod activation.
- **crates/burn-flex/src/ops/module.rs** — operation implementation Module operations for the Flex backend. These operations power neural network modules like convolutions and pooling. Declares fn cast_to_f32, fn cast_from_f32.
- **crates/burn-flex/src/ops/pool.rs** — operation implementation Pooling operations using a unified 3D implementation. All pooling (1D, 2D, 3D) uses a unified 3D implementation: - pool1d: adds two size-1 dimensions, calls pool3d, squeezes output Declares fn max_pool3d_with_indices_bf16, fn max_pool3d_f32, fn max_pool3d_f64, fn max_pool3d_f16, fn max_pool3d_bf16, fn max_pool2d_with_indices_f32, fn max_pool2d_with_indices_f64, fn max_pool2d_with_indices_f16.
- **crates/burn-flex/src/ops/qtensor.rs** — operation implementation Quantized tensor operations for the Flex backend.
- **crates/burn-flex/src/ops/reduce.rs** — operation implementation Reduction operations for FlexTensor. Optimized with: - Strided iteration (no copy for non-contiguous tensors) Declares fn sum, fn sum_dim, fn mean_dim, fn prod, fn prod_dim, fn max, fn min, fn argmax.
- **crates/burn-flex/src/ops/repeat_dim.rs** — operation implementation Repeat a tensor along a dimension. Declares fn repeat_dim.
- **crates/burn-flex/src/ops/slice.rs** — operation implementation Slice operations for FlexTensor. Declares fn slice, fn slice_assign.
- **crates/burn-flex/src/ops/sort.rs** — operation implementation Sort and argsort operations for FlexTensor. Operates directly on storage without TensorData round-trips. Declares fn sort, fn sort_with_indices, fn argsort.
- **crates/burn-flex/src/ops/transaction.rs** — operation implementation Transaction operations for the Flex backend.
- **crates/burn-flex/src/ops/unary.rs** — operation implementation Unary tensor operations (exp, log, sqrt, sin, cos, etc.). Declares fn float_predicate, fn unary_op, fn simd_map, fn simd_map_float, fn exp, fn log, fn log1p, fn sqrt.
- **crates/burn-flex/src/ops/unfold.rs** — operation implementation Unfold operation for sliding window extraction. Implemented as a zero-copy strided view. The output tensor shares storage with the input, using strides to represent overlapping windows. Declares fn unfold, fn unfold_f32, fn unfold_f64, fn unfold_bool, fn unfold_int.
- **crates/burn-flex/src/qtensor.rs** — Rust source unit Declares struct FlexQTensor, fn new, fn tensor, fn scales.
- **crates/burn-flex/src/quant_codes.rs** — Rust source unit Declares trait QuantCodes.
- **crates/burn-flex/src/simd/aligned.rs** — Rust source unit SIMD-aligned memory allocation utilities. Provides aligned vectors for optimal SIMD performance. Uses 64-byte alignment to support all SIMD instruction sets (NEON: 16B, AVX2: 32B, AVX-512: 64B). Declares const SIMD_ALIGN, type AlignedVec, fn alloc_aligned, fn alloc_aligned_zeroed, fn to_vec, fn from_slice.
- **crates/burn-flex/src/simd/kernels.rs** — Rust source unit Portable SIMD kernels using macerator. These kernels work across all architectures supported by macerator: - aarch64 (NEON) Declares fn sum_f32, fn scatter_add_f32, fn scatter_add_batched, fn sum_rows_f32, fn sum_rows_at_f32, fn max_f32, fn min_f32.
- **crates/burn-flex/src/simd/mod.rs** — Rust source unit SIMD-optimized kernels for tensor operations. Provides portable SIMD implementations via `macerator` with automatic dispatch to the best available instruction set: Declares mod kernels, mod aligned.
- **crates/burn-flex/src/simd/portable.rs** — Rust source unit Portable SIMD kernels using macerator. Replaces platform-specific implementations (neon.rs) with a single portable implementation that auto-dispatches to NEON/AVX2/SSE/SIMD128/scalar. Declares fn abs_inplace_f32, fn recip_inplace_f32, const MAX_LANES, trait LaneOp, fn map_inplace, fn map_to_vec, trait LaneOp2, struct Swap.
- **crates/burn-flex/src/simd/scalar.rs** — Rust source unit Declares enum CmpOp, fn bool_not_u8, fn bool_not_inplace_u8, fn bool_and_u8, fn bool_or_u8, fn bool_xor_u8, fn bool_and_inplace_u8, fn bool_or_inplace_u8.
- **crates/burn-flex/src/strided_index.rs** — Rust source unit Declares struct StridedIter, fn new.
- **crates/burn-flex/src/tensor.rs** — Rust source unit Declares struct FlexTensor, fn new, fn from_data, fn into_data, fn is_unique, fn layout, fn with_layout, fn dtype.
- **crates/burn-flex/src/zip.rs** — Rust source unit Joint dimension-collapsing for zipped element-wise iteration. The generic fallback for binary element-wise ops used to walk both operands with a per-element [`StridedIter`](crate::strided_index::StridedIter) Declares const ZIP_MAX_RANK, struct ZipNest, fn inner, fn lhs_is_dense, fn lhs_is_dense_from_zero, fn for_each_run, fn collapse_for_zip, fn zip_map.

### crates/burn-fusion

- **crates/burn-fusion/CONTRIBUTOR.md** — Documentation page. Contributing to `burn-fusion` — Fusion reorders and merges work, so a failure in one kernel is not confined to one operation.
- **crates/burn-fusion/Cargo.toml** — Cargo package manifest for burn-fusion: Kernel fusion backend decorator for the Burn framework
- **crates/burn-fusion/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **crates/burn-fusion/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **crates/burn-fusion/README.md** — Documentation page. Burn Fusion — > Kernel fusion for [Burn](https://github.com/tracel-ai/burn), as a backend decorator
- **crates/burn-fusion/src/backend.rs** — backend contract or execution implementation Declares fn get_client, fn server_error, struct Fusion, enum FuserStatus, struct FuserProperties, trait OperationFuser, trait NumOperations, trait Optimization.
- **crates/burn-fusion/src/client.rs** — Rust source unit Declares struct GlobalFusionClient, fn load, fn new, fn tag_shared_view, fn register, fn foreign_drop, fn run, fn sync.
- **crates/burn-fusion/src/custom.rs** — Rust source unit Metadata and support for opaque, deferred backend extensions. Metadata callbacks describe outputs with [`TensorSpec`](crate::custom::TensorSpec) before registration. The generated wrapper assigns tensor IDs and queues an Declares struct TensorSpec, fn new, trait ExtensionMetadata, trait FusionValueAdapter, struct OutputTensor, struct OperationFn, trait RemoteValueAdapter, enum IrMismatch.
- **crates/burn-fusion/src/inspect.rs** — Rust source unit Test-only introspection into fusion runtime behavior. When a [`FusionInspector`] is installed for a given [`StreamId`], every execution plan that runs on that stream is captured as a [`FusionReport`] describing which Declares struct FusionReport, fn format_table, fn fused_blocks, fn unfused_blocks, fn total_operations, fn assert_single_fused_block, fn fuser_name, fn ops_match.
- **crates/burn-fusion/src/lib.rs** — crate entry point and exports # Burn Fusion Kernel fusion as a backend decorator. [`Fusion`] wraps a backend that implements [`FusionBackend`] and defers its operations Declares mod client, mod stream, mod search, mod observer, mod inspect, mod custom.
- **crates/burn-fusion/src/observer.rs** — Rust source unit Watching the fusion server register operations and run blocks of them. Fusion decouples *when* an operation is recorded from *when* its work runs: an operation is registered as the program reaches it and executed later, Declares trait FusionObserver, struct FusionObservation, struct BlockOperations, fn new, fn iter, fn notify_registered, fn observe_block.
- **crates/burn-fusion/src/op.rs** — Rust source unit Declares struct UnfusedOp, fn new, fn execute, fn skipped.
- **crates/burn-fusion/src/ops/activation.rs** — operation implementation
- **crates/burn-fusion/src/ops/base.rs** — operation implementation Declares struct NoOp.
- **crates/burn-fusion/src/ops/binary.rs** — operation implementation
- **crates/burn-fusion/src/ops/bool_tensor.rs** — operation implementation
- **crates/burn-fusion/src/ops/collective.rs** — operation implementation A member is one of the tensors a collective is given, as [`CollectiveOps`](burn_backend::ops::CollectiveOps) defines it: member `i` is position `i` of the input, on its own device, and receives position `i` of the output. Declares enum Collective, trait CollectivePart, struct PartsInFlight, fn wait_until_none.
- **crates/burn-fusion/src/ops/distributed.rs** — operation implementation
- **crates/burn-fusion/src/ops/int_tensor.rs** — operation implementation
- **crates/burn-fusion/src/ops/mod.rs** — operation implementation
- **crates/burn-fusion/src/ops/module.rs** — operation implementation
- **crates/burn-fusion/src/ops/qtensor.rs** — operation implementation
- **crates/burn-fusion/src/ops/tensor.rs** — operation implementation
- **crates/burn-fusion/src/ops/transaction.rs** — operation implementation
- **crates/burn-fusion/src/ops/unary.rs** — operation implementation
- **crates/burn-fusion/src/search/block.rs** — Rust source unit Declares struct Block, enum RegistrationResult, struct BlockOptimization, fn constituents, fn seed_constituent, struct OperationNode, fn new, fn sort.
- **crates/burn-fusion/src/search/graph/dag.rs** — Rust source unit Declares struct Dag, fn new, fn len, fn depends_on, fn topological_order, fn is_acyclic, fn reachability, struct Reachability.
- **crates/burn-fusion/src/search/graph/lifetime.rs** — Rust source unit Declares fn is_valid_execution_order.
- **crates/burn-fusion/src/search/graph/mod.rs** — Rust source unit A small, self-contained dependency-graph toolkit used by the fusion search. Everything here is generic over the [GraphNode] trait — nothing depends on the tensor IR — so the algorithms can be unit-tested in isolation and reused at different granularities: fusion
- **crates/burn-fusion/src/search/graph/node.rs** — Rust source unit Declares trait GraphNode.
- **crates/burn-fusion/src/search/graph/subgraph.rs** — Rust source unit Declares struct SubGraph, fn empty, fn single, fn is_empty, fn len, fn insert, fn contains, fn union_with.
- **crates/burn-fusion/src/search/graph/tests.rs** — Rust source unit
- **crates/burn-fusion/src/search/merging.rs** — Rust source unit Declares enum MergeBlocksResult, fn merge_blocks.
- **crates/burn-fusion/src/search/mod.rs** — Rust source unit Declares mod graph, mod merging, mod testing.
- **crates/burn-fusion/src/search/optimization/blocks.rs** — Rust source unit Declares struct BlocksOptimizer, enum BlocksOptimizerResult, fn new, fn optimize.
- **crates/burn-fusion/src/search/optimization/mod.rs** — Rust source unit
- **crates/burn-fusion/src/search/optimization/stream.rs** — Rust source unit Declares struct StreamOptimizer, fn new, fn register, fn optimize, fn reset, fn still_optimizing.
- **crates/burn-fusion/src/search/optimization/tests.rs** — Rust source unit Tests for the [StreamOptimizer] and the underlying [BlocksOptimizer]. These tests focus on whether the optimizer reorders operations across independent blocks to find better fusion opportunities. Two operations end
- **crates/burn-fusion/src/search/testing.rs** — Rust source unit Shared IR constructors for the search tests. Declares fn tensor, fn add, fn add_rw.
- **crates/burn-fusion/src/server.rs** — Rust source unit Declares struct FusionServer, fn new, fn register, fn foreign_drop, fn tag_shared_view, fn drain_stream, fn read_float, fn read_int.
- **crates/burn-fusion/src/stream/base.rs** — Rust source unit
- **crates/burn-fusion/src/stream/context.rs** — Rust source unit Declares struct Context, fn fork, struct ScalarId, struct OperationConverter, struct ContextGuard, fn new, trait RelativeOps, fn num_relative_shapes.
- **crates/burn-fusion/src/stream/execution/base.rs** — Rust source unit Declares enum ExecutionMode, trait Operation.
- **crates/burn-fusion/src/stream/execution/explorer.rs** — Rust source unit Declares struct Explorer, enum ExplorationAction, fn new, fn on_new_operation, fn is_up_to_date, fn explore, fn num_explorations, fn reset.
- **crates/burn-fusion/src/stream/execution/mod.rs** — Rust source unit Declares mod validator, mod trace, mod tests.
- **crates/burn-fusion/src/stream/execution/ordering.rs** — Rust source unit Declares struct Executed, struct OrderedExecution, struct FallbackOp, fn execute, fn operation_within_optimization, fn new, fn finish, fn consume_stalled.
- **crates/burn-fusion/src/stream/execution/policy.rs** — Rust source unit Declares struct Policy, enum Action, fn new, fn action, fn update, fn reset, fn assert_updates, fn new_ops.
- **crates/burn-fusion/src/stream/execution/processor.rs** — Rust source unit Declares struct Processor, trait StreamSegment, fn new, fn process, fn num_explorations.
- **crates/burn-fusion/src/stream/execution/scope/base.rs** — Rust source unit Declares type Panic, enum Outcome, enum OnPanic, trait Handles, fn claim_block, struct WriteScope, fn over, fn over_block.
- **crates/burn-fusion/src/stream/execution/scope/mod.rs** — Rust source unit One scope around one unit of work. Without it, every execution site keeps the same bookkeeping by hand: decide whether the inputs can be trusted, claim the write set on each failure path,
- **crates/burn-fusion/src/stream/execution/tests.rs** — Rust source unit A testing module that ensures the correctness of the explorer, policy, and processor. The primary focus is on validating the seamless interaction between these three components to execute and optimize a stream of operations accurately. Declares struct TestStream, struct TestOptimizationBuilder, struct TestOptimization, struct TestSegment, fn operations, fn optimization, fn new, fn operation_1.
- **crates/burn-fusion/src/stream/execution/trace.rs** — Rust source unit Full-level fusion logging and the shared data model used by both the logger and the test-only [`FusionInspector`](crate::inspect::FusionInspector). A single execution of a [`ExecutionStrategy`] is flattened into a sequence of Declares struct FusionBlock, enum BlockKind, fn log_execution_table, fn collect_blocks, fn format_table, fn op_kind.
- **crates/burn-fusion/src/stream/execution/validator.rs** — Rust source unit Declares struct OperationsValidator, enum ValidatorState, trait OperationsStore, fn new, fn update, struct TriggerOperationsStore, enum TriggerValidator, enum TriggerProgress.
- **crates/burn-fusion/src/stream/memory_checks.rs** — Rust source unit Declares struct MemoryChecks, fn check_memory_leaks, fn check.
- **crates/burn-fusion/src/stream/mod.rs** — Rust source unit Declares mod execution, mod queue, mod store, mod memory_checks.
- **crates/burn-fusion/src/stream/multi.rs** — Rust source unit Declares struct MultiStream, fn new, fn register, fn tag_shared_view, fn mark_read, fn drain, fn read_plan, fn defer_free.
- **crates/burn-fusion/src/stream/multi/tests.rs** — Rust source unit Cross-thread last-use (consuming read or foreign `Drop`) of a tensor. The core property is determinism: the composition must depend on the home thread's op sequence alone, never on when the foreign message lands (the
- **crates/burn-fusion/src/stream/queue/base.rs** — Rust source unit Declares struct OperationQueue, fn new, fn references_tensor, fn flush_deferred, fn add.
- **crates/burn-fusion/src/stream/queue/execution.rs** — Rust source unit Declares fn execute, fn execute_unfused.
- **crates/burn-fusion/src/stream/queue/mod.rs** — Rust source unit
- **crates/burn-fusion/src/stream/store/base.rs** — Rust source unit Declares struct ExecutionPlanStore, enum ExecutionStrategy, fn max_index, fn max_relative_shape_id, enum ExecutionTrigger, type ExecutionPlanId, struct ExecutionPlan, fn new.
- **crates/burn-fusion/src/stream/store/index.rs** — Rust source unit Declares struct ExecutionPlanIndex, enum SearchQuery, enum InsertQuery, fn find, fn insert.
- **crates/burn-fusion/src/stream/store/mod.rs** — Rust source unit
- **crates/burn-fusion/src/tensor/base.rs** — Rust source unit Declares struct FusionTensor, fn new, fn to_ir_out, fn into_ir, fn into_data, fn q_into_data, fn int_into_data, fn bool_into_data.
- **crates/burn-fusion/src/tensor/deferred.rs** — Rust source unit Drops that cannot be registered where they are raised. Registering a drop re-enters the client, which can drain the stream and run queued work. A thread that does that while it is unwinding raises a second Declares fn defer, fn flush.
- **crates/burn-fusion/src/tensor/held.rs** — Rust source unit The read-only inputs of the operation a thread is building, each clone's reference held until the operation is submitted: released earlier, a clone dropped on another thread meanwhile would be the last and free the tensor ahead of the operation that reads it. Declares fn hold, fn count, fn release, struct HeldInput, fn new.
- **crates/burn-fusion/src/tensor/mod.rs** — Rust source unit Declares mod deferred, mod held.

### crates/burn-instrument

- **crates/burn-instrument/Cargo.toml** — Cargo package manifest for burn-instrument: Measure where a Burn model's device time goes, component by component
- **crates/burn-instrument/src/bounds.rs** — Rust source unit Declares struct Bounds, fn bytes, fn moves_within, fn tensor_bytes.
- **crates/burn-instrument/src/breakdown/base.rs** — Rust source unit What an instrumented run leaves behind: the components it entered, the kernels each launched, and what the instrument itself can say about how far those numbers are to be trusted. Declares struct Breakdown, fn kernels, fn untimed, fn total_time, fn total_wait, fn fused_elsewhere, fn components, struct Kernel.
- **crates/burn-instrument/src/breakdown/file.rs** — Rust source unit A measurement as a file: versioned JSON that reads back on any machine, with or without a runtime. Declares const MEASUREMENT_FILE_VERSION, struct Measurement, enum MeasurementFileError, fn write, fn read.
- **crates/burn-instrument/src/breakdown/fused_elsewhere.rs** — Rust source unit The components of a breakdown whose work ran in a kernel recorded elsewhere. Declares struct FusedElsewhere, enum FusedShare, fn share.
- **crates/burn-instrument/src/breakdown/mod.rs** — Rust source unit
- **crates/burn-instrument/src/breakdown/nanoseconds.rs** — Rust source unit A [`Duration`] as a whole number of nanoseconds, which any reader of the file can use. Declares fn serialize, fn deserialize, mod optional.
- **crates/burn-instrument/src/component_path.rs** — Rust source unit Where a component sits in a breakdown, named by the labels leading to it. Declares struct ComponentPath, fn new, fn child, fn starts_with, fn labels.
- **crates/burn-instrument/src/instrument/base.rs** — Rust source unit Declares struct Instrument, const WARMUP_RUNS, const SEED, const SAMPLE_RUNS, fn new, fn warmup, fn samples, fn dtype.
- **crates/burn-instrument/src/instrument/component_tree.rs** — Rust source unit The tree an instrumented run leaves behind: which components it entered, how they nested, what each declared it should cost, and how long each took. Nesting is a consequence of composition — a component's forward calls its Declares struct ComponentTree, struct ComponentId, fn enter, fn exit, fn innermost, fn count_launch, fn credit, fn charge_idle.
- **crates/burn-instrument/src/instrument/cursor.rs** — Rust source unit Which component a kernel launch is recorded under, on whichever thread issues it. A launch belongs to the component that was open when its work was registered — a point in the op stream, not a point in time. The two part as Declares enum Attribution, struct Placement, fn at, enum Fusion, struct Member, struct MemberCount, fn several, struct LaunchCursor.
- **crates/burn-instrument/src/instrument/mod.rs** — Rust source unit
- **crates/burn-instrument/src/instrument/origins.rs** — Rust source unit Which component each operation the fusion server registered came from, and so whose work a block of them carries out. Sealing order says which component a segment ran *during*, not whose work Declares struct OperationId, fn new, struct OperationOrigins, fn record, fn clear, enum BlockOrigin, fn placement.
- **crates/burn-instrument/src/instrument/pricing.rs** — Rust source unit The floors of a run, taken in a run of their own so the one timed evaluates none. Declares struct Floors, fn next, struct Pricing, fn floors.
- **crates/burn-instrument/src/instrument/recorder.rs** — Rust source unit Where every event of an instrumented run is recorded: the components it enters, from the thread driving the model, and the kernels, blocks and timings the runtimes report, from whichever thread issues them. Declares struct RunRecorder, fn new, fn finish.
- **crates/burn-instrument/src/instrument/timing.rs** — Rust source unit What the device spent on each launch: the timings a run hands over unread, and what they say about the run once read back. Declares struct Timings, fn keep, fn read_at_launch, fn take_kept, fn unplace, fn quality, struct TimingQuality, struct Kept.
- **crates/burn-instrument/src/instrument/watching.rs** — Rust source unit Installing a run's recorder as the runtimes' observer, one run at a time. The runtime's slot is process-wide, and it has to be: a launch does not arrive on the thread that entered the components — burn's fusion processes a Declares struct Watching, fn new, struct Claim, fn take.
- **crates/burn-instrument/src/label.rs** — Rust source unit Declares fn role_label.
- **crates/burn-instrument/src/lib.rs** — crate entry point and exports Measure where a model's device time goes, component by component. A component declares itself with [`compute`], an attribute on the method that runs it. Every call then opens a tag carrying a [`Declaration`] (its label, the execution that served it,
- **crates/burn-instrument/src/observed.rs** — Rust source unit The test double for the [`ComponentObserver`] seam: one observation of a run, read as the exact sequence of entries and exits. Declares struct Entered, fn lines, fn sites, fn events, fn entered, fn installed.
- **crates/burn-instrument/src/observer.rs** — Rust source unit Declares trait ComponentObserver, struct Declaration, fn observing, struct ComponentObservation, fn new, struct Observing, fn enter, fn prices.
- **crates/burn-instrument/src/peaks.rs** — Rust source unit What a device can do at best: the ceilings a component's [`Bounds`](crate::Bounds) are divided by. Declares struct Peaks, struct ComputePeak, enum PeakFinding, fn trusted, fn findings, fn new.
- **crates/burn-instrument/src/tests.rs** — Rust source unit What `#[compute]` generates, on components small enough to read in full: the component's name, the execution it declares, the floor it prices, that children nest under whoever called them, and that the body computes what it did before.
- **crates/burn-instrument/tests/fusion_attribution.rs** — test source Where an instrumented run places the kernels burn's fuser builds across component boundaries. These components are made of plain burn operations so the fuser can Representative tests: within_one_component, across_siblings, across_a_parent_and_its_child, across_cousins.
- **crates/burn-instrument/tests/measure.rs** — test source A measurement taken on a cubecl device (`BURN_DEVICE`) carries what a report scores it against beside the run it breaks down. Representative tests: a_measurement_carries_its_peaks_and_clean_wall_beside_the_run.

### crates/burn-instrument-macros

- **crates/burn-instrument-macros/Cargo.toml** — Cargo package manifest for burn-instrument-macros: The attribute a Burn component declares itself with, for burn-instrument
- **crates/burn-instrument-macros/src/compute.rs** — Rust source unit What `#[compute]` generates. The method opens a tag before its body runs, and the tag closes when the method returns, so the author still writes `forward` and every caller still calls `forward`. The body stays where Declares fn expand.
- **crates/burn-instrument-macros/src/lib.rs** — crate entry point and exports The attribute a component declares itself with, re-exported as `burn::instrument::compute`. The declaration has to sit between the method an author writes and the call every caller makes. A trait cannot put it there: a provided method wrapping an inner one renames what the Declares fn compute.

### crates/burn-instrument-report

- **crates/burn-instrument-report/Cargo.toml** — Cargo package manifest for burn-instrument-report: Read a measurement burn-instrument took, and report where its device time went
- **crates/burn-instrument-report/src/comparison.rs** — Rust source unit Two measurements, side by side. Every performance change is a comparison, and a table on its own is not one: a reader holds the previous measurement in a scrollback buffer and subtracts by eye, which is where a Declares struct Comparison, fn new.
- **crates/burn-instrument-report/src/components.rs** — Rust source unit A run's components as a report reads them: each one's time, its share of the run's work and of the host, how much of it fused elsewhere, and what it is held to — the figures the table prints, for a front door that lays them out its own way. Declares struct ComponentReading, struct KernelReading, struct WorkShare, enum Unclaimed, struct UnclaimedReading, fn new, fn walk, fn list.
- **crates/burn-instrument-report/src/lib.rs** — crate entry point and exports Read a measurement [`burn_instrument`] took, and report where its device time went. A [`Measurement`](burn_instrument::Measurement) is data: a component tree, each component's kernels and their device time, and the device's peaks and clean-run wall time Declares mod roofline.
- **crates/burn-instrument-report/src/main.rs** — Rust source unit `burn-instrument-report <measurement.json> [--against <saved.json>]` Print the report of a measurement `burn-instrument` took and saved, and with `--against`, the measurement held against a saved one.
- **crates/burn-instrument-report/src/millis.rs** — Rust source unit A duration as a report prints it. Declares struct Millis.
- **crates/burn-instrument-report/src/reading.rs** — Rust source unit What an instrumented run's times mean: how its kernels were timed, and whether the clean run splits into the device's time and the host's. Declares enum TimeReading, fn new, fn apportioned, fn apportion, fn text, struct TimeReadingText, enum HostSplit, fn host.
- **crates/burn-instrument-report/src/report/base.rs** — Rust source unit The table a measurement prints. One page: the device and what it can do, how it ran, the component tree with each component scored against the wall it is bound by, the ladder, and Declares struct Report, fn new, fn against, fn wall, fn ladder, fn components, fn unclaimed, fn share.
- **crates/burn-instrument-report/src/report/mod.rs** — Rust source unit
- **crates/burn-instrument-report/src/report/table/base.rs** — Rust source unit The table a report prints, section by section.
- **crates/burn-instrument-report/src/report/table/components.rs** — Rust source unit The component tree, each component scored against the wall it is bound by. Declares struct ComponentTable, fn new, fn width.
- **crates/burn-instrument-report/src/report/table/device.rs** — Rust source unit The device a run used, and what it can do. Declares struct DeviceHeader, fn new.
- **crates/burn-instrument-report/src/report/table/members.rs** — Rust source unit What each member of a sharded compute device did, beneath the totals, where the run had several: the components sum every member's kernels, so no line above is one device's time. Idle time is the instrumented run's, whose host pays a round trip per launch, so it runs Declares struct Members, fn new.
- **crates/burn-instrument-report/src/report/table/merges.rs** — Rust source unit Components fed from more than one call site. Declares struct MergeNotes, fn new.
- **crates/burn-instrument-report/src/report/table/method.rs** — Rust source unit How the run was measured. Declares struct Method, fn new.
- **crates/burn-instrument-report/src/report/table/mod.rs** — Rust source unit How a report lays itself out as text: one section per question the page answers, in the order a reader meets them.
- **crates/burn-instrument-report/src/report/table/recoverable.rs** — Rust source unit How much of a run is on the table, lever by lever. Declares struct Recoverable, fn new.
- **crates/burn-instrument-report/src/report/table/roofline_note.rs** — Rust source unit What a component past its measured peak means. Declares struct RooflineNote, fn new.
- **crates/burn-instrument-report/src/report/table/totals.rs** — Rust source unit What the run came to, beneath the component table. Declares struct Totals, fn new.
- **crates/burn-instrument-report/src/report/table/worklist.rs** — Rust source unit Every priced component by what it could still give back. Declares struct Worklist, fn new.
- **crates/burn-instrument-report/src/report/tests.rs** — Rust source unit
- **crates/burn-instrument-report/src/roofline/base.rs** — Rust source unit One component's floor and score, and the ladder of a whole run. Declares enum Bound, struct Score, fn new, fn gain, struct Floor, struct Ladder, fn coherent, fn device.
- **crates/burn-instrument-report/src/roofline/mod.rs** — Rust source unit Scoring a component against what the device can do. A [`Bounds`](burn_instrument::Bounds) says what a component must move and compute at best; the device's [`Peaks`](burn_instrument::Peaks) say how fast either can go. The longer of the two floors is the **floor**, the time the component
- **crates/burn-instrument-report/src/roofline/run.rs** — Rust source unit The roofline applied to a run: what each component is held to, and how those floors add up the tree. Declares struct Roofline, fn new, fn peaks, fn fused_elsewhere, fn floor_of, fn score_of, fn composite, fn deepest_floor.
- **crates/burn-instrument-report/src/served_by.rs** — Rust source unit Which executions served a component, as a report prints them. Declares struct ServedBy, fn is_empty.
- **crates/burn-instrument-report/src/share.rs** — Rust source unit A part of a whole as a report prints it. Declares struct Share, fn fraction, struct Percent.

### crates/burn-ir

- **crates/burn-ir/Cargo.toml** — Cargo package manifest for burn-ir: Intermediate representation for the Burn framework
- **crates/burn-ir/README.md** — Documentation page. Burn Intermediate Representation — > [Burn](https://github.com/tracel-ai/burn)'s description of tensors and tensor operations as data
- **crates/burn-ir/src/backend.rs** — backend contract or execution implementation Declares struct TensorHandle, trait BackendIr, enum HandleKind, fn name.
- **crates/burn-ir/src/builder.rs** — Rust source unit Declares fn create, fn expand, fn reshape, enum IrError.
- **crates/burn-ir/src/graph.rs** — Rust source unit Declares struct GraphIr, struct GraphBoundary, fn new, fn classify, fn len, fn is_empty, struct GraphId, struct CapturedGraphId.
- **crates/burn-ir/src/handle.rs** — Rust source unit Declares struct HandleContainer, fn fork, struct TensorError, fn new, fn from_panic, fn cause, fn propagated, fn root.
- **crates/burn-ir/src/lib.rs** — crate entry point and exports Burn's intermediate representation of tensors and tensor operations. Every backend operation has a serializable description here: [`OperationIr`] and its per-kind enums ([`FloatOperationIr`], [`IntOperationIr`], [`BaseOperationIr`], ...) name
- **crates/burn-ir/src/operation.rs** — Rust source unit Declares trait IrVisitorMut, struct CustomOpIr, fn new, fn with_scalars, fn as_fixed, enum OperationIr, enum FloatOperationIr, enum ModuleOperationIr.
- **crates/burn-ir/src/scalar.rs** — Rust source unit Declares enum ScalarIr, fn new, fn elem.
- **crates/burn-ir/src/tensor.rs** — Rust source unit Declares struct TensorId, enum TensorStatus, struct TensorIr, fn new, fn value, fn uninit.

### crates/burn-linalg

- **crates/burn-linalg/Cargo.toml** — Cargo package manifest for burn-linalg: Linear algebra operations for Burn tensors
- **crates/burn-linalg/README.md** — Documentation page. Burn Linear Algebra — > Linear algebra operations for [Burn](https://github.com/tracel-ai/burn) tensors
- **crates/burn-linalg/src/check.rs** — Rust source unit Declares enum TensorCheck, fn diag, fn lu_generic_param, fn lu_input_tensor, fn qr_input_tensor, fn svd_input_tensor, fn det, struct FailedTensorCheck.
- **crates/burn-linalg/src/cholesky.rs** — Rust source unit Declares trait CholeskyOps.
- **crates/burn-linalg/src/cholesky_cpu.rs** — Rust source unit Direct Flex CPU factorization. The public function handles shapes, dtype promotion, and routing; gradient-enabled tensors use the tensor algorithm.
- **crates/burn-linalg/src/cholesky_gpu.rs** — Rust source unit Fused trailing update and panel Cholesky for CubeCL. Each launch applies the preceding panel's rank-B update, factors the next panel, and leaves the trailing Schur complement in a separate workspace. Declares fn supported.
- **crates/burn-linalg/src/functions/cholesky.rs** — Rust source unit Declares fn cholesky.
- **crates/burn-linalg/src/functions/cosine_similarity.rs** — Rust source unit Declares fn cosine_similarity.
- **crates/burn-linalg/src/functions/det.rs** — Rust source unit Declares fn det.
- **crates/burn-linalg/src/functions/diag.rs** — Rust source unit Declares fn diag.
- **crates/burn-linalg/src/functions/lu.rs** — Rust source unit Declares fn lu, fn compute_lu_decomposition, fn swap_tensor_rows.
- **crates/burn-linalg/src/functions/matvec.rs** — Rust source unit Declares fn matvec.
- **crates/burn-linalg/src/functions/mod.rs** — Rust source unit
- **crates/burn-linalg/src/functions/outer.rs** — Rust source unit Declares fn outer, fn outer_dim.
- **crates/burn-linalg/src/functions/qr.rs** — Rust source unit Declares fn qr.
- **crates/burn-linalg/src/functions/solve.rs** — Rust source unit Declares fn solve.
- **crates/burn-linalg/src/functions/svd.rs** — Rust source unit Declares fn svd.
- **crates/burn-linalg/src/functions/trace.rs** — Rust source unit Declares fn trace.
- **crates/burn-linalg/src/functions/vector_norm.rs** — Rust source unit Declares enum Norm, fn to_exponent, fn vector_norm_dims, fn vector_norm, fn lp_norm_dims, fn lp_norm, fn vector_normalize, fn l0_norm_dims.
- **crates/burn-linalg/src/lib.rs** — crate entry point and exports Linear algebra operations for Burn tensors. No execution backend is enabled by default. Select `flex`, `wgpu`, or another backend feature on this crate. When configuring through `burn`, enable both
- **crates/burn-linalg/src/ops.rs** — Rust source unit Declares trait LinalgOps.
- **crates/burn-linalg/src/solve_cubecl.rs** — Rust source unit Portable LU factorization and triangular solves for CubeCL devices. Only the singularity status leaves the device. A is factored before batch broadcasting, and the original input allocations are never modified. Declares fn solve.
- **crates/burn-linalg/src/solve_cubecl/benchmarks.rs** — Rust source unit Test-only switches for comparing the automatic solver with its fallbacks. Run with `BURN_SOLVE_BENCH_DEVICE=1 cargo test -p burn-linalg --release --no-default-features --features std,cuda --lib compare_solve_paths -- Declares struct Options.
- **crates/burn-linalg/src/solve_host.rs** — Rust source unit LU factorization and triangular solves over owned host buffers. Panels use partial pivoting; matrix multiplication updates the rest of the matrix. Keeping the factorization in one buffer avoids tensor dispatch and Declares fn solve_host_data.
- **crates/burn-linalg/src/solve_ops.rs** — Rust source unit Backend solve dispatch and its analytic backward pass. Declares fn supports_device, trait SolveOps.
- **crates/burn-linalg/src/svd_host.rs** — Rust source unit Host SVD pipeline: Golub-Kahan bidiagonalization + LAPACK-style `dbdsqr` + Givens factor assembly, over plain slices. This is the reference implementation backing the default Declares fn svd_host_data.
- **crates/burn-linalg/tests/backend.rs** — test source
- **crates/burn-linalg/tests/backend/cholesky.rs** — test source Representative tests: test_cholesky_known_lower_and_upper, test_cholesky_singleton, test_cholesky_block_boundaries_and_trailing_updates, test_cholesky_ignores_unselected_triangle_in_transposed_view.
- **crates/burn-linalg/tests/backend/cosine_similarity.rs** — test source Representative tests: test_cosine_similarity_zero_vectors, test_cosine_similarity_zero_vectors_small_epsilon, test_cosine_similarity_epsilon_clamps_each_norm, test_cosine_similarity_basic.
- **crates/burn-linalg/tests/backend/det.rs** — test source Representative tests: test_det_3x3_identity_matrix, test_det_300x300_identity_matrix, test_det_3x3_singular_zero_col, test_det_20x20_singular_zero_col.
- **crates/burn-linalg/tests/backend/diag.rs** — test source Representative tests: test_diag_2d_square, test_diag_2d_tall, test_diag_2d_wide, test_diag_3d_batch_square.
- **crates/burn-linalg/tests/backend/lu.rs** — test source Representative tests: test_lu_1x1, test_lu_2x2, test_lu_3x3, test_lu_identity_matrix.
- **crates/burn-linalg/tests/backend/matvec.rs** — test source Representative tests: test_matvec_basic_float, test_matvec_basic_int, test_matvec_batched, test_matvec_vector_broadcasts_over_batches.
- **crates/burn-linalg/tests/backend/mod.rs** — test source Declares type FloatElem, type IntElem, type TestTensor, type TestTensorInt, mod cholesky, mod cosine_similarity, mod det, mod diag.
- **crates/burn-linalg/tests/backend/outer.rs** — test source Representative tests: test_outer_basic, test_outer_integer_inputs, test_outer_vector_identity_right_mult, test_outer_length_one_vectors.
- **crates/burn-linalg/tests/backend/qr.rs** — test source Representative tests: test_qr_1x1, test_qr_2x2, test_qr_3x3, test_qr_identity_matrix.
- **crates/burn-linalg/tests/backend/solve.rs** — test source Representative tests: solve_vector_with_multiple_pivots, solve_matrix_rhs_preserves_shared_inputs, solve_broadcast_vector, solve_accepts_nonzero_small_pivot.
- **crates/burn-linalg/tests/backend/svd.rs** — test source Representative tests: test_svd_rectangular_reconstruction, test_svd_wide_reconstruction, test_svd_boundary_shapes, test_svd_batched_reconstruction_and_shapes.
- **crates/burn-linalg/tests/backend/trace.rs** — test source Representative tests: test_trace_2d_square, test_trace_2d_rectangular_wide, test_trace_2d_rectangular_tall, test_trace_3d_batch.
- **crates/burn-linalg/tests/backend/vector_norm.rs** — test source Representative tests: test_max_min_abs, test_l0_norm, test_l1_norm, test_lp_norm.

### crates/burn-nn

- **crates/burn-nn/Cargo.toml** — Cargo package manifest for burn-nn: Neural network building blocks for the Burn deep learning framework
- **crates/burn-nn/README.md** — Documentation page. Burn Neural Networks — > Neural network layers, activations and losses for [Burn](https://github.com/tracel-ai/burn)
- **crates/burn-nn/src/activation/activation_wrapper.rs** — Rust source unit Declares enum ActivationConfig, fn init, enum Activation, fn forward.
- **crates/burn-nn/src/activation/celu.rs** — Rust source unit Declares struct Celu, struct CeluConfig, fn init, fn forward.
- **crates/burn-nn/src/activation/elu.rs** — Rust source unit Declares struct Elu, struct EluConfig, fn init, fn forward.
- **crates/burn-nn/src/activation/gelu.rs** — Rust source unit Declares struct Gelu, fn new, fn new_approximate, fn forward.
- **crates/burn-nn/src/activation/glu.rs** — Rust source unit Declares struct GLU, fn new, fn forward.
- **crates/burn-nn/src/activation/hard_shrink.rs** — Rust source unit Declares struct HardShrink, struct HardShrinkConfig, fn init, fn forward.
- **crates/burn-nn/src/activation/hard_sigmoid.rs** — Rust source unit Declares struct HardSigmoid, struct HardSigmoidConfig, fn init, fn forward.
- **crates/burn-nn/src/activation/hard_swish.rs** — Rust source unit Declares struct HardSwish, fn new, fn forward.
- **crates/burn-nn/src/activation/hardtanh.rs** — Rust source unit Declares struct Hardtanh, struct HardtanhConfig, fn init, fn forward.
- **crates/burn-nn/src/activation/leaky_relu.rs** — Rust source unit Declares struct LeakyRelu, struct LeakyReluConfig, fn init, fn forward.
- **crates/burn-nn/src/activation/log_sigmoid.rs** — Rust source unit Declares struct LogSigmoid, fn new, fn forward.
- **crates/burn-nn/src/activation/mish.rs** — Rust source unit Declares struct Mish, fn new, fn forward.
- **crates/burn-nn/src/activation/mod.rs** — Rust source unit # Activation Layers Users who desire a selectable activation function should consider [`Activation`], which provides an abstraction over: Declares mod celu, mod elu, mod gelu, mod glu, mod hard_shrink, mod hard_sigmoid, mod hard_swish, mod hardtanh.
- **crates/burn-nn/src/activation/prelu.rs** — Rust source unit Declares struct PRelu, struct PReluConfig, fn init, fn forward.
- **crates/burn-nn/src/activation/relu.rs** — Rust source unit Declares struct Relu, fn new, fn forward.
- **crates/burn-nn/src/activation/relu6.rs** — Rust source unit Declares struct Relu6, fn new, fn forward.
- **crates/burn-nn/src/activation/rrelu.rs** — Rust source unit Declares struct RRelu, struct RReluConfig, fn init, fn forward.
- **crates/burn-nn/src/activation/selu.rs** — Rust source unit Declares struct Selu, fn new, fn forward.
- **crates/burn-nn/src/activation/shrink.rs** — Rust source unit Declares struct Shrink, struct ShrinkConfig, fn init, fn forward.
- **crates/burn-nn/src/activation/sigmoid.rs** — Rust source unit Declares struct Sigmoid, fn new, fn forward.
- **crates/burn-nn/src/activation/silu.rs** — Rust source unit Declares struct SiLU, fn new, fn forward.
- **crates/burn-nn/src/activation/soft_shrink.rs** — Rust source unit Declares struct SoftShrink, struct SoftShrinkConfig, fn init, fn forward.
- **crates/burn-nn/src/activation/softplus.rs** — Rust source unit Declares struct Softplus, struct SoftplusConfig, fn init, fn forward.
- **crates/burn-nn/src/activation/softsign.rs** — Rust source unit Declares struct Softsign, fn new, fn forward.
- **crates/burn-nn/src/activation/swiglu.rs** — Rust source unit Declares struct SwiGluConfig, struct SwiGlu, fn init, fn forward.
- **crates/burn-nn/src/activation/tanh.rs** — Rust source unit Declares struct Tanh, fn new, fn forward.
- **crates/burn-nn/src/activation/tanhshrink.rs** — Rust source unit Declares struct Tanhshrink, fn new, fn forward.
- **crates/burn-nn/src/activation/threshold.rs** — Rust source unit Declares struct Threshold, struct ThresholdConfig, fn init, fn forward.
- **crates/burn-nn/src/activation/thresholded_relu.rs** — Rust source unit Declares struct ThresholdedRelu, struct ThresholdedReluConfig, fn init, fn forward.
- **crates/burn-nn/src/initializer.rs** — Rust source unit Declares enum Initializer, fn init, fn init_with.
- **crates/burn-nn/src/lib.rs** — crate entry point and exports Neural network building blocks for Burn. Every layer is a [`Module`](burn_core::module::Module) built from a `Config`: `LinearConfig::new(784, 128).init(&device)` returns a [`Linear`]. Applications use these through Declares mod loss, mod modules, mod activation.
- **crates/burn-nn/src/loss/binary_cross_entropy.rs** — Rust source unit Declares struct BinaryCrossEntropyLossConfig, fn init, struct BinaryCrossEntropyLoss, fn forward.
- **crates/burn-nn/src/loss/cosine_embedding.rs** — Rust source unit Declares struct CosineEmbeddingLossConfig, fn init, struct CosineEmbeddingLoss, fn new, fn forward, fn forward_no_reduction.
- **crates/burn-nn/src/loss/cross_entropy.rs** — Rust source unit Declares struct CrossEntropyLossConfig, fn init, struct CrossEntropyLoss, fn new, fn forward.
- **crates/burn-nn/src/loss/ctc.rs** — Rust source unit Declares struct CTCLossConfig, fn init, struct CTCLoss, fn forward, fn forward_with_reduction.
- **crates/burn-nn/src/loss/gaussian_nll.rs** — Rust source unit Declares struct GaussianNLLLossConfig, fn init, struct GaussianNLLLoss, fn forward, fn forward_no_reduction.
- **crates/burn-nn/src/loss/hinge_embedding.rs** — Rust source unit Declares struct HingeEmbeddingLossConfig, fn init, struct HingeEmbeddingLoss, fn forward, fn forward_no_reduction.
- **crates/burn-nn/src/loss/huber.rs** — Rust source unit Declares struct HuberLossConfig, fn init, struct HuberLoss, fn forward, fn forward_no_reduction, fn forward_residuals.
- **crates/burn-nn/src/loss/kldiv.rs** — Rust source unit Declares struct KLDivLossConfig, fn init, struct KLDivLoss, fn forward, fn forward_no_reduction.
- **crates/burn-nn/src/loss/lp_loss.rs** — Rust source unit Declares struct LpLossConfig, fn init, fn l1, fn l2, struct LpLoss, fn forward, fn forward_no_reduction, fn forward_reduce_dims.
- **crates/burn-nn/src/loss/margin_ranking.rs** — Rust source unit Declares struct MarginRankingLossConfig, fn init, struct MarginRankingLoss, fn forward, fn forward_no_reduction.
- **crates/burn-nn/src/loss/mod.rs** — Rust source unit
- **crates/burn-nn/src/loss/mse.rs** — Rust source unit Declares struct MseLoss, fn new, fn forward, fn forward_no_reduction.
- **crates/burn-nn/src/loss/multi_margin.rs** — Rust source unit Declares struct MultiMarginLossConfig, fn init, struct MultiMarginLoss, fn forward, fn forward_no_reduction.
- **crates/burn-nn/src/loss/poisson.rs** — Rust source unit Declares struct PoissonNllLossConfig, fn init, struct PoissonNllLoss, fn forward, fn forward_no_reduction.
- **crates/burn-nn/src/loss/reduction.rs** — Rust source unit Declares enum Reduction.
- **crates/burn-nn/src/loss/rnnt.rs** — Rust source unit Declares struct RNNTLossConfig, fn init, struct RNNTLoss, fn forward, fn forward_with_reduction.
- **crates/burn-nn/src/loss/smooth_l1.rs** — Rust source unit Declares struct SmoothL1LossConfig, fn init, struct SmoothL1Loss, fn forward, fn forward_with_reduction, fn forward_reduce_dims.
- **crates/burn-nn/src/loss/soft_margin.rs** — Rust source unit Declares struct SoftMarginLoss, fn new, fn forward, fn forward_no_reduction.
- **crates/burn-nn/src/loss/triplet_margin.rs** — Rust source unit Declares struct TripletMarginLossConfig, fn init, struct TripletMarginLoss, fn forward, fn forward_no_reduction.
- **crates/burn-nn/src/modules/attention/cross_attention.rs** — model/module implementation Cross-Attention Module for Burn Features: - Asymmetric Input Shapes (Query vs Context) Declares struct CrossAttentionConfig, struct CrossAttention, struct CrossAttentionCache, fn new, fn init, fn forward, fn forward_cache.
- **crates/burn-nn/src/modules/attention/mask.rs** — model/module implementation Declares fn generate_autoregressive_mask, struct GeneratePaddingMask, enum SeqLengthOption, fn generate_padding_mask.
- **crates/burn-nn/src/modules/attention/mha.rs** — model/module implementation Declares struct MultiHeadAttentionConfig, struct MultiHeadAttention, struct MhaInput, fn init, fn self_attn, fn new, fn mask_pad, fn mask_attn.
- **crates/burn-nn/src/modules/attention/mha_cache_tests.rs** — test source Representative tests: cached_cross_attention_context_uses_fixed_memory_and_broadcast_mask, cached_attention_methods_can_alternate, cached_context_rejects_mask_with_wrong_query_length, cached_context_rejects_skipped_tokens.
- **crates/burn-nn/src/modules/attention/mod.rs** — model/module implementation
- **crates/burn-nn/src/modules/bounds.rs** — model/module implementation The floors several modules share the shape of, priced as their [`Bounds`](burn::instrument::Bounds) document: what each must move and compute to run alone. Declares fn spatial, fn optional_parameter, fn parameters, fn masks, struct Windows, fn convolution, fn max_pool, fn avg_pool.
- **crates/burn-nn/src/modules/cache/autoregressive.rs** — model/module implementation Declares fn forward_autoregressive, fn forward_full.
- **crates/burn-nn/src/modules/cache/base.rs** — model/module implementation Declares enum CacheState, struct TensorCache, fn empty.
- **crates/burn-nn/src/modules/cache/mod.rs** — model/module implementation
- **crates/burn-nn/src/modules/conv/checks.rs** — model/module implementation Declares fn checks_channels_div_groups, fn check_same_padding_support.
- **crates/burn-nn/src/modules/conv/conv1d.rs** — model/module implementation Declares struct Conv1dConfig, struct Conv1d, fn init, fn forward.
- **crates/burn-nn/src/modules/conv/conv2d.rs** — model/module implementation Declares struct Conv2dConfig, struct Conv2d, fn init, fn forward.
- **crates/burn-nn/src/modules/conv/conv3d.rs** — model/module implementation Declares struct Conv3dConfig, struct Conv3d, fn init, fn forward.
- **crates/burn-nn/src/modules/conv/conv_transpose1d.rs** — model/module implementation Declares struct ConvTranspose1dConfig, struct ConvTranspose1d, fn init, fn forward.
- **crates/burn-nn/src/modules/conv/conv_transpose2d.rs** — model/module implementation Declares struct ConvTranspose2dConfig, struct ConvTranspose2d, fn init, fn forward.
- **crates/burn-nn/src/modules/conv/conv_transpose3d.rs** — model/module implementation Declares struct ConvTranspose3dConfig, struct ConvTranspose3d, fn init, fn forward.
- **crates/burn-nn/src/modules/conv/deform_conv2d.rs** — model/module implementation Declares struct DeformConv2dConfig, struct DeformConv2d, fn init, fn forward.
- **crates/burn-nn/src/modules/conv/mod.rs** — model/module implementation Declares mod checks.
- **crates/burn-nn/src/modules/cosine_similarity.rs** — model/module implementation Declares struct CosineSimilarityConfig, fn init, struct CosineSimilarity, fn forward.
- **crates/burn-nn/src/modules/dropout.rs** — model/module implementation Declares struct DropoutConfig, struct Dropout, fn init, fn forward.
- **crates/burn-nn/src/modules/embedding.rs** — model/module implementation Declares struct EmbeddingConfig, struct Embedding, fn init, fn forward.
- **crates/burn-nn/src/modules/fold.rs** — model/module implementation Declares struct Fold4dConfig, struct Fold4d, fn init, fn forward.
- **crates/burn-nn/src/modules/identity.rs** — model/module implementation Declares struct Identity, fn new, fn forward.
- **crates/burn-nn/src/modules/interpolate/interpolate1d.rs** — model/module implementation Declares struct Interpolate1dConfig, struct Interpolate1d, fn init, fn forward.
- **crates/burn-nn/src/modules/interpolate/interpolate2d.rs** — model/module implementation Declares struct Interpolate2dConfig, struct Interpolate2d, fn init, fn forward.
- **crates/burn-nn/src/modules/interpolate/mod.rs** — model/module implementation Declares enum InterpolateMode.
- **crates/burn-nn/src/modules/linear.rs** — model/module implementation Declares struct LinearConfig, enum LinearLayout, struct Linear, fn init, fn bounds, fn forward.
- **crates/burn-nn/src/modules/mod.rs** — model/module implementation Declares mod attention, mod bounds, mod role, mod cache, mod conv, mod pool, mod transformer, mod interpolate.
- **crates/burn-nn/src/modules/noise.rs** — model/module implementation Declares struct GaussianNoiseConfig, struct GaussianNoise, fn init, fn forward.
- **crates/burn-nn/src/modules/norm/batch.rs** — model/module implementation Declares struct BatchNormConfig, struct BatchNorm, fn init, fn forward.
- **crates/burn-nn/src/modules/norm/group.rs** — model/module implementation Declares struct GroupNormConfig, struct GroupNorm, fn init, fn forward, fn group_norm.
- **crates/burn-nn/src/modules/norm/instance.rs** — model/module implementation Declares struct InstanceNormConfig, struct InstanceNorm, fn init, fn forward.
- **crates/burn-nn/src/modules/norm/layer.rs** — model/module implementation Declares struct LayerNormConfig, struct LayerNorm, fn init, fn forward.
- **crates/burn-nn/src/modules/norm/local_response.rs** — model/module implementation Declares struct LocalResponseNormConfig, fn init, struct LocalResponseNorm, fn forward.
- **crates/burn-nn/src/modules/norm/mod.rs** — model/module implementation # Normalization Layers Users who wish to provide an abstraction over swappable normalization layers can use the [`Normalization`] wrapper, with support for: Declares fn accumulation_dtype, mod batch, mod group, mod instance, mod layer, mod local_response, mod rms.
- **crates/burn-nn/src/modules/norm/normalization_wrapper.rs** — model/module implementation Declares enum NormalizationConfig, fn init, fn with_num_features, fn num_features, enum Normalization, fn forward.
- **crates/burn-nn/src/modules/norm/rms.rs** — model/module implementation Declares struct RmsNormConfig, fn init, struct RmsNorm, fn forward.
- **crates/burn-nn/src/modules/pairwise_distance.rs** — model/module implementation Declares struct PairwiseDistanceConfig, fn init, struct PairwiseDistance, fn forward.
- **crates/burn-nn/src/modules/pixel_shuffle.rs** — model/module implementation Declares struct PixelShuffleConfig, fn init, struct PixelShuffle, fn forward, struct PixelUnshuffleConfig, struct PixelUnshuffle.
- **crates/burn-nn/src/modules/pool/adaptive_avg_pool1d.rs** — model/module implementation Declares struct AdaptiveAvgPool1dConfig, struct AdaptiveAvgPool1d, fn init, fn forward.
- **crates/burn-nn/src/modules/pool/adaptive_avg_pool2d.rs** — model/module implementation Declares struct AdaptiveAvgPool2dConfig, struct AdaptiveAvgPool2d, fn init, fn forward.
- **crates/burn-nn/src/modules/pool/adaptive_avg_pool3d.rs** — model/module implementation Declares struct AdaptiveAvgPool3dConfig, struct AdaptiveAvgPool3d, fn init, fn forward.
- **crates/burn-nn/src/modules/pool/avg_pool1d.rs** — model/module implementation Declares struct AvgPool1dConfig, struct AvgPool1d, fn init, fn forward.
- **crates/burn-nn/src/modules/pool/avg_pool2d.rs** — model/module implementation Declares struct AvgPool2dConfig, struct AvgPool2d, fn init, fn forward.
- **crates/burn-nn/src/modules/pool/avg_pool3d.rs** — model/module implementation Declares struct AvgPool3dConfig, struct AvgPool3d, fn init, fn forward.
- **crates/burn-nn/src/modules/pool/lp_pool1d.rs** — model/module implementation Declares struct LpPool1dConfig, struct LpPool1d, fn init, fn forward.
- **crates/burn-nn/src/modules/pool/lp_pool2d.rs** — model/module implementation Declares struct LpPool2dConfig, struct LpPool2d, fn init, fn forward.
- **crates/burn-nn/src/modules/pool/max_pool1d.rs** — model/module implementation Declares struct MaxPool1dConfig, struct MaxPool1d, fn init, fn forward.
- **crates/burn-nn/src/modules/pool/max_pool2d.rs** — model/module implementation Declares struct MaxPool2dConfig, struct MaxPool2d, fn init, fn forward.
- **crates/burn-nn/src/modules/pool/max_pool3d.rs** — model/module implementation Declares struct MaxPool3dConfig, struct MaxPool3d, fn init, fn forward.
- **crates/burn-nn/src/modules/pool/mod.rs** — model/module implementation Declares fn output_size.
- **crates/burn-nn/src/modules/pos_encoding.rs** — model/module implementation Declares struct PositionalEncodingConfig, struct PositionalEncoding, fn init, fn forward, fn generate_sinusoids.
- **crates/burn-nn/src/modules/rnn/basic.rs** — model/module implementation Declares struct RnnState, fn new, struct RnnConfig, struct Rnn, fn init, fn forward, struct BiRnnConfig, struct BiRnn.
- **crates/burn-nn/src/modules/rnn/gate_controller.rs** — model/module implementation Declares struct GateController, fn new, fn gate_product, fn transformed, fn create_with_weights.
- **crates/burn-nn/src/modules/rnn/gru.rs** — model/module implementation Declares struct GruConfig, struct Gru, fn init, fn forward, fn forward_iter, struct BiGruConfig, struct BiGru.
- **crates/burn-nn/src/modules/rnn/lstm/bilstm_module.rs** — model/module implementation Declares struct BiLstmConfig, struct BiLstm, fn init, fn forward.
- **crates/burn-nn/src/modules/rnn/lstm/checkpoint_tests.rs** — test source Representative tests: both_modes_round_trip_with_only_their_active_gate_tensors, legacy_uncoupled_checkpoint_loads_without_migration, legacy_coupled_checkpoint_requires_allow_unused_and_preserves_outputs, coupled_checkpoint_cannot_silently_initialize_an_uncoupled_forget_gate.
- **crates/burn-nn/src/modules/rnn/lstm/lstm_module.rs** — model/module implementation Declares struct LstmConfig, struct Lstm, fn init, fn forward, fn forward_iter, type FT.
- **crates/burn-nn/src/modules/rnn/lstm/lstm_state.rs** — model/module implementation Declares struct LstmState, fn new, fn initial, fn shape, fn device, fn unpack, fn map_state, fn slice.
- **crates/burn-nn/src/modules/rnn/lstm/mod.rs** — model/module implementation LSTM module. This module implements LSTM cells and variants. # References
- **crates/burn-nn/src/modules/rnn/mod.rs** — model/module implementation Declares mod basic, mod gru, mod lstm.
- **crates/burn-nn/src/modules/role.rs** — model/module implementation The role a parent gives a child its type does not name. Declares struct Role, const QUERY, const KEY, const VALUE, const OUTPUT, const INNER, const OUTER, const SELF_ATTENTION.
- **crates/burn-nn/src/modules/rope_encoding.rs** — model/module implementation Declares struct RotaryEncodingConfig, fn init, fn init_with_frequency_scaling, struct RotaryEncoding, fn forward, fn apply, fn shift, fn reset.
- **crates/burn-nn/src/modules/transformer/decoder.rs** — model/module implementation Declares struct TransformerDecoderConfig, struct TransformerDecoder, fn init, struct TransformerDecoderInput, fn new, fn memory_mask_pad, fn memory_mask_attn, fn target_mask_pad.
- **crates/burn-nn/src/modules/transformer/encoder.rs** — model/module implementation Declares struct TransformerEncoderConfig, struct TransformerEncoder, struct TransformerEncoderInput, fn new, fn mask_pad, fn mask_attn, fn init, fn forward.
- **crates/burn-nn/src/modules/transformer/mod.rs** — model/module implementation
- **crates/burn-nn/src/modules/transformer/pwff.rs** — model/module implementation Declares struct PositionWiseFeedForwardConfig, struct PositionWiseFeedForward, fn init, fn bounds, fn forward.
- **crates/burn-nn/src/modules/unfold.rs** — model/module implementation Declares struct Unfold4dConfig, struct Unfold4d, fn init, fn forward.
- **crates/burn-nn/src/padding.rs** — Rust source unit Declares enum PaddingConfig1d, fn calculate_padding_1d_pair, enum PaddingConfig2d, fn calculate_padding_2d_pairs, fn calculate_padding_2d, enum PaddingConfig3d, fn calculate_padding_3d_pairs.
- **crates/burn-nn/src/recording.rs** — Rust source unit The test double for the [`ComponentObserver`] seam: what one run of a module declared, read as the component tree and the floors in it. Declares struct Recorded, fn lines, fn parts, fn declared, fn recorded.
- **crates/burn-nn/tests/quantize.rs** — test source Representative tests: should_quantize_transformer, should_quantize_linear_128_256, should_quantize_linear, should_quantize_linear_weights.

### crates/burn-no-std-tests

- **crates/burn-no-std-tests/Cargo.toml** — Cargo package manifest for burn-no-std-tests: defines crate metadata, features and dependencies
- **crates/burn-no-std-tests/README.md** — Documentation page. install the new targets if not installed previously — The `burn-no-std-tests` contains integration tests aimed to check `no_std` compatibility of `burn`, `burn-core`, `burn-tensor` and `burn-flex` packages.
- **crates/burn-no-std-tests/src/burnpack.rs** — Rust source unit Declares struct TestModel, fn new, fn forward, fn test_burnpack_basic, fn test_burnpack_filtering, fn test_burnpack_metadata, fn test_burnpack_match_all, fn run_all_tests.
- **crates/burn-no-std-tests/src/conv.rs** — Rust source unit Declares struct ConvBlock, struct ConvBlockConfig, fn new, fn forward.
- **crates/burn-no-std-tests/src/lib.rs** — crate entry point and exports Declares mod burnpack, mod conv, mod mlp, mod model, mod safetensors.
- **crates/burn-no-std-tests/src/mlp.rs** — Rust source unit Declares struct MlpConfig, struct Mlp, fn new, fn forward.
- **crates/burn-no-std-tests/src/model.rs** — Rust source unit Declares struct MnistConfig, struct Model, fn new, fn forward.
- **crates/burn-no-std-tests/src/safetensors.rs** — Rust source unit Declares struct TestModel, fn new, fn forward, fn test_safetensors_basic, fn test_safetensors_filtering, fn test_safetensors_metadata, fn run_all_tests.
- **crates/burn-no-std-tests/tests/burnpack_tests.rs** — test source Representative tests: test_burnpack_no_std.
- **crates/burn-no-std-tests/tests/safetensors_tests.rs** — test source Representative tests: test_safetensors_no_std.
- **crates/burn-no-std-tests/tests/test_integration.rs** — test source Representative tests: test_mnist_model_with_random_input.

### crates/burn-optim

- **crates/burn-optim/Cargo.toml** — Cargo package manifest for burn-optim: Optimizer building blocks for the Burn deep learning framework
- **crates/burn-optim/README.md** — Documentation page. Burn Optimizers — > Optimizers and learning rate schedulers for [Burn](https://github.com/tracel-ai/burn)
- **crates/burn-optim/src/grad_clipping/base.rs** — Rust source unit Declares enum GradientClippingConfig, fn init, enum GradientClipping, fn clip_gradient.
- **crates/burn-optim/src/grad_clipping/mod.rs** — Rust source unit
- **crates/burn-optim/src/lib.rs** — crate entry point and exports Optimizers and learning rate schedulers for Burn. Applications use these through `burn::optim`, `burn::lr_scheduler` and `burn::grad_clipping`. An optimizer is built from its config and applied to a module with gradients from a backward pass: Declares mod grad_clipping, mod lr_scheduler, mod parallel, type LearningRate.
- **crates/burn-optim/src/lr_scheduler/base.rs** — Rust source unit Declares trait LrScheduler, trait LrSchedulerClone, struct DynLrScheduler, fn step, fn to_record, fn load_record, struct LrSchedulerRecord, fn new.
- **crates/burn-optim/src/lr_scheduler/composed.rs** — Rust source unit Declares struct ComposedLrSchedulerConfig, struct ComposedLrScheduler, enum SchedulerReduction, fn build, fn init, fn constant, fn linear, fn cosine.
- **crates/burn-optim/src/lr_scheduler/constant.rs** — Rust source unit Declares struct ConstantLr.
- **crates/burn-optim/src/lr_scheduler/cosine.rs** — Rust source unit Declares struct CosineAnnealingLrSchedulerConfig, fn build, fn init, struct CosineAnnealingLrScheduler, struct CosineAnnealingLrSchedulerState.
- **crates/burn-optim/src/lr_scheduler/exponential.rs** — Rust source unit Declares struct ExponentialLrSchedulerConfig, fn build, fn init, struct ExponentialLrScheduler, struct ExponentialLrSchedulerState.
- **crates/burn-optim/src/lr_scheduler/linear.rs** — Rust source unit Declares struct LinearLrSchedulerConfig, fn build, fn init, struct LinearLrScheduler, struct LinearLrSchedulerState.
- **crates/burn-optim/src/lr_scheduler/mod.rs** — Rust source unit Declares mod constant, mod composed, mod linear, mod module_lr_scheduler, mod noam, mod exponential, mod cosine, mod step.
- **crates/burn-optim/src/lr_scheduler/module_lr_scheduler.rs** — Rust source unit Declares struct ModuleLearningRate, fn group_rates, fn lr_from_param, fn base, struct ModuleLrSchedulerConfig, struct ModuleLrScheduler, fn init, fn with_group.
- **crates/burn-optim/src/lr_scheduler/noam.rs** — Rust source unit Declares struct NoamLrSchedulerConfig, struct NoamLrScheduler, fn build, fn init, struct NoamLrSchedulerState.
- **crates/burn-optim/src/lr_scheduler/sequential.rs** — Rust source unit Declares struct SequentialLrSchedulerConfig, fn build, fn init, struct SequentialLrScheduler.
- **crates/burn-optim/src/lr_scheduler/step.rs** — Rust source unit Declares struct StepLrSchedulerConfig, fn build, fn init, struct StepLrScheduler, struct StepLrSchedulerState.
- **crates/burn-optim/src/optim/adafactor.rs** — Rust source unit Declares struct AdafactorConfig, struct Adafactor, struct AdafactorState, fn build, fn init.
- **crates/burn-optim/src/optim/adafactor/tests.rs** — Rust source unit
- **crates/burn-optim/src/optim/adagrad.rs** — Rust source unit Declares struct AdaGradConfig, struct AdaGrad, struct AdaGradState, fn build, fn init, struct LrDecayState, fn transform, fn to_device.
- **crates/burn-optim/src/optim/adam.rs** — Rust source unit Declares struct AdamConfig, struct Adam, struct AdamState, fn build, fn init, struct AdaptiveMomentumState, fn transform, fn to_device.
- **crates/burn-optim/src/optim/adamw.rs** — Rust source unit Declares struct AdamWConfig, struct AdamW, struct AdamWState, fn build, fn init, fn transform.
- **crates/burn-optim/src/optim/adan.rs** — Rust source unit Declares struct AdanConfig, struct Adan, struct AdanState, fn build, fn init, struct AdaptiveNesterovMomentumState, fn transform.
- **crates/burn-optim/src/optim/base.rs** — Rust source unit Declares struct MultiGradientsParams, fn remove.
- **crates/burn-optim/src/optim/decay.rs** — Rust source unit Declares struct WeightDecayConfig, struct WeightDecayState, struct WeightDecay, fn new, fn transform, fn to_device.
- **crates/burn-optim/src/optim/grad_accum.rs** — Rust source unit Declares struct GradientsAccumulator, fn new, fn accumulate, fn grads.
- **crates/burn-optim/src/optim/grads.rs** — Rust source unit Declares struct GradientsParams, fn new, fn from_grads, fn from_module, fn from_params, fn get, fn remove, fn register.
- **crates/burn-optim/src/optim/lamb.rs** — Rust source unit Declares struct LambConfig, struct Lamb, struct LambState, fn build, fn init.
- **crates/burn-optim/src/optim/lbfgs.rs** — Rust source unit Declares enum LineSearchFn, struct LBFGSConfig, fn init, struct LBFGSState, fn to_device, struct LBFGS, fn to_record, fn load_record.
- **crates/burn-optim/src/optim/lion.rs** — Rust source unit Declares struct LionConfig, struct Lion, struct LionState, fn build, fn init.
- **crates/burn-optim/src/optim/mod.rs** — Rust source unit Declares mod decay, mod momentum, fn assert_optimizer_resume.
- **crates/burn-optim/src/optim/module/base.rs** — Rust source unit Declares trait Optimizer, struct DynState, fn create, fn downcast, fn downcast_ref, fn rank, trait DynOptimizer.
- **crates/burn-optim/src/optim/module/mod.rs** — Rust source unit Declares mod module_optimizer, mod record.
- **crates/burn-optim/src/optim/module/module_optimizer.rs** — Rust source unit Declares fn set_gradient_clipping, struct ModuleOptimizer, fn has_gradient_clipping, fn grad_clipping, fn with_grad_clipping, fn with_group, fn step, fn step_multi.
- **crates/burn-optim/src/optim/module/parameter_context.rs** — Rust source unit Declares struct ParameterContext, fn capture, fn restore.
- **crates/burn-optim/src/optim/module/record/mod.rs** — Rust source unit Declares struct RecordTensor, struct OptimizerRecord, fn len, fn is_empty, fn into_bytes, fn from_bytes, fn save, fn load.
- **crates/burn-optim/src/optim/momentum.rs** — Rust source unit Declares struct MomentumConfig, struct MomentumState, struct Momentum, fn new, fn transform, fn to_device.
- **crates/burn-optim/src/optim/muon.rs** — Rust source unit Declares enum AdjustLrFn, struct MuonConfig, fn build, fn init, struct Muon, struct MuonState.
- **crates/burn-optim/src/optim/rmsprop.rs** — Rust source unit Declares struct RmsPropConfig, fn build, fn init, struct RmsProp, struct RmsPropState, struct SquareAvgState, fn to_device, struct CenteredState.
- **crates/burn-optim/src/optim/sgd.rs** — Rust source unit Declares struct SgdConfig, struct Sgd, struct SgdState, fn build, fn init.
- **crates/burn-optim/src/optim/state.rs** — Rust source unit Decomposition of a state struct into named tensors and scalars for the burnpack format. Used for both optimizer state — keyed per-[`ParamId`](burn_core::module::ParamId) rather than per module path — and learning-rate scheduler state. Each state is usually a small struct Declares fn join_path, fn join_index, struct StateSink, fn push_tensor, fn push_scalar, struct StateSource, fn new, fn insert_tensor.
- **crates/burn-optim/src/optim/visitor.rs** — Rust source unit Declares struct GradientsParamsConverter, struct GradientsParamsChangeDevice.
- **crates/burn-optim/src/parallel/mod.rs** — Rust source unit Training a model split by layers across devices: see [`TrainingPipeline`].
- **crates/burn-optim/src/parallel/training.rs** — Rust source unit Declares struct TrainingPipeline, fn new, fn step, fn forward, fn into_model.
- **crates/burn-optim/tests/lstm.rs** — test source Representative tests: uncoupled_lstm_trains_forget_gate, coupled_lstm_trains_without_forget_gate_parameters.
- **crates/burn-optim/tests/pwff_activation.rs** — test source Representative tests: pwff_prelu_parameter_receives_gradient_and_optimizer_update, pwff_swiglu_projections_receive_gradients_and_optimizer_updates.

### crates/burn-pack

- **crates/burn-pack/Cargo.toml** — Cargo package manifest for burn-pack: The burnpack binary serialization format for Burn
- **crates/burn-pack/README.md** — Documentation page. Burn Pack — > The **burnpack** binary serialization format for the Burn deep learning framework
- **crates/burn-pack/src/atomic.rs** — Rust source unit Writing a file without ever leaving a partial one at its destination. [`Writer::write_to_file`](crate::Writer::write_to_file) is built on this, and it is public because burn-pack is not the only crate that writes a model file whose bytes Declares struct AtomicFile, fn create, fn path, fn commit, fn commit_new, fn rename_onto, fn link_onto.
- **crates/burn-pack/src/base.rs** — Rust source unit Core types and constants for the Burnpack file format. See the [crate root](crate) for the complete file format specification. Declares const MAGIC_NUMBER, const FORMAT_VERSION, const MAGIC_SIZE, const VERSION_SIZE, const METADATA_SIZE_FIELD_SIZE, const HEADER_SIZE, const TENSOR_ALIGNMENT, fn aligned_data_section_start.
- **crates/burn-pack/src/lib.rs** — crate entry point and exports # Burn Pack The **burnpack** binary serialization format for the Burn deep learning framework. `burn-pack` is intentionally minimal and tensor-library-agnostic: it depends only on Declares const EXTENSION.
- **crates/burn-pack/src/reader.rs** — Rust source unit Declares struct ReaderLimits, fn with_max_file_size, fn with_max_tensor_size, fn max_file_size, fn max_tensor_size, struct Reader, fn from_bytes, fn from_file.
- **crates/burn-pack/src/tensor.rs** — Rust source unit Tensor-library-agnostic tensor entry for the burnpack format. [`Tensor`] carries only the format-level information (name, dtype, shape, optional param id) plus the raw little-endian [`Bytes`]. Keeping the bytes as [`Bytes`] (rather than a Declares struct Tensor, fn new, fn deferred, fn byte_len, fn to_bytes, fn into_bytes, fn into_parts.
- **crates/burn-pack/src/writer.rs** — Rust source unit Declares struct Writer, fn new, fn with_metadata, fn with_scalar, fn auto_extension, fn overwrite, fn size, fn write_into.
- **crates/burn-pack/tests/alignment.rs** — test source Alignment guarantees and buffer-sizing (`size`/`write_into`). Representative tests: data_section_start_is_aligned, size_matches_to_bytes_length, write_into_matches_to_bytes_and_round_trips, write_into_rejects_too_small_buffer.
- **crates/burn-pack/tests/common/mod.rs** — test source Shared helpers for the burn-pack format integration tests. Included by multiple test binaries; not every helper is used by every one. Declares fn f32_tensor, fn raw_tensor, fn read_f32.
- **crates/burn-pack/tests/errors.rs** — test source Malformed / malicious input handling. Representative tests: rejects_too_short_input, rejects_bad_magic, rejects_future_version, rejects_oversized_metadata_claim.
- **crates/burn-pack/tests/header.rs** — test source Header encoding / decoding and format constants. Representative tests: header_constants, header_round_trip, header_rejects_bad_magic, header_rejects_short_input.
- **crates/burn-pack/tests/lazy_writer.rs** — test source Writing a container from tensors that produce their bytes on demand. Representative tests: planning_the_layout_materializes_nothing, each_tensor_materializes_once_in_write_order, deferred_and_resident_tensors_produce_identical_containers, declared_length_that_contradicts_the_shape_is_rejected_before_writing.
- **crates/burn-pack/tests/round_trip.rs** — test source Write → read round-trip coverage for the burnpack format. Representative tests: single_tensor_round_trip, multiple_tensors_returned_sorted_by_name, tensors_with_varied_sizes_map_to_correct_names, user_metadata_round_trip.

### crates/burn-remote

- **crates/burn-remote/Cargo.toml** — Cargo package manifest for burn-remote: Backend router decorator over the network.
- **crates/burn-remote/README.md** — Documentation page. Burn Remote — [![Current Crates.io Version](https://img.shields.io/crates/v/burn-remote.svg)](https://crates.io/crates/burn-remote)
- **crates/burn-remote/src/client/base.rs** — Rust source unit Declares struct RemoteClient, fn init, fn connect, fn connect_async.
- **crates/burn-remote/src/client/channel.rs** — Rust source unit Declares struct RemoteChannel.
- **crates/burn-remote/src/client/custom_op.rs** — Rust source unit Client-side helper for registering [custom operations](CustomOpIr) on the remote backend. A backend extension ships its op to the server as `OperationIr::Custom`, where a registered [`CustomOpRegistry`](burn_router::CustomOpRegistry) handler executes it. How the op is registered Declares struct CustomOpClient, fn new, fn create_empty_handle, fn register.
- **crates/burn-remote/src/client/error.rs** — Rust source unit Declares enum ConnectError, enum DeviceQueryError.
- **crates/burn-remote/src/client/host.rs** — Rust source unit What a client connects to, and the connect itself. Declares struct HostSpec, fn websocket, fn iroh, fn with_credential, fn connect, fn connect_async, fn devices, fn devices_async.
- **crates/burn-remote/src/client/mod.rs** — Rust source unit Declares mod runtime, mod service.
- **crates/burn-remote/src/client/runner.rs** — Rust source unit Declares struct RemoteDevice, fn register, fn websocket, fn iroh, fn peer_id, fn peer_addr, fn device_index, fn query.
- **crates/burn-remote/src/client/runtime.rs** — Rust source unit The client session runtime. Declares enum Executor, struct SpawnHandle, fn session, fn block_on, fn spawn, fn join.
- **crates/burn-remote/src/client/service.rs** — Rust source unit Declares struct RemoteService, struct WasmConnectPlan, struct WasmConnected, fn wasm_connect, fn register_op, fn register_and_execute_graph, fn execute_graph, fn register_tensor.
- **crates/burn-remote/src/client/service/batch.rs** — Rust source unit Outgoing task buffering. Declares struct OutgoingBatch, fn new, fn push, fn is_empty, fn take.
- **crates/burn-remote/src/client/service/conn.rs** — Rust source unit The client's transport connection layer. All `cfg(feature = ...)` transport selection on the client lives here: how to reach a peer ([`RemoteEndpoint`]), the two halves of an opened session Declares struct SessionStreams, enum RemoteEndpoint, fn peer_addr, fn peer_id, fn credential, fn key, fn open_channels, enum EndpointKey.
- **crates/burn-remote/src/client/service/pending.rs** — Rust source unit Request/response correlation. Declares struct PendingResponses, fn new, fn next_id, fn register, fn responder, struct Responder, fn complete, fn end_session.
- **crates/burn-remote/src/client/service/registry.rs** — Rust source unit Process-global registry connecting Burn's compact `DeviceId` to rich remote endpoints. Declares fn new_tensor_id, struct SessionEnd, fn end, fn has_ended, fn error, fn unanswered, fn register_endpoint, struct RegisteredDevice.
- **crates/burn-remote/src/client/service/writer.rs** — Rust source unit Outgoing-message writer task. Declares struct SubmitWriter, fn spawn, fn send, fn shutdown.
- **crates/burn-remote/src/credential.rs** — Rust source unit Declares struct Credential, fn as_bytes, fn is_empty.
- **crates/burn-remote/src/lib.rs** — crate entry point and exports Remote tensor execution for Burn: a client sends tensor operations to a server that runs them on its devices. Users reach it through `burn::remote` (clients) and `burn::server` (servers). Iroh is the Declares mod server, mod shared, mod telemetry, mod time, mod metrics, type RemoteBackend, fn serve, fn test_custom_op_over_websocket.
- **crates/burn-remote/src/metrics.rs** — Rust source unit Logs op-graph caching (fusion) savings as `[remote ...]` lines, gated behind the runtime log level (`[remote]` in `burn.toml`, or `BURN_REMOTE_LOG`). A best-effort [`TelemetryProbe`] subscriber; client and server each run their own, distinguished by a [`MetricSide`] label. Declares enum MetricSide, struct TelemetryLogger, fn new, fn enabled, fn run, fn logger_task.
- **crates/burn-remote/src/runtime.rs** — Rust source unit Burn's own Tokio runtime, shared by native clients and servers. Declares fn blocking_runtime, struct Interrupted, fn wait, fn run.
- **crates/burn-remote/src/server/authorize.rs** — Rust source unit Who a server serves. Declares enum ClientId, struct AuthorizationRequest, trait PeerAuthorizer, struct AllowAll, struct TokenAuthorizer, fn new, struct EmptyToken.
- **crates/burn-remote/src/server/backend.rs** — backend contract or execution implementation Declares struct BackendServer, fn new, fn with_settings, fn with_authorizer, fn with_telemetry, fn with_custom_op, fn with_custom_ops, fn with_device_query.
- **crates/burn-remote/src/server/capture.rs** — Rust source unit Declares struct DeviceCaptureLock, struct SessionCaptures, fn new, fn prepare, fn start, fn stop, fn replay, fn release.
- **crates/burn-remote/src/server/device_query.rs** — Rust source unit Declares struct DeviceQueries, fn register, fn answer.
- **crates/burn-remote/src/server/error.rs** — Rust source unit Declares enum ServeError, fn bind, fn transport.
- **crates/burn-remote/src/server/execution.rs** — Rust source unit Declares struct SessionExecutionModes, fn open, fn statistics, fn close, fn close_all.
- **crates/burn-remote/src/server/local_comm.rs** — Rust source unit In-process communication between two sessions hosted by the same server. Whenever sessions on the **same** server (same address, different device index) need to hand device-resident data to each other, there is no reason to round-trip through the host: Declares type Exposed, struct LocalCommService, fn new, fn expose, fn take, fn all_reduce, fn fail, fn abandon_session.
- **crates/burn-remote/src/server/logging.rs** — Rust source unit Declares struct ServerLogging, fn install.
- **crates/burn-remote/src/server/mod.rs** — Rust source unit Declares mod local_comm, mod pump, mod service, mod session, mod spawn, mod transfer, mod worker.
- **crates/burn-remote/src/server/pump.rs** — Rust source unit The transport-agnostic session pump. One session is one duplex link. [`drive_session`] reads the init handshake, authorizes the peer, binds the session, replies with the device settings, then concurrently drains task responses to Declares fn drive_session.
- **crates/burn-remote/src/server/service/base.rs** — Rust source unit Shared helpers for the connection handlers. Declares fn parse_init_handshake.
- **crates/burn-remote/src/server/service/mod.rs** — Rust source unit The session-layer service trait, plus the init-handshake helper shared by the session pump. The pump ([`drive_session`](crate::server::pump::drive_session)) is written against [`SessionService`] rather than a concrete type, so the submit-loop teardown logic stays testable Declares struct SessionChannels, trait SessionService.
- **crates/burn-remote/src/server/session.rs** — Rust source unit Declares struct SessionManager, fn new, fn with_custom_ops, fn with_device_queries, fn with_telemetry, fn device.
- **crates/burn-remote/src/server/settings.rs** — Rust source unit Declares struct ServerSettings, fn with_authorizer, fn with_telemetry, fn with_custom_op, fn with_custom_ops, fn with_device_query, fn sessions_of, struct SessionSetup.
- **crates/burn-remote/src/server/spawn.rs** — Rust source unit Declares fn spawn_detached, struct ResponseTasks, fn spawn, fn abort_all, struct CatchPanic, fn new, fn os_shutdown_signal.
- **crates/burn-remote/src/server/streams.rs** — Rust source unit Declares struct ServerStreams, fn of.
- **crates/burn-remote/src/server/transfer.rs** — Rust source unit The tensor-transfer seam between the session worker and a transport. Server-to-server tensor movement is independent from the compute-session transport: a tensor is *exposed* on the source server and *downloaded* by the target server without routing the data Declares trait TensorTransfer.
- **crates/burn-remote/src/server/transport.rs** — Rust source unit Declares struct Transport, fn bind, enum Listener, fn serve.
- **crates/burn-remote/src/server/worker.rs** — Rust source unit Per-session handler and its worker thread. A [`SessionHandler`] owns everything that is constant for the lifetime of a session — the session's [`TensorInterpreter`] (with its own [`HandleContainer`](burn_ir::HandleContainer)), Declares struct SessionServices, struct SessionHandler, fn spawn.
- **crates/burn-remote/src/shared/buffer.rs** — Rust source unit Declares static BUFFERS, struct BufferPool, fn take, fn take_to_overwrite, struct PooledBuffer, fn into_bytes.
- **crates/burn-remote/src/shared/encode.rs** — Rust source unit Declares trait Encode, struct Encoded, fn len, fn into_segments, fn into_bytes.
- **crates/burn-remote/src/shared/mod.rs** — Rust source unit
- **crates/burn-remote/src/shared/task.rs** — Rust source unit Declares const PROTOCOL_VERSION, type RequestId, struct LocalTransferId, fn random, struct LocalCollectiveId, struct LocalAllReducePart, fn members, fn op_event.
- **crates/burn-remote/src/telemetry.rs** — Rust source unit Best-effort server telemetry. Session workers emit [`TelemetryEvent`]s into a [`TelemetryProbe`]; a monitoring view holds a [`TelemetrySubscription`] and renders them. The probe never blocks compute: events are built Declares struct TensorRef, struct GraphOp, fn summarize, enum OpClass, const ALL, fn label, fn classify, enum TransferScope.
- **crates/burn-remote/src/time.rs** — Rust source unit Declares fn sleep, fn timeout.
- **crates/burn-remote/src/transport/error.rs** — Rust source unit Why opening a stream to a peer failed, sorted by whether trying again can succeed. Declares enum OpenError.
- **crates/burn-remote/src/transport/identity.rs** — Rust source unit Declares enum PeerId, fn to_short_string, fn into_iroh_id, enum PeerAddr, fn id, fn is_iroh.
- **crates/burn-remote/src/transport/iroh/host.rs** — Rust source unit Declares struct IrohHost, fn new, fn with_relays, fn with_address, fn with_endpoint, fn app_endpoint, fn validate, fn dial_addr.
- **crates/burn-remote/src/transport/iroh/identity.rs** — Rust source unit Server identity for the Iroh transport. Declares struct IrohIdentity, fn random, fn from_bytes, fn to_bytes, fn load_or_create, fn id, fn secret_key.
- **crates/burn-remote/src/transport/iroh/link.rs** — Rust source unit Iroh implementations of the session-link frame traits. An Iroh session is one bidirectional QUIC stream; its two halves are already separate owned values (`SendStream` / `RecvStream`), so they map directly onto [`FrameSink`] / [`FrameSource`].
- **crates/burn-remote/src/transport/iroh/mod.rs** — Rust source unit Iroh transport implementation. Self-contained: everything `cfg(feature = "iroh")`-specific that the session, transfer, and client layers depend on lives under this module. Declares mod node, mod protocol.
- **crates/burn-remote/src/transport/iroh/node.rs** — Rust source unit Process-level Iroh endpoint used by Burn Remote clients and compute nodes. Declares const BURN_REMOTE_ALPN, enum StreamKind, struct RemoteNode, fn from_endpoint, fn for_endpoint, fn for_relays, fn id, fn endpoint.
- **crates/burn-remote/src/transport/iroh/protocol.rs** — Rust source unit Iroh protocol handler for Burn Remote compute and tensor-transfer streams. Declares struct IrohRemoteProtocol, fn new, struct RemoteProtocol.
- **crates/burn-remote/src/transport/iroh/relays.rs** — Rust source unit Declares enum IrohRelays, struct InvalidRelays, fn endpoint_builder.
- **crates/burn-remote/src/transport/iroh/server.rs** — Rust source unit Serving over Iroh. Declares struct IrohTransport, fn new, fn with_relays, fn with_port, fn id, fn bind, struct IrohListener, fn serve.
- **crates/burn-remote/src/transport/iroh/transfer.rs** — Rust source unit Authenticated tensor transfer over independent Iroh streams. Server-to-server tensor movement rides its own bidirectional stream ([`StreamKind::TensorTransfer`]), separate from the compute session: a tensor is exposed under a Declares struct IrohTransfer, fn new, fn handle_stream.
- **crates/burn-remote/src/transport/link.rs** — Rust source unit The session-link abstraction. A session is a duplex link: the client submits a stream of [`RemoteMessage`](crate::shared::RemoteMessage)s and the server returns a stream of Declares trait MaybeSend, const MAX_FRAME_SIZE, const MAX_WHOLE_MESSAGE_SIZE, const MAX_UNAUTHORIZED_FRAME_SIZE, trait FrameSink, trait FrameSource.
- **crates/burn-remote/src/transport/message.rs** — Rust source unit Messages carried in frames of at most [`MAX_FRAME_SIZE`] bytes. Past the handshake, a small message travels as one frame behind a tag byte. A larger one opens with a frame giving its length, then follows as the segments it was encoded into, so it is never Declares struct MessageSink, struct MessageSource, fn new, fn send, fn close, fn recv.
- **crates/burn-remote/src/transport/mod.rs** — Rust source unit Transport layer for Burn Remote. `burn-remote` owns the transport seam: identity (`PeerId`/`PeerAddr`) is transport-agnostic and lives here, and each concrete transport (iroh, websocket) is a self-contained submodule that Declares mod link, mod message, mod iroh, mod websocket.
- **crates/burn-remote/src/transport/websocket/link.rs** — Rust source unit WebSocket implementations of the session-link frame traits. A WebSocket session is one full-duplex socket; `burn_communication` splits it into independent send/receive halves, which map directly onto [`FrameSink`] / [`FrameSource`]. The inherent
- **crates/burn-remote/src/transport/websocket/mod.rs** — Rust source unit WebSocket transport implementation: the simplest setup on a trusted network. Self-contained: the session uses one full-duplex socket (split into [`FrameSink`]/[`FrameSource`] halves in [`link`]) driven by the shared session pump, and the server lives in [`server`].
- **crates/burn-remote/src/transport/websocket/server.rs** — Rust source unit Serving over WebSocket. Declares struct WebSocketTransport, fn new, fn from_listener, fn bind, struct WebSocketListener, fn serve.
- **crates/burn-remote/src/transport/websocket/transfer.rs** — Rust source unit WebSocket tensor transfer, carried over the `burn_communication` data service. Declares struct WebSocketTransfer.
- **crates/burn-remote/tests/common/mod.rs** — test source Declares fn int8_scheme, fn wire_schemes, fn wire_floats, fn assert_same_bytes.
- **crates/burn-remote/tests/graph_capture.rs** — test source Graph capture on a remote device: the server records the graph on its own device and replays it there, and a server whose backend records none answers the capture with its backend's error, so the client re-runs the closure instead. Representative tests: a_remote_capture_replays_on_the_server_device, a_remote_replay_sees_inputs_refreshed_in_place, a_failed_remote_replay_is_the_error_of_the_next_read.
- **crates/burn-remote/tests/iroh.rs** — test source Representative tests: synchronous_client_round_trip, a_tensor_larger_than_the_stream_window_round_trips, unsigned_int_uploads_read_back_and_cast, blocking_reads_inside_a_tokio_task_outlast_its_budget.
- **crates/burn-remote/tests/websocket.rs** — test source Representative tests: a_device_the_server_does_not_host_is_an_error, only_a_websocket_client_with_the_token_is_admitted, a_credential_too_large_for_the_handshake_is_refused_before_connecting, a_websocket_authorizer_sees_the_client_by_its_address.

### crates/burn-rl

- **crates/burn-rl/Cargo.toml** — Cargo package manifest for burn-rl: RL crate for the Burn framework
- **crates/burn-rl/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **crates/burn-rl/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **crates/burn-rl/README.md** — Documentation page. Burn RL — > Reinforcement learning building blocks for [Burn](https://github.com/tracel-ai/burn)
- **crates/burn-rl/src/environment/base.rs** — Rust source unit Declares struct StepResult, trait Environment, trait EnvironmentInit.
- **crates/burn-rl/src/environment/mod.rs** — Rust source unit
- **crates/burn-rl/src/lib.rs** — crate entry point and exports Reinforcement learning building blocks for Burn. - [`Environment`]: a simulation an agent acts in, returning a [`StepResult`] per action. - [`Policy`]: maps observations to actions; [`PolicyLearner`] updates a policy from experience. Declares mod environment, mod policy, mod transition_buffer, mod tests, struct MockPolicy, fn new, struct MockObservation, struct MockAction.
- **crates/burn-rl/src/policy/async_policy.rs** — Rust source unit Declares fn new, fn push_action, fn push_logits, fn len_actions, fn len_logits, fn flush_actions, fn flush_logits, fn update_policy.
- **crates/burn-rl/src/policy/base.rs** — Rust source unit Declares struct ActionContext, trait PolicyState, trait ToObservation, trait ToAction, trait Policy, trait Batchable, struct RLTrainOutput, type LearnerTransitionBatch.
- **crates/burn-rl/src/policy/mod.rs** — Rust source unit
- **crates/burn-rl/src/transition_buffer/base.rs** — Rust source unit Declares struct Transition, struct TransitionBatch, struct TransitionBuffer, fn new, fn push, fn sample, fn len, fn is_empty.
- **crates/burn-rl/src/transition_buffer/mod.rs** — Rust source unit
- **crates/burn-rl/src/transition_buffer/slice_access.rs** — Rust source unit Declares trait SliceAccess.

### crates/burn-rocm

- **crates/burn-rocm/Cargo.toml** — Cargo package manifest for burn-rocm: ROCm HIP backend for the Burn framework
- **crates/burn-rocm/README.md** — Documentation page. Burn ROCm Backend — > [Burn](https://github.com/tracel-ai/burn) ROCm backend for AMD GPUs
- **crates/burn-rocm/src/lib.rs** — crate entry point and exports The ROCm (HIP) runtime for [Burn](https://github.com/tracel-ai/burn)'s CubeCL backend, for AMD GPUs on Linux. Applications enable Burn's `rocm` feature and create a device with `Device::rocm(index)`; Declares type Rocm.

### crates/burn-router

- **crates/burn-router/Cargo.toml** — Cargo package manifest for burn-router: Multi-backend router decorator for the Burn framework
- **crates/burn-router/README.md** — Documentation page. Burn Router — > Records [Burn](https://github.com/tracel-ai/burn) tensor operations as IR and forwards them to wherever they execute
- **crates/burn-router/src/backend.rs** — backend contract or execution implementation Declares struct BackendRouter.
- **crates/burn-router/src/bridge/base.rs** — Rust source unit Declares trait MultiBackendBridge.
- **crates/burn-router/src/bridge/mod.rs** — Rust source unit
- **crates/burn-router/src/captured_graph.rs** — Rust source unit Declares struct RouterGraph, fn new, fn replay.
- **crates/burn-router/src/channel/base.rs** — Rust source unit Declares type TensorHandle, trait RouterChannel.
- **crates/burn-router/src/channel/mod.rs** — Rust source unit
- **crates/burn-router/src/client/base.rs** — Rust source unit Declares type Client, static CLIENTS, trait RouterClient, struct RouterClientLocator, fn get_client, struct RouterClientRegistration, fn keep, fn register_scoped_client.
- **crates/burn-router/src/client/mod.rs** — Rust source unit
- **crates/burn-router/src/custom_op.rs** — Rust source unit Declares type CustomOpHandler, struct CustomOpRegistry, struct HandlerSource, struct CustomOpConflict, fn new, fn register, fn try_register, fn get.
- **crates/burn-router/src/fusion.rs** — Rust source unit Generic client-side graph caching for any [router backend](crate::BackendRouter). Wrapping a router backend as [`Fusion`](burn_fusion::Fusion) turns recurring groups of tensor operations into reusable, client-cached graphs. A single greedy [`RouterFuser`] accumulates Declares struct RouterFusionRuntime, struct RouterFuser, struct CustomOperation, fn new, struct RouterGraphExecution, struct RouterGraphExecutionState.
- **crates/burn-router/src/graph.rs** — Rust source unit A cached relative op-graph and its replay against a [`TensorInterpreter`]. A router server registers a recurring op sequence once as a [`Graph`] (in *relative* form: positional tensor ids, relative shape dims, placeholder scalars/ranges), then replays it by id Declares struct Graph, fn new, fn len, fn is_empty, fn operations, fn inputs, fn outputs, fn bind.
- **crates/burn-router/src/interpreter.rs** — Rust source unit Declares struct InterpreterContext, struct TensorInterpreter, fn new, fn with_custom_ops, fn handles_mut, fn get_tensor_handle, fn get_tensor, fn register_tensor_to_device.
- **crates/burn-router/src/lib.rs** — crate entry point and exports Records tensor operations as IR and forwards them to wherever they execute. [`BackendRouter`] is a backend whose operations are not run in place: each one is described as `burn_ir::OperationIr` and sent through a [`RouterChannel`] to a client. On
- **crates/burn-router/src/ops/activation.rs** — operation implementation
- **crates/burn-router/src/ops/binary.rs** — operation implementation
- **crates/burn-router/src/ops/bool_tensor.rs** — operation implementation
- **crates/burn-router/src/ops/collective.rs** — operation implementation
- **crates/burn-router/src/ops/distributed.rs** — operation implementation
- **crates/burn-router/src/ops/int_tensor.rs** — operation implementation
- **crates/burn-router/src/ops/mod.rs** — operation implementation
- **crates/burn-router/src/ops/module.rs** — operation implementation
- **crates/burn-router/src/ops/qtensor.rs** — operation implementation
- **crates/burn-router/src/ops/tensor.rs** — operation implementation
- **crates/burn-router/src/ops/transaction.rs** — operation implementation
- **crates/burn-router/src/ops/unary.rs** — operation implementation
- **crates/burn-router/src/tensor.rs** — Rust source unit Declares struct RouterTensor, fn id, fn new, fn into_data, fn into_ir, fn to_ir_out, fn status.

### crates/burn-shard

- **crates/burn-shard/Cargo.toml** — Cargo package manifest for burn-shard: Tensors split over several devices, with the sharding rule of each op
- **crates/burn-shard/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **crates/burn-shard/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **crates/burn-shard/README.md** — Documentation page. Burn Shard — > Splits [Burn](https://github.com/tracel-ai/burn) tensors over several devices, for tensor parallelism
- **crates/burn-shard/src/backend/channel.rs** — backend contract or execution implementation Declares type ShardBackend, struct ShardChannel, struct ShardBridge.
- **crates/burn-shard/src/backend/classify.rs** — backend contract or execution implementation Declares enum OpClass.
- **crates/burn-shard/src/backend/client.rs** — backend contract or execution implementation Declares struct ShardClient, fn new, fn members, fn settings, fn join_shards, fn take_shards, fn sharding, fn num_members.
- **crates/burn-shard/src/backend/collective.rs** — backend contract or execution implementation Declares struct CollectiveMember, type CollectiveOpHandler, struct CollectiveOpRegistry, fn new, fn register, fn get.
- **crates/burn-shard/src/backend/custom_ops.rs** — backend contract or execution implementation Declares struct ShardCustomOps, type CustomOpRuleMap, fn with_handlers, fn with_collectives, fn with_rule, struct MemberCustomOps, trait CustomOpRule, enum CustomOpPlan.
- **crates/burn-shard/src/backend/device.rs** — backend contract or execution implementation Declares struct ShardedComputeDevice, enum ShardError, struct MemberDevice, fn new, fn with_member_settings, fn members, fn num_members, fn join_shards.
- **crates/burn-shard/src/backend/graph.rs** — backend contract or execution implementation Declares struct MemberGraphs, fn prepare, fn start, fn stop, fn replay, fn release.
- **crates/burn-shard/src/backend/interpreter.rs** — backend contract or execution implementation Declares trait DynShardInterpreter, struct JoinedTensor, struct ShardInterpreter, fn new, fn default_settings.
- **crates/burn-shard/src/backend/mod.rs** — backend contract or execution implementation
- **crates/burn-shard/src/backend/plan.rs** — backend contract or execution implementation Declares struct OpPlan, enum Execution, fn new, fn input_sharding, fn output_shardings, fn execution.
- **crates/burn-shard/src/backend/shardings.rs** — backend contract or execution implementation Declares struct Shardings, fn get, fn insert, fn remove.
- **crates/burn-shard/src/backend/shards.rs** — backend contract or execution implementation Declares struct MemberShards, fn new, fn whole_shape, fn dtype, fn into_handles.
- **crates/burn-shard/src/backend/tensor.rs** — backend contract or execution implementation Declares enum ShardedTensor, fn new, fn replicated, fn into_handles, fn reshard, fn into_data.
- **crates/burn-shard/src/kind.rs** — Rust source unit Declares enum OpKind, enum Linearity, enum ReducedDims, fn contains, enum ReductionKind, fn is_linear.
- **crates/burn-shard/src/lib.rs** — crate entry point and exports Tensors split over several devices, the way tensor parallelism splits a model's layers. Each tensor has a [`Sharding`]: replicated on every member, split along one dim, or a partial sum. An op with a rule runs on every member's shards at once, the rule saying how its
- **crates/burn-shard/src/resharding.rs** — Rust source unit Declares enum Resharding, fn of_tensor, fn new.
- **crates/burn-shard/src/rules/along_dim.rs** — Rust source unit Declares struct AlongDimRule, fn new, fn sharding.
- **crates/burn-shard/src/rules/attention.rs** — Rust source unit Declares enum AttentionRule, fn new, fn sharding.
- **crates/burn-shard/src/rules/elementwise.rs** — Rust source unit Declares struct ElementwiseRule, fn new, fn sharding, fn input_sharding.
- **crates/burn-shard/src/rules/layout.rs** — Rust source unit Declares struct LayoutRule, fn permute, fn swap, fn expand, fn slice, fn slice_assign, fn sharding.
- **crates/burn-shard/src/rules/matmul.rs** — Rust source unit Declares enum MatmulRule, fn new, fn sharding.
- **crates/burn-shard/src/rules/mod.rs** — Rust source unit
- **crates/burn-shard/src/rules/reduce.rs** — Rust source unit Declares enum ReduceRule, fn new, fn sharding.
- **crates/burn-shard/src/rules/reshape.rs** — Rust source unit Declares enum ReshapeRule, fn new, fn sharding.
- **crates/burn-shard/src/sharding.rs** — Rust source unit Declares type OpInputs, type OpOutputs, struct OpSharding, struct ShardMember, fn local_tensor, fn local_shape.
- **crates/burn-shard/tests/shard_backend.rs** — test source Representative tests: a_sharded_compute_device_lists_its_members_in_order, elementwise_ops_match_one_device_for_every_sharding, matmuls_match_one_device_for_every_sharding, reductions_match_one_device_for_every_sharding.
- **crates/burn-shard/tests/tensor.rs** — test source Representative tests: megatron_mlp_on_a_sharded_compute_device_matches_one_device, batched_megatron_mlp_keeps_its_hidden_split_through_the_reshapes_of_linear, silu_keeps_a_split, heads_split_out_of_a_split_hidden_dim_stay_split.

### crates/burn-signal

- **crates/burn-signal/Cargo.toml** — Cargo package manifest for burn-signal: Signal processing operations for Burn tensors
- **crates/burn-signal/README.md** — Documentation page. Burn Signal — > Signal processing operations for [Burn](https://github.com/tracel-ai/burn) tensors
- **crates/burn-signal/benches/common/mod.rs** — Rust source unit Shared setup for benches. Mirrors `tests/common/backend.rs`: `Device::default()`, with a `#[ctor]` that pins the default float/int dtypes to `f32`/`i32` so backends that advertise a different Declares type FloatElem, type IntElem, fn sync, fn try_setup, fn report_failures, trait BencherExt.
- **crates/burn-signal/benches/fft_ops.rs** — Rust source unit Benchmarks for rfft / irfft. Run with: ```bash
- **crates/burn-signal/src/backends/autodiff.rs** — Rust source unit
- **crates/burn-signal/src/backends/cubecl.rs** — Rust source unit
- **crates/burn-signal/src/backends/flex.rs** — Rust source unit
- **crates/burn-signal/src/backends/fusion.rs** — Rust source unit
- **crates/burn-signal/src/backends/mod.rs** — Rust source unit Declares mod router.
- **crates/burn-signal/src/backends/router.rs** — Rust source unit Declares fn register_fft_ops.
- **crates/burn-signal/src/custom.rs** — Rust source unit Shared wire representation for fused, captured, and remote FFT operations. Declares const RFFT, const IRFFT, fn rfft, fn irfft, fn execute.
- **crates/burn-signal/src/functions/blackman_window.rs** — Rust source unit Declares fn blackman_window.
- **crates/burn-signal/src/functions/fft.rs** — Rust source unit Declares fn rfft, fn irfft, fn cfft, fn ifft, fn hermitian_extend.
- **crates/burn-signal/src/functions/hamming_window.rs** — Rust source unit Declares fn hamming_window.
- **crates/burn-signal/src/functions/hann_window.rs** — Rust source unit Declares fn hann_window.
- **crates/burn-signal/src/functions/mod.rs** — Rust source unit
- **crates/burn-signal/src/functions/stft.rs** — Rust source unit Declares struct StftOptions, fn new, fn stft, fn istft.
- **crates/burn-signal/src/lib.rs** — crate entry point and exports Signal processing operations for Burn tensors. No execution backend is enabled by default. Select `flex`, `wgpu`, or another backend feature on this crate. When configuring through `burn`, enable both
- **crates/burn-signal/src/ops.rs** — Rust source unit Declares trait SignalOps.
- **crates/burn-signal/tests/backend.rs** — test source
- **crates/burn-signal/tests/backend/blackman_window.rs** — test source Representative tests: should_support_blackman_window_options_dtype, should_support_blackman_window_size_0_symmetric, should_support_blackman_window_size_0_periodic, should_handle_blackman_window_size_1_symmetric.
- **crates/burn-signal/tests/backend/fft.rs** — test source Representative tests: rfft_zeros, rfft_constant, rfft_length1, rfft_length2.
- **crates/burn-signal/tests/backend/hamming_window.rs** — test source Representative tests: should_support_hamming_window_periodic, should_support_hamming_window_symmetric, should_support_hamming_window_options_dtype, should_support_hamming_window_empty.
- **crates/burn-signal/tests/backend/hann_window.rs** — test source Representative tests: should_support_hann_window_periodic, should_support_hann_window_symmetric, should_support_hann_window_options_dtype, should_support_hann_window_empty.
- **crates/burn-signal/tests/backend/mod.rs** — test source Declares type FloatElem, type IntElem, type TestTensor.
- **crates/burn-signal/tests/backend/rfft.rs** — test source Representative tests: rfft_both_outputs_match_finite_differences, irfft_both_inputs_match_finite_differences, ifft_both_inputs_match_finite_differences, stft_istft_round_trip_preserves_gradients.
- **crates/burn-signal/tests/backend/stft.rs** — test source Representative tests: stft_constant_signal_rectangular_window, stft_output_shape_onesided, stft_output_shape_twosided, stft_center_padding.
- **crates/burn-signal/tests/capture.rs** — test source Representative tests: capture_records_fft_shapes_outputs_and_arguments.
- **crates/burn-signal/tests/remote.rs** — test source Declares fn test_fft_over_websocket.

### crates/burn-std

- **crates/burn-std/Cargo.toml** — Cargo package manifest for burn-std: Core types and utilities shared across the Burn ecosystem.
- **crates/burn-std/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **crates/burn-std/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **crates/burn-std/README.md** — Documentation page. Burn Standard Library — > Core types and utilities shared across the [Burn](https://github.com/tracel-ai/burn) crates
- **crates/burn-std/src/config/autodiff.rs** — Rust source unit Declares struct AutodiffConfig, enum AutodiffLogLevel.
- **crates/burn-std/src/config/base.rs** — Rust source unit Declares struct BurnConfig, fn fusion, fn autodiff, fn remote.
- **crates/burn-std/src/config/fusion.rs** — Rust source unit Declares struct FusionConfig, struct BeamSearchConfig, enum FusionLogLevel.
- **crates/burn-std/src/config/logger.rs** — Rust source unit Declares fn config, struct Logger, fn new, fn log_fusion, fn log_autodiff, fn log_remote, fn log_level_fusion, fn log_level_remote.
- **crates/burn-std/src/config/mod.rs** — Rust source unit Declares mod autodiff, mod fusion, mod remote.
- **crates/burn-std/src/config/remote.rs** — Rust source unit Declares struct RemoteConfig, enum RemoteLogLevel.
- **crates/burn-std/src/data/compare.rs** — Rust source unit Declares struct Tolerance, fn strict, fn balanced, fn permissive, fn rel_abs, fn relative, fn absolute, fn get_relative.
- **crates/burn-std/src/data/mod.rs** — Rust source unit
- **crates/burn-std/src/data/tensor/base.rs** — Rust source unit Declares enum DataError, enum TensorReadError, fn dtype_mismatch_as, struct TensorData, fn serialize, fn deserialize, fn new, fn quantized.
- **crates/burn-std/src/data/tensor/conversion.rs** — Rust source unit Declares fn try_to_vec_as, fn try_into_vec_as, fn to_vec, fn into_vec, fn try_to_vec, fn try_into_vec, fn iter, fn iter_exact.
- **crates/burn-std/src/data/tensor/mod.rs** — Rust source unit
- **crates/burn-std/src/data/tensor/view.rs** — Rust source unit Declares fn try_view, fn view, fn try_mut_view, fn mut_view, struct TensorDataView, fn shape, fn dtype, fn ravel_index.
- **crates/burn-std/src/device_settings.rs** — Rust source unit Device data types: settings and errors. Declares struct DeviceSettings, fn new, fn with_dtypes, enum DeviceError, fn unsupported_dtype, fn already_initialized, enum ExecutionError, fn generic.
- **crates/burn-std/src/distributed.rs** — Rust source unit Declares enum ReduceOperation, struct DistributedConfig, enum Sharding, struct Shards, fn map, enum ShardingError, enum ShardsError.
- **crates/burn-std/src/distribution.rs** — Rust source unit Random value distributions used to initialize and populate tensor data. Declares enum Distribution, struct DistributionSampler, enum DistributionSamplerKind, fn sample, fn sampler.
- **crates/burn-std/src/element/base.rs** — Rust source unit Declares trait Element, trait ElementOrdered, trait ElementConversion, trait ElementRandom, trait ElementEq, trait ElementComparison, trait ElementLimits, trait ElementAdd.
- **crates/burn-std/src/element/cast.rs** — Rust source unit Declares trait ToElement.
- **crates/burn-std/src/element/mod.rs** — Rust source unit Traits and helpers for working with element types and conversions. Declares mod cast.
- **crates/burn-std/src/element/scalar.rs** — Rust source unit Declares enum Scalar, fn new, fn elem, fn try_as_integer.
- **crates/burn-std/src/id.rs** — Rust source unit # Unique Identifiers Declares struct IdGenerator, fn generate, struct ParamId, fn new, fn val.
- **crates/burn-std/src/lib.rs** — crate entry point and exports # Burn Standard Library Core types and utilities shared across the Burn crates. - [`Shape`], slicing ([`s!`]) and indexing helpers. Declares mod id, mod tensor, mod data, mod distribution, mod element, mod runtime_kind, mod distributed, mod ops.
- **crates/burn-std/src/network.rs** — Rust source unit # Common Network Utilities Declares mod downloader, fn download_file_as_bytes.
- **crates/burn-std/src/ops.rs** — Rust source unit Configuration types for tensor operations. Declares fn check_nonzero, struct ConvOptions, fn new, fn new_with_padding, fn is_asymmetric, fn padding_begin, fn padding_end, fn symmetric_padding.
- **crates/burn-std/src/random.rs** — Rust source unit Declares struct RandomKey, fn new, fn seed, fn split.
- **crates/burn-std/src/runtime_kind.rs** — Rust source unit Runtime kind of the host program. Some backend decisions depend not on the device but on *how the host program itself is being driven* — whether `main` runs on an asynchronous runtime, a synchronous Declares enum RuntimeKind, fn set_runtime_kind, fn runtime_kind.
- **crates/burn-std/src/tensor/container.rs** — Rust source unit Declares struct TensorContainer, fn new, fn get, fn get_mut_ref, fn register, fn remove, fn len, fn is_empty.
- **crates/burn-std/src/tensor/dtype.rs** — Rust source unit Tensor data type. Declares enum DType, fn size, fn is_float, fn is_int, fn is_uint, fn is_bool, fn finfo, fn name.
- **crates/burn-std/src/tensor/layout.rs** — Rust source unit The order a tensor's dimensions occupy memory in. A tensor's strides say which dimension is innermost, which next, and so on outward — its *dimension order*. Contiguous NCHW is the identity order; a Declares type DimOrder, fn dim_order, fn nested_dim_order, fn is_contiguous_order.
- **crates/burn-std/src/tensor/matmul.rs** — Rust source unit Declares enum MatmulTransformAction, fn apply, struct MatmulTransformAnalysis, fn from_shapes, fn from_metadata, enum MatmulTransformPolicy, fn action.
- **crates/burn-std/src/tensor/mod.rs** — Rust source unit Declares mod container, mod dtype, mod layout, mod matmul, mod quantization, mod shape, mod slice, fn is_contiguous.
- **crates/burn-std/src/tensor/quantization/base.rs** — Rust source unit Declares const QPARAM_ALIGN, struct QuantConfig, enum QuantAcc, enum Calibration, enum QuantPropagation, struct QParams, struct DecodedScales, struct QParamTensor.
- **crates/burn-std/src/tensor/quantization/mod.rs** — Rust source unit Quantization data representation.
- **crates/burn-std/src/tensor/quantization/packing.rs** — Rust source unit Declares enum ValueLayout, fn new, fn block_scale_order, struct PackedWordLayout, struct PackedOrder, fn to_stored, fn to_row_major, fn pack.
- **crates/burn-std/src/tensor/shape.rs** — Rust source unit Tensor shape definition. Declares trait SliceOps.
- **crates/burn-std/src/tensor/slice.rs** — Rust source unit Tensor slice utilities. Declares trait SliceArg, struct Slice, struct SliceIter, fn new, fn full, fn index, fn into_vec, fn bound_to.
- **crates/burn-std/tests/config.rs** — test source Representative tests: load_empty_toml_uses_defaults, load_minimal_toml_overrides_defaults, load_full_toml_ignores_backend_sections.

### crates/burn-store

- **crates/burn-store/Cargo.toml** — Cargo package manifest for burn-store: Storage and serialization infrastructure for Burn
- **crates/burn-store/MIGRATION.md** — Documentation page. Migration Guide: burn-import to burn-store — This guide helps you migrate from the deprecated `burn-import` recorders (`PyTorchFileRecorder`,
- **crates/burn-store/README.md** — Documentation page. Burn Store — > Advanced model storage and serialization for the Burn deep learning framework
- **crates/burn-store/benches/download_resnet18.py** — Tracked .py file under crates/burn-store/benches; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/benches/generate_unified_models.py** — Tracked .py file under crates/burn-store/benches; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/benches/resnet18_loading.rs** — Rust source unit Benchmark for ResNet18 loading to verify lazy loading memory usage. resnet18.pth is pytorch's legacy file format. This benchmark loads a ResNet18 model and materializes all tensors
- **crates/burn-store/benches/unified_loading.rs** — Rust source unit Unified benchmark comparing all loading methods: - BurnpackStore (lazy burnpack loading) - ModuleRecord (the record API, reading the same burnpack format)
- **crates/burn-store/benches/unified_saving.rs** — Rust source unit Unified benchmark comparing all saving methods: - BurnpackStore (streaming burnpack writer) - ModuleRecord (the record API, writing the same burnpack format)
- **crates/burn-store/benches/zero_copy_loading.rs** — Rust source unit Benchmark comparing different loading modes for BurnpackStore. This benchmark measures the performance difference between: - `from_file()` - File-based loading (reader handles lazy/mmap internally)
- **crates/burn-store/examples/burnpack_inspect.rs** — Rust source unit Example: Generate a Burnpack file for inspection This example creates a simple Burnpack file that you can examine to understand the format. Usage:
- **crates/burn-store/examples/half_precision.rs** — Rust source unit Example: Save and load a model with half-precision (F32 <-> F16) Demonstrates using HalfPrecisionAdapter to automatically convert between F32 and F16 during saving/loading. The same adapter instance handles both
- **crates/burn-store/pytorch-tests/Cargo.toml** — Cargo package manifest for pytorch-tests: defines crate metadata, features and dependencies
- **crates/burn-store/pytorch-tests/src/lib.rs** — crate entry point and exports
- **crates/burn-store/pytorch-tests/tests/batch_norm/batch_norm2d.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/batch_norm; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/batch_norm/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/batch_norm; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/batch_norm/mod.rs** — test source Declares struct Net, fn new, fn forward. Representative tests: batch_norm2d.
- **crates/burn-store/pytorch-tests/tests/boolean/boolean.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/boolean; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/boolean/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/boolean; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/boolean/mod.rs** — test source Declares struct Net, fn init, fn forward. Representative tests: boolean.
- **crates/burn-store/pytorch-tests/tests/buffer/buffer.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/buffer; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/buffer/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/buffer; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/buffer/mod.rs** — test source Declares struct Net, fn init, fn forward. Representative tests: buffer.
- **crates/burn-store/pytorch-tests/tests/complex_nested/complex_nested.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/complex_nested; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/complex_nested/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/complex_nested; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/complex_nested/mod.rs** — test source Declares struct ConvBlock, struct Net, fn init, fn forward, struct PartialNet, struct PartialWithExtraNet. Representative tests: full_record, full_record_autodiff, partial_model_loading, extra_field_model_loading.
- **crates/burn-store/pytorch-tests/tests/config/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/config; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/config/mod.rs** — test source Representative tests: test_net_config.
- **crates/burn-store/pytorch-tests/tests/config/weights_with_config.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/config; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/conv1d/conv1d.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/conv1d; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/conv1d/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/conv1d; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/conv1d/mod.rs** — test source Declares struct Net, fn init, fn forward. Representative tests: conv1d_full_precision.
- **crates/burn-store/pytorch-tests/tests/conv2d/conv2d.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/conv2d; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/conv2d/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/conv2d; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/conv2d/mod.rs** — test source Declares struct Net, fn init, fn forward. Representative tests: conv2d_full_precision.
- **crates/burn-store/pytorch-tests/tests/conv_transpose1d/conv_transpose1d.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/conv_transpose1d; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/conv_transpose1d/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/conv_transpose1d; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/conv_transpose1d/mod.rs** — test source Declares struct Net, fn init, fn forward. Representative tests: conv_transpose1d_full.
- **crates/burn-store/pytorch-tests/tests/conv_transpose2d/conv_transpose2d.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/conv_transpose2d; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/conv_transpose2d/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/conv_transpose2d; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/conv_transpose2d/mod.rs** — test source Declares struct Net, fn init, fn forward. Representative tests: conv_transpose2d_full.
- **crates/burn-store/pytorch-tests/tests/debug_test.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/embedding/embedding.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/embedding; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/embedding/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/embedding; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/embedding/mod.rs** — test source Declares struct Net, fn init, fn forward. Representative tests: embedding_full_precision.
- **crates/burn-store/pytorch-tests/tests/enum_module/enum_depthwise_false.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/enum_module; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/enum_module/enum_depthwise_true.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/enum_module; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/enum_module/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/enum_module; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/enum_module/mod.rs** — test source Declares enum Conv, struct DwsConv, struct Net, fn init_dws_conv, fn init_conv, fn forward. Representative tests: depthwise_false, depthwise_true.
- **crates/burn-store/pytorch-tests/tests/group_norm/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/group_norm; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/group_norm/group_norm.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/group_norm; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/group_norm/mod.rs** — test source Declares struct Net, fn init, fn forward. Representative tests: group_norm_full.
- **crates/burn-store/pytorch-tests/tests/integer/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/integer; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/integer/integer.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/integer; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/integer/mod.rs** — test source Declares struct Net, fn init, fn forward. Representative tests: integer_full_precision.
- **crates/burn-store/pytorch-tests/tests/keep_indices/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/keep_indices; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/keep_indices/keep_indices.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/keep_indices; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/keep_indices/mod.rs** — test source Declares struct Net, fn init, fn forward. Representative tests: keep_indices_for_flows, default_mapping_renumbers_flows.
- **crates/burn-store/pytorch-tests/tests/key_remap/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/key_remap; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/key_remap/key_remap.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/key_remap; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/key_remap/mod.rs** — test source Declares struct Net, fn init, fn forward. Representative tests: key_remap.
- **crates/burn-store/pytorch-tests/tests/key_remap_chained/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/key_remap_chained; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/key_remap_chained/key_remap.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/key_remap_chained; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/key_remap_chained/mod.rs** — test source Declares trait ForwardModule, struct ConvBlock, fn new, struct ModuleBlock, fn forward, struct Model. Representative tests: key_remap_chained_missing_pattern, key_remap_chained.
- **crates/burn-store/pytorch-tests/tests/layer_norm/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/layer_norm; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/layer_norm/layer_norm.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/layer_norm; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/layer_norm/mod.rs** — test source Declares struct Net, fn init, fn forward. Representative tests: layer_norm_full.
- **crates/burn-store/pytorch-tests/tests/linear/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/linear; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/linear/linear.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/linear; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/linear/linear_full_model.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/linear; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/linear/linear_transposed.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/linear; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/linear/linear_with_bias.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/linear; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/linear/mod.rs** — test source Declares struct Net, fn init, fn forward. Representative tests: linear_full_precision, linear_full_model_save, linear_weights_saved_as_transposed_views, linear_with_bias.
- **crates/burn-store/pytorch-tests/tests/missing_module_field/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/missing_module_field; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/missing_module_field/missing_module_field.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/missing_module_field; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/missing_module_field/mod.rs** — test source Declares struct Net, fn init. Representative tests: should_fail_if_struct_field_is_missing.
- **crates/burn-store/pytorch-tests/tests/non_contiguous_indexes/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/non_contiguous_indexes; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/non_contiguous_indexes/mod.rs** — test source Declares struct Net, fn init, fn forward. Representative tests: non_contiguous_indexes.
- **crates/burn-store/pytorch-tests/tests/non_contiguous_indexes/non_contiguous_indexes.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/non_contiguous_indexes; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/test_int.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/pytorch-tests/tests/test_mod.rs** — test source
- **crates/burn-store/pytorch-tests/tests/top_level_key/export_weights.py** — Tracked .py file under crates/burn-store/pytorch-tests/tests/top_level_key; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/pytorch-tests/tests/top_level_key/mod.rs** — test source Declares struct Net, fn init. Representative tests: should_fail_if_not_found, should_load.
- **crates/burn-store/pytorch-tests/tests/top_level_key/top_level_key.pt** — Binary/resource asset (.pt) stored under crates/burn-store/pytorch-tests/tests/top_level_key; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/safetensors-tests/Cargo.toml** — Cargo package manifest for safetensors-tests: defines crate metadata, features and dependencies
- **crates/burn-store/safetensors-tests/src/lib.rs** — crate entry point and exports
- **crates/burn-store/safetensors-tests/tests/multi_layer/mod.rs** — test source Declares struct Net, fn new, fn forward. Representative tests: multi_layer_model.
- **crates/burn-store/safetensors-tests/tests/multi_layer/multi_layer.py** — Tracked .py file under crates/burn-store/safetensors-tests/tests/multi_layer; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/safetensors-tests/tests/multi_layer/multi_layer.safetensors** — Binary/resource asset (.safetensors) stored under crates/burn-store/safetensors-tests/tests/multi_layer; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/safetensors-tests/tests/test_mod.rs** — test source
- **crates/burn-store/src/adapter.rs** — Rust source unit Module adapters for transforming tensors during save/load This module provides adapters for: - PyTorch/Burn format conversion (weight transposition, parameter renaming) Declares const LINEAR, const BATCH_NORM, const LAYER_NORM, const GROUP_NORM, const EMBEDDING, const CONV1D, const CONV2D, const CONV3D.
- **crates/burn-store/src/applier.rs** — Rust source unit Applier that applies loaded tensors onto module parameters, with adapter support Declares struct Applier, fn new, fn into_result.
- **crates/burn-store/src/apply_result.rs** — Rust source unit Result types and diagnostics for tensor application operations Declares enum ApplyError, struct ApplyResult, fn is_success.
- **crates/burn-store/src/bridge.rs** — Rust source unit Bridge between burn-core tensors and the tensor-agnostic burnpack format entries. [`burn_pack::Tensor`] carries the format-level facts about a tensor (name, dtype, shape, optional param id) and a source for its raw little-endian bytes, which may not exist yet. Declares fn data_len, trait MaybeSendSync, fn deferred, fn from_tensor, fn from_data, fn to_data, fn into_data, fn tensor_data.
- **crates/burn-store/src/burnpack.rs** — Rust source unit Declares struct BurnpackStore, fn default_metadata, fn from_file, fn from_bytes, fn from_static, fn metadata, fn clear_metadata, fn allow_partial.
- **crates/burn-store/src/collector.rs** — Rust source unit Declares struct Collector, fn new, fn into_tensors.
- **crates/burn-store/src/filter.rs** — Rust source unit Declares struct PathFilter, fn new, fn all, fn none, fn with_regex, fn with_regexes, fn with_full_path, fn with_full_paths.
- **crates/burn-store/src/keyremapper.rs** — Rust source unit Declares struct KeyRemapper, fn new, fn add_pattern, fn from_compiled_patterns, fn from_patterns, fn from_pattern_iter, fn is_empty, fn to_regex_pairs.
- **crates/burn-store/src/lib.rs** — crate entry point and exports # Burn Store Advanced model storage and serialization infrastructure for the Burn deep learning framework. This crate provides comprehensive functionality for storing and loading Burn modules Declares mod bridge, mod pytorch.
- **crates/burn-store/src/pytorch/mod.rs** — Rust source unit PyTorch format support for burn-store. This module provides comprehensive support for loading PyTorch model files (.pth, .pt) into Burn, with automatic weight transformation and flexible configuration options. Declares mod store, mod tests.
- **crates/burn-store/src/pytorch/store.rs** — Rust source unit PyTorch store implementation for saving and loading models in PyTorch format. Declares enum PytorchStoreError, struct PytorchStore, fn from_file, fn with_top_level_key, fn filter, fn with_regex, fn with_regexes, fn with_full_path.
- **crates/burn-store/src/pytorch/tests/mod.rs** — test source Declares mod store.
- **crates/burn-store/src/pytorch/tests/store/mod.rs** — test source Comprehensive tests for PytorchStore with real model application Declares struct SimpleLinearModel, fn new, fn forward, enum ConvBlock, struct ModelWithEnum. Representative tests: test_store_creation, test_store_map_indices_contiguous_default, test_store_map_indices_contiguous_disabled, test_store_with_top_level_key.
- **crates/burn-store/src/pytorch/tests/store/test_data/generate_enum_test.py** — Tracked .py file under crates/burn-store/src/pytorch/tests/store/test_data; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-store/src/pytorch/tests/store/test_data/model_without_enum_variants.pt** — Binary/resource asset (.pt) stored under crates/burn-store/src/pytorch/tests/store/test_data; consumed by its surrounding docs, tests or examples.
- **crates/burn-store/src/safetensors/mod.rs** — Rust source unit SafeTensors format support for Burn deep learning framework. [SafeTensors](https://github.com/huggingface/safetensors) is a simple, safe, and efficient format for storing and loading tensors. It provides fast zero-copy deserialization and strong safety
- **crates/burn-store/src/safetensors/store.rs** — Rust source unit SafeTensors store implementation using the official safetensors crate. Declares enum SafetensorsStoreError, enum SafetensorsStore, fn default_metadata, fn from_file, fn from_bytes, fn filter, fn with_regex, fn with_regexes.
- **crates/burn-store/src/safetensors/tests/adapter.rs** — test source Representative tests: pytorch_to_burn_adapter_linear_transpose, pytorch_to_burn_adapter_norm_rename, no_adapter_preserves_original, half_precision_adapter_round_trip.
- **crates/burn-store/src/safetensors/tests/direct_access.rs** — test source Representative tests: test_memory_get_all_tensors, test_memory_get_tensor_existing, test_memory_get_tensor_nested, test_memory_get_tensor_not_found.
- **crates/burn-store/src/safetensors/tests/error_handling.rs** — test source Representative tests: shape_mismatch_errors, a_failing_tensor_does_not_unwind_out_of_collect_from.
- **crates/burn-store/src/safetensors/tests/file_io.rs** — test source Declares struct ModuleBasic, struct ModuleComposed. Representative tests: file_based_loading, test_store_overwrite_protection, test_store_overwrite_with_metadata, test_forward_pass_preservation_after_save_load.
- **crates/burn-store/src/safetensors/tests/filtering.rs** — test source Representative tests: filtered_export_import, builder_pattern_filtering, builder_pattern_exact_paths, builder_pattern_with_predicate.
- **crates/burn-store/src/safetensors/tests/integration.rs** — test source Representative tests: basic_usage, with_filtering.
- **crates/burn-store/src/safetensors/tests/metadata.rs** — test source Representative tests: default_metadata_included, metadata_preservation, clear_metadata_removes_all, clear_then_add_custom_metadata.
- **crates/burn-store/src/safetensors/tests/mixed_datatypes.rs** — test source Declares struct MixedDtypeModel, fn new. Representative tests: test_mixed_dtypes_round_trip, test_dtype_detection, test_extreme_values, test_mixed_precision_floats.
- **crates/burn-store/src/safetensors/tests/mod.rs** — test source
- **crates/burn-store/src/safetensors/tests/pytorch_import.rs** — test source Declares struct Net, fn new, fn forward. Representative tests: multi_layer_model_import, safetensors_round_trip_with_pytorch_model, partial_load_from_pytorch_model, verify_tensor_names_from_pytorch.
- **crates/burn-store/src/safetensors/tests/round_trip.rs** — test source Declares struct ComplexModule, struct EncoderModule, struct DecoderModule, fn new, fn new_zeros. Representative tests: complex_module_round_trip, round_trip_keeps_target_param_ids.
- **crates/burn-store/src/tensor.rs** — Rust source unit The tensor burn-store carries from a store to a module. Declares struct StoreTensor, fn name, fn set_name, fn dtype, fn shape, fn param_id, fn byte_len, fn into_pack.
- **crates/burn-store/src/traits.rs** — Rust source unit Declares trait ModuleSnapshot, trait ModuleStore.
- **crates/burn-store/tests/apply_dtype.rs** — test source The applier checks that a loaded tensor's dtype is of the right *kind* for the parameter it is going into, not only that the shapes agree. Widths are deliberately left alone, so a half-precision or int64 source still loads as itself. Regression tests for #5478. Representative tests: an_int_source_keeps_its_own_width, float_data_is_refused_by_an_int_parameter, int_data_is_refused_by_a_float_parameter, a_float_parameter_still_keeps_the_sources_precision.
- **crates/burn-store/tests/apply_unwind.rs** — test source `ModuleSnapshot::apply` moves the module out of `&mut self` and writes a mapped one back. A panic in between leaves `self` moved-from, so it must end the process rather than return and let the owner drop that value a second time. Representative tests: a_panic_inside_map_aborts_instead_of_double_dropping.
- **crates/burn-store/tests/burnpack_store.rs** — test source End-to-end coverage of `BurnpackStore` in file mode. The unit tests reach the writer through hand-built tensors; these go through the API a user actually calls, so they cover the store's own layers (auto-extension, the `overwrite` Representative tests: file_mode_round_trips_a_module, file_mode_can_preserve_an_extensionless_path, disabled_extension_does_not_fall_back_when_loading, overwrite_guards_an_existing_file.
- **crates/burn-store/tests/direct_writer.rs** — test source Driving a [`burn_pack::Writer`] from collected tensors directly, without a `Module` or a `BurnpackStore` in between. This is the path a codegen tool takes when it holds weights read out of some other format Representative tests: tensors_write_and_read_back_without_a_module, a_quantized_tensor_writes_and_reads_back.
- **crates/burn-store/tests/pwff_activation.rs** — test source Stateful PWFF activations and compatibility with checkpoints containing only GELU. Representative tests: pwff_prelu_checkpoint_preserves_modified_slope, pwff_swiglu_checkpoint_preserves_modified_projections, pwff_loads_legacy_gelu_checkpoint_without_partial_loading, pwff_legacy_stateful_checkpoint_can_load_only_existing_linear_parameters.
- **crates/burn-store/tests/safetensors_atomic_save.rs** — test source A safetensors save draws its tensors during the write, so a failure partway through must leave the previous file at the destination untouched rather than a truncated one. Regression test for #5479. Representative tests: a_failed_save_leaves_the_previous_file_intact, a_failed_save_leaves_no_scratch_file_behind, a_successful_save_lands_at_the_destination, loading_multiple_tensors_uses_each_tensor_data_range.

### crates/burn-tensor

- **crates/burn-tensor/Cargo.toml** — Cargo package manifest for burn-tensor: Tensor library with user-friendly APIs and automatic differentiation support
- **crates/burn-tensor/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **crates/burn-tensor/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **crates/burn-tensor/README.md** — Documentation page. Burn Tensor — > [Burn](https://github.com/tracel-ai/burn)'s tensor API
- **crates/burn-tensor/examples/README.md** — Documentation page. Einsum demo — Run from the workspace root:
- **crates/burn-tensor/examples/einsum.rs** — Rust source unit Run with `cargo run -p burn-tensor --example einsum --features flex,autodiff`.
- **crates/burn-tensor/katex-header.html** — Tracked .html file under crates/burn-tensor; supports the crate, example, documentation or repository tooling in that directory.
- **crates/burn-tensor/src/bridge/kind.rs** — Rust source unit Declares struct Float, struct Int, struct Bool, trait Sealed, trait TensorKind, enum Kind, fn as_str, struct BridgeTensor.
- **crates/burn-tensor/src/bridge/mod.rs** — Rust source unit
- **crates/burn-tensor/src/bridge/ops/autodiff.rs** — operation implementation Declares trait BasicAutodiffOps.
- **crates/burn-tensor/src/bridge/ops/base.rs** — operation implementation Declares trait TransactionOp, trait BasicOps.
- **crates/burn-tensor/src/bridge/ops/bool.rs** — operation implementation
- **crates/burn-tensor/src/bridge/ops/float.rs** — operation implementation
- **crates/burn-tensor/src/bridge/ops/int.rs** — operation implementation
- **crates/burn-tensor/src/bridge/ops/math.rs** — operation implementation Declares trait FloatMathOps.
- **crates/burn-tensor/src/bridge/ops/mod.rs** — operation implementation
- **crates/burn-tensor/src/bridge/ops/numeric.rs** — operation implementation Declares trait Numeric.
- **crates/burn-tensor/src/bridge/ops/ordered.rs** — operation implementation Declares trait Ordered.
- **crates/burn-tensor/src/device.rs** — Rust source unit Declares struct Device, fn new, fn as_dispatch, fn into_dispatch, fn as_dispatch_vec, enum DeviceIndex, fn resolve, enum DeviceKind.
- **crates/burn-tensor/src/einsum_macros.rs** — Rust source unit Literal Einstein summation with equation planning during compilation.
- **crates/burn-tensor/src/environment.rs** — Rust source unit Declares struct ComputeEnvironment, fn new, fn load, fn fork, fn active, fn activate, fn save, fn merge.
- **crates/burn-tensor/src/execution.rs** — Rust source unit Declares struct ExecutionModeGuard, fn new, fn mode, fn applies, fn reader, fn close, struct ExecutionStatisticsReader, fn statistics.
- **crates/burn-tensor/src/lib.rs** — crate entry point and exports Burn's tensor API. [`Tensor<D, K>`](Tensor) is a tensor of rank `D` and kind `K` ([`Float`] by default, [`Int`] or [`Bool`]). Its [`Device`] decides which backend runs it, at runtime: the same `Tensor<2>` Declares mod wgpu, mod shard, mod remote, mod server.
- **crates/burn-tensor/src/remote.rs** — Rust source unit Reaching a remote compute server as a client. ```rust,ignore let host = RemoteHost::iroh(server_id).with_credential(token); Declares struct RemoteHost, fn websocket, fn iroh, fn with_credential, fn devices, fn devices_async, fn enumerate, struct RemoteOptions.
- **crates/burn-tensor/src/server.rs** — Rust source unit Serving this machine's devices to remote clients. ```rust,ignore let identity = IrohIdentity::load_or_create("server.key")?; Declares struct RemoteServer, fn new, fn with_authorizer, fn with_telemetry, fn with_custom_op, fn with_device_query, fn with_custom_ops, fn serve.
- **crates/burn-tensor/src/shape_macros.rs** — Rust source unit Shape assertion macros. Parsing and expansion live in burn-derive; these wrappers forward `$crate` so the expansion can name [`Tensor::dims`](crate::Tensor::dims) by path, which makes anything other than a `Tensor` a type error.
- **crates/burn-tensor/src/shard.rs** — Rust source unit Sharded compute devices: several devices that a tensor can be split over, for tensor parallelism. Experimental: the API may change, and so far only the forward pass of a Megatron-style MLP keeps its tensors split. Declares struct ShardOptions, fn with_custom_ops, fn init, fn shard_options.
- **crates/burn-tensor/src/tensor/activation/base.rs** — Rust source unit Declares fn relu, fn hardtanh, fn tanhshrink, fn relu6, fn leaky_relu, fn gelu, fn gelu_approximate, fn prelu.
- **crates/burn-tensor/src/tensor/activation/mod.rs** — Rust source unit
- **crates/burn-tensor/src/tensor/api/autodiff.rs** — public tensor API implementation Declares struct Gradients, fn from_inner, fn as_inner, fn as_inner_mut, fn backward, fn grad, fn grad_remove, fn grad_replace.
- **crates/burn-tensor/src/tensor/api/base.rs** — public tensor API implementation Declares struct Tensor, fn extract, fn inplace, fn rank, fn dtype, fn can_mut, fn capture_id, fn empty.
- **crates/burn-tensor/src/tensor/api/bool.rs** — public tensor API implementation Declares fn from_bool, fn int, fn float, fn cast, fn bool_not, fn bool_and, fn bool_or, fn bool_xor.
- **crates/burn-tensor/src/tensor/api/cartesian_grid.rs** — public tensor API implementation Declares fn cartesian_grid.
- **crates/burn-tensor/src/tensor/api/cast.rs** — public tensor API implementation Declares trait Cast.
- **crates/burn-tensor/src/tensor/api/check.rs** — public tensor API implementation Declares enum TensorCheck, fn binary_ops_ew, fn into_scalar, fn creation_ops, fn narrow, fn movedim_args_vec, fn movedim_args_length, fn flatten.
- **crates/burn-tensor/src/tensor/api/collective.rs** — public tensor API implementation Declares fn all_reduce, fn reduce_scatter, fn all_gather, fn all_to_all, fn broadcast.
- **crates/burn-tensor/src/tensor/api/einsum/execution.rs** — public tensor API implementation Execute the shared equation plan using existing differentiable operations. The literal macro emits the same operation chain directly. Only dimension arithmetic and shape-dependent broadcasting decisions remain on the host. Declares struct Value, fn shape, fn diagonal, fn permute, fn reshape, fn sum_dims, fn mul, fn matmul.
- **crates/burn-tensor/src/tensor/api/einsum/mod.rs** — public tensor API implementation Einstein summation through existing differentiable tensor operations. Declares struct EinsumOperand, fn einsum, mod __einsum.
- **crates/burn-tensor/src/tensor/api/extension.rs** — public tensor API implementation Declares fn into_bridge, fn from_bridge, fn from_dispatch, fn into_dispatch, fn try_into_primitive, fn from_primitive, enum PrimitiveConversionError, trait BackendPrimitive.
- **crates/burn-tensor/src/tensor/api/float.rs** — public tensor API implementation Declares const DEFAULT_RTOL, const DEFAULT_ATOL, fn erf, fn hypot, fn recip, fn deg2rad, fn rad2deg, fn round.
- **crates/burn-tensor/src/tensor/api/fmod.rs** — public tensor API implementation Declares fn fmod, fn fmod_scalar.
- **crates/burn-tensor/src/tensor/api/graph.rs** — public tensor API implementation Declares struct Graph, fn capture, fn replay, fn output, fn is_hardware, fn capture_error.
- **crates/burn-tensor/src/tensor/api/int.rs** — public tensor API implementation Declares fn arange, fn arange_step, fn from_ints, fn float, fn cartesian_grid, fn square, fn bitwise_and, fn bitwise_or.
- **crates/burn-tensor/src/tensor/api/mod.rs** — public tensor API implementation Declares mod check.
- **crates/burn-tensor/src/tensor/api/numeric.rs** — public tensor API implementation Declares fn add, fn add_scalar, fn sub, fn sub_scalar, fn div, fn div_scalar, fn remainder, fn remainder_scalar.
- **crates/burn-tensor/src/tensor/api/options.rs** — public tensor API implementation Declares struct TensorCreationOptions, fn new, fn with_dtype, fn with_device, fn dtype_or, fn resolve_dtype.
- **crates/burn-tensor/src/tensor/api/orderable.rs** — public tensor API implementation Declares fn sort, fn sort_descending, fn sort_with_indices, fn sort_descending_with_indices, fn argsort, fn argsort_descending, fn topk, fn topk_with_indices.
- **crates/burn-tensor/src/tensor/api/pad.rs** — public tensor API implementation Declares trait IntoPadding, fn pad.
- **crates/burn-tensor/src/tensor/api/shard.rs** — public tensor API implementation Declares fn from_shards, fn into_shards, fn sharding, fn shard_members.
- **crates/burn-tensor/src/tensor/api/take.rs** — public tensor API implementation Declares fn take.
- **crates/burn-tensor/src/tensor/api/transaction.rs** — public tensor API implementation Declares struct Transaction, fn from_op, fn as_op_mut, fn into_op, fn register, fn execute, fn try_execute, fn execute_async.
- **crates/burn-tensor/src/tensor/api/trunc.rs** — public tensor API implementation Declares fn trunc.
- **crates/burn-tensor/src/tensor/distributed.rs** — Rust source unit Distributed execution utilities. The core component of this module is [`DistributedContext`], which manages the lifecycle of distributed synchronization clients. Declares struct DistributedContext, fn init.
- **crates/burn-tensor/src/tensor/grid/affine_grid.rs** — Rust source unit Declares fn affine_grid_2d.
- **crates/burn-tensor/src/tensor/grid/meshgrid.rs** — Rust source unit Declares fn meshgrid, fn meshgrid_stack.
- **crates/burn-tensor/src/tensor/grid/mod.rs** — Rust source unit Declares enum GridIndexing, enum GridSparsity, struct GridOptions, enum IndexPos.
- **crates/burn-tensor/src/tensor/kind.rs** — Rust source unit Declares trait Basic, trait Numeric, trait Ordered, trait FloatMath, trait Transaction, trait Autodiff.
- **crates/burn-tensor/src/tensor/loss/mod.rs** — Rust source unit Declares fn cross_entropy_with_logits.
- **crates/burn-tensor/src/tensor/mod.rs** — Rust source unit Declares mod stats, mod kind, mod activation, mod container, mod grid, mod loss, mod module, mod ops.
- **crates/burn-tensor/src/tensor/module.rs** — Rust source unit Declares fn batch_norm, struct BatchNormTrainOutput, fn batch_norm_train, fn ctc_loss, fn embedding, fn conv1d, fn conv2d, fn conv3d.
- **crates/burn-tensor/src/tensor/quantization.rs** — Rust source unit Declares type QuantizationParameters, struct CalibrationRange, fn compute_range, fn compute_q_params.
- **crates/burn-tensor/src/tensor/report.rs** — Rust source unit Declares fn check_closeness.
- **crates/burn-tensor/src/tensor/stats/mod.rs** — Rust source unit Declares fn var, fn var_with_mean, fn var_bias, fn var_with_mean_bias, fn var_with_mean_n, fn median, fn median_with_indices.
- **crates/burn-tensor/src/wgpu.rs** — Rust source unit Initialize wgpu through [`Device::wgpu_options`]. In browsers, call `Device::wgpu_options().init_async().await?` before creating models or tensors. Use the returned [`Device`] for subsequent operations. Declares fn wgpu_options, struct WgpuOptions, fn device_kind, fn graphics_api, fn memory_config, fn tasks_max, fn setup, fn init.
- **crates/burn-tensor/tests/device_settings.rs** — test source A separate test binary keeps device configuration independent of other tensor tests. Representative tests: querying_settings_allows_configuration_and_observes_it_across_threads.
- **crates/burn-tensor/tests/device_settings_default_creation.rs** — test source A separate test binary starts with uninitialized device settings. Representative tests: tensor_creation_locks_default_settings.
- **crates/burn-tensor/tests/device_settings_explicit_creation.rs** — test source A separate test binary starts with uninitialized device settings. Representative tests: explicit_tensor_creation_locks_default_settings.
- **crates/burn-tensor/tests/einsum_diagonal_dtype.rs** — test source A separate test binary isolates device defaults from other tensor tests. Representative tests: diagonal_indices_do_not_use_the_devices_narrow_integer_default.
- **crates/burn-tensor/tests/einsum_macros.rs** — test source Public macro integration: binding hygiene, rank inference, and numerical runtime parity. Equation diagnostics and the shape-independent expansion are tested by burn-derive. These regressions also exercise shape-dependent branches in the generated lowering. Representative tests: generated_bindings_do_not_capture_operand_identifiers, operands_are_evaluated_once_in_argument_order, borrowed_operands_of_different_ranks_remain_available, implicit_scalar_output_infers_rank_one.
- **crates/burn-tensor/tests/shape_macros.rs** — test source Integration tests for `assert_shape!` and `debug_assert_shape!`. Rank mismatches against an exact pattern, non-tensor arguments and non-`usize` slots are compile errors, covered by the `compile_fail` doctests on the macros themselves. The tests Representative tests: assert_all_literals_match, assert_names_from_dims_match, assert_accepts_expressions, assert_wildcard_skips_axis.

### crates/burn-train

- **crates/burn-train/Cargo.toml** — Cargo package manifest for burn-train: Training crate for the Burn framework
- **crates/burn-train/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **crates/burn-train/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **crates/burn-train/README.md** — Documentation page. Burn Train — > Training and evaluation for [Burn](https://github.com/tracel-ai/burn) models
- **crates/burn-train/src/checkpoint/async_checkpoint.rs** — Rust source unit Declares struct AsyncCheckpointer, fn new, fn with_interrupter.
- **crates/burn-train/src/checkpoint/base.rs** — Rust source unit Declares enum CheckpointerError, trait Checkpoint, trait Checkpointer.
- **crates/burn-train/src/checkpoint/file.rs** — Rust source unit Declares struct FileCheckpointer, fn new.
- **crates/burn-train/src/checkpoint/mod.rs** — Rust source unit
- **crates/burn-train/src/checkpoint/strategy/base.rs** — Rust source unit Declares enum CheckpointingAction, trait CheckpointingStrategy.
- **crates/burn-train/src/checkpoint/strategy/composed.rs** — Rust source unit Declares struct ComposedCheckpointingStrategy, struct ComposedCheckpointingStrategyBuilder, fn add, fn build, fn builder.
- **crates/burn-train/src/checkpoint/strategy/lastn.rs** — Rust source unit Declares struct KeepLastNCheckpoints.
- **crates/burn-train/src/checkpoint/strategy/metric.rs** — Rust source unit Declares struct MetricCheckpointingStrategy, fn new.
- **crates/burn-train/src/checkpoint/strategy/mod.rs** — Rust source unit
- **crates/burn-train/src/components.rs** — Rust source unit Declares trait LearnerModel, type TrainingModelInput, type InferenceModelInput, type TrainingModelOutput, type InferenceModelOutput.
- **crates/burn-train/src/evaluator/base.rs** — Rust source unit Declares type TestInput, type TestOutput, type TestLoader, struct EvaluationResult, struct Evaluator, fn eval, fn eval_all.
- **crates/burn-train/src/evaluator/builder.rs** — Rust source unit Declares struct EvaluatorBuilder, fn new, fn metrics, fn metrics_text, fn with_application_logger, fn metric_numeric, fn metric, fn renderer.
- **crates/burn-train/src/evaluator/components.rs** — Rust source unit Declares trait EvaluatorComponentTypes, struct EvaluatorComponentTypesMarker.
- **crates/burn-train/src/evaluator/mod.rs** — Rust source unit Declares mod components.
- **crates/burn-train/src/learner/application_logger.rs** — Rust source unit Declares trait ApplicationLoggerInstaller, struct FileApplicationLoggerInstaller, fn new.
- **crates/burn-train/src/learner/base.rs** — Rust source unit Declares struct Learner, fn new, fn fork, fn model, fn lr_current, fn lr_num_groups, fn lr_step, fn train_step.
- **crates/burn-train/src/learner/classification.rs** — Rust source unit Declares struct ClassificationOutput, struct MultiLabelClassificationOutput.
- **crates/burn-train/src/learner/early_stopping.rs** — Rust source unit Declares enum StoppingCondition, trait EarlyStoppingStrategy, trait CloneEarlyStoppingStrategy, struct MetricEarlyStoppingStrategy, fn new, fn warmup_epochs, fn with_warmup_epochs.
- **crates/burn-train/src/learner/error.rs** — Rust source unit Declares enum TrainingError, fn is_device_poisoned.
- **crates/burn-train/src/learner/mod.rs** — Rust source unit
- **crates/burn-train/src/learner/regression.rs** — Rust source unit Declares struct RegressionOutput.
- **crates/burn-train/src/learner/rl/checkpointer.rs** — Rust source unit Declares struct RLCheckpointer, fn checkpoint, fn load_checkpoint.
- **crates/burn-train/src/learner/rl/components.rs** — Rust source unit Declares trait RLComponentsTypes, struct RLComponentsMarker, type RlPolicy, type RLEventProcessorType, type RLPolicyRecord, type RLAgentRecord.
- **crates/burn-train/src/learner/rl/env_runner/async_runner.rs** — Rust source unit Declares struct AsyncAgentEnvLoopConfig, struct AgentEnvAsyncLoop, fn new, struct MultiAgentEnvLoop.
- **crates/burn-train/src/learner/rl/env_runner/base.rs** — Rust source unit Declares struct Trajectory, struct TimeStep, type RLTimeStep, type RLTrajectory, trait AgentEnvLoop, struct AgentEnvBaseLoop, fn new.
- **crates/burn-train/src/learner/rl/env_runner/mod.rs** — Rust source unit Declares mod tests, struct MockPolicy, struct MockObservation, struct MockPolicyAction, struct MockActionDistribution, struct MockActionContext, struct MockPolicyState, struct MockEnv.
- **crates/burn-train/src/learner/rl/mod.rs** — Rust source unit
- **crates/burn-train/src/learner/rl/off_policy.rs** — Rust source unit Declares struct OffPolicyConfig, struct OffPolicyStrategy, fn new.
- **crates/burn-train/src/learner/rl/output.rs** — Rust source unit Declares struct EpisodeSummary.
- **crates/burn-train/src/learner/rl/paradigm.rs** — Rust source unit Declares struct RLTraining, fn new, fn with_learning_strategy, fn with_metric_logger, fn with_checkpointing_strategy, fn renderer, fn metrics_train, fn text_metrics_train.
- **crates/burn-train/src/learner/rl/strategy.rs** — Rust source unit Declares struct RLComponents, enum RLStrategies, type CustomRLStrategy, trait RLStrategy.
- **crates/burn-train/src/learner/sequence.rs** — Rust source unit Declares struct SequenceOutput.
- **crates/burn-train/src/learner/sharder.rs** — Rust source unit Declares struct ModuleSharder, fn grad_sharded.
- **crates/burn-train/src/learner/summary.rs** — Rust source unit Declares struct MetricEntry, struct MetricSummary, struct SummaryMetrics, struct LearnerSummary, fn new, fn with_model, fn merge, struct LearnerSummaryConfig.
- **crates/burn-train/src/learner/supervised/mod.rs** — Rust source unit
- **crates/burn-train/src/learner/supervised/paradigm.rs** — Rust source unit Declares type TrainLoader, type ValidLoader, type SupervisedTrainingEventProcessor, struct SupervisedTraining, fn new, fn with_training_strategy, fn with_metric_logger, fn with_progress_logger.
- **crates/burn-train/src/learner/supervised/step/mod.rs** — Rust source unit Declares mod train.
- **crates/burn-train/src/learner/supervised/step/train.rs** — Rust source unit Declares enum MultiDeviceStepError, struct WorkerFailure, fn fmt_worker_failures, struct MultiDevicesTrainStep, struct MultiTrainOutput, fn new, fn step.
- **crates/burn-train/src/learner/supervised/strategies/base.rs** — Rust source unit Declares type CustomLearningStrategy, enum MultiDeviceOptim, enum ExecutionStrategy, fn main_device, fn single, fn multi, fn ddp, enum TrainingStrategy.
- **crates/burn-train/src/learner/supervised/strategies/ddp/README.md** — Documentation page. DDP — Distributed Data Parallel
- **crates/burn-train/src/learner/supervised/strategies/ddp/epoch.rs** — Rust source unit Declares struct DdpValidEpoch, struct DdpTrainEpoch, fn run.
- **crates/burn-train/src/learner/supervised/strategies/ddp/mod.rs** — Rust source unit
- **crates/burn-train/src/learner/supervised/strategies/ddp/processor.rs** — Rust source unit Declares struct WorkerEventProcessor, fn new, fn start_epoch, fn train, fn optimizer_step, fn end_train, fn finish_train, fn valid.
- **crates/burn-train/src/learner/supervised/strategies/ddp/step.rs** — Rust source unit Declares struct StepCoordinator, fn new, fn next.
- **crates/burn-train/src/learner/supervised/strategies/ddp/strategy.rs** — Rust source unit Declares type DdpEventProcessor, struct WorkerComponents, struct DdpTrainingStrategy, fn new.
- **crates/burn-train/src/learner/supervised/strategies/ddp/worker.rs** — Rust source unit Declares struct DdpWorker, fn start, fn fit.
- **crates/burn-train/src/learner/supervised/strategies/mod.rs** — Rust source unit Declares mod ddp, mod multi, mod single.
- **crates/burn-train/src/learner/supervised/strategies/multi/epoch.rs** — Rust source unit Declares struct MultiDeviceTrainEpoch, fn run.
- **crates/burn-train/src/learner/supervised/strategies/multi/mod.rs** — Rust source unit Declares mod epoch.
- **crates/burn-train/src/learner/supervised/strategies/multi/strategy.rs** — Rust source unit Declares struct MultiDeviceLearningStrategy, fn new.
- **crates/burn-train/src/learner/supervised/strategies/single/epoch.rs** — Rust source unit Declares struct SingleDeviceValidEpoch, struct SingleDeviceTrainEpoch, fn run.
- **crates/burn-train/src/learner/supervised/strategies/single/mod.rs** — Rust source unit Declares mod epoch.
- **crates/burn-train/src/learner/supervised/strategies/single/strategy.rs** — Rust source unit Declares struct SingleDeviceTrainingStrategy, fn new, struct TrainingLoop.
- **crates/burn-train/src/learner/train_val.rs** — Rust source unit Declares struct TrainOutput, fn new, trait TrainStep, trait InferenceStep, struct LearningResult.
- **crates/burn-train/src/lib.rs** — crate entry point and exports Training and evaluation for Burn models. Applications enable the `train` feature of `burn` and use this crate as `burn::train`. - [`Learner`] bundles a model, optimizer and learning rate scheduler, and [`SupervisedTraining`] Declares mod checkpoint, mod components, mod renderer, mod logger, mod metric, mod tests, const THRESHOLD, enum ClassificationType.
- **crates/burn-train/src/logger/async_logger.rs** — Rust source unit Declares struct AsyncLogger, fn new, fn sync.
- **crates/burn-train/src/logger/base.rs** — Rust source unit Declares trait Logger.
- **crates/burn-train/src/logger/file.rs** — Rust source unit Declares struct FileLogger, fn new.
- **crates/burn-train/src/logger/in_memory.rs** — Rust source unit Declares struct InMemoryLogger.
- **crates/burn-train/src/logger/metric.rs** — Rust source unit Declares trait MetricLogger, struct FileMetricLogger, fn new, fn new_eval, fn split_exists, fn split_dir, fn is_epoch_dir, fn epochs.
- **crates/burn-train/src/logger/mod.rs** — Rust source unit
- **crates/burn-train/src/logger/progress.rs** — Rust source unit Declares trait TrainingProgressLogger, trait EvaluationProgressLogger, struct ProgressSnapshot, fn new.
- **crates/burn-train/src/metric/acc.rs** — Rust source unit Declares struct AccuracyMetric, struct AccuracyInput, fn new, fn with_pad_token.
- **crates/burn-train/src/metric/auc_pr.rs** — Rust source unit Declares struct AucPrMetric, fn binary, fn multiclass, fn multilabel.
- **crates/burn-train/src/metric/auroc.rs** — Rust source unit Declares struct AurocMetric, fn binary, fn multiclass, fn multilabel.
- **crates/burn-train/src/metric/base.rs** — Rust source unit Declares struct MetricMetadata, fn fake, struct MetricId, enum MetricAttributes, struct MetricDefinition, fn new, trait Metric, type MetricName.
- **crates/burn-train/src/metric/bleu.rs** — Rust source unit Declares enum BleuSmoothing, struct BleuScore, struct BleuInput, fn with_max_n, fn new, fn with_pad_token, fn with_smoothing.
- **crates/burn-train/src/metric/cer.rs** — Rust source unit Declares fn edit_distance, struct CharErrorRate, struct CerInput, fn new, fn with_pad_token.
- **crates/burn-train/src/metric/classification.rs** — Rust source unit Declares struct ClassificationMetricConfig, enum DecisionRule, enum ClassReduction.
- **crates/burn-train/src/metric/confusion_stats.rs** — Rust source unit Declares struct ConfusionStatsInput, struct ConfusionStats, fn new, fn true_positive, fn true_negative, fn false_positive, fn false_negative, fn positive.
- **crates/burn-train/src/metric/cpu_temp.rs** — Rust source unit CPU Temperature metric Declares struct CpuTemperature, fn new.
- **crates/burn-train/src/metric/cpu_use.rs** — Rust source unit Declares struct CpuUse, fn new.
- **crates/burn-train/src/metric/cuda.rs** — Rust source unit Declares struct CudaMetric, fn new.
- **crates/burn-train/src/metric/fbetascore.rs** — Rust source unit Declares struct FBetaScoreMetric, fn binary, fn multiclass, fn multilabel.
- **crates/burn-train/src/metric/hamming.rs** — Rust source unit Declares struct HammingScore, struct HammingScoreInput, fn new, fn with_threshold, fn with_sigmoid.
- **crates/burn-train/src/metric/iteration.rs** — Rust source unit Declares struct IterationSpeedMetric, fn new.
- **crates/burn-train/src/metric/loss.rs** — Rust source unit Declares struct LossMetric, struct LossInput, fn new.
- **crates/burn-train/src/metric/mae.rs** — Rust source unit Declares struct MaeMetric, fn new.
- **crates/burn-train/src/metric/mcc.rs** — Rust source unit Declares struct MatthewsCorrelationCoefficientMetric, fn binary, fn multiclass.
- **crates/burn-train/src/metric/memory_use.rs** — Rust source unit RAM use metric Declares struct CpuMemory, fn new.
- **crates/burn-train/src/metric/mod.rs** — Rust source unit Declares mod optimizer, mod state, mod store, mod vision, mod classification, mod processor.
- **crates/burn-train/src/metric/mse.rs** — Rust source unit Declares struct MseMetric, fn new.
- **crates/burn-train/src/metric/optimizer/base.rs** — Rust source unit Declares struct OptimizerStepOutput, fn new, fn learning_rate.
- **crates/burn-train/src/metric/optimizer/learning_rate.rs** — Rust source unit Declares struct LearningRateMetric, fn new, struct LearningRateGroupMetric.
- **crates/burn-train/src/metric/optimizer/mod.rs** — Rust source unit
- **crates/burn-train/src/metric/perplexity.rs** — Rust source unit Declares fn compute_update, fn compute_final, struct PerplexityMetric, struct PerplexityInput, fn new, fn with_pad_token.
- **crates/burn-train/src/metric/precision.rs** — Rust source unit Declares struct PrecisionMetric, fn binary, fn multiclass, fn multilabel.
- **crates/burn-train/src/metric/processor/async_wrapper.rs** — Rust source unit Declares struct AsyncProcessorTraining, struct AsyncProcessorEvaluation, fn start, fn new.
- **crates/burn-train/src/metric/processor/base.rs** — Rust source unit Declares enum LearnerEvent, enum EvaluatorEvent, trait ItemLazy, trait EventProcessorTraining, trait EventProcessorEvaluation, struct TrainingItem, struct EvaluationItem.
- **crates/burn-train/src/metric/processor/error.rs** — Rust source unit Declares struct MetricError, enum EventProcessorFailure, fn is_device_poisoned, struct EventProcessorError, fn from_errors, fn sync, fn merge, fn failures.
- **crates/burn-train/src/metric/processor/full.rs** — Rust source unit Declares struct FullEventProcessorTraining, struct FullEventProcessorEvaluation, fn new, fn with_progress_logger.
- **crates/burn-train/src/metric/processor/metrics.rs** — Rust source unit Declares struct MetricsTraining, struct MetricsEvaluation, fn register_test_metric, fn register_test_metric_numeric, fn metric_definitions, fn update_test, fn register_train_metric, fn register_valid_metric.
- **crates/burn-train/src/metric/processor/minimal.rs** — Rust source unit Declares struct MinimalEventProcessor, fn new, fn with_progress_logger.
- **crates/burn-train/src/metric/processor/mod.rs** — Rust source unit Declares mod test_utils, fn process_train, fn start_epoch, fn end_epoch.
- **crates/burn-train/src/metric/processor/rl_metrics.rs** — Rust source unit Declares struct RLMetrics, fn register_text_metric_agent, fn register_agent_metric, fn register_text_metric_train, fn register_metric_train, fn register_text_metric_agent_valid, fn register_agent_metric_valid, fn register_text_metric_episode.
- **crates/burn-train/src/metric/processor/rl_processor.rs** — Rust source unit Declares enum RLEvent, enum AgentEvaluationEvent, struct RLEventProcessor, fn new.
- **crates/burn-train/src/metric/r2_score.rs** — Rust source unit Declares struct R2ScoreMetric, fn new.
- **crates/burn-train/src/metric/recall.rs** — Rust source unit Declares struct RecallMetric, fn binary, fn multiclass, fn multilabel.
- **crates/burn-train/src/metric/regression.rs** — Rust source unit Declares struct RegressionInput.
- **crates/burn-train/src/metric/rl/cum_reward.rs** — Rust source unit Declares struct CumulativeRewardMetric, fn new, struct CumulativeRewardInput.
- **crates/burn-train/src/metric/rl/ep_len.rs** — Rust source unit Declares struct EpisodeLengthMetric, fn new, struct EpisodeLengthInput.
- **crates/burn-train/src/metric/rl/exploration_rate.rs** — Rust source unit Declares struct ExplorationRateMetric, fn new, struct ExplorationRateInput.
- **crates/burn-train/src/metric/rl/mod.rs** — Rust source unit
- **crates/burn-train/src/metric/rouge.rs** — Rust source unit Declares struct RougeLScore, struct RougeLInput, fn new, fn with_pad_token.
- **crates/burn-train/src/metric/state.rs** — Rust source unit Declares struct NumericMetricState, struct PredictionAccumulatorState, struct FormatOptions, fn new, fn accumulate, fn tensors, fn compute, fn value.
- **crates/burn-train/src/metric/store/aggregate.rs** — Rust source unit Declares struct NumericMetricsAggregate, fn aggregate, fn find_epoch.
- **crates/burn-train/src/metric/store/base.rs** — Rust source unit Declares enum Event, struct NumericMetricUpdate, struct MetricsUpdate, struct EpochSummary, trait EventStore, enum Aggregate, enum Split, enum Direction.
- **crates/burn-train/src/metric/store/client.rs** — Rust source unit Declares struct EventStoreClient, fn new, fn add_event_train, fn add_event_valid, fn add_event_test, fn find_epoch, fn find_metric.
- **crates/burn-train/src/metric/store/log.rs** — Rust source unit Declares struct LogEventStore, fn register_logger, fn has_loggers.
- **crates/burn-train/src/metric/store/mod.rs** — Rust source unit Declares mod aggregate.
- **crates/burn-train/src/metric/top_k_acc.rs** — Rust source unit Declares struct TopKAccuracyMetric, struct TopKAccuracyInput, fn new, fn with_pad_token.
- **crates/burn-train/src/metric/vision/afine/calibrators.rs** — Rust source unit Calibrators, adapter, and final-score mapping for A-FINE. Four small modules sit between the heads and the final per-sample quality score: Declares struct NrCalibratorConfig, fn init, struct NrCalibrator, fn forward, struct FrCalibratorWithLimitConfig, struct FrCalibratorWithLimit, struct AfineAdapterConfig, struct AfineAdapter.
- **crates/burn-train/src/metric/vision/afine/clip_attention.rs** — Rust source unit Self-attention block matching PyTorch's `nn.MultiheadAttention` wire format. PyTorch stores Q/K/V as a single fused `in_proj_weight` of shape Declares struct ClipQkvAttentionConfig, fn init, struct ClipQkvAttention, fn forward.
- **crates/burn-train/src/metric/vision/afine/clip_vit.rs** — Rust source unit CLIP ViT-B/32 image encoder. Structurally a port of OpenAI CLIP's `VisionTransformer` minus the text-side and joint-embedding projection. A-FINE consumes the Declares struct ClipVisualEncoderConfig, fn init, struct ClipOutput, struct ClipVisualEncoder, fn forward, fn forward_with_features, struct TransformerBlockConfig, struct TransformerBlock.
- **crates/burn-train/src/metric/vision/afine/heads.rs** — Rust source unit Naturalness and fidelity heads. Both heads consume the 12 per-block CLIP feature maps plus the raw RGB image (re-introduced as a "level 0" feature). The heads' `mean` Declares struct AfineQHeadConfig, fn init, struct AfineQHead, fn forward, struct AfineDHeadConfig, struct AfineDHead.
- **crates/burn-train/src/metric/vision/afine/metric.rs** — Rust source unit A-FINE metric: top-level module, configuration, end-to-end forward pass, `ModuleDisplay`, and property tests. Declares struct AfineConfig, fn init, fn init_pretrained, struct Afine, fn forward.
- **crates/burn-train/src/metric/vision/afine/mod.rs** — Rust source unit A-FINE (Adaptive Fidelity-Naturalness Evaluator) metric. Full-reference perceptual image quality metric that combines a naturalness branch and a fidelity branch over CLIP ViT-B/32 features.
- **crates/burn-train/src/metric/vision/afine/quick_gelu.rs** — Rust source unit QuickGELU activation used by OpenAI's CLIP. Defined as `x * sigmoid(1.702 * x)`. Distinct from the erf-based [`burn_nn::Gelu`]: CLIP was trained with QuickGELU and substituting Declares struct QuickGelu, fn forward.
- **crates/burn-train/src/metric/vision/afine/weights.rs** — Rust source unit Pretrained weights loading for A-FINE. `afine.pth` is published by the PyIQA project on Hugging Face and bundles all six A-FINE shards into a single file: a fine-tuned CLIP Declares fn load_pretrained_weights.
- **crates/burn-train/src/metric/vision/dice.rs** — Rust source unit Declares struct DiceInput, fn new, struct DiceMetricConfig, struct DiceMetric, fn with_config.
- **crates/burn-train/src/metric/vision/dists/l2pool.rs** — Rust source unit L2 Pooling layer for DISTS. L2 Pooling applies a Hanning window filter and computes the L2 norm across the pooling window. This is used in DISTS instead of MaxPooling. Declares struct L2Pool2dConfig, fn new, fn init, struct L2Pool2d, fn forward.
- **crates/burn-train/src/metric/vision/dists/metric.rs** — Rust source unit DISTS (Deep Image Structure and Texture Similarity) metric. DISTS is a full-reference image quality assessment metric that combines structure and texture similarity using deep features from VGG16. Declares struct Normalizer, fn imagenet, fn normalize, struct DistsConfig, fn init, fn init_pretrained, struct Dists, fn forward.
- **crates/burn-train/src/metric/vision/dists/mod.rs** — Rust source unit DISTS (Deep Image Structure and Texture Similarity) metric. This module implements DISTS, a full-reference image quality assessment metric that combines structure and texture similarity using deep features.
- **crates/burn-train/src/metric/vision/dists/vgg16_l2pool.rs** — Rust source unit VGG16 feature extractor with L2 Pooling for DISTS. This module implements the VGG16 backbone used in DISTS, with L2Pooling replacing MaxPooling for smoother feature extraction. Declares struct Vgg16L2PoolExtractor, fn new, fn forward.
- **crates/burn-train/src/metric/vision/dists/weights.rs** — Rust source unit Pretrained weights loading for DISTS. Declares fn load_pretrained_weights.
- **crates/burn-train/src/metric/vision/fid/inception.rs** — Rust source unit InceptionV3 feature extractor for FID (pytorch-fid variant with TF-ported weights). Reference: <https://github.com/mseitzer/pytorch-fid> Declares struct BasicConv2d, fn new, fn forward, struct InceptionA, struct InceptionB, struct InceptionC, struct InceptionD, struct InceptionE.
- **crates/burn-train/src/metric/vision/fid/metric.rs** — Rust source unit Declares struct FidConfig, fn init_pretrained, fn init, struct Fid, fn extract_features, fn compute_fid, fn forward.
- **crates/burn-train/src/metric/vision/fid/mod.rs** — Rust source unit Frechet Inception Distance (FID) metric. Measures the distance between distributions of generated and real images using InceptionV3 features. Lower FID = higher quality and diversity.
- **crates/burn-train/src/metric/vision/fid/weights.rs** — Rust source unit Declares fn load_pretrained_weights.
- **crates/burn-train/src/metric/vision/lpips/alexnet.rs** — Rust source unit AlexNet feature extractor for LPIPS. Declares struct AlexFeatureExtractor, fn new, fn forward.
- **crates/burn-train/src/metric/vision/lpips/metric.rs** — Rust source unit LPIPS (Learned Perceptual Image Patch Similarity) metric module. LPIPS measures perceptual similarity between images using deep features. Supports VGG16, AlexNet, and SqueezeNet as backbone networks. Declares enum LpipsNet, struct LpipsConfig, fn init_pretrained, fn try_init_pretrained, fn init, enum Lpips, struct LpipsVgg, struct LpipsAlex.
- **crates/burn-train/src/metric/vision/lpips/mod.rs** — Rust source unit LPIPS (Learned Perceptual Image Patch Similarity) metric module. LPIPS measures perceptual similarity between images using deep features. Supports VGG16, AlexNet, and SqueezeNet as backbone networks.
- **crates/burn-train/src/metric/vision/lpips/squeezenet.rs** — Rust source unit SqueezeNet feature extractor for LPIPS. Declares struct FireModule, fn new, fn forward, struct SqueezeFeatureExtractor.
- **crates/burn-train/src/metric/vision/lpips/vgg.rs** — Rust source unit VGG16 feature extractor for LPIPS. Declares struct VggFeatureExtractor, fn new, fn forward.
- **crates/burn-train/src/metric/vision/lpips/weights.rs** — Rust source unit Pretrained weights loading for LPIPS. Declares fn get_lpips_weights_url, fn get_backbone_weights_url, fn load_pretrained_weights, fn try_load_pretrained_weights.
- **crates/burn-train/src/metric/vision/mod.rs** — Rust source unit
- **crates/burn-train/src/metric/vision/ms_ssim.rs** — Rust source unit Declares struct MsSsimInput, fn new, struct MsSsimMetricConfig, fn with_k1_k2, fn with_kernel_size, fn with_sigma, fn with_channels, fn with_betas.
- **crates/burn-train/src/metric/vision/psnr.rs** — Rust source unit Declares struct PsnrInput, fn new, struct PsnrMetricConfig, fn with_epsilon, struct PsnrMetric, fn with_name.
- **crates/burn-train/src/metric/vision/ssim.rs** — Rust source unit Declares struct SsimInput, fn new, struct SsimMetricConfig, fn with_k1_k2, fn with_kernel_size, fn with_sigma, struct SsimMetric, fn with_name.
- **crates/burn-train/src/metric/wer.rs** — Rust source unit Declares struct WordErrorRate, struct WerInput, fn new, fn with_pad_token.
- **crates/burn-train/src/renderer/base.rs** — Rust source unit Declares trait MetricsRendererTraining, trait MetricsRenderer, struct EvaluationName, fn new, fn as_str, trait MetricsRendererEvaluation, enum MetricState.
- **crates/burn-train/src/renderer/cli.rs** — Rust source unit Declares struct CliMetricsRenderer, fn new.
- **crates/burn-train/src/renderer/mod.rs** — Rust source unit Declares mod cli, mod tui, fn default_renderer.
- **crates/burn-train/src/renderer/tui/base.rs** — Rust source unit Declares struct MetricsView, fn render, enum TuiSplit, enum TuiGroup, struct TuiTag, fn color.
- **crates/burn-train/src/renderer/tui/controls.rs** — Rust source unit Declares struct ControlsView, fn render.
- **crates/burn-train/src/renderer/tui/full_history.rs** — Rust source unit Declares struct FullHistoryPlot, fn new, fn update_max_sample, fn push, fn datasets, fn bars.
- **crates/burn-train/src/renderer/tui/metric_numeric.rs** — Rust source unit Declares struct TabStripState, struct NumericMetricsState, enum PlotKind, fn register, fn push, fn update_progress_train, fn update_progress_valid, fn update_progress_test.
- **crates/burn-train/src/renderer/tui/metric_text.rs** — Rust source unit Declares struct TextHitState, struct TextMetricsState, enum TextEventOutcome, fn update, fn view, fn on_event, struct TextMetricView, fn render.
- **crates/burn-train/src/renderer/tui/mod.rs** — Rust source unit
- **crates/burn-train/src/renderer/tui/plot_utils.rs** — Rust source unit Declares struct PlotAxes, fn update_bounds.
- **crates/burn-train/src/renderer/tui/popup.rs** — Rust source unit Declares trait CallbackFn, struct Callback, fn new, enum PopupState, fn is_empty, fn on_event, fn view, struct PopupView.
- **crates/burn-train/src/renderer/tui/progress.rs** — Rust source unit Declares struct ProgressBarState, fn new, fn update_train, fn update_valid, fn update_test, fn view, struct ProgressBarView, fn render.
- **crates/burn-train/src/renderer/tui/recent_history.rs** — Rust source unit Declares struct RecentHistoryPlot, fn new, fn push, fn datasets.
- **crates/burn-train/src/renderer/tui/renderer.rs** — Rust source unit Declares type TerminalBackend, type TerminalFrame, struct TuiMetricsRendererWrapper, fn new, fn persistent.
- **crates/burn-train/src/renderer/tui/status.rs** — Rust source unit Declares struct StatusState, fn update_label, fn update_train, fn update_valid, fn update_test, fn update_counter, fn reset_counters, fn view.
- **crates/burn-train/tests/checkpoint.rs** — test source Integration tests for checkpoint saving/loading in a minimal supervised training loop. Representative tests: checkpoint_saves_bpk_files, checkpoint_resume_continues_training, checkpoint_restores_model_weights, file_metric_logger_creates_log_directories.
- **crates/burn-train/tests/common/mod.rs** — test source Declares struct ToyModel, fn new, struct DummyBatch, struct DummyBatcher, type ToyLearner, struct FrozenLayer, struct TwoLayerModel, fn make_dataloaders.
- **crates/burn-train/tests/gradient_accumulation.rs** — test source Representative tests: zero_accumulation_interval_is_rejected, multi_device_progress_retains_exhausted_loaders.
- **crates/burn-train/tests/interruption.rs** — test source Representative tests: a_stop_request_and_an_error_are_kept_apart, a_metric_error_stops_evaluation_and_is_reported_as_an_error, last_batch_metric_error_prevents_the_partial_update.
- **crates/burn-train/tests/module_lr_scheduler.rs** — test source Integration tests verifying that LrPolicyScheduler correctly freezes parameter groups. Representative tests: frozen_group_param_unchanged_after_training.
- **crates/burn-train/tests/optimizer_metrics.rs** — test source Representative tests: text_optimizer_metrics_follow_updates_and_reset_each_epoch.

### crates/burn-vision

- **crates/burn-vision/Cargo.toml** — Cargo package manifest for burn-vision: Vision processing operations for burn tensors
- **crates/burn-vision/README.md** — Documentation page. Burn Vision — > Computer vision operations for [Burn](https://github.com/tracel-ai/burn), with GPU acceleration where possible
- **crates/burn-vision/src/backends/cpu/base.rs** — Rust source unit Declares trait MinMax.
- **crates/burn-vision/src/backends/cpu/connected_components.rs** — Rust source unit Declares fn connected_components, fn connected_components_with_stats, trait Solver, struct UnionFind, trait StatsOp, fn max_labels.
- **crates/burn-vision/src/backends/cpu/connected_components/spaghetti/Spaghetti_center_line_forest_code.rs** — Rust source unit
- **crates/burn-vision/src/backends/cpu/connected_components/spaghetti/Spaghetti_first_line_forest_code.rs** — Rust source unit
- **crates/burn-vision/src/backends/cpu/connected_components/spaghetti/Spaghetti_forest_labels.rs** — Rust source unit Declares enum centerLabels, enum firstLabels, enum lastLabels, enum singleLabels.
- **crates/burn-vision/src/backends/cpu/connected_components/spaghetti/Spaghetti_last_line_forest_code.rs** — Rust source unit
- **crates/burn-vision/src/backends/cpu/connected_components/spaghetti/Spaghetti_single_line_forest_code.rs** — Rust source unit
- **crates/burn-vision/src/backends/cpu/connected_components/spaghetti/mod.rs** — Rust source unit Spaghetti algorithm for connected component labeling F. Bolelli, S. Allegretti, L. Baraldi, and C. Grana, "Spaghetti Labeling: Directed Acyclic Graphs for Block-Based Bonnected Components Labeling," Declares fn process.
- **crates/burn-vision/src/backends/cpu/connected_components/spaghetti_4c/Spaghetti4C_center_line_forest_code.rs** — Rust source unit
- **crates/burn-vision/src/backends/cpu/connected_components/spaghetti_4c/Spaghetti4C_first_line_forest_code.rs** — Rust source unit
- **crates/burn-vision/src/backends/cpu/connected_components/spaghetti_4c/Spaghetti4C_forest_labels.rs** — Rust source unit Declares enum centerLabels, enum firstLabels.
- **crates/burn-vision/src/backends/cpu/connected_components/spaghetti_4c/mod.rs** — Rust source unit Spaghetti algorithm for connected component labeling, modified for 4-connectivity using the 4-connected Rosenfeld mask. F. Bolelli, S. Allegretti, L. Baraldi, and C. Grana, Declares fn process.
- **crates/burn-vision/src/backends/cpu/median/autodiff.rs** — Rust source unit Declares fn median.
- **crates/burn-vision/src/backends/cpu/median/base.rs** — Rust source unit Declares fn try_median, fn coordinate.
- **crates/burn-vision/src/backends/cpu/median/histogram.rs** — Rust source unit Declares fn try_filter, fn try_integer.
- **crates/burn-vision/src/backends/cpu/median/mod.rs** — Rust source unit
- **crates/burn-vision/src/backends/cpu/median/network.rs** — Rust source unit Declares fn filter_3x3, fn filter_f64, fn filter_ord.
- **crates/burn-vision/src/backends/cpu/mod.rs** — Rust source unit Declares mod median.
- **crates/burn-vision/src/backends/cpu/morphology/filter.rs** — Rust source unit Declares trait MorphOperator, trait VecMorphOperator, struct MinOp, struct MaxOp, struct MorphRowFilter, fn new, fn apply, struct MorphRowVec.
- **crates/burn-vision/src/backends/cpu/morphology/filter_engine.rs** — Rust source unit Declares type RowFilter, type ColFilter, type Filter2D, enum Filter, struct FilterEngine, fn new, fn apply, fn start.
- **crates/burn-vision/src/backends/cpu/morphology/mod.rs** — Rust source unit Declares enum MorphOp, enum MorphKernel, fn morph, enum KernelShape, fn create_structuring_element.
- **crates/burn-vision/src/backends/cpu/nms.rs** — Rust source unit Declares fn nms.
- **crates/burn-vision/src/backends/cpu/ops.rs** — Rust source unit
- **crates/burn-vision/src/backends/cube/connected_components/hardware_accelerated.rs** — Rust source unit Hardware Accelerated 4-connected, adapted from A. Hennequin, L. Lacassagne, L. Cabaret, Q. Meunier, "A new Direct Connected Component Labeling and Analysis Algorithms for GPUs", Declares fn hardware_accelerated.
- **crates/burn-vision/src/backends/cube/connected_components/mod.rs** — Rust source unit Declares fn stats_from_opts.
- **crates/burn-vision/src/backends/cube/connected_components/prefix_sum.rs** — Rust source unit Declares fn prefix_sum.
- **crates/burn-vision/src/backends/cube/mod.rs** — Rust source unit
- **crates/burn-vision/src/backends/cube/ops.rs** — Rust source unit
- **crates/burn-vision/src/backends/mod.rs** — Rust source unit Declares mod cpu.
- **crates/burn-vision/src/base.rs** — Rust source unit Declares struct Size, struct Point.
- **crates/burn-vision/src/color.rs** — Rust source unit Declares trait ColorConversion.
- **crates/burn-vision/src/filter.rs** — Rust source unit Declares fn filter2d, struct BoxBlurConfig, fn init, struct BoxBlur, fn with_seed, fn to_device, fn apply, fn forward.
- **crates/burn-vision/src/filter/median_tests.rs** — test source Representative tests: median_replicates_edges_and_selects_upper_even_rank_per_plane, median_handles_views_and_vector_tails, median_preserves_float_total_order_and_payloads, median_handles_exact_rgb8_levels_and_rejects_approximate_levels.
- **crates/burn-vision/src/lib.rs** — crate entry point and exports Vision ops for burn, with GPU acceleration where possible. No execution backend is enabled by default. Select `flex`, `wgpu`, or another backend feature on this crate. When configuring through `burn`, enable both Declares mod backends, mod utils, mod loss.
- **crates/burn-vision/src/loss/gram_matrix/gram_matrix_loss.rs** — Rust source unit Declares struct GramMatrixLossConfig, fn init, struct GramMatrixLoss, fn forward, fn forward_no_reduction.
- **crates/burn-vision/src/loss/gram_matrix/mod.rs** — Rust source unit
- **crates/burn-vision/src/loss/gram_matrix/vgg19.rs** — Rust source unit Declares struct Vgg19, fn new, fn forward.
- **crates/burn-vision/src/loss/gram_matrix/weights.rs** — Rust source unit Declares fn load_vgg19_weights.
- **crates/burn-vision/src/loss/mod.rs** — Rust source unit
- **crates/burn-vision/src/ops/base.rs** — operation implementation Declares enum Connectivity, struct ConnectedStatsOptions, struct MorphOptions, enum BorderType, struct ConnectedStats, struct ConnectedStatsPrimitive, fn none, fn all.
- **crates/burn-vision/src/ops/mod.rs** — operation implementation
- **crates/burn-vision/src/tensor.rs** — Rust source unit Declares trait ConnectedComponents, trait Morphology, trait Nms.
- **crates/burn-vision/src/transform/mod.rs** — Rust source unit
- **crates/burn-vision/src/transform/transform2d.rs** — Rust source unit Declares struct Transform2D, fn transform, fn with_padding_mode, fn composed, fn identity, fn rotation, fn scale, fn translation.
- **crates/burn-vision/src/utils/mod.rs** — Rust source unit
- **crates/burn-vision/src/utils/save.rs** — Rust source unit Utilities for saving tensors as images Declares struct TensorDisplayOptions, enum ImageDimOrder, enum ColorDisplayOpts, enum BatchDisplayOpts, fn save_tensor_as_image.
- **crates/burn-vision/tests/common/mod.rs** — test source Declares type TestDevice, type TestTensorInt, type TestTensorBool, fn test_image, fn save_test_image.
- **crates/burn-vision/tests/connected_components.rs** — test source Representative tests: should_support_8_connectivity, should_support_8_connectivity_with_stats, should_support_4_connectivity, should_support_4_connectivity_with_stats.
- **crates/burn-vision/tests/images/morphology/Base_1.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Base_2.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_1_3x5_Cross.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_1_3x5_Rect.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_1_5x5_Cross.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_1_5x5_Ellipse.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_1_5x5_Rect.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_2_3x5_Cross.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_2_3x5_Rect.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_2_5x7_Cross_ANCHOR_BORDER_REPLICATE.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_2_5x7_Rect_ANCHOR.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_2_7x7_Cross_BORDER_REFLECT.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_2_7x7_Cross_BORDER_REFLECT101.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_2_7x7_Cross_BORDER_REPLICATE.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_2_7x7_Rect_BORDER_REFLECT.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_2_7x7_Rect_BORDER_REFLECT101.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Dilate_2_7x7_Rect_BORDER_REPLICATE.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Erode_1_5x5_Cross.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Erode_1_5x5_Ellipse.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/images/morphology/Erode_1_5x5_Rect.png** — Binary/resource asset (.png) stored under crates/burn-vision/tests/images/morphology; consumed by its surrounding docs, tests or examples.
- **crates/burn-vision/tests/median_dtype.rs** — test source Representative tests: median_preserves_explicit_dtypes_with_different_device_defaults.
- **crates/burn-vision/tests/morphology.rs** — test source Representative tests: should_support_dilate_luma, should_support_dilate_luma_cross, should_support_dilate_luma_ellipse, should_support_dilate_luma_non_square_rect.
- **crates/burn-vision/tests/nms.rs** — test source Representative tests: should_suppress_non_maximum, should_keep_disjoint_boxes, should_apply_score_threshold, should_apply_iou_threshold.

### crates/burn-wgpu

- **crates/burn-wgpu/Cargo.toml** — Cargo package manifest for burn-wgpu: WGPU backend for the Burn framework
- **crates/burn-wgpu/LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **crates/burn-wgpu/LICENSE-MIT** — License text governing use and redistribution of this repository.
- **crates/burn-wgpu/README.md** — Documentation page. Burn WGPU Backend — [Burn](https://github.com/tracel-ai/burn) WGPU backend
- **crates/burn-wgpu/src/lib.rs** — crate entry point and exports The [wgpu](https://github.com/gfx-rs/wgpu) runtime for [Burn](https://github.com/tracel-ai/burn)'s CubeCL backend: Vulkan, Metal, DirectX 12, OpenGL and WebGPU through one API. Applications enable Burn's `wgpu` feature and create a device with `Device::wgpu(..)`, which Declares mod graphics, type Wgpu, type Vulkan, type WebGpu, type Metal.

### crates/pytorch-reader

- **crates/pytorch-reader/Cargo.toml** — Cargo package manifest for pytorch-reader: Reader for PyTorch checkpoint files (.pt/.pth) that depends on neither PyTorch nor Burn
- **crates/pytorch-reader/README.md** — Documentation page. pytorch-reader — Read PyTorch checkpoint files (`.pt`, `.pth`) without PyTorch or Burn.
- **crates/pytorch-reader/src/lib.rs** — crate entry point and exports Read PyTorch checkpoint files (`.pt`, `.pth`) without PyTorch or Burn. A checkpoint is a pickle describing the saved object, with each tensor's bytes kept in a separate storage inside the same container. [`PytorchReader`] parses the pickle and hands Declares mod nested, const MAX_PICKLE_SIZE, const MAX_TENSOR_SIZE.
- **crates/pytorch-reader/src/nested/adapter.rs** — Rust source unit Declares trait BurnModuleAdapter, struct DefaultAdapter.
- **crates/pytorch-reader/src/nested/data.rs** — Rust source unit Declares enum NestedValue, fn as_map, fn as_bool, fn as_string, fn as_f32, fn as_f64, fn as_i16, fn as_i32.
- **crates/pytorch-reader/src/nested/de.rs** — Rust source unit Declares struct Deserializer, fn new, struct DefaultSeqAccess, struct DefaultMapAccess.
- **crates/pytorch-reader/src/nested/error.rs** — Rust source unit Declares enum Error.
- **crates/pytorch-reader/src/nested/mod.rs** — Rust source unit Serde-based deserialization of nested values, which is how [`PytorchReader::load_config`](crate::PytorchReader::load_config) turns the non-tensor part of a checkpoint into a typed value. Declares mod adapter, mod data, mod de, mod error.
- **crates/pytorch-reader/src/pickle_reader.rs** — Rust source unit Just enough pickle support to read PyTorch checkpoints. This implementation started from the candle project's pickle loader and has since been reworked around lazy tensor data, every pickle protocol a Python 3 writer emits, and a Declares enum PickleError, enum OpCode, struct StorageRef, enum Object, fn python_type_name, enum PersistentIds, fn read_pickle, fn storage_type_to_dtype.
- **crates/pytorch-reader/src/reader.rs** — Rust source unit Format detection and container loading behind [`PytorchReader`]. The containers and their layouts are described in the crate docs. Declares enum PytorchError, struct PytorchMetadata, fn is_modern_format, fn is_legacy_format, enum FileFormat, enum ByteOrder, struct PytorchReader, fn new.
- **crates/pytorch-reader/src/storage.rs** — Rust source unit Where tensor bytes come from once a pickle has been parsed. Every PyTorch container keeps tensor metadata (a pickle) apart from the storages holding the raw bytes (little-endian in every file this reader accepts). A [`StorageSource`] maps Declares enum StorageSource, fn read, fn declare, fn read_exact_len, struct ZipSource, enum Backing, fn open, fn data_size.
- **crates/pytorch-reader/src/tensor.rs** — Rust source unit What the reader produces for each tensor in a checkpoint. Declares enum DType, fn size, struct Tensor, fn new, fn with_transposed, fn dtype, fn shape, fn num_elements.
- **crates/pytorch-reader/src/tests/create_full_model.py** — Tracked .py file under crates/pytorch-reader/src/tests; supports the crate, example, documentation or repository tooling in that directory.
- **crates/pytorch-reader/src/tests/create_legacy_with_offsets.py** — Tracked .py file under crates/pytorch-reader/src/tests; supports the crate, example, documentation or repository tooling in that directory.
- **crates/pytorch-reader/src/tests/create_protocol4.py** — Tracked .py file under crates/pytorch-reader/src/tests; supports the crate, example, documentation or repository tooling in that directory.
- **crates/pytorch-reader/src/tests/create_tar_format.py** — Tracked .py file under crates/pytorch-reader/src/tests; supports the crate, example, documentation or repository tooling in that directory.
- **crates/pytorch-reader/src/tests/mod.rs** — test source Tests for PyTorch file reader functionality Floating-point comparison tolerances: - F16/BF16: 1e-2 (~3 decimal digits precision) Declares fn test_data_path, fn read_as. Representative tests: test_float32_tensor, test_float64_tensor, test_int64_tensor, test_int32_tensor.
- **crates/pytorch-reader/src/tests/simple_legacy.py** — Tracked .py file under crates/pytorch-reader/src/tests; supports the crate, example, documentation or repository tooling in that directory.
- **crates/pytorch-reader/src/tests/test_data.py** — Tracked .py file under crates/pytorch-reader/src/tests; supports the crate, example, documentation or repository tooling in that directory.
- **crates/pytorch-reader/src/tests/test_data/bfloat16.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/big_endian.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/bool.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/broken.pt** — Tracked .pt file under crates/pytorch-reader/src/tests/test_data; supports the crate, example, documentation or repository tooling in that directory.
- **crates/pytorch-reader/src/tests/test_data/buffers.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/checkpoint.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/complex_structure.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/empty.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/extreme_values.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/float16.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/float32.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/float64.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/full_model.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/full_model_checkpoint.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/full_model_state_dict.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/int16.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/int32.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/int64.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/int8.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/large_shape.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/legacy_shared_storage.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/legacy_uncloned_views.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/legacy_with_offsets.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/mixed_types.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/nested_dict.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/no_crc32.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/non_contiguous.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/parameter.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/protocol4.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/scalar.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/simple_legacy.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/special_values.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/state_dict.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/tar_2d_tensor.tar** — Binary/resource asset (.tar) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/tar_float32.tar** — Binary/resource asset (.tar) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/tar_float64.tar** — Binary/resource asset (.tar) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/tar_int64.tar** — Binary/resource asset (.tar) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/tar_multi_dtype.tar** — Binary/resource asset (.tar) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/tar_storage_view.tar** — Binary/resource asset (.tar) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/tar_weight_bias.tar** — Binary/resource asset (.tar) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/tensor_2d.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/tensor_3d.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/tensor_4d.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/src/tests/test_data/uint8.pt** — Binary/resource asset (.pt) stored under crates/pytorch-reader/src/tests/test_data; consumed by its surrounding docs, tests or examples.
- **crates/pytorch-reader/tests/nested_de_miri.rs** — test source Regression test for the former unsound visitor cloning in `pytorch_reader::nested::de`. The former `Deserializer::deserialize_enum` implementation cloned the Representative tests: deserialize_enum_with_non_zst_visitor_is_not_unsound.
- **crates/pytorch-reader/tests/nested_de_robustness.rs** — test source Regression tests for the previously-panicking and previously-lenient paths in `pytorch_reader::nested::de`. These used to abort the process via `unimplemented!()`: Representative tests: u32_field_deserializes_without_panicking, i8_field_deserializes_without_panicking, untagged_enum_deserializes_numeric_variant, untagged_enum_deserializes_string_variant.

### docs

- **docs/katex-header.html** — Tracked .html file under docs; supports the crate, example, documentation or repository tooling in that directory.

### examples/custom-csv-dataset

- **examples/custom-csv-dataset/.gitignore** — Git ignore rules for local build products and workspace-generated files.
- **examples/custom-csv-dataset/Cargo.toml** — Cargo package manifest for custom-csv-dataset: Example implementation for loading a custom CSV dataset from disk
- **examples/custom-csv-dataset/README.md** — Documentation page. Custom CSV Dataset — This example demonstrates two ways to load a CSV dataset and implement the `Dataset` trait. For this example, we use the [diabetes dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) (original [source](https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html)), which contains 442 patie
- **examples/custom-csv-dataset/examples/custom-csv-dataset.rs** — Rust source unit
- **examples/custom-csv-dataset/examples/dataframe-dataset.rs** — Rust source unit
- **examples/custom-csv-dataset/src/dataframe_dataset.rs** — Rust source unit Declares struct DiabetesDataframeDataset, fn new.
- **examples/custom-csv-dataset/src/dataset.rs** — Rust source unit Declares struct DiabetesDataset, fn new.
- **examples/custom-csv-dataset/src/diabetes_patient.rs** — Rust source unit Declares struct DiabetesPatient.
- **examples/custom-csv-dataset/src/lib.rs** — crate entry point and exports Declares mod dataframe_dataset, mod dataset, mod diabetes_patient, mod utils.
- **examples/custom-csv-dataset/src/utils.rs** — Rust source unit Declares fn download_csv_if_missing.

### examples/custom-cubecl-kernel

- **examples/custom-cubecl-kernel/Cargo.toml** — Cargo package manifest for custom-cubecl-kernel: defines crate metadata, features and dependencies
- **examples/custom-cubecl-kernel/examples/custom-cubecl-kernel.rs** — Rust source unit
- **examples/custom-cubecl-kernel/src/backward.rs** — Rust source unit
- **examples/custom-cubecl-kernel/src/forward.rs** — Rust source unit
- **examples/custom-cubecl-kernel/src/kernel.rs** — Rust source unit Declares fn fused_matmul_add_relu_kernel.
- **examples/custom-cubecl-kernel/src/lib.rs** — crate entry point and exports Declares trait Backend, fn matmul_add_relu_custom, fn matmul_add_relu_reference.

### examples/custom-image-dataset

- **examples/custom-image-dataset/.gitignore** — Git ignore rules for local build products and workspace-generated files.
- **examples/custom-image-dataset/Cargo.toml** — Cargo package manifest for custom-image-dataset: Example implementation for loading a custom image dataset from disk
- **examples/custom-image-dataset/README.md** — Documentation page. Training on a Custom Image Dataset — In this example, a [simple CNN](src/model.rs) model is trained from scratch on the
- **examples/custom-image-dataset/examples/custom-image-dataset.rs** — Rust source unit
- **examples/custom-image-dataset/src/data.rs** — Rust source unit Declares struct Normalizer, fn new, fn normalize, fn to_device, struct ClassificationBatcher, struct ClassificationBatch.
- **examples/custom-image-dataset/src/dataset.rs** — Rust source unit Declares trait CIFAR10Loader.
- **examples/custom-image-dataset/src/inference.rs** — Rust source unit Declares fn infer.
- **examples/custom-image-dataset/src/lib.rs** — crate entry point and exports Declares mod data, mod dataset, mod model, mod training.
- **examples/custom-image-dataset/src/model.rs** — Rust source unit Declares struct Cnn, fn new, fn forward.
- **examples/custom-image-dataset/src/training.rs** — Rust source unit Declares fn forward_classification, struct TrainingConfig, fn train.

### examples/custom-learning-strategy

- **examples/custom-learning-strategy/Cargo.toml** — Cargo package manifest for custom-learning-strategy: defines crate metadata, features and dependencies
- **examples/custom-learning-strategy/examples/custom-learning-strategy.rs** — Rust source unit
- **examples/custom-learning-strategy/src/lib.rs** — crate entry point and exports Declares mod model, mod training.
- **examples/custom-learning-strategy/src/model.rs** — Rust source unit Declares struct Model, struct ModelConfig, fn init, fn forward, fn forward_classification.
- **examples/custom-learning-strategy/src/training.rs** — Rust source unit Declares struct MnistTrainingConfig, fn run, fn new.

### examples/custom-renderer

- **examples/custom-renderer/Cargo.toml** — Cargo package manifest for custom-renderer: Example of how to render training progress outside of the tui
- **examples/custom-renderer/examples/custom-renderer.rs** — Rust source unit
- **examples/custom-renderer/src/lib.rs** — crate entry point and exports Declares struct MnistTrainingConfig, fn run.

### examples/custom-training-loop

- **examples/custom-training-loop/Cargo.toml** — Cargo package manifest for custom-training-loop: defines crate metadata, features and dependencies
- **examples/custom-training-loop/examples/custom-training-loop.rs** — Rust source unit
- **examples/custom-training-loop/src/lib.rs** — crate entry point and exports Declares struct MnistTrainingConfig, fn run.

### examples/custom-wgpu-kernel

- **examples/custom-wgpu-kernel/Cargo.toml** — Cargo package manifest for custom-wgpu-kernel: defines crate metadata, features and dependencies
- **examples/custom-wgpu-kernel/examples/custom-wgpu-kernel.rs** — Rust source unit
- **examples/custom-wgpu-kernel/src/backward.rs** — Rust source unit
- **examples/custom-wgpu-kernel/src/forward.rs** — Rust source unit
- **examples/custom-wgpu-kernel/src/kernel.wgsl** — Tracked .wgsl file under examples/custom-wgpu-kernel/src; supports the crate, example, documentation or repository tooling in that directory.
- **examples/custom-wgpu-kernel/src/lib.rs** — crate entry point and exports Declares trait Backend, fn matmul_add_relu_custom, fn matmul_add_relu_reference.

### examples/dqn-agent

- **examples/dqn-agent/Cargo.toml** — Cargo package manifest for dqn-agent: defines crate metadata, features and dependencies
- **examples/dqn-agent/burn.toml** — Tracked .toml file under examples/dqn-agent; supports the crate, example, documentation or repository tooling in that directory.
- **examples/dqn-agent/examples/dqn-agent.rs** — Rust source unit
- **examples/dqn-agent/src/agent.rs** — Rust source unit Declares trait DiscreteActionModel, struct MlpNetConfig, struct MlpNet, fn new, struct ObservationTensor, struct DqnAgentConfig, trait TargetModel, struct DqnState.
- **examples/dqn-agent/src/env.rs** — Rust source unit Declares struct CartPoleAction, struct CartPoleState, struct CartPoleWrapper, fn new.
- **examples/dqn-agent/src/lib.rs** — crate entry point and exports Declares mod agent, mod env, mod training, mod utils.
- **examples/dqn-agent/src/training.rs** — Rust source unit Declares fn run.
- **examples/dqn-agent/src/utils.rs** — Rust source unit Declares fn create_lin_layers, fn soft_update_linear, struct EpsilonGreedyPolicyOutput, struct EpsilonGreedyPolicyState, struct EpsilonGreedyPolicy, fn new, fn inner_policy, fn set_inner_policy.

### examples/guide

- **examples/guide/Cargo.toml** — Cargo package manifest for guide: defines crate metadata, features and dependencies
- **examples/guide/README.md** — Documentation page. Basic Workflow: From Training to Inference — This example corresponds to the [book's guide](https://burn.dev/books/burn/basic-workflow/).
- **examples/guide/examples/guide.rs** — Rust source unit
- **examples/guide/src/bin/infer.rs** — Rust source unit
- **examples/guide/src/bin/print.rs** — Rust source unit
- **examples/guide/src/bin/train.rs** — Rust source unit
- **examples/guide/src/data.rs** — Rust source unit Declares struct MnistBatcher, struct MnistBatch.
- **examples/guide/src/inference.rs** — Rust source unit Declares fn infer.
- **examples/guide/src/lib.rs** — crate entry point and exports Declares mod data, mod inference, mod model, mod training.
- **examples/guide/src/model.rs** — Rust source unit Declares struct Model, struct ModelConfig, fn init, fn forward.
- **examples/guide/src/training.rs** — Rust source unit Declares fn forward_classification, struct TrainingConfig, fn train.

### examples/import-model-weights

- **examples/import-model-weights/Cargo.toml** — Cargo package manifest for import-model-weights: defines crate metadata, features and dependencies
- **examples/import-model-weights/README.md** — Documentation page. Import Model Weights — This crate provides examples for importing model weights from different formats to Burn.
- **examples/import-model-weights/src/bin/burnpack.rs** — Rust source unit Declares fn main.
- **examples/import-model-weights/src/bin/convert.rs** — Rust source unit Declares fn main.
- **examples/import-model-weights/src/bin/pytorch.rs** — Rust source unit Declares fn main.
- **examples/import-model-weights/src/bin/safetensors.rs** — Rust source unit Declares fn main.
- **examples/import-model-weights/src/inference.rs** — Rust source unit Declares fn infer.
- **examples/import-model-weights/src/lib.rs** — crate entry point and exports Declares mod inference, mod model.
- **examples/import-model-weights/src/model.rs** — Rust source unit Declares struct Model, fn init, fn forward.
- **examples/import-model-weights/weights/mnist.pt** — Binary/resource asset (.pt) stored under examples/import-model-weights/weights; consumed by its surrounding docs, tests or examples.
- **examples/import-model-weights/weights/mnist.safetensors** — Binary/resource asset (.safetensors) stored under examples/import-model-weights/weights; consumed by its surrounding docs, tests or examples.
- **examples/import-model-weights/weights/mnist_train_export.py** — Tracked .py file under examples/import-model-weights/weights; supports the crate, example, documentation or repository tooling in that directory.

### examples/layer-parallelism-text

- **examples/layer-parallelism-text/Cargo.toml** — Cargo package manifest for layer-parallelism-text: defines crate metadata, features and dependencies
- **examples/layer-parallelism-text/README.md** — Documentation page. Layer Parallelism on Text Classification — Splits the transformer the `text-classification` example trains on AG News by whole layers, one
- **examples/layer-parallelism-text/examples/layer-parallelism-finetune.rs** — Rust source unit
- **examples/layer-parallelism-text/examples/layer-parallelism-infer.rs** — Rust source unit
- **examples/layer-parallelism-text/src/devices.rs** — Rust source unit Declares fn available, fn trainable.
- **examples/layer-parallelism-text/src/finetune.rs** — Rust source unit Declares fn finetune.
- **examples/layer-parallelism-text/src/inference.rs** — Rust source unit Declares fn infer, fn correct_count.
- **examples/layer-parallelism-text/src/layered.rs** — Rust source unit Declares struct LayeredClassifier, fn new, fn remap_from_single_device, fn print_placement, struct Tokens, struct Encoded, struct Embeddings, struct EncoderLayer.
- **examples/layer-parallelism-text/src/lib.rs** — crate entry point and exports Declares mod devices, mod finetune, mod inference, mod layered, const AG_NEWS_ARTIFACTS, fn artifact_dir.

### examples/mnist

- **examples/mnist/Cargo.toml** — Cargo package manifest for mnist: defines crate metadata, features and dependencies
- **examples/mnist/README.md** — Documentation page. MNIST — The example is showing you how to:
- **examples/mnist/examples/mnist.rs** — Rust source unit
- **examples/mnist/src/data.rs** — Rust source unit Declares struct MnistBatcher, struct MnistBatch, enum Transform, struct MnistMapper, fn transform, fn translate, fn shear, fn scale.
- **examples/mnist/src/lib.rs** — crate entry point and exports Declares mod data, mod model, mod training.
- **examples/mnist/src/model.rs** — Rust source unit Declares struct Model, fn new, fn forward, fn forward_classification, struct ConvBlock.
- **examples/mnist/src/training.rs** — Rust source unit Declares static ARTIFACT_DIR, struct MnistTrainingConfig, fn run, fn many, fn prepare, fn compose.

### examples/mnist-inference-web

- **examples/mnist-inference-web/Cargo.toml** — Cargo package manifest for mnist-inference-web: defines crate metadata, features and dependencies
- **examples/mnist-inference-web/README.md** — Documentation page. MNIST Inference on Web — [![Live Demo](https://img.shields.io/badge/live-demo-brightgreen)](https://burn.dev/demo)
- **examples/mnist-inference-web/build-for-web.sh** — Tracked .sh file under examples/mnist-inference-web; supports the crate, example, documentation or repository tooling in that directory.
- **examples/mnist-inference-web/index.html** — Tracked .html file under examples/mnist-inference-web; supports the crate, example, documentation or repository tooling in that directory.
- **examples/mnist-inference-web/index.js** — Tracked .js file under examples/mnist-inference-web; supports the crate, example, documentation or repository tooling in that directory.
- **examples/mnist-inference-web/inference-worker.js** — Tracked .js file under examples/mnist-inference-web; supports the crate, example, documentation or repository tooling in that directory.
- **examples/mnist-inference-web/model.bpk** — Binary/resource asset (.bpk) stored under examples/mnist-inference-web; consumed by its surrounding docs, tests or examples.
- **examples/mnist-inference-web/run-server.sh** — Tracked .sh file under examples/mnist-inference-web; supports the crate, example, documentation or repository tooling in that directory.
- **examples/mnist-inference-web/src/lib.rs** — crate entry point and exports Declares mod model, mod state, mod web.
- **examples/mnist-inference-web/src/model.rs** — Rust source unit Declares struct Model, fn new, fn forward, struct ConvBlock.
- **examples/mnist-inference-web/src/state.rs** — Rust source unit Declares fn build_and_load_model.
- **examples/mnist-inference-web/src/web.rs** — Rust source unit Declares fn start, struct Mnist, fn new, fn inference.

### examples/modern-lstm

- **examples/modern-lstm/Cargo.toml** — Cargo package manifest for modern-lstm: defines crate metadata, features and dependencies
- **examples/modern-lstm/README.md** — Documentation page. Advanced LSTM Implementation with Burn — A more advanced implementation of Long Short-Term Memory (LSTM) networks in Burn with combined
- **examples/modern-lstm/examples/lstm-infer.rs** — Rust source unit Declares fn launch, fn run.
- **examples/modern-lstm/examples/lstm-train.rs** — Rust source unit Declares fn launch, fn run.
- **examples/modern-lstm/src/dataset.rs** — Rust source unit Declares const NUM_SEQUENCES, const SEQ_LENGTH, const NOISE_LEVEL, const RANDOM_SEED, struct SequenceDatasetItem, fn new, struct SequenceDataset, struct SequenceBatcher.
- **examples/modern-lstm/src/inference.rs** — Rust source unit Declares fn infer.
- **examples/modern-lstm/src/lib.rs** — crate entry point and exports Declares mod dataset, mod inference, mod model, mod training.
- **examples/modern-lstm/src/model.rs** — Rust source unit Declares struct LstmCell, struct LstmCellConfig, fn init, fn forward, fn init_state, struct StackedLstm, struct StackedLstmConfig, struct LstmNetwork.
- **examples/modern-lstm/src/training.rs** — Rust source unit Declares struct TrainingConfig, fn train.

### examples/notebook

- **examples/notebook/README.md** — Documentation page. Jupyter Notebook Examples with Burn — This directory includes Jupyter Notebook examples showcasing the usage of the Burn deep learning
- **examples/notebook/autodiff.ipynb** — Tracked .ipynb file under examples/notebook; supports the crate, example, documentation or repository tooling in that directory.
- **examples/notebook/basic-tensor-op.ipynb** — Tracked .ipynb file under examples/notebook; supports the crate, example, documentation or repository tooling in that directory.

### examples/p2p-remote-training

- **examples/p2p-remote-training/Cargo.toml** — Cargo package manifest for p2p-remote-training: P2P distributed training via Iroh transport with topic-based discovery
- **examples/p2p-remote-training/examples/p2p-remote-training.rs** — Rust source unit
- **examples/p2p-remote-training/src/lib.rs** — crate entry point and exports Declares fn run_server, fn run_client.

### examples/remote-inference-web

- **examples/remote-inference-web/Cargo.toml** — Cargo package manifest for remote-inference-web: Run a Burn model in the browser with computation executed on a remote Iroh GPU peer
- **examples/remote-inference-web/README.md** — Documentation page. Remote MNIST Inference on the Web — This example runs a Burn model **in the browser** while executing every tensor operation on a
- **examples/remote-inference-web/build-for-web.sh** — Tracked .sh file under examples/remote-inference-web; supports the crate, example, documentation or repository tooling in that directory.
- **examples/remote-inference-web/index.html** — Tracked .html file under examples/remote-inference-web; supports the crate, example, documentation or repository tooling in that directory.
- **examples/remote-inference-web/index.js** — Tracked .js file under examples/remote-inference-web; supports the crate, example, documentation or repository tooling in that directory.
- **examples/remote-inference-web/model.bpk** — Binary/resource asset (.bpk) stored under examples/remote-inference-web; consumed by its surrounding docs, tests or examples.
- **examples/remote-inference-web/run-server.sh** — Tracked .sh file under examples/remote-inference-web; supports the crate, example, documentation or repository tooling in that directory.
- **examples/remote-inference-web/src/lib.rs** — crate entry point and exports Declares mod model, mod web.
- **examples/remote-inference-web/src/model.rs** — Rust source unit Declares struct Model, fn new, fn forward, struct ConvBlock.
- **examples/remote-inference-web/src/web.rs** — Rust source unit Browser entry point: a MNIST classifier whose tensor operations run on a remote Iroh compute peer. The model is defined client-side, but every op executes on the peer; only the input and output probabilities cross the wire. Declares fn start, struct RemoteMnist, fn connect, fn inference.

### examples/remote-mnist

- **examples/remote-mnist/Cargo.toml** — Cargo package manifest for remote-mnist: Train and run the MNIST model on another machine's GPU through the remote backend
- **examples/remote-mnist/README.md** — Documentation page. Remote MNIST — Train the [MNIST example](../mnist)'s model on a GPU in another machine, then run inference with it
- **examples/remote-mnist/examples/remote-mnist.rs** — Rust source unit
- **examples/remote-mnist/src/inference.rs** — Rust source unit Declares fn infer.
- **examples/remote-mnist/src/lib.rs** — crate entry point and exports Declares mod inference.

### examples/server

- **examples/server/Cargo.toml** — Cargo package manifest for server: defines crate metadata, features and dependencies
- **examples/server/burn.toml** — Tracked .toml file under examples/server; supports the crate, example, documentation or repository tooling in that directory.
- **examples/server/examples/server.rs** — Rust source unit
- **examples/server/src/lib.rs** — crate entry point and exports Declares fn start, fn iroh_transport.

### examples/simple-regression

- **examples/simple-regression/Cargo.toml** — Cargo package manifest for simple-regression: defines crate metadata, features and dependencies
- **examples/simple-regression/README.md** — Documentation page. Regression — The example shows you how to:
- **examples/simple-regression/examples/regression.rs** — Rust source unit Declares fn run.
- **examples/simple-regression/src/dataset.rs** — Rust source unit Declares const NUM_FEATURES, struct HousingDistrictItem, struct HousingDataset, fn train, fn validation, fn test, fn new, struct Normalizer.
- **examples/simple-regression/src/inference.rs** — Rust source unit Declares fn infer.
- **examples/simple-regression/src/lib.rs** — crate entry point and exports Declares mod dataset, mod inference, mod model, mod training.
- **examples/simple-regression/src/model.rs** — Rust source unit Declares struct RegressionModel, struct RegressionModelConfig, fn init, fn forward, fn forward_step.
- **examples/simple-regression/src/training.rs** — Rust source unit Declares struct ExpConfig, fn run.

### examples/text-classification

- **examples/text-classification/Cargo.toml** — Cargo package manifest for text-classification: defines crate metadata, features and dependencies
- **examples/text-classification/README.md** — Documentation page. Text Classification — This project provides an example implementation for training and inferencing text classification
- **examples/text-classification/burn.toml** — Tracked .toml file under examples/text-classification; supports the crate, example, documentation or repository tooling in that directory.
- **examples/text-classification/examples/ag-news-finetune.rs** — Rust source unit Declares fn launch_multi, fn launch_single, fn launch, fn run.
- **examples/text-classification/examples/ag-news-infer.rs** — Rust source unit Declares fn launch, fn run.
- **examples/text-classification/examples/ag-news-train.rs** — Rust source unit Declares fn launch_multi, fn launch_single, fn launch, fn run.
- **examples/text-classification/examples/db-pedia-infer.rs** — Rust source unit Declares fn launch, fn run.
- **examples/text-classification/examples/db-pedia-train.rs** — Rust source unit Declares fn launch, fn launch_single, fn launch_multi, fn run.
- **examples/text-classification/examples/profile.rs** — Rust source unit Measure where the AG News classifier's inference spends its device time, and print the report. ```sh Declares fn run.
- **examples/text-classification/src/data/batcher.rs** — Rust source unit Declares struct TextClassificationBatcher, struct TextClassificationTrainingBatch, struct TextClassificationInferenceBatch.
- **examples/text-classification/src/data/dataset.rs** — Rust source unit Declares struct TextClassificationItem, trait TextClassificationDataset, struct AgNewsItem, struct AgNewsDataset, fn train, fn test, fn new, struct DbPediaItem.
- **examples/text-classification/src/data/mod.rs** — Rust source unit
- **examples/text-classification/src/data/tokenizer.rs** — Rust source unit Declares trait Tokenizer, struct BertCasedTokenizer.
- **examples/text-classification/src/finetune.rs** — Rust source unit Declares fn lora_finetuning.
- **examples/text-classification/src/inference.rs** — Rust source unit Declares fn infer.
- **examples/text-classification/src/lib.rs** — crate entry point and exports Declares mod data, mod finetune, mod inference, mod model, mod training.
- **examples/text-classification/src/model.rs** — Rust source unit Declares struct TextClassificationModelConfig, struct TextClassificationModel, fn init, fn forward, fn infer, fn reset_head.
- **examples/text-classification/src/training.rs** — Rust source unit Declares struct ExperimentConfig, fn create_artifact_dir, fn train.

### examples/text-generation

- **examples/text-generation/Cargo.toml** — Cargo package manifest for text-generation: defines crate metadata, features and dependencies
- **examples/text-generation/README.md** — Documentation page. Text Generation — > **Note**
- **examples/text-generation/burn.toml** — Tracked .toml file under examples/text-generation; supports the crate, example, documentation or repository tooling in that directory.
- **examples/text-generation/examples/text-generation.rs** — Rust source unit Declares fn launch, fn run.
- **examples/text-generation/src/data/batcher.rs** — Rust source unit Declares struct TextGenerationBatcher, struct TextGenerationBatch, struct TrainingTextGenerationBatch.
- **examples/text-generation/src/data/dataset.rs** — Rust source unit Declares struct TextGenerationItem, struct DbPediaItem, struct DbPediaDataset, fn train, fn test, fn new.
- **examples/text-generation/src/data/mod.rs** — Rust source unit
- **examples/text-generation/src/data/tokenizer.rs** — Rust source unit Declares trait Tokenizer, struct Gpt2Tokenizer.
- **examples/text-generation/src/lib.rs** — crate entry point and exports Declares mod training.
- **examples/text-generation/src/model.rs** — Rust source unit Declares struct TextGenerationModelConfig, struct TextGenerationModel, fn init, fn forward_training.
- **examples/text-generation/src/training.rs** — Rust source unit Declares struct ExperimentConfig, fn train.

### examples/wgan

- **examples/wgan/Cargo.toml** — Cargo package manifest for wgan: defines crate metadata, features and dependencies
- **examples/wgan/README.md** — Documentation page. Wasserstein Generative Adversarial Network — A burn implementation of an example WGAN model to generate MNIST digits inspired by
- **examples/wgan/examples/wgan-generate.rs** — Rust source unit Declares fn launch, fn run.
- **examples/wgan/examples/wgan-mnist.rs** — Rust source unit Declares fn launch, fn run.
- **examples/wgan/src/dataset.rs** — Rust source unit Declares struct MnistBatcher, struct MnistBatch.
- **examples/wgan/src/infer.rs** — Rust source unit Declares fn generate.
- **examples/wgan/src/lib.rs** — crate entry point and exports Declares mod dataset, mod infer, mod model, mod training.
- **examples/wgan/src/model.rs** — Rust source unit Declares struct LayerBlock, fn new, fn forward, struct Generator, struct Discriminator, struct ModelConfig, fn init, struct Clip.
- **examples/wgan/src/training.rs** — Rust source unit Declares struct TrainingConfig, fn save_image, fn train.

### repository root

- **.gitignore** — Git ignore rules for local build products and workspace-generated files.
- **AGENTS.md** — Documentation page. Burn — Burn is a Rust tensor library and deep learning framework for training and inference across multiple
- **CITATION.cff** — Tracked .cff file under .; supports the crate, example, documentation or repository tooling in that directory.
- **CLAUDE.md** — Documentation page. @AGENTS.md
- **CODE-OF-CONDUCT.md** — Documentation page. Contributor Covenant Code of Conduct — We as members, contributors, and leaders pledge to make participation in our
- **CONTRIBUTING.md** — Documentation page. Contributing to Burn — Welcome to the Burn community! We're glad you're interested in contributing.
- **Cargo.lock** — Generated workspace dependency lockfile pinning resolved crate versions.
- **Cargo.toml** — Workspace/build manifest defining shared dependencies or package membership.
- **LICENSE-APACHE** — License text governing use and redistribution of this repository.
- **LICENSE-MIT** — License text governing use and redistribution of this repository.
- **NOTICES.md** — Documentation page. NOTICES AND INFORMATION — This file contains notices and information required by libraries that this
- **POEM.md** — Documentation page. BURN: Burn Unstoppable Rusty Neurons — In the realm of circuits and code,
- **README.md** — Documentation page. Rust for Research? — <div align="center">
- **_typos.toml** — Tracked .toml file under .; supports the crate, example, documentation or repository tooling in that directory.
- **benchmarks.toml** — Tracked .toml file under .; supports the crate, example, documentation or repository tooling in that directory.
- **burn_high_level_architecture.md** — Documentation page. Burn at a glance: components, math, training and inference — **Code snapshot:** Sujit81/burn, tag `v0.23.0-pre.2`, commit `cc3a1d4052fc72ee96dfb9664530c837cca7a88b` (checked out locally as `dev/01_race`). This is a source-oriented guide to the repository at that snapshot; module names and performance paths can change on later commits.
- **burn_race_adaptation_analysis.md** — Documentation page. Adapting Burn for RACE with Minimal Pipeline Impact — **Purpose:** design analysis only. No implementation changes are included.
- **burn_repository_file_guide.md** — Repository map with Burn workflow diagrams, crate/module catalogue and deep summaries of key execution files.
- **codecov.yml** — YAML workflow/configuration; jobs/sections: status.
- **deny.toml** — Tracked .toml file under .; supports the crate, example, documentation or repository tooling in that directory.
- **race_burn.md** — Documentation page. RACE Attention and Burn: Technical Comparison and Port Plan — **Status:** source study and implementation design
- **rustfmt.toml** — Tracked .toml file under .; supports the crate, example, documentation or repository tooling in that directory.

### xtask

- **xtask/Cargo.toml** — Cargo package manifest for xtask: defines crate metadata, features and dependencies
- **xtask/src/commands/books.rs** — Rust source unit Declares struct BooksArgs, enum BookKind, struct BookKindArgs, enum BookSubCommand, struct OpenArgs, struct Book, fn parse, fn run.
- **xtask/src/commands/build.rs** — Rust source unit Declares struct BurnBuildCmdArgs, fn handle_command.
- **xtask/src/commands/doc.rs** — Rust source unit Declares fn handle_command.
- **xtask/src/commands/mod.rs** — Rust source unit Declares mod books, mod build, mod doc, mod remote, mod test, mod validate, mod wgpu_test_runner.
- **xtask/src/commands/remote.rs** — Rust source unit End-to-end validation for the remote backend. Builds the `server` example with a chosen backend, spawns it as a child process, waits for it to bind, then runs `burn-backend-tests --features remote` against it with Declares struct RemoteCmdArgs, enum ServerBackend, fn handle_command.
- **xtask/src/commands/test.rs** — Rust source unit Declares struct BurnTestCmdArgs, enum CiTestType, enum TestBackend, fn handle_backend_tests, fn handle_command.
- **xtask/src/commands/validate.rs** — Rust source unit Declares struct BurnValidateCmdArgs, fn handle_command, fn check_backend_features.
- **xtask/src/commands/wgpu_test_runner.rs** — Rust source unit Cargo runner for Linux GPU CI: tolerate SIGSEGV only after libtest succeeds. Handling each executable separately lets Cargo run the remaining test binaries. TODO: Investigate and fix GPU shutdown, then remove this workaround. Declares struct WgpuTestRunnerArgs, fn run.
- **xtask/src/main.rs** — Rust source unit Declares enum Command.


## Sources

- Burn repository instructions: AGENTS.md, CONTRIBUTING.md.
- Burn user/contributor books: burn-book/src/SUMMARY.md, contributor-book/src/SUMMARY.md.
- Workspace manifest and public facade: Cargo.toml, crates/burn/src/lib.rs.
- Key operation/backend files listed in Section 4.
- Existing architecture analysis: burn_high_level_architecture.md.
- RACE comparison and integration analysis: race_burn.md and burn_race_adaptation_analysis.md.

## Validation

The two Mermaid diagrams in this document are validated with Python mermaid-parser-py. No Rust code or benchmarks are changed or run for this documentation task.

