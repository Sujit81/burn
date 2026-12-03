# Burn Repository: Workflow, Modules and File Guide

**Source snapshot:** Sujit81/burn branch dev/01_race, Burn v0.23.0-pre.2 source at tag commit cc3a1d4052fc72ee96dfb9664530c837cca7a88b.  
**Repository inventory:** 40 crate manifests and 2,438 tracked files before this guide is added. The exact file inventory changes as the branch changes.

## Reading scope

This guide starts with the workflow through the source files, explains repository structure, lists all 40 workspace crates, and summarizes the source files that define the public interfaces and main execution paths. Each file entry is kept below 500 words; most are deliberately shorter. The repository contains thousands of tracked files, so this is a navigational/deep-summary guide rather than a 500-word essay for every test fixture, generated file, asset, and book page. Test suites and examples are identified by directory where their individual cases are numerous.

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

## Sources

- Burn repository instructions: AGENTS.md, CONTRIBUTING.md.
- Burn user/contributor books: burn-book/src/SUMMARY.md, contributor-book/src/SUMMARY.md.
- Workspace manifest and public facade: Cargo.toml, crates/burn/src/lib.rs.
- Key operation/backend files listed in Section 4.
- Existing architecture analysis: burn_high_level_architecture.md.
- RACE comparison and integration analysis: race_burn.md and burn_race_adaptation_analysis.md.

## Validation

The two Mermaid diagrams in this document are validated with Python mermaid-parser-py. No Rust code or benchmarks are changed or run for this documentation task.

