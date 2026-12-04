# RACE working notes

## Objective

Prepare a branch-specific design for adding RACE causal self-attention to Burn LLMs. The deliverable is an implementation plan with a paper-equation reference, a check against the authors' implementation, a trainable Burn model, and a path to efficient training and incremental generation.

Review base is `dev/01_race` at `656169cb1`. Compared with the source snapshot `cc3a1d405` cited by the earlier reports, this branch adds the four reports. Analysis and proposed implementation live in [race_feasabilty.md](race_feasabilty.md).

## Reading notes

| Document | What I carried into the design |
|---|---|
| [Burn architecture](burn_high_level_architecture.md) | The Rust model owns its computation. Public tensors dispatch by runtime device. Modules, autodiff, training and execution kernels are separate boundaries. The text-generation example demonstrates supervised next-token training. |
| [Repository file guide](burn_repository_file_guide.md) | The workflow maps identify the operator and model paths. I cross-checked the appendix against tracked paths. Of 2,439 entries, 2,435 still match and the four root-level documentation paths moved to this directory. |
| [Technical comparison](race_burn.md) | The paper targets powered angular attention with random hyperplanes and differentiable bucket weights. A causal prefix consists of key mass and weighted value sums. The paper's global ratio and the repository's sum of bucket means produce different outputs and gradients. |
| [Adaptation analysis](burn_race_adaptation_analysis.md) | Preserving the outer training loop is feasible. A practical generation path also needs a new cache, position tracking, and a separate token generation interface. Composed scans expose the math and make a useful oracle, but still materialize large training tensors. |

## Checks against the primary sources

- In arXiv v5 Algorithm 2, the current key/value goes into the causal state before the readout. The paper averages table numerators and denominators before dividing. Its experimental section describes trainable beta and its theoretical remark limits the theorem to the non-causal setting. [Paper](https://arxiv.org/html/2510.04008v5)
- I opened the authors' source at `87219986b515ad77a865709186c8888f9a7a17b3`. `soft_hash_probs` uses fixed post-tanh `1/sqrt(head_dim)` and a separate softmax per table. `race_prefix_ref` divides by mass plus epsilon per bucket and then sums across all flattened table/bucket slots. It returns final mass/value sums, which are helpful as cache parity fixtures. It does not average over tables. [Reference](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_common.py)
- The Python CPU wrapper saves an expanded value tensor and prefix means. The CUDA path uses chunk totals, prefix offsets and readout, with a reverse scan in backward. Useful schedules, but their normalization is the repository equation. [CPU wrapper](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_causal_cpu.py) · [CUDA kernels](https://github.com/sahiljoshi515/RACE_Attention/tree/87219986b515ad77a865709186c8888f9a7a17b3/kernels/gpu)
- The nanochat module applies RoPE, Q/K RMS normalization and a 1.2 scale, then uses its FP32 causal kernel. It ignores the window argument and rejects its KV-cache path. `GPT.generate` calls the model on the growing prefix. The chat README reports CORE 0.098 against its 0.263 softmax baseline. [Model](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/chat/nanochat/gpt.py) · [Chat results](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/chat/README.md)

## Checks against Burn source and configuration

- Stock MHA owns Q/K/V/O and has private `attend`. `MhaOutput` includes dense weights. The encoder constructs the layer internally. A decoder-only example can own the projection-to-context seam without adopting Burn's encoder-decoder cross-attention path. [MHA](../../crates/burn-nn/src/modules/attention/mha.rs) · [Encoder](../../crates/burn-nn/src/modules/transformer/encoder.rs) · [Decoder](../../crates/burn-nn/src/modules/transformer/decoder.rs)
- Low-level attention dispatch accepts a token-addressed K/V cache and returns head contexts. Flex has exact flash-style inference and a small-shape naive route. Burn's autodiff and CubeCL source have separate exact attention paths and admission conditions for backward. Baselines should log which route actually ran. [Tensor attention](../../crates/burn-tensor/src/tensor/module.rs) · [Flex](../../crates/burn-flex/src/ops/attention.rs) · [Autodiff](../../crates/burn-autodiff/src/ops/module.rs) · [CubeCL](../../crates/burn-cubecl/src/ops/module.rs)
- Tensor `cumsum` exists. Its autodiff rule flips, scans and flips the upstream gradient. A reference implementation can differentiate end to end using existing ops. [Tensor API](../../crates/burn-tensor/src/tensor/api/numeric.rs) · [Autodiff rule](../../crates/burn-autodiff/src/ops/tensor.rs)
- A bare tensor module field moves between devices but is nonpersistent in this checkout. A frozen `Param<Tensor<3>>` is a candidate for plane persistence. Test record reload, gradient exclusion, and validation-to-training behavior. Keep scalar semantic config in a saved versioned config, and reconstruct deterministic corners from bit order. [Constant module](../../crates/burn-core/src/module/param/constant.rs) · [Parameter lifecycle](../../crates/burn-core/src/module/param/tensor.rs)
- The text-generation batcher shifts targets and emits padding masks. Its `InferenceStep` calls the training forward, so it measures teacher-forced evaluation. The example pulls a GPT-2 tokenizer from a pretrained registry and uses an SQLite dataset path. A local synthetic-token fixture can exercise the proposed model and checkpoint flow independently. [Batcher](../../examples/text-generation/src/data/batcher.rs) · [Model](../../examples/text-generation/src/model.rs) · [Training](../../examples/text-generation/src/training.rs)
- The branch uses Rust edition 2024 and release crate pins CubeCL `=0.12.0-pre.2` and CubeK `=0.4.0-pre.2`. The neighboring Git revision entries in the workspace manifest are commented examples. `Device::flex()` and `Device::cpu()` select different CPU implementations. [Manifest](../../Cargo.toml) · [Device](../../crates/burn-tensor/src/device.rs)
- The backend-extension macro has a Flex route and the custom CubeCL example demonstrates runtime dispatch, autodiff, and fusion metadata. Unsupported dispatch routes need an explicit pre-dispatch decision. [Extension guide](../../burn-book/src/advanced/backend-extension/README.md) · [Example](../../examples/custom-cubecl-kernel/src/lib.rs)

## Current design decisions

1. Start with PaperRatio as the LLM experiment and keep RepoBucketMean as an explicitly tested reproduction mode. Fix plane layout and store actual plane values to make comparisons repeatable. Keep the assignment scale, Q/K normalization, and denominator policy in the run's semantic config.
2. Build a standalone causal-LM example inside this workspace. Compare exact attention and RACE behind the same projections, positional transform and model block. Use the CPU Flex route first. Keep the reference small and verify a real optimizer step before optimizing an operation.
3. Optimize the prefix operator over assignments and values first so ordinary Burn autodiff can still handle soft hashing. A custom backward needs mode-specific adjoints and a suffix scan. Preserve the composed oracle as a numerical reference.
4. Treat inference as an independent milestone. Each layer needs its own mass/value summaries, and decoded positions must continue from prefill positions. Test cached logits against every corresponding position in a full-prefix RACE run.
5. Record assumptions around dense masks, GQA, dropout, reduced precision and sliding windows as explicit capabilities. Use an optimized exact baseline and a full-model quality check before making a speed or accuracy claim.


## Verification during planning

- Existing branch Flex baseline passed with 1,951 tensor and 748 autodiff tests, zero failures and 20 ignored.
- A temporary scalar fixture compared chunk boundaries with a whole-prefix run and checked the draft backward against central differences for both modes. Maximum absolute error was below 5e-11 for these test values. A separate check matched the factored corner distribution to explicit softmax.
- The branch changes for this task consist of the two design documents. Runtime implementation and benchmark validation are future milestones.
