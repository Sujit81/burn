# Burn: CPU training performance review (file-by-file)

Repository: `Sujit81/burn` (fork of `tracel-ai/burn`, version 0.23.0-pre.2). Target: training on Intel CPUs with the pure-Rust `burn-flex` backend and `burn-autodiff`. Companion material: `experiments/intel-cpu` on branch `claude/intel-bench` (benchmark and AMX-BF16 prototype), and the earlier plan and tracker.

Findings are located by file path and by function, type or constant name, not by line number, because line numbers drift as the code changes. Line counts appear only as file sizes (in the file tables and in the reading-depth notes) to show how much code was covered.

## 0. How to read this document

**Reading depth.** Every file is labelled with how it was actually examined:

| Label | Meaning |
|---|---|
| Read closely | The non-test code of the file was read in full (or, for very large files, all training-relevant code was read in full). |
| Read in part | Specific functions were read closely; the rest of the file was skimmed or not read. The file entry says which. |
| Skimmed | Scanned by function names, structure or one or two sampled bodies. A finding that rests only on such a file says so. |
| Not reviewed | Not opened, or only listed by name and size. No finding is made. |
| Test file, not reviewed | Test or example-style file under `tests/` or a `tests.rs` module; not reviewed. |

**Change IDs.** Every proposed change has an ID such as `FLEX-B1 (P0, S)`: crate prefix, number, priority (P0 do first, P1 next, P2 optional, P3 recorded but not recommended yet) and size (S under a day, M a few days, L a week or more). Sizes and priorities are my estimates from reading the code. They are not measurements.

**Measured versus derived.** The only measurements are from the micro-benchmarks in `experiments/intel-cpu`, run on a 2-vCPU Emerald Rapids VM with about 30% run-to-run noise: x86-v4 (AVX-512) builds gave about 1.3x to 1.9x faster f32 matmul, a fused softmax about 2.2x and a fused layer norm about 3.4x over the decomposed forms, convolution weight gradients ran at 20 to 35 GFLOP/s versus 80 to 100 for the forward, and the AMX-BF16 prototype reached 536 to 699 GFLOP/s on one core versus about 97 for the best f32 AVX-512 path. Every other number here (pass counts, allocation counts, "N times fewer passes") is counted from the code and has not been measured on a training run. Validate each item with `intelbench` or a real training step before and after the change.

**What this review is not.** I did not run Burn training end to end, did not profile it, and did not review GPU backends. Where a conclusion depends on something I did not read, the file entry says so.

## 1. Modules in order of fix, with all their files

### 1.1 Order

| Order | Module (crate) | .rs files | Lines | Closely read | In part | Skimmed | Not reviewed | Why it is at this position |
|---|---|---|---|---|---|---|---|---|
| 1 | `burn-flex` | 46 | 40,320 | 21 | 8 | 6 | 11 | All eager CPU compute runs here. Most P0 items are kernel work with no API change: matmul build flags, SIMD and parallel elementwise ops, reductions, convolution, random and dropout. Every later step is only as fast as these kernels. |
| 2 | `burn-backend` | 48 | 16,546 | 0 | 4 | 2 | 42 | Defines the trait hooks (fused softmax, layer norm, optimizer step, sum to shape) with default decompositions that the Flex, autodiff, nn and optim changes depend on. Small, so do it at the start alongside the first Flex work. |
| 3 | `burn-autodiff` | 37 | 12,348 | 21 | 3 | 11 | 2 | Training backward passes go through it. It decomposes softmax and layer norm into many tracked ops, recomputes outputs in backward, and builds checkpoint plans with a quadratic scan. |
| 4 | `burn-nn` | 121 | 29,614 | 5 | 13 | 75 | 28 | Uses the new fused paths: attention (not used today), dropout, RMS norm, cross entropy, rope, SwiGLU. |
| 5 | `burn-optim` | 46 | 11,524 | 13 | 1 | 4 | 28 | The optimizer step is about 15 elementwise passes per parameter, plus global-norm clipping. |
| 6 | `burn-train` | 160 | 34,507 | 4 | 11 | 5 | 140 | The training loop: a small fix that unblocks in-place optimizer updates, plus metrics thread contention and data loading overlap. |
| 7 | `burn-core` | 53 | 14,785 | 3 | 6 | 0 | 44 | Data loader threading and parameter/group handling. |
| 8 | `burn-tensor` | 65 | 26,180 | 0 | 4 | 0 | 61 | Promote silu and gelu_approximate to backend operations so they can be fused. |
| 9 | `burn-dispatch` | 19 | 7,506 | 0 | 4 | 13 | 2 | Forwarding only; check new hooks are forwarded. |
| 10 | `burn-dataset` | 33 | 8,061 | 0 | 2 | 0 | 31 | Minor: item cloning and pre-sizing. |
| 11 | `burn-std` | 36 | 10,607 | 0 | 0 | 4 | 32 | No change proposed. |

Crates after this list contain no proposed change (section 1.3).

Cross-crate dependencies that fix the order inside a wave: `TRAIN-L1` must land before `OPT-ADAM1` gives in-place gains (the learner currently keeps a second owner of every parameter buffer during the update); `AUTODIFF-L1`, `AUTODIFF-A1`, `NN-M1`, `NN-N1`, `NN-L1` and `NN-D1` need the `BACKEND-1` hooks and the matching Flex kernels (`FLEX-A2`, `FLEX-AT1`, `FLEX-F2`) first; `AUTODIFF-B1` needs `FLEX-R4`; `AUTODIFF-RED1` relies on stride-0 operands being handled well by `FLEX-Z1` and `FLEX-B1`.

### 1.2 Files per module

Columns: path relative to the crate, line count at the time of review, reading depth, and the change IDs that concern the file. Findings are in section 3 under the same file path.

#### 1.2.1 `burn-flex` (46 files, 40,320 lines)

| File | Lines | Reading depth | Change IDs |
|---|---|---|---|
| `src/backend.rs` | 388 | Read closely | FLEX-C1 |
| `src/layout.rs` | 679 | Read in part | FLEX-L1 |
| `src/lib.rs` | 49 | Not reviewed |  |
| `src/ops/activation.rs` | 1604 | Read closely | FLEX-A1 to A7 |
| `src/ops/attention.rs` | 1864 | Read closely | FLEX-AT1 to AT6 |
| `src/ops/binary.rs` | 1341 | Read closely | FLEX-B1 to B5 |
| `src/ops/bool.rs` | 614 | Skimmed | FLEX-CU1, UN1, I1 |
| `src/ops/cat.rs` | 119 | Read closely | FLEX-CAT1, CAT2 |
| `src/ops/collective.rs` | 6 | Not reviewed |  |
| `src/ops/comparison.rs` | 1013 | Skimmed | FLEX-F1 to F5 |
| `src/ops/conv.rs` | 3309 | Read closely | FLEX-CV1 to CV9 |
| `src/ops/conv_common.rs` | 109 | Read closely | FLEX-CV1 to CV9 |
| `src/ops/conv_transpose.rs` | 1026 | Read closely | FLEX-CT1 to CT4 |
| `src/ops/cumulative.rs` | 281 | Skimmed | FLEX-CU1, UN1, I1 |
| `src/ops/deform_conv.rs` | 1021 | Not reviewed |  |
| `src/ops/expand.rs` | 312 | Read closely | FLEX-X1 |
| `src/ops/fft.rs` | 1961 | Not reviewed |  |
| `src/ops/flip.rs` | 43 | Not reviewed |  |
| `src/ops/float.rs` | 1559 | Read in part | FLEX-F1 to F5 |
| `src/ops/gather_scatter.rs` | 1603 | Read in part | FLEX-G1 to G6 |
| `src/ops/grid_sample.rs` | 240 | Not reviewed |  |
| `src/ops/int.rs` | 1858 | Skimmed | FLEX-CU1, UN1, I1 |
| `src/ops/interpolate.rs` | 1756 | Skimmed | FLEX-IN1 |
| `src/ops/mask.rs` | 712 | Read in part | FLEX-K1 to K4 |
| `src/ops/matmul.rs` | 1053 | Read closely | FLEX-M1 to M7 |
| `src/ops/mod.rs` | 124 | Read closely | FLEX-C1 |
| `src/ops/module.rs` | 959 | Read closely | FLEX-MO1 to MO5 |
| `src/ops/pool.rs` | 2017 | Read in part | FLEX-PL1 to PL6 |
| `src/ops/qtensor.rs` | 1068 | Not reviewed |  |
| `src/ops/reduce.rs` | 2881 | Read in part | FLEX-R1 to R6 |
| `src/ops/repeat_dim.rs` | 52 | Read closely | FLEX-RD1 |
| `src/ops/slice.rs` | 660 | Read closely | FLEX-SL1 to SL3 |
| `src/ops/sort.rs` | 715 | Not reviewed |  |
| `src/ops/transaction.rs` | 11 | Not reviewed |  |
| `src/ops/unary.rs` | 574 | Read closely | FLEX-U1 to U6 |
| `src/ops/unfold.rs` | 118 | Skimmed | FLEX-CU1, UN1, I1 |
| `src/qtensor.rs` | 92 | Not reviewed |  |
| `src/quant_codes.rs` | 181 | Not reviewed |  |
| `src/simd/aligned.rs` | 70 | Read closely | FLEX-P1 to P4 |
| `src/simd/kernels.rs` | 373 | Read in part | FLEX-R1 |
| `src/simd/mod.rs` | 49 | Read closely | FLEX-P1 to P4 |
| `src/simd/portable.rs` | 3309 | Read in part | FLEX-P1 to P4, FLEX-U3 |
| `src/simd/scalar.rs` | 74 | Read closely | FLEX-P1 to P4 |
| `src/strided_index.rs` | 124 | Read closely | FLEX-S1 |
| `src/tensor.rs` | 1453 | Read closely | FLEX-T1 to T4 |
| `src/zip.rs` | 896 | Read closely | FLEX-Z1 to Z2 |

#### 1.2.2 `burn-backend` (48 files, 16,546 lines)

| File | Lines | Reading depth | Change IDs |
|---|---|---|---|
| `src/alias.rs` | 20 | Not reviewed |  |
| `src/backend/base.rs` | 876 | Not reviewed |  |
| `src/backend/description.rs` | 39 | Not reviewed |  |
| `src/backend/device.rs` | 430 | Not reviewed |  |
| `src/backend/distributed/api.rs` | 70 | Not reviewed |  |
| `src/backend/distributed/client.rs` | 77 | Not reviewed |  |
| `src/backend/distributed/mod.rs` | 24 | Not reviewed |  |
| `src/backend/distributed/ops.rs` | 138 | Not reviewed |  |
| `src/backend/distributed/server.rs` | 141 | Not reviewed |  |
| `src/backend/environment.rs` | 122 | Not reviewed |  |
| `src/backend/execution.rs` | 164 | Not reviewed |  |
| `src/backend/measurement.rs` | 122 | Not reviewed |  |
| `src/backend/memory_pools.rs` | 51 | Not reviewed |  |
| `src/backend/mod.rs` | 27 | Not reviewed |  |
| `src/backend/ops/activation.rs` | 328 | Skimmed | BACKEND-1 |
| `src/backend/ops/argwhere.rs` | 72 | Not reviewed |  |
| `src/backend/ops/bool_tensor.rs` | 639 | Not reviewed |  |
| `src/backend/ops/cat.rs` | 45 | Not reviewed |  |
| `src/backend/ops/collective.rs` | 1230 | Not reviewed |  |
| `src/backend/ops/int_tensor.rs` | 1555 | Not reviewed |  |
| `src/backend/ops/mod.rs` | 27 | Not reviewed |  |
| `src/backend/ops/modules/attention.rs` | 598 | Read in part | BACKEND-1; AUTODIFF-L1, A1, CV1 |
| `src/backend/ops/modules/base.rs` | 1282 | Read in part | BACKEND-1; AUTODIFF-L1, A1, CV1 |
| `src/backend/ops/modules/conv.rs` | 1749 | Read in part | BACKEND-1; AUTODIFF-L1, A1, CV1 |
| `src/backend/ops/modules/ctc.rs` | 759 | Not reviewed |  |
| `src/backend/ops/modules/grid_sample.rs` | 320 | Not reviewed |  |
| `src/backend/ops/modules/linear.rs` | 128 | Read in part | BACKEND-1; AUTODIFF-L1, A1, CV1 |
| `src/backend/ops/modules/mod.rs` | 24 | Not reviewed |  |
| `src/backend/ops/modules/pool.rs` | 183 | Not reviewed |  |
| `src/backend/ops/modules/unfold.rs` | 154 | Not reviewed |  |
| `src/backend/ops/pad.rs` | 189 | Not reviewed |  |
| `src/backend/ops/qtensor.rs` | 1324 | Not reviewed |  |
| `src/backend/ops/read.rs` | 12 | Not reviewed |  |
| `src/backend/ops/repeat_dim.rs` | 44 | Not reviewed |  |
| `src/backend/ops/sort.rs` | 433 | Not reviewed |  |
| `src/backend/ops/tensor.rs` | 2002 | Skimmed | BACKEND-1 |
| `src/backend/ops/transaction.rs` | 167 | Not reviewed |  |
| `src/backend/primitive.rs` | 106 | Not reviewed |  |
| `src/backend/profile.rs` | 136 | Not reviewed |  |
| `src/backend/router_device_type.rs` | 49 | Not reviewed |  |
| `src/cubecl.rs` | 156 | Not reviewed |  |
| `src/cubecl/autotune.rs` | 85 | Not reviewed |  |
| `src/cubecl/device.rs` | 81 | Not reviewed |  |
| `src/cubecl/execution.rs` | 52 | Not reviewed |  |
| `src/lib.rs` | 152 | Not reviewed |  |
| `src/quantization/mod.rs` | 11 | Not reviewed |  |
| `src/quantization/parameters.rs` | 20 | Not reviewed |  |
| `src/quantization/scheme.rs` | 133 | Not reviewed |  |

#### 1.2.3 `burn-autodiff` (37 files, 12,348 lines)

| File | Lines | Reading depth | Change IDs |
|---|---|---|---|
| `src/backend.rs` | 309 | Read in part | AUTODIFF-U1 |
| `src/checkpoint/base.rs` | 107 | Read closely | AUTODIFF-C1 to C5 |
| `src/checkpoint/builder.rs` | 306 | Read closely | AUTODIFF-C1 to C5 |
| `src/checkpoint/mod.rs` | 9 | Not reviewed |  |
| `src/checkpoint/retro_forward.rs` | 117 | Read closely | AUTODIFF-C1 to C5 |
| `src/checkpoint/state.rs` | 144 | Read closely | AUTODIFF-C1 to C5 |
| `src/checkpoint/strategy.rs` | 102 | Read closely | AUTODIFF-C1 to C5 |
| `src/distributed.rs` | 59 | Skimmed |  |
| `src/grads.rs` | 155 | Read closely | AUTODIFF-S1 |
| `src/graph/base.rs` | 33 | Read closely | AUTODIFF-U1, U2 |
| `src/graph/mod.rs` | 9 | Skimmed |  |
| `src/graph/node.rs` | 127 | Read closely | AUTODIFF-U1, U2 |
| `src/graph/requirement.rs` | 38 | Read closely | AUTODIFF-U1, U2 |
| `src/graph/traversal.rs` | 56 | Read closely | AUTODIFF-U1, U2 |
| `src/lib.rs` | 71 | Skimmed |  |
| `src/ops/activation.rs` | 167 | Read closely | AUTODIFF-L1, L2 |
| `src/ops/backward.rs` | 91 | Read closely | AUTODIFF-B1 |
| `src/ops/base.rs` | 391 | Read closely | AUTODIFF-B1 |
| `src/ops/bool_tensor.rs` | 197 | Skimmed |  |
| `src/ops/collective.rs` | 426 | Skimmed |  |
| `src/ops/distributed.rs` | 30 | Skimmed |  |
| `src/ops/int_tensor.rs` | 425 | Skimmed |  |
| `src/ops/maxmin.rs` | 27 | Read closely | AUTODIFF-B1 |
| `src/ops/mod.rs` | 19 | Read closely | AUTODIFF-B1 |
| `src/ops/module.rs` | 2574 | Read in part | AUTODIFF-A1, CV1, N1 |
| `src/ops/qtensor.rs` | 82 | Skimmed |  |
| `src/ops/sort.rs` | 27 | Skimmed |  |
| `src/ops/tensor.rs` | 4903 | Read in part | AUTODIFF-RED1, E1, EW1, S1, GA1, MM1, MX1 |
| `src/ops/transaction.rs` | 24 | Skimmed |  |
| `src/ops/transfer.rs` | 83 | Skimmed |  |
| `src/runtime/client.rs` | 18 | Read closely | AUTODIFF-R1 |
| `src/runtime/graph.rs` | 347 | Read closely | AUTODIFF-R1, R2, R3, T1, X1 |
| `src/runtime/memory_management.rs` | 305 | Read closely | AUTODIFF-R1, R2, R3, T1, X1 |
| `src/runtime/mod.rs` | 6 | Not reviewed |  |
| `src/runtime/server.rs` | 224 | Read closely | AUTODIFF-R1, R2, R3, T1, X1 |
| `src/tensor.rs` | 315 | Read closely | AUTODIFF-U1, U2 |
| `src/utils.rs` | 25 | Read closely | AUTODIFF-U1, U2 |

#### 1.2.4 `burn-nn` (121 files, 29,614 lines)

| File | Lines | Reading depth | Change IDs |
|---|---|---|---|
| `src/activation/activation_wrapper.rs` | 621 | Skimmed | NN-ACT2 |
| `src/activation/celu.rs` | 139 | Skimmed | NN-ACT2 |
| `src/activation/elu.rs` | 82 | Skimmed | NN-ACT2 |
| `src/activation/gelu.rs` | 78 | Skimmed | NN-ACT2 |
| `src/activation/glu.rs` | 95 | Skimmed | NN-ACT2 |
| `src/activation/hard_shrink.rs` | 94 | Skimmed | NN-ACT2 |
| `src/activation/hard_sigmoid.rs` | 94 | Skimmed | NN-ACT2 |
| `src/activation/hard_swish.rs` | 53 | Skimmed | NN-ACT2 |
| `src/activation/hardtanh.rs` | 128 | Skimmed | NN-ACT2 |
| `src/activation/leaky_relu.rs` | 121 | Skimmed | NN-ACT2 |
| `src/activation/log_sigmoid.rs` | 39 | Skimmed | NN-ACT2 |
| `src/activation/mish.rs` | 39 | Skimmed | NN-ACT2 |
| `src/activation/mod.rs` | 84 | Skimmed | NN-ACT2 |
| `src/activation/prelu.rs` | 88 | Skimmed | NN-ACT2 |
| `src/activation/relu.rs` | 38 | Skimmed | NN-ACT2 |
| `src/activation/relu6.rs` | 38 | Skimmed | NN-ACT2 |
| `src/activation/rrelu.rs` | 186 | Skimmed | NN-ACT2 |
| `src/activation/selu.rs` | 37 | Skimmed | NN-ACT2 |
| `src/activation/shrink.rs` | 110 | Skimmed | NN-ACT2 |
| `src/activation/sigmoid.rs` | 37 | Skimmed | NN-ACT2 |
| `src/activation/silu.rs` | 39 | Skimmed | NN-ACT2 |
| `src/activation/soft_shrink.rs` | 94 | Skimmed | NN-ACT2 |
| `src/activation/softplus.rs` | 156 | Skimmed | NN-ACT2 |
| `src/activation/softsign.rs` | 37 | Skimmed | NN-ACT2 |
| `src/activation/swiglu.rs` | 151 | Read in part | NN-ACT1, NN-ACT2 |
| `src/activation/tanh.rs` | 37 | Skimmed | NN-ACT2 |
| `src/activation/tanhshrink.rs` | 38 | Skimmed | NN-ACT2 |
| `src/activation/threshold.rs` | 80 | Skimmed | NN-ACT2 |
| `src/activation/thresholded_relu.rs` | 79 | Skimmed | NN-ACT2 |
| `src/initializer.rs` | 634 | Not reviewed |  |
| `src/lib.rs` | 56 | Not reviewed |  |
| `src/loss/binary_cross_entropy.rs` | 524 | Read in part | NN-L2 |
| `src/loss/cosine_embedding.rs` | 315 | Skimmed |  |
| `src/loss/cross_entropy.rs` | 718 | Read closely | NN-L1, NN-L2 |
| `src/loss/ctc.rs` | 1393 | Not reviewed |  |
| `src/loss/gaussian_nll.rs` | 256 | Skimmed |  |
| `src/loss/hinge_embedding.rs` | 140 | Skimmed |  |
| `src/loss/huber.rs` | 208 | Skimmed |  |
| `src/loss/kldiv.rs` | 200 | Skimmed |  |
| `src/loss/lp_loss.rs` | 652 | Skimmed |  |
| `src/loss/margin_ranking.rs` | 159 | Skimmed |  |
| `src/loss/mod.rs` | 41 | Not reviewed |  |
| `src/loss/mse.rs` | 86 | Read in part | NN-L2 |
| `src/loss/multi_margin.rs` | 202 | Skimmed |  |
| `src/loss/poisson.rs` | 405 | Skimmed |  |
| `src/loss/reduction.rs` | 19 | Not reviewed |  |
| `src/loss/rnnt.rs` | 749 | Not reviewed |  |
| `src/loss/smooth_l1.rs` | 515 | Skimmed |  |
| `src/loss/soft_margin.rs` | 107 | Skimmed |  |
| `src/loss/triplet_margin.rs` | 179 | Skimmed |  |
| `src/modules/attention/cross_attention.rs` | 685 | Read in part | NN-M1 to M4 |
| `src/modules/attention/mask.rs` | 155 | Not reviewed |  |
| `src/modules/attention/mha.rs` | 1019 | Read in part | NN-M1 to M4 |
| `src/modules/attention/mha_cache_tests.rs` | 207 | Test file, not reviewed |  |
| `src/modules/attention/mod.rs` | 7 | Not reviewed |  |
| `src/modules/bounds.rs` | 253 | Not reviewed |  |
| `src/modules/cache/autoregressive.rs` | 51 | Not reviewed |  |
| `src/modules/cache/base.rs` | 26 | Not reviewed |  |
| `src/modules/cache/mod.rs` | 4 | Not reviewed |  |
| `src/modules/conv/checks.rs` | 22 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/conv/conv1d.rs` | 321 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/conv/conv2d.rs` | 430 | Read in part | FLEX-CV1 to CV9 |
| `src/modules/conv/conv3d.rs` | 374 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/conv/conv_transpose1d.rs` | 237 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/conv/conv_transpose2d.rs` | 269 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/conv/conv_transpose3d.rs` | 243 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/conv/deform_conv2d.rs` | 369 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/conv/mod.rs` | 17 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/cosine_similarity.rs` | 129 | Not reviewed |  |
| `src/modules/dropout.rs` | 386 | Read closely | NN-D1, NN-E1, NN-E2 |
| `src/modules/embedding.rs` | 162 | Read closely | NN-D1, NN-E1, NN-E2 |
| `src/modules/fold.rs` | 168 | Not reviewed |  |
| `src/modules/identity.rs` | 32 | Not reviewed |  |
| `src/modules/interpolate/interpolate1d.rs` | 232 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/interpolate/interpolate2d.rs` | 227 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/interpolate/mod.rs` | 89 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/linear.rs` | 430 | Read closely | NN-D1, NN-E1, NN-E2 |
| `src/modules/mod.rs` | 56 | Not reviewed |  |
| `src/modules/noise.rs` | 170 | Not reviewed |  |
| `src/modules/norm/batch.rs` | 690 | Read in part | NN-N2, NN-N3 |
| `src/modules/norm/group.rs` | 417 | Read in part | NN-N2, NN-N3 |
| `src/modules/norm/instance.rs` | 254 | Skimmed |  |
| `src/modules/norm/layer.rs` | 307 | Read in part | NN-N2, NN-N3 |
| `src/modules/norm/local_response.rs` | 690 | Skimmed |  |
| `src/modules/norm/mod.rs` | 50 | Not reviewed |  |
| `src/modules/norm/normalization_wrapper.rs` | 397 | Skimmed |  |
| `src/modules/norm/rms.rs` | 159 | Read closely | NN-N1 |
| `src/modules/pairwise_distance.rs` | 125 | Not reviewed |  |
| `src/modules/pixel_shuffle.rs` | 263 | Not reviewed |  |
| `src/modules/pool/adaptive_avg_pool1d.rs` | 89 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/pool/adaptive_avg_pool2d.rs` | 91 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/pool/adaptive_avg_pool3d.rs` | 100 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/pool/avg_pool1d.rs` | 303 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/pool/avg_pool2d.rs` | 298 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/pool/avg_pool3d.rs` | 266 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/pool/lp_pool1d.rs` | 202 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/pool/lp_pool2d.rs` | 216 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/pool/max_pool1d.rs` | 226 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/pool/max_pool2d.rs` | 277 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/pool/max_pool3d.rs` | 270 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/pool/mod.rs` | 49 | Skimmed | FLEX-CV1 to CV9, FLEX-PL1 to PL6 |
| `src/modules/pos_encoding.rs` | 308 | Skimmed |  |
| `src/modules/rnn/basic.rs` | 706 | Skimmed | NN-RNN1 |
| `src/modules/rnn/gate_controller.rs` | 90 | Skimmed | NN-RNN1 |
| `src/modules/rnn/gru.rs` | 1026 | Skimmed | NN-RNN1 |
| `src/modules/rnn/lstm/bilstm_module.rs` | 418 | Skimmed | NN-RNN1 |
| `src/modules/rnn/lstm/checkpoint_tests.rs` | 161 | Test file, not reviewed |  |
| `src/modules/rnn/lstm/lstm_module.rs` | 571 | Read in part | NN-RNN1 |
| `src/modules/rnn/lstm/lstm_state.rs` | 421 | Skimmed | NN-RNN1 |
| `src/modules/rnn/lstm/mod.rs` | 21 | Skimmed | NN-RNN1 |
| `src/modules/rnn/mod.rs` | 15 | Skimmed | NN-RNN1 |
| `src/modules/role.rs` | 73 | Not reviewed |  |
| `src/modules/rope_encoding.rs` | 694 | Read in part | NN-ROPE1 |
| `src/modules/transformer/decoder.rs` | 706 | Skimmed | NN-ENC1 |
| `src/modules/transformer/encoder.rs` | 614 | Read in part | NN-ENC1, NN-PW1 |
| `src/modules/transformer/mod.rs` | 7 | Not reviewed |  |
| `src/modules/transformer/pwff.rs` | 187 | Read in part | NN-ENC1, NN-PW1 |
| `src/modules/unfold.rs` | 103 | Not reviewed |  |
| `src/padding.rs` | 266 | Not reviewed |  |
| `src/recording.rs` | 98 | Not reviewed |  |
| `tests/quantize.rs` | 150 | Test file, not reviewed |  |

#### 1.2.5 `burn-optim` (46 files, 11,524 lines)

| File | Lines | Reading depth | Change IDs |
|---|---|---|---|
| `src/grad_clipping/base.rs` | 246 | Read closely | OPT-CLIP1 to 4 |
| `src/grad_clipping/mod.rs` | 5 | Not reviewed |  |
| `src/grad_clipping/norm.rs` | 94 | Read closely | OPT-CLIP1 to 4 |
| `src/lib.rs` | 49 | Not reviewed |  |
| `src/lr_scheduler/base.rs` | 331 | Not reviewed |  |
| `src/lr_scheduler/composed.rs` | 153 | Not reviewed |  |
| `src/lr_scheduler/constant.rs` | 42 | Not reviewed |  |
| `src/lr_scheduler/cosine.rs` | 213 | Not reviewed |  |
| `src/lr_scheduler/exponential.rs` | 153 | Not reviewed |  |
| `src/lr_scheduler/linear.rs` | 186 | Not reviewed |  |
| `src/lr_scheduler/mod.rs` | 30 | Not reviewed |  |
| `src/lr_scheduler/module_lr_scheduler.rs` | 323 | Not reviewed |  |
| `src/lr_scheduler/noam.rs` | 147 | Not reviewed |  |
| `src/lr_scheduler/sequential.rs` | 212 | Not reviewed |  |
| `src/lr_scheduler/step.rs` | 233 | Not reviewed |  |
| `src/optim/adafactor.rs` | 246 | Not reviewed |  |
| `src/optim/adafactor/tests.rs` | 403 | Test file, not reviewed |  |
| `src/optim/adagrad.rs` | 266 | Not reviewed |  |
| `src/optim/adam.rs` | 495 | Skimmed | OPT-ADAM1 (structure only) |
| `src/optim/adamw.rs` | 565 | Read closely | OPT-ADAM1 to 3, OPT-SGD1, 2 |
| `src/optim/adan.rs` | 421 | Not reviewed |  |
| `src/optim/base.rs` | 62 | Read closely | OPT-GRAD1, 2 |
| `src/optim/decay.rs` | 64 | Read closely | OPT-ADAM1 to 3, OPT-SGD1, 2 |
| `src/optim/grad_accum.rs` | 119 | Read closely | OPT-GRAD1, 2 |
| `src/optim/grads.rs` | 138 | Read closely | OPT-GRAD1, 2 |
| `src/optim/lamb.rs` | 302 | Not reviewed |  |
| `src/optim/lbfgs.rs` | 1347 | Not reviewed |  |
| `src/optim/lion.rs` | 278 | Skimmed | OPT-OTHER1 |
| `src/optim/mod.rs` | 91 | Not reviewed |  |
| `src/optim/module/base.rs` | 210 | Read in part | OPT-STEP1 (DynOptimizer and step_dyn only) |
| `src/optim/module/global_norm.rs` | 135 | Read closely | OPT-STEP1 to 3, OPT-CLIP1 to 4 |
| `src/optim/module/lr.rs` | 64 | Read closely | OPT-STEP1 to 3, OPT-CLIP1 to 4 |
| `src/optim/module/mod.rs` | 18 | Not reviewed |  |
| `src/optim/module/module_optimizer.rs` | 972 | Read closely | OPT-STEP1 to 3, OPT-CLIP1 to 4 |
| `src/optim/module/parameter_context.rs` | 47 | Not reviewed |  |
| `src/optim/module/record/mod.rs` | 172 | Not reviewed |  |
| `src/optim/momentum.rs` | 94 | Read closely | OPT-ADAM1 to 3, OPT-SGD1, 2 |
| `src/optim/muon.rs` | 752 | Skimmed | OPT-OTHER1 |
| `src/optim/rmsprop.rs` | 527 | Not reviewed |  |
| `src/optim/sgd.rs` | 226 | Read closely | OPT-ADAM1 to 3, OPT-SGD1, 2 |
| `src/optim/state.rs` | 334 | Not reviewed |  |
| `src/optim/visitor.rs` | 62 | Read closely | OPT-GRAD1, 2 |
| `src/parallel/mod.rs` | 5 | Not reviewed |  |
| `src/parallel/training.rs` | 528 | Skimmed |  |
| `tests/lstm.rs` | 66 | Test file, not reviewed |  |
| `tests/pwff_activation.rs` | 98 | Test file, not reviewed |  |

#### 1.2.6 `burn-train` (160 files, 34,507 lines)

| File | Lines | Reading depth | Change IDs |
|---|---|---|---|
| `src/checkpoint/async_checkpoint.rs` | 160 | Not reviewed |  |
| `src/checkpoint/base.rs` | 123 | Not reviewed |  |
| `src/checkpoint/file.rs` | 67 | Not reviewed |  |
| `src/checkpoint/mod.rs` | 9 | Not reviewed |  |
| `src/checkpoint/strategy/base.rs` | 34 | Not reviewed |  |
| `src/checkpoint/strategy/composed.rs` | 146 | Not reviewed |  |
| `src/checkpoint/strategy/lastn.rs` | 56 | Not reviewed |  |
| `src/checkpoint/strategy/metric.rs` | 146 | Not reviewed |  |
| `src/checkpoint/strategy/mod.rs` | 9 | Not reviewed |  |
| `src/components.rs` | 17 | Not reviewed |  |
| `src/evaluator/base.rs` | 140 | Not reviewed |  |
| `src/evaluator/builder.rs` | 231 | Not reviewed |  |
| `src/evaluator/components.rs` | 21 | Not reviewed |  |
| `src/evaluator/mod.rs` | 8 | Not reviewed |  |
| `src/learner/application_logger.rs` | 69 | Not reviewed |  |
| `src/learner/base.rs` | 311 | Read in part | TRAIN-L1, L2 |
| `src/learner/classification.rs` | 141 | Read in part |  |
| `src/learner/early_stopping.rs` | 304 | Not reviewed |  |
| `src/learner/error.rs` | 80 | Not reviewed |  |
| `src/learner/mod.rs` | 28 | Not reviewed |  |
| `src/learner/regression.rs` | 66 | Not reviewed |  |
| `src/learner/rl/checkpointer.rs` | 77 | Not reviewed |  |
| `src/learner/rl/components.rs` | 110 | Not reviewed |  |
| `src/learner/rl/env_runner/async_runner.rs` | 731 | Not reviewed |  |
| `src/learner/rl/env_runner/base.rs` | 353 | Not reviewed |  |
| `src/learner/rl/env_runner/mod.rs` | 310 | Not reviewed |  |
| `src/learner/rl/mod.rs` | 15 | Not reviewed |  |
| `src/learner/rl/off_policy.rs` | 201 | Not reviewed |  |
| `src/learner/rl/output.rs` | 31 | Not reviewed |  |
| `src/learner/rl/paradigm.rs` | 553 | Not reviewed |  |
| `src/learner/rl/strategy.rs` | 104 | Not reviewed |  |
| `src/learner/sequence.rs` | 106 | Not reviewed |  |
| `src/learner/sharder.rs` | 24 | Not reviewed |  |
| `src/learner/summary.rs` | 475 | Not reviewed |  |
| `src/learner/supervised/mod.rs` | 7 | Not reviewed |  |
| `src/learner/supervised/paradigm.rs` | 682 | Read in part |  |
| `src/learner/supervised/step/mod.rs` | 2 | Not reviewed |  |
| `src/learner/supervised/step/train.rs` | 273 | Read closely |  |
| `src/learner/supervised/strategies/base.rs` | 187 | Not reviewed |  |
| `src/learner/supervised/strategies/ddp/epoch.rs` | 183 | Not reviewed |  |
| `src/learner/supervised/strategies/ddp/mod.rs` | 7 | Not reviewed |  |
| `src/learner/supervised/strategies/ddp/processor.rs` | 305 | Not reviewed |  |
| `src/learner/supervised/strategies/ddp/step.rs` | 140 | Not reviewed |  |
| `src/learner/supervised/strategies/ddp/strategy.rs` | 194 | Not reviewed |  |
| `src/learner/supervised/strategies/ddp/worker.rs` | 127 | Not reviewed |  |
| `src/learner/supervised/strategies/mod.rs` | 7 | Not reviewed |  |
| `src/learner/supervised/strategies/multi/epoch.rs` | 280 | Not reviewed |  |
| `src/learner/supervised/strategies/multi/mod.rs` | 4 | Not reviewed |  |
| `src/learner/supervised/strategies/multi/strategy.rs` | 107 | Not reviewed |  |
| `src/learner/supervised/strategies/single/epoch.rs` | 194 | Read closely | TRAIN-D1, Q1 |
| `src/learner/supervised/strategies/single/mod.rs` | 4 | Not reviewed |  |
| `src/learner/supervised/strategies/single/strategy.rs` | 119 | Read closely | TRAIN-D1, Q1 |
| `src/learner/train_val.rs` | 140 | Not reviewed |  |
| `src/lib.rs` | 133 | Not reviewed |  |
| `src/logger/async_logger.rs` | 91 | Read in part | TRAIN-IO1 |
| `src/logger/base.rs` | 9 | Not reviewed |  |
| `src/logger/file.rs` | 46 | Read closely | TRAIN-IO1 |
| `src/logger/in_memory.rs` | 16 | Not reviewed |  |
| `src/logger/metric.rs` | 390 | Skimmed | TRAIN-IO1 |
| `src/logger/mod.rs` | 13 | Not reviewed |  |
| `src/logger/progress.rs` | 122 | Not reviewed |  |
| `src/metric/acc.rs` | 249 | Read in part | TRAIN-M1, M2 |
| `src/metric/auc_pr.rs` | 503 | Not reviewed |  |
| `src/metric/auroc.rs` | 533 | Not reviewed |  |
| `src/metric/base.rs` | 333 | Not reviewed |  |
| `src/metric/bleu.rs` | 749 | Not reviewed |  |
| `src/metric/cer.rs` | 376 | Not reviewed |  |
| `src/metric/classification.rs` | 33 | Not reviewed |  |
| `src/metric/confusion_stats.rs` | 402 | Skimmed | TRAIN-M3 |
| `src/metric/cpu_temp.rs` | 90 | Not reviewed |  |
| `src/metric/cpu_use.rs` | 115 | Not reviewed |  |
| `src/metric/cuda.rs` | 117 | Not reviewed |  |
| `src/metric/fbetascore.rs` | 336 | Not reviewed |  |
| `src/metric/hamming.rs` | 208 | Not reviewed |  |
| `src/metric/iteration.rs` | 105 | Not reviewed |  |
| `src/metric/loss.rs` | 92 | Read in part | TRAIN-M1, M2 |
| `src/metric/mae.rs` | 217 | Not reviewed |  |
| `src/metric/mcc.rs` | 506 | Not reviewed |  |
| `src/metric/memory_use.rs` | 125 | Not reviewed |  |
| `src/metric/mod.rs` | 89 | Not reviewed |  |
| `src/metric/mse.rs` | 217 | Not reviewed |  |
| `src/metric/optimizer/base.rs` | 18 | Not reviewed |  |
| `src/metric/optimizer/learning_rate.rs` | 110 | Not reviewed |  |
| `src/metric/optimizer/mod.rs` | 6 | Not reviewed |  |
| `src/metric/perplexity.rs` | 529 | Read in part | TRAIN-M1, M2 |
| `src/metric/precision.rs` | 269 | Not reviewed |  |
| `src/metric/processor/async_wrapper.rs` | 506 | Read in part | TRAIN-A1 |
| `src/metric/processor/base.rs` | 196 | Not reviewed |  |
| `src/metric/processor/error.rs` | 153 | Not reviewed |  |
| `src/metric/processor/full.rs` | 436 | Read in part | TRAIN-A1 |
| `src/metric/processor/metrics.rs` | 653 | Read in part | TRAIN-A1 |
| `src/metric/processor/minimal.rs` | 164 | Not reviewed |  |
| `src/metric/processor/mod.rs` | 100 | Not reviewed |  |
| `src/metric/processor/rl_metrics.rs` | 236 | Not reviewed |  |
| `src/metric/processor/rl_processor.rs` | 255 | Not reviewed |  |
| `src/metric/r2_score.rs` | 379 | Not reviewed |  |
| `src/metric/recall.rs` | 268 | Not reviewed |  |
| `src/metric/regression.rs` | 11 | Not reviewed |  |
| `src/metric/rl/cum_reward.rs` | 88 | Not reviewed |  |
| `src/metric/rl/ep_len.rs` | 88 | Not reviewed |  |
| `src/metric/rl/exploration_rate.rs` | 88 | Not reviewed |  |
| `src/metric/rl/mod.rs` | 7 | Not reviewed |  |
| `src/metric/rouge.rs` | 375 | Not reviewed |  |
| `src/metric/state.rs` | 459 | Read in part |  |
| `src/metric/store/aggregate.rs` | 303 | Not reviewed |  |
| `src/metric/store/base.rs` | 117 | Not reviewed |  |
| `src/metric/store/client.rs` | 171 | Skimmed |  |
| `src/metric/store/log.rs` | 74 | Not reviewed |  |
| `src/metric/store/mod.rs` | 9 | Not reviewed |  |
| `src/metric/top_k_acc.rs` | 290 | Skimmed | TRAIN-M3 |
| `src/metric/vision/afine/calibrators.rs` | 246 | Not reviewed |  |
| `src/metric/vision/afine/clip_attention.rs` | 134 | Not reviewed |  |
| `src/metric/vision/afine/clip_vit.rs` | 363 | Not reviewed |  |
| `src/metric/vision/afine/heads.rs` | 377 | Not reviewed |  |
| `src/metric/vision/afine/metric.rs` | 365 | Not reviewed |  |
| `src/metric/vision/afine/mod.rs` | 19 | Not reviewed |  |
| `src/metric/vision/afine/quick_gelu.rs` | 65 | Not reviewed |  |
| `src/metric/vision/afine/weights.rs` | 256 | Not reviewed |  |
| `src/metric/vision/dice.rs` | 649 | Not reviewed |  |
| `src/metric/vision/dists/l2pool.rs` | 160 | Not reviewed |  |
| `src/metric/vision/dists/metric.rs` | 487 | Not reviewed |  |
| `src/metric/vision/dists/mod.rs` | 14 | Not reviewed |  |
| `src/metric/vision/dists/vgg16_l2pool.rs` | 169 | Not reviewed |  |
| `src/metric/vision/dists/weights.rs` | 125 | Not reviewed |  |
| `src/metric/vision/fid/inception.rs` | 482 | Not reviewed |  |
| `src/metric/vision/fid/metric.rs` | 345 | Not reviewed |  |
| `src/metric/vision/fid/mod.rs` | 13 | Not reviewed |  |
| `src/metric/vision/fid/weights.rs` | 70 | Not reviewed |  |
| `src/metric/vision/lpips/alexnet.rs` | 101 | Not reviewed |  |
| `src/metric/vision/lpips/metric.rs` | 829 | Not reviewed |  |
| `src/metric/vision/lpips/mod.rs` | 24 | Not reviewed |  |
| `src/metric/vision/lpips/squeezenet.rs` | 163 | Not reviewed |  |
| `src/metric/vision/lpips/vgg.rs` | 117 | Not reviewed |  |
| `src/metric/vision/lpips/weights.rs` | 239 | Not reviewed |  |
| `src/metric/vision/mod.rs` | 17 | Not reviewed |  |
| `src/metric/vision/ms_ssim.rs` | 980 | Not reviewed |  |
| `src/metric/vision/psnr.rs` | 603 | Not reviewed |  |
| `src/metric/vision/ssim.rs` | 885 | Not reviewed |  |
| `src/metric/wer.rs` | 292 | Not reviewed |  |
| `src/renderer/base.rs` | 123 | Not reviewed |  |
| `src/renderer/cli.rs` | 138 | Not reviewed |  |
| `src/renderer/mod.rs` | 33 | Not reviewed |  |
| `src/renderer/tui/base.rs` | 109 | Not reviewed |  |
| `src/renderer/tui/controls.rs` | 46 | Not reviewed |  |
| `src/renderer/tui/full_history.rs` | 470 | Not reviewed |  |
| `src/renderer/tui/metric_numeric.rs` | 863 | Not reviewed |  |
| `src/renderer/tui/metric_text.rs` | 290 | Not reviewed |  |
| `src/renderer/tui/mod.rs` | 23 | Not reviewed |  |
| `src/renderer/tui/plot_utils.rs` | 37 | Not reviewed |  |
| `src/renderer/tui/popup.rs` | 146 | Not reviewed |  |
| `src/renderer/tui/progress.rs` | 379 | Not reviewed |  |
| `src/renderer/tui/recent_history.rs` | 281 | Not reviewed |  |
| `src/renderer/tui/renderer.rs` | 734 | Skimmed |  |
| `src/renderer/tui/status.rs` | 175 | Not reviewed |  |
| `tests/checkpoint.rs` | 260 | Test file, not reviewed |  |
| `tests/common/mod.rs` | 164 | Test file, not reviewed |  |
| `tests/gradient_accumulation.rs` | 303 | Test file, not reviewed |  |
| `tests/interruption.rs` | 257 | Test file, not reviewed |  |
| `tests/module_lr_scheduler.rs` | 57 | Test file, not reviewed |  |
| `tests/optimizer_metrics.rs` | 239 | Test file, not reviewed |  |

#### 1.2.7 `burn-core` (53 files, 14,785 lines)

| File | Lines | Reading depth | Change IDs |
|---|---|---|---|
| `src/backend.rs` | 124 | Not reviewed |  |
| `src/config.rs` | 103 | Not reviewed |  |
| `src/data/dataloader/base.rs` | 156 | Not reviewed |  |
| `src/data/dataloader/batch.rs` | 436 | Read in part | CORE-D1, D2, TRAIN-D1 |
| `src/data/dataloader/batcher.rs` | 28 | Read closely | CORE-D1, D2, TRAIN-D1 |
| `src/data/dataloader/builder.rs` | 377 | Read in part | CORE-D1, D2, TRAIN-D1 |
| `src/data/dataloader/mod.rs` | 16 | Not reviewed |  |
| `src/data/dataloader/multithread.rs` | 744 | Read closely | CORE-D1, D2, TRAIN-D1 |
| `src/data/dataloader/split.rs` | 112 | Not reviewed |  |
| `src/data/dataloader/strategy.rs` | 189 | Read closely | CORE-D1, D2, TRAIN-D1 |
| `src/data/mod.rs` | 15 | Not reviewed |  |
| `src/lib.rs` | 119 | Not reviewed |  |
| `src/module/base.rs` | 1027 | Not reviewed |  |
| `src/module/display.rs` | 581 | Not reviewed |  |
| `src/module/lora.rs` | 598 | Not reviewed |  |
| `src/module/mod.rs` | 12 | Not reviewed |  |
| `src/module/parallel/base.rs` | 113 | Not reviewed |  |
| `src/module/parallel/layer.rs` | 13 | Not reviewed |  |
| `src/module/parallel/mod.rs` | 23 | Not reviewed |  |
| `src/module/parallel/model.rs` | 424 | Not reviewed |  |
| `src/module/parallel/parts.rs` | 201 | Not reviewed |  |
| `src/module/parallel/pipeline.rs` | 122 | Not reviewed |  |
| `src/module/parallel/placement.rs` | 502 | Not reviewed |  |
| `src/module/parallel/schedule.rs` | 251 | Not reviewed |  |
| `src/module/parallel/signal.rs` | 114 | Not reviewed |  |
| `src/module/param/base.rs` | 865 | Read in part | CORE-G1, R1, P1 |
| `src/module/param/constant.rs` | 245 | Not reviewed |  |
| `src/module/param/flag.rs` | 225 | Not reviewed |  |
| `src/module/param/group.rs` | 547 | Read in part | CORE-G1, R1, P1 |
| `src/module/param/id.rs` | 1 | Not reviewed |  |
| `src/module/param/lora.rs` | 71 | Not reviewed |  |
| `src/module/param/mod.rs` | 23 | Not reviewed |  |
| `src/module/param/primitive.rs` | 379 | Not reviewed |  |
| `src/module/param/reparameterization.rs` | 191 | Not reviewed |  |
| `src/module/param/reparameterization_dyn.rs` | 403 | Not reviewed |  |
| `src/module/param/running.rs` | 235 | Read in part | CORE-G1, R1, P1 |
| `src/module/param/sync_once_cell.rs` | 60 | Not reviewed |  |
| `src/module/param/tensor.rs` | 1096 | Read in part | CORE-G1, R1, P1 |
| `src/module/param/visitor.rs` | 43 | Not reviewed |  |
| `src/module/quantize.rs` | 152 | Not reviewed |  |
| `src/store/mod.rs` | 737 | Not reviewed |  |
| `src/tensor.rs` | 1 | Not reviewed |  |
| `tests/autodiff_signal.rs` | 111 | Test file, not reviewed |  |
| `tests/backend_extension_fusion.rs` | 461 | Test file, not reviewed |  |
| `tests/backend_extension_scalars.rs` | 96 | Test file, not reviewed |  |
| `tests/layer_placement.rs` | 336 | Test file, not reviewed |  |
| `tests/lazy_param_device.rs` | 57 | Test file, not reviewed |  |
| `tests/module_state.rs` | 136 | Test file, not reviewed |  |
| `tests/reparameterization.rs` | 265 | Test file, not reviewed |  |
| `tests/test_derive_config.rs` | 157 | Test file, not reviewed |  |
| `tests/test_derive_module.rs` | 1085 | Test file, not reviewed |  |
| `tests/test_derive_module_composition.rs` | 273 | Test file, not reviewed |  |
| `tests/test_record.rs` | 134 | Test file, not reviewed |  |

#### 1.2.8 `burn-tensor` (65 files, 26,180 lines)

| File | Lines | Reading depth | Change IDs |
|---|---|---|---|
| `examples/einsum.rs` | 52 | Not reviewed |  |
| `src/bridge/kind.rs` | 397 | Not reviewed |  |
| `src/bridge/mod.rs` | 5 | Not reviewed |  |
| `src/bridge/ops/autodiff.rs` | 33 | Not reviewed |  |
| `src/bridge/ops/base.rs` | 762 | Not reviewed |  |
| `src/bridge/ops/bool.rs` | 294 | Not reviewed |  |
| `src/bridge/ops/float.rs` | 1151 | Not reviewed |  |
| `src/bridge/ops/int.rs` | 569 | Not reviewed |  |
| `src/bridge/ops/math.rs` | 298 | Not reviewed |  |
| `src/bridge/ops/mod.rs` | 14 | Not reviewed |  |
| `src/bridge/ops/numeric.rs` | 538 | Not reviewed |  |
| `src/bridge/ops/ordered.rs` | 672 | Not reviewed |  |
| `src/device.rs` | 1702 | Not reviewed |  |
| `src/einsum_macros.rs` | 126 | Not reviewed |  |
| `src/environment.rs` | 240 | Not reviewed |  |
| `src/environment_bundle.rs` | 89 | Not reviewed |  |
| `src/execution.rs` | 106 | Not reviewed |  |
| `src/lib.rs` | 124 | Not reviewed |  |
| `src/remote.rs` | 168 | Not reviewed |  |
| `src/server.rs` | 158 | Not reviewed |  |
| `src/shape_macros.rs` | 134 | Not reviewed |  |
| `src/shard.rs` | 103 | Not reviewed |  |
| `src/tensor/activation/base.rs` | 787 | Read in part | TENSOR-A1 |
| `src/tensor/activation/mod.rs` | 3 | Not reviewed |  |
| `src/tensor/api/autodiff.rs` | 277 | Not reviewed |  |
| `src/tensor/api/base.rs` | 4020 | Not reviewed |  |
| `src/tensor/api/bool.rs` | 482 | Not reviewed |  |
| `src/tensor/api/cartesian_grid.rs` | 54 | Not reviewed |  |
| `src/tensor/api/cast.rs` | 144 | Read in part |  |
| `src/tensor/api/check.rs` | 2043 | Read in part |  |
| `src/tensor/api/collective.rs` | 236 | Not reviewed |  |
| `src/tensor/api/einsum/execution.rs` | 701 | Not reviewed |  |
| `src/tensor/api/einsum/mod.rs` | 82 | Not reviewed |  |
| `src/tensor/api/extension.rs` | 481 | Not reviewed |  |
| `src/tensor/api/float.rs` | 1486 | Not reviewed |  |
| `src/tensor/api/fmod.rs` | 90 | Not reviewed |  |
| `src/tensor/api/graph.rs` | 206 | Not reviewed |  |
| `src/tensor/api/int.rs` | 263 | Not reviewed |  |
| `src/tensor/api/mod.rs` | 39 | Not reviewed |  |
| `src/tensor/api/numeric.rs` | 1123 | Not reviewed |  |
| `src/tensor/api/options.rs` | 98 | Not reviewed |  |
| `src/tensor/api/orderable.rs` | 1276 | Not reviewed |  |
| `src/tensor/api/pad.rs` | 133 | Not reviewed |  |
| `src/tensor/api/shard.rs` | 206 | Not reviewed |  |
| `src/tensor/api/take.rs` | 96 | Not reviewed |  |
| `src/tensor/api/transaction.rs` | 86 | Not reviewed |  |
| `src/tensor/api/trunc.rs` | 41 | Not reviewed |  |
| `src/tensor/distributed.rs` | 50 | Not reviewed |  |
| `src/tensor/grid/affine_grid.rs` | 59 | Not reviewed |  |
| `src/tensor/grid/meshgrid.rs` | 104 | Not reviewed |  |
| `src/tensor/grid/mod.rs` | 68 | Not reviewed |  |
| `src/tensor/kind.rs` | 33 | Not reviewed |  |
| `src/tensor/loss/mod.rs` | 22 | Not reviewed |  |
| `src/tensor/mod.rs` | 49 | Not reviewed |  |
| `src/tensor/module.rs` | 2117 | Read in part |  |
| `src/tensor/quantization.rs` | 60 | Not reviewed |  |
| `src/tensor/report.rs` | 105 | Not reviewed |  |
| `src/tensor/stats/mod.rs` | 69 | Not reviewed |  |
| `src/wgpu.rs` | 317 | Not reviewed |  |
| `tests/device_settings.rs` | 27 | Test file, not reviewed |  |
| `tests/device_settings_default_creation.rs` | 17 | Test file, not reviewed |  |
| `tests/device_settings_explicit_creation.rs` | 19 | Test file, not reviewed |  |
| `tests/einsum_diagonal_dtype.rs` | 20 | Test file, not reviewed |  |
| `tests/einsum_macros.rs` | 578 | Test file, not reviewed |  |
| `tests/shape_macros.rs` | 278 | Test file, not reviewed |  |

#### 1.2.9 `burn-dispatch` (19 files, 7,506 lines)

| File | Lines | Reading depth | Change IDs |
|---|---|---|---|
| `build.rs` | 41 | Not reviewed |  |
| `src/backend.rs` | 1351 | Skimmed |  |
| `src/device.rs` | 824 | Read in part |  |
| `src/lib.rs` | 182 | Not reviewed |  |
| `src/macros.rs` | 578 | Read in part |  |
| `src/ops/activation.rs` | 63 | Skimmed |  |
| `src/ops/bool_tensor.rs` | 240 | Skimmed |  |
| `src/ops/collective.rs` | 193 | Skimmed |  |
| `src/ops/distributed.rs` | 156 | Skimmed |  |
| `src/ops/int_tensor.rs` | 567 | Skimmed |  |
| `src/ops/mod.rs` | 10 | Skimmed |  |
| `src/ops/module.rs` | 1001 | Skimmed |  |
| `src/ops/qtensor.rs` | 350 | Skimmed |  |
| `src/ops/tensor.rs` | 831 | Read in part |  |
| `src/ops/transaction.rs` | 28 | Skimmed |  |
| `src/ops/transfer.rs` | 200 | Skimmed |  |
| `src/remote_server.rs` | 124 | Skimmed |  |
| `src/shard.rs` | 177 | Skimmed |  |
| `src/tensor.rs` | 590 | Read in part |  |

#### 1.2.10 `burn-dataset` (33 files, 8,061 lines)

| File | Lines | Reading depth | Change IDs |
|---|---|---|---|
| `examples/hf_dataset.rs` | 22 | Not reviewed |  |
| `examples/speech_commands.rs` | 23 | Not reviewed |  |
| `src/audio/mod.rs` | 3 | Not reviewed |  |
| `src/audio/speech_commands.rs` | 208 | Not reviewed |  |
| `src/dataset/base.rs` | 127 | Read in part | DATASET-1, 2 |
| `src/dataset/dataframe.rs` | 508 | Not reviewed |  |
| `src/dataset/error.rs` | 32 | Not reviewed |  |
| `src/dataset/fake.rs` | 38 | Not reviewed |  |
| `src/dataset/in_memory.rs` | 250 | Read in part | DATASET-1, 2 |
| `src/dataset/iterator.rs` | 48 | Not reviewed |  |
| `src/dataset/mod.rs` | 27 | Not reviewed |  |
| `src/dataset/sqlite/de.rs` | 266 | Not reviewed |  |
| `src/dataset/sqlite/mod.rs` | 1633 | Not reviewed |  |
| `src/lib.rs` | 73 | Not reviewed |  |
| `src/nlp/ag_news.rs` | 213 | Not reviewed |  |
| `src/nlp/mod.rs` | 7 | Not reviewed |  |
| `src/nlp/text_folder.rs` | 420 | Not reviewed |  |
| `src/source/huggingface/downloader.rs` | 367 | Not reviewed |  |
| `src/source/huggingface/mod.rs` | 3 | Not reviewed |  |
| `src/source/mod.rs` | 3 | Not reviewed |  |
| `src/transform/composed.rs` | 61 | Not reviewed |  |
| `src/transform/mapper.rs` | 70 | Not reviewed |  |
| `src/transform/mod.rs` | 30 | Not reviewed |  |
| `src/transform/options.rs` | 199 | Not reviewed |  |
| `src/transform/partial.rs` | 264 | Not reviewed |  |
| `src/transform/sampler.rs` | 441 | Not reviewed |  |
| `src/transform/selection.rs` | 427 | Not reviewed |  |
| `src/transform/shuffle.rs` | 112 | Not reviewed |  |
| `src/transform/window.rs` | 320 | Not reviewed |  |
| `src/vision/cifar.rs` | 244 | Not reviewed |  |
| `src/vision/image_folder.rs` | 1249 | Not reviewed |  |
| `src/vision/mnist.rs` | 364 | Not reviewed |  |
| `src/vision/mod.rs` | 9 | Not reviewed |  |

#### 1.2.11 `burn-std` (36 files, 10,607 lines)

| File | Lines | Reading depth | Change IDs |
|---|---|---|---|
| `src/config/autodiff.rs` | 43 | Not reviewed |  |
| `src/config/base.rs` | 104 | Skimmed |  |
| `src/config/fusion.rs` | 117 | Not reviewed |  |
| `src/config/logger.rs` | 186 | Not reviewed |  |
| `src/config/mod.rs` | 14 | Not reviewed |  |
| `src/config/remote.rs` | 83 | Not reviewed |  |
| `src/data/compare.rs` | 530 | Not reviewed |  |
| `src/data/mod.rs` | 5 | Not reviewed |  |
| `src/data/tensor/base.rs` | 1575 | Not reviewed |  |
| `src/data/tensor/conversion.rs` | 488 | Not reviewed |  |
| `src/data/tensor/mod.rs` | 6 | Not reviewed |  |
| `src/data/tensor/view.rs` | 337 | Not reviewed |  |
| `src/device_settings.rs` | 185 | Not reviewed |  |
| `src/distributed.rs` | 283 | Not reviewed |  |
| `src/distribution.rs` | 125 | Not reviewed |  |
| `src/element/base.rs` | 329 | Not reviewed |  |
| `src/element/cast.rs` | 705 | Not reviewed |  |
| `src/element/mod.rs` | 10 | Not reviewed |  |
| `src/element/scalar.rs` | 123 | Not reviewed |  |
| `src/id.rs` | 153 | Skimmed |  |
| `src/lib.rs` | 134 | Not reviewed |  |
| `src/network.rs` | 57 | Not reviewed |  |
| `src/ops.rs` | 887 | Not reviewed |  |
| `src/random.rs` | 61 | Skimmed |  |
| `src/runtime_kind.rs` | 62 | Not reviewed |  |
| `src/tensor/container.rs` | 99 | Not reviewed |  |
| `src/tensor/dtype.rs` | 408 | Not reviewed |  |
| `src/tensor/layout.rs` | 242 | Not reviewed |  |
| `src/tensor/matmul.rs` | 352 | Not reviewed |  |
| `src/tensor/mod.rs` | 421 | Not reviewed |  |
| `src/tensor/quantization/base.rs` | 771 | Not reviewed |  |
| `src/tensor/quantization/mod.rs` | 6 | Not reviewed |  |
| `src/tensor/quantization/packing.rs` | 418 | Not reviewed |  |
| `src/tensor/shape.rs` | 271 | Skimmed |  |
| `src/tensor/slice.rs` | 937 | Not reviewed |  |
| `tests/config.rs` | 80 | Test file, not reviewed |  |

### 1.3 Other crates (no change proposed; all files listed)

These were not reviewed in detail, with the exceptions noted in section 3.8. They are listed here so every file in the workspace is accounted for. `burn-cubecl`, `burn-cubecl-fusion`, `burn-fusion` and `burn-cpu` are the separate CubeCL CPU backend: none of the Flex findings apply to it and it has not been analyzed here.


**`burn-cubecl`** (160 files, 31,827 lines), all not reviewed:

- `examples/`: `matmul_tune_probe.rs`, `swiglu_tune_probe.rs`
- `src/`: `backend.rs`, `element.rs`, `execution.rs`, `fusion.rs`, `lib.rs`, `tune_key.rs`
- `src/fusion/`: `elector.rs`, `registry.rs`
- `src/kernel/attention/`: `backward.rs`, `base.rs`, `cache.rs`, `mod.rs`, `tile.rs`
- `src/kernel/attention/tune/`: `backward.rs`, `forward.rs`, `mod.rs`
- `src/kernel/`: `binary.rs`, `binary_float.rs`, `binary_int.rs`, `clamp.rs`, `comparison.rs`, `contiguous.rs`, `cross.rs`, `ctc.rs`, `memory_order.rs`, `mod.rs`, `unary_float.rs`, `unary_int.rs`, `unary_numeric.rs`, `utils.rs`
- `src/kernel/cast/`: `base.rs`, `bool_cast.rs`, `mod.rs`
- `src/kernel/conv/backward_data/`: `fallback.rs`, `mod.rs`, `stride_phases.rs`, `tune.rs`
- `src/kernel/conv/backward_data/implicit_gemm/`: `launch.rs`, `mod.rs`
- `src/kernel/conv/backward_weight/`: `depthwise.rs`, `fallback.rs`, `mod.rs`, `split_implicit.rs`, `tune.rs`
- `src/kernel/conv/backward_weight/implicit_gemm/`: `launch.rs`, `mod.rs`
- `src/kernel/conv/`: `base.rs`, `deform_conv2d.rs`, `deform_conv_transpose2d.rs`, `direct.rs`, `im2col.rs`, `mod.rs`, `tune_key.rs`, `unit.rs`
- `src/kernel/conv/conv_transpose2d/`: `base.rs`, `col2im.rs`, `mod.rs`, `transpose_direct.rs`, `tune.rs`
- `src/kernel/conv/conv_transpose3d/`: `base.rs`, `col2im.rs`, `mod.rs`, `transpose_direct.rs`, `tune.rs`
- `src/kernel/conv/forward/`: `depthwise.rs`, `mod.rs`, `tune.rs`
- `src/kernel/conv/forward/implicit_gemm/`: `launch.rs`, `mod.rs`
- `src/kernel/conv/tile/`: `mod.rs`, `tune.rs`
- `src/kernel/fft/`: `base.rs`, `mod.rs`
- `src/kernel/grid_sample/`: `base.rs`, `bilinear.rs`, `mod.rs`
- `src/kernel/index/`: `flip.rs`, `gather.rs`, `gather_nd.rs`, `mod.rs`, `repeat_dim.rs`, `scatter.rs`, `scatter_nd.rs`, `select.rs`, `select_assign.rs`, `slice.rs`, `slice_assign.rs`
- `src/kernel/interpolate/`: `base.rs`, `mod.rs`, `tune.rs`
- `src/kernel/mask/`: `base.rs`, `mask_fill.rs`, `mask_where.rs`, `mod.rs`
- `src/kernel/matmul/`: `base.rs`, `mod.rs`, `tile.rs`, `utils.rs`
- `src/kernel/matmul/tune/`: `base.rs`, `block_scaled.rs`, `candidate.rs`, `few_rows.rs`, `floor.rs`, `many_rows.rs`, `mod.rs`, `packed_candidate.rs`, `roofline.rs`, `tests.rs`
- `src/kernel/pool/`: `avg_pool3d.rs`, `base.rs`, `max_pool3d.rs`, `mod.rs`
- `src/kernel/prng/`: `bernoulli.rs`, `mod.rs`, `normal.rs`, `uniform.rs`
- `src/kernel/quantization/`: `dequantize.rs`, `mod.rs`, `quantize.rs`
- `src/kernel/reduce/`: `base.rs`, `mod.rs`
- `src/kernel/reduce/tune/`: `dims_plan.rs`, `mod.rs`, `routines.rs`
- `src/kernel/rms_norm/`: `mod.rs`, `tune.rs`
- `src/kernel/swiglu/`: `mod.rs`, `tune.rs`
- `src/ops/`: `activation.rs`, `base.rs`, `bool_tensor.rs`, `collective.rs`, `distributed.rs`, `int_tensor.rs`, `mod.rs`, `module.rs`, `numeric.rs`, `qtensor.rs`, `tensor.rs`, `transaction.rs`
- `src/template/`: `base.rs`, `mod.rs`, `source.rs`
- `src/tensor/`: `base.rs`, `mod.rs`, `quantization.rs`, `stored.rs`
- `src/tune/`: `base.rs`, `checks.rs`, `group.rs`, `kernel.rs`, `mod.rs`, `prediction.rs`, `predictor.rs`, `priority.rs`, `roofline.rs`, `tests.rs`, `worker.rs`

**`burn-cubecl-fusion`** (59 files, 15,071 lines), all not reviewed:

- `src/`: `base.rs`, `elector.rs`, `inspect.rs`, `lib.rs`, `tune.rs`
- `src/engine/codegen/`: `base.rs`, `io.rs`, `ir.rs`, `kernel.rs`, `mod.rs`, `tensor.rs`, `view.rs`
- `src/engine/`: `fuser.rs`, `mod.rs`, `scoring.rs`, `settings.rs`
- `src/engine/launch/`: `base.rs`, `executor.rs`, `input.rs`, `layout.rs`, `mod.rs`, `output.rs`, `plan.rs`, `runner.rs`
- `src/engine/launch/vectorization/`: `axis.rs`, `base.rs`, `mod.rs`, `planner.rs`
- `src/engine/tile/`: `mod.rs`, `read.rs`
- `src/engine/trace/`: `base.rs`, `block.rs`, `fuser.rs`, `mod.rs`
- `src/optim/`: `base.rs`, `mod.rs`
- `src/optim/elemwise/`: `fuser.rs`, `mod.rs`, `optimization.rs`
- `src/optim/matmul/`: `args.rs`, `fuser.rs`, `mod.rs`, `optimization.rs`
- `src/optim/matmul/tile/`: `mod.rs`, `operand.rs`, `runner.rs`, `sink.rs`
- `src/optim/nhwc_relayout/`: `fuser.rs`, `mod.rs`, `optimization.rs`
- `src/optim/reduce/`: `fuser.rs`, `mod.rs`, `optimization.rs`, `tune.rs`
- `src/optim/reduce_broadcasted/fuser/`: `base.rs`, `block.rs`, `mod.rs`
- `src/optim/reduce_broadcasted/`: `mod.rs`, `optimization.rs`

**`burn-fusion`** (62 files, 27,569 lines), all not reviewed:

- `src/`: `backend.rs`, `client.rs`, `custom.rs`, `inspect.rs`, `lib.rs`, `observer.rs`, `op.rs`, `server.rs`
- `src/ops/`: `activation.rs`, `base.rs`, `binary.rs`, `bool_tensor.rs`, `collective.rs`, `distributed.rs`, `int_tensor.rs`, `mod.rs`, `module.rs`, `qtensor.rs`, `tensor.rs`, `transaction.rs`, `unary.rs`
- `src/search/`: `block.rs`, `merging.rs`, `mod.rs`, `testing.rs`
- `src/search/graph/`: `dag.rs`, `lifetime.rs`, `mod.rs`, `node.rs`, `subgraph.rs`, `tests.rs`
- `src/search/optimization/`: `blocks.rs`, `mod.rs`, `stream.rs`, `tests.rs`
- `src/stream/`: `base.rs`, `context.rs`, `memory_checks.rs`, `mod.rs`, `multi.rs`
- `src/stream/execution/`: `base.rs`, `explorer.rs`, `mod.rs`, `ordering.rs`, `policy.rs`, `processor.rs`, `tests.rs`, `trace.rs`, `validator.rs`
- `src/stream/execution/scope/`: `base.rs`, `mod.rs`
- `src/stream/multi/`: `tests.rs`
- `src/stream/queue/`: `base.rs`, `execution.rs`, `mod.rs`
- `src/stream/store/`: `base.rs`, `index.rs`, `mod.rs`
- `src/tensor/`: `base.rs`, `deferred.rs`, `held.rs`, `mod.rs`

**`burn-cpu`** (1 files, 60 lines), all not reviewed:

- `src/`: `lib.rs`

**`burn-ir`** (8 files, 9,039 lines), all not reviewed:

- `src/`: `backend.rs`, `builder.rs`, `graph.rs`, `handle.rs`, `lib.rs`, `operation.rs`, `scalar.rs`, `tensor.rs`

**`burn-router`** (26 files, 11,222 lines), all not reviewed:

- `src/`: `backend.rs`, `captured_graph.rs`, `custom_op.rs`, `fusion.rs`, `graph.rs`, `interpreter.rs`, `lib.rs`, `tensor.rs`
- `src/bridge/`: `base.rs`, `mod.rs`
- `src/channel/`: `base.rs`, `mod.rs`
- `src/client/`: `base.rs`, `mod.rs`
- `src/ops/`: `activation.rs`, `binary.rs`, `bool_tensor.rs`, `collective.rs`, `distributed.rs`, `int_tensor.rs`, `mod.rs`, `module.rs`, `qtensor.rs`, `tensor.rs`, `transaction.rs`, `unary.rs`

**`burn-store`** (66 files, 17,195 lines), all not reviewed:

- `benches/`: `resnet18_loading.rs`, `unified_loading.rs`, `unified_saving.rs`, `zero_copy_loading.rs`
- `examples/`: `burnpack_inspect.rs`, `half_precision.rs`
- `pytorch-tests/src/`: `lib.rs`
- `pytorch-tests/tests/batch_norm/`: `mod.rs`
- `pytorch-tests/tests/boolean/`: `mod.rs`
- `pytorch-tests/tests/buffer/`: `mod.rs`
- `pytorch-tests/tests/complex_nested/`: `mod.rs`
- `pytorch-tests/tests/config/`: `mod.rs`
- `pytorch-tests/tests/conv1d/`: `mod.rs`
- `pytorch-tests/tests/conv2d/`: `mod.rs`
- `pytorch-tests/tests/conv_transpose1d/`: `mod.rs`
- `pytorch-tests/tests/conv_transpose2d/`: `mod.rs`
- `pytorch-tests/tests/embedding/`: `mod.rs`
- `pytorch-tests/tests/enum_module/`: `mod.rs`
- `pytorch-tests/tests/group_norm/`: `mod.rs`
- `pytorch-tests/tests/integer/`: `mod.rs`
- `pytorch-tests/tests/keep_indices/`: `mod.rs`
- `pytorch-tests/tests/key_remap/`: `mod.rs`
- `pytorch-tests/tests/key_remap_chained/`: `mod.rs`
- `pytorch-tests/tests/layer_norm/`: `mod.rs`
- `pytorch-tests/tests/linear/`: `mod.rs`
- `pytorch-tests/tests/missing_module_field/`: `mod.rs`
- `pytorch-tests/tests/non_contiguous_indexes/`: `mod.rs`
- `pytorch-tests/tests/`: `test_mod.rs`
- `pytorch-tests/tests/top_level_key/`: `mod.rs`
- `safetensors-tests/src/`: `lib.rs`
- `safetensors-tests/tests/multi_layer/`: `mod.rs`
- `safetensors-tests/tests/`: `test_mod.rs`
- `src/`: `adapter.rs`, `applier.rs`, `apply_result.rs`, `bridge.rs`, `burnpack.rs`, `collector.rs`, `filter.rs`, `keyremapper.rs`, `lib.rs`, `tensor.rs`, `traits.rs`
- `src/pytorch/`: `mod.rs`, `store.rs`
- `src/pytorch/tests/`: `mod.rs`
- `src/pytorch/tests/store/`: `mod.rs`
- `src/safetensors/`: `mod.rs`, `store.rs`
- `src/safetensors/tests/`: `adapter.rs`, `direct_access.rs`, `error_handling.rs`, `file_io.rs`, `filtering.rs`, `integration.rs`, `metadata.rs`, `mixed_datatypes.rs`, `mod.rs`, `pytorch_import.rs`, `round_trip.rs`
- `tests/`: `apply_dtype.rs`, `apply_unwind.rs`, `burnpack_store.rs`, `direct_writer.rs`, `pwff_activation.rs`, `safetensors_atomic_save.rs`

**`burn-pack`** (12 files, 3,735 lines), all not reviewed:

- `src/`: `atomic.rs`, `base.rs`, `lib.rs`, `reader.rs`, `tensor.rs`, `writer.rs`
- `tests/`: `alignment.rs`, `errors.rs`, `header.rs`, `lazy_writer.rs`, `round_trip.rs`
- `tests/common/`: `mod.rs`

**`burn-capture`** (2 files, 1,487 lines), all not reviewed:

- `src/`: `capture.rs`, `lib.rs`

**`burn-remote`** (69 files, 17,422 lines), all not reviewed:

- `src/client/`: `base.rs`, `channel.rs`, `custom_op.rs`, `error.rs`, `host.rs`, `host_link.rs`, `link.rs`, `mod.rs`, `runner.rs`, `runtime.rs`, `service.rs`
- `src/client/service/`: `batch.rs`, `conn.rs`, `pending.rs`, `registry.rs`, `writer.rs`
- `src/`: `credential.rs`, `lib.rs`, `metrics.rs`, `runtime.rs`, `telemetry.rs`, `time.rs`
- `src/server/`: `authorize.rs`, `backend.rs`, `capture.rs`, `device_query.rs`, `error.rs`, `execution.rs`, `link_probe.rs`, `local_comm.rs`, `logging.rs`, `mod.rs`, `pump.rs`, `session.rs`, `settings.rs`, `spawn.rs`, `streams.rs`, `transfer.rs`, `transport.rs`, `worker.rs`
- `src/server/service/`: `base.rs`, `mod.rs`
- `src/shared/`: `buffer.rs`, `encode.rs`, `mod.rs`, `rate.rs`, `task.rs`
- `src/transport/`: `error.rs`, `identity.rs`, `link.rs`, `message.rs`, `mod.rs`
- `src/transport/iroh/`: `host.rs`, `identity.rs`, `link.rs`, `mod.rs`, `node.rs`, `protocol.rs`, `relays.rs`, `server.rs`, `transfer.rs`
- `src/transport/websocket/`: `link.rs`, `mod.rs`, `server.rs`, `transfer.rs`
- `tests/common/`: `mod.rs`
- `tests/`: `graph_capture.rs`, `iroh.rs`, `websocket.rs`

**`burn-shard`** (30 files, 7,637 lines), all not reviewed:

- `src/backend/`: `channel.rs`, `classify.rs`, `client.rs`, `collective.rs`, `custom_ops.rs`, `device.rs`, `graph.rs`, `interpreter.rs`, `mod.rs`, `plan.rs`, `shardings.rs`, `shards.rs`, `tensor.rs`
- `src/`: `kind.rs`, `lib.rs`, `resharding.rs`, `sharding.rs`
- `src/rules/`: `along_dim.rs`, `attention.rs`, `elementwise.rs`, `grid_sample.rs`, `index.rs`, `index_nd.rs`, `layout.rs`, `matmul.rs`, `mod.rs`, `reduce.rs`, `reshape.rs`
- `tests/`: `shard_backend.rs`, `tensor.rs`

**`burn-communication`** (9 files, 1,591 lines), all not reviewed:

- `src/`: `base.rs`, `external_comm.rs`, `lib.rs`, `util.rs`
- `src/websocket/`: `base.rs`, `client.rs`, `mod.rs`, `server.rs`
- `tests/`: `websocket_server.rs`

**`burn-signal`** (27 files, 4,304 lines), all not reviewed:

- `benches/common/`: `mod.rs`
- `benches/`: `fft_ops.rs`
- `src/backends/`: `autodiff.rs`, `cubecl.rs`, `flex.rs`, `fusion.rs`, `mod.rs`, `router.rs`
- `src/`: `custom.rs`, `lib.rs`, `ops.rs`
- `src/functions/`: `blackman_window.rs`, `fft.rs`, `hamming_window.rs`, `hann_window.rs`, `mod.rs`, `stft.rs`
- `tests/`: `backend.rs`, `capture.rs`, `remote.rs`
- `tests/backend/`: `blackman_window.rs`, `fft.rs`, `hamming_window.rs`, `hann_window.rs`, `mod.rs`, `rfft.rs`, `stft.rs`

**`burn-linalg`** (38 files, 10,063 lines), all not reviewed:

- `src/`: `check.rs`, `cholesky.rs`, `cholesky_cpu.rs`, `cholesky_gpu.rs`, `lib.rs`, `ops.rs`, `solve_cubecl.rs`, `solve_host.rs`, `solve_ops.rs`, `svd_host.rs`
- `src/functions/`: `cholesky.rs`, `cosine_similarity.rs`, `det.rs`, `diag.rs`, `lu.rs`, `matvec.rs`, `mod.rs`, `outer.rs`, `qr.rs`, `solve.rs`, `svd.rs`, `trace.rs`, `vector_norm.rs`
- `src/solve_cubecl/`: `benchmarks.rs`
- `tests/`: `backend.rs`
- `tests/backend/`: `cholesky.rs`, `cosine_similarity.rs`, `det.rs`, `diag.rs`, `lu.rs`, `matvec.rs`, `mod.rs`, `outer.rs`, `qr.rs`, `solve.rs`, `svd.rs`, `trace.rs`, `vector_norm.rs`

**`burn-vision`** (51 files, 11,720 lines), all not reviewed:

- `src/backends/cpu/`: `base.rs`, `connected_components.rs`, `mod.rs`, `nms.rs`, `ops.rs`
- `src/backends/cpu/connected_components/spaghetti/`: `Spaghetti_center_line_forest_code.rs`, `Spaghetti_first_line_forest_code.rs`, `Spaghetti_forest_labels.rs`, `Spaghetti_last_line_forest_code.rs`, `Spaghetti_single_line_forest_code.rs`, `mod.rs`
- `src/backends/cpu/connected_components/spaghetti_4c/`: `Spaghetti4C_center_line_forest_code.rs`, `Spaghetti4C_first_line_forest_code.rs`, `Spaghetti4C_forest_labels.rs`, `mod.rs`
- `src/backends/cpu/median/`: `autodiff.rs`, `base.rs`, `histogram.rs`, `mod.rs`, `network.rs`
- `src/backends/cpu/morphology/`: `filter.rs`, `filter_engine.rs`, `mod.rs`
- `src/backends/cube/connected_components/`: `hardware_accelerated.rs`, `mod.rs`, `prefix_sum.rs`
- `src/backends/cube/`: `mod.rs`, `ops.rs`
- `src/backends/`: `mod.rs`
- `src/`: `base.rs`, `color.rs`, `filter.rs`, `lib.rs`, `tensor.rs`
- `src/filter/`: `median_tests.rs`
- `src/loss/gram_matrix/`: `gram_matrix_loss.rs`, `mod.rs`, `vgg19.rs`, `weights.rs`
- `src/loss/`: `mod.rs`
- `src/ops/`: `base.rs`, `mod.rs`
- `src/transform/`: `mod.rs`, `transform2d.rs`
- `src/utils/`: `mod.rs`, `save.rs`
- `tests/common/`: `mod.rs`
- `tests/`: `connected_components.rs`, `median_dtype.rs`, `morphology.rs`, `nms.rs`

**`burn-einsum`** (2 files, 1,113 lines), all not reviewed:

- `src/`: `lib.rs`, `plan.rs`

**`burn-rl`** (9 files, 1,235 lines), all not reviewed:

- `src/environment/`: `base.rs`, `mod.rs`
- `src/`: `lib.rs`
- `src/policy/`: `async_policy.rs`, `base.rs`, `mod.rs`
- `src/transition_buffer/`: `base.rs`, `mod.rs`, `slice_access.rs`

**`burn-instrument`** (30 files, 8,702 lines), all not reviewed:

- `src/`: `bounds.rs`, `component_path.rs`, `label.rs`, `lib.rs`, `observed.rs`, `observer.rs`, `peaks.rs`, `tests.rs`
- `src/breakdown/`: `base.rs`, `file.rs`, `fused_elsewhere.rs`, `mod.rs`, `nanoseconds.rs`
- `src/instrument/`: `base.rs`, `collective_ledger.rs`, `component_tree.rs`, `cursor.rs`, `devices.rs`, `members.rs`, `mod.rs`, `origins.rs`, `pricing.rs`, `recorder.rs`, `test_observation.rs`, `timing.rs`, `watching.rs`
- `tests/`: `fusion_attribution.rs`, `measure.rs`, `sharded_collectives.rs`, `split_devices.rs`

**`burn-instrument-report`** (25 files, 5,432 lines), all not reviewed:

- `src/`: `comparison.rs`, `components.rs`, `lib.rs`, `main.rs`, `millis.rs`, `reading.rs`, `served_by.rs`, `share.rs`
- `src/report/`: `base.rs`, `mod.rs`, `tests.rs`
- `src/report/table/`: `base.rs`, `components.rs`, `device.rs`, `members.rs`, `merges.rs`, `method.rs`, `mod.rs`, `recoverable.rs`, `roofline_note.rs`, `totals.rs`, `worklist.rs`
- `src/roofline/`: `base.rs`, `mod.rs`, `run.rs`

**`burn-instrument-macros`** (2 files, 370 lines), all not reviewed:

- `src/`: `compute.rs` (Read in part (the `#[compute]` macro: bounds are evaluated lazily)), `lib.rs`

**`burn-derive`** (20 files, 3,423 lines), all not reviewed:

- `src/autodiff_signal/`: `mod.rs`
- `src/config/`: `analyzer.rs`, `analyzer_enum.rs`, `analyzer_struct.rs`, `base.rs`, `mod.rs`
- `src/einsum/`: `mod.rs`
- `src/`: `lib.rs`, `record_state.rs`
- `src/module/`: `base.rs`, `codegen.rs`, `codegen_enum.rs`, `codegen_struct.rs`, `display.rs`, `generics.rs`, `mod.rs`
- `src/shape/`: `mod.rs`
- `src/shared/`: `enum_variant.rs`, `field.rs`, `mod.rs`

**`burn-backend-extension`** (10 files, 5,719 lines), all not reviewed:

- `src/`: `catalog.rs`, `derive.rs`, `dispatch.rs`, `extension.rs`, `fusion.rs`, `ir.rs`, `lib.rs`, `parse.rs`, `remote.rs`, `routing.rs`

**`burn-backend-tests`** (486 files, 70,664 lines), all not reviewed:

- `benches/`: `attention.rs`, `binary_ops.rs`, `cat_max_min_ops.rs`, `comparison_ops.rs`, `conv_ops.rs`, `conv_transpose_ops.rs`, `cross_unfold_ops.rs`, `cumulative_ops.rs`, `default_ops.rs`, `deform_conv_ops.rs`, `gather_scatter_ops.rs`, `int_ops.rs`, `interpolate_ops.rs`, `matmul.rs`, `norm_ops.rs`, `pool_ops.rs`, `quantization_ops.rs`, `reduce_ops.rs`, `slice_ops.rs`, `softmax_ops.rs`, `unary_ops.rs`
- `benches/common/`: `mod.rs`
- `tests/`: `autodiff.rs`, `autodiff_f16.rs`, `autodiff_transfer.rs`, `bool_transfer.rs`, `compute_environment.rs`, `cubecl.rs`, `device_queries.rs`, `execution_mode.rs`, `gather_tune.rs`, `graph_capture.rs`, `ir_capture.rs`, `memory_cleaning.rs`, `tensor.rs`, `tensor_f16.rs`
- `tests/autodiff/`: `abs.rs`, `adaptive_avgpool1d.rs`, `adaptive_avgpool2d.rs`, `adaptive_avgpool3d.rs`, `add.rs`, `aggregation.rs`, `attention.rs`, `avgpool1d.rs`, `avgpool2d.rs`, `avgpool3d.rs`, `backward.rs`, `batch_norm.rs`, `bridge.rs`, `broadcast.rs`, `cast.rs`, `cat.rs`, `ceil.rs`, `checkpoint.rs`, `complex.rs`, `context.rs`, `conv1d.rs`, `conv2d.rs`, `conv3d.rs`, `conv_transpose1d.rs`, `conv_transpose2d.rs`, `conv_transpose3d.rs`, `cross.rs`, `cross_entropy.rs`, `ctc.rs`, `cummax.rs`, `cummin.rs`, `cumprod.rs`, `cumsum.rs`, `deform_conv2d.rs`, `div.rs`, `einsum.rs`, `erf.rs`, `exp.rs`, `expand.rs`, `flip.rs`, `floor.rs`, `fmod.rs`, `gather_scatter.rs`, `gather_scatter_nd.rs`, `gelu.rs`, `gradients.rs`, `graph_reuse.rs`, `hypot.rs`, `linear.rs`, `log.rs`, `log1p.rs`, `log_sigmoid.rs`, `mask.rs`, `mask_select.rs`, `matmul.rs`, `maxmin.rs`, `maxpool1d.rs`, `maxpool2d.rs`, `maxpool3d.rs`, `memory_management.rs`, `mod.rs`, `mul.rs`, `multithread.rs`, `nearest_interpolate.rs`, `neg.rs`, `nonzero.rs`, `permute.rs`, `pow.rs`, `quantization.rs`, `recip.rs`, `relu.rs`, `remainder.rs`, `repeat_dim.rs`, `reshape.rs`, `round.rs`, `select.rs`, `sigmoid.rs`, `sign.rs`, `slice.rs`, `slice_assign.rs`, `softmax.rs`, `softplus.rs`, `sort.rs`, `sqrt.rs`, `sub.rs`, `topk.rs`, `transpose.rs`, `trig.rs`, `unfold.rs`
- `tests/common/`: `autodiff.rs`, `backend.rs`, `tensor.rs`
- `tests/cubecl/`: `avg_pool2d.rs`, `bernoulli.rs`, `broadcast.rs`, `cast.rs`, `cat.rs`, `clamp.rs`, `collective_scope.rs`, `collective_skip.rs`, `contiguous.rs`, `conv1d.rs`, `conv2d.rs`, `conv3d.rs`, `conv_backward_data.rs`, `conv_transpose2d.rs`, `conv_transpose3d.rs`, `cross.rs`, `gather.rs`, `interpolate_nearest.rs`, `mask_fill.rs`, `mask_where.rs`, `matmul.rs`, `max_pool2d.rs`, `max_pool2d_backward.rs`, `mod.rs`, `normal.rs`, `reduce.rs`, `repeat_dim.rs`, `scatter.rs`, `scatter_nd.rs`, `select.rs`, `select_assign.rs`, `slice.rs`, `slice_assign.rs`, `unary.rs`, `uniform.rs`
- `tests/cubecl/quantization/`: `bytes.rs`, `mod.rs`, `quantize_dequantize.rs`, `reshape.rs`, `slice.rs`
- `tests/fusion/`: `cat.rs`, `conv_transpose.rs`, `dequantize.rs`, `fusion_f16_broadcast.rs`, `fusion_f16_write_vectorization.rs`, `fusion_shape.rs`, `gather.rs`, `inplace.rs`, `int_bitwise.rs`, `matmul.rs`, `matmul_epilogue_view.rs`, `mod.rs`, `nhwc_relayout.rs`, `padded_layout.rs`, `pair_extrema.rs`, `reduce_broadcasted.rs`, `reduce_logical.rs`, `select.rs`
- `tests/tensor/bool/`: `mod.rs`
- `tests/tensor/bool/ops/`: `all.rs`, `any.rs`, `argwhere_nonzero.rs`, `cast.rs`, `cat.rs`, `comparison.rs`, `create_like.rs`, `expand.rs`, `flip.rs`, `full.rs`, `gather_scatter.rs`, `gather_scatter_nd.rs`, `init.rs`, `logical.rs`, `mask.rs`, `mask_select.rs`, `mod.rs`, `movedim.rs`, `permute.rs`, `repeat.rs`, `repeat_dim.rs`, `reshape.rs`, `select.rs`, `stack.rs`, `take.rs`, `transpose.rs`, `tri_mask.rs`, `unfold.rs`
- `tests/tensor/`: `clone_invariance.rs`, `collective.rs`, `extract_inplace.rs`, `mod.rs`, `multi_threads.rs`
- `tests/tensor/float/activation/`: `celu.rs`, `elu.rs`, `gelu.rs`, `glu.rs`, `hard_sigmoid.rs`, `hardtanh.rs`, `leaky_relu.rs`, `log_sigmoid.rs`, `log_softmax.rs`, `mish.rs`, `mod.rs`, `prelu.rs`, `quiet_softmax.rs`, `relu.rs`, `relu6.rs`, `selu.rs`, `sigmoid.rs`, `silu.rs`, `softmax.rs`, `softmin.rs`, `softplus.rs`, `softsign.rs`, `tanh_activation.rs`, `tanhshrink.rs`, `threshold.rs`, `thresholded_relu.rs`
- `tests/tensor/float/grid/`: `affine_grid.rs`, `meshgrid.rs`, `mod.rs`
- `tests/tensor/float/`: `mod.rs`, `primitive.rs`
- `tests/tensor/float/module/`: `adaptive_avgpool1d.rs`, `adaptive_avgpool2d.rs`, `adaptive_avgpool3d.rs`, `attention.rs`, `attention_cache.rs`, `avgpool1d.rs`, `avgpool2d.rs`, `avgpool3d.rs`, `batch_norm.rs`, `bicubic_interpolate.rs`, `bilinear_interpolate.rs`, `conv1d.rs`, `conv2d.rs`, `conv3d.rs`, `conv_transpose1d.rs`, `conv_transpose2d.rs`, `conv_transpose3d.rs`, `ctc.rs`, `deform_conv2d.rs`, `fold4d.rs`, `forward.rs`, `lanczos3_interpolate.rs`, `linear.rs`, `maxpool1d.rs`, `maxpool2d.rs`, `maxpool3d.rs`, `mod.rs`, `nearest_interpolate.rs`, `unfold4d.rs`
- `tests/tensor/float/ops/`: `abs.rs`, `add.rs`, `aggregation.rs`, `all.rs`, `any.rs`, `arg.rs`, `cast.rs`, `cat.rs`, `categorical.rs`, `ceil.rs`, `chunk.rs`, `clamp.rs`, `close.rs`, `comparison.rs`, `create_like.rs`, `cross.rs`, `cumulative.rs`, `div.rs`, `dot.rs`, `einsum.rs`, `erf.rs`, `exp.rs`, `expand.rs`, `finite.rs`, `flatten.rs`, `flip.rs`, `floor.rs`, `fmod.rs`, `full.rs`, `gather_scatter.rs`, `gather_scatter_nd.rs`, `grid_sample.rs`, `hypot.rs`, `inf.rs`, `init.rs`, `iter_dim.rs`, `log.rs`, `log1p.rs`, `mask.rs`, `mask_select.rs`, `matmul.rs`, `maxmin.rs`, `mod.rs`, `movedim.rs`, `mul.rs`, `nan.rs`, `narrow.rs`, `neg.rs`, `negative_dims.rs`, `one_hot.rs`, `padding.rs`, `permute.rs`, `permuted_operands.rs`, `powf.rs`, `powf_scalar.rs`, `powi_scalar.rs`, `prod.rs`, `random.rs`, `recip.rs`, `reduce_dims.rs`, `remainder.rs`, `repeat.rs`, `repeat_dim.rs`, `reshape.rs`, `round.rs`, `select.rs`, `sign.rs`, `slice.rs`, `slice_assign.rs`, `sort_argsort.rs`, `split.rs`, `sqrt.rs`, `square.rs`, `squeeze.rs`, `stack.rs`, `sub.rs`, `take.rs`, `topk.rs`, `transaction.rs`, `transpose.rs`, `tri.rs`, `trig.rs`, `trunc.rs`, `unfold.rs`
- `tests/tensor/float/quantization/`: `accuracy.rs`, `calibration.rs`, `data.rs`, `mod.rs`, `scheme.rs`
- `tests/tensor/float/quantization/ops/extended/`: `abs.rs`, `add.rs`, `aggregation.rs`, `all.rs`, `any.rs`, `arg.rs`, `cat.rs`, `ceil.rs`, `chunk.rs`, `clamp.rs`, `cos.rs`, `cosh.rs`, `div.rs`, `erf.rs`, `exp.rs`, `expand.rs`, `flip.rs`, `floor.rs`, `gather_scatter.rs`, `log.rs`, `log1p.rs`, `map_comparison.rs`, `mask.rs`, `maxmin.rs`, `mod.rs`, `mul.rs`, `narrow.rs`, `neg.rs`, `permute.rs`, `powf.rs`, `powf_scalar.rs`, `recip.rs`, `remainder.rs`, `repeat_dim.rs`, `reshape.rs`, `round.rs`, `select.rs`, `sin.rs`, `sinh.rs`, `slice.rs`, `sort_argsort.rs`, `split.rs`, `sqrt.rs`, `stack.rs`, `sub.rs`, `tan.rs`, `tanh.rs`, `ternary_matmul.rs`, `topk.rs`, `transpose.rs`
- `tests/tensor/float/quantization/ops/`: `like.rs`, `matmul.rs`, `mod.rs`, `quantize.rs`
- `tests/tensor/float/stats/`: `cov.rs`, `display.rs`, `eye.rs`, `median.rs`, `mod.rs`, `var.rs`
- `tests/tensor/int/`: `mod.rs`, `primitive.rs`
- `tests/tensor/int/ops/`: `abs.rs`, `add.rs`, `aggregation.rs`, `all.rs`, `any.rs`, `arange.rs`, `arange_step.rs`, `arg.rs`, `bitwise.rs`, `cartesian_grid.rs`, `cast.rs`, `cat.rs`, `chunk.rs`, `clamp.rs`, `comparison.rs`, `create_like.rs`, `cumulative.rs`, `div.rs`, `einsum.rs`, `expand.rs`, `flip.rs`, `full.rs`, `gather_scatter.rs`, `gather_scatter_nd.rs`, `init.rs`, `mask.rs`, `mask_select.rs`, `matmul.rs`, `maxmin.rs`, `mod.rs`, `movedim.rs`, `mul.rs`, `one_hot.rs`, `overflow_64bit.rs`, `permute.rs`, `powi.rs`, `random.rs`, `remainder.rs`, `repeat.rs`, `repeat_dim.rs`, `reshape.rs`, `roll.rs`, `select.rs`, `sign.rs`, `slice.rs`, `slice_assign.rs`, `sort_argsort.rs`, `square.rs`, `stack.rs`, `sub.rs`, `take.rs`, `topk.rs`, `transpose.rs`, `tri.rs`, `unfold.rs`

**`burn-no-std-tests`** (11 files, 617 lines), all not reviewed:

- `src/`: `burnpack.rs`, `conv.rs`, `lib.rs`, `mlp.rs`, `model.rs`, `safetensors.rs`
- `tests/`: `batch_norm_tests.rs`, `burnpack_tests.rs`, `optimizer_state.rs`, `safetensors_tests.rs`, `test_integration.rs`

**`burn-cuda`** (1 files, 57 lines), all not reviewed:

- `src/`: `lib.rs`

**`burn-rocm`** (1 files, 25 lines), all not reviewed:

- `src/`: `lib.rs`

**`burn-wgpu`** (1 files, 252 lines), all not reviewed:

- `src/`: `lib.rs`

**`burn`** (11 files, 3,065 lines), all not reviewed:

- `src/`: `lib.rs`
- `tests/`: `backend_extension_remote.rs`, `backend_extension_remote_codegen.rs`, `backend_extension_runtime.rs`, `backend_extension_shard.rs`, `initializer_memory.rs`, `profile.rs`, `profile_remote.rs`, `public_api_linalg.rs`, `public_api_signal.rs`, `training_pipeline.rs`

**`pytorch-reader`** (13 files, 9,043 lines), all not reviewed:

- `src/`: `lib.rs`, `pickle_reader.rs`, `reader.rs`, `storage.rs`, `tensor.rs`
- `src/nested/`: `adapter.rs`, `data.rs`, `de.rs`, `error.rs`, `mod.rs`
- `src/tests/`: `mod.rs`
- `tests/`: `nested_de_miri.rs`, `nested_de_robustness.rs`

## 2. Priority summary across modules

All P0 items, grouped into waves by size and dependencies. A wave is a suggested order, not a schedule.

### Wave 1: small P0 items, plus the two prerequisites (the `BACKEND-1` hook list and `TRAIN-L1`); do first and measure each

| ID | Size | Summary |
|---|---|---|
| `FLEX-B1` | S | use the SIMD allocating kernel for f32 add/sub/mul/div when neither operand is reusable |
| `FLEX-B2` | S | SIMD and parallel scalar ops |
| `FLEX-M1` | S | enable `x86-v4` by default on x86_64 builds |
| `FLEX-M2` | S | fix batch parallelism |
| `FLEX-U1` | S | make the shared-operand and strided paths use the SIMD maps |
| `FLEX-U2` | S | parallelize the scalar fallback |
| `FLEX-A1` | S | SIMD and parallel relu, relu_backward, sigmoid_backward, leaky_relu |
| `FLEX-R2` | S | deterministic full-tensor sum |
| `FLEX-CV2` | S | size the im2col tile to the cache, not to 4M elements |
| `FLEX-K1` | S | SIMD and parallel in-place `mask_fill` |
| `FLEX-F3` | S | SIMD and parallel `float_cast` |
| `AUTODIFF-C1` | S | remove the quadratic scan |
| `AUTODIFF-RED1` | S | reduction backward as one scalar op plus an expand |
| `AUTODIFF-E1` | S | save outputs for ops whose backward uses the output |
| `TRAIN-L1` | S | do not keep a second owner of the model during `optimize` |
| `BACKEND-1` | M | decide the new hook list once |

### Wave 2: medium P0 items (new kernels and hooks)

| ID | Size | Summary |
|---|---|---|
| `FLEX-T1` | M | add an uninitialized constructor and use it for fully-overwritten outputs |
| `FLEX-T2` | M | buffer pool for large tensors |
| `FLEX-Z1` | M | parallel `zip_map` / `zip_apply_inplace` |
| `FLEX-M3` | M | bf16 fast path |
| `FLEX-MO1` | M | override `conv1d/2d/3d_weight_backward` |
| `FLEX-MO4` | M | override `batch_norm_train` / `batch_norm_train_backward` |
| `FLEX-A2` | M | add a `layer_norm_with_stats` forward and a fused `layer_norm_backward` |
| `FLEX-R1` | M | parallel dimension reductions with fixed, thread-count-independent partitioning |
| `FLEX-CV1` | M | parallelize `conv2d_im2col_nchw` over `(batch, group)` and keep the GEMM serial per task |
| `FLEX-PL1` | M | a dedicated no-indices max-pool forward |
| `FLEX-AT2` | M | SIMD softmax inside attention |
| `FLEX-G1` | M | parallel, deterministic `select_assign(Add)` / `scatter_add` for 2D `dim = 0` |
| `FLEX-G2` | M | sparse embedding gradient |
| `FLEX-F1` | M | parallel, SIMD, counter-based random generation |
| `FLEX-F2` | M | fused dropout |
| `AUTODIFF-L1` | M | native `softmax`, `log_softmax`, `layer_norm` (and `rms_norm`) under autodiff |
| `NN-M1` | M | route `MultiHeadAttention` and `CrossAttention` through `module::attention` |
| `NN-N1` | M | add a backend `rms_norm` op |
| `NN-D1` | M | use a fused backend dropout |
| `NN-L1` | M | fused cross-entropy op |
| `OPT-CLIP1` | M | single-pass sum of squares with a rescale only when needed |

### Wave 3: large P0 items (depend on waves 1 and 2)

| ID | Size | Summary |
|---|---|---|
| `FLEX-MO2` | L | see FLEX-CT1 in `conv_transpose.rs` |
| `FLEX-MO3` | L | override `attention_with_logsumexp`, `attention_backward`, and return `true` from `has_attention_backward` |
| `FLEX-CT1` | L | implement stride-1 `conv_transpose` (the common 3x3 s1 and 1x1 backward case) as a forward convolution |
| `FLEX-AT1` | L | native attention backward for Flex |
| `AUTODIFF-A1` | L | native attention backward with mask and bias |
| `OPT-ADAM1` | L | fused Adam/AdamW/SGD-momentum step as a backend hook |

P1 and P2 items are in the index in section 5 and in the per-file entries.

## 3. Detailed analysis by module and file

Each entry gives: depth of reading, what the file does, findings (what is slow or wrong and why, from the code), and changes (what to do). Same order as section 1.

### 3.1 `burn-flex` (pure-Rust eager CPU backend)

Flex executes every tensor operation eagerly, one full pass over memory per operation, with `gemm` for matrix multiplication, `macerator` for SIMD and the global `rayon` pool for threads. Flex has no fusion and no thread-pool configuration. Tensors are `Arc`-backed with copy-on-write: a binary operation reuses a unique operand buffer in place, and a shared operand (for example one saved by autodiff) forces an allocation. Files not listed below are in the file table with their depth.

#### `crates/burn-flex/src/tensor.rs`

**Depth:** non-test code read in full (about 960 lines).
**Role:** `FlexTensor` is `Arc<Bytes>` plus `Layout` plus `DType`. Every op allocates, clones or copy-on-writes through it, so its allocation behavior is the floor for every other kernel.

**Findings**
1. `FlexTensor::empty` / `zeros` call `zeroed_bytes`, which is `vec![0u32; n]`. For large tensors this is a `calloc` of untouched pages. The kernel zero-fills them lazily, so the first write by the compute kernel takes the page fault. The callers of `FlexTensor::empty` are only `matmul_2d_strided` and `matmul_batched_gemm` (both overwrite every element), the zero-size case in `conv_transpose.rs`, and the `float_empty`, `int_empty`, `bool_empty` forwarding methods. Conv, reduce, softmax and layer-norm outputs are built with `vec![0; n]` or `Vec::with_capacity` instead, and `select_2d` and `mask.rs::uninit_vec` already use `with_capacity` plus `set_len`. For the matmul outputs the zeroing is pure cost. The measured page-fault effect on large outputs was 2.7–4.4x.
2. Large `Vec` allocations go straight to the system allocator. With glibc, anything above the mmap threshold is `mmap`ed and `munmap`ed on free, so a training loop that frees and re-allocates the same activation sizes every step pays the page-fault cost every step.
3. Storage is `Bytes::from_elems(Vec<E>)`, which has the alignment of `E` (4 bytes for `f32`) and comes from a 16-byte-aligned malloc. AVX-512 loads and stores of 64 bytes then straddle cache lines. `simd/aligned.rs` already defines a 64-byte `AlignedVec`, but tensor storage does not use it.
4. Each tensor costs several heap allocations: the `Arc`, the `Box<controller>` inside `Bytes`, the data `Vec`, and `Layout.strides` (a `Vec<isize>`). `FlexTensor` derives `Clone`, so autodiff's constant `.clone()` of saved tensors allocates a `Vec` for strides every time, even though the data is shared.
5. `copy_contiguous` (used by `to_contiguous`) has good fast paths (collapse, 2D tiled, batched 2D, inner-run), but: `copy_inner_contiguous_run` and the final `StridedIter` fallback are single-threaded; `copy_2d_tiled` uses a scalar 16x16 tile loop with a bounds-checked `src[idx]`; and the parallel branch splits into exactly `current_num_threads()` chunks, so there is no load balancing on hybrid or noisy cores.
6. `storage_mut` does `Arc::make_mut`, which deep-copies when the buffer is shared. Under autodiff almost every operand is shared (saved for backward), so "in place" fast paths in `binary.rs`, `unary.rs` and `activation.rs` are skipped and the op allocates a fresh output.
7. `filled_typed` (`ones`, `full`) builds the buffer with a serial `vec![value; n]`.

**Changes**
- **FLEX-T1 (P0, M): add an uninitialized constructor and use it for fully-overwritten outputs.** Add `FlexTensor::uninit::<E>(shape)` that does `Vec::with_capacity(n)` plus `set_len` for `Pod` types (or `spare_capacity_mut`), and switch `matmul_2d_strided`, `matmul_batched_gemm`, the `vec![0; n]` outputs in `conv.rs`, `conv_transpose.rs`, `reduce.rs`, `activation.rs`, and `gather`, `select`, `cast` to it. Do not form `&mut [f32]` over uninitialized memory: the comments in `activation.rs` (softmax, layer_norm) already note that this is undefined behaviour under Rust's rules, so the constructor must hand out `MaybeUninit<E>` slices or raw pointers and convert to an initialized `Vec` only after every element is written. The existing `set_len` users (`select_2d`, `mask.rs::uninit_vec`) are precedent but are unsound by the same strict reading, so fold them into the new helper. Keep `empty`/`zeros` for callers that need zeros. Validate with the existing `burn-backend-tests` suites plus a Miri or debug-assert run that reads outputs only after writes.
- **FLEX-T2 (P0, M): buffer pool for large tensors.** Keep a small thread-safe free list keyed by `(byte_len, align)` for buffers of 1 MiB or more, filled when the last `Arc<Bytes>` drops and drained on demand. This removes the per-step mmap/page-fault cost without changing the allocator. Cap the pool (for example 25% of RAM or a configurable byte limit) and expose a `flex::trim()`.
  - Cheaper first step (P0, S): document and ship a global-allocator recommendation (jemalloc or mimalloc, or glibc `M_MMAP_THRESHOLD` / `M_TRIM_THRESHOLD` raised) in `burn-flex`'s README and in the `burn` crate feature docs. This captures most of the win with no code in Flex.
- **FLEX-T3 (P1, M): 64-byte aligned storage.** Allocate `Vec`s with a 64-byte-aligned allocator (or use `AlignedVec` and an allocation controller) for float tensors of 4 KiB or more. Verify `Bytes` controllers can carry a 64-byte alignment (`from_bytes_vec` already enforces `MAX_ALIGN`). Benchmark before and after on AVX-512; the gain is largest for L2-resident tensors.
- **FLEX-T4 (P1, M): shrink per-tensor metadata.** Change `Layout.strides` to `SmallVec<[isize; 6]>` (Shape is already a `SmallVec`-backed type from `cubecl_zspace`). `Layout::contiguous` currently builds a `Vec<usize>` and then a second `Vec<isize>`; compute directly into the small vector. Cache `is_contiguous` in the layout (a `Cell<Option<bool>>` or a plain `bool` computed at construction), because it is recomputed on every `contiguous_offsets()` call.
- **FLEX-T5 (P1, S): parallelize and balance the copy paths.** In `copy_inner_contiguous_run`, parallelize over the outer index space when `numel >= COPY_2D_PARALLEL_THRESHOLD`. In `copy_2d_tiled`, create about `4 * threads` chunks instead of `threads`. Add a rank-3+ negative-stride path that avoids `StridedIter` (flipped tensors currently push one element at a time).
- **FLEX-T6 (P2, M): SIMD 8x8 / 16x16 in-register transpose for `copy_2d_tiled`** for f32 and u32 (AVX2 `unpack`/`permute2f128`, AVX-512 `vpermt2ps`). Only worth doing after FLEX-T1/T2, because the current tile loop is cache-friendly and the bigger cost is the allocation.
- **FLEX-T7 (P2, S): `filled_typed`** should write in parallel chunks above the standard threshold, and `ones`/`full` for large tensors can use `vec![value; n]` only when `n` is small.

---

#### `crates/burn-flex/src/layout.rs`

**Depth:** non-test code (about 560 lines) read for struct, `contiguous`, `is_contiguous` and view helpers.
**Role:** shape, strides and offset for every view. Pure metadata, but constructed on every op.

**Findings**
1. `strides: Vec<isize>` allocates on construction and on every `Clone` (see FLEX-T4).
2. `Layout::contiguous` allocates two vectors (`contiguous_strides_usize`, then a mapped `collect`).
3. `is_contiguous()` is O(rank) and is called several times per op (`contiguous_offsets`, `into_contiguous`, `is_dense_unique_storage`, binary fast-path checks).

**Changes**
- **FLEX-L1 (P1, S):** `SmallVec` strides and a single-pass contiguous constructor (part of FLEX-T4). Add a cached `contiguous: bool` set in `new`/`contiguous`/`permute`/`narrow`/`flip`/`slice`/`reshape` so view ops stay O(rank) once and queries become O(1).

---

#### `crates/burn-flex/src/strided_index.rs`

**Depth:** non-test code read in full.
**Role:** the per-element odometer used as the last fallback for non-collapsible layouts.

**Findings**
1. `StridedIter::next` runs the odometer per element with an `n <= STACK_RANK` branch on every call. Hot loops that still use it (flipped tensors, rank > 8, and several `ops/*.rs` helpers) are 5–20x slower than the collapsed-run paths in `zip.rs`.

**Changes**
- **FLEX-S1 (P2, S):** add `StridedRuns` that yields `(start, len)` for the innermost contiguous run, and move the remaining `StridedIter` callers (`scalar_op_typed`, `binary_op_typed` fallback, unary strided path) to it. `StridedIter` stays for rank > 8.

---

#### `crates/burn-flex/src/zip.rs`

**Depth:** non-test code read in full.
**Role:** joint dimension collapsing for binary and ternary element-wise ops. This is the engine behind broadcast `add`/`mul` (bias add, BatchNorm scale/shift, residual adds).

**Findings**
1. `zip_map`, `zip_apply_inplace`, `zip3_map` and `zip3_apply_inplace` are all single-threaded. Bias add on `[4096, 1024]`, BatchNorm-style `[B, C, H*W] + [1, C, 1]` and every other broadcast op over a large tensor runs on one core.
2. `zip3_map` uses `out.push(...)` per element inside the inner loop. This blocks vectorization and adds a capacity check per element. `mask_where` and ternary ops use it.
3. `zip_map` writes through `out.extend(iter)`, which vectorizes but leaves the output memory un-prefaulted, so the first-touch cost lands inside the kernel (see FLEX-T1/T2).
4. When any stride is negative (flipped tensors) or rank exceeds 8, `collapse_for_zip` returns `None` and callers fall back to `StridedIter`.

**Changes**
- **FLEX-Z1 (P0, M): parallel `zip_map` / `zip_apply_inplace`.** When `numel >= PARALLEL_THRESHOLD` (see FLEX-C1 for the threshold change): if the nest has one dimension, split the run with `par_chunks_mut`; otherwise split the outer index range across tasks (`for_each_run` generalizes to `for_each_run_range(start..end)`), keeping each task's inner run contiguous. Write into `spare_capacity_mut` so no `Vec::push` bookkeeping remains.
- **FLEX-Z2 (P1, S): rewrite `zip3_map` inner loops** to iterate over slices with `iter().zip().zip()` and `extend`, or write into `spare_capacity_mut`, so LLVM vectorizes them.
- **FLEX-Z3 (P2, S): handle negative strides** by normalizing: flip the view's base pointer and negate the stride per operand when every operand has the same sign pattern on a dim, or materialize the flipped operand once with the contiguous copy.

---

#### `crates/burn-flex/src/backend.rs`

**Depth:** non-test code read in full.
**Role:** `Backend` impl, RNG key handling, device capabilities.

**Findings**
1. `SEED` is a global `Mutex<Option<StdRng>>`; `next_random_key` locks it on every random op (dropout mask generation, init). The lock is short and the actual random fill happens elsewhere, so this is not a contention risk by itself (see the `float.rs` entry and FLEX-F1).
2. `flush` and `sync` are no-ops, which is correct for an eager CPU backend.

**Changes**
- None required in this file. See `float.rs` for the random fill path.

---

#### `crates/burn-flex/src/ops/mod.rs`

**Depth:** read in full.
**Role:** shared constants and helpers: `PARALLEL_THRESHOLD`, `SendMutPtr`, `float_storage_as_f32`.

**Findings**
1. `PARALLEL_THRESHOLD = 256 * 1024` elements gates row/chunk rayon fan-out in many ops, while `simd/portable.rs` uses a separate `PARALLEL_THRESHOLD = 4 * 1024 * 1024` and `CHUNK_SIZE = 4096`. Two unrelated constants with the same name and a 16x gap make behavior hard to reason about and impossible to tune per machine.
2. `float_storage_as_f32` materializes a full `Vec<f32>` for f64/f16/bf16 inputs with a serial `map().collect()`.

**Changes**
- **FLEX-C1 (P1, S): one tuning module.** Introduce `crate::tuning` with `ELEMWISE_PAR_MIN`, `REDUCE_PAR_MIN`, `COPY_PAR_MIN`, `GEMM_PAR_MIN_OPS`, `CHUNK_ELEMS`, each overridable at runtime from an environment variable (`BURN_FLEX_PAR_MIN=…`) and derived from the detected L2 size per core. Replace the scattered constants. Default `CHUNK_ELEMS` should be sized to about 128 KiB per task (32768 f32) rather than 4096 elements.
- **FLEX-C2 (P2, S): SIMD, parallel dtype conversion** for `float_storage_as_f32` (bf16 to f32 is a 16-bit shift; f16 to f32 is `vcvtph2ps` on F16C/AVX-512), shared with the bf16 matmul path (see `matmul.rs`).

---

#### `crates/burn-flex/src/ops/binary.rs`

**Depth:** non-test code read in full (about 475 lines).
**Role:** `add`/`sub`/`mul`/`div` and scalar variants for all float dtypes plus integer ops.

**Findings**
1. The SIMD kernels are only used when one operand is **unique** and contiguous at offset 0 (`binary_op_f32`). Under autodiff both operands of most ops are shared with the tape, so the path falls to `binary_op_typed`. Its allocating branch is `iter().zip().map().collect()`: serial and un-prefaulted. The parallel SIMD allocating kernel `simd::zip_map_to_vec` exists but is only used for `atan2`, `hypot`, GELU backward and log-sigmoid backward.
2. `scalar_op_typed` (used by `add_scalar`, `mul_scalar`, `div_scalar`, `sub_scalar`) has no SIMD or rayon path at all, in place or allocating.
3. f16 and bf16 go through a scalar closure that converts each element to f32 and back.
4. Non-contiguous 2D with negative strides uses `apply_2d_strided` with `push`; higher ranks use `StridedIter`.
5. `binary_op` calls `broadcast_binary` first, which allocates expanded layouts (metadata only) for each call. Cheap, but it runs even when shapes already match.

**Changes**
- **FLEX-B1 (P0, S): use the SIMD allocating kernel for f32 add/sub/mul/div when neither operand is reusable.** In `binary_op_f32`, after the two in-place branches, call `simd_zip_map::<f32, _>` with `LaneOp2` wrappers for `Add`, `Sub`, `Mul`, `Div` (new small structs next to `Swap`) before falling to `binary_op_typed`. This brings the existing 4M-element parallel threshold and 4-vector unrolling to the common autodiff case. Verify with the shared binary tests plus a shared-operand test.
- **FLEX-B2 (P0, S): SIMD and parallel scalar ops.** Add `LaneOp` structs `AddScalar(f32)`, `MulScalar(f32)`, `SubScalar`, `DivScalar`, `RSubScalar` and route `scalar_op` for f32 to `simd::map_inplace` / `map_to_vec`. Same for f64 via macerator's f64 lanes.
- **FLEX-B3 (P1, M): f16/bf16 lanes.** Add `LaneOp2` variants that load 16-bit lanes, widen to f32 in registers (`vcvtph2ps`, shift for bf16), compute, and narrow on store (`vcvtps2ph`, `vcvtneps2bf16` on AVX512-BF16). Removes the per-element scalar conversion.
- **FLEX-B4 (P2, S): skip `broadcast_binary` when `lhs.shape == rhs.shape`.**
- **FLEX-B5 (P2, S): replace `apply_2d_strided` `push` loop** with a preallocated slice write.

---

#### `crates/burn-flex/src/simd/portable.rs`

**Depth:** read the first part of the file closely (about 1,000 lines: in-place ops, `map_raw`, `zip_raw`, exp/sigmoid/tanh/erf/GELU), skimmed the rest (trig, compare, mask).
**Role:** macerator-based SIMD kernels with 4x unrolled loops and rayon fan-out.

**Findings**
1. Fan-out threshold is 4,194,304 elements (16 MiB of f32), with `CHUNK_SIZE = 4096` elements (16 KiB) per task. Between 256K and 4M elements most element-wise ops run on one thread even though they are DRAM-bound at those sizes on a server part. Above 4M the 16 KiB chunks produce thousands of tiny tasks per op.
2. Output buffers are `Vec::with_capacity` plus `set_len` (good, no zero-fill), but the memory is untouched pages, so page-fault cost is inside the kernel (see FLEX-T2).
3. No non-temporal stores. For large out-of-place maps (output not read again soon), regular stores force read-for-ownership of every destination line, which costs up to a third of the bandwidth.
4. `Sigmoid`, `Tanh`, `LogSigmoid` use a true vector division (`1 / (1 + e)`, `2 / (e^2x + 1)`). `vdivps zmm` has roughly 5x lower throughput than a multiply on Intel cores.
5. Exact-GELU uses `erf` (a rational approximation with a branchy range split, with `exp` in the tail); fine numerically but about twice the instruction count of the tanh-approximation GELU.

**Changes**
- **FLEX-P1 (P1, S): re-tune thresholds and chunk size** via FLEX-C1. Start with parallel fan-out at 512K elements for memory-bound ops with 32K-element chunks, then measure on the target machine.
- **FLEX-P2 (P2, M): non-temporal store variants** of `map_to_vec` / `zip_map_to_vec` for tensors larger than the last-level cache per socket. Needs `_mm512_stream_ps` (stable intrinsic) behind a macerator-compatible wrapper or a small x86-specific module gated by `target_feature` detection.
- **FLEX-P3 (P2, S): reciprocal + one Newton-Raphson step** for `Sigmoid`/`Tanh` on AVX-512 (`vrcp14ps` is accurate to 2^-14; one iteration gives about 2^-28, enough for f32 activations). Gate behind exactness tests (max-ulp tests already exist for these ops; keep them green).
- **FLEX-P4 (P2, S): tanh-approximate GELU as an opt-in `Gelu` approximation mode**, if the model code allows it (needs a `burn-nn` flag; see `burn-nn/src/activation`).

---

#### `crates/burn-flex/src/simd/kernels.rs`

**Depth:** non-test code read for `sum_f32`, `sum_rows_f32`, `max_f32`, `min_f32`.
**Role:** reductions and scatter-add kernels.

**Findings**
1. `sum_f32`, `max_f32`, `min_f32` use 8 independent accumulators (good). They are single-threaded; whether callers split the slice is decided in `reduce.rs`.
2. `sum_rows_f32` reduces row by row. For `[rows, cols]` with small `cols` and many rows (loss and norm statistics) per-row setup dominates.

**Changes**
- **FLEX-KR1 (P2, S):** add a `sum_f32_par` that splits at the standard chunk size and combines partial sums in a fixed order (for run-to-run determinism), and call it from `reduce.rs` for full-tensor sums of 1M+ elements (gradient-norm clipping, loss).

---

#### `crates/burn-flex/src/simd/aligned.rs`, `simd/mod.rs`, `simd/scalar.rs`

**Depth:** read in full.
**Findings:** `aligned.rs` provides a 64-byte `AlignedVec` that is not used by tensor storage. `mod.rs` and `scalar.rs` are feature plumbing.
**Changes:** see FLEX-T3 for using `AlignedVec`/aligned allocation for tensor storage. No other change.

---

#### `crates/burn-flex/src/ops/matmul.rs`

**Depth:** non-test code read in full (915 lines).
**Role:** all dense linear algebra for Flex: `matmul` through the `gemm` crate (f32/f64/f16), bf16 through f32, integer matmul loops.

**Findings**
1. **Output zero-filled then overwritten.** `matmul_2d_strided` and `matmul_batched_gemm` allocate with `FlexTensor::empty` (zero-fill; see FLEX-T1) and call gemm with `read_dst = false`.
2. **Batch-parallel under-subscription.** In `matmul_batched_gemm`, `prefer_batch_parallel = batch_size >= 4 && total_ops >= 2M`. If true, the code runs `par_chunks_mut` with `Parallelism::None` per batch. With `batch_size` smaller than the thread count (for example 8 heads on a 32-core part, or batch 4 of 1024x1024 matrices) only `batch_size` threads work. The `per_matrix_ops >= PARALLEL_THRESHOLD && !prefer_batch_parallel` branch that would use all threads inside gemm is therefore never taken for `batch_size >= 4`.
3. **No awareness of core topology.** `gemm::Parallelism::Rayon(0)` splits work across every rayon thread. On hybrid parts and with SMT, equal-sized splits make the slowest (E-core or hyper-thread) sibling set the finish time.
4. **bf16 matmul** (`matmul_bf16`) converts both operands to `Vec<f32>` with a serial `map().collect()`, runs f32 gemm, then converts the result back with another serial pass. Three extra full-tensor passes and two extra allocations, all single-threaded. No AMX or AVX512-BF16 path.
5. `broadcast_batch_dims` returns lhs/rhs stride vectors that `matmul_batched_gemm` discards; `batch_elem_offset` does a div/mod loop per batch. Minor.
6. Integer matmul is naive (fine: not on the training path except for index math).
7. `gemm_call` runs with `x86-v4` disabled by default (see `Cargo.toml`); measured 1.3x–1.9x faster f32 matmul with it enabled on this Xeon.

**Changes**
- **FLEX-M1 (P0, S): enable `x86-v4` by default on x86_64 builds** (feature plumbing in `Cargo.toml` and in the `burn` crate), with runtime detection already provided by `gemm` and `macerator`. Keep an escape hatch feature for AVX2-only builds. Document in the book.
- **FLEX-M2 (P0, S): fix batch parallelism.** Compute `threads = rayon::current_num_threads()`; if `batch_size < threads` and `per_matrix_ops >= PARALLEL_THRESHOLD`, run the batch loop in parallel with `gemm::Parallelism::Rayon(threads / batch_size)` (nested) or run batches serially with `Rayon(0)`; keep `Parallelism::None` per batch only when `batch_size >= threads`.
- **FLEX-M3 (P0, M): bf16 fast path.** Convert tiles inside the packing step instead of whole tensors: write a bf16 gemm wrapper that packs A/B panels from bf16 (SIMD widening) into the f32 microkernel's packed buffers, and narrows C on store. This removes three full-tensor passes and two allocations. With AMX available, route to the AMX kernel (see K1.2/G2.1 in the tracker, `experiments/intel-cpu/amxproto`).
- **FLEX-M4 (P1, M): topology-aware thread pool.** Provide `flex::init_threads(ThreadPolicy::PhysicalCores | PerformanceCores)` that builds the global rayon pool with one thread per physical (P-)core and pins threads. Read topology from sysfs / `GetLogicalProcessorInformationEx`. Fall back to the current behavior if detection fails. Document `RAYON_NUM_THREADS`/`taskset` as the manual route.
- **FLEX-M5 (P1, S): use uninitialized output** (FLEX-T1).
- **FLEX-M6 (P2, S): drop the unused `broadcast_batch_dims` strides** for the float path.
- **FLEX-M7 (P2, L): AMX-BF16 microkernel** (stable Rust via raw CPUID, inline `asm!`, `arch_prctl(ARCH_REQ_XCOMP_PERM)`), at least for bf16 matmul; measured 694 GFLOP/s on one core in the prototype versus 97 for the best f32 path. Needs per-process permission and tile-config management, a fallback path, and tests that skip when AMX is absent.

---

#### `crates/burn-flex/src/ops/module.rs`

**Depth:** read in full (the file is dispatch only).
**Role:** `ModuleOps for Flex`: routes conv, pool, interpolate, attention, embedding and layer-norm to kernels.

**Findings**
1. No overrides for `conv{1,2,3}d_x_backward`, `conv{1,2,3}d_weight_backward`, `conv_transpose*_backward`, `batch_norm_train`, `batch_norm_train_backward`, `linear*`, `has_attention_backward`/`attention_backward`/`attention_with_logsumexp`. Every one of these falls to the generic default in `burn-backend`, which composes the backward from forward convs plus `swap_dims`, or from decomposed tensor ops.
2. `embedding_backward` builds `float_zeros([vocab, d_model])` and `select_assign(Add)`. For a 50k x 768 table that is a 150 MB zero-fill plus scatter per step, then autodiff accumulates it into the parameter gradient.
3. f16/bf16 dispatch for deform-conv converts whole tensors (`cast_to_f32`/`cast_from_f32`, serial). Rare on the training path.
4. `layer_norm` is overridden for forward only; autodiff differentiates the decomposed version (see `burn-autodiff`).

**Changes**
- **FLEX-MO1 (P0, M): override `conv1d/2d/3d_weight_backward`.** The `burn-backend` default (`conv2d_weight_grad_no_groups` in `ops/modules/conv.rs`) swaps the batch and channel axes and calls `conv2d` with the output gradient as a very large kernel (`B*Ho*Wo` input channels, `Kh*Kw` output positions). Inside Flex that becomes `C_in` GEMMs of shape `M = C_out`, `N = Kh*Kw` (9 for a 3x3 kernel), `K = B*Ho*Wo`: a skinny GEMM with a tiny `N`, which measured 20 to 35 GFLOP/s against 80 to 100 GFLOP/s for the forward. Replace it with `dW[C_out, C_in*Kh*Kw] += dY[b][C_out, Ho*Wo] @ im2col(X[b])^T` accumulated over batch tiles (`read_dst = true` after the first tile): one GEMM with `M = C_out`, `N = C_in*Kh*Kw`, `K = tile` per batch tile, using the same `im2col_nchw_row` code as the forward. For grouped and depthwise convolutions the default runs one `conv2d` call plus a slice and `slice_assign` per group (hundreds of calls for a depthwise layer); handle depthwise directly with a per-channel correlation kernel parallel over channels. Also override `conv*_bias_backward` (the default does `swap_dims` + `reshape`, which copies the whole output gradient, then `sum_dim`) with one `sum` over `(batch, spatial)` per channel (see FLEX-R1).
- **FLEX-MO2 (P0, L): see FLEX-CT1 in `conv_transpose.rs`.** The default `conv2d_x_backward` already calls `conv_transpose2d` (GEMM plus `col2im`), so there is nothing to "override" to `col2im(W^T @ dY)`; the gain is to execute the stride-1 case as a forward convolution with a flipped, channel-swapped weight (no `col2im`, no columns buffer) and to tile and vectorize the remaining `col2im`.
- **FLEX-MO3 (P0, L): override `attention_with_logsumexp`, `attention_backward`, and return `true` from `has_attention_backward`** with a blocked kernel; design details are in FLEX-AT1 and FLEX-AT1b (`attention.rs`). Without it, `Autodiff::attention` uses the decomposed `attention_fallback` for every training step, and the fused forward is never used while training.
- **FLEX-MO4 (P0, M): override `batch_norm_train` / `batch_norm_train_backward`** with single-pass statistics (Welford or two-pass fused) and a fused backward.
- **FLEX-MO5 (P1, M): sparse-aware `embedding_backward`.** Avoid the full-vocabulary zero-fill: sort or hash the (usually few thousand) distinct indices and produce a dense gradient only when needed, or expose a sparse gradient path in autodiff for embeddings (larger design change; needs `burn-core` support).
- **FLEX-MO6 (P2, S): parallel `cast_to_f32`/`cast_from_f32`** with the SIMD converters from FLEX-C2.

---

#### `crates/burn-flex/src/ops/unary.rs`

**Depth:** non-test code read in full (about 470 lines).
**Role:** every element-wise math op on one tensor: `exp`, `log`, `sqrt`, `tanh`, `abs`, `recip`, `erf`, rounding, trig. Called directly by autodiff (`exp`/`log` for softmax and cross-entropy decompositions, `sqrt`/`recip` inside Adam/LayerNorm).

**Findings**
1. `unary_op_typed` has an in-place path (`is_unique` + contiguous + offset 0) but it is a single-threaded scalar `for` loop. Only the ops that call `simd_map` first (`exp`, `log`, `log1p`, `sqrt`, `abs`, `recip`, `tanh` and a few more) get SIMD plus rayon (`crate::simd::map_inplace` parallelizes above `PARALLEL_THRESHOLD`, 4M elements). `cos`, `sin`, `tan`, `cosh`, `sinh`, `acos`, `asin`, `atan`, `erf`, `round`, `floor`, `ceil`, `trunc` go through the scalar closure with libm calls.
2. The allocating branches (`src.iter().map(op).collect()`, the `StridedBlocks::Multiple` loop with `result.push` per element, and the negative-stride `StridedIter` branch) are serial. Autodiff makes the shared case the common one: a tensor saved for backward is shared, so `is_unique()` is false and the op takes `collect()`.
3. The `StridedBlocks::Multiple` branch calls `result.push(op(..))` per element with a capacity check each time, which blocks vectorization. Transposed and permuted views (very common after `swap_dims` in attention) hit this branch.
4. `f16`/`bf16` go through `unary_op_typed` with a closure that converts to f32, applies the op and converts back, element by element. On Sapphire Rapids and Emerald Rapids (AVX512-FP16 / AVX512-BF16) this should be a vectorized convert, f32 SIMD op, vectorized convert.
5. `float_predicate` (`is_nan`, `is_inf`) builds a `Vec<u8>` by serial `collect` per dtype, so it is not SIMD or parallel. Losses and metrics that check for NaN pay for it on every step.
6. `erf_f32`/`erf_f64` are scalar polynomial approximations. `gelu` has a SIMD kernel, so `erf` is only hit by user code, but the scalar `erf` is also the fallback for strided `gelu`.

**Changes**
- **FLEX-U1 (P0, S): make the shared-operand and strided paths use the SIMD maps.** In `unary_op_typed`, when the tensor is not unique but `as_slice::<E>()` succeeds (contiguous, offset 0 or `contiguous_offsets`), call `map_to_vec` instead of `collect`. Extend `simd_map` to take the `Option<(start, end)>` from `contiguous_offsets` so sliced views with an offset also use SIMD. Never fall back to `collect` for a contiguous view.
- **FLEX-U2 (P0, S): parallelize the scalar fallback.** Wrap the in-place loop and the `collect` branches in `par_chunks_mut(CHUNK)` above the threshold chosen in FLEX-C1. Output order is preserved, so results are identical.
- **FLEX-U3 (P1, M): add SIMD lane ops for the remaining training-relevant transcendental ops** (`sin`, `cos`, `tanh` if not covered, `erf`, `pow`, `softplus`/`silu` if absent) in `simd/portable.rs` next to the existing `Exp`/`Log`/`Sigmoid` lane ops. Use the same polynomial range reduction that `Exp` and `Log` already use. Leave `acos`/`asin`/`atan`/`sinh`/`cosh` scalar (not on the training path).
- **FLEX-U4 (P1, M): vectorize the f16/bf16 route.** Convert a chunk (for example 4096 elements) to f32 into a stack or thread-local buffer, run the f32 `LaneOp`, and convert back. On AVX512-BF16 hardware use `vcvtneps2bf16` for the narrowing, and use the AVX-512 `vcvtph2ps`/`vcvtps2ph` forms (F16C) for f16.
- **FLEX-U5 (P1, S): replace the `push` loop** in the `Multiple` block case with `extend(src[block_start..block_start+block_len].iter().map(op))` per block, or write into pre-sized `spare_capacity_mut` per block, so LLVM vectorizes each block.
- **FLEX-U6 (P2, S): `float_predicate`** should produce `Bytes` of `u8` with a SIMD compare (`is_nan` is `x != x`, which maps to `vcmpps`) and parallel chunks.

---

#### `crates/burn-flex/src/ops/activation.rs`

**Depth:** non-test code read in full (about 1,130 lines). Test code skipped.
**Role:** `ActivationOps` overrides (`relu`, `leaky_relu`, `prelu`, `gelu`, `sigmoid`, `log_sigmoid` and their backward ops) plus the fused `softmax` and `layer_norm`. These are the highest-traffic non-matmul ops in transformer and MLP training.

**Findings**
1. `relu`, `leaky_relu`, `hard_sigmoid` and `prelu` use `unary_op`/`binary_op` closures with no `simd_map`. The in-place closure loop autovectorizes only if LLVM sees through the `is_nan` branch. It does not run in parallel, so a large `relu` over a `[B*T, 4*D]` activation is single-threaded memory-bound work.
2. `relu_backward` and `sigmoid_backward` use `binary_op(..., None)` (scalar closure, no SIMD, serial allocating path when either operand is shared). `gelu_backward` and `log_sigmoid_backward` do have `simd_zip_map` fast paths, so the inconsistency is only on relu and sigmoid.
3. `silu`, `softplus`, `mish` are not `ActivationOps` hooks at all. They are composed from tensor ops in `burn-tensor/src/tensor/activation/base.rs` (for example `silu` is `x * sigmoid(x)`: two kernels, one extra full-size allocation, and under autodiff two graph nodes that each save a full tensor). `ActivationOps` only has `relu`, `leaky_relu`, `prelu`, `gelu`, `sigmoid`, `hard_sigmoid`, `log_sigmoid`, `softmax`, `log_softmax`, `softmin` and the `relu`/`gelu`/`sigmoid`/`log_sigmoid` backward hooks.
4. `softmax_last_f32` allocates `vec![0.0; n]` (comment in the code explains why uninitialized memory was removed: forming `&mut [f32]` over uninitialized memory is UB). The fix is therefore not to hand the kernel an uninitialized slice but to hand it a raw pointer or `&mut [MaybeUninit<f32>]` (see FLEX-T1).
5. `softmax` for `dim != last` does `swap_dims`, then `softmax_last` calls `to_contiguous()` (a full transposing copy, parallelism limited, see FLEX-T5), runs the kernel, then returns a swapped view. The next op then has to copy again when it needs contiguous data. For attention, softmax is almost always over the last dim, so this is mostly cold.
6. `softmax_last_f32` and both `layer_norm_f32` row loops use `ROWS_PER_TASK = 64` rows per rayon task. For attention scores `[B*H*T, T]` with `T = 512` that is 32K elements per task (fine). For `T = 64` it is 4K elements per task, and for `layer_norm` over `d_model = 256` it is 16K elements. Rayon scheduling overhead is around 1 to 3 microseconds per task, so tasks that small cost about 20% overhead. For very large row counts the fixed 64 can create tens of thousands of tasks.
7. There is no override for `log_softmax`. The `burn-backend` default is `float_max_dim` (on a detached clone), `float_sub`, `float_exp`, `float_sum_dim`, `float_log`, `float_sub`: six full passes over a `[B*T, V]` tensor, and under autodiff each of those is a graph node. There is also no `softmax_backward` or `log_softmax_backward` hook, so the backward of the fused forward `softmax` goes through whatever autodiff does for it (check AUTODIFF notes).
8. `layer_norm` computes only the output. It does not return per-row mean and inverse std, so autodiff (or the default backward) recomputes statistics from decomposed ops. This is the main training cost: forward is fused (3.4x faster than decomposed in our measurements) but the backward is built from about a dozen elementwise ops.
9. `layer_norm_f64` runs a serial Welford pass per row, which is acceptable because it is per row and rows are parallel. `layer_norm_via_f32` casts the whole input to a new f32 tensor (`cast_to_f32`), runs the kernel, then casts back, which is three full-tensor allocations for the bf16 path.
10. `assert_eq!` calls inside `layer_norm_rows_f32_*` and `softmax_rows_f32` run on every chunk. They are cheap (one compare each) but they are per task and not per element, so ignore.

**Changes**
- **FLEX-A1 (P0, S): SIMD and parallel relu, relu_backward, sigmoid_backward, leaky_relu.** Add `Relu`, `ReluBackward` (`output > 0 ? g : 0`, with NaN propagation preserved: `mask = output.is_nan | output > 0`), `SigmoidBackward` (`g * s * (1 - s)`) and `LeakyRelu(slope)` as `LaneOp`s and route through `simd_map` / `simd_zip_map`, as `gelu`/`log_sigmoid` already do. These are the simplest, most frequently executed activation ops.
- **FLEX-A2 (P0, M): add a `layer_norm_with_stats` forward and a fused `layer_norm_backward`.** Forward writes `mean[rows]` and `rstd[rows]` (two small extra outputs). Backward computes `dx`, `dgamma`, `dbeta` row by row: per row `c1 = mean(dy*gamma*xhat)`, `c2 = mean(dy*gamma)`, `dx = rstd * (dy*gamma - c2 - xhat*c1)`. `dgamma` and `dbeta` need a cross-row reduction, so accumulate per-task partial `[d_model]` buffers and combine them in a fixed order (deterministic). This needs a new `ModuleOps` hook in `burn-backend` (a `layer_norm` backward method next to the existing `layer_norm` default) plus an autodiff override (see AUTODIFF-L1). Expected gain: layer-norm backward from about 12 passes to 2 passes over the data.
- **FLEX-A3 (P1, M): add `silu` (and `silu_backward`) as `ActivationOps` hooks.** This touches `burn-backend` (new trait methods with a default decomposition, the way `gelu_backward` has one), `burn-tensor` (`activation::silu` calls the hook), `burn-autodiff` (a dedicated backward node that saves only `x`) and `burn-flex` (one SIMD pass: `x * sigmoid(x)` with the existing `Sigmoid` lane op, backward `g * s * (1 + x * (1 - s))`). SiLU/SwiGLU is the standard transformer activation, so this is P0 for LLM-style models. `softplus` and `mish` can follow with the same pattern (P2).
- **FLEX-A4 (P1, M): override `log_softmax` and add `softmax_backward` / `log_softmax_backward` hooks** as fused row kernels (`softmax_backward`: `dx = y * (dy - sum(dy*y))` per row, one pass for the dot product and one for the write; `log_softmax_backward`: `dx = dy - exp(y) * sum(dy)`). Then add a cross-entropy-from-logits kernel (see NN-L1 in `burn-nn`) that fuses `log_softmax` with the NLL gather so the full `[B*T, V]` log-probability tensor is not materialized (V = 32K to 128K makes it the largest single activation in LLM training).
- **FLEX-A5 (P1, S): make `ROWS_PER_TASK` adaptive.** Choose rows per task so each task covers about 16K to 64K elements (`rows = clamp(32768 / row_len, 1, 1024)`) and so there are at least `4 * num_threads` tasks when the tensor is large enough. Put the helper in the central tuning module (FLEX-C1) and use it from softmax, layer_norm, and the future row kernels.
- **FLEX-A6 (P1, S): avoid the cast round trip for bf16/f16 layer_norm.** Convert per row inside the row kernel (load 16 bf16, widen to f32 with a shift, compute, narrow on store) instead of `cast_to_f32` plus `cast_from_f32` on the whole tensor.
- **FLEX-A7 (P2, S): for `dim != last` softmax, transpose in tiles inside the row kernel** instead of `to_contiguous`. Low priority; this path is not common.

---

#### `crates/burn-flex/src/ops/reduce.rs`

**Depth:** non-test code read for all training-relevant paths (`sum`, `sum_dim`, `mean_dim`, `reduce_dim_f32` and its helpers, `sum_dim_contiguous_f32`, `max/min/argmax` thresholds). Integer/widening/half variants skimmed.
**Role:** every reduction. Under autodiff, `sum_dim` is the backward of every broadcast (bias add, BatchNorm scale and shift, LayerNorm `gamma`/`beta`, attention masks), so it is on the training hot path for every layer.

**Findings**
1. `sum_f32_contiguous` is SIMD and only goes parallel above 4M elements (`4 * 1024 * 1024`), chunked at 64K elements, and the final `par_chunks(...).map(...).sum()` has a floating-point order that depends on rayon's work splitting. That means two runs on the same data can return different sums in the last bits (non-deterministic loss values, `sum` used in `mean`, grad-norm for clipping).
2. All dimension reductions (`reduce_last_dim_f32` via `kernels::sum_rows_f32`, `reduce_first_dim_f32` via `kernels::scatter_add_f32`, `reduce_middle_dim_f32` via `kernels::scatter_add_batched`, `sum_dim_contiguous_f32`) are single-threaded. `simd/kernels.rs` has no rayon at all. Sum over dim 0 of `[B*T, D]` (the bias gradient of every linear layer) reads the entire activation gradient on one core.
3. `reduce_first_dim_f32` and `reduce_middle_dim_f32` allocate through `aligned::alloc_aligned_zeroed` and then call `aligned::to_vec(result)`, which copies the buffer into a fresh `Vec` (extra allocation and copy of the output). The output is small for the bias-gradient case, so this is minor there, but it is large for the middle-dim case (`[B, T, D]` sum over `T`).
4. `reduce_dim_f32` calls `tensor.to_contiguous()` whenever the layout is not contiguous and there are 2 or more outer or inner dims (single-threaded or poorly parallel copy for a transposed gradient) before reducing.
5. Reductions to a scalar (`sum`, `mean`, `max`) are used for losses; `mean` for f32 does the division after the sum, which is fine.
6. `max_dim`/`argmax` use a scalar path below `EXTREMUM_SIMD_ROW_THRESHOLD = 512` and `EXTREMUM_PARALLEL_THRESHOLD = 32 * 1024`; `argmax` is only used for metrics and sampling, not for the training step.
7. f16/bf16 reductions go through `reduce_dim_half`, which converts element by element in a serial loop. The mean-in-f32 design is right (no overflow), but the speed is low.

**Changes**
- **FLEX-R1 (P0, M): parallel dimension reductions with fixed, thread-count-independent partitioning.**
  - Last dim (`sum_rows_f32`): split rows into tasks of about 32K elements. Each row is independent, so results are identical to the serial version.
  - First dim and middle dim (`scatter_add_*`): partition the inner (column) range into blocks of 512 to 4096 columns, one task per block, each task sums all `dim_size` rows for its columns in the same order as the serial code. This is bit-identical to the serial result. When `inner_size` is small (for example 1024) but `dim_size` is huge (`B*T`), also split `dim_size` into a fixed number of row groups (for example 32), keep one `[inner_size]` partial accumulator per group, and combine the partials in index order. Because the group count is a constant, not the thread count, the result is deterministic.
- **FLEX-R2 (P0, S): deterministic full-tensor sum.** Make `sum_f32_parallel` collect the per-chunk partial sums into a `Vec<f32>` (indexed by chunk) and fold them serially in index order (or with a fixed tree), instead of rayon's `.sum()`. Lower the parallel threshold (FLEX-C1) so a 1M-element sum also uses more than one core.
- **FLEX-R3 (P1, S): remove `aligned::to_vec` copies.** Either allocate the output as a normal `Vec<f32>` plus a SIMD kernel that does not require 64-byte alignment (use unaligned loads for the destination; the cost is negligible for outputs that are re-read once), or have `FlexTensor` accept the aligned buffer directly through an allocation controller (FLEX-T3).
- **FLEX-R4 (P1, M): fuse "sum to broadcast shape" for autodiff.** Add a backend hook `sum_to_shape(grad, target_shape)` (reduce every broadcast dimension in one pass) so the broadcast backward of `add`, `mul` and `sub` does one pass instead of one `sum_dim` plus `reshape` per broadcast dimension. Autodiff currently chains `sum_dim` calls; see AUTODIFF-B1.
- **FLEX-R5 (P2, S): f16/bf16 `sum_dim`** should do the widen-accumulate-narrow inside a SIMD row kernel (accumulators in f32 registers), like the f32 kernels.
- **FLEX-R6 (P2, S): `max`/`min`/`argmax` thresholds** should come from FLEX-C1 so they scale with the core count. Not on the training critical path.

---

#### `crates/burn-flex/src/ops/conv.rs`

**Depth:** non-test code read in full (about 2,030 lines).
**Role:** forward convolution for 1D/2D/3D. `conv1d` and `conv2d` expand to a 5D `conv3d` and squeeze back (`expand_1d_to_3d`, `expand_2d_to_3d`). Fast paths: 1x1 (`conv3d_1x1_impl`), depthwise (`conv3d_depthwise_impl`), small-channel (`conv3d_small_channel_impl`), direct (`conv3d_direct_impl`, 1D only), 2D im2col (`conv2d_im2col_nchw`) and the generic tiled path (`conv3d_impl`).

**Findings**
1. `conv2d_im2col_nchw` is the main CNN forward path. It loops `for b { for g { for tile ... } }` serially. The im2col fill is parallel over `col` rows (good), but the GEMM for each tile gets `Parallelism::Rayon(0)` only if `c_out_group * n * col_len >= 32^3`, and the tile is capped by `IM2COL_MAX_ELEMS = 4M` elements (16 MiB of f32, larger than L2 on every Intel server core: 2 MiB on Sapphire Rapids and Emerald Rapids). The col buffer is therefore written to DRAM or L3 and read back by GEMM.
2. Because batch is the outer serial loop, each GEMM call spawns its own rayon fork-join. For small spatial sizes (7x7 or 14x14 late layers) and batch 64, that is 64 fork-joins per layer per step with a tiny GEMM each, instead of one parallel loop over the batch. The 1x1 path does this better (`into_par_iter` over the batch with `Parallelism::None` inside).
3. The result buffer is `vec![zero; ...]` (zero-fill or page fault), and the GEMM writes with `read_dst = false`, so every byte is written once (FLEX-T1 applies).
4. The generic `conv3d_impl` (true 3D conv; 2D goes to `conv2d_im2col_nchw`) converts the full input to NHWC with a serial copy, then for each tile and each group allocates a `col_tile` Vec, GEMMs into a temporary Vec and copies it into the destination with a strided scalar loop. That is three extra passes over the output and one allocation per tile per group.
5. The depthwise path (`conv3d_depthwise_impl`) is well designed: one rayon task per `(b, c)` plane and a SIMD-friendly inner loop. For small planes (7x7) with large `B*C` this is fine. It only has f32/f64/f16 variants and `bf16` is routed through `bf16_via_f32!` (whole-tensor f32 conversion).
6. `bf16_via_f32!` converts input, weight and bias to f32 (three allocations), runs the f32 path and converts the output back. For a bf16 training run this costs two extra passes over every activation per conv.
7. `conv3d_f16` uses the `gemm` crate's native f16 kernel (AVX512-FP16 when the CPU supports it, otherwise a scalar-ish path). There is no `bf16` GEMM path and no AMX path.
8. Thresholds are hard-coded and inconsistent: `32 * 32 * 32` (im2col GEMM), `192 * 192 * 192` (1x1, direct and `gemm_typed` GEMM), `IM2COL_MAX_ELEMS`, `TILE_SIZE = 512`, `CONV_PLANE_OH_OUTER_THRESHOLD = 8192`, `SMALL_CHANNEL_*_THRESHOLD = 4/16`. They were tuned on Apple M-series per the comments, not on x86.
9. There is no im2col reuse between forward and backward. Backward (conv_transpose and `conv_common` weight gradient) re-derives the columns.

**Changes**
- **FLEX-CV1 (P0, M): parallelize `conv2d_im2col_nchw` over `(batch, group)` and keep the GEMM serial per task** when `batch * groups >= num_threads`. Each task owns its own `col` buffer (from a thread-local scratch so it is allocated once), fills it serially, and calls `gemm::gemm` with `Parallelism::None` straight into its slice of `output`. When `batch * groups < num_threads` keep the current tile parallelism. This removes the per-sample fork-join and keeps the `col` tile resident in L2.
- **FLEX-CV2 (P0, S): size the im2col tile to the cache, not to 4M elements.** Set `max_col_elems = L2_bytes / 2 / size_of::<T>()` from the topology module (FLEX-M4): about 256K f32 elements on a 2 MiB L2. Re-tune with `intelbench` conv shapes (ResNet-50 stages, 3x3 stride 1 and 2).
- **FLEX-CV3 (P1, M): fix the remaining generic path.** `conv3d_impl` already hands 2D shapes (`kd == 1`) to `conv2d_im2col_nchw`, so this only affects true 3D convolutions (video, volumetric). For those, reuse a thread-local `col_tile` instead of allocating one per tile per group, and write the GEMM result into the destination with `dst_rs`/`dst_cs` instead of the temporary `Vec` plus strided copy. Skip the serial full-tensor NHWC conversion by building the columns from NCDHW directly (the 2D function `im2col_nchw_row` is the template).
- **FLEX-CV4 (P1, M): zero-copy `bf16` convolution.** Add a native bf16 im2col (copy of 16-bit values) and call the bf16 GEMM from FLEX-M3 (AVX512-BF16 `vdpbf16ps` kernel, or the AMX kernel from FLEX-M7), so activations stay in bf16 and there are no whole-tensor f32 conversions. Keep the f32 accumulate and the f32 output option for the master-weight pattern.
- **FLEX-CV5 (P1, S): central thresholds.** Move the GEMM parallel thresholds and tile sizes into the tuning module (FLEX-C1) and derive them from core count and cache sizes.
- **FLEX-CV6 (P1, M): implicit-GEMM for 3x3 stride 1** (no col buffer): treat the 9 kernel offsets as 9 accumulating GEMMs on shifted views of the NCHW (or blocked NCHWc) input, like `conv3d_direct_impl` does for 1D. This removes the 9x memory expansion of im2col for the most common CNN layer. Medium-high effort, high gain on Intel because the shifted views are L1/L2-resident row slices.
- **FLEX-CV7 (P2, M): blocked layout (NCHW16c)** for the whole CNN stack, as oneDNN does, to make every vector op full-width and remove im2col. Only worth doing if CNN training is a priority workload; it is a cross-cutting change.
- **FLEX-CV8 (P2, S): save the im2col columns for backward** only when memory allows (autodiff checkpoint decision), otherwise recompute; the conv backward overrides (FLEX-MO1) should reuse the same tiled `col` code.

---

#### `crates/burn-flex/src/ops/conv_transpose.rs`

**Depth:** non-test code read in full (about 615 lines).
**Role:** transposed convolution via GEMM plus `col2im`. In training it is also the **input gradient of every convolution**: `burn-backend`'s `conv1d_x_backward`, `conv2d_x_backward` and `conv3d_x_backward` call `B::conv_transposeNd` with the output gradient (`conv2d_x_backward_symmetric` in `burn-backend/src/backend/ops/modules/conv.rs`). So this file is on the backward path of every CNN layer except the first.

**Findings**
1. The `col2im` scatter (the `process_channels` closure) is a scalar loop `channel_output[out_idx] = T::add(channel_output[out_idx], val)` with bounds checks on both `columns[...]` and `channel_output[...]`. For `stride_w == 1` the inner `iw` loop is contiguous in both buffers and could be a vectorized add of a slice. For `stride_w > 1` it is a strided scatter (no SIMD possible without a layout change).
2. The GEMM produces the full `columns` buffer (`out_channels_per_group * k_spatial` rows by `in_spatial` columns, 9x the input size for a 3x3 kernel), which is written to memory and read back by `col2im`. With `COLUMNS_BYTES = 8 MiB` per `(batch, group)` tile this buffer is larger than L2 (2 MiB per core on Sapphire/Emerald Rapids), so every conv backward moves the columns through L3 or DRAM twice.
3. Parallelism has three layers that can all be active at once: rayon over `(batch, group)` chunks (when `total_groups > 1` and the output is at least `PARALLEL_THRESHOLD`), nested `gemm::Parallelism::Rayon(0)` inside each chunk (when `m*n*k >= 192^3`), and rayon over output channels in `col2im` (`parallel_channels`, with an involved threshold formula). Nesting a gemm fork-join inside a `par_chunks_mut` task oversubscribes the pool for medium sizes and idles cores for small ones. When `batch * groups == 1` (batch size 1 inference-style, or `groups=1, batch=1` micro-batches) only the GEMM and channel parallelism is available.
4. `columns` is a fresh `vec![zero; columns_len]` per `(batch, group)` task (up to 8 MiB each, zero-filled and page-faulted) in the parallel branch.
5. `vec![zero; output_size]` zero-fill is needed here (col2im accumulates), so FLEX-T1 does not apply to `output`, but `columns` is fully overwritten by the GEMM (`read_dst = false`) and does not need zeroing.
6. The weight is `to_contiguous()`'d and used transposed via strides (`lhs_cs = m`, `lhs_rs = 1`), so `gemm` repacks the same weight panel for every `(batch, group)` call.
7. `bf16` goes through `bf16_via_f32!` (whole-tensor conversions, three allocations).

**Changes**
- **FLEX-CT1 (P0, L): implement stride-1 `conv_transpose` (the common 3x3 s1 and 1x1 backward case) as a forward convolution.** For `stride == 1`, `dX = conv(grad, flip(W)^T)` with padding `dilation*(k-1) - pad`. Build the flipped, channel-swapped weight once (a weight-sized copy, small) and call the optimized forward path (`conv2d_im2col_nchw`, 1x1 path, depthwise path, with the FLEX-CV1/CV2 improvements). That removes the 9x columns buffer, the `col2im` pass and the zero-filled output. For `stride > 1` keep GEMM + col2im, but see below.
- **FLEX-CT2 (P1, M): vectorize and tile the remaining `col2im`.** Replace the scalar `iw` loop for `stride_w == 1` by `out_slice[ow..ow+run] += col_slice[..run]` using a new SIMD add-assign helper in `simd/kernels.rs` (or an explicit `chunks_exact` loop). Choose the tile so `columns` is at most half of L2 (FLEX-CV2) and reuse a thread-local `columns` buffer. Allocate it uninitialized (FLEX-T1).
- **FLEX-CT3 (P1, S): pick one parallelization axis.** If `batch * groups >= num_threads`, run the `(batch, group)` tasks in parallel with `Parallelism::None` GEMMs. Otherwise run them serially with `Parallelism::Rayon` GEMMs and parallel `col2im` over channels. Today's mix of both is the worst case for medium sizes.
- **FLEX-CT4 (P2, S): bf16/f16** should use the native-dtype path from FLEX-CV4 once available.

---

#### `crates/burn-flex/src/ops/conv_common.rs`

**Depth:** read in full (109 lines).
**Role:** `add_bias` and the 3D to 1D/2D squeeze helpers, plus `conv_nd_via_3d!` and `bf16_via_f32!` (found in `ops/mod.rs`).

**Findings**
1. `add_bias(&mut output, bias, batch, channels, spatial)` is a serial loop per `(batch, channel)` plane (one `+= bias[c]` per element). It runs after the GEMM as a second full pass over the output.

**Changes**
- **FLEX-CV9 (P1, S): fuse bias into the GEMM** by pre-filling each output tile with the bias (when the GEMM runs with `read_dst = true`, `alpha = 1`) or by adding it while the tile is still in L2 (inside the per-tile task). For the 1x1 and direct paths, add it per task. At minimum, parallelize `add_bias` over `batch * channels` planes above the threshold and use `simd_scalar_add` for the plane add.

---

#### `crates/burn-flex/src/ops/pool.rs`

**Depth:** non-test code read for the max-pool forward (`max_pool3d_with_indices_impl`), `max_pool3d_backward_impl`, `avg_pool3d_backward_impl` and `adaptive_avg_pool3d_backward_impl`. The avg-pool and adaptive forward kernels (macerator-based) and the dtype wrappers were skimmed.
**Role:** max/avg/adaptive pooling for 1D, 2D, 3D (everything is expanded to 3D, as in `conv.rs`) and their backward passes.

**Findings**
1. `max_pool2d_f32` and the other "without indices" variants call the `_with_indices_` implementation and drop the indices, so inference and eval pay for a full `i64` index tensor (8 bytes per output element, plus its fill and allocation) on every call.
2. `max_pool3d_with_indices_impl` computes `valid_kernel_range` (with integer divisions) three times per output element inside the closure `kernel`, and runs a scalar nested `kd/kh/kw` loop with bounds-checked `x_data[x_idx]` per tap. Only the `(batch, channel)` plane level is parallel (`into_par_iter` over `bc_total`) with no size threshold, so even tiny pools pay the rayon dispatch. There is no SIMD across `ow` for `stride_w == 1`.
3. Outputs are allocated with `vec![neg_inf; ...]` and `vec![-1i64; ...]` (filled, then fully overwritten).
4. Backward kernels (`max_pool3d_backward_impl`, `avg_pool3d_backward_impl`, `adaptive_avg_pool3d_backward_impl`) allocate `vec![zero; bc_total * spatial_in]` and scatter with a scalar loop. They parallelize over planes only when `output.len() >= crate::ops::PARALLEL_THRESHOLD` (4M elements), so a typical `[64, 128, 28, 28]` backward (6.4M) parallelizes but `[32, 64, 56, 56]` (6.4M) is borderline and `[16, 256, 14, 14]` (0.8M) is serial. The avg-pool backward recounts valid taps per output with a full kernel loop before distributing (two passes over the window per output).
5. `max_pool` backward reads indices as `i64` and does `elem::<i64>()` per element; the index tensor is as large as the gradient (8 bytes per element vs 4).
6. f16/bf16 pooling goes through `convert_bf16_to_f32` and `convert_f32_to_bf16`, which are serial `collect()` loops over the whole tensor.

**Changes**
- **FLEX-PL1 (P0, M): a dedicated no-indices max-pool forward** that does not allocate or write indices, with a SIMD fast path for the common case `stride_w == 1` or any stride with contiguous rows (for each output row and each `(kh, kw)` tap, `out_row = max(out_row, in_row[kw..kw+out_w*stride_w step stride_w])`; loop order `oh, kh, kw, ow` so the inner loop is a vector max, like `conv_plane_accumulate_oh_outer`). NaN propagation rules must be kept (`max` with NaN-wins).
- **FLEX-PL2 (P1, M): max-pool forward with indices**: same loop structure, store the index per output with a compare-select. The `max_pool2d_with_indices` backward needs it, so keep it but hoist `valid_kernel_range` out of the `ow` loop (it depends on `od, oh` only for the `kd, kh` ranges and linearly on `ow` for `kw`).
- **FLEX-PL3 (P1, S): parallel thresholds**: use FLEX-C1's elementwise threshold (about 64K to 256K output elements) for both forward and backward, and parallelize over `(bc, oh-block)` when `bc_total < 2 * threads`.
- **FLEX-PL4 (P1, M): pooling backward kernels**: for `avg_pool` precompute `1/count` per output row and column once (counts separate per axis when `count_include_pad = false`), then distribute with contiguous slice adds. For `max_pool` backward use `u32` indices (or per-plane relative indices) to halve index memory traffic; keep `i64` only at the public boundary.
- **FLEX-PL5 (P2, S): 2D adaptive and global average pooling** (`adaptive_avg_pool2d(1, 1)` is a spatial mean per `(b, c)`): add a fast path that is a SIMD row sum per plane. It is used by every ResNet-style head and is currently routed through the generic 3D implementation.
- **FLEX-PL6 (P2, S): bf16/f16** convert chunk-wise inside the kernel rather than through whole-tensor `collect()` conversions.

---

#### `crates/burn-flex/src/ops/attention.rs`

**Depth:** non-test code read in full (about 1,070 lines): dispatch, naive path, flash path, GEMM wrapper, scratch buffers, parallel policy.
**Role:** forward-only scaled dot-product attention. the `ModuleOps::attention` implementation for `Flex` calls `attention()` which picks naive (`seq_q * seq_kv <= 256K`) or flash (tiles of `TILE_KV = 64`).

**Findings**
1. **Training does not use this code at all for attention with a mask or bias, and with any mask-free call it does not use it for the backward.** `Flex` does not override `has_attention_backward` (it defaults to `false`; the CubeCL, dispatch, fusion and router backends do implement it), so `Autodiff::attention` falls back to `attention_fallback`, which is built from tensor ops (`matmul`, `softmax`, `mask_fill`, ...) and saves the full `[B, H, Tq, Tk]` probability tensors for backward. The fused forward here only runs for inference or `no_grad` paths. This is the largest transformer-training gap in the CPU backend.
2. The row softmax in both paths is scalar: `(*s - row_max).exp()` is a libm call per element (not vectorized by LLVM), plus per-element `Option` checks for `softcap`, `mask`, `causal_offset`, `sliding_window` and `bias` inside the innermost loop. For `seq_kv = 512`, `head_dim = 64`, the softmax work (about 262K scalar `exp` per head at roughly 4 to 8 ns each, about 1 to 2 ms) exceeds the two GEMMs (about 67 MFLOP per head, about 0.3 to 0.5 ms at 130 to 200 GFLOP/s). The SIMD softmax in `activation.rs` (`softmax_row_f32_simd`) is not reused.
3. Flash path: for each of `ceil(seq_kv / 64)` tiles it issues two single-threaded `gemm` calls (`m = seq_q`, `n = 64`, `k = head_dim`; then `m = seq_q`, `n = val_dim`, `k = 64`). The `gemm` crate repacks `Q` (and `scores`) on every call, and the second call has `k = 64` which is too small for high GEMM efficiency. Causal masking does not skip fully masked tiles, so causal attention does about 2x the necessary work.
4. Parallelism is only over `batch * heads` (`should_parallelize` requires `num_heads > 1` and work above 256K). With `batch * heads` below the thread count (batch 1 to 4, 8 to 12 heads, 32+ threads) cores idle. Query rows are independent, so they could be split too.
5. The naive path allocates `scores` of `seq_q * seq_kv` per rayon job (`for_each_init`), which is at most 1 MiB for f32; fine, but each head job re-zero-fills it.
6. f16/bf16 inputs are converted to f32 for the whole tensors (`cast_to_f32` for q, k, v and bias) and back.
7. GQA/MQA is handled (good); K/V are re-read per query head.
8. `mask` is a `u8` per `[seq_q, seq_kv]` element read inside the inner loop.

**Changes**
- **FLEX-AT1 (P0, L): native attention backward for Flex.** Implement `has_attention_backward() -> true`, `attention_with_logsumexp` (forward returns `out` and `logsumexp [B, H, Tq]` in f32) and `attention_backward` in `burn-flex`, following the contract and tests of the CubeCL implementation (`burn-cubecl/src/kernel/attention/backward.rs`, `burn-backend-tests/tests/autodiff/attention.rs`). Algorithm per `(batch, kv_head)`, tiled over query blocks `Bq` and KV blocks `Bk` (choose so `Bq * Bk * 4 bytes` is about 128 KiB): recompute `S = Q K^T * scale`, apply the same mask/causal/window/softcap as the forward, `P = exp(S - logsumexp)`, then `dV += P^T dO`, `dP = dO V^T`, `D = rowsum(dO * O)` (computed once per row before the loop), `dS = P * (dP - D)`, `dQ += dS K * scale`, `dK += dS^T Q * scale`. For GQA, sum `dK`/`dV` over the `q_per_kv` heads of a group. Parallelize over `(batch, kv_head, kv_block)` so `dK`/`dV` blocks are owned by one task, and accumulate `dQ` per query block in a task-local buffer, then reduce in a fixed order (deterministic). This removes the saved `[B, H, Tq, Tk]` tensors and the roughly 15 decomposed ops of the fallback. Expected: several times faster attention backward and `O(T)` instead of `O(T^2)` activation memory.
- **FLEX-AT1b (P1, M): mask and bias support in the native path.** `Autodiff::attention` only uses the native backward when `mask.is_none() && attn_bias.is_none()` (see AUTODIFF-A1). Padding masks are the normal case for NLP training, so extend the autodiff side to accept a mask (no gradient) and bias (with `dBias = dS`), and implement it in the Flex kernel.
- **FLEX-AT2 (P0, M): SIMD softmax inside attention.** Split each score tile row into: (a) a SIMD pre-pass that applies `scale`, optional `tanh` softcap, bias add and the mask/causal/window as a compare-and-blend against `-inf` (the mask bounds are intervals per row, so compute `[lo, hi)` once per row and fill the outside with `-inf` instead of testing per element), and (b) the existing `softmax_row_f32_simd` max/exp/sum kernel (online-softmax variant for flash). Replace the scalar `exp`.
- **FLEX-AT3 (P1, M): skip fully masked tiles in causal and sliding-window flash attention** (`kv_start > last_visible_kv(qi_block)`), and restrict the query range of each KV tile to rows that can see it. About 2x for causal.
- **FLEX-AT4 (P1, M): query-block parallelism** for the forward when `batch * heads < 2 * threads`: split `seq_q` into blocks of 64 to 128 rows and make `(batch, head, q_block)` the rayon task, with thread-local scratch (a `thread_local!` scratch pool instead of `for_each_init` per job).
- **FLEX-AT5 (P1, M): a fixed-shape micro-kernel for the score and PV products** that avoids repacking `Q` per tile: pack `Q` once per `(head, q_block)` into the `gemm` crate's packed format if exposed, or switch to `TILE_KV = 128 to 256` when `head_dim <= 64` (the L1 comment in the source assumes a 48 KiB L1d; Golden Cove and later have exactly that). Re-tune on Intel with `intelbench`.
- **FLEX-AT6 (P2, M): bf16 attention without whole-tensor f32 casts**: convert Q, K, V tiles on the fly into the per-task scratch (or use the AMX bf16 kernel of FLEX-M7 for the two GEMMs with f32 accumulation).

---

#### `crates/burn-flex/src/ops/gather_scatter.rs`

**Depth:** non-test code read for `gather` / `gather_2d`, `scatter_update` / `scatter_update_2d`, `select` / `select_2d`, `select_update` / `select_update_2d` (about 1,210 lines). `gather_nd`, `scatter_nd` and the bool wrappers were skimmed.
**Role:** index-based reads and writes. Training uses `select` (embedding forward), `select_assign` with `Add` (embedding backward and `index_select` backward), `gather` (cross-entropy target pick, `argmax`-based metrics) and `scatter_add` (backward of `gather`).

**Findings**
1. All write-style ops (`scatter_update`, `select_update`, hence `scatter_add`, `select_add`, `select_assign`) are single-threaded scalar loops that go through a generic `update(&mut dst, value)` closure. The 2D `dim = 0` case does `for j in 0..tensor_cols { update(&mut result[dst_start + j], value_data[src_start + j]) }`, which vectorizes at best to a scalar-ish add loop and is never parallel.
2. If the destination is not unique or not dense, both `scatter_update` and `select_update` first copy the whole destination (`to_vec()`), then write into it. Under autodiff the destination is usually a fresh zero tensor (unique), so the in-place branch is the normal one, but the zero tensor itself is a full-size allocation: for `embedding_backward` it is `[n_embeddings, d_model]` (for example 50K x 768 f32 = 150 MB zero-filled and then touched every step), and for the backward of `gather` over log-probabilities it is `[B*T, V]`.
3. `embedding_backward` in `ops/module.rs` is `float_zeros([n_embeddings, d_model])` followed by `float_select_assign(..., Add)`; the default in `burn-backend` is identical. The gradient is therefore dense, and the optimizer then updates all `n_embeddings * d_model` rows each step (see the burn-optim notes).
4. The N-D paths (`gather` for rank 3+, `scatter_update` rank 3+, `select` with `dim` not 0 and rank 3+) compute the source index per element with a divide-and-modulo loop over `ndims` (`compute_gather_index`, the `out_idx` loops in `select`). That is 5 to 20x slower than a strided copy. `select` for rank 3+ with `dim == 0` uses bulk row copies (good), but only serially, and not for the `dim == last` case.
5. `select_2d` for `dim == 0` already uses `Vec::with_capacity` plus `set_len` (uninitialized output) and parallelizes above 4 MiB of output with 64K-element tasks. This is the right shape and an existing precedent for FLEX-T1; `gather_2d` instead uses `vec![E::default(); n]` and `par_chunks_mut(indices_cols)`, which with `indices_cols == 1` (cross-entropy gather) creates one-element chunks.
6. `read_indices` normalizes the index tensor to `isize` (borrowed when the dtype is already `i64`), and `checked_index` bounds-checks each index (needed; cheap).

**Changes**
- **FLEX-G1 (P0, M): parallel, deterministic `select_assign(Add)` / `scatter_add` for 2D `dim = 0`** (embedding backward). Two-phase: (a) build `(row, source position)` pairs, sort by destination row with a stable counting or radix sort (indices are bounded by `n_embeddings`), (b) give each destination row range to one rayon task that sums its source rows in original order. This is deterministic (same addition order per row as the serial code) and has no atomics. For duplicates inside one row (very common for frequent tokens) it keeps the order. Add SIMD `dst_row += src_row` (use `simd::add_assign` or a `chunks_exact(LANES)` loop).
- **FLEX-G2 (P0, M): sparse embedding gradient** (companion to FLEX-MO5): when `n_embeddings * d_model` is large and the batch touches few rows, return only the touched rows and let the optimizer apply a sparse update (`burn-optim`, `burn-core` `GradientsParams`). If a dense gradient is required, at least avoid zero-filling then scatter by using `calloc`-backed zero pages (already the case for `vec![0; n]`) and parallelizing FLEX-G1, so untouched rows cost no memory traffic.
- **FLEX-G3 (P1, S): rewrite the N-D index math** in `gather`, `scatter_update` and `select` with an odometer (incrementing coordinates and adding strides) or, better, by collapsing leading dims: for `dim = k`, view the tensor as `[outer, dim_size, inner]` and the indices as `[outer, n_idx, inner]`, and run three nested loops with `inner` contiguous. Use bulk copies when `inner >= 8`.
- **FLEX-G4 (P1, S): cross-entropy gather**: when `indices_cols == 1` and `dim == 1` the work is a per-row pick; process `MIN_ELEMS_PER_TASK`-sized row batches (like `select_2d`) instead of `par_chunks_mut(indices_cols)`.
- **FLEX-G5 (P1, S): `gather_2d` and `gather` N-D outputs** should use uninitialized output buffers (FLEX-T1); every element is written.
- **FLEX-G6 (P2, M): fused cross-entropy** (see NN-L1) removes the `gather` plus `scatter_add` pair and the `[B*T, V]` log-probability tensor from the training step, which is the dominant use of these ops in language-model training.

---

#### `crates/burn-flex/src/ops/mask.rs`

**Depth:** non-test code read for `mask_fill`, `mask_fill_f32/f64` and the structure of `mask_where` (about 600 lines).
**Role:** `mask_fill` (attention masks, `masked_fill` in losses) and `mask_where` (`where`).

**Findings**
1. `mask_fill_f32` and `_f64` use the SIMD kernel (`crate::simd::mask_fill_f32`) only for the out-of-place case with contiguous tensor and mask. When the tensor is unique (the usual case for `scores.mask_fill(mask, -inf)` right after a matmul), they call generic `mask_fill`, which is a scalar branchy loop (`if m != 0 { *t = value }`), single-threaded.
2. A broadcast mask (`[1, 1, T, T]` over `[B, H, T, T]`, the causal and padding case) is not contiguous after `broadcast_binary`, so the in-place path takes `collapse_for_zip` plus `zip_apply_inplace` (serial; see FLEX-Z1) or, with negative strides, the `StridedIter` per-element fallback.
3. `mask_where` has the same structure plus a `zip3` path with `out.push` per element (see FLEX-Z2).
4. f16 and bf16 use the generic scalar path.
5. The `uninit_vec` helper (with `set_len`) is a third copy of the uninitialized-output pattern (the others are `select_2d` and `FlexTensor::empty` users).

**Changes**
- **FLEX-K1 (P0, S): SIMD and parallel in-place `mask_fill`** for f32/f64 (and bf16/f16 as 16-bit lanes): load mask bytes, widen to a lane mask (`vpmovzxbd` then compare, or AVX-512 `k` mask from `vpcmpub`), blend `value`. Route the unique case through it. With FLEX-Z1 the broadcast-mask case also becomes parallel.
- **FLEX-K2 (P1, S): mask row-pattern fast path.** When the mask is broadcast over leading dims (`stride == 0` outside the last two dims), process one `[T, T]` mask tile against many `[T, T]` score tiles with the same mask bytes hot in L1/L2, in parallel over `(batch, head)`.
- **FLEX-K3 (P1, S): dedupe the uninitialized-vector helper.** Put one sound `uninit_vec`/`MaybeUninit` constructor in `tensor.rs` (FLEX-T1) and remove the local copies.
- **FLEX-K4 (P2, S): `mask_where`** `zip3` inner loop rewritten without `push` (FLEX-Z2); add a SIMD select for contiguous f32.

---

#### `crates/burn-flex/src/ops/float.rs`

**Depth:** non-test code scanned in full (about 1,360 lines, mostly one-line forwarding methods) with `float_random`, `float_cast`, binary and scalar wrappers, and the initializers read in detail.
**Role:** the `FloatTensorOps` implementation for `Flex`: forwards almost everything to `binary_op`, `scalar_op`, `unary_op`, `reduce`, `gather_scatter` and so on.

**Findings**
1. `float_random` builds the data with `TensorData::random` driven by a single `FlexRng` (`StdRng` from `burn_std::rand`, a ChaCha-based generator), serially (`FlexTensor::from_data` then only moves the bytes, no copy). Dropout (`burn-nn` `Dropout::forward` calls `input.random_like(Distribution::Bernoulli(p))`) therefore generates a full-size f32 random tensor on one core every training step, and then does `input * random` and `x * (1/p)` as two more passes, and autodiff keeps the random tensor for the backward.
2. `float_cast` (used by every mixed-precision cast) is `src.iter().map(|&v| Dst::from_elem(v)).collect()` after `to_contiguous()`: a serial per-element loop through the generic `Element::from_elem` conversion, with no SIMD and no parallelism. Only the f64 to f16/bf16 cases have a special branch.
3. `float_add`, `float_mul`, `float_add_scalar`, and so on, dispatch to `binary_op`/`scalar_op` (see FLEX-B1, FLEX-B2): scalar ops use a scalar closure with an f64 parameter and no SIMD.
4. `float_zeros`/`float_ones`/`float_full` (lines about 1190 to 1225) build buffers serially.
5. `float_clamp`, `float_sign`, `float_powf_scalar`, `float_powi_scalar` are scalar `unary_op` closures; `float_clamp` is used in gradient clipping by value and in losses (`log` clamps).
6. `float_cumsum`/`cumprod` are serial (see `cumulative.rs`).

**Changes**
- **FLEX-F1 (P0, M): parallel, SIMD, counter-based random generation.** Generate in 64K-element blocks, each seeded from `(key.seed(), block_index)` with a counter-based generator (Philox4x32-10 or a SplitMix64/xoshiro256++ seeded per block), in parallel, writing directly into uninitialized tensor storage (no `TensorData` intermediate, no copy). The output is then deterministic for a given seed independent of the thread count, though different from the current `StdRng` stream (document and add a changelog note). Use the SIMD integer-to-float conversion (`(bits >> 9) | 0x3F800000 - 1.0`) for uniform and Box-Muller or Ziggurat for normal.
- **FLEX-F2 (P0, M): fused dropout.** Add a backend hook `dropout(x, prob, seed) -> (y, mask)` where the mask is a bit-packed or `u8` tensor (4 to 32x smaller than the f32 mask), generated and applied in one parallel pass (`y = x * mask * (1/keep)`), with a `dropout_backward(grad, mask, scale)` that multiplies in one pass. Needs `burn-backend`, `burn-autodiff` (a stateful node saving only the mask) and `burn-nn` changes (see NN-D1). Removes one full-size random tensor, two passes, and the saved f32 mask.
- **FLEX-F3 (P0, S): SIMD and parallel `float_cast`** between f32, bf16 and f16: use `vcvtneps2bf16` (AVX512-BF16) or the integer-shift emulation on older CPUs, `vcvtps2ph`/`vcvtph2ps` for f16, in 64K-element parallel chunks, into uninitialized output.
- **FLEX-F4 (P1, S): `float_zeros`/`float_ones`/`float_full`** use `FlexTensor::zeros` (calloc, lazily zero) for zeros; fill in parallel chunks above the threshold for `ones` and `full`.
- **FLEX-F5 (P1, S): SIMD `clamp`, `sign`, `powf_scalar(2.0)`, `powi_scalar(2)`** lane ops (square is the common `powf_scalar` case in `mse_loss` and normalization), `powf_scalar(0.5)` as `sqrt`.

---

#### `crates/burn-flex/src/ops/comparison.rs`

**Depth:** structure and the `compare` entry point read; SIMD kernels for f32 skimmed (975 non-test lines).
**Role:** `equal`, `greater`, `lower` and so on, returning `u8` boolean tensors. Used to build masks (`relu_backward` default, `clamp` backward, `max` backward masks, `where`).

**Findings**
1. f32 has a SIMD path (`compare_f32` with `simd_hint`). f64, f16 and bf16 use `compare_typed` with a scalar closure (f16/bf16 convert per element to f32).
2. The strided fallback uses `StridedIter` per element.
3. No parallelism (the SIMD `simd::compare_*` kernels may fan out over rayon via `portable.rs`; verify per function).
4. Output is a `Vec<u8>` allocated per call (`vec![0; n]` or `collect`).

**Changes**
- **FLEX-CM1 (P2, S): route f64 and 16-bit comparisons through SIMD lane ops** and take the broadcast-aware parallel path (FLEX-Z1). Low priority: comparisons are mostly consumed by `mask_fill`/`mask_where`, which dominate.

---

#### `crates/burn-flex/src/ops/cat.rs`

**Depth:** read in full (119 lines).
**Role:** `cat` along any dim (transformer KV caches, multi-head concat, skip connections, backward of `slice`).

**Findings**
1. `cat_impl` appends with `extend_from_slice` per `(outer, tensor)` chunk: serial and memory-bound. The `dim == 0` all-contiguous case is one `memcpy` per tensor; every other case calls `to_contiguous()` on each input first (a full extra copy for permuted inputs, for example the `swap_dims` outputs of attention) and then copies again.
2. For a `cat` along the last dim of several `[N, d]` tensors, the inner chunk is only `d` elements (for example 64), so the loop does `N * k` small `memcpy` calls.

**Changes**
- **FLEX-CAT1 (P1, S): parallel `cat`** over the outer index range above the threshold, writing into pre-sized uninitialized output through disjoint output slices (the destination of each `(outer, tensor)` chunk is known in advance).
- **FLEX-CAT2 (P1, S): avoid the intermediate `to_contiguous`** for strided inputs by copying each input's rows directly into the destination slice with the collapsed-copy helper (`copy_contiguous`-style, FLEX-T5), so permuted or sliced inputs cost one pass instead of two.

---

#### `crates/burn-flex/src/ops/slice.rs`

**Depth:** non-test code read in full (about 290 lines).
**Role:** `slice` (zero-copy view) and `slice_assign` / `slice_fill`.

**Findings**
1. `slice` is zero-copy, which is good, but the result is a strided view; many downstream ops (matmul, softmax, `reshape`) call `to_contiguous()` immediately, so QKV splits and similar patterns still pay one copy per view.
2. `slice_assign` and `slice_fill` write serially (`copy_from_slice` per row or an odometer loop). If the destination is not unique, `tensor.into_contiguous()` copies the whole destination first. Under autodiff, the backward of `slice` is `slice_assign` into a zero tensor of the full source shape, and the backward of `cat` slices the gradient; both allocate full-size tensors per chunk for large activations.
3. The N-D inner-contiguous path allocates `outer_indices` and `slice_info` `Vec`s per call and recomputes `dst_offset` with a rank-length loop per row (fine for large rows, slow for rows of 8 to 64 elements).

**Changes**
- **FLEX-SL1 (P1, S): parallel `slice_assign`** when the written region exceeds the threshold (split over the leading sliced dim).
- **FLEX-SL2 (P1, M): avoid the zero-tensor-plus-`slice_assign` pattern in the backward of `slice`** with an accumulate-into-existing-gradient op (`slice_add`), or a backward that writes the gradient chunk straight into the parent's accumulating buffer. This sits in `burn-autodiff` (see AUTODIFF-S1); Flex needs a `slice_assign` variant that adds.
- **FLEX-SL3 (P2, S): use `SmallVec`** for the per-call index vectors.

---

#### `crates/burn-flex/src/ops/expand.rs`

**Depth:** non-test code read in full (140 lines).
**Role:** broadcast shape logic and `expand` as a zero-stride view.

**Findings**
1. All metadata only; no data copies. `broadcast_binary` returns early when the shapes match. Each call builds `Vec`s (`broadcast_shape`, `new_strides`) and clones the `Shape` (SmallVec-backed, cheap), so it costs a few small allocations per op (see FLEX-T4).

**Changes**
- **FLEX-X1 (P2, S):** `SmallVec` for `new_strides` and `broadcast_shape` results, together with FLEX-T4.

---

#### `crates/burn-flex/src/ops/repeat_dim.rs`

**Depth:** read in full (52 lines).
**Findings:** `zeroed_bytes` allocation followed by a serial `copy_from_slice` loop over `outer * times` chunks. It is used by `repeat` and by GQA K/V expansion if done at the tensor level.
**Changes**
- **FLEX-RD1 (P2, S):** parallelize over `outer` above the threshold and use uninitialized output (FLEX-T1); prefer an `expand` (stride-0 view) plus a single contiguous copy when the consumer needs contiguity.

---

#### `crates/burn-flex/src/ops/interpolate.rs`

**Depth:** structure, parallel usage and dispatch skimmed (1246 non-test lines); inner loops not read in detail.
**Role:** nearest, bilinear and bicubic interpolation forward and backward (vision decoders, upsampling).
**Findings:** the forward kernels use rayon (10 `par_`/`into_par` sites) and the backward kernels are written as per-plane scatter loops. No SIMD (`simd` count 0). bf16/f16 route through whole-tensor f32 conversions.
**Changes**
- **FLEX-IN1 (P2, M):** SIMD the horizontal pass of bilinear (precompute the `(index, weight)` tables per output column once; process rows as `out_row = w0 * in_row[i0] + w1 * in_row[i1]` with gathers or, better, a vertical pass with pure vector math). Only relevant for vision workloads.

---

#### Skimmed or not on the training path (`ops/*.rs`)

- `cumulative.rs` (281 lines): `cumsum`/`cumprod`/`cummin`/`cummax` are serial scalar loops; cumulative scans are rare in training. **FLEX-CU1 (P2, S):** parallelize over the independent outer/inner positions.
- `unfold.rs` (118 lines): `push` loop per element; used by `unfold`/sliding windows. **FLEX-UN1 (P2, S):** build the view with strides (unfold is a strided view) instead of copying.
- `int.rs` (1489 lines) and `bool.rs` (588 lines): integer and boolean element-wise ops with no rayon and no SIMD in `int.rs`. They sit on the data-prep side (indices, labels, one-hot) rather than in the float training loop. **FLEX-I1 (P2, M):** share the SIMD/parallel binary machinery from `binary.rs` for `i32`/`i64` add, mul and comparisons, and make `int_argmax` etc. parallel. Only matters if a workload does integer-heavy preprocessing on the training device.
- `flip.rs`, `qtensor.rs`, `sort.rs`, `fft.rs`, `deform_conv.rs`, `grid_sample.rs`, `collective.rs`, `transaction.rs`: not read in detail. They are not on the dense-model training hot path (sort/fft/deform/grid-sample are specialized ops; `qtensor` is quantized inference; `collective` and `transaction` are coordination code). Marked "not reviewed" in the file table.

### 3.2 `burn-backend` (traits and default decompositions)

#### `crates/burn-backend/src/backend/ops/{modules/*, activation.rs, tensor.rs}` (traits and default decompositions)

**Depth:** read closely for `ops/modules/{linear.rs, attention.rs, base.rs, conv.rs}` (the `linear`, `layer_norm`, `attention` defaults and the conv backward helpers, including the `conv2d_bias_backward` default); the rest of `burn-backend` (48 files) listed only.
**Findings:** the defaults build every composite operation from elementwise operations (`layer_norm` is 11 tracked operations; `conv2d_bias_backward` does `swap_dims` plus `reshape` and then reduces; `float_sum_dims` folds `sum_dim`). Flex inherits these unless it overrides them, and autodiff inherits them unless it overrides them. The findings and the proposed overrides are recorded where they take effect: FLEX-MO1 to FLEX-MO5 (Flex module ops), AUTODIFF-L1 (softmax, layer norm, rms norm), AUTODIFF-A1 (attention backward), AUTODIFF-CV1 (conv bias backward).
**Changes:**
- **BACKEND-1 (P0, M): decide the new hook list once.** Add these methods as required trait methods with a documented default decomposition so the other backends keep working: `softmax_backward`/`log_softmax_backward` (or an `ActivationOps::softmax` that autodiff can wrap), `layer_norm` and `layer_norm_backward`, `rms_norm` and its backward, fused optimizer steps (OPT-ADAM1), `sum_to_shape` (FLEX-R4), `silu`/`gelu_approximate` with backward (TENSOR-A1), and fused cross-entropy (NN-L1). Keep the AGENTS.md rule: new backend trait methods are required, not `unimplemented!()`.

### 3.3 `burn-autodiff` (reverse-mode automatic differentiation)

Autodiff is a decorator over the backend. Anything it does not override is decomposed into tracked operations by the defaults in `burn-backend`. The default checkpointing strategy is `NoCheckpointing` (`GradientCheckpointingStrategy::Disabled`). Training does not currently use Flex's fused softmax, layer norm or attention, for three reasons: autodiff has no override for `softmax`, `log_softmax` or `layer_norm`; Flex does not report `has_attention_backward`; and the `burn-nn` attention modules never call `module::attention`.

#### `crates/burn-autodiff/src/runtime/graph.rs`

**Depth:** read in full (client, `GraphLocator`, `select`/`analyse`/`merge`, `GraphCleaner`).
**Role:** the only autodiff client (`GraphMutexClient`). Every tracked op calls `register` here; every `backward` starts and ends here.

**Findings**
1. Every tracked forward op takes the process-wide `STATE` mutex (`GraphMutexClient::graph`), looks the node and each parent up in `GraphLocator.graphs: BTreeMap<NodeId, Arc<Graph>>`, and then takes the per-graph mutex. In single-process training there is one graph, so the global lock buys nothing, and with several training threads (multi-device, data-parallel on CPU sockets) it serializes graph recording across threads.
2. `analyse` allocates a scratch `BTreeMap<NodeId, Arc<Graph>>` on every op that has parents, only to find out that all parents point to the same graph. On a no-collision result with a new node, `select` inserts the node into the `graphs` BTreeMap and a `keys` `HashSet` (`register_key`). That is two ordered or hashed inserts per op that grow with the number of live nodes.
3. Per op the recording work is roughly: one `Arc<Node>` with a `Vec<Parent>`, one `Arc<NodeId>`, one `Box<dyn Step>`, one `Vec<Parent>` copy in `GraphMemoryManagement::register` (`parents.to_vec()`), a `HashMap` insert into `steps`, a `HashMap` insert into `actions_builder` (even when the builder is empty), a `HashSet` remove per parent plus two more inserts in memory management, plus the `Box<dyn Any>` per checkpointed tensor. That is about 8 to 12 allocations and 8 or more hash or tree operations per op. For GEMM-sized ops this is noise (a few microseconds); for small batches, small hidden sizes, or an op decomposed into 9 tracked ops (see AUTODIFF-L1) it is a visible fraction of the step. This is an estimate from reading the code; it has not been measured.
4. `GraphCleaner::cleanup_orphaned_entries` runs after every `backward`. It takes `STATE`, clones the whole `graphs` BTreeMap (one entry per live node id, many pointing to the same `Arc<Graph>`), releases the lock, and then iterates every entry, calling `try_lock` and `maybe_useful()` on the same graph repeatedly. After a normal single-loss step the live set is small (parameters plus whatever the caller still holds), so the clone is cheap; it grows when the caller keeps activations or logits alive across `backward` (metrics, logging, hooks), and it also contends with other threads recording ops.
5. `NodeCleaner::init` holds the `STATE` guard for the whole `cleanup` of a backward, blocking other threads' forward recording during it.

**Changes**
- **AUTODIFF-R1 (P1, M): cheaper op registration.** In order of risk: (a) skip `actions_builder.insert` when the `CheckpointerBuilder` is empty (`build_tape` already treats a missing entry as "no actions"); (b) in `analyse`, replace the scratch `BTreeMap` with a small inline array of distinct graph origins compared by pointer (parents rarely exceed 3); (c) let `GraphMemoryManagement` keep a `NodeRef` (an `Arc` clone) instead of copying `Vec<Parent>` (the node already owns `parents`); (d) larger change: keep a graph handle with each node and union-merge graphs with a forwarding pointer, so the common single-graph path takes only the per-graph mutex and never `STATE`. Do (a) to (c) first, then measure with a micro benchmark (100k tracked `add` on tiny tensors) before (d).
- **AUTODIFF-R3 (P2, S): dedupe the orphan sweep.** Iterate unique graphs (by `Arc::as_ptr` or `origin`) while holding the lock, instead of cloning the whole map and visiting each node id; skip the sweep when no graph reports `maybe_useful() == false` (for example keep a cheap "dirty" counter incremented when a node's last external reference drops). Release `STATE` before `cleanup` work where `NodeCleaner` allows it.

---

#### `crates/burn-autodiff/src/runtime/server.rs`

**Depth:** read in full (`register`, `backward`, `build_tape`, `execute_steps`, `cleanup`).
**Role:** per-graph state: `steps`, `actions_builder`, `memory_management`; builds and executes the backward tape.

**Findings**
1. `build_tape` runs once per backward and does, for every consumed node: `steps.remove`, `actions_builder.remove`, `memory_management.consume_node`, a `Vec<NodeId>` allocation of its parents for `NodeTree` (`tree.insert(id, parents.collect())`), and (with `std`) a hash `entry` per parent edge to build `n_required_map`.
2. `n_required_map` and `distributed_params` exist only for distributed gradient synchronization. In a single-process run `distributed_params` is empty, so the per-edge hashing is wasted. The `NodeTree` is only read by checkpoint recomputation (`update_n_required_of_parents`, `topological_sort_visit`), and the default strategy, `NoCheckpointing`, never creates a `Recompute` action, so the tree is built and never read.
3. `execute_steps` is strictly sequential, one step at a time in decreasing depth. This is acceptable for Flex because each op is parallel inside; independent branches at equal depth (q/k/v projections, parallel residual branches) cannot overlap. With the single `Gradients` container behind `&mut`, parallel steps would need locking and would fight rayon for cores, so the expected gain is small.
4. `maybe_useful` and `free_unused_roots` rescan all nodes (see `memory_management.rs`).

**Changes**
- **AUTODIFF-T1 (P1, S): build only what the run needs.** Build `NodeTree` only when the `CheckpointerBuilder` contains at least one `Recompute` action (add `has_recompute()`); compute `n_required_map` only when `distributed_params` is non-empty, in a second pass over the already collected steps' `parents()`; reserve `steps`/`tree` capacities from `nodes.len()`.
- **AUTODIFF-X1 (P3, L, not recommended yet): run independent same-depth steps concurrently.** Only worth studying after Flex ops stop saturating the machine (small hidden sizes, many heads). Needs a `Gradients` that tolerates concurrent registration and a rayon-aware scheduler so it does not oversubscribe. Listed to document that it was considered.

---

#### `crates/burn-autodiff/src/runtime/memory_management.rs`

**Depth:** read in full.
**Role:** decides which nodes remain useful after a backward and frees the rest.

**Findings**
1. `free_unavailable_nodes` clones `leaves` twice, runs a recursive `unavailable_propagation` (clones a `Vec<Parent>` per visited node, recursion depth equals graph depth), then `useful_propagation`, then `identify_leaves_and_deletables` (again clones parents per node).
2. `PopNodeSet::pop` is `hash_set.iter().next().copied().and_then(|id| hash_set.take(&id))`. A hashbrown iterator starts scanning control bytes at the start of the table every time, so popping from a set whose front buckets are already empty, or from an empty set that once grew, costs time proportional to the table capacity per pop. `useful_propagation` calls `pop` on two such sets per loop iteration. This is a suspected quadratic pattern; it is only reached for the nodes that remain after the tape is consumed.
3. All of this works on the set of nodes that remain after the tape is consumed, which is small in a plain `loss.backward()` loop. It grows when the caller holds many intermediate tensors (logging logits, metrics, gradient accumulation across several graphs, an RNN unrolled over thousands of steps with retained outputs).

**Changes**
- **AUTODIFF-R2 (P2, S): make the post-backward sweep linear and non-recursive.** Replace `PopNodeSet` with a `Vec` stack plus a visited set; iterate parents by borrowing (`self.nodes.get(&id)` with split borrows or index-based storage) instead of `.cloned()`; make `unavailable_propagation` iterative (explicit stack) to remove a stack-overflow risk on very deep graphs. Add a micro benchmark that keeps 50k activations alive across `backward`, and check the sweep is below 1 ms.

---

#### `crates/burn-autodiff/src/checkpoint/builder.rs`

**Depth:** read in full.
**Role:** collects checkpoint actions during forward and turns them into the `Checkpointer` before backward.

**Findings**
1. `insert_checkpoints` loops over every entry of `n_required_map` and, for each, does `explicit_actions.iter().position(|a| a.id() == node_id)` followed by `Vec::remove(pos)` (and the same on `backup_actions`). That is O(A) search plus O(A) shift per action, so O(A^2) per backward, with A = number of checkpointed tensors (several per op: `linear` stores x and weight, `mul` stores both operands, `matmul` both operands, and so on). For a transformer step with several thousand tracked ops A is in the tens of thousands, so this is tens of millions of comparisons plus memmoves per step on one thread. It runs under the graph lock, after the whole forward and before the first backward step.
2. `update_n_required_of_parents` is recursive and checks `stop_nodes.contains(&id)` on a `Vec`, so it is O(N * S) and its stack depth equals graph depth. It only runs for `Recompute` actions, so it is inactive under `NoCheckpointing`.
3. `find_stop_nodes` builds a `Vec<NodeId>` from all actions (chain of explicit and backup) even when nothing recomputes.

**Changes**
- **AUTODIFF-C1 (P0, S): remove the quadratic scan.** Store actions in `HashMap<NodeId, CheckpointingAction>` (keep two maps, explicit first then backup, with `entry().or_insert` to keep the existing "first one wins" semantics) so `insert_checkpoints` becomes O(A). Make `stop_nodes` a `HashSet`, and make `update_n_required_of_parents` iterative. Add a test that builds 50k checkpoints and runs under a time bound, and keep the existing checkpoint tests (`export_tests` assertion that the checkpointer is empty at the end).
- **AUTODIFF-C2 (P2, S): skip the whole builder when nothing is memory bound.** If no explicit action is a `Recompute` and there are no backups, `build` can fill `backward_states` directly from `explicit_actions` with counts, without `find_stop_nodes` or the n_required recursion.

---

#### `crates/burn-autodiff/src/checkpoint/base.rs`

**Depth:** read in full.
**Role:** `Checkpointer::retrieve_node_output`, used by almost every backward step to fetch saved forward tensors.

**Findings**
1. `retrieve_node_output` always calls `topological_sort`, which allocates a `HashSet` and a `Vec` and recurses, even when the requested state is already `Computed` (always true under `NoCheckpointing`). It also wraps the work in `log_autodiff` closures. This happens one to three times per backward step.
2. For `Recompute` states `node_tree.parents(&node_id)` returns `self.map.get(node_id).cloned()`, a `Vec` clone per visited node.

**Changes**
- **AUTODIFF-C3 (P1, S): fast path for computed state.** At the top of `retrieve_node_output`, if `backward_states.get_state_ref(&node_id)` is `Computed`, skip the sort and call `get_state` directly. Return `&[NodeId]` from `NodeTree::parents` instead of cloning.

---

#### `crates/burn-autodiff/src/checkpoint/state.rs`

**Depth:** read in full.
**Role:** the map from node id to saved or recomputable state; reference counted by `n_required`.

**Findings**
1. `get_state` does `self.map.remove(node_id)`, and when the state is still needed it downcasts a reference, clones the tensor (an `Arc` bump for Flex) and re-inserts the state. That is two hash operations plus a `Box<dyn Any>` downcast per retrieval when `n_required > 1`. `x` and `weight` of a `linear` with a tied weight, or any tensor consumed by two ops, hit this path.

**Changes**
- **AUTODIFF-C4 (P2, S): decrement in place.** Use `get_mut` to decrement `n_required`, clone the content only if the count stays above zero, and remove the entry only when it reaches zero.

---

#### `crates/burn-autodiff/src/checkpoint/strategy.rs`, `retro_forward.rs`

**Depth:** read in full.
**Role:** `NoCheckpointing` (default) treats every op as compute bound; `BalancedCheckpointing` keeps memory-bound ops (elementwise, reshape, slice) as recomputable.

**Findings**
1. Every elementwise op builds its `RetroForward` value and `slices.to_vec()` (slice, expand, reshape, etc.) before the strategy decides to drop it. Under `NoCheckpointing` that is wasted work for each op (small allocations, for example `RetroSlice` takes a `Vec<Slice>`).
2. Under `NoCheckpointing`, memory-bound ops save their input and recompute their output in backward (see AUTODIFF-E1), which is the opposite of what a compute-bound strategy wants.

**Changes**
- **AUTODIFF-C5 (P3, S): construct retro-forward state lazily.** Pass a closure to `retro_forward(...)` so `NoCheckpointing` never builds it.

---

#### `crates/burn-autodiff/src/grads.rs`

**Depth:** read in full.
**Role:** gradient container and accumulation.

**Findings**
1. `register` accumulates with `B::float_add(value, old)`. For Flex, `binary_op_f32` reuses either operand buffer when it is unique, so the usual cases (a fresh gradient accumulated onto a shared one, or the reverse) do not need a new allocation. This was checked against the Flex binary-op code, not measured.
2. Leaf parameters use `Requirement::Grad`, so `consume` does `container.get` (a clone) rather than a `remove`. This is harmless: the optimizer visitor in `burn-optim` (`visitor.rs`) calls `grad_remove`, which takes the gradient out of the container, so the optimizer sees a unique buffer.
3. `on_register` is a `dyn FnMut` called for each registration only when distributed; no cost otherwise.

**Changes**
- **AUTODIFF-S1 (P1, M): accumulate into a slice.** Add `Gradients::register_with(node_id, |existing: Option<Tensor>| -> Tensor)` so the backward of `slice` can do `slice_assign(existing_or_zeros, slices, grad)` in place instead of building a parent-sized zero tensor and then adding two full tensors (see `ops/tensor.rs`, `float_slice`).

---

#### `crates/burn-autodiff/src/tensor.rs`, `backend.rs`, `lib.rs`, `utils.rs`, `graph/*.rs`

**Depth:** `tensor.rs`, `backend.rs` (all but the middle section of the `Backend` impl, which only forwards to `B`), `utils.rs`, `graph/node.rs`, `graph/traversal.rs`, `graph/base.rs`, `graph/requirement.rs`, `runtime/client.rs` read in full. `lib.rs`, `distributed.rs`, `graph/mod.rs` skimmed.
**Role:** tensor wrapper, node metadata, backend wiring.

**Findings**
1. `AutodiffTensor::node()` clones the `NodeRef` and the `Arc<NodeId>` for every op input (two atomic increments per input, two decrements when the guard drops).
2. `utils::duplicate` collects into a `Vec` and then `try_into().unwrap()` for a fixed-size array on every `binary` backward step (one heap allocation per step).
3. With the `std` feature, `crate::collections::{HashMap, HashSet}` are the `std::collections` types (SipHash with `RandomState`); without it they are `hashbrown`. Every map in `grads`, `checkpoint`, `runtime` and `graph` is keyed by a `u64`-sized `NodeId`, so SipHash is pure overhead.
4. `AutodiffTensor::can_mut` defers to the primitive's own unique check, which is what makes shared operands (saved for backward) disable Flex's in-place paths. This is correct, and it is why FLEX-B1 is P0.

**Changes**
- **AUTODIFF-U1 (P2, S): drop the `Vec` in `duplicate`.** Build the array directly, for example `core::array::from_fn(|i| nodes[i].as_ref().map(|_| obj.clone()))`. Reference counts stay the same as today (the original is dropped after the clones, so with a single tracked parent the gradient is unique).
- **AUTODIFF-U2 (P2, S): cheap hashing for ids.** Use an identity-style or `ahash`/`foldhash` hasher for every `HashMap<NodeId, _>` and `HashSet<NodeId>` in `grads`, `checkpoint`, `runtime` and `graph` (all keys are monotonically increasing `u64` counters).

---

#### `crates/burn-autodiff/src/ops/base.rs`, `backward.rs`

**Depth:** read in full.
**Role:** op preparation (`OpsPrep`), `binary`/`unary` helpers, `broadcast_shape`.

**Findings**
1. `binary` computes the lhs gradient while the clone destined for the rhs is still alive, so the lhs closure sees a shared gradient; the rhs closure then sees a unique one (the clone was dropped), and Flex's binary kernels reuse a unique operand in place (verified in `burn-flex` `binary.rs`: lhs-unique and rhs-unique branches). When only one parent is tracked, `duplicate` clones once and drops the original, so the closure gets a unique gradient. Nothing to fix here; recorded so nobody "optimizes" it.
2. `broadcast_shape` reduces all broadcast dims with one `float_sum_dims` call, but the `FloatTensorOps::float_sum_dims` default is a left fold of `float_sum_dim`, and Flex does not override it (only `float_sum_dim`). The first reduction therefore reads the whole gradient and writes an intermediate, and the second reduces the intermediate. For a bias of shape `[D]` added to `[B, T, D]` the sum over dim 0 reads B*T*D and writes T*D, then the sum over dim 1 reads T*D: the first pass dominates and is a strided reduction (single-threaded in Flex, see FLEX-R1).
3. `OpsPrep::checkpoint` is the only way to save tensors; all saved tensors are `Arc` clones for Flex, so memory cost is zero but the saved buffers cannot be reused in place (see FLEX-B1).

**Changes**
- **AUTODIFF-B1 (P1, M): `sum_to_shape` for broadcast gradients.** After FLEX-R4 adds a backend `sum_to_shape(grad, target)` hook (with a default decomposition), call it from `broadcast_shape`. The Flex override reduces every broadcast axis in one pass, parallel over the output.

---

#### `crates/burn-autodiff/src/ops/tensor.rs` (4903 lines)

**Depth:** read closely: `float_add/sub/mul/div`, `float_matmul`, `float_cross`, `float_reshape`, `float_swap_dims/permute`, `float_expand`, `float_repeat_dim`, `float_slice`, `float_cat`, `float_gather`, `float_select`, `float_mask_fill/where`, `float_sum/mean/sum_dim/mean_dim`, `float_exp/log/log1p/sqrt/recip/neg/abs/tanh/erf/sin/cos`, `float_powf_scalar_impl`, `float_powf`, `float_max_dim`, `float_cast`, `float_cumsum`, `BinaryOpsBroadcast`. The remaining ops (about 60 including `topk`, `sort`, `argmax`, comparison and `is_nan`, trig and hyperbolic variants, `float_flip`, `float_unfold`, scatter-nd) were scanned by name and by the structure of their backward closures; no hot-path findings were made for them.
**Role:** one `Backward` implementation per float op. Training performance depends on how many full-size passes each backward closure runs, because Flex ops are bandwidth-bound for elementwise work.

**Findings (by op family)**
1. **Reductions create a constant tensor with three passes.** `float_mean` backward does `float_ones(shape)` (write N), `float_mul_scalar(ones, 1/N)` (read and write N), `unsqueeze_like` plus `float_mul(val, grad)` (read and write N). `float_sum` does two of these, `float_sum_dim` does `float_ones`, then `float_sum_dim(grad, dim)` over a dimension that is already size 1 (a reduction that can only copy), then `float_mul`, and `float_mean_dim` does all of them. The result is a broadcast of a small gradient. Every `loss.mean()` pays this once on the full activation shape, and a decomposed layer norm pays it twice per layer (two `mean_dim`) on `[B, T, D]`.
2. **Memory-bound ops save the input and recompute the output.** Under the default `NoCheckpointing`, `exp` stores its input and calls `float_exp(input)` again in backward; `tanh` recomputes `tanh(input)`; `sqrt` recomputes `powf_scalar(input, -0.5)` (a `pow` per element) then `div_scalar` then `mul`; `float_erf` recomputes `exp(-x^2)`; `recip` computes `powi(x, -2)` then `neg` then `mul`. For `exp` and `tanh` the output is what the backward needs, and it is already alive (it is the input of the next op, or of the saved state). Recomputing a transcendental over `[B, H, T, T]` per layer is the most expensive instance of this, because the Flex `exp` is a scalar libm call unless FLEX-U5 lands.
3. **Unfused multi-pass backward closures.** Each of these allocates a full-size temporary per step: `div` (`recip(rhs)`, `mul(grad, ..)`; rhs: `neg(lhs)`, `powi_scalar(rhs, 2)`, `div`, `mul(grad, ..)`, then a `broadcast_shape` reduce), `log` (`recip` then `mul`; one `div(grad, x)` is enough), `log1p`, `powf_scalar` (`powf_scalar(x, p-1)`, `mul_scalar`, `mul`), `powf` (rhs: `powf`, `log`, `mul`, `mul`), `tanh` (`powi_scalar`, `neg`, `add_scalar`, `mul`), `erf`, `abs` (`sign` then `mul`). Each pass is read-bound at about the memory bandwidth of the core(s) running it.
4. **`slice` backward builds a parent-sized zero tensor and `slice_assign`s into it**, and every parent then accumulates it with `float_add` (see `Gradients::register`). A fused qkv projection split into three `slice`s produces three full-size gradients per layer, summed with two full-size adds. The `RetroSlice` and the saved `Vec<Slice>` allocate twice per call.
5. **`gather` and `select` backward** do `float_zeros(parent_shape)` plus `scatter(.., Add)` or `select_assign(.., Add)` (serial in Flex, see FLEX-G1). For cross-entropy over `[B*T, V]` log-probabilities this materializes a `V`-wide gradient even though only one entry per row is non-zero before it enters `log_softmax` backward.
6. **`matmul` backward is correct and tidy** (`transpose` is a view, `matmul` then `broadcast_shape`), with one exception: for `lhs [B, M, K] x rhs [1, K, N]` (a batched matmul against a broadcast weight) the rhs gradient is a `[B, K, N]` batched result that is then summed over `B` by `broadcast_shape`. `linear` avoids this through `linear_weight_backward` (flatten leading dims and do one GEMM), but a direct `x.matmul(w.unsqueeze())` still pays `B` times the gradient memory and then a reduction.
7. **`float_max_dim` is tracked and uses `max_dim_with_indices`** (an extra index tensor of the device `int_dtype`) with a backward of `zeros(shape)` plus `scatter(Add)`. The default `softmax` detaches the maximum first, but the attention fallback does not (see AUTODIFF-A1), so every softmax over `[B, H, T, T]` pays this backward for a gradient that is mathematically zero.
8. `cat` backward registers one `float_slice` view per input (cheap with Flex's zero-copy slice).
9. `reshape`, `swap_dims`, `permute`, `expand`: backwards are views or a reduce; reshape on a non-contiguous gradient forces a copy in Flex (see FLEX-T1 and FLEX-L1), not an autodiff cost.

**Changes**
- **AUTODIFF-RED1 (P0, S): reduction backward as one scalar op plus an expand.** `mean`: `float_expand(float_mul_scalar(grad, 1/N), shape)` after `unsqueeze_like`; `sum`: `float_expand(grad_unsqueezed, shape)`; `sum_dim` and `mean_dim`: `float_expand(grad_keepdim (times 1/shape[dim] for mean), shape)`. This uses no host synchronization, removes the `ones` allocation and two to three passes, and Flex's `expand` is a stride-0 view. Verify that the downstream consumers handle a stride-0 operand without a slow strided path (FLEX-Z1, FLEX-B1); if one does not, let the consumer materialize once.
- **AUTODIFF-E1 (P0, S): save outputs for ops whose backward uses the output.** Applies to `exp`, `tanh`, `sqrt` (`dx = grad / (2*out)`), `recip` (`dx = -grad * out^2`). `OpsPrep::compute_bound()` and `memory_bound()` only declare the op's property (heavy or light to recompute), and today these ops declare memory bound and save the input. Expose the strategy's decision to the op (a new `OpsPrep` accessor) so each op can keep the output in its state when the strategy is `NoCheckpointing`, and keep today's save-input-and-recompute behaviour under `BalancedCheckpointing` (the point of that strategy is to trade compute for memory). The output is an `Arc` clone for Flex, so no extra memory. Test with the existing checkpointing tests plus a gradient check for each op.
- **AUTODIFF-EW1 (P1, M): fused elementwise backward hooks.** Add backend methods with default decompositions (so other backends keep today's behaviour) and Flex overrides built on a SIMD three-input map (FLEX-Z2): `float_div_backward_rhs(lhs, rhs, grad)`, `float_sqrt_backward(out, grad)`, `float_log_backward(x, grad)`, `float_powf_scalar_backward(x, p, grad)`, `float_tanh_backward(out, grad)`. Then each of those ops goes from 3 to 6 passes to one. Precedent: `sigmoid_backward`, `relu_backward`, `gelu_backward` already exist on `ActivationOps`. Keep them required per the contribution rules if there is no sensible default; with a decomposing default they do not need `unimplemented!()`.
- **Slice backward (uses AUTODIFF-S1, defined in the `grads.rs` entry):** with `Gradients::register_with` (above), the backward becomes `slice_assign(existing_or_zeros, slices, grad_chunk)` (using an add variant, FLEX-SL2). One full-size zero fill and zero full-size adds per extra slice, instead of one zero fill plus one full-size add per slice. Construct the `Vec<Slice>` once and share it between state and retro forward (or drop the retro forward under `NoCheckpointing`).
- **AUTODIFF-GA1 (P1, M): gather/select backward without a dense scatter target** when the parent is the output of `log_softmax` (see AUTODIFF-L1 and NN-L1): the fused cross-entropy backward writes `softmax(x) - onehot` directly.
- **AUTODIFF-MM1 (P2, S): batched matmul against a broadcast weight.** In the `Matmul` backward, when `BinaryOpsBroadcast::Broadcasted` shows the rhs has batch size 1, compute the rhs gradient as a single flattened GEMM (`lhs.reshape([B*M, K])^T @ grad.reshape([B*M, N])`) like `linear_weight_backward`, instead of the batched product plus `sum_dim`. This also applies to the lhs case.
- **Detach the max in the attention softmax:** see AUTODIFF-MX1 in the `ops/module.rs` entry (and AUTODIFF-A1).

---

#### `crates/burn-autodiff/src/ops/activation.rs`

**Depth:** read in full.
**Role:** overrides `gelu`, `relu`, `sigmoid`, `log_sigmoid` with native backward hooks (`gelu_backward`, `relu_backward`, `sigmoid_backward`).

**Findings**
1. There is no override for `softmax`, `log_softmax`, `silu` (`silu` lives in `burn-tensor` as `sigmoid(x) * x`), `mish`, `softplus`, `leaky_relu`, `hard_sigmoid`, `elu`, `prelu`. They run through default decompositions of tracked ops. `softmax` costs five tracked ops (`max_dim` detached, `sub`, `exp`, `sum_dim`, `div`), `log_softmax` six, and each op saves its operands.
2. Training therefore never calls the Flex row-fused softmax or `layer_norm` (FLEX-A2, FLEX-A4); the 2.2x softmax and 3.4x `layer_norm` gains measured on the forward-only benchmark are not reachable from a training step.

**Changes**
- **AUTODIFF-L1 (P0, M): native `softmax`, `log_softmax`, `layer_norm` (and `rms_norm`) under autodiff.** Add overrides in `Autodiff` for `ActivationOps::softmax`/`log_softmax` and `ModuleOps::layer_norm` with stateful backwards:
  - `softmax`: save the output only; backward `B::softmax_backward(output, grad, dim)`.
  - `log_softmax`: save the output; backward `B::log_softmax_backward(output, grad, dim)`.
  - `layer_norm`: forward `B::layer_norm_with_stats(x, gamma, beta, eps)` returns `(y, mean, rstd)`; save `x` (checkpoint), `gamma`, `mean`, `rstd`; backward `B::layer_norm_backward(x, gamma, mean, rstd, grad)` returns `(dx, dgamma, dbeta)` with `None` handled for untracked parents.
  Memory per layer norm falls from about five saved `[B, T, D]` tensors to one plus two small vectors, and passes from about 12 forward plus 25 backward to 2 plus 2. Default decompositions in `burn-backend` keep the other backends correct. Needs FLEX-A2/A4, backend trait additions, and gradient tests against the decomposed path (tolerance per dtype). Implementation order: layer_norm first (largest), then softmax and log_softmax, then silu with a `silu_backward` hook.
- **AUTODIFF-L2 (P1, S): `silu` and `softplus`/`mish` backward hooks.** `silu` is the activation of Llama-style MLPs; its decomposed backward is `sigmoid` plus three more passes. Add `silu_backward(x, grad)` (default decomposition) and an Flex fused pass.

---

#### `crates/burn-autodiff/src/ops/module.rs` (2574 lines)

**Depth:** read closely: `batch_norm_train`, `embedding`, `linear` (with and without bias), `conv2d` (with and without bias), `attention` and its fallbacks. `conv1d/3d`, `conv_transpose*`, `deform_conv2d`, `avg_pool*`, `max_pool*` and `interpolate` were checked by structure (same state and backward pattern as `conv2d`, native `*_x_backward`/`*_weight_backward` calls into the backend) and listed by function name, not line by line.
**Role:** module-level ops with native backwards that call into backend `*_backward` hooks.

**Findings**
1. `linear` is well done: only the operand needed for each tracked parent is checkpointed (`x` only when the weight is tracked, `weight` only when x is tracked), the forward calls `B::linear` once (including `MergeBatches` reshape), and the backward calls three backend hooks that already flatten leading dims, so there is no `[B, K, N]` intermediate. The bias gradient is a strided column sum (`float_sum_dim(.., 0)`), single threaded in Flex (FLEX-R1).
2. `conv2d` checkpoints `x`, `weight` and `bias` unconditionally, even when `x` is untracked or when only one of them needs the other. `conv2d_bias_backward(x, bias, grad)` in `burn-backend` reads only `x`'s batch size and ignores `bias`; it does `swap_dims(output_grad, 0, 1)` then `reshape` to `[C_out, B*H*W]`, and that reshape of a non-contiguous view copies the whole output gradient before `sum_dim(.., 1)` (see FLEX-MO1). The retention cost is memory only.
3. `conv2d` backward calls `conv2d_x_backward`, `conv2d_weight_backward`, `conv2d_bias_backward` sequentially with cloned `grad`; each is a separate Flex op (FLEX-MO1 for the weight-gradient shape problem, FLEX-CT1 for the x gradient).
4. `batch_norm_train` is native (state: x and gamma node ids, mean, variance, epsilon) and calls `B::batch_norm_train_backward`; the quality of that kernel is a Flex question (FLEX-MO4).
5. `embedding` saves the weight (a parameter, already live) and indices; the backward is `B::embedding_backward(weights, grad, indices)` which builds a dense `[n_embeddings, d_model]` gradient (FLEX-G1, FLEX-G2).
6. **The `attention` override uses the native fused backward only when the backend reports `has_attention_backward()` and there is no mask, no additive bias and no cache.** Flex does not report it, and padding or causal masks are normal in language-model training, so training always takes `attention_fallback`, which is a chain of tracked ops: scaled `matmul`, mask, a softmax built inside the fallback (`Softmax::new`: `max_dim`, `clamp_min`, `sub`, `exp`, `sum_dim`, `clamp_min`, `div`), and a second `matmul`. Several `[B, H, T, T]` tensors are saved. The fallback's `Softmax::new` does not detach the maximum, so autodiff records `max_dim` (with indices) and later runs its zero-fill plus scatter backward and the `sub` rhs reduction, all on `[B, H, T, T]` (or `[B, H, T, 1]` reduce), for a gradient that cancels.

**Changes**
- **AUTODIFF-A1 (P0, L): native attention backward with mask and bias.** After FLEX-AT1/AT1b, have `Autodiff::attention` accept a boolean mask (no gradient) and an additive bias (gradient `dBias = dS`, reduced over broadcast dims with `sum_to_shape`) in the native path, and report `has_attention_backward` for Flex. State stays small: q, k, v (checkpointed), output and logsumexp. This removes the `[B, H, T, T]` saves entirely.
- **AUTODIFF-MX1 (P1, S): detach the max in `attention.rs::Softmax::new`** (`B::float_detach` on `max_per_dim`, as the default `softmax` does). Minimal change that is worth doing immediately, because the fallback path is the training path today and it makes the fallback backward cheaper without changing the maths.
- **AUTODIFF-CV1 (P1, S): bias backward without the copy.** Add a backend `conv_bias_backward` fast path that reduces over `(batch, spatial)` directly from the NCHW gradient (per-channel contiguous sums, parallel over channels and batch, see FLEX-MO1), and checkpoint only what each parent needs in `conv*` (mirror `linear`); `x` and `bias` need not be passed when only shapes are used.
- **AUTODIFF-N1 (P1, M): sparse embedding gradients.** Let `embedding_backward` return a gradient container that can hold `(indices, rows)` and teach `Gradients::register` to add dense and sparse forms; see FLEX-MO5, FLEX-G2 and the burn-optim notes for the consumer side. Keep the dense path as the default.

---

#### `crates/burn-autodiff/src/ops/int_tensor.rs`, `bool_tensor.rs`, `collective.rs`, `distributed.rs`, `qtensor.rs`, `sort.rs`, `maxmin.rs`, `transfer.rs`, `transaction.rs`, `mod.rs`

**Depth:** `maxmin.rs`, `mod.rs` read in full. `int_tensor.rs`, `bool_tensor.rs`, `qtensor.rs`, `sort.rs`, `transfer.rs`, `transaction.rs`, `collective.rs`, `distributed.rs`: function names counted and one or two bodies sampled; they forward to the inner backend without recording backward steps (int and bool tensors carry no gradient). `collective.rs` (all-reduce and gradient sync) was not reviewed for CPU single-process training.
**Role:** non-differentiable forwarding and distributed collective plumbing.

**Findings**
1. No per-op autodiff overhead for int and bool tensors (they pass through). Nothing training-hot was found in the sampled parts.

**Changes**
- None proposed. Distributed gradient synchronization on CPU (multi-socket data parallel) is out of scope for this review and should get its own pass if multi-process CPU training is a goal.

### 3.4 `burn-nn` (neural network layers and losses)

#### `crates/burn-nn/src/modules/attention/mha.rs` and `cross_attention.rs`

**Depth:** `mha.rs` non-test code read from `MhaInput` through the cache types (`forward`, `forward_cache_inner`, `attend`, `attn_scores`, `attn_weights`, `attention_linear`, `MhaLinearCache`). `cross_attention.rs` read for the score, softmax, dropout and `matmul` section (the code that computes the scores, softmax, dropout and the `matmul` with the values) and its config; the cache plumbing was skimmed.
**Role:** the attention layers that every transformer model in `burn-nn` is built on.

**Findings**
1. **Neither layer uses the backend `attention` operation.** Both compute `q.matmul(k^T)`, scale, `mask_fill`, `softmax`, `dropout`, `weights.matmul(v)` with ordinary tensor ops. `burn::tensor::module::attention` (and with it `attention_with_logsumexp`, `has_attention_backward`, and the Flex blocked kernel proposed in FLEX-AT1) is not called from any `burn-nn` module outside tests. A fused backend kernel therefore has no effect on transformer training until this layer is changed.
2. `MhaOutput` always returns `weights` (`[B, H, T, T]`), so the full probability matrix is always materialized and kept alive for the caller, and `attend` clones it (`weights.clone().matmul(value)`).
3. Per layer, `[B, H, T, T]` sized passes in forward: `div_scalar` (scale), `mask_fill` (mask), `mask_fill` of fully masked rows (plus an `all_dim(3)` reduction), `softmax` (5 tracked ops, see AUTODIFF-L1), a final `mask_fill(mask, 0.0)`, and `dropout` (random tensor, `mul`, `mul_scalar`). Under autodiff every one of these keeps its operands for backward, so a layer saves roughly 8 to 10 tensors of size `B*H*T*T`; the backward does about the same number of passes again.
4. For self-attention `MhaInput::self_attn` clones the input three times and `attention_linear` runs three separate `[B, T, D] x [D, D]` linears, then three `reshape` plus `swap_dims`. Three smaller GEMMs read `x` three times and the backward does three weight-gradient GEMMs and three input-gradient GEMMs.
5. `attn_scores` scales the `[B, H, T, T]` score matrix by `1/sqrt(d_k)`; scaling `q` (`[B, H, T, d_k]`) instead is `T/d_k` times less data (for `T = 2048`, `d_k = 64`, 32 times less) with the same result up to rounding.
6. `forward_cache_context` computes `dropout_active` by reading the device flag, not by a sync; the cache paths are inference-only and not training hot.

**Changes**
- **NN-M1 (P0, M): route `MultiHeadAttention` and `CrossAttention` through `module::attention`** when (a) no quiet-softmax, (b) attention dropout is inactive (`prob == 0.0`, not training, or non-autodiff) and (c) the caller does not need the weights. Add `MultiHeadAttention::forward_context(input) -> Tensor<3>` (and the same for cross-attention) as the weights-free entry; keep `forward` returning `weights` through the current manual path so the public output type does not change. Combine `mask_pad` and `mask_attn` into one `[B, 1, T_q, T_k]` bool mask exactly as `attn_weights` does today; the backend fallback already zeroes fully masked rows, matching the current behaviour. This is the change that turns FLEX-AT1/AT1b and AUTODIFF-A1 into a training speedup.
- **NN-M3 (P1, L): attention-probability dropout inside the fused kernel.** `AttentionModuleOptions` has no dropout field, so a model with attention dropout (the transformer default) cannot use the fused path. Add `dropout: Option<(f32, u64 seed)>` with a counter-based mask regenerated in backward (FLEX-F1 supplies the RNG), so no `[B, H, T, T]` mask is stored.
- **NN-M2 (P1, S): scale `q` instead of the scores** in the manual path (`query.mul_scalar(1/sqrt(d_k))` before the matmul), and apply the mask as one `mask_fill` with `-inf` followed by the existing fully-masked-row handling only when a padding mask is present.
- **NN-M4 (P1, M): one fused QKV GEMM for self-attention.** When query, key and value come from the same tensor (`self_attn`), `cat` the three weights along the output dimension at forward time, run one `linear`, and `slice` the result into three; the gradient then needs one weight-gradient GEMM. The `cat` copies `3*D*D` floats per step, which is small against the GEMM when `B*T >= 64`. Needs the `slice` backward fix (AUTODIFF-S1) first, otherwise the three slices cost three parent-sized zero-filled gradients. An alternative with no per-step copy is a config option storing a single `[D, 3D]` parameter; this changes the record format and needs a migration note in the changelog.

---

#### `crates/burn-nn/src/modules/transformer/encoder.rs`, `decoder.rs`, `pwff.rs`

**Depth:** `encoder.rs` layer `forward` read (the layer `forward`) plus the config; `pwff.rs` `forward` read; `decoder.rs` skimmed (same structure with a second attention block).
**Role:** the block structure (pre-norm or post-norm, residual, dropout).

**Findings**
1. The block does `x + dropout(sublayer(x))` and two `LayerNorm`s per layer; every `LayerNorm` is the 11-op decomposition (see AUTODIFF-L1) and every `dropout` the three-op version (NN-D1). Per layer that is about 22 tracked ops for the norms and 6 for the two dropouts, in addition to attention and the MLP.
2. `x.clone()` and `Role::...run(...)` wrappers are cheap (Arc clones and a thread-local check).
3. `PositionWiseFeedForward::forward` is `linear -> activation -> dropout -> linear`; with `Gelu` this uses the native `gelu_backward`. Bias add and activation are separate passes over `[B, T, d_ff]` (4 times `D` wide), the largest activation in the block.

**Changes**
- **NN-ENC1 (P2, S): `dropout_add` composition.** Once the fused dropout (NN-D1) exists, provide a `dropout_residual(x, residual, p)` helper used by the encoder and decoder, so the mask multiply and the residual add are one pass.
- **NN-PW1 (P1, M): GEMM epilogue.** `linear` followed by `gelu` / `relu` is a bandwidth-bound second pass over the widest activation. Add an optional activation to the Flex matmul epilogue (FLEX-M1 to FLEX-M7) behind a backend hook (`linear_activation`), with a default decomposition. Only worth doing after NN-M1 and AUTODIFF-L1.

---

#### `crates/burn-nn/src/modules/norm/layer.rs`, `rms.rs`, `batch.rs`, `group.rs`, `instance.rs`, `normalization_wrapper.rs`

**Depth:** `layer.rs` `forward` and `accumulation_dtype` read; `rms.rs` read in full (non-test); `batch.rs` `forward`, `forward_train`, `forward_inference` read; `group.rs` `forward` head and the start of `group_norm` read; `instance.rs`, `local_response.rs`, `normalization_wrapper.rs` skimmed.
**Role:** normalization layers.

**Findings**
1. `LayerNorm::forward` calls the backend `layer_norm` op (so it can use a fused kernel), but under autodiff the default decomposition runs, which is 11 ops: `mean_dim`, `sub`, `mul`, `mean_dim`, `add_scalar`, `sqrt`, `div`, `reshape` of gamma, `mul`, `reshape` of beta, `add` (see AUTODIFF-L1). The F16 widening path (`accumulation_dtype`) only applies to F16.
2. `RmsNorm::forward` has no backend op at all: `cast(F32)` (a no-op when the input is already f32; verified in `Cast for FloatDType`), `square`, `mean_dim`, `+ epsilon`, `sqrt`, `cast`, `div`, `mul` by `gamma.unsqueeze()`, about 8 tracked ops with five saved tensors per call.
3. `BatchNorm::forward_train` uses the native `batch_norm_train` (good) and then updates the running statistics with about 8 tiny ops on `[C]` vectors, including `Param::value_sync()` (a mutex lock and a per-thread map check, in `burn-core` `running.rs`) and `to_device`. Negligible against the activation work but visible for networks with many BN layers and small batches.
4. `GroupNorm` and `InstanceNorm` go through tensor-op decompositions (reshape, mean, var and so on); not read beyond the entry point.

**Changes**
- **NN-N1 (P0, M): add a backend `rms_norm` op** (`rms_norm(x, gamma, eps) -> (y, rstd)` with `rms_norm_backward`), with a default decomposition, a Flex row kernel (FLEX-A2 minus the mean), an autodiff override like AUTODIFF-L1, and switch `RmsNorm::forward` to it. Without it every Llama-style layer pays about 16 tracked ops across its two norms.
- **NN-N2 (P2, S): batch-norm running statistics in one op.** Keep running statistics as plain (non-autodiff) tensors updated by one backend `lerp`-style call, or compute them inside `batch_norm_train` and return the updated values.
- **NN-N3 (P2, M): native `group_norm` / `instance_norm` ops** after the layer-norm work, reusing the same row kernels with a reshape.

---

#### `crates/burn-nn/src/modules/dropout.rs`

**Depth:** read in full.
**Role:** `Dropout::forward` is `input * Bernoulli(prob_keep) * (1 / prob_keep)`.

**Findings**
1. Three full passes plus the random tensor: `random_like` (f32 tensor, serial `StdRng` in Flex, see FLEX-F1), `mul`, `mul_scalar`. Under autodiff the f32 random tensor is saved for the first `mul` backward (4 bytes per element), the second multiply saves nothing but runs another full-size pass in backward, and the forward result of the first multiply is a temporary.
2. The early return `!training || !device.is_autodiff() || prob == 0.0` is correct and cheap.
3. For attention dropout (`[B, H, T, T]`) this is the largest single dropout in a transformer.

**Changes**
- **NN-D1 (P0, M): use a fused backend dropout.** `dropout(x, prob, seed) -> (y, mask)` with a bit-packed or `u8` mask and a `dropout_backward(grad, mask, scale)` (FLEX-F2), an autodiff override saving only the mask, and a `Dropout::forward` that calls it. Keep the current formula as the default decomposition so other backends are unchanged, and keep seeding semantics (`device.seed`) the same, documenting that the random stream differs.

---

#### `crates/burn-nn/src/modules/embedding.rs`, `linear.rs`

**Depth:** both read in full (non-test).
**Role:** token embedding and dense layer.

**Findings**
1. `Linear::forward` is `linear(input, weight, bias)`: one backend op and one autodiff node with a native backward (see AUTODIFF section). This is the cleanest path in the stack; its speed is the Flex GEMM (FLEX-M1 to FLEX-M7).
2. `LinearLayout::Col` calls `device.sync()` twice around a transpose in its init/save/load mappers; this affects only initialization and I/O.
3. `Embedding::forward` is `embedding(weight, indices)`; its backward is dense (FLEX-G1/G2, AUTODIFF-N1). With a 32K to 128K vocabulary the weight gradient is `V*D` floats per step, and AdamW then updates every row (see the burn-optim notes).
4. `#[compute(bounds = ..)]` expands to a thread-local `observing()` check and runs the bounds function only when instrumentation is on. `Embedding::bounds` reads the indices to the host (`into_data`, sort, dedup), so instrumented runs add a synchronization per embedding call; do not benchmark throughput with instrumentation enabled.

**Changes**
- **NN-E1 (P1, M): sparse embedding gradient** (consumer side of AUTODIFF-N1): when `V*D` is large and tokens per batch are far fewer than `V`, `Embedding` should opt in to a sparse update path through the optimizer.
- **NN-E2 (P3, S): document the instrumentation cost** or make `Embedding::bounds` skip the dedup when `n_embedding` is small.

---

#### `crates/burn-nn/src/loss/cross_entropy.rs`, `mse.rs`, `binary_cross_entropy.rs` (and other loss files)

**Depth:** `cross_entropy.rs` non-test code read in full (`forward`, `forward_default`, `forward_smoothed`, `reduce_mean`, `compute_smoothed_targets`); `mse.rs` and `binary_cross_entropy.rs` forward heads read; `huber`, `smooth_l1`, `kldiv`, `poisson`, `lp_loss`, `cosine_embedding`, `hinge_embedding`, `margin_ranking`, `multi_margin`, `soft_margin`, `triplet_margin`, `gaussian_nll` listed only; `ctc.rs` and `rnnt.rs` not reviewed (sequence-DP losses, separate topic).
**Role:** training objectives.

**Findings**
1. **Cross entropy over logits** is `log_softmax(logits, 1)` (6 tracked ops, see AUTODIFF-L1) then `gather(1, targets)` then `mean` or masked sum. The `[B*T, V]` log-probability tensor is materialized, saved for backward, and the backward creates another `[B*T, V]` zero tensor for the `gather` gradient (AUTODIFF section, item 5) before `log_softmax` backward. With `V = 32K..128K` this is the largest activation in language-model training; the unfused chain does roughly 12 passes over it in forward and backward.
2. The label-smoothing path builds a dense `[B, V]` target matrix (`zeros`, `scatter`, `mul_scalar`, `add_scalar`), multiplies it into the log-probabilities, optionally multiplies by a `repeat_dim`-expanded weight matrix (`[B, V]` materialized), and reduces with `sum_dim`. That is 6 or more extra `[B, V]` passes that a fused kernel does with one extra pass over the logits.
3. Padding is handled with a `bool_or` mask over targets and `mask_fill` on the per-sample loss; these are `[B]` sized and cheap. `reduce_mean` has no host synchronization (the "all padded gives NaN" test relies on a 0/0 division, not a check).
4. `MseLoss` is `(a - b)^2` then `mean` (2 passes plus the mean backward of AUTODIFF-RED1); `BinaryCrossEntropyLoss` with logits is about 7 elementwise ops (`log_sigmoid`, multiplications and subtractions), all memory-bound.

**Changes**
- **NN-L1 (P0, M): fused cross-entropy op.** Add a backend `cross_entropy_with_logits(logits, targets, weights?, ignore_index?, label_smoothing) -> per-row loss` with `cross_entropy_backward`; forward is one parallel pass per row (max, logsumexp, target logit, optional sum of logits for smoothing) saving only `logsumexp` (`[B]`), backward is one pass writing `(softmax(x) - target_distribution) * grad_row`. Default decomposition keeps other backends working; autodiff override saves only the logits and `lse`. Switch `CrossEntropyLoss::forward_default` and `forward_smoothed` to it when `self.logits` is true; keep the probability-input path as is.
- **NN-L2 (P2, S): MSE and BCE in fewer passes.** `MseLoss::forward` can use a single `sub` plus `powi_scalar(2)` (already so) and rely on AUTODIFF-RED1 for the mean backward; BCE-with-logits benefits from a fused `softplus`-style op, only if profiles show it.

---

#### `crates/burn-nn/src/modules/rope_encoding.rs` and `pos_encoding.rs`

**Depth:** `rope_encoding.rs` `apply` and `forward` read; the frequency construction and shift logic skimmed; `pos_encoding.rs` skimmed (a table added to the input).
**Role:** rotary and sinusoidal position encodings.

**Findings**
1. `RotaryEncoding::apply` rotates by reshaping `x` to `[batch*heads, seq, d/2, 2]`, doing a `matmul` with a constant `[1, 2, 4]` sign tensor, reshaping to `[.., d, 2]`, multiplying by the `[seq, d, 2]` frequency tensor (broadcast) and summing the last dimension. That is a GEMM with `K = 2` and `N = 4` (a pathological shape for any GEMM kernel: all the time is in packing and memory traffic), an intermediate four times the size of each input pair, an elementwise multiply on a doubled tensor, and a reduction, then three tracked ops under autodiff with a `matmul` backward. It runs on both q and k in every layer.

**Changes**
- **NN-ROPE1 (P1, M): replace with real arithmetic.** Compute `out_even = x_even * cos - x_odd * sin`, `out_odd = x_even * sin + x_odd * cos` with strided slices (no matmul), or better a backend op `rotary_embedding(x, cos, sin, layout)` with a Flex SIMD kernel over `[.., seq, d]` and a backward that is the same op with `-sin`. Expected effect: from 5 passes plus an inefficient GEMM to one pass. Keep the current implementation as the test oracle.

---

#### `crates/burn-nn/src/activation/*.rs` (including `swiglu.rs`, `silu.rs`, `gelu.rs`)

**Depth:** `swiglu.rs` `forward` read; the other activation modules were checked by file size and structure (one-line wrappers over `burn::tensor::activation::*`) and not read line by line.
**Role:** activation modules.

**Findings**
1. `Gelu`, `Relu`, `Sigmoid` map to the native-backward ops in autodiff. `Silu` is `x * sigmoid(x)` in `burn-tensor` (two tracked ops, `sigmoid` native), and `SwiGlu::forward` runs two separate linears on the same input (`linear_inner`, `linear_outer`), `silu` on one, and a `mul`.
2. `mish`, `softplus`, `elu`, `celu`, `selu`, `hard_*`, `leaky_relu`, `prelu`, `rrelu` are tensor-op compositions under autodiff (see AUTODIFF-L2).

**Changes**
- **NN-ACT1 (P1, S): fuse the SwiGLU up and gate projections** into one `[D, 2*d_ff]` GEMM (same idea as NN-M4), then `silu(gate) * up` with a `silu_mul` backend hook (default decomposition; Flex fused kernel; backward fused).
- **NN-ACT2 (P2, S): `silu_backward`** (AUTODIFF-L2) so `Silu` and `SwiGlu` have a native one-pass backward.

---

#### `crates/burn-nn/src/modules/rnn/*` (`lstm`, `gru`, `basic`)

**Depth:** `lstm_module.rs` `forward` and the start of `forward_iter` read (the main loop); `gru.rs`, `basic.rs`, `bilstm_module.rs`, `lstm_state.rs`, `gate_controller.rs` skimmed.
**Role:** recurrent layers.

**Findings**
1. The loop runs once per time step and, for each of the 4 gates, a `gate_product` of two linears (`input_t` and `hidden_state`), an activation, and elementwise combination. That is 8 small GEMMs and about 20 elementwise ops per time step, each one a tracked autodiff op, so recording and backward overhead (AUTODIFF-R1) dominates small batches. The input projection does not depend on the hidden state, so it can be computed once for the whole sequence.

**Changes**
- **NN-RNN1 (P2, L): hoist and fuse.** Compute `X @ W_ih` for all time steps in one `[B*T, d_in] x [d_in, 4*d_h]` GEMM, keep one `[d_h, 4*d_h]` recurrent GEMM per step, and write per-step outputs with a single `stack` rather than per-step `slice_assign` into `Tensor::empty`. A custom `lstm_cell` backend op (gates, activations, cell update in one pass with a fused backward) is the second stage. Not a priority unless recurrent models are in scope.

---

#### `crates/burn-nn/src/modules/conv/*.rs`, `pool/*.rs`, `interpolate/*.rs`

**Depth:** `conv2d.rs` `forward` read; the other conv, conv-transpose, pool and interpolate modules checked by structure (each is a thin wrapper over the `burn::tensor::module` function with options).
**Role:** vision layers.

**Findings**
1. `Conv2d::forward` calls `conv2d(input, weight, bias, options)` and nothing else; all cost is in the backend (FLEX-CV1 to FLEX-CV9, FLEX-CT1 to FLEX-CT4, FLEX-MO1 to FLEX-MO5). Same for pooling.

**Changes**
- None at this layer; see the `burn-flex` conv, pool and `conv_transpose` items and AUTODIFF-CV1.

---

#### Other files in `burn-nn`

`initializer.rs` (initialization only), `padding.rs` (config types), `recording.rs`, `lib.rs`, `modules/bounds.rs` (cost model for instrumentation), `modules/role.rs`, `modules/noise.rs`, `modules/fold.rs`, `modules/unfold.rs`, `modules/pixel_shuffle.rs`, `modules/cosine_similarity.rs`, `modules/pairwise_distance.rs`, `modules/identity.rs`, `modules/cache/*`: **not reviewed in detail** (not on a typical CPU training critical path, or configuration and bookkeeping only).

### 3.5 `burn-optim` (optimizers, clipping, learning-rate schedules)

#### `crates/burn-optim/src/optim/adamw.rs` (and `adam.rs`)

**Depth:** read closely (`AdamW::step`, `AdaptiveMomentumW::transform`, `AdamWConfig::build`/`init`). `adam.rs` was checked only by symbol (it has the same `AdaptiveMomentum::transform` entry point as AdamW's `AdaptiveMomentumW::transform`) and was not re-read line by line, so the pass counts above are AdamW's.
**Role:** per-parameter optimizer step. `ModuleOptimizer` calls `Optimizer::step` once per parameter tensor per training step through `DynOptimizer::step_dyn`.

**Findings:**
1. `AdaptiveMomentumW::transform` plus the weight-decay tail of `AdamW::step` is built from about 15 separate tensor operations per parameter per step, each a full pass over the parameter size with the eager Flex backend (no fusion on CPU): `moment_1.mul_scalar`, `grad.clone().mul_scalar`, `add`, `grad.square`, `mul_scalar`, `moment_2.mul_scalar`, `add`, `moment_1.clone().div_scalar`, `moment_2.clone().div_scalar`, `sqrt`, `add_scalar`, `div`, `tensor.clone().mul_scalar(1 - decay)`, `raw_delta.mul_scalar(lr)`, `sub`. With amsgrad there is one more `max_pair` plus a clone.
2. At least four of those passes allocate a new buffer because the operand is shared (`grad.clone()`, the two `moment.clone()` bias corrections, and `tensor.clone()` for decay). A shared `Arc` buffer in Flex disables the in-place path (see FLEX-B1, FLEX-B2 for the reuse rules).
3. In the non-cautious decay branch the `tensor.clone()` is unnecessary: `tensor` is owned by `step` and is not used again, so `tensor.mul_scalar(1.0 - decay_rate)` could reuse its buffer if no other handle exists. The clone is what forces the allocation. The `decay_rate == 0.0` branch (`tensor.clone()`) has the same issue.
4. Scalar ops (`mul_scalar`, `add_scalar`, `div_scalar`) go through a scalar closure in Flex with no SIMD and no rayon (FLEX-B2), so the optimizer is effectively a single-threaded scalar pass chain on CPU. On a model with N parameters, the memory traffic is roughly 15 passes of 2 to 3 reads/writes of 4N bytes each. A fused kernel reads `p`, `g`, `m`, `v` and writes `p`, `m`, `v`: 7 streams total. That is an estimate from the code, not a measurement.
5. Bias-correction factors `1 - beta^t` are computed per parameter per step with `powi`, which is cheap but repeated for every parameter. They depend only on `time`, which is per-parameter state, so this is correct but could be shared if all parameters step together.

**Changes:**
- **OPT-ADAM1 (P0, L): fused Adam/AdamW/SGD-momentum step as a backend hook.** Add a backend-level operation (for example `float_adamw_step(param, grad, m, v, hyper) -> (param, m, v)`) with a required default decomposition built from the current ops, so other backends keep working. In Flex, implement it as one parallel SIMD kernel over contiguous buffers (in place when the three buffers are unique, using `macerator` lanes and rayon chunks of fixed size), with `sqrt`, reciprocal and fused multiply-add. This reduces about 15 passes to one and removes the allocations. Handle f16/bf16 params by computing in f32 lanes and storing narrow (see FLEX-B3), keeping moment state in f32. Add shared backend tests that compare against the decomposition on random inputs, including amsgrad, cautious decay and zero-sized tensors.
- **OPT-ADAM2 (P1, S): no-clone fast path inside the existing decomposition** (do this first, it is independent of OPT-ADAM1). Remove the `tensor.clone()` in the plain-decay branch and the `decay_rate == 0.0` branch, and reorder so each intermediate is the last use of its buffer: compute `moment_2_corrected` by `div_scalar` on a clone only where the state still needs the original. This removes 2 to 3 allocations per parameter without any backend change.
- **OPT-ADAM3 (P2, S): compute the bias-correction scalars once per step** when all parameters share `time` (pass them through, or cache in the optimizer by `time`).

---

---

#### `crates/burn-optim/src/optim/sgd.rs`, `momentum.rs`, `decay.rs`

**Depth:** read closely (`Sgd::step`, `Momentum::transform`, `WeightDecay::transform`).
**Role:** SGD with optional momentum and L2 weight decay.

**Findings:**
1. `WeightDecay::transform` is `tensor.mul_scalar(penalty).add(grad)`: a pass plus an allocation (the `tensor` argument is a clone made by the caller in `Sgd::step`, `weight_decay.transform(grad, tensor.clone())`).
2. `Momentum::transform` does `grad.clone().mul_scalar(1 - dampening).add(velocity.mul_scalar(momentum))` (3 passes, one allocation due to `grad.clone()`), then for Nesterov another `mul_scalar` and `add`. Then `Sgd::step` does `grad.mul_scalar(lr)` and `tensor - delta`.
3. Total for SGD with momentum and weight decay: about 7 passes, 2 to 3 allocations, all through scalar closures (FLEX-B2).

**Changes:**
- **OPT-SGD1 (P1, M): include SGD with momentum in the fused hook of OPT-ADAM1** (`float_sgd_step`), same default-decomposition approach.
- **OPT-SGD2 (P2, S): avoid `grad.clone()` in `Momentum::transform`** by using the grad as the last operand (compute `grad.mul_scalar(1 - dampening)` first and keep the original only when Nesterov needs it).

---

---

#### `crates/burn-optim/src/optim/module/module_optimizer.rs`

**Depth:** read the training path closely (`ModuleOptimizer::step_common`, `step`, `step_multi`, `ModuleOptimizerMapper::map_float`, `matching_group`); record save/load (`to_record`, `load_record`) skimmed; the tests were not read.
**Role:** walks the module with a `ModuleMapper`, and for each float parameter removes its gradient, optionally clips it, looks up its group and learning rate, calls the dynamic optimizer, and stores the state.

**Findings:**
1. `map_float` builds the parameter path with `self.path.join(".")` for every parameter on every step, an allocation plus copy. The path is only used for group matching (`matching_group` on the first step) and `lr_from_param`, and it is cloned into `OptimizationContext { path: Some(path) }` each time. In a model with several hundred parameter tensors this is a few hundred small allocations per step. It is small next to the tensor math, but it is pure overhead on the hot loop and the data already exists after the first step (`existing_dyn_state` carries `group_index`).
2. `enter_module` pushes `name.to_string()` for every module entered each step (another allocation per module).
3. `lr_from_param` walks the group list (`filter_map` then `next_back`) for each parameter every step, calling `ParamGroup::matches` with the path string. Cheap with one group, linear in the number of groups otherwise.
4. State handling goes through `self.states.remove(&id)` and `insert` on a `hashbrown::HashMap` for each parameter every step, plus the `DynState` downcast and `dispatch_rank!`. This is a few hash operations per parameter, not a bottleneck.
5. `optim.to_device_dyn(s, &device)` is called every step when state exists. For same-device tensors it should be a no-op; check that `Tensor::to_device` returns early on equal devices (it was not traced to the bottom here).
6. Sequencing: the loop is sequential over parameters. Each parameter's step is independent, but the eager backend gives parallelism only inside one tensor op (and only where Flex parallelizes), so the many small parameters (biases, norm weights) run serially with per-op fixed overhead.

**Changes:**
- **OPT-STEP1 (P1, S): drop the per-step path string.** Build the path lazily: only when the parameter has no existing state (first step) or when a group or learning-rate rule actually needs a path (`ParamGroup` variants that match by path). Cache `lr` per `(group_index)` for the step, and carry the path in `OptimizationContext` by moving it back rather than re-joining.
- **OPT-STEP2 (P2, S): avoid `name.to_string()` in `enter_module`** by tracking a `Vec<&str>` or using a reusable `String` that is truncated on `exit_module`.
- **OPT-STEP3 (P1, M): parallel parameter updates for small tensors.** After OPT-ADAM1 exists, run the per-parameter step in a rayon `par_iter` over parameters when the tensor is below the intra-op parallel threshold (FLEX-C1), so many small parameters run concurrently instead of one at a time. This needs the visitor to first collect `(id, param, grad)` and then apply the step, which is a moderate refactor of `ModuleMapper` use. Keep deterministic results: each parameter update is independent, so the output is identical.

---

---

#### `crates/burn-optim/src/optim/module/global_norm.rs` and `crates/burn-optim/src/grad_clipping/norm.rs`

**Depth:** read closely (`NormCollector`, `GlobalNorm::prepare`, `from_device_norms`, `clip`; `L2Norm::compute`, `combine`, `clip_coefficient`, `scale_gradient`).
**Role:** global L2-norm gradient clipping (clip coefficient computed on device with no host read).

**Findings:**
1. No host synchronization: `clip_coefficient` keeps the scale as a device tensor and `scale_gradient` multiplies by it. This is good and should be preserved.
2. `L2Norm::compute` is the heavy part. For each gradient it does: `max_abs` (abs plus max reduce), `equal_elem`, `is_inf`, two `mask_fill` on a 1-element tensor (negligible), then `grad / divisor.unsqueeze()` (a full pass with allocation, since `grad.clone()` is also kept for `register`), `.square()` (a pass), `.sum()` (a pass). That is about 4 to 5 passes over every gradient, with one extra full-size allocation, just to compute a scalar. The overflow-safe scaling by `peak` costs roughly twice a plain sum of squares.
3. `scale_gradient` then multiplies each gradient again (`cast` is a no-op for the same dtype), one more pass. Together the global-norm step costs 5 to 6 passes over all gradients per training step, on top of the 15 per parameter in AdamW.
4. Per-device vectors use `iter_mut().find` over `norms`, trivial for one device.

**Changes:**
- **OPT-CLIP1 (P0, M): single-pass sum of squares with a rescale only when needed.** Add a backend reduction (for example `float_sum_squares_scaled`, returning `(peak, squares)`, or a plain `float_sum_sq` for f32 that accumulates in f64 lanes) implemented in Flex as one SIMD pass with a parallel partial reduction (FLEX-R1). The `peak` and `squares` representation can stay for the overflow-safe case; compute it in one pass using a running max and rescaling accumulator, as in a numerically stable norm. This turns 4 to 5 passes plus an allocation into 1 pass with no allocation.
- **OPT-CLIP2 (P1, S): fold the clip scale into the optimizer step.** The clip coefficient is a scalar tensor. With OPT-ADAM1 the fused kernel can take the scale as a parameter, so `scale_gradient` (one pass plus allocation per parameter) disappears. In the decomposed fallback, keep `scale_gradient`.
- **OPT-CLIP3 (P2, S): `clip_by_value` should be one `clamp(-t, t)`** (after FLEX-F5 SIMD clamp). The current version computes two comparison masks and two `mask_fill` calls (4 passes plus two mask allocations).
- **OPT-CLIP4 (P2, S): `clip_by_norm`** uses `square`, `sum`, `sqrt`, then `mul`: 3 passes plus the scale. It shares the fix of OPT-CLIP1.

---

---

#### `crates/burn-optim/src/optim/grads.rs`, `visitor.rs`, `grad_accum.rs`, `base.rs`

**Depth:** read closely.
**Role:** gradient containers and conversion from autodiff `Gradients`, gradient accumulation across micro-batches, multi-device gradient accumulation.

**Findings:**
1. `GradientsParamsConverter::visit_float` calls `grad_remove` (moves the gradient out, no copy) and registers it. This is already the efficient form.
2. When a `filter` is set (`from_params`, used for multi-device and group selection), `filter.contains(&param.id)` is a linear search on a `Vec<ParamId>` for each parameter, so conversion is O(parameters x filter size). It is quadratic if the filter is large.
3. `ModuleGradsAccumulator::visit_float` accumulates with `grad.add(new)`. The left operand is the accumulated gradient and is unique, so Flex can reuse its buffer in place. This is good. It allocates only on the first micro-batch.
4. `MultiGradientsParams::remove_with` accumulates across devices with `lhs + rhs`; fine.
5. `GradientsParams` is a `TensorContainer<ParamId>`: a hash map of boxed tensors. Per-parameter register/remove cost is small.

**Changes:**
- **OPT-GRAD1 (P2, S): replace the `Vec<ParamId>` filter with a `HashSet<ParamId>`** in `GradientsParamsConverter`.
- **OPT-GRAD2 (P1, M): gradient accumulation across micro-batches** (training with accumulation of N steps). Today each micro-batch's backward allocates a fresh gradient per parameter and then adds it into the accumulator. With the autodiff `Gradients::register_with` of AUTODIFF-S1 and AUTODIFF-B1, a "backward into existing buffers" mode (accumulate directly into persistent gradient buffers) would save one full gradient allocation and one add pass per parameter per micro-batch. Larger design change; evaluate after OPT-ADAM1.

---

---

#### `crates/burn-optim/src/optim/{adagrad, rmsprop, lion, lamb, adan, adafactor, muon, lbfgs}.rs`

**Depth:** listed by size; not read line by line. They are built the same way as AdamW (a `step` composed of separate tensor operations), so the same pass-count finding applies in principle. Only Lion was counted (about 9 elementwise operations in `step`); RMSprop, LAMB, Adan and Adafactor were not counted.
**Findings (from structure, unverified per file):**
1. `muon.rs` (752 lines) performs Newton-Schulz iterations with matmuls on each 2D parameter every step; its cost is dominated by matmul, so it benefits from the matmul work (FLEX-M1 to FLEX-M3, and FLEX-M7 for bf16 on AMX) rather than from fused elementwise hooks. Its Newton-Schulz loop does `x.matmul(x_t)`, `a_matrix.matmul(a_matrix)` and `b_matrix.matmul(x)` per iteration per 2D parameter (read in `zeropower_via_newtonschulz`).
2. `lbfgs.rs` (1347 lines) is a closure-based optimizer with host-side scalar logic; not relevant to the training loop unless used.

**Changes:**
- **OPT-OTHER1 (P2, M): after OPT-ADAM1 lands, port Lion and RMSprop to a fused hook** only if they are used in a target workload. Do not start before measuring with the Intel benchmark.

---

---

#### `crates/burn-optim/src/optim/state.rs`, `module/{base, lr, parameter_context, record/mod}.rs`, `lr_scheduler/*`, `parallel/training.rs`

**Depth:** `module/lr.rs` read closely; `parallel/training.rs` scanned by symbol (thread scope per step, mpsc channels between pipeline parts, one thread per device part, so it is layer parallelism across devices, not CPU data parallelism); `lr_scheduler/*` checked only by grep (no file mentions `Tensor`; `step()` returns a `LearningRate`) and not read; `optim/state.rs` and `module/{base, parameter_context, record/mod}.rs` listed only (`module/base.rs` `DynOptimizer::step_dyn` was read).
**Findings:**
1. `lr_scheduler/*`: no file in the directory mentions `Tensor`, and `Learner::lr_step` just stores the returned `LearningRate`, so schedules do no tensor work (the schedulers were not read line by line).
2. `optim/state.rs` is the state flatten/unflatten path used for checkpoints; it runs on save/load, not each step.
3. `parallel/training.rs` spawns one scoped thread per pipeline part for each step (`thread::scope`), with `mpsc` channels for activations. It is multi-device design; on a single CPU it is not used.

**Changes:** none proposed.

### 3.6 `burn-train` (learner, metrics, logging)

#### `crates/burn-train/src/learner/base.rs`

**Depth:** read in part. The listed functions (`Learner::new`, `model`, `lr_current`, `train_step`, `optimizer_step`, `optimizer_step_multi`) were read through a filtered listing of the file, not top to bottom; the checkpointer parts were skimmed.
**Role:** owns the model, the `ModuleOptimizer` and the learning-rate state, and exposes the per-step operations the epoch loop calls.

**Findings:**
1. `optimizer_step` is `self.model = self.model().optimize(&mut self.optim, self.lr_module.clone(), grads)`, and `model()` is `self.model.clone()`. While `optimize` runs, the learner's own field still holds the original model. `Param` is `Arc<LazyInitState<T>>` plus metadata, so the clone shares the tensor storage with the field. `Param::consume` (in `burn-core/src/module/param/base.rs`) takes the tensor with `self.deref().clone()` and drops its `Arc`, but the field keeps its `Arc`, so every parameter buffer has at least two owners during the update.
2. Consequence on Flex: the buffers are shared, so Flex's copy-on-write rule applies and no optimizer operation can update the parameter in place. A fused in-place step (OPT-ADAM1) would be forced to allocate and copy, and the old and new parameter sets coexist until the assignment, which raises peak memory by one model size. This is derived from the code; it was not measured.
3. `model()` is also called in the epoch loop for each gradient-accumulation micro-step (`accumulator.accumulate(&learner.model(), item.grads)`), which clones the whole module just to visit its parameter ids. The clone cost is `O(parameters)` `Arc` increments, small next to a training step.
4. `lr_current()` returns `self.lr_module.clone()` and is called twice per step in the epoch loop (for `OptimizerStepOutput` and for `TrainingItem`). `ModuleLearningRate` is a `Vec` of groups whose matchers are `Arc`-backed, so each clone is a short `Vec` copy. Negligible, but avoidable.

**Changes:**
- **TRAIN-L1 (P0, S): do not keep a second owner of the model during `optimize`.** Store the model as `Option<M>` (or use a replace-with-closure helper) so `optimizer_step` can `take()` it, optimize, and put the result back. The field is `pub(crate)`, so the change stays inside `burn-train`. Add a regression test that asserts uniqueness during the step (for example a test optimizer that checks `Arc::strong_count` on one parameter state) so the fused optimizer step in OPT-ADAM1 can rely on it.
- **TRAIN-L2 (P2, S): borrow instead of clone** in the accumulation branch (`&learner.model` inside the crate), and read the learning rate once per step.

---

---

#### `crates/burn-train/src/learner/supervised/strategies/single/{epoch.rs, strategy.rs}`

**Depth:** read in full (`SingleDeviceTrainEpoch::run`, `SingleDeviceValidEpoch::run`, `SingleDeviceTrainingStrategy::fit`).
**Role:** the single-device training loop: next batch, `train_step`, optional accumulation, `lr_step`, `optimizer_step`, then events to the metrics processor.

**Findings:**
1. The loop is strictly sequential on one thread: `iterator.next()` (blocks if the data loader has nothing ready), `train_step` (forward and backward), `optimizer_step`, then `process_train` (channel send). There is no host synchronization in the loop. This is the right shape for CPU.
2. With the default loader configuration (`DataLoaderBuilder` without `num_workers`) the iterator is `BatchDataLoader`, which runs `dataset.get_many` and `batcher.batch` inline on this thread. Data loading and compute then never overlap; each step pays the full batching cost on the critical path (see TRAIN-D1).
3. `process_train` sends to a bounded channel of size 1 (`AsyncProcessorTraining`), and each event carries the step output (for classification, the full logits tensor). If the metrics thread is slower than a training step (for example a vocabulary-sized `log_softmax` in a perplexity metric), `send_blocking` stalls the training thread and the logits stay alive until consumed.
4. `log::info!("Iteration {iteration}")` runs on every step; it is cheap when the level is filtered out.
5. Validation runs `model.valid()` once per epoch and `InferenceStep::step` per batch; no autodiff graph is built. Nothing to fix.

**Changes:**
- **TRAIN-D1 (P1, S): make overlap the default for CPU runs.** Document, and in the book's CPU training section recommend, `num_workers(1)` or `num_workers(2)` with a small prefetch; consider a builder default of one worker when the device is CPU.
- **TRAIN-Q1 (P2, S): decouple the metrics queue from step latency.** Make the channel capacity configurable. For train steps, coalesce when the queue is full (keep a running sum for the epoch-level aggregate) instead of blocking, or drop the logits tensor from the event when no metric needs it.

---

---

#### `crates/burn-train/src/learner/supervised/step/train.rs`

**Depth:** read in full (`MultiDevicesTrainStep`, `Worker::start`, `step`; test code skipped).
**Role:** multi-device data-parallel step: one worker thread per device, `model.clone()` sent to each worker per step, each worker does `model.fork(&device)` then `TrainStep::step`.
**Findings:** this is the multi-device path. It is not used by the single-device strategy. Per step it sends a clone of the whole model to each worker and then forks it (copies parameters to the device). On a single CPU with several CPU "devices" this would copy the model per step. No change proposed for single-device CPU training.

---

---

#### `crates/burn-train/src/metric/processor/{async_wrapper.rs, full.rs, metrics.rs}`

**Depth:** read in part. `async_wrapper.rs`: the training half (`AsyncProcessorTraining`, `WorkerTraining::start`, the `EventProcessorTraining` impl); the evaluation half was not read. `full.rs`: the struct, the evaluation and training `ProcessedItem` handling. `metrics.rs`: `update_train`, `update_metrics`, `end_epoch_metrics` and the metadata conversions; the rest was not read.
**Role:** a dedicated thread (`train-worker`) receives events, calls `ItemLazy::sync`, updates every metric, sends the updates to the event store thread, the renderer and the logger.

**Findings:**
1. Good: the training thread never reads tensors back. `ClassificationOutput::sync` only calls `device().flush()` and strips autodiff with `without_autodiff()`, so the metrics thread does not retain the autodiff graph.
2. The metrics thread runs real tensor operations (argmax, equal, sum, log_softmax) on the same Flex backend and therefore on the same global rayon pool as the training thread (Burn never configures a separate pool; only `rayon::current_num_threads()` is read). When the metric thread starts a parallel kernel while the training thread is inside a parallel GEMM, both submit to the same pool. The work is stolen, so throughput is preserved but the training step gets extra jitter and the GEMM partitions are no longer evenly spread.
3. Every update sends a cloned `MetricsUpdate` to the event store thread (an unbounded `mpsc` channel, so it does not block) and updates the renderer; the TUI renderer throttles drawing by tick rate (`last_update.elapsed()`), so drawing is not per step.

**Changes:**
- **TRAIN-A1 (P1, M): run the metrics worker in its own small rayon pool.** In `WorkerTraining::start`, build a pool with one or two threads and run `process_train` inside `pool.install(...)`. Flex's `par_*` calls then use that pool and not the training pool. Pair with FLEX-M4 (topology-aware global pool) so the training pool uses the physical cores that are left.

---

---

#### `crates/burn-train/src/metric/{acc.rs, loss.rs, perplexity.rs, top_k_acc.rs, state.rs, confusion_stats.rs}`

**Depth:** the `update` functions of `acc.rs`, `loss.rs` and `perplexity.rs`, and `state.rs` `class_average`, were read; the rest of those files was not read; `top_k_acc.rs` and `confusion_stats.rs` read by symbol only (host reads located by grep).
**Role:** metric computation per step.

**Findings:**
1. `LossMetric::update` reads one scalar: `loss.tensor.clone().mean().try_into_scalar::<f64>()`. On Flex this is not a device synchronization (eager execution), only one reduction on a [batch] tensor; negligible.
2. `AccuracyMetric::update` does `outputs.argmax(1)`, `equal`, `float`/`int`, `mask_fill`, `sum`: one pass over all logits per step plus a few small passes. For a language model with a large vocabulary this is a full pass over `[tokens, vocab]` on every step.
3. `PerplexityMetric::update` calls `log_softmax(outputs, 1)` on the full logits, then `gather`. The training step already computed this through the cross-entropy loss, so this is a second full softmax-sized pass over the logits per step, on the metrics thread.
4. The `ConfusionStatsInput` adaptor for `ClassificationOutput` builds `targets.one_hot(num_classes).bool()`, an `[N, C]` tensor, for precision/recall style metrics.
5. Host reads in metrics are `try_into_scalar` or `into_data` per step: fine on Flex (data is already on the host), costly on asynchronous GPU backends, which is out of scope here.

**Changes:**
- **TRAIN-M1 (P1, S): perplexity from the loss.** When the training loss is the token-level cross entropy, `exp(mean loss)` is the perplexity, so add an adaptor (or `PerplexityMetric::from_loss`) that avoids the second `log_softmax`. Keep the logits-based path for models with a different loss.
- **TRAIN-M2 (P2, S): a metric interval.** Add a per-metric or per-learner option to evaluate expensive train-split metrics every N iterations (the epoch aggregate then uses the sampled batches, which should be documented), skipping the `argmax` and `log_softmax` passes on the other steps.
- **TRAIN-M3 (P2, S): avoid `one_hot` for the common binary and single-label case** by computing confusion counts from `argmax` indices with `scatter_add` or an equality mask.

---

---

#### `crates/burn-train/src/logger/{file.rs, async_logger.rs, metric.rs}`

**Depth:** `file.rs` read in full; `async_logger.rs` read for the worker thread and constructor; `metric.rs` located by grep only (it creates one `AsyncLogger` per metric file).
**Findings:** `FileLogger` writes through `writeln!(&mut self.file, ...)` on an unbuffered `std::fs::File`, so every metric entry is one `write` syscall. It runs on an `AsyncLogger` thread per file, so the training thread is not blocked; the cost is a thread per metric file and a syscall per entry per step.
**Changes:**
- **TRAIN-IO1 (P2, S): wrap the file in `BufWriter`** and flush on `Sync`, on epoch end and on `Drop`.

---

---

#### Other `crates/burn-train/src` files

**Depth:** listed by name and size; not read in detail: `learner/supervised/paradigm.rs` (builder; only the processor setup lines were read), `learner/supervised/strategies/{ddp, multi}` (multi-device), `learner/rl/*` (reinforcement learning), `learner/{summary, early_stopping, application_logger, sharder, sequence, regression, classification}.rs` (classification read as above), `checkpoint/*` (asynchronous checkpointing, per epoch), `evaluator/*`, `renderer/*` (TUI draws on a tick), `metric/vision/*`, `metric/{bleu, rouge, wer, cer, auroc, auc_pr, mcc, r2_score, ...}.rs` (host-side text and ranking metrics with `into_vec`), `metric/store/*`.
**Findings:** none that affect the training step; those metrics read tensors back to the host by design, so avoid enabling them on the train split at every step.

### 3.7 `burn-core` (data loading, parameters)

#### `crates/burn-core/src/data/dataloader/{batch.rs, multithread.rs, builder.rs, strategy.rs, batcher.rs}`

**Depth:** `multithread.rs`, `strategy.rs` and `batcher.rs` read in full; `batch.rs` read up to the start of the iterator's batching loop (its tail was not read); `builder.rs` read for `build`, `num_workers` and `prefetch`; `split.rs` and `base.rs` only listed.
**Role:** produce batches. `BatchDataLoader` is the synchronous loader; `MultiThreadDataLoader` runs persistent worker threads with a bounded `sync_channel` and prefetch.

**Findings:**
1. `DataLoaderBuilder::build` returns the multi-threaded loader only if `num_workers` is set and greater than zero. The default is the synchronous `BatchDataLoader`, so `dataset.get_many` and `batcher.batch` run on the training thread.
2. In the multi-threaded loader every worker calls `batcher.batch(items, &device)`. If the batcher builds tensors on the compute device (Flex), those operations (`from_data`, `cat`, normalization) use the global rayon pool, so data preparation competes with the training GEMMs for the same cores. There is no way to partition cores between loader and compute today.
3. `FixBatchStrategy` is trivial (`Vec` push and a `mem::swap`); no cost there.
4. Batcher code in the repository examples copies data more than necessary: `examples/mnist/src/data.rs` builds one single-element `Tensor` per target, concatenates both images and targets with `Tensor::cat`, then does `Tensor::from_data(images.into_data(), device)`, i.e. a second copy through host data. A batcher can instead fill one contiguous `Vec` per batch and create one tensor.

**Changes:**
- **CORE-D1 (P1, M): thread partitioning policy.** Provide a small, documented policy for CPU runs: a dedicated rayon pool for loader workers (or a builder option for the worker count that accounts for compute threads), combined with FLEX-M4's compute-pool policy. At minimum, document that `num_workers` should leave physical cores for the compute pool.
- **CORE-D2 (P2, S): fix the example batchers** to build one `TensorData` per batch and avoid the `cat` plus `into_data` plus `from_data` round trip; mention the pattern in the book.

---

---

#### `crates/burn-core/src/module/param/{base.rs, tensor.rs, running.rs, group.rs}` and `module/base.rs`

**Depth:** `Param::consume`, `val`, `Clone`, `LazyInitState`, and `Module for Param<Tensor<D>>` read closely; `running.rs` (`RunningState::update`, `value_sync`, `update_value`) read closely; `group.rs` (`ParamGroupMatcher::matches`) read closely; `module/base.rs` and the other `param/*` files listed only.
**Findings:**
1. `Param::val` clones the tensor handle (an `Arc` increment) on each call; correct and cheap.
2. `Param::consume` returns the tensor and drops its `Arc<LazyInitState>`. If another `Param` (a clone) still holds the state, the buffer has two owners. This is what makes TRAIN-L1 necessary; the behavior should be documented on `consume`.
3. `ParamGroupMatcher::Explicit(Arc<Vec<ParamId>>)` uses `ids.contains(id)`, a linear scan per parameter per lookup. `ParamGroup::ids_from_module` builds a group that holds every parameter id of a module, so a lookup is `O(N)` and a full optimizer step is `O(N^2)` in the parameter count. This is small for hundreds of parameters, noticeable for thousands.
4. `RunningState::update` and `value_sync` take a `Mutex` on a `HashMap<ThreadId, Tensor>` plus another `Mutex` on the value for every batch-norm forward in training (four lock acquisitions per layer per step). The cost is tiny compared with the layer's math, but it is overhead on a fixed path.

**Changes:**
- **CORE-G1 (P2, S): `ParamGroupMatcher::Explicit` should hold a `HashSet<ParamId>`** (or a sorted `Vec` with binary search), serialized as before.
- **CORE-R1 (P2, S): single-thread fast path for `RunningState`** (skip the `ThreadId` map when only one thread updates), or store running stats as plain tensors updated in place on the training thread.
- **CORE-P1 (P2, S): document the uniqueness requirement** on `Param::consume` and on `Module::map`-based optimizers so in-place optimizer kernels can rely on it.

---

---

#### Other `crates/burn-core/src` files

**Depth:** listed by name only; not read: `backend.rs`, `config.rs`, `tensor.rs`, `store/`, `module/{display, lora, quantize}.rs`, `module/parallel/`, `module/param/{constant, flag, id, lora, primitive, reparameterization, reparameterization_dyn, visitor}.rs`, `data/dataloader/{base, split}.rs`. They are configuration, storage glue, display and parallel-module code, not part of the CPU training step as far as the symbols show.

### 3.8 Other crates

#### `crates/burn-tensor/src/tensor/{api/check.rs, activation/base.rs, module.rs, api/cast.rs}` and the rest of the tensor API

**Depth:** `api/check.rs` (the `check!` macro, `binary_ops_ew`), `activation/base.rs` (`softmax`, `silu`, `gelu_approximate`, `softplus` definitions) and `module.rs`/`api/cast.rs` (same-dtype `cast` is a no-op) read; the remaining 60 files (`api/*`, `bridge/`, `loss/`, `stats/`, `grid/`) were not read line by line.
**Findings:**
1. `check!(TensorCheck::...)` on the hot path builds a `TensorCheck::Ok` and chains device and shape comparisons. `Shape` is the `SmallVec`-backed type from `cubecl_zspace`, so `tensor.shape()` does not heap-allocate for normal ranks. The validation cost is small and no change is needed.
2. `silu(x)` is `x.clone().mul(sigmoid(x))`: two passes and an allocation in the forward, and under autodiff two tracked ops that save `x` and `sigmoid(x)`. `gelu_approximate` is a composition of about 9 tensor operations (`powf_scalar(3.0)`, several `mul`, `add`, `tanh`). `softplus` and `mish` are also compositions. `gelu`, `softmax` and `log_softmax` are routed through backend methods (`gelu_impl`, `softmax_impl`), so a backend can fuse them; `silu`, `gelu_approximate`, `softplus`, `mish` cannot be fused by a backend because they are not backend operations.
3. SwiGLU-style MLPs call `silu` on a large `[tokens, hidden]` tensor each layer, so this is a full-size cost per layer per step in forward and backward.

**Changes:**
- **TENSOR-A1 (P1, M): promote `silu` and `gelu_approximate` to `ActivationOps` methods** with default decompositions identical to today's code, a SIMD override in Flex (FLEX-U3 lane ops) and fused backward overrides in autodiff (AUTODIFF-L2). Keep `softplus` and `mish` as compositions unless a workload uses them.

---

---

#### `crates/burn-dispatch/src/{backend.rs, tensor.rs, device.rs, macros.rs, ops/*}`

**Depth:** `ops/tensor.rs` (first 120 lines), `macros.rs` (autodiff and device arms), `tensor.rs` (`DispatchTensorKind`) and `device.rs` (`GradientCheckpointingStrategy`) read closely; `backend.rs`, `ops/{module, int_tensor, bool_tensor, qtensor, transfer, collective, distributed, activation, transaction}.rs`, `remote_server.rs`, `shard.rs` skimmed by symbol only.
**Role:** the runtime-selected backend. A `Dispatch` tensor is an enum over the compiled-in backends (`Cube`, `Flex`, `Remote`, `Capture`, `ShardedCompute`) with an `Autodiff(Box<DispatchTensorKind>)` wrapper; each operation is a `match` that forwards to the concrete backend (`B::float_add(lhs, rhs)`), generated by `#[backend_dispatch]`.

**Findings:**
1. Per-operation overhead is one enum match plus, for tracked tensors, one `Box` for the autodiff wrapper. That is tens of nanoseconds per op and does not matter next to tensor math, except for very small tensors (bias-sized optimizer ops, scalar losses).
2. The checkpointing strategy is chosen at runtime from the device: `GradientCheckpointingStrategy` defaults to `Disabled`, which maps to `NoCheckpointing`; `Balanced` maps to `BalancedCheckpointing`. So training memory/recompute behavior is a device-level setting (`Device::autodiff()` with a strategy), which matters for the AUTODIFF-E1 and AUTODIFF-L1 findings.
3. `float_into_data` returns `Box::pin(B::float_into_data(tensor))`, a boxed future per host read; negligible for per-step scalars.
4. Flex is not wrapped by `Fusion`: the Flex path is eager, so each decomposed autodiff operation is a separate full pass.

**Changes:** none for the CPU training path. New backend operations (fused softmax, layer norm, optimizer step, and others in the other notes) are added to the backend traits in `burn-backend` and forwarded here by the generated dispatch, so adding a method to a trait needs no manual dispatch code as long as it is declared in the `#[backend_dispatch]` impls. Check that `ops/activation.rs` and `ops/module.rs` forward every new `ActivationOps` and `ModuleOps` method.

---

---

#### `crates/burn-std/src/{tensor/shape.rs, id.rs, random.rs, config/*}`

**Depth:** `id.rs` (`ParamId::new` uses `IdGenerator::generate`), `random.rs` (a seed type with `split`), `config/base.rs` (a global `Mutex<Option<Arc<BurnConfig>>>`), `tensor/shape.rs` (re-exports `cubecl_zspace::Shape`) checked; the remaining 30 files (`data`, `element`, `ops.rs`, `device_settings.rs`, `distributed.rs`, `network.rs`) not read.
**Findings:** I found no call to the global config mutex on the per-op path (grep for `BurnConfig::get` outside `burn-std/src/config` returned nothing). Nothing in what was read affects training throughput.
**Changes:** none.

---

---

#### `crates/burn-dataset/src`

**Depth:** `dataset/base.rs` (`get_many` default) and `dataset/in_memory.rs` (`InMemDataset::get`) read; `transform/*`, `source/*`, `vision/*`, `nlp/*`, `audio/*`, `dataset/sqlite` listed only.
**Findings:**
1. `Dataset::get_many` defaults to a loop over `get` into `Vec::new()` (no pre-sizing; negligible).
2. `InMemDataset::get` returns `item.clone()`, a deep copy of the item on every access (for image items, one full pixel buffer copy per sample per epoch).
**Changes:**
- **DATASET-1 (P2, S): pre-size `get_many`** with `Vec::with_capacity(indexes.len())`.
- **DATASET-2 (P2, M): offer an `Arc`-backed in-memory dataset** (or `Dataset<Arc<I>>`) for large items so the loader does not copy them, if the batcher can take references.

---

---

#### CubeCL-based CPU backend: `crates/burn-cpu`, `crates/burn-cubecl`, `crates/burn-cubecl-fusion`, `crates/burn-fusion`

**Depth:** architecture level only. `burn-cpu/src/lib.rs` read in full (60 lines); `burn-cubecl/src` was listed (kernel directories `matmul`, `reduce`, `rms_norm`, `swiglu`, `attention`, `conv`, `index`, and so on) and CPU-aware branches located by grep (`num_cpu_cores` in `kernel/conv/{im2col, unit}.rs` and `kernel/index/scatter.rs`); `burn-fusion` and `burn-cubecl-fusion` were not read.
**Role:** this is a second CPU backend, independent of Flex: kernels written once in CubeCL are compiled for the CPU through LLVM, with kernel fusion and autotuning. It is selected with the `cpu` feature and `Device::cpu()`. All the Flex findings in this document do not apply to it.
**Findings (from structure only, not measured):**
1. It already ships native `rms_norm` and `swiglu` kernels and attention kernels, which the Flex path lacks. Because it is fused, the decomposed autodiff operations (for example the 11-op `layer_norm`) can be fused into fewer kernels on this backend, so the proposed autodiff overrides help it less.
2. It has a compile and autotune warm-up cost, and it uses the CubeCL CPU runtime's scheduling rather than Flex's rayon pool, so the thread-policy findings (FLEX-M4, TRAIN-A1) apply to Flex only.
3. I did not run or read the CPU-runtime matmul to see whether it uses AVX-512, VNNI or AMX, so no claim is made about it.
**Changes:** none proposed. **Decision for you:** the plan in this document optimizes the Flex backend. If you intend to train on the CubeCL CPU backend instead, a separate review of `burn-cubecl` matmul tuning and the CubeCL CPU runtime is needed, and the Intel benchmark in `experiments/intel-cpu` should be run against both backends first.

---

---

#### `crates/burn-ir`, `crates/burn-router`, `crates/burn-capture`, `crates/burn-remote`, `crates/burn-shard`, `crates/burn-communication`, `crates/burn-signal`

**Depth:** listed by name and size only; not read.
**Role:** operation IR for fusion and routing, routing between backends, capture/replay, remote and sharded execution. They are not in the path of a single-process Flex training step (`burn-dispatch` only enables them by feature).
**Changes:** none.

---

---

#### `crates/burn-store`, `crates/burn-pack`, `crates/pytorch-reader`

**Depth:** listed by name and size only; not read.
**Role:** weight storage and import/export (burnpack format, PyTorch/safetensors readers). Used by checkpoints at epoch boundaries (`AsyncCheckpointer`) and by model loading, not by the per-step loop.
**Changes:** none for training throughput. Checkpoint save time is worth measuring if checkpoints are frequent.

---

---

#### Crates not reviewed

`burn-linalg`, `burn-vision`, `burn-einsum`, `burn-rl`, `burn-instrument` (the `#[compute]` macro was read; laziness verified), `burn-instrument-report`, `burn-derive`, `burn-backend-extension`, `burn-no-std-tests`, `burn-cuda`, `burn-rocm`, `burn-wgpu`, `burn-backend-tests`, `burn` (the facade crate). Not part of the CPU training step, or GPU-only.

## 4. Coverage and limits

| Module | Files | Closely read | In part | Skimmed | Not reviewed |
|---|---|---|---|---|---|
| `burn-flex` | 46 | 21 | 8 | 6 | 11 |
| `burn-backend` | 48 | 0 | 4 | 2 | 42 |
| `burn-autodiff` | 37 | 21 | 3 | 11 | 2 |
| `burn-nn` | 121 | 5 | 13 | 75 | 28 |
| `burn-optim` | 46 | 13 | 1 | 4 | 28 |
| `burn-train` | 160 | 4 | 11 | 5 | 140 |
| `burn-core` | 53 | 3 | 6 | 0 | 44 |
| `burn-tensor` | 65 | 0 | 4 | 0 | 61 |
| `burn-dispatch` | 19 | 0 | 4 | 13 | 2 |
| `burn-dataset` | 33 | 0 | 2 | 0 | 31 |
| `burn-std` | 36 | 0 | 0 | 4 | 32 |
| other crates (section 1.3) | 1242 | 0 | 0 | 0 | 1242 |
| **total** | **1906** | **67** | **56** | **120** | **1663** |

Limits:

- Reading depth is deepest for `burn-flex`, `burn-autodiff`, and the parts of `burn-nn`, `burn-optim`, `burn-train` and `burn-core` named in section 3. Most files in the workspace were not opened. A "no finding" for a file never means "checked and fine" unless it is labelled closely read.
- I did not run a training job, a profiler, or the test suite for any proposed change. Nothing here has been implemented in the repository. The only code I wrote is the benchmark and prototype in `experiments/intel-cpu`.
- Effort sizes, pass counts, allocation counts and expected speedups are derived from the code and are not measurements, except for the VM micro-benchmarks listed in section 0.
- The review targets `burn-flex`. If you train with the CubeCL CPU backend (`cpu` feature), most of sections 3.1 and 3.3 apply differently or not at all, and a separate review is needed (see 3.8).
- Bit-for-bit reproducibility: several proposed parallel reductions change summation order. The notes call out where a fixed partitioning keeps results deterministic and independent of the thread count (`FLEX-R1`, `FLEX-R2`); keep that property when implementing.

## 5. Index of all change IDs

| ID | Priority | Size | Summary |
|---|---|---|---|
| `AUTODIFF-A1` | P0 | L | native attention backward with mask and bias |
| `AUTODIFF-C1` | P0 | S | remove the quadratic scan |
| `AUTODIFF-E1` | P0 | S | save outputs for ops whose backward uses the output |
| `AUTODIFF-L1` | P0 | M | native `softmax`, `log_softmax`, `layer_norm` (and `rms_norm`) under autodiff |
| `AUTODIFF-RED1` | P0 | S | reduction backward as one scalar op plus an expand |
| `BACKEND-1` | P0 | M | decide the new hook list once |
| `FLEX-A1` | P0 | S | SIMD and parallel relu, relu_backward, sigmoid_backward, leaky_relu |
| `FLEX-A2` | P0 | M | add a `layer_norm_with_stats` forward and a fused `layer_norm_backward` |
| `FLEX-AT1` | P0 | L | native attention backward for Flex |
| `FLEX-AT2` | P0 | M | SIMD softmax inside attention |
| `FLEX-B1` | P0 | S | use the SIMD allocating kernel for f32 add/sub/mul/div when neither operand is reusable |
| `FLEX-B2` | P0 | S | SIMD and parallel scalar ops |
| `FLEX-CT1` | P0 | L | implement stride-1 `conv_transpose` (the common 3x3 s1 and 1x1 backward case) as a forward convolution |
| `FLEX-CV1` | P0 | M | parallelize `conv2d_im2col_nchw` over `(batch, group)` and keep the GEMM serial per task |
| `FLEX-CV2` | P0 | S | size the im2col tile to the cache, not to 4M elements |
| `FLEX-F1` | P0 | M | parallel, SIMD, counter-based random generation |
| `FLEX-F2` | P0 | M | fused dropout |
| `FLEX-F3` | P0 | S | SIMD and parallel `float_cast` |
| `FLEX-G1` | P0 | M | parallel, deterministic `select_assign(Add)` / `scatter_add` for 2D `dim = 0` |
| `FLEX-G2` | P0 | M | sparse embedding gradient |
| `FLEX-K1` | P0 | S | SIMD and parallel in-place `mask_fill` |
| `FLEX-M1` | P0 | S | enable `x86-v4` by default on x86_64 builds |
| `FLEX-M2` | P0 | S | fix batch parallelism |
| `FLEX-M3` | P0 | M | bf16 fast path |
| `FLEX-MO1` | P0 | M | override `conv1d/2d/3d_weight_backward` |
| `FLEX-MO2` | P0 | L | see FLEX-CT1 in `conv_transpose.rs` |
| `FLEX-MO3` | P0 | L | override `attention_with_logsumexp`, `attention_backward`, and return `true` from `has_attention_backward` |
| `FLEX-MO4` | P0 | M | override `batch_norm_train` / `batch_norm_train_backward` |
| `FLEX-PL1` | P0 | M | a dedicated no-indices max-pool forward |
| `FLEX-R1` | P0 | M | parallel dimension reductions with fixed, thread-count-independent partitioning |
| `FLEX-R2` | P0 | S | deterministic full-tensor sum |
| `FLEX-T1` | P0 | M | add an uninitialized constructor and use it for fully-overwritten outputs |
| `FLEX-T2` | P0 | M | buffer pool for large tensors |
| `FLEX-U1` | P0 | S | make the shared-operand and strided paths use the SIMD maps |
| `FLEX-U2` | P0 | S | parallelize the scalar fallback |
| `FLEX-Z1` | P0 | M | parallel `zip_map` / `zip_apply_inplace` |
| `NN-D1` | P0 | M | use a fused backend dropout |
| `NN-L1` | P0 | M | fused cross-entropy op |
| `NN-M1` | P0 | M | route `MultiHeadAttention` and `CrossAttention` through `module::attention` |
| `NN-N1` | P0 | M | add a backend `rms_norm` op |
| `OPT-ADAM1` | P0 | L | fused Adam/AdamW/SGD-momentum step as a backend hook |
| `OPT-CLIP1` | P0 | M | single-pass sum of squares with a rescale only when needed |
| `TRAIN-L1` | P0 | S | do not keep a second owner of the model during `optimize` |
| `AUTODIFF-B1` | P1 | M | `sum_to_shape` for broadcast gradients |
| `AUTODIFF-C3` | P1 | S | fast path for computed state |
| `AUTODIFF-CV1` | P1 | S | bias backward without the copy |
| `AUTODIFF-EW1` | P1 | M | fused elementwise backward hooks |
| `AUTODIFF-GA1` | P1 | M | gather/select backward without a dense scatter target |
| `AUTODIFF-L2` | P1 | S | `silu` and `softplus`/`mish` backward hooks |
| `AUTODIFF-MX1` | P1 | S | detach the max in `attention.rs::Softmax::new` |
| `AUTODIFF-N1` | P1 | M | sparse embedding gradients |
| `AUTODIFF-R1` | P1 | M | cheaper op registration |
| `AUTODIFF-S1` | P1 | M | accumulate into a slice |
| `AUTODIFF-T1` | P1 | S | build only what the run needs |
| `CORE-D1` | P1 | M | thread partitioning policy |
| `FLEX-A3` | P1 | M | add `silu` (and `silu_backward`) as `ActivationOps` hooks |
| `FLEX-A4` | P1 | M | override `log_softmax` and add `softmax_backward` / `log_softmax_backward` hooks |
| `FLEX-A5` | P1 | S | make `ROWS_PER_TASK` adaptive |
| `FLEX-A6` | P1 | S | avoid the cast round trip for bf16/f16 layer_norm |
| `FLEX-AT1b` | P1 | M | mask and bias support in the native path |
| `FLEX-AT3` | P1 | M | skip fully masked tiles in causal and sliding-window flash attention |
| `FLEX-AT4` | P1 | M | query-block parallelism |
| `FLEX-AT5` | P1 | M | a fixed-shape micro-kernel for the score and PV products |
| `FLEX-B3` | P1 | M | f16/bf16 lanes |
| `FLEX-C1` | P1 | S | one tuning module |
| `FLEX-CAT1` | P1 | S | parallel `cat` |
| `FLEX-CAT2` | P1 | S | avoid the intermediate `to_contiguous` |
| `FLEX-CT2` | P1 | M | vectorize and tile the remaining `col2im` |
| `FLEX-CT3` | P1 | S | pick one parallelization axis |
| `FLEX-CV3` | P1 | M | fix the remaining generic path |
| `FLEX-CV4` | P1 | M | zero-copy `bf16` convolution |
| `FLEX-CV5` | P1 | S | central thresholds |
| `FLEX-CV6` | P1 | M | implicit-GEMM for 3x3 stride 1 |
| `FLEX-CV9` | P1 | S | fuse bias into the GEMM |
| `FLEX-F4` | P1 | S | `float_zeros`/`float_ones`/`float_full` |
| `FLEX-F5` | P1 | S | SIMD `clamp`, `sign`, `powf_scalar(2.0)`, `powi_scalar(2)` |
| `FLEX-G3` | P1 | S | rewrite the N-D index math |
| `FLEX-G4` | P1 | S | cross-entropy gather |
| `FLEX-G5` | P1 | S | `gather_2d` and `gather` N-D outputs |
| `FLEX-K2` | P1 | S | mask row-pattern fast path |
| `FLEX-K3` | P1 | S | dedupe the uninitialized-vector helper |
| `FLEX-L1` | P1 | S | `SmallVec` strides and a single-pass contiguous constructor (part of FLEX-T4) |
| `FLEX-M4` | P1 | M | topology-aware thread pool |
| `FLEX-M5` | P1 | S | use uninitialized output |
| `FLEX-MO5` | P1 | M | sparse-aware `embedding_backward` |
| `FLEX-P1` | P1 | S | re-tune thresholds and chunk size |
| `FLEX-PL2` | P1 | M | max-pool forward with indices |
| `FLEX-PL3` | P1 | S | parallel thresholds |
| `FLEX-PL4` | P1 | M | pooling backward kernels |
| `FLEX-R3` | P1 | S | remove `aligned::to_vec` copies |
| `FLEX-R4` | P1 | M | fuse "sum to broadcast shape" for autodiff |
| `FLEX-SL1` | P1 | S | parallel `slice_assign` |
| `FLEX-SL2` | P1 | M | avoid the zero-tensor-plus-`slice_assign` pattern in the backward of `slice` |
| `FLEX-T3` | P1 | M | 64-byte aligned storage |
| `FLEX-T4` | P1 | M | shrink per-tensor metadata |
| `FLEX-T5` | P1 | S | parallelize and balance the copy paths |
| `FLEX-U3` | P1 | M | add SIMD lane ops for the remaining training-relevant transcendental ops |
| `FLEX-U4` | P1 | M | vectorize the f16/bf16 route |
| `FLEX-U5` | P1 | S | replace the `push` loop |
| `FLEX-Z2` | P1 | S | rewrite `zip3_map` inner loops |
| `NN-ACT1` | P1 | S | fuse the SwiGLU up and gate projections |
| `NN-E1` | P1 | M | sparse embedding gradient |
| `NN-M2` | P1 | S | scale `q` instead of the scores |
| `NN-M3` | P1 | L | attention-probability dropout inside the fused kernel |
| `NN-M4` | P1 | M | one fused QKV GEMM for self-attention |
| `NN-PW1` | P1 | M | GEMM epilogue |
| `NN-ROPE1` | P1 | M | replace with real arithmetic |
| `OPT-ADAM2` | P1 | S | no-clone fast path inside the existing decomposition |
| `OPT-CLIP2` | P1 | S | fold the clip scale into the optimizer step |
| `OPT-GRAD2` | P1 | M | gradient accumulation across micro-batches |
| `OPT-SGD1` | P1 | M | include SGD with momentum in the fused hook of OPT-ADAM1 |
| `OPT-STEP1` | P1 | S | drop the per-step path string |
| `OPT-STEP3` | P1 | M | parallel parameter updates for small tensors |
| `TENSOR-A1` | P1 | M | promote `silu` and `gelu_approximate` to `ActivationOps` methods |
| `TRAIN-A1` | P1 | M | run the metrics worker in its own small rayon pool |
| `TRAIN-D1` | P1 | S | make overlap the default for CPU runs |
| `TRAIN-M1` | P1 | S | perplexity from the loss |
| `AUTODIFF-C2` | P2 | S | skip the whole builder when nothing is memory bound |
| `AUTODIFF-C4` | P2 | S | decrement in place |
| `AUTODIFF-MM1` | P2 | S | batched matmul against a broadcast weight |
| `AUTODIFF-R2` | P2 | S | make the post-backward sweep linear and non-recursive |
| `AUTODIFF-R3` | P2 | S | dedupe the orphan sweep |
| `AUTODIFF-U1` | P2 | S | drop the `Vec` in `duplicate` |
| `AUTODIFF-U2` | P2 | S | cheap hashing for ids |
| `CORE-D2` | P2 | S | fix the example batchers |
| `CORE-G1` | P2 | S | `ParamGroupMatcher::Explicit` should hold a `HashSet<ParamId>` |
| `CORE-P1` | P2 | S | document the uniqueness requirement |
| `CORE-R1` | P2 | S | single-thread fast path for `RunningState` |
| `DATASET-1` | P2 | S | pre-size `get_many` |
| `DATASET-2` | P2 | M | offer an `Arc`-backed in-memory dataset |
| `FLEX-A7` | P2 | S | for `dim != last` softmax, transpose in tiles inside the row kernel |
| `FLEX-AT6` | P2 | M | bf16 attention without whole-tensor f32 casts |
| `FLEX-B4` | P2 | S | skip `broadcast_binary` when `lhs.shape == rhs.shape` |
| `FLEX-B5` | P2 | S | replace `apply_2d_strided` `push` loop |
| `FLEX-C2` | P2 | S | SIMD, parallel dtype conversion |
| `FLEX-CM1` | P2 | S | route f64 and 16-bit comparisons through SIMD lane ops |
| `FLEX-CT4` | P2 | S | bf16/f16 |
| `FLEX-CU1` | P2 | S | parallelize over the independent outer/inner positions |
| `FLEX-CV7` | P2 | M | blocked layout (NCHW16c) |
| `FLEX-CV8` | P2 | S | save the im2col columns for backward |
| `FLEX-G6` | P2 | M | fused cross-entropy |
| `FLEX-I1` | P2 | M | share the SIMD/parallel binary machinery from `binary.rs` for `i32`/`i64` add, mul and comparisons, and make `int_argmax` etc. parallel. Only matters if a workload does i |
| `FLEX-IN1` | P2 | M | SIMD the horizontal pass of bilinear (precompute the `(index, weight)` tables per output column once; process rows as `out_row = w0 * in_row[i0] + w1 * in_row[i1]` with g |
| `FLEX-K4` | P2 | S | `mask_where` |
| `FLEX-KR1` | P2 | S | add a `sum_f32_par` that splits at the standard chunk size and combines partial sums in a fixed order (for run-to-run determinism), and call it from `reduce.rs` for full- |
| `FLEX-M6` | P2 | S | drop the unused `broadcast_batch_dims` strides |
| `FLEX-M7` | P2 | L | AMX-BF16 microkernel |
| `FLEX-MO6` | P2 | S | parallel `cast_to_f32`/`cast_from_f32` |
| `FLEX-P2` | P2 | M | non-temporal store variants |
| `FLEX-P3` | P2 | S | reciprocal + one Newton-Raphson step |
| `FLEX-P4` | P2 | S | tanh-approximate GELU as an opt-in `Gelu` approximation mode |
| `FLEX-PL5` | P2 | S | 2D adaptive and global average pooling |
| `FLEX-PL6` | P2 | S | bf16/f16 |
| `FLEX-R5` | P2 | S | f16/bf16 `sum_dim` |
| `FLEX-R6` | P2 | S | `max`/`min`/`argmax` thresholds |
| `FLEX-RD1` | P2 | S | parallelize over `outer` above the threshold and use uninitialized output (FLEX-T1); prefer an `expand` (stride-0 view) plus a single contiguous copy when the consumer ne |
| `FLEX-S1` | P2 | S | add `StridedRuns` that yields `(start, len)` for the innermost contiguous run, and move the remaining `StridedIter` callers (`scalar_op_typed`, `binary_op_typed` fallback |
| `FLEX-SL3` | P2 | S | use `SmallVec` |
| `FLEX-T6` | P2 | M | SIMD 8x8 / 16x16 in-register transpose for `copy_2d_tiled` |
| `FLEX-T7` | P2 | S | `filled_typed` |
| `FLEX-U6` | P2 | S | `float_predicate` |
| `FLEX-UN1` | P2 | S | build the view with strides (unfold is a strided view) instead of copying |
| `FLEX-X1` | P2 | S | `SmallVec` for `new_strides` and `broadcast_shape` results, together with FLEX-T4 |
| `FLEX-Z3` | P2 | S | handle negative strides |
| `NN-ACT2` | P2 | S | `silu_backward` |
| `NN-ENC1` | P2 | S | `dropout_add` composition |
| `NN-L2` | P2 | S | MSE and BCE in fewer passes |
| `NN-N2` | P2 | S | batch-norm running statistics in one op |
| `NN-N3` | P2 | M | native `group_norm` / `instance_norm` ops |
| `NN-RNN1` | P2 | L | hoist and fuse |
| `OPT-ADAM3` | P2 | S | compute the bias-correction scalars once per step |
| `OPT-CLIP3` | P2 | S | `clip_by_value` should be one `clamp(-t, t)` |
| `OPT-CLIP4` | P2 | S | `clip_by_norm` |
| `OPT-GRAD1` | P2 | S | replace the `Vec<ParamId>` filter with a `HashSet<ParamId>` |
| `OPT-OTHER1` | P2 | M | after OPT-ADAM1 lands, port Lion and RMSprop to a fused hook |
| `OPT-SGD2` | P2 | S | avoid `grad.clone()` in `Momentum::transform` |
| `OPT-STEP2` | P2 | S | avoid `name.to_string()` in `enter_module` |
| `TRAIN-IO1` | P2 | S | wrap the file in `BufWriter` |
| `TRAIN-L2` | P2 | S | borrow instead of clone |
| `TRAIN-M2` | P2 | S | a metric interval |
| `TRAIN-M3` | P2 | S | avoid `one_hot` for the common binary and single-label case |
| `TRAIN-Q1` | P2 | S | decouple the metrics queue from step latency |
| `AUTODIFF-C5` | P3 | S | construct retro-forward state lazily |
| `AUTODIFF-X1` | P3 | L | run independent same-depth steps concurrently |
| `NN-E2` | P3 | S | document the instrumentation cost |

