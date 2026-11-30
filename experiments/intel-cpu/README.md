# Intel CPU experiments

Measurement tools for CPU training on Intel hardware. They live in their own Cargo workspace, so
they do not change the root `Cargo.lock` and are never built with the Burn workspace.

| Crate        | What it measures                                                                                                                                      |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `intelbench` | `burn-flex` matmul (f32, bf16, f16), elementwise ops, bias add, fused vs decomposed softmax and layer norm, and conv2d forward vs the default backward. |
| `trainbench` | A frozen-config GPT training benchmark on TinyStories: per-phase step timings, loss curve, per-layer profile and per-op timings. See its README. |
| `amxproto`   | An AMX-BF16 GEMM written with inline asm on stable Rust. It checks that AMX is reachable and what one core can reach.                                  |

## Documents

- `CPU_TRAINING_PERF_REVIEW.md`: file-by-file review of CPU training performance in `burn-flex`,
  `burn-autodiff`, `burn-nn`, `burn-optim`, `burn-train` and `burn-core`. Each proposed change has an
  ID such as `FLEX-B1 (P0, S)`.
- `cpu_training_perf_tracker.csv`: one row per change ID in the review, with priority, size, wave,
  files, dependencies, and empty status, owner and measurement columns. The review is the source of
  truth for what each change means.

## Run

Seed the lockfile from the repository so dependency versions match Burn, then run from this folder:

```sh
cp ../../Cargo.lock .
cargo run --release -p intelbench                     # default build
CARGO_TARGET_DIR=target-v4 \
  cargo run --release -p intelbench --features x86-v4 # AVX-512 gemm and SIMD kernels
cargo run --release -p amxproto                       # needs Sapphire Rapids or newer, Linux 5.16+
```

Set `RAYON_NUM_THREADS` to the physical core count (one thread per core, P-cores only on hybrid
chips) and pin the process with `taskset` or `numactl` for repeatable numbers. Timings are medians
over a few runs; expect up to roughly ±30% run-to-run on a shared or virtualized host.

## Limits

- `amxproto` is a feasibility check, not a kernel. It packs B on every call, does not tune tile
  blocking, and runs on one core. Peak and GEMM figures are not comparable with the `intelbench`
  multi-threaded numbers.
- AMX tile use needs the per-process permission that `amxproto` requests with `arch_prctl`. Without
  it the first tile instruction raises `SIGILL`.
- Tested with Rust 1.97 stable on x86_64 Linux. `amxproto` prints a message and exits elsewhere.
