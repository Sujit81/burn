# trainbench

A frozen-config training benchmark for CPU work. It trains a small GPT on TinyStories with a fixed
config, seed, tokenizer and data split, and reports per-phase timings next to the loss curve. Run it
before and after a change: the loss shows whether the numbers moved, the timings whether the change
paid off.

## What is frozen

`configs/baseline-v1.json` fixes everything the result depends on, and its SHA-256 is stored in every
run. `compare` refuses runs whose config, data, tokenizer or thread count differ.

| Item      | Value                                                                                         |
| --------- | --------------------------------------------------------------------------------------------- |
| Data      | `TinyStories-valid.txt`, 19,447,282 bytes, SHA-256 `94e43181…38b4`; every 20th story is held out |
| Tokenizer | byte-level BPE, 4,096 tokens, trained once and stored as `tokenizer/tinystories-bpe4096.json`  |
| Model     | pre-norm GPT, 4 layers, `d_model` 256, 8 heads, `d_ff` 1024, context 256, dropout 0.1 (5.3 M parameters) |
| Training  | AdamW, lr 6e-4 with 15 warm-up steps and cosine decay, global-norm clip 1.0, batch 8, 150 steps, seed 42 |
| Threads   | 2 (the rayon pool must match; the run stops otherwise)                                        |

Windows are drawn with a SplitMix64 sampler, so batches do not depend on the machine. The first 5
steps are excluded from the timings. Debug builds are refused.

The Hugging Face host is not reachable from the environment this was built in, so the data comes from
a GitHub copy of the same file. Its SHA-256 equals the hash Hugging Face publishes for
`TinyStories-valid.txt`. The data directory is not committed; recreate it with the commands below.

## Run

```sh
cd experiments/intel-cpu
cp ../../Cargo.lock .                       # keep dependency versions equal to Burn's
export CARGO_TARGET_DIR=target RAYON_NUM_THREADS=2
cd trainbench

# once: data (put TinyStories-valid.txt anywhere; the hash is checked)
cargo run --release -p trainbench -- prepare --config configs/baseline-v1.json \
  --data-file /path/to/TinyStories-valid.txt \
  --tokenizer tokenizer/tinystories-bpe4096.json --out data

# three repeats of the default build, or of the AVX-512 build
scripts/run-repeats.sh my-change 3
scripts/run-repeats.sh my-change-v4 3 --features x86-v4

# compare against the stored baseline
target/release/trainbench compare \
  --base baselines/base-default-1 baselines/base-default-2 baselines/base-default-3 \
  --candidate runs/my-change-1 runs/my-change-2 runs/my-change-3
```

Use the build that matches the baseline: `base-default-*` for the default build and `base-v4-*` for
`--features x86-v4`. `burn-flex` now enables the AVX-512 kernels by default, so this crate lists the
features of `burn` explicitly to keep its default build AVX2-only, as the baseline was. The two builds differ in the last bits of the loss, so do not compare across
them.

`trainbench profile` times each layer's forward and backward at the real shapes, and `trainbench
ops` times single tensor operations. Use them to explain a change in the step time; they are not
part of the baseline.

## Baseline

2-core Intel Xeon (Sapphire Rapids, AVX-512 and AMX available), 2 rayon threads, commit `82988ba`,
three repeats each, medians:

| Metric                | Default build | `x86-v4` build |
| --------------------- | ------------- | -------------- |
| Step                  | 1,596 ms      | 1,394 ms       |
| Forward               | 838 ms        | 760 ms         |
| Backward              | 716 ms        | 587 ms         |
| Optimizer             | 42.7 ms       | 43.6 ms        |
| Throughput            | 1,283 tok/s   | 1,469 tok/s    |
| Run-to-run spread     | 3.7%          | 4.9%           |
| Train loss (last 10)  | 5.0248        | 5.0248         |
| Eval loss at step 150 | 4.9985        | 4.9985         |
| Peak RSS              | 660 MB        | 660 MB         |

Repeats of one build give a bit-identical loss curve. The two builds differ by under 1e-6 in loss,
from the order of AVX-512 accumulation.

Changes that alter the random stream (a different dropout mask, say) move the curve legitimately.
Judge them by the final eval loss against the seed spread: seeds 42, 43 and 44 end at 4.9985,
5.0121 and 4.9769, so a candidate inside 4.95 to 5.04 is not a regression.

`baselines/profile-*.md` hold the per-layer profile of the baseline commit.

## Results

Median step time of three runs, each change on top of the previous ones. The `x86-v4` column is the
build that has the AVX-512 gemm kernels, which Burn now enables by default.

| After                                          | Default build | `x86-v4` build | Eval loss |
| ---------------------------------------------- | ------------- | -------------- | --------- |
| Baseline                                       | 1,596 ms      | 1,394 ms       | 4.9985    |
| `perf(std)`: one sampler per random draw       | 1,376 ms      | 1,239 ms       | 4.9985    |
| `perf(flex)`: random tensors in parallel blocks | 1,279 ms      | 1,095 ms       | 5.0104    |

The first row of each build is bit-identical to the baseline loss curve. The last changes the
initial weights of tensors above 65,536 elements, so its loss differs from step 0; the final eval
loss stays inside the seed spread above.

The host drifts between sessions (the same baseline binary took 1,279 ms earlier and 1,310 ms
later), so the next changes were measured in one session, three interleaved runs per binary, default
build only:

| After                                                          | Step     | Optimizer | Eval loss |
| -------------------------------------------------------------- | -------- | --------- | --------- |
| Baseline (`020fb6a`)                                           | 1,310 ms | 45.7 ms   | 5.0104    |
| `perf(flex)` GELU, `perf(tensor)` fused dropout mask           | 1,248 ms | 45.7 ms   | 5.0104    |
| `perf(optim)` single-pass AdamW, `perf(autodiff)` layer norm   | 1,170 ms | 23.9 ms   | 5.0104    |
| `perf(flex)` unzeroed matmul output, `perf(autodiff)` reduction backward | 1,052 ms | 24.0 ms | 5.0104 |

The AdamW and layer norm changes were timed together, and every run of the last row (at most
1,193 ms) is faster than every baseline run (at least 1,268 ms). The optimizer phase is the cleanest
measure of AdamW alone. The profile puts the nine layer norms at 42 ms before and 21 to 27 ms after,
less than the step gain, so part of that gain is noise or lower allocation pressure. The fused
dropout mask gives no measurable step gain: the Bernoulli random stream is most of its cost, and a
cheaper stream would change every seeded mask. The loss curves differ by at most 1e-6.

The last row was timed in a later session against the row above it, three interleaved runs per
binary: 1,150, 1,153 and 1,141 ms before, 1,045, 1,052 and 1,110 ms after (-8.5% on the medians; the
pairs differ by 9%, 9% and 3%). Forward drops from 481 to 450 ms and backward from 644 to 588 ms, as
the profile of serial work predicts. Peak RSS rises by about 1% (574 to 581 MB). The loss curves are
bit-identical.

## Limits

- One 2-core machine. Changes that matter on many cores (parallel thresholds, batch scheduling) are
  checked for correctness here but cannot show their scaling.
- Timings come from a shared virtualized host: treat differences under about 5% as noise, which
  `compare` reports as "within noise".
- Data loading is a few microseconds per batch, from an in-memory token stream.
