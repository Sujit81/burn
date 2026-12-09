# TinyStories → Tokenizer → GPU Training → Inference: End-to-End

Two codebases, one pipeline:

- **`llm_free`** (`~/python/llm_free`, branch `dev/rust_llm`) — the downstream consumer: full data → train → eval → generate pipeline with `blm`, switchable CPU/GPU Burn backends.
- **`burn` fork** (`~/python/burn-dev-01-race`, branch `dev/02_devin_gpu_fixes`) — the backend: `burn-cubecl` fused attention, chunked cross-entropy, `burn-cuda` runtime, plus `examples/race-language-model`.

Everything below is a verified command; flags marked `[GPU]` need an accelerator.

---

## 1. Data: HuggingFace TinyStories → parquet

`blm prepare` reads a parquet with exactly two columns: `text` (string) and `grade` (int64, 1–10 — used for stratified splits and generation conditioning). Export TinyStories in that schema:

```sh
pip install datasets pyarrow
python3 - <<'EOF'
from datasets import load_dataset
import pandas as pd
ds = load_dataset("roneneldan/TinyStories")["train"]
df = pd.DataFrame({"text": ds["text"], "grade": [5]*len(ds)})  # grade 5 = unlabeled
df.to_parquet("data/train.parquet", index=False)
EOF
```

For the committed llm_free corpus this file already exists (10k K-10 science docs); for TinyStories you create it as above. Rows are treated as independent documents.

## 2. Build `blm`

```sh
cd ~/python/llm_free
cargo build --release -p blm-cli                            # CPU (flex, default, ~5–15 min)
# GPU build — pick ONE backend; each enables fusion + autotune + persisted tune results:
cargo build --release -p blm-cli --no-default-features --features cuda,mimalloc   # NVIDIA [GPU]
# alternates: rocm | metal | vulkan | wgpu ,mimalloc
alias blm=./target/release/blm
```

`--threads N` (global, default all cores) sizes the rayon pool. `RUST_LOG=info|debug|warn` controls logging; `BLM_TRACE=<dir>` writes a Perfetto timeline.

## 3. Prepare: splits → tokenizer → shards

`blm prepare --config configs/data.toml` runs all three steps idempotently:

```toml
parquet = "data/train.parquet"
splits = "data/splits.json"
tokenizer = "data/tokenizer.json"
shards_dir = "runs/data"
[split]          seed = 20261127, val_fraction = 0.05, test_fraction = 0.05
[tokenizer_settings]  vocab_size = 8192, min_frequency = 2
```

Individual commands (each is a switchable step):

```sh
blm split    --parquet data/train.parquet --out data/splits.json --seed 20261127 --val 0.05 --test 0.05
blm leakage  --parquet data/train.parquet --splits data/splits.json --out runs/leakage.json --n 13 --threshold 0.5
blm tok-train --parquet data/train.parquet --splits data/splits.json --vocab 8192 --min-frequency 2 --out data/tokenizer.json
blm tok-compare --parquet data/train.parquet --splits data/splits.json --vocabs 4096,8192,16384 --out-dir runs/tok --report runs/tok/report.json
blm shards   --parquet data/train.parquet --splits data/splits.json --tokenizer data/tokenizer.json --out runs/data
```

The tokenizer is a BPE (HuggingFace `tokenizers` 0.23.2, fancy-regex) trained **only on the train split**; `tokenizer.meta.json` records the corpus fingerprint. `blm prepare` refuses stale artifacts.

## 4. Train

```sh
blm train --config configs/train/quickstart.toml            # smoke
blm train --config configs/train/s.toml --device cuda       # 13.8M model [GPU]
blm train --config configs/train/tinystories-40m-muon.toml --device cuda [GPU]
```

Devices: `flex` (default), `cuda`, `cuda:1`, `rocm`, `metal`, `vulkan`, `wgpu`.

Full config surface (all keys overridable via repeated `--set section.key=value`; `--print-config` dumps the resolved TOML):

```toml
name / shards_dir / out_dir / seed
[model]      preset = "xs|s|m" (5.3M/13.8M/29.5M @ vocab 8192, ctx 512) | context | dropout | document_mask
             precision = "bf16" | gradient_checkpointing = true        # GPU memory knobs
[optim]      optimizer = "adamw|muon" | lr | warmup_steps | weight_decay | grad_clip
             schedule = "cosine|wsd" | decay_fraction | decay_shape | clip = "per-group|global"
[schedule]   max_steps | batch_size | grad_accum | log_every | eval_every | eval_max_blocks
             eval_batch_size | checkpoint_every | keep_checkpoints | early_stopping_patience
             prefetch = 2          # background batch prefetch
             loss_chunk_tokens = 512   # head+loss chunked over tokens — pairs with burn's forward_chunked
[stability]  on_nonfinite = "rollback|stop" | spike_factor | max_rollbacks | z_loss
```

### CPU kernel switches (`KernelFlags` on `train`/`bench`/`sweep`; off by default, config-settable, flag wins)

| Flag | Config key | Kernel |
|---|---|---|
| `--head-loss fused\|amx\|burn\|auto` | `schedule.head_loss` | K1 fused head+CE (fused); K4 AMX bf16 tiles |
| `--lean-body` | `schedule.lean_body` | K2 RoPE `flip` + sliced q/k/v/gate/up, fewer copies |
| `--fused-attention` | `schedule.fused_attention` | K5 causal attention, masked half never computed, GQA shared |
| `--fused-norm-swiglu` | `schedule.fused_norm_swiglu` | K6 one-pass RMSNorm + SwiGLU fwd/bwd |

These are **CPU-only** kernels (`flex` f32); on CubeCL backends Burn's fusion+autotune covers the same ops — see §7.

Training controls: `--resume`, `--stop-after N`, `--peak-tflops 989` (adds `mfu_pct`, e.g. H100 bf16), Ctrl-C checkpoints cleanly. Outputs: `runs/train/<name>/` with `config.json`, `train.log`, `metrics.jsonl`, `checkpoints/best|latest`.

```sh
blm bench --config configs/train/xs.toml --device cuda --profile [GPU]     # throughput/memory, phase timing
blm bench --config ... --batch-size 32 --grad-accum 4 --set optim.lr=3e-4  # sizing probe
blm sweep --base configs/train/xs.toml --spec configs/sweep/c2-xs.toml --device cuda --dry-run [GPU]
```

## 5. Evaluate

```sh
blm eval    --run runs/train/c-s --device cuda [GPU]                    # --which best|latest --split val|test
            # --allow-test --max-blocks N --batch 16 --quantize q8 --quantize-embedding
blm ngram   --shards runs/data --tokenizer data/tokenizer.json --orders 1,2,5 --out runs/ngram.json
blm complete --run runs/train/c-s --n 20 --prompt-tokens 64 --new-tokens 48 --baseline-order 5 --out runs/complete
blm suite   --run runs/train/c-s --device cuda --out-dir experiments/C5/c-s [GPU]
blm dashboard runs/train --port 8080                                    # or --out charts.html
```

## 6. Inference

```sh
blm generate --run runs/train/c-s --device cuda --grade 5 [GPU] \
    --prompt "Once upon a time" --max-tokens 120 --temperature 0.8 \
    --top-k 50 --top-p 0.95 --repetition-penalty 1.1 --stream
```

All sampler switches (`GenSettings`): `--greedy`, `--min-tokens`, `--max-length`, `--max-time`, `--stop TEXT` (repeatable), `--ignore-eos`, `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--typical-p`, `--repetition- / --presence- / --frequency-penalty`, `--repeat-last-n`, `--no-repeat-ngram`, `--seed`, `--samples`, `--beams`, `--prompt-file` (JSONL via `--format jsonl`), `--no-cache` (recompute vs KV cache), `--quantize q8|q8-block32|q4-block32`, `--quantize-embedding`.

```sh
blm bench-generate --run runs/train/c-s --device cuda --tokens 120 --repeats 5 --long-context 4096 [GPU]
blm serve --run runs/train/c-s --device cuda --host 127.0.0.1 --port 8081 --workers 4 --quantize q8 [GPU]
# → HTTP streaming + browser page at http://127.0.0.1:8081
```

---

## 7. GPU kernels this fork adds (burn-dev-01-race)

On `--device cuda|rocm|wgpu`, `blm` goes through `burn-cubecl`; the fixes on `dev/02_devin_gpu_fixes` are exercised automatically:

- **Fused attention** (`kernel/attention`, cubek tile DSL): `MhaOutput` forward calls `module::attention` → `attention()` → cubek fused op when `forward_serves` admits it (dtype f16/bf16/f32, even head group, u32 counters) else decomposed fallback — `attention_autotune` now returns `Option` and declines to fallback instead of panicking (GPUFX-03). Service-stamped KV-cache entries prevent cross-client collisions (GPUFX-02); `kept_lengths` caches the per-call lengths fill (GPUFX-05); `#[cfg(not(autotune))]` warns once on permanent fallback (GPUFX-06).
- **MHA fused path**: `MultiHeadAttention::forward_context` → `attend_context` uses the fused op when you don't need attention weights (GPUFX-04).
- **Chunked CE** (`burn-nn::loss::CrossEntropyLoss::forward_chunked`): bounds activation memory; on autodiff devices uses recompute-per-chunk gradient injection — one `[b,vocab]` tape entry (GPUFX-01). Pair with `schedule.loss_chunk_tokens` in configs.
- Burn features `fusion`+`autotune`+`persistence` are already on in the GPU feature sets above — kernel plans persist in `~/.cache/burn` between runs.

## 8. race-language-model (in-repo GPU example)

```sh
cd ~/python/burn-dev-01-race/examples/race-language-model
# data: JSONL docs + a fixed-vocab tokenizer JSON → deterministic artifacts
cargo run --features native-cubecl-cuda -- prepare-data [GPU] \
    --input tinystories.jsonl --tokenizer tok.json --output data/tiny --window 512
# TinyStories trial runner (route through our kernels):
cargo run --release --example tinystories-trial \
    --features tinystories-trial,native-cubecl-cuda -- [GPU] \
    --route burn-exact --config <RunConfig.toml> --data data/tiny --output runs/trial \
    --seconds 900 --max-updates N --snapshot-every 256 --export-initial \
    --data-seed 1 --weight-seed 1 --plane-seed 1 --final-save-seconds 60 \
    --resume-snapshot <path> --optimizer <TrialOptimizer> --worker-wait <WorkerWait>
# inference on the CUDA backend:
cargo run --features native-cubecl-cuda -- generate-cuda --model runs/trial --prompt "..." [GPU]
```

`--route` values: `experimental-paper-ratio`, `burn-exact`, `burn-native-paper-ratio` (+ `experimental-key-norm-gate-v1`, `experimental-double-beta-v1` behind features). The `burn-exact`/`burn-native-*` routes on `native-cubecl-cuda` exercise the `burn-cubecl` attention/CE paths above — the host-verified side of GPUFX-01…09. Hardware-gated acceptance (RACEDEF054/060/061/075) still needs a real GPU.

## 9. Minimal GPU session (cheat sheet)

```sh
# llm_free, NVIDIA GPU present:
cargo build --release -p blm-cli --no-default-features --features cuda,mimalloc
blm prepare                                          # 3.1: splits+tokenizer+shards
blm bench --config configs/train/xs.toml --device cuda --profile
blm train --config configs/train/s.toml --device cuda --set name=tiny-s-cuda
blm eval --run runs/train/tiny-s-cuda --device cuda
blm generate --run runs/train/tiny-s-cuda --device cuda --grade 5 \
    --prompt "The little robot" --temperature 0.8 --top-p 0.95 --stream
```
