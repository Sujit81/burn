# Muon versus AdamW on experimental RACE at 8,096 positions

Both runs used the same packed TinyStories manifest, seeded initial weights, batch of eight full-width sequences, three Rayon workers with idle polling, and a 900-second CPU wall budget. The warm-up was 100 updates with a peak base learning rate of 0.003. Burn Muon used MatchRmsAdamW, momentum 0.95 with Nesterov, five Newton–Schulz steps and decay 0.0001 on the 12 hidden matrices. AdamW updated the other trainable parameters.

| Training metric | AdamW | Muon + AdamW |
|---|---:|---:|
| Optimizer updates | 410 | 410 |
| Supervised targets | 26,554,880 | 26,554,880 |
| Wall seconds | 895.80 | 896.68 |
| Checkpoint I/O, s | 0.104 | 0.056 |
| CPU seconds | 2,608.5 | 2,615.5 |
| Targets per wall second | 29,644 | 29,615 |
| Training-loop targets per second | 29,790 | 29,760 |
| Median update, ms | 2,160.0 | 2,165.3 |
| Busy CPU cores while training | 2.92 | 2.93 |
| Peak sampled RSS, MiB | 1,901.0 | 1,939.0 |
| Child RSS high-water, MiB | 1,916.6 | 1,948.1 |
| Training NLL | 4.6394 | 4.7887 |
| Last 100 updates NLL | 3.8115 | 3.7797 |

The ordered data and LR match across the first 410 updates. The AdamW trial wrote resumable snapshots. The Muon trial wrote verified model-only exports, which changes the snapshot overhead counted in the wall budget.

## Final checkpoints on the same inference pack

Each score shows top-1 accuracy, NLL and perplexity.

| Validation set | AdamW | Muon + AdamW | Accuracy change, pp |
|---|---:|---:|---:|
| Full validation | 24.28% / 3.8721 / 48.04 | 25.55% / 3.8251 / 45.84 | +1.27 |
| Short stories | 24.76% / 3.7921 / 44.35 | 27.63% / 3.7560 / 42.78 | +2.87 |
| Longer stories | 25.90% / 3.6930 / 40.16 | 26.40% / 3.6480 / 38.40 | +0.50 |
| Dialogue | 24.14% / 3.8920 / 49.01 | 25.41% / 3.8436 / 46.69 | +1.27 |
| Everyday settings | 23.87% / 3.9920 / 54.16 | 24.78% / 3.9424 / 51.54 | +0.90 |
| Animal stories | 24.00% / 3.8912 / 48.97 | 25.22% / 3.8473 / 46.87 | +1.23 |
| Fantasy and magic | 23.12% / 4.0134 / 55.33 | 23.91% / 3.9728 / 53.13 | +0.79 |
| Friendship and feelings | 24.78% / 3.8436 / 46.69 | 25.87% / 3.8001 / 44.71 | +1.10 |
| Cause and consequence | 23.46% / 3.8991 / 49.36 | 25.14% / 3.8545 / 47.20 | +1.68 |

## Equal work at step 256

Both checkpoints had consumed the same 16,580,608 training targets.

| Full validation | AdamW | Muon + AdamW |
|---|---:|---:|
| Accuracy / NLL / perplexity | 23.70% / 4.0313 / 56.34 | 23.44% / 4.0264 / 56.06 |

The evaluation pack uses the original held-out story lengths, with a maximum of 1,118 targets. The results compare this Muon configuration with the existing AdamW run.

[Run measurements](evidence/RACEI33/MUON_COMPARISON.yaml) · [AdamW trial](race_8096_15_min_report.md)

[Ten generated text examples](race_8096_muon_text_examples.md)
