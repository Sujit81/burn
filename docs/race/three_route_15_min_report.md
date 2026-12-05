# Three-route TinyStories CPU comparison

Experimental RACE ran first, then Burn Exact, then supplied native PaperRatio. Each used a 900-second wall budget including setup and a five-second final-save reserve. Validation ran afterward using the same portable Flex evaluator.

## Shared configuration

- AMD EPYC 9V45 96-Core Processor with four effective vCPUs, 32 GiB cgroup memory, and Flex FP32 release. Each run used three Rayon workers, with the two peers polling when idle.
- One million pinned TinyStories training stories. The runs consumed different lengths of the same seeded prefix. The prepared corpus had a maximum story width of 1,496 targets.
- Context and vocabulary 4,096 and 4,096, 2 layers, width 64, 4 heads, head width 16, FFN width 128.
- Batch 8, bucket pool 256, prefetch 2, AdamW with peak LR 0.003 and 100 warm-up updates, data/weight/plane seeds 29/42/99.
- SIMD, direct RoPE, native RMSNorm, and chunked vocabulary loss compiled for all routes. Tiled softmax applies to Exact. The two PaperRatio routes select their own attention kernels. The decoder uses GELU.
- Held-out validation uses 2,443,888 next-token targets. Accuracy is the fraction of targets with the correct top-1 prediction.

## Final checkpoints at the wall cap

| Metric | Experimental RACE | Burn Exact | Burn native PaperRatio |
|---|---:|---:|---:|
| Wall seconds | 895.70 | 895.39 | 895.64 |
| Training loop seconds | 887.25 | 889.01 | 889.78 |
| Optimizer updates | 12,929 | 10,627 | 13,194 |
| Stories consumed | 103,432 | 85,016 | 105,552 |
| Supervised targets | 23,824,359 | 19,575,446 | 24,311,361 |
| Padding | 5.13% | 5.10% | 5.14% |
| Targets per wall second | 26,599 | 21,863 | 27,144 |
| Targets per training-loop second | 26,852 | 22,019 | 27,323 |
| Targets per CPU second | 9,139 | 7,462 | 9,315 |
| CPU seconds | 2,606.8 | 2,623.5 | 2,609.8 |
| Average busy cores, whole process | 2.91 | 2.93 | 2.91 |
| Average busy training cores | 2.93 | 2.94 | 2.93 |
| Peak sampled RSS, MiB | 1,525.9 | 1,479.7 | 1,530.3 |
| Peak process threads | 5 | 5 | 5 |
| Shared trainable parameters | 590,144 | 590,144 | 590,144 |
| Route trainable parameters | 2 | 0 | 2 |
| Route frozen parameters | 288 | 0 | 288 |
| Loading and setup, s | 7.80 | 6.02 | 5.26 |
| Batch receipt wait, s | 0.434 | 0.275 | 0.347 |
| Checkpoint writes, s | 1.60 | 1.20 | 1.47 |
| Producer collation, s | 0.96 | 0.56 | 0.71 |
| Producer queue backpressure, s | 886.27 | 888.44 | 889.07 |
| Major page faults | 0 | 1 | 1 |
| Minor page faults | 7,116,071 | 797,865 | 6,067,704 |
| Cgroup OOM kills | 0 | 0 | 0 |
| Cgroup throttled periods | 0 | 3 | 0 |
| Projected million-story epoch, h | 2.41 | 2.93 | 2.36 |
| Median update, ms | 57.11 | 62.89 | 56.29 |
| P95 update, ms | 141.34 | 204.01 | 139.48 |
| Training NLL | 3.2222 | 3.0641 | 3.2162 |
| Last 100 updates NLL | 2.9222 | 2.7643 | 2.9217 |
| Validation accuracy | 38.408% | 41.622% | 38.782% |
| Validation NLL | 2.9249 | 2.7641 | 2.9089 |
| Validation perplexity | 18.632 | 15.864 | 18.337 |
| Validation correct targets | 938,657 | 1,017,195 | 947,787 |
| Validation scoring seconds | 94.39 | 89.28 | 93.65 |

## Matched checkpoint at update 10,496

All routes began with identical shared weights and consumed the same windows, LR schedule and 19,338,761 supervised targets through this checkpoint.

| Metric | Experimental RACE | Burn Exact | Burn native PaperRatio |
|---|---:|---:|---:|
| Training NLL | 3.2856 | 3.0677 | 3.2856 |
| Validation accuracy | 38.051% | 41.649% | 38.051% |
| Validation NLL | 2.9628 | 2.7691 | 2.9628 |
| Validation perplexity | 19.353 | 15.944 | 19.353 |

## Held-out story cases

Every case contains 160 distinct held-out stories. Each cell reports top-1 accuracy, mean NLL, and perplexity in that order. The case sets are disjoint and the labels follow the frozen lexical rules.

### Final checkpoints

| Story case | Targets | Experimental RACE | Burn Exact | Burn native PaperRatio |
|---|---:|---:|---:|---:|
| Short stories | 19,288 | 43.89% / 2.636 / 13.96 | 45.26% / 2.561 / 12.95 | 44.35% / 2.616 / 13.68 |
| Longer stories | 85,082 | 33.85% / 3.121 / 22.67 | 41.21% / 2.731 / 15.35 | 34.46% / 3.088 / 21.93 |
| Dialogue | 33,783 | 39.45% / 2.849 / 17.27 | 42.20% / 2.731 / 15.35 | 39.71% / 2.846 / 17.21 |
| Everyday settings | 35,543 | 37.05% / 3.029 / 20.67 | 39.85% / 2.901 / 18.19 | 37.52% / 3.010 / 20.29 |
| Animal stories | 32,873 | 39.91% / 2.837 / 17.06 | 42.42% / 2.727 / 15.28 | 40.55% / 2.824 / 16.84 |
| Fantasy and magic | 36,093 | 37.06% / 3.043 / 20.97 | 39.59% / 2.926 / 18.64 | 37.36% / 3.035 / 20.81 |
| Friendship and feelings | 34,144 | 39.27% / 2.864 / 17.54 | 42.21% / 2.727 / 15.28 | 39.59% / 2.841 / 17.14 |
| Cause and consequence | 31,927 | 39.54% / 2.871 / 17.66 | 41.60% / 2.778 / 16.08 | 39.85% / 2.868 / 17.60 |

### Matched checkpoints

| Story case | Targets | Experimental RACE | Burn Exact | Burn native PaperRatio |
|---|---:|---:|---:|---:|
| Short stories | 19,288 | 43.90% / 2.660 / 14.30 | 45.44% / 2.562 / 12.96 | 43.90% / 2.660 / 14.30 |
| Longer stories | 85,082 | 33.77% / 3.142 / 23.15 | 40.96% / 2.738 / 15.45 | 33.77% / 3.142 / 23.15 |
| Dialogue | 33,783 | 38.92% / 2.898 / 18.14 | 41.75% / 2.742 / 15.52 | 38.92% / 2.898 / 18.14 |
| Everyday settings | 35,543 | 36.29% / 3.074 / 21.64 | 39.66% / 2.907 / 18.30 | 36.29% / 3.074 / 21.64 |
| Animal stories | 32,873 | 39.44% / 2.882 / 17.85 | 42.18% / 2.731 / 15.35 | 39.44% / 2.882 / 17.85 |
| Fantasy and magic | 36,093 | 36.72% / 3.090 / 21.97 | 39.63% / 2.933 / 18.78 | 36.72% / 3.090 / 21.97 |
| Friendship and feelings | 34,144 | 38.73% / 2.906 / 18.29 | 42.27% / 2.731 / 15.35 | 38.73% / 2.906 / 18.29 |
| Cause and consequence | 31,927 | 39.16% / 2.919 / 18.52 | 41.89% / 2.781 / 16.13 | 39.16% / 2.919 / 18.52 |

[Story scoring protocol](evidence/RACEI30/STORY_SCORE_PROTOCOL.yaml) · [Case measurements](evidence/RACEI30/STORY_SCORE_RESULTS.yaml)

## Interpretation

Burn native PaperRatio completed the most useful targets per wall second, 24.2% above Burn Exact and 2.1% above experimental RACE in this run. Burn Exact led aggregate accuracy and all eight story cases at both checkpoint sets. Its largest final advantage was on longer stories at 41.21%, against 33.85% for experimental RACE and 34.46% for supplied native PaperRatio.

The two PaperRatio routes produced identical aggregate validation accuracy, NLL and perplexity at matched work. The faster supplied path completed more updates under the time cap.

The final checkpoints compare what each route achieved in the same time budget. The matched checkpoint compares quality after the same supervised work. The preceding full-corpus calibration projected 6.36 hours for composed RACE and 5.74 hours for Exact. The current projections are 2.41 hours for experimental RACE, 2.93 hours for Exact and 2.36 hours for supplied native PaperRatio. These estimates extrapolate the observed story rate to one million stories and exclude validation.

Producer collation and queue-send timings overlap the training loop. They describe producer work and backpressure and are recorded separately from consumer batch receipt wait.

Busy-core estimates include the CPU time spent polling for work. Targets per wall second and per CPU second measure useful throughput under that worker policy.

The SIMD release checks excluded the pre-existing one-ULP RepoBucketMean assertion tracked in RACEDEF106. The three trial routes passed the selected checks. The full scored campaign stays deferred.

[Compact measurements](evidence/RACEI30/THREE_WAY_RESULTS.yaml) · [Full-corpus CPU precheck](evidence/RACEI30/FULL_CORPUS_CPU_PREFIX.yaml)
