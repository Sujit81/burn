# Inference pack replay for the 8,096-position RACE checkpoint

The step-410 experimental RACE export was evaluated on the full official TinyStories validation split and the same eight fixed 160-story cohorts as I30. Both score sets use the same portable Flex FP32 scorer, three Rayon threads, and length-aware batches of eight. The longest held-out story contained 1,118 targets.

Each score cell shows top-1 token accuracy, mean next-token NLL, and perplexity in that order.

| Validation set | Targets | Earlier RACE final | 8,096-run step 410 | Accuracy change, pp |
|---|---:|---:|---:|---:|
| Full validation | 2,443,888 | 38.41% / 2.9249 / 18.63 | 24.28% / 3.8721 / 48.04 | -14.13 |
| Short stories | 19,288 | 43.89% / 2.6359 / 13.96 | 24.76% / 3.7921 / 44.35 | -19.13 |
| Longer stories | 85,082 | 33.85% / 3.1212 / 22.67 | 25.90% / 3.6930 / 40.16 | -7.95 |
| Dialogue | 33,783 | 39.45% / 2.8492 / 17.27 | 24.14% / 3.8920 / 49.01 | -15.31 |
| Everyday settings | 35,543 | 37.05% / 3.0286 / 20.67 | 23.87% / 3.9920 / 54.16 | -13.18 |
| Animal stories | 32,873 | 39.91% / 2.8370 / 17.06 | 24.00% / 3.8912 / 48.97 | -15.91 |
| Fantasy and magic | 36,093 | 37.06% / 3.0430 / 20.97 | 23.12% / 4.0134 / 55.33 | -13.94 |
| Friendship and feelings | 34,144 | 39.27% / 2.8643 / 17.54 | 24.78% / 3.8436 / 46.69 | -14.50 |
| Cause and consequence | 31,927 | 39.54% / 2.8712 / 17.66 | 23.46% / 3.8991 / 49.36 | -16.08 |

The full validation pass took 97.71 seconds and averaged 1.50 busy CPU cores. Peak sampled evaluator RSS was 395.2 MiB.

The original individual-story run committed 12,929 optimizer updates over 23,824,359 targets. The packed 8,096-position run committed 410 updates over 26,554,880 targets. The scores compare the two resulting checkpoints on identical inputs. Both training sequence layout and optimizer update count changed between them.

[Inference measurements](evidence/RACEI32/INFERENCE_PACK_RESULTS.yaml) · [Prior score pack](three_route_15_min_report.md) · [8,096-position training run](race_8096_15_min_report.md)
