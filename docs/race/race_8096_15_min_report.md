# Experimental RACE at 8,096 positions

The timed run used only experimental RACE with the retained FP32 Flex release trainer. Its 900-second wall budget included setup and a five-second final-save reserve. A separate preflight verified one full-width update before the timer started.

All committed batches contained eight sequences of 8,096 supervised positions with zero padding. The verified packed dataset contained 28,541 sequences and 231,067,936 targets. It was derived from the same one million pinned TinyStories training stories and tokenizer. Double newlines separate source stories inside a continuous causal context.

The run used the same 4,096-token vocabulary, two-layer width-64 decoder, four heads, GELU, learned P3/L3 PaperRatio, AdamW with peak LR 0.003 and 100 warm-up updates, and same seeds 29/42/99 as I30. Three Rayon workers ran on four effective vCPUs, with two peers polling when idle.

| Metric | Experimental RACE |
|---|---:|
| Measured wall time | 895.80 s |
| Training loop | 891.40 s |
| Setup | 4.22 s |
| Checkpoint writes | 0.10 s |
| Batch receipt wait | 0.031 s |
| Optimizer updates | 410 |
| Packed sequences consumed | 3,280 |
| Supervised targets | 26,554,880 |
| Targets per wall second | 29,644 |
| Targets per training-loop second | 29,790 |
| Targets per CPU second | 10,180 |
| Median update | 2,160.0 ms |
| Average busy cores during training | 2.92 |
| Average busy cores, whole process | 2.91 |
| Peak sampled process RSS | 1,901.0 MiB |
| Child RSS high-water mark | 1,916.6 MiB |
| Cgroup OOM kills | 0 |
| Training NLL | 4.6394 |
| Last 100 updates NLL | 3.8115 |

RSS is whole-process training memory, including loaded data and optimizer state. The experimental projection and readout guard admits 516.29 MiB of logical workspace per layer on the full batch against its 1 GiB configured budget. That guard describes layer allocations. In I30, experimental RACE peaked at 1,525.9 MiB sampled RSS with per-story windows up to 1,496 targets. This stress run peaked at 1,901.0 MiB sampled RSS, an increase of 375.1 MiB or 24.6%. The packed sequences change the workload and put every batch at full width.

The final snapshot was verified against the full committed trace, the model bundle, and optimizer restart.
[Run measurements](evidence/RACEI31/RUN_RESULTS.yaml) · [I30 comparison](three_route_15_min_report.md)
