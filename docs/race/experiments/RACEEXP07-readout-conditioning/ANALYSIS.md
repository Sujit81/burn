# RACEEXP07 analysis

## 2026-12-05 · Plan registered

Small mass, cancellation or a shared equation difference can affect context and gradients independently of sketch capacity.

File and isolate a reproduced correctness defect before reading quality. Admit a new equation only with evidence of better loss and valid cache semantics.

## 2026-12-06 · Archived masked B8 and cancellation result

RACEI54 replayed the exact step-257 experimental PaperRatio forward from the seed-A step-256 export. The batch had eight lanes at width 412, with 3,111 supervised targets and 185 padded positions. No optimizer update was performed. The observer preserved the ordinary hidden tensor and chunked NLL bit for bit. [Registration](MASKED_BATCH_REGISTRATION.yaml) · [Structured results](evidence/MASKED_BATCH_RESULTS.yaml)

| Comparison | Maximum discrepancy | Registered bound |
| --- | ---: | ---: |
| FP32 saved slot mass | `1.123e-6` scaled | `6e-5` |
| FP32 saved signed weighted-value state | `1.179e-6` scaled by absolute contributions | `6e-5` |
| Sampled FP32 readout denominator | `2.893e-7` scaled | `6e-5` |
| Sampled predivision FP32 numerator | `2.557e-7` scaled by absolute contributions | `6e-5` |
| Actual FP32 context | `1.861e-7` scaled | `6e-5` |
| Independent FP64 direct and slot oracles | `1.578e-15` scaled | `1e-12` |
| Dense versus chunked NLL | `4.768e-7` nats per valid target | `2e-4` |
| Archived versus chunked NLL | `4.506e-8` nats per valid target | `2e-4` |

Both decoder layers matched the independent FP64 references across 1,664 block-start prefixes, 64 final states, and 496 sampled contexts. The saved tape replay provided the numerator and denominator directly from the shared kernel before division and reproduced the actual sampled contexts bitwise. Each layer returned exact zeros in all 740 masked head positions. The chunked NLL mean was `4.285226345`, versus `4.285225868` dense and `4.2852263` archived. [Integration receipt](../../evidence/RACEI54/RACEI54-I1-42cb73e1582f.yaml)

The signed-cancellation fixture produced FP64 context `[1.98682149e-8, 2/3]` and FP32 context `[0, 0.66666669]` at mass `9/8`, consistent with the expected rounding of the first channel. Changing masked NaNs to zeros and using one versus three Rayon workers preserved contexts, tape, and state bit for bit. The future-token perturbation preserved earlier sampled output. The bounded audit found no basis for a precision change on this path. The scope is one real masked batch and one constructed cancellation case. Trained quality, long masked contexts, CUDA, and gradients were outside this audit. [Structured evidence](evidence/MASKED_BATCH_RESULTS.yaml)

[Plan](PLAN.md) · [Evidence](evidence/README.md) · [Results index](../RESULTS.yaml)
