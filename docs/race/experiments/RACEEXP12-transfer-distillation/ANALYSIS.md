# RACEEXP12 analysis

## 2026-12-05 · Plan registered

An Exact-trained trunk or teacher signal may help RACE recover quality under the same student attention equation.

A transfer-only gain and a teacher gain are separate findings. Advance only if the relevant comparison remains competitive with teacher costs accounted for.

## 2026-12-06 · Frozen reciprocal readout result

RACEI55 scored all four two-layer attention schedules on both archived trunks at four matched checkpoints and three seeds. Each cell used the same 4,754 next-token targets in 16 validation stories. Within each matched pair both recipients used the same saved P3/L3 planes and theta for every sketch layer. All 384 native-forward and 192 fixed-schedule initialization checks matched logits bitwise. [Registration](FROZEN_TRANSFER_REGISTRATION.yaml) · [Structured results](evidence/FROZEN_TRANSFER_RESULTS.yaml)

| Step 1,024 recipient | Exact / Exact | Exact / P3/L3 | P3/L3 / Exact | P3/L3 / P3/L3 |
| --- | ---: | ---: | ---: | ---: |
| Exact-trained | 3.5270 | 4.0711 | 3.6577 | 4.2253 |
| P3/L3-trained | 4.7523 | 4.1354 | 5.0855 | 3.7690 |

At the same fully bounded P3/L3 schedule, the Exact recipient had **0.45634 higher NLL** than the scratch P3/L3 recipient. This result held in every seed and width band. The corresponding difference was zero at initialization, 0.01404 at step 100, and 0.13256 at step 256. The native-route gap reached 0.24196 at step 1,024. Swapping only the last layer disrupted each recipient more than swapping only the first. The learned trunks and their native readouts became less interchangeable during training. The across-step comparison includes the saved changes in P3/L3 theta.

The fixed, no-adaptation substitution missed all four preregistered criteria. That closes immediate frozen transfer as tested. Adaptation, a transfer-only training run, and teacher supervision remain separate experiments. Mixed schedules contain an Exact layer. The validation stories were fresh for the substitution, with prior aggregate coverage in the full official validation split.

The three-worker CPU probe completed 456,384 arm-target scores in 17.735 s wall time and 22.268 CPU s with 86.50 MiB peak RSS. Both reference probes replayed byte for byte. These figures cover the diagnostic process. [Integration receipt](../../evidence/RACEI55/RACEI55-I1-569af4edf8f0.yaml)

[Plan](PLAN.md) · [Evidence](evidence/README.md) · [Results index](../RESULTS.yaml)
