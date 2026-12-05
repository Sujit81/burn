# RACEEXP01 analysis

## 2026-12-05 · Plan registered

Norm removal, the angular kernel and the finite soft sketch can produce different errors. Isolate them before choosing an architecture change.

Execution is pending. The entry below is the planned decision rule. Add dated interpretations, confounds, decisions and receipt links after each attempt.

Use the raw-to-cosine delta to nominate norm treatment, the cosine-to-angular delta to test the kernel family, the angular-to-hard delta to test sketch sampling and the hard-to-soft delta plus entropy/mass to test temperature. Freeze one supported training candidate or report insufficient evidence.

[Plan](PLAN.md) · [Evidence](evidence/README.md) · [Results index](../RESULTS.yaml)

## 2026-12-05 · Execution card opened

RACEI40/W076 opened after the reviewed runner was published as `f7da592a`.
The registered spec names three calibration captures and five measurement
captures, five core operators, exact model and row digests, and the CPU
runtime limits. The probe will use the unchanged source decoder for activation
capture. The alternative operators run on those fixed Q/K/V tensors. At
8,096, Exact is a numerical comparator on RACE-trained activations. This
design measures projected context agreement and support at selected rows.
It leaves any causal conclusion about model loss for future matched training.
[Input registration](INPUTS.md) · [Implementation tracker](../../IMPLEMENTATION_TRACKER.yaml)

## 2026-12-05 · Registered probe completed

The supervisor verified 8 input captures across 3 archived models. It used
3 disjoint development captures to fit one cosine gain per source, then
scored 5 measurement captures through all five arms. The result covers 320
layer–head–query observations, each with the same visible keys and values
across arms. The raw run took 5.94 seconds wall and 5.80 CPU seconds, with a
peak observed RSS of 956,628,992 bytes. No resource cutoff fired. The
maximum absolute FP64 versus source FP32 context difference was `2.06e-6`,
and the largest scaled bound ratio was `0.0222`. This was an admission and
numerical mechanism probe. [Verified measurements](evidence/RUN_RESULTS.yaml)

### Adjacent operator changes

Each cell is the mean Euclidean context distance between the two adjacent
arms over rows where both have a defined output. Each capture has 64
layer–head–query rows. Hard collisions sometimes yield no normalized
context. Counts in the final column show how many rows were comparable for
the two edges involving hard collisions.

| Source, input | Raw → cosine | Cosine → angular | Angular → hard | Hard → soft | Hard-supported rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| I30 Exact, validation 1,118 | 0.713 | 0.475 | 0.434 | 0.204 | 58/64 |
| I30 RACE, validation 1,118 | 2.667 | 0.366 | 0.768 | 0.419 | 53/64 |
| I30 Exact, training fixture 4,096 | 0.704 | 0.366 | 0.423 | 0.222 | 57/64 |
| I30 RACE, training fixture 4,096 | 2.406 | 0.296 | 0.665 | 0.372 | 55/64 |
| I31 RACE, training fixture 8,096 | 0.166 | 0.063 | 0.460 | 0.412 | 59/64 |

Raw-to-calibrated-cosine was the largest adjacent mean distance in all four
I30 captures. That is evidence to investigate norm information and relative
score scale on frozen representations. A single fitted gain per source
can also mask head- or layer-specific scale differences. The 8,096 training
fixture shows a different pattern: the angular-to-finite-hard distance is
larger on the hard-supported rows, and this fixture has only a RACE-trained
source. Hard collisions had 38 zero-hit observations in 320. The soft sketch
had none and had smaller mean distance to raw on the hard-hit subset in each
capture. The dominant adjacent edge in each capture stays the same when all
edges use identical rows with five defined outputs. These distances do not
sum to an explanation of NLL, and no downstream context substitution,
logits, NLL or perplexity was measured.

### Decision

Prioritize the contemporary matched Exact and unchanged P3/L3 baseline
in RACEEXP02. If its quality gap reproduces, register a single norm or
sharpness intervention under RACEEXP05 and use paired held-out NLL to
decide whether it helps. Keep the finite-table and support tests as a
separate hypothesis for long inputs. This run has one original validation
story under two I30 models and numerical training fixtures at both longer
widths. It supports choosing what to test next, with validation of a
trainable candidate still pending. [Campaign results](../RESULTS.yaml)
