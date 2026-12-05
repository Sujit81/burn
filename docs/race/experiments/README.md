# RACE quality experiments

The objective is to reduce held-out next-token loss and perplexity toward
standard causal scaled dot-product softmax while measuring the cost of every
change. At matched work in I30, the experimental and supplied PaperRatio
paths scored 19.35 perplexity, compared with 15.94 for Burn Exact. I36
verified numerical agreement among three PaperRatio implementations on one
trained packed row at 1,118, 4,096 and 8,096 positions. That supports
investigating the shared attention equation and training recipe. It does not
measure held-out quality at those widths.
[Quality analysis](../race_softmax_quality_analysis.md) ·
[Matched baseline](../evidence/RACEI30/THREE_WAY_RESULTS.yaml) ·
[Width parity](../race_full_width_parity_report.md)

RACEI38 defines the campaign. Each experiment ID below identifies a question,
and each later implementation or execution step gets its own canonical work
card before it starts. These plans have no new runs or measured outcomes.
[Implementation tracker](../IMPLEMENTATION_TRACKER.yaml) ·
[Results index](RESULTS.yaml) · [Switch contract](SWITCHES.md)

RACEI39 is the proposed opt-in runner implementation. RACEI40 follows
with the bounded RACEEXP01 probe and is the first planned execution card.

## Execution order

| ID | Experiment | Admission |
| --- | --- | --- |
| [RACEEXP01](RACEEXP01-frozen-operators/PLAN.md) | Frozen Q/K/V operator comparisons | First. Subdivide error before choosing a trainable change. |
| [RACEEXP02](RACEEXP02-matched-baselines/PLAN.md) | Contemporary Exact and P3/L3 controls | Separate training card after the frozen probe. |
| [RACEEXP03](RACEEXP03-sketch-capacity/PLAN.md) | Number of tables and bits | Choose if additional independent tables reduce estimator error. |
| [RACEEXP04](RACEEXP04-temperature/PLAN.md) | Assignment temperature | Choose if entropy, saturation or temperature gradients indicate a mismatch. |
| [RACEEXP05](RACEEXP05-norm-information/PLAN.md) | Q/K norm information | Choose if norm removal explains a material share of frozen error. |
| [RACEEXP06](RACEEXP06-plane-geometry/PLAN.md) | Plane geometry and absolute positions | Choose if fixed finite planes create correlated errors or position sensitivity. |
| [RACEEXP07](RACEEXP07-readout-conditioning/PLAN.md) | Readout and numerical conditioning | Investigate scoped failures early. Compare equation changes after the baselines. |
| [RACEEXP08](RACEEXP08-recipe-packing/PLAN.md) | Story boundaries, effective batch and length | Separate recipe question. Use matched attention controls. |
| [RACEEXP09](RACEEXP09-optimizer-schedule/PLAN.md) | Optimizer and warm-up | Separate recipe question. Change one optimizer-policy axis at a time. |
| [RACEEXP10](RACEEXP10-recency-hybrid/PLAN.md) | Recency or local Exact plus global sketch | Choose if residual error is concentrated by key distance. |
| [RACEEXP11](RACEEXP11-softmax-features/PLAN.md) | Positive features for the exponential dot-product kernel | Choose if direct angular attention still misses the teacher and bounded features are stable. |
| [RACEEXP12](RACEEXP12-transfer-distillation/PLAN.md) | Exact initialization and teacher supervision | Conditional after from-scratch controls. Account for teacher costs. |
| [RACEEXP13](RACEEXP13-confirmation/PLAN.md) | Confirmation and serving qualification | Confirm a selected profile before promotion. |

After RACEEXP01, nominate one small matched training intervention and record
the evidence for the choice. RACEEXP02 precedes training comparisons.
RACEEXP03 through RACEEXP07 are alternative mechanism branches. Use
RACEEXP08 and RACEEXP09 to isolate recipe effects separately. RACEEXP10
through RACEEXP12 require a supported hypothesis from the earlier work.
RACEEXP13 accepts a single locked candidate from those branches. Multiple
variants can stay available behind their switches after a branch concludes.

### Provisional training boundaries

Use a tiny release preflight for one optimizer update plus export, restore
and scorer admission before timed work. For individual-story screening, a
starting proposal is 256 and 1,024 committed updates, with a 4,096-update
confirmation checkpoint if the baselines and resource budget support it.
Also record initialization and the end of warm-up. These are update counts,
distinct from the sequence widths in RACEEXP01. Predeclare the common primary
boundary before scoring. Revisit shorter boundaries if they fail to
distinguish contemporary controls. Use one paired seed for plumbing, then
propose three paired seeds for selection or confirmation as capacity allows.
A production-quality or long-context claim requires the separate confirmation
card and budget. The archived I30 point at 10,496 updates provides context
for interpreting shorter comparisons.

## Common protocol

1. **Freeze work and identity.** Record repository revision, binary and
   features, resolved spec digest, backend/dtype, model and tokenizer
   manifests, split manifests, checkpoint, masks and position rules,
   optimizer and schedule, initial shared weights, seed tuples, and the
   ordered valid target groups. Primary quality comparisons use the same
   supervised targets and optimizer updates at predeclared checkpoints.
   If the intervention is batch size, report matched-token and matched-update
   comparisons separately. Fixed-time comparisons are a secondary result.
2. **Separate split roles.** Use disjoint development material to calibrate
   frozen controls. Select candidates on preregistered validation, with
   original-story and genuinely long packed holdout reported separately.
   Reserve the final test split for the locked candidate and controls. Freeze
   cohort assignments and sample positions before seeing comparisons.
3. **Score comparable quantities.** Use mean next-token NLL in nats per
   valid target, keep NLL sum and target count, and calculate PPL as
   `exp(sum/count)`. Report candidate improvement versus current paired
   PaperRatio and remaining gap versus current paired Exact. Use
   `(NLL_RACE - NLL_candidate) / (NLL_RACE - NLL_Exact)` only when the paired
   baseline gap is positive and stable. Preserve per-seed effects and
   uncertainty, pair document-level resampling across arms, and report
   valid targets, actual positions, top-1 accuracy and per-cohort losses.
4. **Record resource behavior.** Log wall and CPU time, RSS, actual widths
   and batch shapes, target throughput, shape/admission failures and
   attention state. Report prefill and append separately when serving is
   evaluated. Freeze train and scoring budgets before activation, including
   any teacher work. Follow DEC061 before a performance requirement.
   Stop and record partial scope on resource or admission failure.
5. **Promote from evidence.** Operator differences on frozen tensors
   discriminate mechanisms. Only matched training and a locked comparison
   establish a model-quality gain. Record a decision at each gate, including
   stopped or inconclusive runs and cases where a small short-run gain fails
   to transfer. A retained experimental profile remains selectable without
   becoming a default. [Performance notice and scope](../DECISIONS.yaml)

## Where each record goes

Every experiment folder has `PLAN.md`, `ANALYSIS.md`, and
`evidence/README.md`. PLAN owns the preregistered question and controls.
ANALYSIS is the dated interpretation and decision log, with links to the
exact evidence. The evidence directory holds reviewed run receipts and logs
or links to their canonical archives. [Run and results protocol](EVIDENCE.md)

`RESULTS.yaml` is the campaign-wide lookup for readiness, evidence paths,
run IDs and promoted results. Prior I30/I33 observations are kept as
historical references. Every initial experiment has an empty run list.
