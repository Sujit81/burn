# Experiment evidence and results protocol

## Before a run

Open a work card in the canonical tracker and link the experiment ID.
Finalize its plan revision, hypotheses, controls, selection/stop thresholds,
preregistered checkpoint boundaries, capacities and exact run spec. Record
the DEC061 notice when applicable. Use a run ID of the form
`RACEEXPnn-<arm>-<seed-tag>-<attempt>`, with a new attempt for a rerun.
Keep the requested artifact identities and telemetry parameters even if
admission fails. Update the result index status only with the corresponding
work-card state.

## During and after a run

Write raw output under ignored `target/race-quality-experiments/<run-id>/`.
Use a fresh output directory. Keep raw diagnostics, samples, model artifacts,
checkpoints and corpora there. Capture actual argv, exit status, logs/standard
streams, start/end timestamps, host/cgroup, device, dtype, allocation,
compiler, flags, source and binary hashes, resolved profile/spec,
split/tokenizer/checkpoint hashes, seeds, masks, shape trace, resource limits
and observed metrics. Retain committed-prefix and checkpoint identities
when a run stops early. Never overwrite an earlier attempt.

Under the experiment folder's `evidence/`, put a compact reviewed receipt,
or link the same receipt and digest from the existing RACE work-card archive.
Avoid copying a log already tracked elsewhere. Archive small verified
machine-readable summaries with row/target counts and their raw trace
hashes. Keep large logs and binary artifacts ignored. Preserve errors,
partial runs, counterexamples and non-comparable arms in the record. A
receipt without executable configuration or identity is incomplete.

A future result row in [RESULTS.yaml](RESULTS.yaml) should contain:

- Experiment and run IDs, status and arm, work card, code revision, spec
  hash, seed, measurement split and receipt link.
- Requested and actual work. Include updates, supervised targets, context
  distribution, actual batch, wall/CPU time, peak RSS, and stop reason.
- Quality per declared checkpoint with token count, NLL sum, mean NLL, PPL
  calculated once from mean NLL, accuracy if measured, and cohort evidence.
- Paired Exact and experimental baseline run IDs at the same comparison
  boundary, with signed gain, remaining gap and uncertainty where defined.
  Separate matched-work, matched-time, frozen operator and serving results.
- Reported state such as passed, failed, stopped, inconclusive, or kept
  off. Use null for quantities that were unavailable. Carry reasons and
  partial coverage rather than entering zero.

The [results index](RESULTS.yaml) points to analyses, evidence and run rows.
The experiment analysis describes what the data support, competing
explanations, limits and the next decision. Use stable links and dated
entries. Update both at closure and attach reviewer verification. Keep
requirements and blockers in the [canonical tracker](../IMPLEMENTATION_TRACKER.yaml)
and [defect log](../DEFECTS.yaml).

## Publish each closed experiment

After an experiment closes, commit its reviewed code changes if any, receipt
links or summaries, dated analysis, results index update, and tracker changes
as one scoped delivery. Publish reviewed failed, stopped and inconclusive
outcomes with their reasons as well. Keep defective runtime changes out of
that delivery until repaired. Keep large raw output, trained weights and data
out of Git. Push to the working branch and verify the remote commit before
starting the next experiment. If the push fails, record the blocker and keep
the next experiment pending. [Publication workflow](../../../AGENTS.md)
