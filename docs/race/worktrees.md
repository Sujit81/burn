# RACE worktree dispatch

Use a separate Git worktree when two or more ready cards can be implemented safely in parallel. A ready card has verified prerequisites and no unresolved blocking decision. Read each brief and compare file scopes, including parent directories, generated fixtures, shared APIs, and dependency manifests. Hold back work that needs another candidate's behavior or shares a write scope. Use at most four subagents concurrently.

## Open and inspect a worktree

The main checkout owns [requirements](IMPLEMENTATION_TRACKER.yaml), [work cards](WORK_LOG.yaml), [state](STATE.yaml), [decisions](DECISIONS.yaml), and [defects](DEFECTS.yaml). Only the main session edits those records. Each coder and reviewer receives the card ID, allowed paths, checkout path, branch, candidate revision and the applicable excerpts. Pass the absolute path to the **main** workflow script to runners. A worktree's copy of the records is a snapshot from its branch base.

From the main checkout, check readiness with `workflow.py status` and `workflow.py brief <ID>`. Record the start in the tracker and state trail. In the work card record the exact `base_revision`, concrete repository-relative `brief.scope` paths, and a `worktree` binding. For example:

```yaml
worktree:
  path: .worktrees/RACEA02
  branch: dev/race-RACEA02
```

Create the worktree from the card's exact base revision. The example below uses the current main checkout's HEAD as that base.

```sh
git worktree add -b dev/race-RACEA02 .worktrees/RACEA02 HEAD
python3 -B docs/race/workflow.py check
python3 -B docs/race/workflow.py worktrees
python3 -B docs/race/workflow.py fingerprint RACEA02
```

`worktrees` reports assignments from the main work log with live checkout details for active cards. The checker rejects overlapping file scopes and paths reserved for main-session tracking. Candidate resolution checks the Git repository, worktree root, branch, ancestry, and changed paths. Record agent handbacks and stage attempts on the card in the main work log as they arrive. Update the requirement and state trail together when status changes.

## Verify and integrate

1. Commit the feature candidate in its assigned worktree after implementation self-checks. For stage checks, invoke `python3 -B docs/race/workflow.py run <ID> <stage> -- <command> [args...]` from the main checkout. Use `run --cwd <relative-path> <ID> ...` when the command needs a subdirectory. The CLI runs against the assigned checkout and writes receipts and logs in the main checkout. Receipts record the branch, worktree, revision and candidate fingerprint. The reviewer records the fingerprint returned by `fingerprint <ID>`.
2. Run `workflow.py gate <ID>` from main. A passed gate with `closure_ready: false` verifies the worktree candidate for integration. Push the validated feature step when authorized. The main session integrates feature branches one at a time using a merge that retains the verified candidate commit. If integration changes any scoped file, return the result for review and verification rather than reusing the old gate.
3. Run relevant integration checks on the resulting main HEAD. Record their exact command, result and evidence, along with the feature commit and main merge revision. Example work-card fields:

   ```yaml
   integration:
     candidate_revision: <verified-feature-commit>
     revision: <main-merge-commit>
     command: <integration-check-command>
     result: Passed
     evidence: <reviewed-log-or-CI-reference>
   ```

4. Run the card gate again. It checks that the feature commit is an ancestor of the recorded main HEAD, scoped files match the reviewed candidate, and there are no pending scoped edits. Record CL and mark Verified only after a pass with `closure_ready: true`. Archive reviewed receipts and logs, update the canonical records, then commit and push the completed step before opening dependent work. Preserve verification evidence in the main checkout before removing a merged worktree. Keep failed or deferred evidence attached to its original card and record any new cycle explicitly.
