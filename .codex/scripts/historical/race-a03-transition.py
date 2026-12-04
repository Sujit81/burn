"""Historical tracker operation for RACEA03."""

import os as _history_os
from pathlib import Path as _HistoryPath

import yaml as _history_yaml

_history_os.chdir(_HistoryPath(__file__).resolve().parents[3])
_history_card = _history_yaml.safe_load(_HistoryPath("docs/race/WORK_LOG.yaml").read_text())["cards"][-1]
if _history_card["requirement_id"] != "RACEA03":
    raise SystemExit("This historical operation requires RACEA03 to be the active work card.")

from pathlib import Path
import sys

status = sys.argv[1]
p = Path("docs/race/IMPLEMENTATION_TRACKER.yaml")
s = p.read_text()
start = s.index("      - id: RACEA03\n")
end = s.index("      - id: RACEA04\n")
block = s[start:end]
if status == "Implemented":
    old, head, previous = "In progress", "RACEST014", "RACEST013"
    block = block.replace("        implementation: []", """        implementation:
          - ref: docs/race/fixtures/causal_oracle_v1.yaml
            summary: Source-pinned fixed inputs, expected assignments, causal contexts, and final mass and weighted-value summaries.
          - ref: docs/race/fixtures/verify_causal_oracle.py
            summary: Scalar prefix and explicit overlap checks, exact powered-angular comparator, and pinned CPU upstream check.""")
    summary = "Implemented the source-pinned numerical oracles and fixture for RACEA03."
else:
    assert status == "Verified"
    old, head, previous = "Implemented", "RACEST015", "RACEST014"
    block = block.replace("        verification: []", f"""        verification:
          - ref: {sys.argv[2]}
            command: python3 -B docs/race/fixtures/verify_causal_oracle.py
            result: Passed
            scope: Scalar PaperRatio and RepoBucketMean contexts and final state, plus exact powered-angular comparator.
          - ref: {sys.argv[3]}
            command: Pinned upstream FP32 invocation recorded in the I1 receipt.
            result: Passed
            scope: CPU PyTorch 2.8.0+cpu upstream assignments, context, and final summaries.
          - ref: WORK_LOG.yaml
            command: python3 -B docs/race/workflow.py gate RACEA03
            result: Passed
            scope: Closure with independent review and validated receipts.""")
    summary = "Verified RACEA03 with independent scalar and pinned CPU PyTorch evidence. RACEA04 is next."
assert f"status: {old}" in block
block = block.replace(f"status: {old}", f"status: {status}", 1)
p.write_text(s[:start] + block + s[end:])
p = Path("docs/race/STATE.yaml")
s = p.read_text()
s = s.replace(f"      id: {previous}\n      rel: head", f"      id: {head}\n      rel: head", 1)
if status == "Implemented":
    s = s.replace("      id: RACEA03\n      rel: next", "      id: RACEA03\n      rel: related", 1)
else:
    s = s.replace("      id: RACEA03\n      rel: related", "      id: RACEA04\n      rel: next", 1)
p.write_text(s + f"""  - id: {head}
    date: '2026-12-04'
    status: Active
    summary: {summary}
    changes:
      - {{requirement_id: RACEA03, status: {status}}}
    refs:
      - {{file: WORK_LOG.yaml, id: RACEW003, rel: records}}
      - {{file: IMPLEMENTATION_TRACKER.yaml, id: RACEA03, rel: records}}
""")
