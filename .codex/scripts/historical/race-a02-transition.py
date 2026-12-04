"""Historical tracker operation for RACEA02."""

import os as _history_os
from pathlib import Path as _HistoryPath

import yaml as _history_yaml

_history_os.chdir(_HistoryPath(__file__).resolve().parents[3])
_history_card = _history_yaml.safe_load(_HistoryPath("docs/race/WORK_LOG.yaml").read_text())["cards"][-1]
if _history_card["requirement_id"] != "RACEA02":
    raise SystemExit("This historical operation requires RACEA02 to be the active work card.")

from pathlib import Path
import sys

status = sys.argv[1]
p = Path("docs/race/IMPLEMENTATION_TRACKER.yaml")
s = p.read_text()
start = s.index("      - id: RACEA02\n")
end = s.index("      - id: RACEA03\n")
block = s[start:end]
if status == "Implemented":
    old, head, previous = "In progress", "RACEST009", "RACEST008"
    block = block.replace("        implementation: []", """        implementation:
          - ref: docs/race/assignment_contract.md
            summary: Pins v1 plane layout and ownership, corner order, per-table softmax, preprocessing and beta.
          - ref: docs/race/fixtures/assignment_contract_v1.yaml
            summary: Fixed-plane expected assignments for both causal mode profiles.""")
    summary = "Implemented the v1 assignment and plane contract and fixed-plane fixtures on dev/01_race."
else:
    assert status == "Verified"
    old, head, previous = "Implemented", "RACEST010", "RACEST009"
    block = block.replace("        verification: []", f"""        verification:
          - ref: {sys.argv[2]}
            command: Independent factored-corner probability check recorded inline in the U1 receipt.
            result: Passed
            scope: CPU Python and PyYAML with fixed-plane assignments for both modes.
          - ref: WORK_LOG.yaml
            command: python3 -B docs/race/workflow.py gate RACEA02
            result: Passed
            scope: Closure with independent review and validated receipts.""")
    summary = "Verified RACEA02 and closed RACEW002. RACEA03 numerical oracles are next."
assert f"status: {old}" in block
block = block.replace(f"status: {old}", f"status: {status}", 1)
p.write_text(s[:start] + block + s[end:])
p = Path("docs/race/STATE.yaml")
s = p.read_text()
s = s.replace(f"      id: {previous}\n      rel: head", f"      id: {head}\n      rel: head", 1)
if status == "Implemented":
    s = s.replace("      id: RACEA02\n      rel: next", "      id: RACEA02\n      rel: related", 1)
else:
    s = s.replace("      id: RACEA02\n      rel: related", "      id: RACEA03\n      rel: next", 1)
p.write_text(s + f"""  - id: {head}
    date: '2026-12-04'
    status: Active
    summary: {summary}
    changes:
      - {{requirement_id: RACEA02, status: {status}}}
    refs:
      - {{file: WORK_LOG.yaml, id: RACEW002, rel: records}}
      - {{file: IMPLEMENTATION_TRACKER.yaml, id: RACEA02, rel: records}}
""")
