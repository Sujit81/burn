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
import yaml

path = Path("docs/race/WORK_LOG.yaml")
text = path.read_text()
stage, result, actor, summary, *extras = sys.argv[1:]
attempt = dict(stage=stage, result=result, actor=actor, date="2026-12-04", summary=summary)
for item in extras:
    key, _, value = item.partition("=")
    attempt[key] = yaml.safe_load(value) if key in {"findings", "handoff"} else value
card = yaml.safe_load(text)["cards"][-1]
assert card["id"] == "RACEW003"
if not card["cycles"][0]["attempts"]:
    assert text.endswith("        attempts: []\n")
    text = text.removesuffix("        attempts: []\n") + "        attempts:\n"
entry = yaml.safe_dump([attempt], sort_keys=False, width=110)
path.write_text(text + "".join("          " + line for line in entry.splitlines(keepends=True)))
