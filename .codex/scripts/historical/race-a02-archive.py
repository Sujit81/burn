"""Historical tracker operation for RACEA02."""

import os as _history_os
from pathlib import Path as _HistoryPath

import yaml as _history_yaml

_history_os.chdir(_HistoryPath(__file__).resolve().parents[3])
_history_card = _history_yaml.safe_load(_HistoryPath("docs/race/WORK_LOG.yaml").read_text())["cards"][-1]
if _history_card["requirement_id"] != "RACEA02":
    raise SystemExit("This historical operation requires RACEA02 to be the active work card.")

from pathlib import Path
import re
import shutil
import yaml
work = Path("docs/race/WORK_LOG.yaml")
text = work.read_text()
directory = Path("docs/race/evidence/RACEA02")
names = re.findall(r"receipt: (target/race-workflow/RACEA02-[^\s]+\.yaml)", text)
assert len(names) == 3
directory.mkdir(parents=True, exist_ok=True)
for name in names:
    local = Path(name)
    archive = directory / local.name
    receipt_text = local.read_text()
    receipt = yaml.safe_load(receipt_text)
    log = Path(receipt["log"])
    archived_log = archive.with_suffix(".log")
    assert log == local.with_suffix(".log")
    assert not re.search(r"/workspace/attachments/|(?:password|secret|api_key)\s*=", receipt_text + log.read_text(), re.I)
    shutil.copyfile(log, archived_log)
    archive.write_text(receipt_text.replace(f"log: {log}\n", f"log: {archived_log}\n", 1))
    assert yaml.safe_load(archive.read_text()) == {**receipt, "log": str(archived_log)}
    text = text.replace(name, str(archive))
work.write_text(text)
