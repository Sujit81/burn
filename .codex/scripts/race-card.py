from datetime import datetime
from hashlib import sha256
from pathlib import Path
import os
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

import yaml

os.chdir(Path(__file__).resolve().parents[2])
TODAY = datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat()
R = Path("docs/race")
tracker = R / "IMPLEMENTATION_TRACKER.yaml"
work = R / "WORK_LOG.yaml"
state = R / "STATE.yaml"

def update(path, old, new):
    s = path.read_text()
    assert s.count(old) == 1, (path, old)
    path.write_text(s.replace(old, new, 1))

class Dumper(yaml.SafeDumper):
    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)

def y(data, spaces=0):
    return "".join(" " * spaces + line for line in
                   yaml.dump(data, Dumper=Dumper, sort_keys=False, width=116).splitlines(True))

def t_doc():
    return yaml.safe_load(tracker.read_text())

def log_doc():
    return yaml.safe_load(work.read_text())

def row_edit(req, callback):
    s = tracker.read_text()
    a = s.index(f"      - id: {req}\n")
    m = re.search(r"^  (?:    )?- id: ", s[a+1:], re.M)
    b = a + 1 + m.start() if m else len(s)
    tracker.write_text(s[:a] + callback(s[a:b]) + s[b:])

def event(req, status, summary, next_id, card_id):
    text = state.read_text()
    record = yaml.safe_load(text)
    previous = record["trail"][-1]["id"]
    eid = f"RACEST{int(previous[6:])+1:03}"
    new = dict(id=eid, date=TODAY, status="Active", summary=summary,
               changes=[dict(requirement_id=req, status=status)],
               refs=[dict(file="WORK_LOG.yaml",id=card_id,rel="records"),
                     dict(file="IMPLEMENTATION_TRACKER.yaml",id=req,rel="records")])
    a = text.index("current:\n")
    b = text.index("trail:\n")
    current = record["current"]
    current.update(phase=req[4],status="Active",refs=[dict(file="STATE.yaml",id=eid,rel="head"),
        dict(file="IMPLEMENTATION_TRACKER.yaml",id=next_id or req,rel="next" if next_id else "related")])
    state.write_text(text[:a]+y({"current":current})+text[b:]+y([new],2))
    return eid

def active_card(req):
    card = log_doc()["cards"][-1]
    assert card["requirement_id"] == req, card["requirement_id"]
    return card

action,req,*args = sys.argv[1:]
if action == "open":
    title,goal,inputs,scope,acceptance,constraints = args
    doc = log_doc()
    card_id = f"RACEW{len(doc['cards'])+1:03}"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    eid = event(req,"In progress",f"Opened {card_id} for {title} on the sequential branch.",req,card_id)
    card = dict(id=card_id, requirement_id=req, owner="main", base_revision=revision,
                brief=dict(goal=goal, context=f"dev/01_race at {revision[:9]}. Brief refreshed from current sources.",
                           inputs=inputs.split("|"), scope=scope.split("|"), acceptance=acceptance,
                           constraints=constraints, handoff="Return hashes, exact checks and evidence by criterion, defects or decisions, and next status."),
                refs=[dict(file="IMPLEMENTATION_TRACKER.yaml",id=req,rel="related"),
                      dict(file="STATE.yaml",id=eid,rel="related")],
                cycles=[dict(number=1,attempts=[])])
    work.write_text(work.read_text() + y([card],2))
    row_edit(req,lambda row: row.replace("status: Planned","status: In progress",1).replace("        refs:\n",f"        refs:\n          - {{file: WORK_LOG.yaml, id: {card_id}, rel: related}}\n",1))
elif action == "stage":
    stage,result,actor,summary,*extras=args
    card=active_card(req)
    attempt=dict(stage=stage,result=result,actor=actor,date=TODAY,summary=summary)
    for extra in extras:
        key,_,value=extra.partition("=")
        attempt[key]=yaml.safe_load(value) if key in {"findings","handoff"} else value
    s=work.read_text()
    if not card["cycles"][-1]["attempts"]:
        assert s.endswith("        attempts: []\n")
        s=s.removesuffix("        attempts: []\n")+"        attempts:\n"
    work.write_text(s+y([attempt],10))
elif action == "cycle":
    card = active_card(req)
    assert card["cycles"][-1]["attempts"], "The active cycle is already empty."
    assert all(attempt["stage"] != "CL" for attempt in card["cycles"][-1]["attempts"])
    work.write_text(work.read_text() + y([dict(number=len(card["cycles"]) + 1, attempts=[])], 6))
elif action == "implemented":
    card=active_card(req)
    refs=[dict(ref=a.split("|",1)[0],summary=a.split("|",1)[1]) for a in args]
    row_edit(req,lambda row: row.replace("status: In progress","status: Implemented",1).replace("        implementation: []\n",y({"implementation":refs},8)))
    event(req,"Implemented",f"Implemented {req} and recorded its artifacts.",None,card["id"])
elif action == "verified":
    next_id,*args=args
    card=active_card(req)
    refs=[dict(zip(("ref","command","result","scope"),a.split("|",3),strict=True)) for a in args]
    row_edit(req,lambda row: row.replace("status: Implemented","status: Verified",1).replace("        verification: []\n",y({"verification":refs},8)))
    event(req,"Verified",f"Verified and closed {req}. {next_id} is next.",next_id,card["id"])
elif action == "archive":
    sys.path.insert(0, str(R.resolve()))
    from workflow import Project

    card = active_card(req)
    project = Project()
    project.check()
    directory = R / "evidence" / req
    pending = []
    for cycle in card["cycles"]:
        for attempt in cycle["attempts"]:
            name = attempt.get("receipt")
            if not name or Path(name).parent.resolve() != project.log_dir():
                continue
            receipt = project.read_receipt(req, attempt)
            log = Path(receipt["log"])
            log_data = log.read_bytes()
            assert sha256(log_data).hexdigest() == receipt["log_sha256"]
            raw = Path(name).read_text()
            assert not re.search(
                r"/workspace/attachments/|(?:password|secret|api_key)\s*=",
                raw + log_data.decode(),
                re.I,
            )
            archive = directory / Path(name).name
            archived_log = archive.with_suffix(".log")
            archived = {**receipt, "log": str(archived_log)}
            pending.append((name, archive, archived_log, archived, log_data))

    directory.mkdir(parents=True, exist_ok=True)
    text = work.read_text()
    for name, archive, archived_log, receipt, log_data in pending:
        archived_log.write_bytes(log_data)
        archive.write_text(yaml.safe_dump(receipt, sort_keys=False))
        text = text.replace(name, str(archive), 1)
    work.write_text(text)
