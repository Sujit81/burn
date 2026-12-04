"""Validate RACE project records. Requires PyYAML."""

from datetime import date
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
import re
import sys

import yaml


TRACKER = "IMPLEMENTATION_TRACKER.yaml"
DEFECTS = "DEFECTS.yaml"
DECISIONS = "DECISIONS.yaml"
STATE = "STATE.yaml"


class UniqueKeysLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML key near {node.start_mark}")
        return mapping


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(directory):
    docs = {}
    for name in (TRACKER, DEFECTS, DECISIONS, STATE):
        with (directory / name).open() as stream:
            docs[name] = yaml.load(stream, Loader=UniqueKeysLoader)
        require(docs[name]["schema_version"] == 1, f"{name}: unsupported schema")

    tracker, defect_log, decision_log, state = (docs[name] for name in (TRACKER, DEFECTS, DECISIONS, STATE))
    phases = tracker["phases"]
    requirements = [row for phase in phases for row in phase["requirements"]]
    defects = defect_log["defects"]
    decisions = decision_log["decisions"]
    events = state["trail"]
    groups = {
        TRACKER: [tracker, *phases, *requirements],
        DEFECTS: [defect_log, *defects],
        DECISIONS: [decision_log, *decisions],
        STATE: [state, *events],
    }
    for name, collection in (("WORKFLOW.yaml", "stages"), ("WORK_LOG.yaml", "cards")):
        if (directory / name).is_file():
            with (directory / name).open() as stream:
                extra = yaml.load(stream, Loader=UniqueKeysLoader)
            require(extra["schema_version"] == 1, f"{name}: unsupported schema")
            groups[name] = [extra, *extra[collection]]
    index = {}
    for name, entries in groups.items():
        for entry in entries:
            identifier = entry["id"]
            require((name, identifier) not in index, f"{name}: duplicate ID {identifier}")
            index[name, identifier] = entry

    relations = tracker["execution"]["relations"]

    def target(edge, owner):
        key = edge["file"], edge["id"]
        require(key in index, f"{owner}: unresolved reference {key}")
        require(edge["rel"] in relations, f"{owner}: unknown relation {edge['rel']}")
        return index[key]

    for (name, identifier), entry in index.items():
        for edge in entry.get("refs", []):
            target(edge, identifier)
        for source in entry.get("sources", []):
            if source.startswith(("https://", "http://")):
                continue
            path, _, anchor = source.partition("#")
            markdown = (directory / path).read_text()
            headings = re.findall(r"^#{1,6} (.+)$", markdown, re.MULTILINE)
            slugs = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
            require(not anchor or anchor in slugs, f"{identifier}: missing section {source}")

    target(defect_log["filing_example"], "DEFECTS.filing_example")

    by_id = {row["id"]: row for row in requirements}
    defect_by_id = {row["id"]: row for row in defects}
    phase_ids = {phase["id"] for phase in phases}
    graph = {}
    for phase in phases:
        for row in phase["requirements"]:
            identifier = row["id"]
            require(re.fullmatch(rf"RACE{re.escape(phase['id'])}\d{{2,}}", identifier),
                    f"{identifier}: ID does not match phase")
            dependencies = [edge for edge in row["refs"] if edge["rel"] == "depends_on"]
            require(all(edge["file"] == TRACKER and edge["id"] in by_id for edge in dependencies),
                    f"{identifier}: dependencies must point to requirements")
            graph[identifier] = {edge["id"] for edge in dependencies}
    list(TopologicalSorter(graph).static_order())

    status_values = tracker["status_values"]
    for identifier, row in by_id.items():
        status = row["status"]
        require(status in status_values, f"{identifier}: unknown status {status}")
        if status in {"Blocked", "Deferred"}:
            require(row.get("reason") and row.get("affected_scope"),
                    f"{identifier}: {status} requires reason and affected_scope")
        if status in {"In progress", "Implemented", "Verified"}:
            require(all(by_id[dep]["status"] == "Verified" for dep in graph[identifier]),
                    f"{identifier}: dependencies must be Verified")
        if status in {"Implemented", "Verified"}:
            require(any(e.get("ref") and e.get("summary") for e in row["implementation"]),
                    f"{identifier}: implementation evidence required")
        if status == "Verified":
            require(any(e.get("result") == "Passed" and e.get("ref") and e.get("command")
                        and e.get("scope") for e in row["verification"]),
                    f"{identifier}: passing acceptance evidence required")
            open_defects = [
                defect_by_id[edge["id"]] for edge in row["refs"]
                if edge["rel"] == "defect" and edge["file"] == DEFECTS
            ]
            require(not any(defect["severity"] in {"Critical", "High"} and
                            defect["status"] not in {"Verified", "Closed"}
                            for defect in open_defects),
                    f"{identifier}: unresolved Critical or High defect")

    for defect in defects:
        identifier = defect["id"]
        require(re.fullmatch(r"RACEDEF\d{3,}", identifier), f"{identifier}: invalid defect ID")
        require(defect["status"] in defect_log["status_values"], f"{identifier}: unknown status")
        require(defect["severity"] in defect_log["severity_values"], f"{identifier}: unknown severity")
        require(all(defect.get(field) for field in (
            "summary", "reported_on", "affected_revision", "steps_to_reproduce", "expected", "observed"
        )), f"{identifier}: incomplete reproduction")
        for edge in defect["refs"]:
            if edge["rel"] == "affects":
                require(edge["file"] == TRACKER and edge["id"] in by_id,
                        f"{identifier}: affects must point to a requirement")
                backlinks = by_id[edge["id"]]["refs"]
                require(dict(file=DEFECTS, id=identifier, rel="defect") in backlinks,
                        f"{identifier}: missing backlink from {edge['id']}")
        if defect["status"] == "Verified":
            require(defect.get("fix_ref") and any(e.get("result") == "Passed" and e.get("ref")
                                                 for e in defect.get("verification", [])),
                    f"{identifier}: fixed defect needs passing verification")
        if defect["status"] == "Closed":
            require(defect.get("resolution"), f"{identifier}: closure requires a resolution")
            if defect.get("fix_ref"):
                require(any(e.get("result") == "Passed" and e.get("ref")
                            for e in defect.get("verification", [])),
                        f"{identifier}: fixed defect needs passing verification")

    for row in requirements:
        for edge in row["refs"]:
            if edge["rel"] == "defect":
                require(edge["file"] == DEFECTS and edge["id"] in defect_by_id,
                        f"{row['id']}: defect must point to a filed defect")
                require(dict(file=TRACKER, id=row["id"], rel="affects") in
                        defect_by_id[edge["id"]]["refs"], f"{row['id']}: missing defect backlink")

    for decision in decisions:
        identifier = decision["id"]
        require(re.fullmatch(r"RACEDEC\d{3,}", identifier), f"{identifier}: invalid decision ID")
        require(decision["status"] in decision_log["status_values"], f"{identifier}: unknown status")
        require(all(decision.get(field) for field in ("title", "decision", "rationale", "consequences")),
                f"{identifier}: incomplete decision")
        for edge in decision["refs"]:
            if edge["rel"] == "supersedes":
                require(edge["file"] == DECISIONS and edge["id"] != identifier and
                        target(edge, identifier).get("status") == "Superseded",
                        f"{identifier}: invalid superseded decision")

    current = state["current"]
    require(events, "STATE: status trail is empty")
    require(current["phase"] in phase_ids, "STATE: invalid phase")
    require(current["status"] == events[-1]["status"], "STATE: status differs from latest event")
    heads = [edge for edge in current["refs"] if edge["rel"] == "head"]
    require(heads == [dict(file=STATE, id=events[-1]["id"], rel="head")],
            "STATE: current head must reference the last trail event")
    for edge in current["refs"]:
        target(edge, "STATE.current")
        if edge["rel"] == "next":
            identifier = edge["id"]
            require(edge["file"] == TRACKER and identifier in by_id and
                    by_id[identifier]["status"] in {"Planned", "In progress"} and
                    all(by_id[d]["status"] == "Verified" for d in graph[identifier]),
                    f"STATE: next requirement {identifier} is ineligible")

    allowed_transitions = {
        "Planned": {"In progress", "Blocked", "Deferred"},
        "In progress": {"Implemented", "Blocked", "Deferred"},
        "Blocked": {"Planned", "In progress", "Deferred"},
        "Deferred": {"Planned", "In progress"},
        "Implemented": {"Verified", "In progress", "Blocked", "Deferred"},
        "Verified": {"In progress", "Blocked"},
    }
    historical = dict.fromkeys(by_id, "Planned")
    previous_date = date.min
    for event in events:
        identifier = event["id"]
        require(re.fullmatch(r"RACEST\d{3,}", identifier), f"{identifier}: invalid event ID")
        timestamp = date.fromisoformat(str(event["date"]))
        require(timestamp >= previous_date, f"{identifier}: trail dates run backward")
        previous_date = timestamp
        require(event.get("summary") and event.get("status"), f"{identifier}: incomplete event")
        for change in event["changes"]:
            req, status = change["requirement_id"], change["status"]
            require(req in historical and status in allowed_transitions[historical[req]],
                    f"{identifier}: invalid status transition for {req} to {status}")
            if status in {"In progress", "Implemented", "Verified"}:
                require(all(historical[dep] == "Verified" for dep in graph[req]),
                        f"{identifier}: {req} advanced before its dependencies were verified")
            historical[req] = status
    for identifier, row in by_id.items():
        require(row["status"] == historical[identifier], f"{identifier}: status differs from trail")

    return len(requirements), len(defects), len(decisions), len(events)


if __name__ == "__main__":
    try:
        counts = validate(Path(__file__).resolve().parent)
    except (OSError, ValueError, TypeError, KeyError, CycleError, yaml.YAMLError) as error:
        sys.exit(f"RACE validation failed: {error}")
    requirements, defects, decisions, events = counts
    print(f"Validated requirements ({requirements}), defects ({defects}), "
          f"decisions ({decisions}) and state events ({events}).")
