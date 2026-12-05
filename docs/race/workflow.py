"""Query RACE project records and explicitly record or verify check evidence."""

import argparse
import math
import os
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from uuid import uuid4

import yaml

from validate_project import UniqueKeysLoader, require, validate


DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]
POLICY = "WORKFLOW.yaml"
WORK_LOG = "WORK_LOG.yaml"
TRACKER = "IMPLEMENTATION_TRACKER.yaml"
DEFECTS = "DEFECTS.yaml"
DECISIONS = "DECISIONS.yaml"
STATE = "STATE.yaml"
DOCUMENTS = (TRACKER, DEFECTS, DECISIONS, STATE, POLICY, WORK_LOG)


def read_yaml(path):
    return yaml.load(path.read_text(), Loader=UniqueKeysLoader)


PROTECTED_WORKTREE_PATHS = {
    Path("AGENTS.md"),
    *(Path("docs/race") / name for name in DOCUMENTS),
    Path("docs/race/workflow.py"),
    Path("docs/race/validate_project.py"),
    Path("docs/race/evidence"),
    Path("docs/race/tasks.md"),
}



def effective_cpu_count():
    available = os.process_cpu_count() if hasattr(os, "process_cpu_count") else (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    )
    workers = available or 1
    root = Path("/sys/fs/cgroup")
    membership = Path("/proc/self/cgroup")
    if membership.is_file():
        group = next((line[3:] for line in membership.read_text().splitlines()
                      if line.startswith("0::")), "/")
        current = (root / group.lstrip("/")).resolve()
        while current.is_relative_to(root):
            quota_file = current / "cpu.max"
            if quota_file.is_file():
                quota, period = quota_file.read_text().split()
                if quota != "max":
                    workers = min(workers, max(1, int(quota) // int(period)))
            current = current.parent
    return workers


def git(*args, checkout=None):
    return subprocess.check_output(["git", *args], cwd=checkout or ROOT)


def git_text(*args, checkout=None):
    return git(*args, checkout=checkout).decode().strip()


def candidate(checkout=None):
    root = checkout or ROOT
    revision = git_text("rev-parse", "HEAD", checkout=root)
    exclude = (":(exclude)docs/race", ":(exclude)AGENTS.md") if checkout is None else ()
    diff = git("diff", "--no-ext-diff", "--binary", "HEAD", "--", ".", *exclude, checkout=root)
    digest = sha256(revision.encode() + b"\0" + diff)
    if checkout is not None:
        branch = git_text("branch", "--show-current", checkout=root)
        digest.update(b"\0" + str(root.relative_to(ROOT)).encode() + b"\0" + branch.encode())
    paths = git("ls-files", "--others", "--exclude-standard", "-z", checkout=root).decode().split("\0")
    for name in sorted(name for name in paths if name and (
        checkout is not None or (name != "AGENTS.md" and not name.startswith("docs/race/"))
    )):
        path = root / name
        digest.update(b"\0" + name.encode() + b"\0")
        if path.is_symlink():
            digest.update(str(path.readlink()).encode())
        elif path.is_file():
            with path.open("rb") as stream:
                digest.update(file_digest(stream, "sha256").digest())
    result = {"revision": revision, "fingerprint": digest.hexdigest()}
    if checkout is not None:
        result["worktree"] = str(root.relative_to(ROOT))
        result["branch"] = branch
    return result


def scope_paths(card):
    scopes = [Path(value) for value in card["brief"]["scope"]]
    require(scopes and all(path.parts and not path.is_absolute() and ".." not in path.parts
                           and not any(token in str(path) for token in "*?[")
                           for path in scopes), f"{card['id']}: worktree scope needs concrete checkout-relative paths")
    return scopes


def overlaps(left, right):
    return left.is_relative_to(right) or right.is_relative_to(left)


class Project:
    def __init__(self):
        self.docs = {name: read_yaml(DIRECTORY / name) for name in DOCUMENTS}
        tracker = self.docs[TRACKER]
        self.policy = self.docs[POLICY]
        self.requirements = {
            row["id"]: {**row, "phase": phase["id"]}
            for phase in tracker["phases"] for row in phase["requirements"]
        }
        self.collections = {
            "requirements": list(self.requirements.values()),
            "defects": self.docs[DEFECTS]["defects"],
            "decisions": self.docs[DECISIONS]["decisions"],
            "events": self.docs[STATE]["trail"],
            "cards": self.docs[WORK_LOG]["cards"],
            "phases": tracker["phases"],
            "stages": self.policy["stages"],
        }
        self.index = {}
        for file, names in {
            TRACKER: ("requirements", "phases"), DEFECTS: ("defects",),
            DECISIONS: ("decisions",), STATE: ("events",),
            WORK_LOG: ("cards",), POLICY: ("stages",),
        }.items():
            for row in [self.docs[file], *(row for name in names for row in self.collections[name])]:
                identifier = row["id"]
                require(identifier not in self.index, f"Duplicate workflow ID {identifier}")
                self.index[identifier] = file, row
        self.cards = {row["requirement_id"]: row for row in self.collections["cards"]}

    def dependencies(self, identifier):
        return [edge["id"] for edge in self.requirements[identifier]["refs"]
                if edge["rel"] == "depends_on"]

    def pending(self, identifier):
        card = self.cards.get(identifier, {})
        relevant = {identifier, self.requirements[identifier]["phase"], card.get("id")}
        return [row["id"] for row in self.collections["decisions"]
                if row["status"] == "Proposed" and row.get("blocking")
                and (not row["refs"] or any(edge["id"] in relevant for edge in row["refs"]))]

    def ready(self, identifier):
        return (all(self.requirements[dep]["status"] == "Verified"
                    for dep in self.dependencies(identifier))
                and not self.pending(identifier))

    def status(self):
        counts = Counter(row["status"] for row in self.requirements.values())
        defects = [row["id"] for row in self.collections["defects"]
                   if row["status"] not in {"Closed", "Verified"}]
        events = self.collections["events"]
        return {
            "checkout": git("branch", "--show-current").decode().strip(),
            "state": self.docs[STATE]["current"],
            "latest_event": events[-1],
            "status_counts": dict(sorted(counts.items())),
            "active": [r["id"] for r in self.requirements.values() if r["status"] == "In progress"],
            "ready": [r["id"] for r in self.requirements.values()
                      if r["status"] == "Planned" and self.ready(r["id"])],
            "worktrees": self.worktrees(),
            "open_defects": defects,
            "pending_decisions": [r["id"] for r in self.collections["decisions"]
                                  if r["status"] == "Proposed"],
        }

    def show(self, identifier):
        file, row = self.index[identifier]
        result = {"file": file, "record": row, "referenced_by": []}
        for source_id, (source_file, source) in self.index.items():
            relations = [edge["rel"] for edge in source.get("refs", [])
                         if (edge["file"], edge["id"]) == (file, identifier)]
            if relations:
                result["referenced_by"].append(dict(file=source_file, id=source_id, relations=relations))
        if identifier in self.requirements:
            result["prerequisites"] = [{"id": dep, "status": self.requirements[dep]["status"]}
                                       for dep in self.dependencies(identifier)]
            if identifier in self.cards:
                result["work_card"] = self.cards[identifier]["id"]
        return result

    def brief(self, identifier):
        result = self.show(identifier)
        require(identifier in self.requirements, f"{identifier}: brief requires a requirement")
        row = result["record"]
        locations = []
        for source in row["sources"]:
            name, _, anchor = source.partition("#")
            lines = (DIRECTORY / name).read_text().splitlines()
            headings = [
                (number, len(match[1]), match[2])
                for number, line in enumerate(lines, 1)
                if (match := re.match(r"^(#{1,6}) (.+)$", line))
            ]
            for number, level, title in headings:
                slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
                if slug == anchor:
                    end = next((n - 1 for n, depth, _ in headings if n > number and depth <= level),
                               len(lines))
                    locations.append(dict(file=str((DIRECTORY / name).relative_to(ROOT)),
                                          start_line=number, end_line=end))
                    break
        return {
            "requirement": row,
            "prerequisites": result["prerequisites"],
            "design_locations": locations,
            "delegation_profiles": self.policy["delegation_profiles"],
            "step_analysis": self.policy["step_analysis"],
            "team_handoff": {
                "policy": self.policy["team_handoffs"],
                "revision": git_text("rev-parse", "HEAD"),
                "state": self.docs[STATE]["current"],
                "recent_events": self.collections["events"][-3:],
            },
            "blocking_decisions": self.pending(identifier),
            "work_card": self.cards.get(identifier),
            "related_work": result["referenced_by"],
        }

    def worktree_binding(self, card):
        tree = card.get("worktree")
        if tree is None:
            return None
        identifier = card["requirement_id"]
        require(re.fullmatch(r"RACE[A-I]\d{2,}", identifier), "Invalid worktree requirement ID")
        path = Path(".worktrees") / identifier
        require(tree.get("path") == str(path) and tree.get("branch") == f"dev/race-{identifier}",
                f"{identifier}: worktree must use {path} and dev/race-{identifier}")
        require(not any(overlaps(scope, protected) for scope in scope_paths(card)
                        for protected in PROTECTED_WORKTREE_PATHS),
                f"{identifier}: scope overlaps canonical workflow files")
        return tree

    def check_worktree_assignments(self):
        active = []
        for identifier, card in self.cards.items():
            tree = self.worktree_binding(card)
            status = self.requirements[identifier]["status"]
            if status in {"In progress", "Implemented", "Blocked"}:
                for other in active:
                    if tree is not None or other.get("worktree"):
                        require(not any(overlaps(left, right) for left in scope_paths(card)
                                        for right in scope_paths(other)),
                                f"{identifier}: scope overlaps {other['requirement_id']}")
                active.append(card)

    def checkout_for(self, card):
        tree = self.worktree_binding(card)
        if tree is None:
            return None
        root = (ROOT / tree["path"]).resolve()
        require(root == ROOT / tree["path"] and root.is_dir(), f"{card['id']}: worktree missing or aliased")
        require(Path(git_text("rev-parse", "--show-toplevel", checkout=root)).resolve() == root,
                f"{card['id']}: path is not a worktree root")
        common = ["rev-parse", "--path-format=absolute", "--git-common-dir"]
        require(git_text(*common, checkout=root) == git_text(*common), f"{card['id']}: foreign repository")
        require(git_text("branch", "--show-current", checkout=root) == tree["branch"],
                f"{card['id']}: worktree branch mismatch")
        git("merge-base", "--is-ancestor", card["base_revision"], "HEAD", checkout=root)
        changed = git("diff", "--name-only", "--no-renames", "-z", card["base_revision"], "--",
                      checkout=root) + git("ls-files", "--others", "--exclude-standard", "-z",
                                            checkout=root)
        scopes = scope_paths(card)
        for name in changed.decode().split("\0"):
            if name:
                require(any(Path(name).is_relative_to(scope) for scope in scopes),
                        f"{card['id']}: out-of-scope worktree change {name}")
        return root

    def worktrees(self):
        rows = []
        for identifier, card in self.cards.items():
            if (tree := self.worktree_binding(card)) is None:
                continue
            status = self.requirements[identifier]["status"]
            row = {"requirement_id": identifier, "card_id": card["id"], "owner": card["owner"],
                   "status": status, "base_revision": card["base_revision"], **tree}
            if status not in {"Verified", "Deferred"}:
                try:
                    root = self.checkout_for(card)
                    row.update(candidate(root))
                    row["dirty"] = bool(git("status", "--porcelain", checkout=root))
                except (OSError, ValueError, subprocess.CalledProcessError) as error:
                    row["checkout_error"] = str(error)
            rows.append(row)
        return rows

    def check_facts(self):
        with (ROOT / "Cargo.toml").open("rb") as stream:
            workspace = tomllib.load(stream)["workspace"]
        facts = self.policy["facts"]
        actual = {
            "workspace_resolver": workspace["resolver"],
            "rust_edition": workspace["package"]["edition"],
            "workspace_version": workspace["package"]["version"],
            "workspace_dependencies": {
                name: workspace["dependencies"][name]["version"]
                for name in facts["workspace_dependencies"]
            },
        }
        for field, value in actual.items():
            require(facts[field] == value, f"Workflow facts drift: {field} is {value}")

    def read_receipt(self, identifier, attempt):
        path = (ROOT / attempt["receipt"]).resolve()
        log_dir = self.log_dir()
        archive = (DIRECTORY / "evidence" / identifier).resolve()
        require(path.parent in {log_dir, archive} and path.suffix == ".yaml",
                f"{identifier}: receipt must be in the run or requirement evidence directory")
        receipt = read_yaml(path)
        require(receipt["requirement_id"] == identifier and receipt["stage"] == attempt["stage"],
                f"{identifier}: receipt names a different requirement or stage")
        require(receipt["schema_version"] == 1 and receipt["argv"], f"{identifier}: malformed receipt")
        card = self.cards.get(identifier, {})
        if tree := card.get("worktree"):
            recorded = receipt["candidate"]
            require(recorded.get("worktree") == tree["path"] and recorded.get("branch") == tree["branch"],
                    f"{identifier}: receipt comes from a different checkout")
        expected = "Passed" if receipt["exit_code"] == 0 else "Failed"
        require(receipt["result"] == expected == attempt["result"],
                f"{identifier}: receipt result disagrees with exit code or attempt")
        log = (ROOT / receipt["log"]).resolve()
        require(log == path.with_suffix(".log"), f"{identifier}: receipt log does not match")
        with log.open("rb") as stream:
            require(file_digest(stream, "sha256").hexdigest() == receipt["log_sha256"],
                    f"{identifier}: receipt log fingerprint mismatch")
        return receipt

    def log_dir(self):
        return (ROOT / self.policy["runtime"]["receipt_directory"]).resolve()

    def check_cycle(self, card, cycle):
        identifier = card["requirement_id"]
        stages = [stage["id"] for stage in self.policy["stages"]]
        repairs = set(self.policy["repair_stages"])
        runs = set(self.policy["run_stages"])
        completed = {}
        implementation_actor = None
        for attempt in cycle["attempts"]:
            stage, result = attempt["stage"], attempt["result"]
            require(stage in stages and result in {"Passed", "Failed", "Skipped"},
                    f"{identifier}: unknown stage or result")
            require(all(attempt.get(field) for field in ("actor", "date", "summary")),
                    f"{identifier}/{stage}: incomplete attempt")
            expected = next((name for name in stages if name not in completed), None)
            require(stage == expected, f"{identifier}: expected {expected}, got {stage}")
            defects = {row["id"] for row in self.collections["defects"]
                       if any(edge["rel"] == "affects" and edge["id"] == identifier
                              for edge in row["refs"])}
            require(set(attempt.get("findings", [])) <= defects,
                    f"{identifier}/{stage}: finding must link to a filed defect on this requirement")
            if result == "Failed":
                require(attempt.get("findings"), f"{identifier}/{stage}: file a linked defect for failure")
            if stage in runs and result != "Skipped":
                self.read_receipt(identifier, attempt)
            if result == "Skipped":
                require(stage in runs | repairs, f"{identifier}: {stage} cannot be skipped")
                if stage == "RV2":
                    require(completed["FX"]["result"] == "Skipped",
                            f"{identifier}: changes in FX require RV2")
            if stage == "IM" and result == "Passed":
                implementation_actor = attempt["actor"]
            if stage in {"RV", "RV2", "CL"} and result == "Passed":
                require(re.fullmatch(r"[0-9a-f]{64}", attempt.get("fingerprint") or ""),
                        f"{identifier}/{stage}: record the candidate fingerprint")
                if stage != "CL":
                    require(attempt["actor"] != implementation_actor,
                            f"{identifier}/{stage}: review must be independent of IM")
            if result != "Failed":
                completed[stage] = attempt
        if "CL" in completed:
            self.check_evidence(identifier, completed, completed["CL"]["fingerprint"])
        return completed

    def check(self):
        counts = validate(DIRECTORY)
        self.check_facts()
        analysis = self.policy.get("step_analysis") or {}
        profile = self.policy.get("delegation_profiles", {}).get("step_analysis") or {}
        require(self.policy.get("roles", {}).get("step_analysis") and profile.get("model")
                and profile.get("reasoning_effort"), "Missing step_analysis role or delegation pin")
        require(all(analysis.get(key) for key in ("reuse", "timing", "recording", "independence"))
                and all(isinstance(analysis.get(key), list) and analysis[key]
                        for key in ("inputs", "follow_up", "outputs")),
                "Incomplete step_analysis dispatch and handoff policy")
        handoff = self.policy.get("team_handoffs") or {}
        require(handoff.get("timing") and handoff.get("role_details")
                and isinstance(handoff.get("shared_update"), list) and handoff["shared_update"],
                "Incomplete team handoff policy")
        relations = self.docs[TRACKER]["execution"]["relations"]
        for identifier, (_, row) in self.index.items():
            for edge in row.get("refs", []):
                require(edge["id"] in self.index and self.index[edge["id"]][0] == edge["file"]
                        and edge["rel"] in relations, f"{identifier}: invalid reference {edge}")
        require(len(self.cards) == len(self.collections["cards"]), "Multiple work cards for one requirement")
        for identifier, card in self.cards.items():
            require(re.fullmatch(r"RACEW\d{3,}", card["id"]), f"{card['id']}: invalid work card ID")
            require(identifier in self.requirements, f"{card['id']}: missing requirement {identifier}")
            require(card.get("owner") and card.get("base_revision"), f"{identifier}: missing owner or base")
            brief = card["brief"]
            require(all(brief.get(field) for field in ("goal", "context", "scope", "acceptance",
                                                      "constraints", "handoff"))
                    and isinstance(brief["inputs"], list), f"{identifier}: incomplete brief")
            require(card["cycles"] and [cycle["number"] for cycle in card["cycles"]]
                    == list(range(1, len(card["cycles"]) + 1)), f"{identifier}: invalid cycle sequence")
            completed = {}
            for cycle in card["cycles"]:
                completed = self.check_cycle(card, cycle)
            self.check_unfiled_failures(identifier, card)
            if self.requirements[identifier]["status"] == "Verified":
                require("CL" in completed, f"{identifier}: Verified requires a closed cycle")
            if "CL" in completed and card.get("worktree"):
                integration = card.get("integration") or {}
                require(all(re.fullmatch(r"[0-9a-f]{40}", integration.get(key) or "")
                            for key in ("candidate_revision", "revision")) and
                        all(integration.get(key) for key in ("command", "evidence")) and
                        integration.get("result") == "Passed",
                        f"{identifier}: worktree closure requires recorded integration evidence")
            if self.requirements[identifier]["status"] == "Implemented":
                require("IM" in completed, f"{identifier}: Implemented requires IM evidence")
        for identifier, row in self.requirements.items():
            if row["status"] in {"In progress", "Implemented", "Verified"}:
                require(identifier in self.cards, f"{identifier}: active work requires a work card")
        self.check_worktree_assignments()
        return dict(status="Passed", requirements=counts[0], defects=counts[1],
                    decisions=counts[2], events=counts[3], cards=len(self.cards))

    def check_evidence(self, identifier, completed, fingerprint):
        for stage, attempt in completed.items():
            if attempt["result"] == "Skipped":
                continue
            if stage in self.policy["run_stages"]:
                if stage.endswith("1") and completed["FX"]["result"] == "Passed":
                    rerun = completed[stage[0] + "2"]
                    require(rerun["result"] == "Passed", f"{identifier}: rerun {stage} after FX")
                    continue
                receipt = self.read_receipt(identifier, attempt)
                require(receipt["candidate"]["fingerprint"] == fingerprint and not receipt["changed_during_run"],
                        f"{identifier}/{stage}: stale or unstable run receipt")
            if stage in {"RV", "RV2", "CL"} and not (
                stage == "RV" and completed["FX"]["result"] == "Passed"
            ):
                require(attempt["fingerprint"] == fingerprint,
                        f"{identifier}/{stage}: stale review or closure")

    def gate(self, identifier):
        self.check()
        require(identifier in self.cards, f"{identifier}: missing work card")
        require(self.ready(identifier), f"{identifier}: blocked by prerequisites or pending decisions")
        card = self.cards[identifier]
        completed = self.check_cycle(card, card["cycles"][-1])
        required = [stage["id"] for stage in self.policy["stages"] if stage["id"] != "CL"]
        missing = set(required) - completed.keys()
        require(not missing, f"{identifier}: missing stages {', '.join(sorted(missing))}")
        root = self.checkout_for(card)
        revision = candidate(root)
        self.check_evidence(identifier, completed, revision["fingerprint"])
        if root is not None:
            require(not git("status", "--porcelain", checkout=root),
                    f"{identifier}: commit the feature candidate before integration")
            integration = card.get("integration")
            if integration:
                require(integration["candidate_revision"] == revision["revision"],
                        f"{identifier}: integrated candidate differs from verified worktree HEAD")
                require(integration["revision"] == git_text("rev-parse", "HEAD"),
                        f"{identifier}: integration evidence does not match the main checkout HEAD")
                git("merge-base", "--is-ancestor", integration["candidate_revision"], integration["revision"])
                scope = [str(path) for path in scope_paths(card)]
                require(not git("diff", "--name-only", integration["candidate_revision"], "HEAD", "--", *scope),
                        f"{identifier}: integrated files differ from reviewed candidate")
                require(not git("status", "--porcelain", "--", *scope),
                        f"{identifier}: integrated files have uncommitted changes")
        blockers = [row["id"] for row in self.collections["defects"]
                    if row["severity"] in {"Critical", "High"} and row["status"] not in {"Verified", "Closed"}
                    and any(edge["rel"] == "affects" and edge["id"] == identifier for edge in row["refs"])]
        require(not blockers, f"{identifier}: blocking defects {', '.join(blockers)}")
        result = {"status": "Passed", "requirement_id": identifier, "candidate": revision}
        if root is not None:
            result["closure_ready"] = bool(card.get("integration"))
        return result

    def check_unfiled_failures(self, identifier, card):
        recorded = {
            Path(attempt["receipt"]).name
            for cycle in card["cycles"] for attempt in cycle["attempts"]
            if attempt.get("receipt")
        }
        for path in self.log_dir().glob(f"{identifier}-*.yaml"):
            if path.name not in recorded:
                require(read_yaml(path)["result"] != "Failed",
                        f"{identifier}: file the failure from {path.name} before advancing")

    def run(self, identifier, stage, argv, timeout, working_dir):
        self.check()
        require(stage in self.policy["run_stages"], f"{stage}: not a run stage")
        require(argv and math.isfinite(timeout) and timeout > 0, "Provide a command after -- and a positive timeout")
        require(identifier in self.cards and self.ready(identifier), f"{identifier}: no eligible work card")
        require(self.requirements[identifier]["status"] in {"In progress", "Implemented"},
                f"{identifier}: record active implementation before running a stage")
        card = self.cards[identifier]
        cycle = card["cycles"][-1]
        completed = self.check_cycle(card, cycle)
        expected = next((row["id"] for row in self.policy["stages"] if row["id"] not in completed), None)
        require(stage == expected, f"{identifier}: expected {expected}, got {stage}")
        root = self.checkout_for(card)
        checkout = root or ROOT
        working_dir = (checkout / working_dir).resolve()
        require(working_dir.is_dir() and working_dir.is_relative_to(checkout),
                "Run directory must be in the card checkout")
        log_dir = self.log_dir()
        require(log_dir.is_relative_to(ROOT / "target"), "Receipts must be under the ignored target directory")
        log_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{identifier}-{stage}-{uuid4().hex[:12]}"
        log, output = log_dir / (stem + ".log"), log_dir / (stem + ".yaml")
        before = candidate(root)
        started = datetime.now(timezone.utc)
        workers = effective_cpu_count()
        cpu_env = dict.fromkeys(("CARGO_BUILD_JOBS", "RAYON_NUM_THREADS", "OMP_NUM_THREADS"), str(workers))
        environment = os.environ | cpu_env
        print(f"RACE run log: {log.relative_to(ROOT)}", file=sys.stderr)
        with log.open("xb") as stream:
            try:
                result = subprocess.run(argv, cwd=working_dir, stdout=stream,
                                        stderr=subprocess.STDOUT, timeout=timeout, env=environment, check=False)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 124
                stream.write(b"\nRACE workflow: command exceeded timeout.\n")
            except OSError as error:
                code = 127
                stream.write(f"\nRACE workflow: {error}\n".encode())
        with log.open("rb") as stream:
            log_hash = file_digest(stream, "sha256").hexdigest()
        receipt = dict(schema_version=1, requirement_id=identifier, stage=stage, argv=argv,
                       cwd=str(working_dir.relative_to(ROOT)), started=started.isoformat(),
                       duration_seconds=round((datetime.now(timezone.utc) - started).total_seconds(), 3),
                       candidate=before, changed_during_run=candidate(root) != before,
                       cpu_workers=workers, cpu_env=cpu_env,
                       exit_code=code, result="Passed" if code == 0 else "Failed",
                       log=str(log.relative_to(ROOT)), log_sha256=log_hash)
        partial = output.with_suffix(".tmp")
        partial.write_text(yaml.safe_dump(receipt, sort_keys=False))
        partial.replace(output)
        if code:
            print("File a linked defect and record the failed attempt before advancing.", file=sys.stderr)
        return {"receipt": str(output.relative_to(ROOT)), **receipt}, code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("status", "check", "worktrees"):
        commands.add_parser(action)
    commands.add_parser("fingerprint").add_argument("id", nargs="?")
    for action in ("show", "brief", "gate"):
        commands.add_parser(action).add_argument("id")
    listing = commands.add_parser("list")
    listing.add_argument("kind", choices=["requirements", "defects", "decisions", "events", "cards",
                                          "phases", "stages"])
    listing.add_argument("--phase")
    listing.add_argument("--status")
    run = commands.add_parser("run")
    run.add_argument("--cwd", default=".")
    run.add_argument("--timeout", type=float, default=1800)
    run.add_argument("id")
    run.add_argument("stage")
    run.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    project = Project()
    result_code = 0
    match args.action:
        case "status":
            result = project.status()
        case "check":
            result = project.check()
        case "fingerprint":
            result = candidate(project.checkout_for(project.cards[args.id]) if args.id else None)
        case "worktrees":
            result = project.worktrees()
        case "show":
            result = project.show(args.id)
        case "brief":
            result = project.brief(args.id)
        case "gate":
            result = project.gate(args.id)
        case "list":
            result = [
                {key: row[key] for key in ("id", "phase", "status", "requirement", "title",
                                           "summary", "requirement_id") if key in row}
                for row in project.collections[args.kind]
                if (args.phase is None or row.get("phase") == args.phase)
                and (args.status is None or row.get("status") == args.status)
            ]
        case "run":
            argv = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
            result, result_code = project.run(args.id, args.stage, argv, args.timeout,
                                              Path(args.cwd))
    print(yaml.safe_dump(result, sort_keys=False, allow_unicode=True), end="")
    return result_code if result_code >= 0 else 128 - result_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError, yaml.YAMLError) as error:
        sys.exit(f"RACE workflow: {error}")
