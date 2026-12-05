#!/usr/bin/env python3
"""Run one ordered pair of TinyStories epoch training routes, with explicit recovery."""

import argparse
from contextlib import contextmanager
import ctypes
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import runpy
import signal
import sys
from time import CLOCK_BOOTTIME, clock_gettime_ns


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "target"
COORDINATION = TARGET / "race-performance"
CLAIM = COORDINATION / "tinystories-scored-campaign.json"
WORKER_LOCK = COORDINATION / "tinystories-worker.lock"
OWNER_LOCK = COORDINATION / "tinystories-runner.lock"
ROUTES = {"composed": "race.json", "exact": "exact.json"}
SHARED_CONFIG = ROOT / "race/configs/tinystories"
ROWS = 1_000_000
CONTEXT = 4096
VOCAB = 4096
BATCH = 8
BUCKET = 256
PREFETCH = 2
WORKERS = 3
EFFECTIVE_CPUS = 4
INITIAL_EPOCHS = 1
MAX_EPOCHS = 5
LIMIT = 7 * 3600
RESTART_SECONDS = 3600
RATE = 0.003
WARMUP = 100
SEEDS = {"data_seed": 29, "weight_seed": 42, "plane_seed": 99}
OPTIONS = {"step": {"batch_size": BATCH, "learning_rate": RATE, **SEEDS},
           "accumulation_steps": 1, "warmup_updates": WARMUP}
PROMPT = "Once upon a time, there was a little fox"
GENERATED_TOKENS = 24
NS = 10**9


def clock():
    return clock_gettime_ns(CLOCK_BOOTTIME)


class Deadline(TimeoutError):
    pass


def remaining(deadline):
    seconds = (deadline - clock()) / NS
    if seconds <= 0:
        raise Deadline("route hard wall deadline expired")
    return seconds


@contextmanager
def exclusive(path):
    with path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"another TinyStories process holds {path}") from None
        yield lock


def worker_exec(argv):
    """Run one directly supervised process with the same absolute deadline as the runner."""
    deadline, parent, *command = argv
    # The worker becomes the trainer via exec. Killing the runner cannot leave a
    # detached optimizer process, and its global worker lock survives exec.
    libc = ctypes.CDLL(None, use_errno=True)
    pr_set_pdeathsig = 1
    if libc.prctl(pr_set_pdeathsig, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot bind TinyStories worker lifetime")
    if os.getppid() != int(parent):
        raise ValueError("TinyStories runner disappeared before worker launch")
    if command[1:2] in (["train-epochs"], ["resume"]):
        launch_gate()
    with exclusive(WORKER_LOCK) as lock:
        os.set_inheritable(lock.fileno(), True)
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        # Linux preserves interval timers across exec. The outer helper also
        # supervises/reaps the same PID on timeout or interruption.
        signal.setitimer(signal.ITIMER_REAL, remaining(int(deadline)))
        os.execv(command[0], command)


def support_functions():
    support = runpy.run_path(str(ROOT / "race/scripts/race-performance-evaluate.py"))
    pilot = runpy.run_path(str(ROOT / "race/scripts/race-tinystories-pilot.py"))
    prep = runpy.run_path(str(ROOT / "race/scripts/race-tinystories-prepare.py"))
    return support, pilot["summarize_steps"], prep


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_artifact(path, reference, digest):
    require(path.name == reference["file"] and path.is_file()
            and path.stat().st_size == reference["bytes"] and digest(path) == reference["sha256"],
            f"artifact does not match its recorded identity: {path}")


def prepared_dataset(manifest_path, scored, support, prep):
    read, digest = support["read_json"], support["digest"]
    manifest = read(manifest_path)
    identity = digest(manifest_path)
    parent = manifest_path.parent
    require(manifest_path.name == "manifest.json" and
            (parent / "manifest.sha256").read_bytes() == f"{identity}  manifest.json\n".encode(),
            "prepared manifest name or checksum differs")
    splits = {split["name"]: split for split in manifest["splits"]}
    require(len(manifest["splits"]) == 3 and set(splits) == {"train", "validation", "test"},
            "three distinct named prepared splits are required")
    ids = splits["train"]["document_ids"]
    width = manifest["window"]["max_targets"]
    source = manifest["source"]
    lineage_path = parent / "source-lineage.json"
    lineage = read(lineage_path)
    require(manifest["schema_version"] == 2 and source["format"] == "tinystories-hf-parquet"
            and source["declared_revision"] == lineage["revision"] == prep["REVISION"]
            and source["sha256"] == digest(lineage_path)
            and source["documents"] == sum(len(s["document_ids"]) for s in splits.values())
            and manifest["split"]["algorithm"] == "external-presplit-v1",
            "expected pinned TinyStories official-split lineage")
    require(manifest["tokenizer"]["vocab_size"] == VOCAB
            and 1 <= width <= CONTEXT and manifest["window"]["stride"] == width,
            "prepared vocabulary or window policy does not fit the frozen configs")
    if scored:
        require(len(ids) == ROWS and width == CONTEXT and lineage["official_validation_scan_cap"] is None,
                "scored mode requires exactly one million eligible official training rows and the full official validation scan")
    else:
        require(0 < len(ids) <= 4096, "smoke requires a separate prepared dataset of at most 4096 rows")
    pinned_train = prep["TRAIN"][:len(lineage["train"])]
    require(bool(pinned_train) and
            [(member["file"], member["sha256"]) for member in lineage["train"]] == list(pinned_train)
            and (lineage["validation"]["file"], lineage["validation"]["sha256"]) == prep["VALIDATION"],
            "lineage does not reference the pinned official shards in order")
    source_rows = parent / "selected-train.jsonl"
    source_id = lineage["train_selection"]
    require(source_id["file"] == source_rows.name and source_rows.stat().st_size == source_id["bytes"],
            "selected raw training file differs")
    raw_hash = sha256()
    with source_rows.open("rb") as stream:
        for expected in ids:
            line = stream.readline()
            require(bool(line), "selected raw training file ended early")
            identity_row, text = json.loads(line)
            require(identity_row == expected and isinstance(text, str) and bool(text.strip()),
                    "selected raw row identity or text disagrees with the prepared manifest")
            raw_hash.update(line)
        require(not stream.read(1) and raw_hash.hexdigest() == source_id["sha256"],
                "selected raw training rows differ from the verified selection")
    tokenizer = parent / "tokenizer.json"
    verify_artifact(tokenizer, manifest["tokenizer"]["artifact"], digest)
    codec = parent / "tinystories-bpe.json"
    verify_artifact(codec, lineage["codec"], digest)
    require(read(tokenizer)["byte_bpe_sha256"] == lineage["codec"]["sha256"], "BPE codec differs from tokenizer bridge")
    counts = {}
    for name, split in splits.items():
        require(split["document_ids"] and split["target_tokens"] > 0
                and split["stored_tokens"] - split["window_count"] == split["target_tokens"],
                f"invalid prepared {name} accounting")
        counts[name] = {"rows": len(split["document_ids"]), "windows": split["window_count"],
                        "targets": split["target_tokens"], "artifact": split["artifact"]}
    # Selected shard contents are independently checked by Rust when used. Do
    # not open the held-out test shard during campaign setup or model selection.
    return {"manifest": str(manifest_path), "manifest_sha256": identity,
            "tokenizer_sha256": manifest["tokenizer"]["artifact"]["sha256"],
            "codec": str(codec), "codec_sha256": lineage["codec"]["sha256"],
            "lineage_sha256": source["sha256"], "width": width, "splits": counts}


def fixed_configs(support):
    configs = {route: support["read_json"](SHARED_CONFIG / filename) for route, filename in ROUTES.items()}
    model = {"width": 64, "heads": 4, "kv_heads": 4, "head_dim": 16, "layers": 2, "ffn_width": 128,
             "vocab_size": VOCAB, "max_positions": CONTEXT, "rotary_dim": 16, "rotary_base": 10000}
    require(all(c["schema_version"] == 1 and c["model"] == model for c in configs.values())
            and configs["exact"]["attention"] == {"mode": "exact"}
            and configs["exact"]["execution"] == {"device": "flex"}
            and configs["composed"]["attention"] == {"mode": "race_paper_ratio", "semantics_version": 1,
                                                      "tables": 3, "planes_per_table": 3, "beta": {"kind": "learned"}}
            and configs["composed"]["execution"] == {"device": "flex", "reference_budget_bytes": 1073741824},
            "checked-in route configurations differ from the frozen TinyStories model")
    return configs


class Campaign:
    def __init__(self, output, plan, support, summarize, binary, evaluator, environment, memory):
        self.output = output
        self.plan = plan
        self.support = support
        self.summarize = summarize
        self.binary = binary
        self.evaluator = evaluator
        self.env = environment
        self.memory = memory
        self.read = support["read_json"]
        self.write = support["write_json"]
        self.digest = support["digest"]
        self.dataset = plan["data"]
        self.train = self.dataset["splits"]["train"]
        self.steps_per_epoch = math.ceil(self.train["windows"] / BATCH)

    def call(self, binary, args, destination, deadline):
        timeout = remaining(deadline)
        try:
            invocation = self.support["call"](
                Path(sys.executable).resolve(),
                [Path(__file__).resolve(), "--worker-exec", deadline, os.getpid(), binary, *args],
                destination, self.env, timeout=timeout, sample_interval=5, memory_limit=self.memory,
            )
        except Exception:
            remaining(deadline)
            raise
        remaining(deadline)
        events = invocation["resources"]["cgroup_memory_delta"]
        require(not any(events.get(key, 0) for key in ("max", "oom", "oom_kill")),
                f"memory boundary was hit during {destination}")
        self.write(destination.with_suffix(".invocation.json"), invocation)
        return invocation

    def progress(self, epoch, step, windows, targets):
        return {"schema_version": 1, "manifest_sha256": self.dataset["manifest_sha256"],
                "tokenizer_sha256": self.dataset["tokenizer_sha256"], "window_width": self.dataset["width"],
                "completed_epochs": epoch, "optimizer_steps": step, "schedule_step": step,
                "trained_windows": windows, "trained_input_count": targets, "trained_supervised_count": targets,
                "trained_microbatches": step, "optimizer_config": self.support["ADAMW"], "options": OPTIONS}

    def model_manifest(self, directory, model_manifest, route):
        expected = self.plan["configs"][route]
        require(model_manifest["schema_version"] == 1 and model_manifest["kind"] == "model_export"
                and model_manifest["position_policy"] == "absolute_zero_based"
                and model_manifest["model"] == expected["model"]
                and model_manifest["attention"] == expected["attention"],
                f"model manifest differs from the frozen route: {directory}")
        member = self.support["read_member"]
        config = member(directory, model_manifest["config"], "config.json")
        tokenizer = member(directory, model_manifest["tokenizer"]["artifact"], "tokenizer.json")
        member(directory, model_manifest["model_record"], "model.bpk")
        require(self.read(config) == expected and self.digest(tokenizer) == self.dataset["tokenizer_sha256"],
                f"model settings or tokenizer differs: {directory}")

    def checkpoint(self, path, kind, route):
        manifest_path = path / "manifest.json"
        manifest = self.read(manifest_path)
        require(manifest["schema_version"] == 1 and manifest["kind"] == kind,
                f"unexpected checkpoint kind or schema: {path}")
        self.model_manifest(path, manifest["model"], route)
        member = self.support["read_member"]
        member(path, manifest["optimizer"], "optim.bpk")
        payload = self.read(member(path, manifest["progress"], "progress.json"))
        if kind == "update_restart":
            return payload["progress"], payload["cursor"], self.digest(manifest_path)
        return payload, None, self.digest(manifest_path)

    def score(self, directory, model, split, route, deadline):
        results = directory / f"{split}.json"
        self.call(self.evaluator, ["--model", model, "--data", self.dataset["manifest"], "--split", split,
                                  "--length-aware", "--batch-size", BATCH], results, deadline)
        return self.read_score(results, model, split, route)

    def read_score(self, path, model, split, route):
        manifest = model / "manifest.json"
        self.model_manifest(model, self.read(manifest), route)
        result = self.read(path)
        require(set(result) == {"model_manifest_sha256", "dataset_manifest_sha256", "tokenizer_sha256", "config", split}
                and result["model_manifest_sha256"] == self.digest(manifest)
                and result["dataset_manifest_sha256"] == self.dataset["manifest_sha256"]
                and result["tokenizer_sha256"] == self.dataset["tokenizer_sha256"]
                and result["config"] == self.plan["configs"][route],
                f"{split} evaluation provenance differs")
        stats = result[split]
        targets = self.dataset["splits"][split]["targets"]
        require(stats["supervised_count"] == targets
                and stats["batch_count"] == math.ceil(self.dataset["splits"][split]["windows"] / BATCH)
                and 0 <= stats["correct_count"] <= targets and math.isfinite(stats["nll_sum"]) and stats["nll_sum"] >= 0
                and math.isclose(stats["mean_nll"], stats["nll_sum"] / targets)
                and math.isclose(stats["perplexity"], math.exp(stats["mean_nll"]))
                and math.isclose(stats["accuracy"], stats["correct_count"] / targets),
                f"{split} result has invalid target accounting")
        return stats

    def relative(self, path):
        return path.relative_to(self.output).as_posix()

    def path(self, name):
        path = (self.output / name).resolve()
        require(path.is_relative_to(self.output), "campaign member escaped the output directory")
        return path

    def scan_epoch(self, segments, epoch, deadline):
        """Verify one epoch prefix and hash precisely the accepted lines of each attempt."""
        step = (epoch - 1) * self.steps_per_epoch
        windows = targets = 0
        loss = 0.0
        verified = []
        for segment in segments:
            path = self.path(segment["file"])
            require(segment["first_step"] == step + 1, "accepted trace segments have a gap or overlap")
            prefix_hash = sha256()
            with path.open("rb") as stream:
                for expected in range(segment["first_step"], segment["last_step"] + 1):
                    if expected % 128 == 0:
                        remaining(deadline)
                    line = stream.readline()
                    require(line.endswith(b"\n"), f"trace is missing a complete committed row at step {expected}")
                    row = json.loads(line)
                    selected = row["selected_windows"]
                    require(row["step"] == expected and row["epoch"] == epoch and row["microbatch_count"] == 1
                            and len(row["microbatches"]) == 1 and 0 < len(selected) <= BATCH
                            and row["microbatches"][0]["selected_windows"] == selected
                            and math.isclose(row["applied_learning_rate"], RATE * min(expected, WARMUP) / WARMUP)
                            and row["input_count"] == row["supervised_count"] > 0
                            and row["gradient_tensors"] > 0 and math.isfinite(row["nll_sum"]) and row["nll_sum"] >= 0,
                            f"invalid epoch trace row at step {expected}")
                    require(all(isinstance(w["document_id"], str) and w["document_id"].startswith("0-train-")
                                and type(w["start"]) is int and w["start"] >= 0
                                and w["start"] % self.dataset["width"] == 0 for w in selected),
                            f"invalid training window identity at step {expected}")
                    targets += row["supervised_count"]
                    windows += len(selected)
                    loss += row["nll_sum"]
                    prefix_hash.update(line)
                    step = expected
            fingerprint = prefix_hash.hexdigest()
            require(segment.get("prefix_sha256", fingerprint) == fingerprint, f"accepted trace was changed: {path}")
            verified.append({**segment, "prefix_sha256": fingerprint})
        remaining(deadline)
        return verified, step, windows, targets, loss

    def check_frontier(self, attempt, metadata, checkpoint, kind, route, epoch, deadline):
        """Match persisted progress to its complete trace prefix, with no credit for tails."""
        progress, cursor, manifest_hash = self.checkpoint(checkpoint, kind, route)
        step = progress["optimizer_steps"]
        end = epoch * self.steps_per_epoch
        require(metadata["first_step"] <= step <= end, f"checkpoint outside current attempt: {checkpoint}")
        if kind == "update_restart":
            # Rust resumes the next epoch when a restart already reached the
            # boundary. Only native completed-epoch bundles can be scored.
            require(step < end and checkpoint.name == f"step-{step:010}", "restart is at or past the epoch boundary")
        segments = [*metadata["prefix"],
                    {"file": self.relative(attempt / "steps.jsonl"),
                     "first_step": metadata["first_step"], "last_step": step}]
        verified, last, windows, targets, loss = self.scan_epoch(segments, epoch, deadline)
        completed = epoch if kind == "epoch_checkpoint" else epoch - 1
        require(last == step and (kind != "epoch_checkpoint" or
                (step == end and windows == self.train["windows"] and targets == self.train["targets"])),
                "completed checkpoint does not cover all planned epoch work")
        require(progress == self.progress(completed, step, (epoch - 1) * self.train["windows"] + windows,
                                          (epoch - 1) * self.train["targets"] + targets),
                "checkpoint counters do not match the trace frontier")
        if cursor is not None:
            fingerprint = cursor["epoch_order_sha256"]
            require(cursor["windows_in_epoch"] == windows and cursor["length_aware"]
                    and cursor["length_bucket_size"] == BUCKET
                    and len(fingerprint) == 32 and all(type(n) is int and 0 <= n <= 255 for n in fingerprint),
                    "restart cursor differs from the admitted batch plan")
        return {"path": self.relative(checkpoint), "manifest_sha256": manifest_hash, "step": step,
                "segments": verified, "targets": targets, "windows": windows, "nll_sum": loss}

    def attempt_epoch(self, directory, route, epoch, prior, resume, deadline):
        attempts = sorted(directory.glob("train-attempt-[0-9][0-9][0-9][0-9]"))
        attempt_number = int(attempts[-1].name.rsplit("-", 1)[1]) + 1 if attempts else 1
        previous = self.path(prior["checkpoint"]["path"]) if prior else None
        prefix = []
        first = (epoch - 1) * self.steps_per_epoch + 1
        if attempts:
            require(resume, "epoch was previously launched. Explicit --resume is required")
        admitted = []
        for attempt in attempts:
            if (attempt / "attempt.json").is_file():
                admitted.append(attempt)
            else:
                require(not any((attempt / name).exists() for name in
                                ("training.cmd", "training.json", "steps.jsonl", "checkpoint", "restart")),
                        f"training evidence has no attempt metadata: {attempt}")
        if admitted:
            last = admitted[-1]
            metadata = self.read(last / "attempt.json")
            boundary = last / "checkpoint"
            rejections = []
            if (boundary / "manifest.json").is_file():
                try:
                    return self.check_frontier(last, metadata, boundary, "epoch_checkpoint", route, epoch, deadline)
                except Deadline:
                    raise
                except (KeyError, OSError, ValueError) as error:
                    rejections.append({"path": self.relative(boundary), "reason": str(error)})
            restarts = reversed(sorted((last / "restart").glob("step-[0-9]*")))
            for checkpoint in restarts:
                try:
                    frontier = self.check_frontier(last, metadata, checkpoint, "update_restart", route, epoch, deadline)
                except Deadline:
                    raise
                except (KeyError, OSError, ValueError) as error:
                    rejections.append({"path": self.relative(checkpoint), "reason": str(error)})
                    continue
                previous = checkpoint
                prefix = frontier["segments"]
                first = frontier["step"] + 1
                break
            # A failed resumed attempt might make no new durable checkpoint.
            # Keep using its already verified starting point and prefix.
            if not prefix and metadata["start"] is not None:
                saved = metadata["start"]
                previous = self.path(saved["path"])
                progress, _, manifest_hash = self.checkpoint(previous, saved["kind"], route)
                require(manifest_hash == saved["manifest_sha256"]
                        and progress["optimizer_steps"] + 1 == metadata["first_step"],
                        "previous attempt recovery checkpoint was changed")
                prefix, end, _, _, _ = self.scan_epoch(metadata["prefix"], epoch, deadline)
                require(end + 1 == metadata["first_step"], "previous attempt's accepted prefix was changed")
                first = metadata["first_step"]
            if previous is None and (last / "training.cmd").exists():
                if rejections:
                    self.write(directory / f"recovery-rejected-{len(list(directory.glob('recovery-rejected-*.json'))) + 1:04}.json",
                               {"rejections": rejections})
                raise ValueError("no recoverable committed prefix. No new training launch from step zero")
        else:
            rejections = []

        attempt = directory / f"train-attempt-{attempt_number:04}"
        attempt.mkdir()
        start = None
        if previous is not None:
            kind = "update_restart" if prefix else "epoch_checkpoint"
            progress, _, manifest_hash = self.checkpoint(previous, kind, route)
            require(progress["optimizer_steps"] + 1 == first, "resume start step differs from its checkpoint")
            start = {"path": self.relative(previous), "kind": kind, "manifest_sha256": manifest_hash}
        metadata = {"first_step": first, "prefix": prefix, "start": start, "rejected_restarts": rejections}
        self.write(attempt / "attempt.json", metadata)
        launch_gate()
        print(f"{route} epoch {epoch}: attempt {attempt_number}, first update {first:,}", flush=True)
        shared = ["--data", self.dataset["manifest"], "--epochs", 1, "--length-aware",
                  "--length-bucket-size", BUCKET, "--prefetch-batches", PREFETCH, "--step-log", attempt / "steps.jsonl",
                  "--restart-dir", attempt / "restart", "--restart-every-seconds", self.plan["restart_seconds"],
                  "--save", attempt / "checkpoint"]
        if previous is None:
            command = ["train-epochs", "--config", self.output / f"{route}.config.json",
                       "--batch-size", BATCH, "--learning-rate", RATE, "--accumulation-steps", 1,
                       "--warmup-updates", WARMUP, "--data-seed", SEEDS["data_seed"],
                       "--weight-seed", SEEDS["weight_seed"], "--plane-seed", SEEDS["plane_seed"], *shared]
        else:
            command = ["resume", "--checkpoint", previous, *shared]
        self.call(self.binary, command, attempt / "training.json", deadline)
        complete = self.check_frontier(attempt, metadata, attempt / "checkpoint", "epoch_checkpoint", route, epoch, deadline)
        report = self.read(attempt / "training.json")
        checkpoint_progress, _, _ = self.checkpoint(attempt / "checkpoint", "epoch_checkpoint", route)
        require(report["config"] == self.plan["configs"][route] and report["steps"] == []
                and report["initial_progress"]["optimizer_steps"] == first - 1
                and report["progress"] == checkpoint_progress,
                "training command report differs from its completed checkpoint")
        return complete

    def run_epoch(self, route, epoch, prior, resume, deadline):
        directory = self.output / route / f"epoch-{epoch:02}"
        directory.mkdir(exist_ok=True)
        path = directory / "complete.json"
        if path.is_file():
            result = self.read(path)
            model = self.path(result["model"])
            stats = self.read_score(self.path(result["validation_report"]), model, "validation", route)
            require(result["validation"] == stats, "archived validation score changed")
            checkpoint = result["checkpoint"]
            progress, _, identity = self.checkpoint(self.path(checkpoint["path"]), "epoch_checkpoint", route)
            require(identity == checkpoint["manifest_sha256"] and progress["completed_epochs"] == epoch,
                    "archived completed epoch checkpoint changed")
            return result
        frontier = self.attempt_epoch(directory, route, epoch, prior, resume, deadline)
        evaluation_count = len(list(directory.glob("evaluation-attempt-*")))
        evaluation = directory / f"evaluation-attempt-{evaluation_count + 1:04}"
        evaluation.mkdir()
        model = evaluation / "model"
        checkpoint = self.path(frontier["path"])
        self.call(self.binary, ["export-model", "--checkpoint", checkpoint, "--output", model],
                  evaluation / "export.json", deadline)
        manifest = self.read(model / "manifest.json")
        require(manifest["model_record"]["sha256"] == self.read(checkpoint / "manifest.json")["model"]["model_record"]["sha256"],
                "exported model differs from its selected checkpoint")
        stats = self.score(evaluation, model, "validation", route, deadline)
        remaining(deadline)
        result = {"epoch": epoch, "checkpoint": frontier, "model": self.relative(model),
                  "validation_report": self.relative(evaluation / "validation.json"), "validation": stats}
        self.write(path, result)
        print(f"{route} epoch {epoch}: validation perplexity {stats['perplexity']:.4f}", flush=True)
        return result

    def run_route(self, route, resume):
        directory = self.output / route
        directory.mkdir(exist_ok=True)
        done = directory / "complete.json"
        if done.is_file():
            result = self.read(done)
            require(result["route"] == route and result["status"] == "completed"
                    and 0 < result["wall_ns"] <= self.plan["wall_seconds"] * NS
                    and len(result["epochs"]) == self.plan["epochs"], "invalid route completion record")
            # Recheck published artifacts on recovery. No completed route is
            # relaunched, and this proof is separate from its recorded wall.
            for epoch, prior in enumerate(result["epochs"], 1):
                require((directory / f"epoch-{epoch:02}/complete.json").is_file()
                        and self.run_epoch(route, epoch, None, False, clock() + 120 * NS) == prior,
                        "completed route epoch receipt changed")
            require(self.route_work(result["epochs"], clock() + 180 * NS) == result["work"],
                    "completed route committed trace changed")
            best = min(result["epochs"], key=lambda item: (item["validation"]["mean_nll"], item["epoch"]))
            require(result["best_epoch"] == best["epoch"], "completed route validation selection changed")
            return result
        started = directory / "started.json"
        if started.is_file():
            require(resume, "route already started. Explicit --resume is required")
            timer = self.read(started)
        else:
            timer = {"started_utc": self.support["now"](), "boot_id": boot_id(), "start_ns": clock()}
            self.write(started, timer)
        require(timer["boot_id"] == boot_id(), "route deadline cannot be resumed across Linux boots")
        deadline = timer["start_ns"] + self.plan["wall_seconds"] * NS
        epochs = []
        try:
            remaining(deadline)
            for epoch in range(1, self.plan["epochs"] + 1):
                if route == "exact":
                    require((self.output / "composed/complete.json").is_file(),
                            "completed validated composed RACE run required before Exact")
                previous = epochs[-1] if epochs else None
                epochs.append(self.run_epoch(route, epoch, previous, resume, deadline))
            work = self.route_work(epochs, deadline)
            remaining(deadline)
            wall = clock() - timer["start_ns"]
            require(wall <= self.plan["wall_seconds"] * NS, "route deadline expired before completed receipt")
            best = min(epochs, key=lambda item: (item["validation"]["mean_nll"], item["epoch"]))
            result = {"route": route, "status": "completed", "started_utc": timer["started_utc"],
                      "completed_utc": self.support["now"](), "wall_ns": wall, "epochs": epochs,
                      "work": work, "best_epoch": best["epoch"],
                      "end_to_end_targets_per_second": work["targets"] * NS / wall}
            self.write(done, result)
            return result
        except (Exception, KeyboardInterrupt) as error:
            status = "deadline" if clock() >= deadline else "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            failed = directory / f"stop-{len(list(directory.glob('stop-*.json'))) + 1:04}.json"
            self.write(failed, {"route": route, "status": status, "wall_ns": clock() - timer["start_ns"],
                                "epochs_completed_and_scored": len(epochs), "error": str(error)})
            raise

    def route_work(self, epochs, deadline):
        segments = [segment for item in epochs for segment in item["checkpoint"]["segments"]]
        trace = TracePrefix(self, segments, deadline)
        work = self.summarize(trace)
        work["workload_sha256"] = trace.workload_hash.hexdigest()
        require(work["targets"] == self.train["targets"] * len(epochs)
                and work["steps"] == self.steps_per_epoch * len(epochs), "completed route trace differs from declared work")
        return work


class TracePrefix:
    """Adapter for the pilot's streaming validator over immutable accepted ranges."""

    def __init__(self, campaign, segments, deadline):
        self.campaign = campaign
        self.segments = segments
        self.deadline = deadline
        self.workload_hash = sha256()

    @contextmanager
    def open(self, *, encoding):
        lines = self.lines(encoding)
        try:
            yield lines
        finally:
            lines.close()

    def lines(self, encoding):
        for segment in self.segments:
            prefix_hash = sha256()
            with self.campaign.path(segment["file"]).open("rb") as stream:
                for step in range(segment["first_step"], segment["last_step"] + 1):
                    if step % 128 == 0:
                        remaining(self.deadline)
                    line = stream.readline()
                    require(line.endswith(b"\n"), f"missing committed route trace row at step {step}")
                    prefix_hash.update(line)
                    row = json.loads(line)
                    fields = [row[key] for key in ("step", "epoch", "selected_windows", "input_count",
                                                    "supervised_count", "microbatch_count", "applied_learning_rate")]
                    self.workload_hash.update(json.dumps(fields, separators=(",", ":")).encode() + b"\n")
                    yield line.decode(encoding)
            require(prefix_hash.hexdigest() == segment["prefix_sha256"], "accepted trace changed")


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()


def interrupted(_signal, _frame):
    raise KeyboardInterrupt("TinyStories runner interrupted")


def generation(campaign, route, model, directory, deadline):
    # Use the identical full-prefix greedy logits path on each route.
    from tokenizers import Tokenizer

    codec = Path(campaign.dataset["codec"])
    require(campaign.digest(codec) == campaign.dataset["codec_sha256"], "codec changed before generation")
    tokenizer = Tokenizer.from_file(str(codec))
    bridge = campaign.read(model / "tokenizer.json")
    require(bridge["byte_bpe_sha256"] == campaign.dataset["codec_sha256"]
            and tokenizer.get_vocab_size() == VOCAB, "model codec differs before generation")
    ids = bridge["special_ids"]
    prompt = [ids["bos"], *tokenizer.encode(PROMPT, add_special_tokens=False).ids]
    require(not any(token in ids.values() for token in prompt[1:]) and len(prompt) + GENERATED_TOKENS <= CONTEXT,
            "common prompt contains reserved IDs or exceeds the context")
    identity = campaign.digest(model / "manifest.json")
    output = []
    mode = "exact" if route == "exact" else "paper-ratio-learned"
    for index in range(GENERATED_TOKENS):
        scores = directory / f"logits-{index:02}.json"
        campaign.call(campaign.binary, ["logits", "--model", model, "--tokenizer", model / "tokenizer.json",
                                        "--tokens", ",".join(map(str, prompt + output))], scores, deadline)
        report = campaign.read(scores)
        logits = report["logits"]
        require(report["manifest_sha256"] == identity and report["tokenizer_sha256"] == campaign.dataset["tokenizer_sha256"]
                and report["token_count"] == len(prompt) + len(output)
                and report["start_position"] == 0 and report["mode"] == mode
                and len(logits) == VOCAB and all(math.isfinite(x) for x in logits),
                "generation scores disagree with the matched full-prefix request")
        token = max((i for i in range(VOCAB) if i not in (ids["pad"], ids["bos"])), key=logits.__getitem__)
        output.append(token)
        if token == ids["eos"]:
            break
    return {"prompt": PROMPT, "prompt_ids": prompt, "generated_ids": output, "continuation": tokenizer.decode(output),
            "stop_reason": "eos" if output[-1] == ids["eos"] else "token_limit",
            "model_manifest_sha256": identity, "decoding": "greedy_full_prefix", "max_new_tokens": GENERATED_TOKENS}


def finish_pair(campaign, routes):
    first, second = routes.values()
    require(all(first["work"][k] == second["work"][k]
                for k in ("targets", "steps", "ordered_windows_sha256", "workload_sha256")),
            "routes consumed different ordered batches or supervised work")
    require(all(a["checkpoint"]["windows"] == b["checkpoint"]["windows"]
                and a["checkpoint"]["targets"] == b["checkpoint"]["targets"]
                for a, b in zip(first["epochs"], second["epochs"], strict=True)),
            "routes consumed different epoch work")
    ready = campaign.output / "paired-training.json"
    selection = {"criteria": "minimum validation mean NLL, with earliest epoch breaking ties",
                 "routes": {route: result["best_epoch"] for route, result in routes.items()},
                 "paired_workload_sha256": first["work"]["workload_sha256"]}
    if ready.is_file():
        require(campaign.read(ready) == selection, "paired selection changed")
    else:
        campaign.write(ready, selection)
    final = campaign.output / "summary.json"
    if final.is_file():
        return campaign.read(final)

    start = clock()
    # Test and qualitative text generation are outside the two route training
    # deadlines. They run only after both independent selections are frozen.
    deadline = start + 1800 * NS
    tail = {}
    for route, result in routes.items():
        chosen = result["epochs"][result["best_epoch"] - 1]
        model = campaign.path(chosen["model"])
        post = campaign.output / route / "post-pair"
        post.mkdir(exist_ok=True)
        test = post / "test.json"
        test_claim = post / "test-started.json"
        if test_claim.is_file():
            # Avoid reading test twice even after a partial process result.
            # Only a fully received and verified result can be adopted.
            require(test.is_file(), f"{route} test evaluation already attempted with no completed result")
            require(campaign.read(test_claim)["model_manifest_sha256"] == campaign.digest(model / "manifest.json"),
                    f"{route} test evaluated a different selected model")
            stats = campaign.read_score(test, model, "test", route)
        else:
            campaign.write(test_claim, {"started_utc": campaign.support["now"](),
                                        "model_manifest_sha256": campaign.digest(model / "manifest.json")})
            stats = campaign.score(post, model, "test", route, deadline)
        decoded = post / "generation.json"
        if decoded.is_file():
            text = campaign.read(decoded)
        else:
            generate = post / "decoding"
            require(not generate.exists(), f"{route} text generation already started and did not complete")
            generate.mkdir()
            text = generation(campaign, route, model, generate, deadline)
            campaign.write(decoded, text)
        tail[route] = {"epoch": chosen["epoch"], "test": stats, "generation": text}
    report = {"schema_version": 1, "scope": campaign.plan["scope"], "status": "complete",
              "campaign": campaign.plan, "route_order": list(ROUTES), "runs": routes, "selection": selection,
              "post_pair": tail, "post_pair_wall_ns": clock() - start}
    campaign.write(final, report)
    return report


def launch_gate():
    import yaml

    manifest = yaml.safe_load((ROOT / "docs/race/tinystories_comparison.yaml").read_bytes())
    require(manifest.get("launch_status") == "ready",
            f"TinyStories training launch is not approved in the live manifest: {manifest.get('launch_status')!r}")
    expected = {
        "dataset": {"train_rows": ROWS, "context_max": CONTEXT, "vocabulary_size": VOCAB},
        "training": {"routes": {route: f"../../race/configs/tinystories/{name}" for route, name in ROUTES.items()},
                     "route_order": list(ROUTES), "backend": "flex", "dtype": "FP32",
                     "effective_cpu_workers": EFFECTIVE_CPUS, "rayon_threads": WORKERS,
                     "batch_size_candidate": BATCH, "length_bucket_size_candidate": BUCKET,
                     "prefetched_batches_candidate": PREFETCH, "accumulation_steps": OPTIONS["accumulation_steps"],
                     "initial_epochs_candidate": INITIAL_EPOCHS, "max_epochs": MAX_EPOCHS,
                     "route_wall_limit_hours": LIMIT // 3600, "restart_every_seconds": RESTART_SECONDS,
                     "optimizer": "AdamW", "peak_lr": RATE, "warmup_updates": WARMUP,
                     "seeds": {name.removesuffix("_seed"): value for name, value in SEEDS.items()}},
    }
    for section, values in expected.items():
        settings = manifest.get(section, {})
        require(isinstance(settings, dict), f"invalid TinyStories launch plan section {section}")
        for name, value in values.items():
            actual = settings.get(name)
            require(type(actual) is type(value) and actual == value,
                    f"TinyStories launch plan {section}.{name} differs: expected {value!r}, got {actual!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scored", action="store_true", help="Run the one-million-row pair after live launch approval")
    mode.add_argument("--smoke", action="store_true", help="Bounded non-scored run on a separate small prepared dataset")
    parser.add_argument("--data", required=True, type=Path, help="Prepared TinyStories manifest.json path")
    parser.add_argument("--output", required=True, type=Path, help="Ignored target run directory")
    parser.add_argument("--epochs", type=int, default=INITIAL_EPOCHS,
                        choices=range(1, MAX_EPOCHS + 1), help="Common completed-epoch count")
    parser.add_argument("--resume", action="store_true", help="Explicitly resume an existing campaign from verified records")
    parser.add_argument("--build-receipt", type=Path, help="Checked release build receipt binding both executables")
    parser.add_argument("--binary", type=Path, default=TARGET / "release/race-language-model")
    parser.add_argument("--evaluator", type=Path, default=TARGET / "release/examples/race-quality-eval")
    args = parser.parse_args()

    # Check the live hold before opening large inputs or claiming an output directory.
    launch_gate()
    require(args.scored or args.epochs == 1, "smoke is limited to one epoch")
    require(not args.scored or args.build_receipt is not None,
            "scored mode requires a checked release build receipt")
    output = args.output.resolve()
    require(output != TARGET and output.is_relative_to(TARGET), "output must be inside the ignored target directory")
    binary, evaluator = args.binary.resolve(), args.evaluator.resolve()
    support, summarize, prep = support_functions()
    COORDINATION.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, interrupted)
    with exclusive(OWNER_LOCK):
        # Refuse a new controller while an earlier worker still owns its process lock.
        with exclusive(WORKER_LOCK):
            pass
        claim = support["read_json"](CLAIM) if args.scored and CLAIM.exists() else None
        if claim is not None:
            require(args.resume and claim["output"] == str(output),
                    "the sole scored pair is already claimed. Resume its exact output directory")
        if args.resume:
            require(output.is_dir() and (output / "campaign.json").is_file(),
                    "resume requires an existing initialized campaign")
            require(not args.scored or CLAIM.is_file(), "scored resume requires its original campaign claim")
        else:
            require(not output.exists(), "campaign output already exists. Use explicit --resume")
        host = support["capture_host"](binary, evaluator)
        require(host["worker_count"] == EFFECTIVE_CPUS if args.scored else host["worker_count"] >= WORKERS,
                "TinyStories worker admission failed")
        if args.build_receipt is not None:
            host["build"] = support["checked_release"](args.build_receipt.resolve(), host)
        dataset = prepared_dataset(args.data.resolve(), args.scored, support, prep)
        if claim is not None:
            require(claim["manifest_sha256"] == dataset["manifest_sha256"], "claimed scored corpus changed")
        env = support["worker_environment"](host)
        env.update(RAYON_NUM_THREADS=str(WORKERS), OMP_NUM_THREADS=str(WORKERS))
        memory = support["fit_memory_budget"]()["process_address_limit_bytes"]
        plan = {"schema_version": 1, "scope": "scored" if args.scored else "bounded_smoke",
                "data": dataset, "configs": fixed_configs(support), "host": host, "options": OPTIONS,
                "batch_bucket_size": BUCKET, "prefetch_batches": PREFETCH, "rayon_threads": WORKERS,
                "epochs": args.epochs, "wall_seconds": LIMIT if args.scored else 180,
                "restart_seconds": RESTART_SECONDS if args.scored else 1,
                "binary": str(binary), "evaluator": str(evaluator),
                "runner_sha256": support["digest"](Path(__file__).resolve()),
                "memory_address_limit_bytes": memory}
        if args.resume:
            saved = support["read_json"](output / "campaign.json")
            require(memory >= saved["memory_address_limit_bytes"], "less memory headroom than the frozen run requires")
            memory = plan["memory_address_limit_bytes"] = saved["memory_address_limit_bytes"]
            require(saved == plan, "frozen campaign configuration or binaries changed")
        else:
            output.mkdir(parents=True)
            support["write_json"](output / "campaign.json", plan)
            for route in ROUTES:
                support["write_json"](output / f"{route}.config.json", plan["configs"][route])
            if args.scored:
                support["write_json"](CLAIM, {"output": str(output), "manifest_sha256": dataset["manifest_sha256"]})
        require(all(support["read_json"](output / f"{route}.config.json") == plan["configs"][route] for route in ROUTES),
                "a published route configuration changed")
        campaign = Campaign(output, plan, support, summarize, binary, evaluator, env, memory)
        runs = {route: campaign.run_route(route, args.resume) for route in ROUTES}
        finish_pair(campaign, runs)
        print(f"TinyStories {plan['scope']} pair complete: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["--worker-exec"]:
            worker_exec(sys.argv[2:])
        else:
            main()
    except (Exception, KeyboardInterrupt) as error:
        print(f"TinyStories: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
