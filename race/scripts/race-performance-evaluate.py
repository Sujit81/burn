#!/usr/bin/env python3
"""Run, verify and report the paired Flex training campaign on prepared local data."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import platform
from random import Random
import subprocess
import sys
from tempfile import NamedTemporaryFile, mkdtemp
from time import get_clock_info, monotonic_ns

try:
    import resource
except ImportError:
    resource = None

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER = ROOT / "examples/race-language-model/fixtures/tokenizer.json"
DATASET_SEED = 17
CORPUS_SEED = 123
SEEDS = {"data_seed": 29, "weight_seed": 42, "plane_seed": 99}
BATCH = 2
RATE = 0.001
WARMUP = 2
NANOSECOND = 10**9
SCORED_SECONDS = 3600
WIDTHS = (256, 1024)
FIT_WIDTHS = (*WIDTHS, 2048, 4096, 8192)
ROUTES = ("exact", "composed")
EXECUTION_ORDER = [{"width": width, "route": route} for route in ROUTES for width in WIDTHS]
SHARED_PARAMETERS = 74_048
FEATURES = ["flex", "autodiff"]
LABELS = {"exact": "Burn Exact", "composed": "Composed RACE"}
ADAMW = {
    "amsgrad": False, "beta_1": 0.9, "beta_2": 0.999, "cautious_weight_decay": False,
    "epsilon": 1e-5, "grad_clipping": None, "weight_decay": 0.0001,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    require(not path.exists(), f"Refusing to replace {path}")
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", prefix=f".{path.name}-", dir=path.parent,
                                delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def now():
    return datetime.now(timezone.utc).isoformat()


def read_member(directory, member, name):
    require(member["file"] == name and Path(name).name == name, f"Unexpected member {member}")
    path = directory / name
    require(path.stat().st_size == member["bytes"] and digest(path) == member["sha256"],
            f"Artifact checksum mismatch for {path}")
    return path


def config_for(width, route):
    model = {"width": 64, "heads": 4, "kv_heads": 4, "head_dim": 16, "layers": 2,
             "ffn_width": 128, "vocab_size": 64, "max_positions": width,
             "rotary_dim": 16, "rotary_base": 10000}
    execution = {"device": "flex"}
    attention = {"mode": "exact"}
    if route == "composed":
        attention = {"mode": "race_paper_ratio", "semantics_version": 1, "tables": 3,
                     "planes_per_table": 3, "beta": {"kind": "learned"}}
        execution["reference_budget_bytes"] = (64 if width in WIDTHS else 512) * 2**20
    return {"schema_version": 1, "model": model, "attention": attention, "execution": execution}


def optional_text(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def key_values(path, delimiter=None):
    rows = (optional_text(path) or "").splitlines()
    pairs = (row.split(delimiter, 1) for row in rows)
    return {parts[0].strip(): parts[1].strip() for parts in pairs if len(parts) == 2}


def cgroup_directory():
    root = Path("/sys/fs/cgroup")
    path = next((line[3:] for line in (optional_text("/proc/self/cgroup") or "").splitlines()
                 if line.startswith("0::")), "/")
    current = (root / path.lstrip("/")).resolve()
    return current if current.is_relative_to(root) and current.is_dir() else root


def integer_stats(path):
    return {key: int(value) for key, value in key_values(path).items() if value.isdecimal()}


def counter_delta(before, after):
    return {key: value - before[key] for key, value in after.items()
            if key in before and value >= before[key]}


def proc_sample(pid, elapsed_ns):
    directory = Path("/proc") / str(pid)
    status = key_values(directory / "status", ":")
    stat = optional_text(directory / "stat")
    if not status:
        return None
    fields = stat.rpartition(")")[2].split() if stat else []
    rss = status.get("VmRSS", "").split()
    return {"elapsed_ns": elapsed_ns, "rss_bytes": int(rss[0]) * 1024 if rss else None,
            "threads": int(status["Threads"]) if "Threads" in status else None,
            "cpu_ticks": sum(map(int, fields[11:13])) if len(fields) > 12 else None}


def usage_delta(previous):
    if previous is None:
        return {}
    current = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "user_cpu_ns": round((current.ru_utime - previous.ru_utime) * NANOSECOND),
        "system_cpu_ns": round((current.ru_stime - previous.ru_stime) * NANOSECOND),
        "minor_faults": current.ru_minflt - previous.ru_minflt,
        "major_faults": current.ru_majflt - previous.ru_majflt,
        "voluntary_switches": current.ru_nvcsw - previous.ru_nvcsw,
        "involuntary_switches": current.ru_nivcsw - previous.ru_nivcsw,
        "block_reads": current.ru_inblock - previous.ru_inblock,
        "block_writes": current.ru_oublock - previous.ru_oublock,
    }


def limit_address_space(limit):
    def apply():
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    return apply


def call(binary, arguments, output, environment, timeout=120, *, memory_limit=None, sample_interval=5):
    command = [str(binary), *map(str, arguments)]
    output.with_suffix(".cmd").write_text(json.dumps(command) + "\n", encoding="utf-8")
    started = now()
    wall = monotonic_ns()
    stderr = output.with_suffix(".stderr")
    sample_path = output.with_suffix(".resource.jsonl")
    cgroup = cgroup_directory()
    before = {name: integer_stats(cgroup / name) for name in ("cpu.stat", "memory.events")}
    usage = resource.getrusage(resource.RUSAGE_CHILDREN) if resource is not None else None
    samples = []
    with output.open("xb") as out, stderr.open("xb") as err:
        with sample_path.open("x", encoding="utf-8", buffering=1) as telemetry:
            child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=out, stderr=err,
                                     preexec_fn=limit_address_space(memory_limit) if memory_limit else None)
            try:
                while True:
                    since_launch = monotonic_ns() - wall
                    if (sample := proc_sample(child.pid, since_launch)) is not None:
                        samples.append(sample)
                        telemetry.write(json.dumps(sample) + "\n")
                    remaining = timeout - since_launch / NANOSECOND
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(command, timeout)
                    try:
                        code = child.wait(timeout=min(sample_interval, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                child.kill()
                child.wait()
                raise
    elapsed = monotonic_ns() - wall
    require(code == 0, f"{command[1]} failed with {code}. See {stderr}")
    resources = {
        **usage_delta(usage),
        "sampled_rss_peak_bytes": max((row["rss_bytes"] for row in samples if row["rss_bytes"] is not None), default=None),
        "sampled_threads_peak": max((row["threads"] for row in samples if row["threads"] is not None), default=None),
        "sample_count": len(samples), "sample_file_sha256": digest(sample_path),
        "cgroup_cpu_delta": counter_delta(before["cpu.stat"], integer_stats(cgroup / "cpu.stat")),
        "cgroup_memory_delta": counter_delta(before["memory.events"], integer_stats(cgroup / "memory.events")),
    }
    return {"argv": command, "started_utc": started, "wall_ns": elapsed,
            "stdout_sha256": digest(output), "stderr_sha256": digest(stderr), "resources": resources}


def create_corpus(path, width, count):
    rng = Random(CORPUS_SEED + width)
    vocabulary = read_json(TOKENIZER)["vocabulary"]
    expected = {}
    with path.open("x", encoding="utf-8") as stream:
        for index in range(count):
            targets = width if index % 2 == 0 else width * 7 // 8
            count_text = targets - 1
            background = [rng.randrange(25, 56) for _ in range((count_text + 3) // 4)]
            tokens = [background[slot // 4] for slot in range(count_text)]
            keys = list(range(15, 19))
            values = dict(zip(keys, rng.sample(range(3, 11), len(keys)), strict=True))
            for slot, key in enumerate(rng.sample(keys, len(keys))):
                offset = 4 + slot * 5
                tokens[offset:offset + 4] = [11, key, 12, values[key]]
            for slot, key in enumerate(rng.sample(keys, len(keys))):
                offset = count_text - 16 + slot * 4
                tokens[offset:offset + 4] = [13, key, 14, values[key]]
            label = f"t{width}-doc-{index:04}"
            expected[label] = [1, *tokens, 2]
            stream.write(json.dumps({"id": label, "text": " ".join(vocabulary[i] for i in tokens)}) + "\n")
    return expected


def validate_data(directory, width, source, expected):
    path = directory / "manifest.json"
    manifest = read_json(path)
    require((directory / "manifest.sha256").read_text() == f"{digest(path)}  manifest.json\n",
            "Prepared manifest checksum mismatch")
    require(manifest["schema_version"] == 1 and manifest["window"]["max_targets"] == width
            and manifest["window"]["stride"] == width and manifest["split"]["seed"] == DATASET_SEED
            and manifest["source"]["documents"] == len(expected)
            and manifest["source"]["sha256"] == digest(source), "Unexpected dataset preparation policy")
    tokenizer = manifest["tokenizer"]
    member = read_member(directory, tokenizer["artifact"], "tokenizer.json")
    require(digest(member) == digest(TOKENIZER) and tokenizer["vocab_size"] == 64
            and tokenizer["special_ids"] == {"pad": 0, "bos": 1, "eos": 2}, "Unexpected tokenizer")
    held_out = len(expected) // 10
    ranked = sorted(expected, key=lambda label: (sha256(DATASET_SEED.to_bytes(8, "little") + label.encode()).digest(), label))
    expected_shards = (ranked[:-2 * held_out], ranked[-2 * held_out:-held_out], ranked[-held_out:])
    splits = {}
    seen = set()
    for shard, name, assigned in zip(manifest["splits"], ("train", "validation", "test"), expected_shards, strict=True):
        require(shard["name"] == name, "Invalid split order")
        rows = []
        file = read_member(directory, shard["artifact"], f"{name}.jsonl")
        with file.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                label = row["document_id"]
                require(label not in seen and row["start"] == 0 and row["tokens"] == expected[label],
                        f"Duplicate, shifted or altered prepared window {label}")
                seen.add(label)
                rows.append(label)
        targets = sum(len(expected[label]) - 1 for label in rows)
        require(rows == assigned == shard["document_ids"] and shard["window_count"] == len(rows)
                and shard["target_tokens"] == targets, f"Prepared {name} counters differ")
        splits[name] = {"windows": len(rows), "targets": targets, "sha256": digest(file), "documents": rows}
    require(seen == expected.keys(), "Prepared corpus coverage differs from source")
    lengths = {label: len(expected[label]) - 1 for label in splits["train"]["documents"]}
    require(set(lengths.values()) == {width, width * 7 // 8}, "No full-width and padded training windows")
    return {"manifest_sha256": digest(path), "tokenizer_sha256": digest(member),
            "source_sha256": digest(source), "splits": splits, "train_lengths": lengths}


def verify_bundle(directory, manifest, settings):
    require(manifest["schema_version"] == 1 and manifest["kind"] == "model_export"
            and manifest["position_policy"] == "absolute_zero_based"
            and manifest["model"] == settings["model"] and manifest["attention"] == settings["attention"],
            f"Unexpected model export at {directory}")
    config = read_member(directory, manifest["config"], "config.json")
    tokenizer = read_member(directory, manifest["tokenizer"]["artifact"], "tokenizer.json")
    read_member(directory, manifest["model_record"], "model.bpk")
    require(read_json(config) == settings and digest(tokenizer) == digest(TOKENIZER),
            f"Model identity or tokenizer differs at {directory}")


def verify_checkpoint(directory, settings, expected):
    path = directory / "manifest.json"
    manifest = read_json(path)
    require(manifest["schema_version"] == 1 and manifest["kind"] == "epoch_checkpoint",
            "Unexpected equal-work checkpoint")
    verify_bundle(directory, manifest["model"], settings)
    read_member(directory, manifest["optimizer"], "optim.bpk")
    require(read_json(read_member(directory, manifest["progress"], "progress.json")) == expected,
            "Checkpoint progress differs from the verified committed prefix")
    return digest(path)


def verify_quality(directory, result, dataset, settings):
    path = directory / "manifest.json"
    verify_bundle(directory, read_json(path), settings)
    require(result["model_manifest_sha256"] == digest(path)
            and result["dataset_manifest_sha256"] == dataset["manifest_sha256"]
            and result["tokenizer_sha256"] == dataset["tokenizer_sha256"]
            and result["config"] == settings, "Held-out scoring provenance mismatch")
    scores = {}
    for name in ("validation", "test"):
        row = result[name]
        split = dataset["splits"][name]
        targets = split["targets"]
        require(row["supervised_count"] == targets and row["batch_count"] == math.ceil(split["windows"] / BATCH)
                and math.isfinite(row["nll_sum"]) and row["nll_sum"] >= 0
                and math.isclose(row["mean_nll"], row["nll_sum"] / targets, rel_tol=1e-9)
                and math.isclose(row["perplexity"], math.exp(row["mean_nll"]), rel_tol=1e-9)
                and 0 <= row["correct_count"] <= targets
                and math.isclose(row["accuracy"], row["correct_count"] / targets, rel_tol=1e-9),
                f"Invalid or incomplete {name} score")
        scores[name] = row
    return {"model_manifest_sha256": digest(path), "splits": scores}


def options():
    return {"step": {"batch_size": BATCH, "learning_rate": RATE, **SEEDS},
            "accumulation_steps": 1, "warmup_updates": 0}


def expected_progress(dataset, width, epoch):
    train = dataset["splits"]["train"]
    steps = epoch * math.ceil(train["windows"] / BATCH)
    return {"schema_version": 1, "manifest_sha256": dataset["manifest_sha256"],
            "tokenizer_sha256": dataset["tokenizer_sha256"], "window_width": width,
            "completed_epochs": epoch, "optimizer_steps": steps, "schedule_step": steps,
            "trained_windows": epoch * train["windows"], "trained_input_count": epoch * train["targets"],
            "trained_supervised_count": epoch * train["targets"], "trained_microbatches": steps,
            "optimizer_config": ADAMW, "options": options()}


def percentile(samples, quantile):
    ordered = sorted(samples)
    return ordered[math.ceil(len(ordered) * quantile) - 1]


def verify_trace(directory, summary, settings, dataset, width, requested_ns, common_epoch):
    units = ("groups", "windows", "input_count", "supervised_count", "scheduled_positions",
             "padded_positions", "microbatch_count", "elapsed_ns")
    phases = ("warmup", "measured", "continuation")
    spans = ("selection_collation", "gradients", "optimizer")
    work = {phase: dict.fromkeys(units, 0) for phase in phases}
    total_spans = dict.fromkeys(spans, 0)
    samples = []
    trace_points = []
    interval = Counter()
    prior_ns = 0
    cutoff_step = None
    cutoff_epoch = None
    batch_count = math.ceil(len(dataset["train_lengths"]) / BATCH)
    prefix = sha256()
    seen = set()
    epoch = offset = step = 0

    def record_point():
        measured = work["measured"]
        trace_points.append({"groups": measured["groups"], "elapsed_ns": measured["elapsed_ns"],
                             "supervised_count": measured["supervised_count"],
                             "interval_groups": interval["groups"], "interval_elapsed_ns": interval["elapsed_ns"],
                             "interval_targets": interval["targets"], "interval_nll_sum": interval["nll_sum"]})
        interval.clear()

    trace_file = directory / "groups.jsonl"
    with trace_file.open(encoding="utf-8") as stream:
        for step, line in enumerate(stream, 1):
            row = json.loads(line)
            epoch = (step - 1) // batch_count + 1
            offset = (step - 1) % batch_count
            phase = "warmup" if step <= WARMUP else "measured" if cutoff_step is None else "continuation"
            elapsed = row["elapsed_ns"]
            timestamps = row["timings_ns"]
            require(row["step"] == step and row["epoch"] == epoch and row["phase"] == phase
                    and row["epoch_completed"] == (offset + 1 == batch_count)
                    and type(elapsed) is int and elapsed > 0 and set(timestamps) == set(spans)
                    and all(type(val) is int and val >= 0 for val in timestamps.values())
                    and sum(timestamps.values()) == elapsed,
                    f"Step {step} has invalid order, timing or phase")
            selected = row["selected_windows"]
            labels = [item["document_id"] for item in selected]
            lengths = dataset["train_lengths"]
            require(len(labels) == min(BATCH, len(lengths) - offset * BATCH)
                    and len(set(labels)) == len(labels)
                    and all(item["start"] == 0 for item in selected)
                    and all(label in lengths and label not in seen for label in labels),
                    f"Step {step} missed a training window or duplicated one")
            seen.update(labels)
            if row["epoch_completed"]:
                require(seen == lengths.keys(), f"Epoch {epoch} does not cover the training split")
                seen.clear()
            targets = sum(lengths[label] for label in labels)
            positions = len(labels) * width
            require(row["input_count"] == row["supervised_count"] == targets
                    and row["scheduled_positions"] == positions and row["padded_positions"] == positions - targets
                    and row["microbatch_count"] == 1 and row["applied_learning_rate"] == RATE
                    and row["gradient_tensors"] > 0 and math.isfinite(row["nll_sum"]) and row["nll_sum"] >= 0,
                    f"Step {step} has inconsistent shapes, loss or update settings")
            if epoch <= common_epoch:
                prefix.update(json.dumps([step, labels, targets, row["applied_learning_rate"]],
                                         separators=(",", ":")).encode() + b"\n")
            for key, value in zip(units, (1, len(labels), targets, targets, positions,
                                         positions - targets, 1, elapsed), strict=True):
                work[phase][key] += value
            if phase == "measured":
                samples.append(elapsed)
                for name in spans:
                    total_spans[name] += timestamps[name]
                interval.update({"groups": 1, "elapsed_ns": elapsed, "targets": targets,
                                 "nll_sum": row["nll_sum"]})
                active = work[phase]["elapsed_ns"]
                if active - (trace_points[-1]["elapsed_ns"] if trace_points else 0) >= 60 * NANOSECOND:
                    record_point()
                if active >= requested_ns:
                    prior_ns = active - elapsed
                    cutoff_step, cutoff_epoch = step, epoch
    if interval:
        record_point()
    require(cutoff_step is not None and offset + 1 == batch_count and epoch == max(cutoff_epoch, common_epoch),
            "Trace lacks the first successful cutoff group or the required safe epoch boundary")
    measured = work["measured"]["elapsed_ns"]
    cutoff = {"prior_measured_ns": prior_ns, "cutoff_measured_ns": measured,
              "overshoot_ns": measured - requested_ns, "cutoff_step": cutoff_step, "cutoff_epoch": cutoff_epoch}
    expected = {"schema_version": 1, "config": settings, "options": options(),
                "manifest_sha256": dataset["manifest_sha256"], "tokenizer_sha256": dataset["tokenizer_sha256"],
                "window_width": width, "requested_ns": requested_ns, "measurement_warmup_groups": WARMUP,
                "equal_work_epoch": common_epoch, "equal_work_progress": expected_progress(dataset, width, common_epoch),
                "final_progress": expected_progress(dataset, width, epoch), **work, **cutoff}
    for field, value in expected.items():
        require(summary[field] == value, f"Summary {field} disagrees with the validated trace")
    require(prior_ns < requested_ns <= measured and summary["initial_shared_tensor_count"] > 0
            and len(bytes.fromhex(summary["initial_shared_weights_sha256"])) == 32,
            "Invalid cutoff or initial shared weight identity")
    expected_counts = {"initial_shared_parameter_count": SHARED_PARAMETERS,
                       "initial_route_trainable_parameter_count": 0,
                       "initial_route_frozen_parameter_count": 0}
    if settings["attention"]["mode"] == "race_paper_ratio":
        expected_counts.update(initial_route_trainable_parameter_count=2, initial_route_frozen_parameter_count=288)
    require(all(summary[key] == value for key, value in expected_counts.items()),
            "Recorded model parameter counts differ from the pinned geometry and route")
    timing = summary["timing_ns"]
    require(all(type(timing[key]) is int and timing[key] >= 0 for key in ("setup", "trace_io", "artifact_io", "wall"))
            and timing["wall"] >= sum(row["elapsed_ns"] for row in work.values())
            + sum(timing[key] for key in ("setup", "trace_io", "artifact_io")),
            "Run phase timing exceeds its reported process wall")
    rss = summary["rss_bytes"]
    require(set(rss) == {"startup", "after_warmup", "cutoff", "final"}
            and all(value is None or (type(value) is int and value > 0) for value in rss.values()),
            "Invalid process memory snapshots")
    # Linux's approximate VmHWM can vary between procfs reads. Keep raw readings.
    max_observed = max((value for value in rss.values() if value is not None), default=None)
    return {
        "work": work, "timings": {**cutoff, "p50_ns": percentile(samples, 0.50), "p95_ns": percentile(samples, 0.95),
                                  "total_phase_ns": total_spans, "setup_ns": timing["setup"],
                                  "trace_io_ns": timing["trace_io"], "artifact_io_ns": timing["artifact_io"]},
        "memory": {**rss, "max_observed": max_observed}, "trace_samples": trace_points,
        "checkpoint": {"progress": expected["equal_work_progress"], "ordered_work_sha256": prefix.hexdigest()},
        "provenance": {"initial_shared_weights_sha256": summary["initial_shared_weights_sha256"],
                       "initial_shared_tensor_count": summary["initial_shared_tensor_count"],
                       **expected_counts,
                       "groups_sha256": digest(trace_file),
                       "summary_sha256": digest(directory / "summary.json")},
    }


def validated_run(directory, width, route, dataset, requested_ns, common_epoch):
    settings = config_for(width, route)
    require(read_json(directory / "config.json") == settings, "Saved training config differs")
    summary_path = directory / "trained/summary.json"
    summary = read_json(summary_path)
    require(summary == read_json(directory / "training.json"), "Measured summary differs from CLI output")
    details = verify_trace(summary_path.parent, summary, settings, dataset, width, requested_ns, common_epoch)
    checkpoint = summary_path.parent / "equal-work-checkpoint"
    cutoff = summary_path.parent / "cutoff-model"
    checkpoint_sha = verify_checkpoint(checkpoint, settings, details["checkpoint"]["progress"])
    details["checkpoint"]["manifest_sha256"] = checkpoint_sha
    fixed, equal = (verify_quality(model, read_json(directory / score), dataset, settings)
                    for model, score in ((cutoff, "cutoff-scoring.json"),
                                         (directory / "equal-work-model", "equal-work-scoring.json")))
    require(summary["artifacts"]["cutoff_model"]["manifest_sha256"] == fixed["model_manifest_sha256"]
            and summary["artifacts"]["equal_work_checkpoint"]["manifest_sha256"] == checkpoint_sha,
            "Artifact identities differ from measured summary")
    export = read_json(directory / "export.json")
    require(export["manifest_sha256"] == equal["model_manifest_sha256"]
            and export["source_completed_epochs"] == common_epoch
            and export["source_optimizer_steps"] == details["checkpoint"]["progress"]["optimizer_steps"]
            and read_json(directory / "equal-work-model/manifest.json") == read_json(checkpoint / "manifest.json")["model"],
            "Equal-work scored export is not bound to the recorded checkpoint")
    invocations = read_json(directory / "invocations.json")
    for key, stem in (("training", "training"), ("export", "export"),
                      ("cutoff_scoring", "cutoff-scoring"), ("equal_work_scoring", "equal-work-scoring")):
        invocation = invocations[key]
        require(invocation["argv"] == read_json(directory / f"{stem}.cmd")
                and invocation["stdout_sha256"] == digest(directory / f"{stem}.json")
                and invocation["stderr_sha256"] == digest(directory / f"{stem}.stderr")
                and invocation["wall_ns"] > 0, f"Altered invocation evidence for {stem}")
        verify_resources(directory / f"{stem}.resource.jsonl", invocation)
    process_wall = invocations["training"]["wall_ns"]
    require(process_wall >= summary["timing_ns"]["wall"], "Subprocess cannot be shorter than the run")
    details["timings"]["process_wall_ns"] = process_wall
    details["provenance"]["invocations"] = invocations
    return {"route": route, "config": settings, **details, "quality": {"cutoff": fixed, "equal_work": equal}}


def verify_resources(path, invocation):
    recorded = invocation["resources"]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    require(digest(path) == recorded["sample_file_sha256"] and len(rows) == recorded["sample_count"],
            f"Resource sample digest or count differs for {path}")
    prior = 0
    for row in rows:
        clock = row["elapsed_ns"]
        require(type(clock) is int and prior <= clock <= invocation["wall_ns"]
                and all(val is None or type(val) is int and val >= 0 for val in row.values()),
                f"Invalid resource sample in {path}")
        prior = clock
    for field, peak in (("rss_bytes", "sampled_rss_peak_bytes"), ("threads", "sampled_threads_peak")):
        require(recorded[peak] == max((row[field] for row in rows if row[field] is not None), default=None),
                f"Resource peak {peak} differs from samples in {path}")


def command_version(command):
    try:
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=5, check=False)
        return completed.stdout.strip() if completed.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def platform_hardware(affinity, binary, cgroup):
    try:
        os_name = platform.freedesktop_os_release().get("PRETTY_NAME")
    except OSError:
        os_name = None
    clock = get_clock_info("monotonic")
    host_platform = {"os": os_name or platform.system(), "kernel": platform.release(),
                     "architecture": platform.machine(), "python": platform.python_version(),
                     "libc": list(platform.libc_ver()), "clock": clock.implementation,
                     "clock_resolution_seconds": clock.resolution,
                     "virtualization": optional_text("/sys/hypervisor/type"),
                     "toolchain": {"rustc": command_version(["rustc", "+stable", "--version", "--verbose"]),
                                   "cargo": command_version(["cargo", "+stable", "--version"])}}
    cores = set()
    for cpu in affinity or []:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        package = optional_text(topology / "physical_package_id")
        core = optional_text(topology / "core_id")
        if package is not None and core is not None:
            cores.add((package, core))
    cpu_info = key_values("/proc/cpuinfo", ":")
    memory_info = key_values("/proc/meminfo", ":")
    memory = {}
    for field in ("MemTotal", "SwapTotal"):
        values = memory_info.get(field, "").split()
        memory[field] = int(values[0]) * 1024 if values else None
    limits = []
    root = Path("/sys/fs/cgroup")
    while cgroup.is_relative_to(root):
        level = {name: value for name in ("cpu.max", "cpuset.cpus.effective", "memory.high", "memory.max",
                                           "memory.swap.max", "pids.max")
                 if (value := optional_text(cgroup / name)) is not None}
        if level:
            limits.append(level)
        cgroup = cgroup.parent
    fs = os.statvfs(binary.parent) if hasattr(os, "statvfs") else None
    hardware = {"logical_cpus": os.cpu_count(), "online_cpus": optional_text("/sys/devices/system/cpu/online"),
                "physical_core_count": len(cores) or None,
                "cpu_flags": sorted(set((cpu_info.get("flags") or cpu_info.get("Features") or "").split())),
                "numa_nodes": optional_text("/sys/devices/system/node/online"), "cgroup_limits": limits,
                "ram_bytes": memory["MemTotal"], "swap_bytes": memory["SwapTotal"],
                "scratch_fs_bytes": fs.f_blocks * fs.f_frsize if fs else None}
    return host_platform, hardware


def capture_host(binary, evaluator):
    cgroup = cgroup_directory()
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    host_platform, hardware = platform_hardware(affinity, binary, cgroup)
    workers = len(affinity) if affinity else os.cpu_count() or 1
    for limits in hardware["cgroup_limits"]:
        quota, period = limits.get("cpu.max", "max 100000").split()
        if quota != "max":
            workers = min(workers, max(1, int(quota) // int(period)))
    cpu_info = key_values("/proc/cpuinfo", ":")
    return {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "lock_sha256": digest(ROOT / "Cargo.lock"),
        "worker_count": workers,
        "cpu_affinity": affinity, "cpu_quota": optional_text(cgroup / "cpu.max"),
        "memory_limit": optional_text(cgroup / "memory.max"),
        "system": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_model": cpu_info.get("model name") or cpu_info.get("Hardware"),
        "platform": host_platform, "hardware": hardware,
        "features": FEATURES, "profile": "release", "backend": "flex", "dtype": "f32",
        "binary_sha256": digest(binary), "evaluator_sha256": digest(evaluator),
    }


def checked_release(path, host):
    import yaml

    receipt = yaml.safe_load(path.read_text(encoding="utf-8"))
    candidate = receipt["candidate"]
    command = " ".join(receipt["argv"])
    require(receipt["schema_version"] == 1 and receipt["stage"] == "Q1"
            and receipt["result"] == "Passed" and receipt["exit_code"] == 0
            and receipt["changed_during_run"] is False and candidate["revision"] == host["revision"]
            and receipt["cpu_workers"] == host["worker_count"] and "cargo +stable build" in command
            and all(flag in command for flag in ("--offline", "--locked", "--release", "--no-default-features",
                                                "--features flex,autodiff", "--bin race-language-model",
                                                "--example race-quality-eval")), "Ineligible locked release build receipt")
    current = yaml.safe_load(subprocess.check_output(
        [sys.executable, "-B", str(ROOT / "docs/race/workflow.py"), "fingerprint", receipt["requirement_id"]],
        cwd=ROOT, text=True))
    require(candidate == current, "Release build receipt does not match the current source fingerprint")
    log = (ROOT / receipt["log"]).resolve()
    data = log.read_text(encoding="utf-8")
    require(digest(log) == receipt["log_sha256"]
            and f"RELEASE_TRAINING_SHA256 {host['binary_sha256']}" in data.splitlines()
            and f"RELEASE_EVALUATOR_SHA256 {host['evaluator_sha256']}" in data.splitlines(),
            "Release build log does not bind both selected executables")
    return {"receipt_sha256": digest(path), "log_sha256": receipt["log_sha256"],
            "revision": candidate["revision"], "fingerprint": candidate["fingerprint"], "argv": receipt["argv"]}


def dataset_for_case(directory, width, count, binary, environment):
    case = directory / f"t{width}"
    if not case.exists():
        staging = Path(mkdtemp(prefix=f"prepare-t{width}-", dir=directory))
        expected = create_corpus(staging / "source.jsonl", width, count)
        write_json(staging / "expected.json", expected)
        prepared = call(binary, ["prepare-data", "--input", staging / "source.jsonl", "--tokenizer", TOKENIZER,
                                 "--output", staging / "prepared", "--seed", DATASET_SEED, "--window", width,
                                 "--source-revision", f"race-performance-synthetic-v1-t{width}"],
                        staging / "prepare.out", environment)
        write_json(staging / "preparation.json", prepared)
        validate_data(staging / "prepared", width, staging / "source.jsonl", expected)
        staging.rename(case)
    expected = read_json(case / "expected.json")
    require(len(expected) == count, f"Wrong corpus size in {case}")
    validated = validate_data(case / "prepared", width, case / "source.jsonl", expected)
    preparation = read_json(case / "preparation.json")
    verify_resources(case / "prepare.resource.jsonl", preparation)
    require(preparation["argv"] == read_json(case / "prepare.cmd")
            and preparation["stdout_sha256"] == digest(case / "prepare.out")
            and preparation["stderr_sha256"] == digest(case / "prepare.stderr"), "Changed data preparation evidence")
    return case, {**validated, "preparation": preparation}


def perform_run(directory, binary, evaluator, environment, width, route, seconds,
                common_epoch, dataset, previous_start):
    requested_ns = round(seconds * NANOSECOND)
    old = sorted(directory.glob(f"{route}-attempt-*"))
    for attempt in reversed(old):
        if (attempt / "invocations.json").is_file():
            try:
                result = validated_run(attempt, width, route, dataset, requested_ns, common_epoch)
            except (KeyError, ValueError, OSError) as error:
                print(f"T{width} {route} cannot reuse {attempt.name}: {error}", file=sys.stderr, flush=True)
                continue
            started = result["provenance"]["invocations"]["training"]["started_utc"]
            if previous_start is not None and started <= previous_start:
                print(f"T{width} {route} will repeat to preserve the declared baseline-first order", flush=True)
                continue
            print(f"T{width} {route} verified from {attempt.name}", flush=True)
            return result
    attempt = directory / f"{route}-attempt-{len(old) + 1:03}"
    attempt.mkdir()
    settings = attempt / "config.json"
    write_json(settings, config_for(width, route))
    data = directory / "prepared/manifest.json"
    measured = attempt / "trained"
    print(f"{now()} T{width} {route} started, requested {seconds:g} measured seconds, artifacts {attempt}", flush=True)
    training_args = ["train-measured", "--data", data, "--config", settings, "--batch-size", BATCH,
                     "--learning-rate", RATE, "--data-seed", SEEDS["data_seed"], "--weight-seed", SEEDS["weight_seed"],
                     "--plane-seed", SEEDS["plane_seed"], "--accumulation-steps", 1, "--warmup-updates", 0,
                     "--measure-seconds", seconds, "--measurement-warmup-groups", WARMUP,
                     "--equal-work-epoch", common_epoch, "--output-dir", measured]
    invocations = {"training": call(binary, training_args, attempt / "training.json", environment,
                                    timeout=max(600, seconds * 2 + 300))}
    equal_export = attempt / "equal-work-model"
    invocations["export"] = call(binary, ["export-model", "--checkpoint", measured / "equal-work-checkpoint",
                                           "--output", equal_export], attempt / "export.json", environment)
    for key, model, file in (("cutoff_scoring", measured / "cutoff-model", "cutoff-scoring.json"),
                             ("equal_work_scoring", equal_export, "equal-work-scoring.json")):
        invocations[key] = call(evaluator, ["--model", model, "--data", data, "--batch-size", BATCH],
                                attempt / file, environment, timeout=600)
    write_json(attempt / "invocations.json", invocations)
    result = validated_run(attempt, width, route, dataset, requested_ns, common_epoch)
    started = result["provenance"]["invocations"]["training"]["started_utc"]
    require(previous_start is None or started > previous_start, "Run start times do not preserve baseline-first order")
    observed = result["work"]["measured"]
    print(f"{now()} T{width} {route} complete, {observed['elapsed_ns'] / NANOSECOND:.3f}s, "
          f"{observed['groups']} measured updates, {observed['supervised_count']} targets", flush=True)
    return result


def verify_pair(items):
    first, second = items
    for field in ("initial_shared_weights_sha256", "initial_shared_tensor_count", "initial_shared_parameter_count"):
        require(first["provenance"][field] == second["provenance"][field],
                f"Paired training has different initial shared weights ({field})")
    for field in ("progress", "ordered_work_sha256"):
        require(first["checkpoint"][field] == second["checkpoint"][field],
                f"Paired equal-work checkpoints have different {field}")
    require(first["config"]["model"] == second["config"]["model"], "Paired model topologies differ")


def render(path, output, analysis=None):
    command = [sys.executable, "-B", str(ROOT / "race/scripts/race-performance-report.py"),
               "--campaign", str(path), "--output", str(output)]
    if analysis:
        command += ["--analysis", str(analysis)]
    subprocess.run(command, cwd=ROOT, check=True)


def worker_environment(host):
    environment = os.environ.copy()
    environment.pop("BURN_DEVICE", None)
    environment.update(dict.fromkeys(("RAYON_NUM_THREADS", "CARGO_BUILD_JOBS", "OMP_NUM_THREADS"),
                                     str(host["worker_count"])))
    return environment


def fit_memory_budget():
    cgroup = cgroup_directory()
    levels = []
    while cgroup.is_relative_to(Path("/sys/fs/cgroup")):
        maximum = optional_text(cgroup / "memory.max")
        current = optional_text(cgroup / "memory.current")
        if maximum and maximum.isdecimal() and current and current.isdecimal():
            levels.append((int(maximum), int(current)))
        cgroup = cgroup.parent
    require(resource is not None and levels,
            "Longer-context fit needs Linux process limits and an observable cgroup memory bound")
    bounded_limit, bounded_current = min(levels, key=lambda level: level[0] - level[1])
    hard = min(limit for limit, _ in levels)
    available = bounded_limit - bounded_current
    budget = min(int(hard * 0.8), available - 2 * 2**30)
    require(budget >= 2 * 2**30, "Insufficient protected memory headroom for a longer-context probe")
    return {"cgroup_limit_bytes": bounded_limit, "cgroup_current_bytes": bounded_current,
            "cgroup_headroom_bytes": available, "process_address_limit_bytes": budget}


def run_fit(args):
    binary, evaluator, output = (getattr(args, key).resolve() for key in ("binary", "evaluator", "output"))
    require(output.is_relative_to(ROOT / "target") and output != ROOT / "target",
            "Choose a fit result directory under the ignored repository target/")
    require(not args.resume, "Use a new output directory for a new fit probe")
    host = capture_host(binary, evaluator)
    environment = worker_environment(host)
    output.mkdir(parents=True)
    fit_cases = []
    for width in FIT_WIDTHS:
        directory, dataset = dataset_for_case(output, width, 12, binary, environment)
        cases = {"width": width, "results": []}
        fit_cases.append(cases)
        for route in ROUTES:
            settings = config_for(width, route)
            record = {"route": route, "config": settings}
            cases["results"].append(record)
            try:
                memory = fit_memory_budget() if width not in WIDTHS else {}
                record["memory_admission"] = memory
                path = directory / f"{route}.config.json"
                write_json(path, settings)
                results = directory / f"{route}.step.json"
                record["invocation"] = call(
                    binary, ["train-step", "--data", directory / "prepared/manifest.json", "--config", path,
                             "--batch-size", BATCH, "--learning-rate", RATE, "--data-seed", SEEDS["data_seed"],
                             "--weight-seed", SEEDS["weight_seed"], "--plane-seed", SEEDS["plane_seed"]],
                    results, environment, timeout=300, memory_limit=memory.get("process_address_limit_bytes"),
                    sample_interval=0.10)
                row = read_json(results)
                picked = row["selected_windows"]
                targets = sum(dataset["train_lengths"][window["document_id"]] for window in picked)
                require(row["config"] == settings and row["manifest_sha256"] == dataset["manifest_sha256"]
                        and row["tokenizer_sha256"] == dataset["tokenizer_sha256"]
                        and row["window_width"] == width and row["optimizer_steps"] == 1
                        and row["batch_size"] == len(picked) == BATCH and row["gradient_tensors"] > 0
                        and row["input_count"] == row["supervised_count"] == targets
                        and all(window["start"] == 0 for window in picked) and math.isfinite(row["mean_nll"])
                        and math.isclose(row["mean_nll"], row["nll_sum"] / targets, rel_tol=1e-6)
                        and not any(record["invocation"]["resources"]["cgroup_memory_delta"].get(key, 0)
                                    for key in ("oom", "oom_kill", "oom_group_kill")),
                        f"Invalid or memory-pressured fit result at width {width} for {route}")
                verify_resources(results.with_suffix(".resource.jsonl"), record["invocation"])
                record["status"] = "fit"
                record["update"] = row
                print(f"FIT T{width} {route}: one committed update, {targets} targets", flush=True)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                record.update(status="not-qualified", error=str(error))
                print(f"FIT T{width} {route}: {error}", flush=True)
        if not all(row["status"] == "fit" for row in cases["results"]):
            break
        exact, composed = cases["results"]
        require(exact["update"]["selected_windows"] == composed["update"]["selected_windows"],
                f"Fit routes consumed different training data at width {width}")
    write_json(output / "fit-summary.json", {"schema_version": 1, "mode": "fit", "environment": host,
                                             "shared_parameters": SHARED_PARAMETERS, "cases": fit_cases})
    require(all(width in {case["width"] for case in fit_cases if all(row["status"] == "fit" for row in case["results"])}
                for width in WIDTHS), "Initial campaign fit did not pass at both required context widths")


def run_campaign(args):
    binary, evaluator, output = (getattr(args, key).resolve() for key in ("binary", "evaluator", "output"))
    require(output.is_relative_to(ROOT / "target") and output != ROOT / "target",
            "Choose a campaign directory under the ignored repository target/")
    seconds = 0.02 if args.smoke else args.seconds
    require(args.smoke or seconds >= SCORED_SECONDS, "Scored runs require at least 3600 seconds per route/case")
    epoch = 1 if args.smoke else 8
    count = 12 if args.smoke else 160
    host = capture_host(binary, evaluator)
    if args.build_receipt is not None:
        host["build"] = checked_release(args.build_receipt, host)
    if not args.smoke:
        require("build" in host, "Supply the checked release build receipt to bind a scored campaign to both executables")
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "Cargo.lock", "crates",
                                         "examples/race-language-model", "race/scripts"], cwd=ROOT, text=True)
        require(not dirty, "Scored runs require the built training and evaluation source to be committed")
    environment = worker_environment(host)
    mode = "smoke" if args.smoke else "scored"
    request = {"schema_version": 1, "mode": mode, "environment": host, "execution_order": EXECUTION_ORDER,
               "seed": SEEDS, "warmup_groups": WARMUP, "requested_ns": round(seconds * NANOSECOND),
               "equal_work_epoch": epoch}
    metadata = output / "request.json"
    if args.resume and metadata.exists():
        old = read_json(metadata)
        require(all(old[key] == val for key, val in request.items()), "Campaign provenance changed since it started")
        request = old
    else:
        require(not args.resume or not output.exists() or all(path.name.startswith(".request.json-")
                                                              for path in output.iterdir()),
                "Cannot resume an existing campaign without a complete request record")
        output.mkdir(parents=True, exist_ok=args.resume)
        request["started_utc"] = now()
        write_json(metadata, request)
    print(f"{mode.upper()} campaign: {len(EXECUTION_ORDER)} serial Flex FP32 trials, Burn Exact first, "
          f"{host['worker_count']} effective CPU workers, {seconds:g}s per route", flush=True)
    prepared = {width: dataset_for_case(output, width, count, binary, environment) for width in WIDTHS}
    by_width = {width: [] for width in WIDTHS}
    previous_start = None
    for scenario in EXECUTION_ORDER:
        width, route = scenario["width"], scenario["route"]
        directory, dataset = prepared[width]
        result = perform_run(directory, binary, evaluator, environment, width, route, seconds, epoch, dataset, previous_start)
        by_width[width].append(result)
        previous_start = result["provenance"]["invocations"]["training"]["started_utc"]
    cases = []
    for width, (_, dataset) in prepared.items():
        runs = by_width[width]
        verify_pair(runs)
        dataset.pop("train_lengths")
        for row in dataset["splits"].values():
            del row["documents"]
        cases.append({"width": width, "dataset": dataset, "runs": runs})
    path = output / "campaign.json"
    if path.exists():
        old = read_json(path)
        require(all(old[key] == val for key, val in request.items()) and old["cases"] == cases,
                "Campaign data differs from previously produced summary")
    else:
        write_json(path, {**request, "completed_utc": now(), "cases": cases})
    render(path, output / "performance_report.html", args.analysis)
    print(f"Verified campaign summary {path} and report {output / 'performance_report.html'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="Flex/autodiff release training CLI")
    parser.add_argument("--evaluator", type=Path, required=True, help="Flex release race-quality-eval")
    parser.add_argument("--output", type=Path, required=True, help="campaign directory under target")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="exercise the exact shapes briefly without scoring performance")
    mode.add_argument("--scored", action="store_true", help="score four independent runs at the one-hour minimum")
    mode.add_argument("--fit", action="store_true", help="test one committed update per route and width up to 8192")
    parser.add_argument("--seconds", type=int, default=SCORED_SECONDS, help="minimum measured seconds per scored run")
    parser.add_argument("--resume", action="store_true", help="verify and reuse completed route artifacts; retry partial routes")
    parser.add_argument("--analysis", type=Path, help="optional authored HTML fragment included by the report renderer")
    parser.add_argument("--build-receipt", type=Path, help="checked locked release build receipt, required for scored campaigns")
    args = parser.parse_args()
    try:
        (run_fit if args.fit else run_campaign)(args)
    except (ValueError, KeyError, OSError, OverflowError, subprocess.SubprocessError) as error:
        parser.exit(1, f"RACE evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
