#!/usr/bin/env python3
"""Verify two fresh, four-update optimizer paths without inferring training quality."""

import argparse
from hashlib import sha256
import json
from math import exp, isclose, isfinite
import os
from pathlib import Path
import re
import runpy
import sys
from tempfile import NamedTemporaryFile

import yaml


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "race/scripts"
PLAN_SHA256 = "8d1b8568ee42ebd4d19c9e549f495b18f8f24092ab6d963042e958b3db30f82e"
MUON_EVIDENCE_SHA256 = "b069d535ac0f4c995843b2270ef137d006dd4444fe1ff4f1d7fe34c02198cc69"
REGISTRATION_DIR = ROOT / "docs/race/experiments/RACEEXP09-optimizer-schedule"
SUPPORT = runpy.run_path(str(SCRIPTS / "race-exp05-key-norm.py"))
SUPERVISOR = runpy.run_path(str(SCRIPTS / "race-frozen-probe-supervise.py"))
digest, read_json, require, payload_sha256, trace_identity = (
    SUPPORT[name] for name in ("digest", "read_json", "require", "payload_sha256", "trace_identity")
)
supervise, publish = (SUPERVISOR[name] for name in ("supervise", "publish"))
# Burnpack's published initial model metadata encodes each parameter ID as a CBOR u64.
# Compare the original descriptor bytes with only the nonportable IDs zeroed.
PARAM_ID = re.compile(rb"(\x68param_id\x1b)(.{8})", re.S)


def under_root(path):
    return ROOT / path


def check_member(directory, entry, filename):
    path = directory / filename
    require(entry["file"] == filename and path.stat().st_size == entry["bytes"]
            and digest(path) == entry["sha256"], f"Artifact member differs at {path}")


def check_model(directory, manifest_sha, config, tokenizer_sha):
    path = directory / "manifest.json"
    require(digest(path) == manifest_sha, f"Model manifest SHA-256 differs at {path}")
    manifest = read_json(path)
    require(manifest["schema_version"] == 1 and manifest["kind"] == "model_export"
            and manifest["position_policy"] == "absolute_zero_based"
            and "initialization" not in manifest
            and manifest["model"] == config["model"] and manifest["attention"] == config["attention"],
            f"Unexpected model export profile at {path}")
    require(manifest["tokenizer"]["artifact"]["sha256"] == tokenizer_sha, f"Tokenizer differs at {path}")
    check_member(directory, manifest["config"], "config.json")
    check_member(directory, manifest["tokenizer"]["artifact"], "tokenizer.json")
    check_member(directory, manifest["model_record"], "model.bpk")
    require(read_json(directory / "config.json") == config, f"Model config differs at {path}")
    return manifest


def initial_descriptors(path):
    data = path.read_bytes()
    require(data[:6] == b"NRUB\x01\x00", f"Expected Burnpack v1 at {path}")
    end = 10 + int.from_bytes(data[6:10], "little")
    require(10 < end < len(data), f"Invalid metadata extent at {path}")
    metadata, count = PARAM_ID.subn(lambda match: match[1] + b"\0" * 8, data[10:end])
    require(count == 23, f"Expected 23 archived parameter descriptors at {path}")
    return {"parameter_ids": count, "descriptor_sha256_without_ids": sha256(metadata).hexdigest()}


def train_args(source, execution, directory, optimizer, *, reference=False):
    updates = 1024 if reference else execution["maximum_updates"]
    snapshots = 1024 if reference else execution["snapshot_every"]
    args = [
        "--route", execution["route"],
        "--config", source["archived_configuration"],
        "--data", source["train_manifest"],
        "--output", str(directory),
        "--seconds", str(execution["train_wall_seconds"]),
        "--final-save-seconds", str(execution["final_save_seconds"]),
        "--max-updates", str(updates), "--snapshot-every", str(snapshots),
        "--worker-wait", execution["worker_wait"], "--optimizer", optimizer,
        "--data-seed", str(execution["data_seed"]), "--weight-seed", str(execution["weight_seed"]),
        "--plane-seed", str(execution["plane_seed"]),
    ]
    if reference:
        args.extend(("--snapshot-at", "100,256"))
    return [*args, "--export-initial"]


def score_args(source, execution, model):
    return ["--model", str(model), "--data", source["score_manifest"], "--split", "validation",
            "--batch-size", str(execution["batch_size"]), "--length-aware"]


def check_archived_command(path, arguments):
    receipt = read_json(path)
    require(receipt["exit_code"] == 0 and receipt["stop"] is None and receipt["argv"][1:] == arguments,
            f"Archived command differs from the registration at {path}")
    for stream in ("stdout", "stderr"):
        require(digest(under_root(receipt[stream])) == receipt[f"{stream}_sha256"],
                f"Archived command {stream} seal differs at {path}")
    return receipt


def check_step_work(rows, execution, expected_sha):
    steps = list(range(1, execution["maximum_updates"] + 1))
    require([row["step"] for row in rows] == steps, "Expected exactly four fresh committed updates")
    batch = execution["batch_size"]
    expected_admission = {
        "experimental_paper_ratio_layers": 2, "tiled_exact_layers": 0,
        "supplied_native_paper_ratio_layers": 0, "chunked_vocab_updates": 1,
        "dense_vocab_small_updates": 0,
    }
    widths, target_counts = [], []
    for row in rows:
        width, remainder = divmod(row["scheduled_positions"], batch)
        lr = execution["base_learning_rate"] * (row["step"] / execution["warmup_updates"])
        targets = row["supervised_count"]
        require(remainder == 0 and targets == row["input_count"] > 0
                and row["scheduled_positions"] - targets == row["padded_positions"]
                and len(row["selected_windows"]) == batch and row["applied_learning_rate"] == lr
                and row["admissions"] == expected_admission and row["gradient_tensors"] == 21
                and isfinite(row["nll_sum"]) and isfinite(row["mean_nll"])
                and row["nll_sum"] >= 0 and row["mean_nll"] >= 0
                and isclose(row["mean_nll"], row["nll_sum"] / targets, rel_tol=1e-6),
                f"Training step {row['step']} fails work, optimizer or operator admission")
        widths.append(width)
        target_counts.append(targets)
    actual_sha = trace_identity(rows)
    require(actual_sha == expected_sha and widths == execution["actual_context_widths"]
            and sum(target_counts) == execution["training_targets_per_arm"],
            "Ordered training work does not match the sealed EXP02 prefix")
    return {
        "ordered_work_sha256": actual_sha, "updates": len(steps), "positions_per_sequence": widths,
        "targets": sum(target_counts), "targets_per_update": target_counts,
        "applied_learning_rates": [row["applied_learning_rate"] for row in rows],
    }


def training_options(execution):
    return {
        "step": {key: execution[key] for key in ("batch_size", "data_seed", "weight_seed", "plane_seed")}
        | {"learning_rate": execution["base_learning_rate"]},
        "accumulation_steps": 1, "warmup_updates": execution["warmup_updates"],
    }


def verify_plan(path, output):
    require(digest(path) == PLAN_SHA256, "Qualification plan SHA-256 differs from registration")
    plan = yaml.safe_load(path.read_bytes())
    source, execution = plan["source"], plan["execution"]
    require(plan["schema_version"] == 1 and plan["requirement"] == "RACEI56"
            and plan["experiment"] == "RACEEXP09" and execution["optimizer_order"] == ["adamw", "muon"]
            and execution["maximum_updates"] == execution["snapshot_every"] == 4,
            "Invalid optimizer technical qualification registration")
    require(output == under_root(execution["output_root"]) and output.is_relative_to(ROOT / "target"),
            "Output path must match the new ignored root in the registration")
    require(not output.exists() and not output.is_symlink(), f"Qualification output already exists: {output}")

    for field in ("archived_configuration", "train_manifest", "score_manifest"):
        require(digest(under_root(source[field])) == source[f"{field}_sha256"], f"Bound input differs: {field}")
    config = read_json(under_root(source["archived_configuration"]))
    require(config["model"]["layers"] == 2 and config["model"]["vocab_size"] == 4096
            and config["model"]["max_positions"] == 4096 and config["execution"]["device"] == "flex"
            and config["attention"] == {"mode": "race_paper_ratio", "semantics_version": 1,
                                        "tables": 3, "planes_per_table": 3, "beta": {"kind": "learned"}},
            "Bound archive must use ordinary learned P3/L3 geometry")
    for manifest_field in ("train_manifest", "score_manifest"):
        manifest = read_json(under_root(source[manifest_field]))
        require(manifest["tokenizer"]["artifact"]["sha256"] == source["tokenizer_sha256"],
                "Dataset tokenizer differs from registration")
        if manifest_field == "score_manifest":
            validation = [split for split in manifest["splits"] if split["name"] == "validation"]
            require(len(validation) == 1 and validation[0]["target_tokens"] == source["score_targets"],
                    "Independent validation target count differs")

    anchor = under_root(source["archived_anchor"])
    initial = anchor / "initial-model"
    check_model(initial, source["initial_manifest_sha256"], config, source["tokenizer_sha256"])
    payload = payload_sha256(initial / "model.bpk")
    require(payload == source["initial_whole_burnpack_payload_sha256"], "Archived initial tensor payload differs")
    descriptors = initial_descriptors(initial / "model.bpk")
    trace = (anchor / "steps.jsonl").read_bytes()
    require(sha256(trace).hexdigest() == source["archived_trace_sha256"], "Archive trace SHA-256 differs")
    prefix = b"".join(trace.splitlines(keepends=True)[:execution["maximum_updates"]])
    require(sha256(prefix).hexdigest() == source["archived_first_four_trace_bytes_sha256"],
            "Archived four-update prefix bytes differ")
    work = check_step_work([json.loads(row) for row in prefix.splitlines()], execution, source["ordered_work_sha256"])

    receipts = anchor.parents[1] / "receipts"
    train_receipt = receipts / "seed-a-experimental-paper-ratio-train/receipt.json"
    score_receipt = receipts / "seed-a-experimental-paper-ratio-trajectory-0/receipt.json"
    original_train = check_archived_command(train_receipt, train_args(
        source, execution, Path(source["archived_anchor"]), "adamw", reference=True))
    check_archived_command(score_receipt, score_args(
        source, execution, Path(source["archived_anchor"]) / "initial-model"))
    archive_report = read_json(under_root(original_train["stdout"]))
    require(archive_report["options"] == training_options(execution) and archive_report["config"] == config
            and archive_report["optimizer_parameter_counts"] == plan["required_groups"]["adamw"]
            and archive_report["initial_export"]["model_manifest_sha256"] == source["initial_manifest_sha256"],
            "Archived report drifts from registered initialization, route or training options")

    prior_path = REGISTRATION_DIR / source["previous_muon"]
    require(digest(prior_path) == MUON_EVIDENCE_SHA256, "Published I33 optimizer policy evidence differs")
    muon = yaml.safe_load(prior_path.read_bytes())["muon"]["optimizer_config"]
    adamw = archive_report["progress"]["optimizer_config"]
    require(muon["fallback_adamw"] == adamw and muon["base_learning_rate"] == execution["base_learning_rate"]
            and muon["kind"] == "muon_with_adamw" and muon["muon"]["adjust_lr_fn"] == "MatchRmsAdamW"
            and muon["muon"]["ns_steps"] == 5, "Archived optimizer controls differ")
    return plan, {
        "config": config, "options": training_options(execution), "initial_payload_sha256": payload,
        "initial_descriptors": descriptors, "initial_shared_weights_sha256": archive_report["initial_shared_weights_sha256"],
        "archive_adamw_train_receipt_sha256": digest(train_receipt),
        "archive_initial_score_receipt_sha256": digest(score_receipt),
        "muon_policy_evidence_sha256": MUON_EVIDENCE_SHA256,
        "optimizer_configs": {"adamw": adamw, "muon": muon}, "work": work,
    }


def verify_snapshot(directory, report, optimizer, trace, config, tokenizer):
    step = report["progress"]["optimizer_steps"]
    relative = f"snapshots/step-{step:010d}"
    snapshot = directory / relative
    boundary_path = snapshot / "boundary.json"
    boundary = read_json(boundary_path)
    boundary_sha = digest(boundary_path)
    restart_relative = f"{relative}/restart" if optimizer == "adamw" else None
    require(report["final_snapshot"] == {
        "step": step, "directory": relative, "model_directory": f"{relative}/model",
        "restart_directory": restart_relative, "boundary_sha256": boundary_sha,
    }, "Trial result does not seal the final step-four export")
    require(boundary["schema_version"] == 1 and boundary["route"] == report["route"]
            and boundary["initial_step"] == 0 and boundary["step"] == step
            and boundary["epoch"] == 1 and boundary["epoch_completed"] is False
            and boundary["trace_bytes"] == len(trace) and boundary["trace_sha256"] == sha256(trace).hexdigest()
            and boundary.get("optimizer", "adamw") == optimizer,
            "Step-four boundary does not bind the committed trace and optimizer")
    model = snapshot / "model"
    manifest_sha = boundary["model_manifest_sha256"]
    manifest = check_model(model, manifest_sha, config, tokenizer)
    restart_sha = boundary["restart_manifest_sha256"]
    if optimizer == "adamw":
        restart = snapshot / "restart"
        path = restart / "manifest.json"
        require(restart_sha == digest(path) and boundary.get("optimizer_config") is None,
                "AdamW restart SHA-256 differs from its ordinary boundary")
        resume = read_json(path)
        require(resume["schema_version"] == 1 and resume["kind"] == "update_restart"
                and all(resume["model"][key] == manifest[key] for key in ("model_record", "tokenizer", "config")),
                "AdamW restart and step-four export do not bind identical model members")
        check_member(restart, resume["optimizer"], "optim.bpk")
        check_member(restart, resume["progress"], "progress.json")
        for key, filename in (("model_record", "model.bpk"), ("config", "config.json")):
            check_member(restart, resume["model"][key], filename)
        check_member(restart, resume["model"]["tokenizer"]["artifact"], "tokenizer.json")
        progress = read_json(restart / "progress.json")
        require(progress["progress"] == report["progress"]
                and progress["cursor"]["windows_in_epoch"] == report["progress"]["trained_windows"],
                "AdamW restart progress or cursor differs from the trace")
    else:
        require(restart_sha is None and not (snapshot / "restart").exists()
                and boundary["optimizer_config"] == report["progress"]["optimizer_config"],
                "Muon step-four export must be explicitly model-only with the registered optimizer policy")
    return model, {
        "step": step, "manifest_sha256": manifest_sha, "record_sha256": manifest["model_record"]["sha256"],
        "boundary_sha256": boundary_sha, "restart_manifest_sha256": restart_sha,
        "restart_kind": "update_restart" if restart_sha else "model_only",
    }


def verify_training(directory, stdout, plan, binding, optimizer):
    source, execution = plan["source"], plan["execution"]
    report = read_json(directory / "result.json")
    require(report == read_json(stdout), "Training stdout and durable result disagree")
    steps, targets, batch = (execution["maximum_updates"], execution["training_targets_per_arm"],
                             execution["batch_size"])
    require(report["schema_version"] == 1 and report["route"] == execution["route"]
            and report["initial_step"] == 0 and report["stop_reason"] == "max_updates"
            and report["optimizer"] == optimizer
            and report["optimizer_parameter_counts"] == plan["required_groups"][optimizer]
            and report["config"] == binding["config"] and report["options"] == binding["options"]
            and report["worker_wait"] == execution["worker_wait"] and report["rayon_workers"] == execution["cpu_workers"]
            and report["polling_workers"] == execution["cpu_workers"] - 1
            and report["length_aware"] is True and report["length_bucket_size"] == 256 and report["prefetch_batches"] == 2
            and report["requested_ns"] == execution["train_wall_seconds"] * 10**9
            and report["final_save_allowance_ns"] == execution["final_save_seconds"] * 10**9
            and report["manifest_sha256"] == source["train_manifest_sha256"]
            and report["tokenizer_sha256"] == source["tokenizer_sha256"]
            and report["initial_shared_weights_sha256"] == binding["initial_shared_weights_sha256"],
            f"{optimizer} trial setup, initialization or parameter partition differs")
    progress = report["progress"]
    require(progress["manifest_sha256"] == source["train_manifest_sha256"]
            and progress["tokenizer_sha256"] == source["tokenizer_sha256"]
            and progress["options"] == binding["options"] and progress["completed_epochs"] == 0
            and progress["optimizer_steps"] == progress["schedule_step"] == progress["trained_microbatches"] == steps
            and progress["trained_windows"] == steps * batch
            and progress["trained_input_count"] == progress["trained_supervised_count"] == targets
            and progress["optimizer_config"] == binding["optimizer_configs"][optimizer],
            f"{optimizer} progress or optimizer configuration differs")
    initial = directory / "initial-model"
    export = report["initial_export"]
    require(export["step"] == 0 and export["model_directory"] == "initial-model",
            "Trial did not declare a fresh initial export")
    initial_manifest = check_model(initial, export["model_manifest_sha256"], binding["config"], source["tokenizer_sha256"])
    actual_payload = payload_sha256(initial / "model.bpk")
    require(actual_payload == binding["initial_payload_sha256"]
            and initial_descriptors(initial / "model.bpk") == binding["initial_descriptors"],
            f"{optimizer} initial tensor payload or descriptors differ from EXP02")

    trace = (directory / "steps.jsonl").read_bytes()
    require(trace.endswith(b"\n"), "Missing final committed training trace newline")
    rows = [json.loads(row) for row in trace.splitlines()]
    work = check_step_work(rows, execution, source["ordered_work_sha256"])
    admitted = {key: sum(row["admissions"][key] for row in rows) for key in rows[0]["admissions"]}
    require(report["admissions"] == admitted, "Reported admission totals differ from individual updates")
    model, checkpoint = verify_snapshot(directory, report, optimizer, trace, binding["config"], source["tokenizer_sha256"])
    require(checkpoint["record_sha256"] != initial_manifest["model_record"]["sha256"]
            and payload_sha256(model / "model.bpk") != actual_payload,
            f"{optimizer} sealed checkpoint still has the initial tensor payload")
    return model, {
        "optimizer_parameter_counts": report["optimizer_parameter_counts"],
        "optimizer_config": progress["optimizer_config"],
        "ordered_work": work, "admissions": admitted, "trace_sha256": sha256(trace).hexdigest(),
        "result_sha256": digest(directory / "result.json"),
        "initial_export": {
            "manifest_sha256": export["model_manifest_sha256"], "record_sha256": initial_manifest["model_record"]["sha256"],
            "whole_payload_sha256": actual_payload, **binding["initial_descriptors"],
        },
        "checkpoint": checkpoint,
    }


def verify_score(stdout, plan, config, model_sha):
    data = read_json(stdout)
    source = plan["source"]
    require(data["config"] == config and data["model_manifest_sha256"] == model_sha
            and data["dataset_manifest_sha256"] == source["score_manifest_sha256"]
            and data["tokenizer_sha256"] == source["tokenizer_sha256"] and "test" not in data,
            "Independent scorer returned a different checkpoint, tokenizer, config or split")
    metrics = data["validation"]
    targets, correct = metrics["supervised_count"], metrics["correct_count"]
    require(targets == source["score_targets"] and 0 <= correct <= targets and metrics["batch_count"] == 20
            and 0 <= metrics["nll_sum"] < float("inf")
            and isclose(metrics["mean_nll"], metrics["nll_sum"] / targets)
            and isclose(metrics["perplexity"], exp(metrics["mean_nll"]))
            and isclose(metrics["accuracy"], correct / targets),
            "Independent validation target count or numeric metrics differ")
    return {
        "model_manifest_sha256": model_sha, "dataset_manifest_sha256": data["dataset_manifest_sha256"],
        "tokenizer_sha256": data["tokenizer_sha256"], "metrics": metrics,
    }


def run_stage(output, label, binary, binary_sha, arguments, seconds, execution, env):
    require(digest(binary) == binary_sha, f"Selected executable bytes changed before {label}")
    stage = output / "receipts" / label
    stage.mkdir()
    stdout, stderr = stage / "stdout.log", stage / "stderr.log"
    argv = [str(binary), *arguments]
    limits = {"wall_seconds": seconds, "max_rss_bytes": execution["maximum_child_rss_bytes"]}
    print(f"Starting {label}", flush=True)
    usage = supervise(argv, stdout, stderr, limits, env)
    receipt = stage / "runtime.json"
    publish(receipt, {
        "schema_version": 1, "label": label, "argv": argv, "binary_sha256": binary_sha,
        "plan_sha256": PLAN_SHA256, "limits": limits, "workers": execution["cpu_workers"],
        **usage, "stdout": str(stdout.relative_to(ROOT)), "stdout_sha256": digest(stdout),
        "stderr": str(stderr.relative_to(ROOT)), "stderr_sha256": digest(stderr),
    })
    require(usage["exit_code"] == 0 and usage["cutoff"] is None,
            f"{label} failed or hit its resource limit. See {receipt}")
    print(f"Completed {label}", flush=True)
    return stdout, {
        "receipt": str(receipt.relative_to(ROOT)), "receipt_sha256": digest(receipt),
        **{key: usage[key] for key in ("wall_seconds", "cpu_seconds", "peak_rss_bytes", "exit_code")},
    }


def write_summary(output, evidence):
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, prefix=".qualification-",
                                delete=False) as stream:
            temporary = Path(stream.name)
            yaml.safe_dump(evidence, stream, sort_keys=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, output / "qualification.yaml")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_qualification(plan, binding, output, trainer, scorer, binaries):
    execution, source = plan["execution"], plan["source"]
    support = SUPPORT["SUPPORT"]
    host = support["capture_host"](trainer, scorer)
    require(host["worker_count"] >= execution["cpu_workers"] and host["revision"] == plan["base_revision"],
            "Qualification needs the registered source base and three effective workers")
    env = support["worker_environment"](host)
    workers = str(execution["cpu_workers"])
    env.update(RAYON_NUM_THREADS=workers, OMP_NUM_THREADS=workers, CARGO_BUILD_JOBS=workers)
    output.mkdir(parents=True, exist_ok=False)
    (output / "receipts").mkdir()

    arms = {}
    for optimizer in execution["optimizer_order"]:
        directory = output / optimizer
        stdout, runtime = run_stage(
            output, f"{optimizer}-train", trainer, binaries["trainer"], train_args(
                source, execution, directory, optimizer),
            execution["train_supervisor_wall_seconds"], execution, env)
        model, training = verify_training(directory, stdout, plan, binding, optimizer)
        stdout, score_runtime = run_stage(
            output, f"{optimizer}-score", scorer, binaries["scorer"], score_args(source, execution, model),
            execution["score_wall_seconds"], execution, env)
        score = verify_score(stdout, plan, binding["config"], training["checkpoint"]["manifest_sha256"])
        arms[optimizer] = {
            "training": training, "validation": score, "training_runtime": runtime, "scoring_runtime": score_runtime,
        }

    require(arms["adamw"]["training"]["ordered_work"] == arms["muon"]["training"]["ordered_work"] == binding["work"],
            "Optimizer arms do not match the sealed update prefix")
    write_summary(output, {
        "schema_version": 1, "requirement": plan["requirement"], "experiment": plan["experiment"],
        "qualification": "passed", "scope": plan["purpose"], "plan_sha256": PLAN_SHA256,
        "script_sha256": digest(Path(__file__)), "executables": binaries,
        "host": {key: host[key] for key in ("revision", "lock_sha256", "system", "cpu_model",
                                           "cpu_affinity", "cpu_quota", "memory_limit")},
        "execution": execution, "source": source, "verified_inputs": binding, "arms": arms,
    })
    print(output / "qualification.yaml", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="sealed OPTIMIZER_QUALIFICATION.yaml")
    parser.add_argument("--output", type=Path, required=True, help="the registered fresh directory under target/")
    parser.add_argument("--trainer", type=Path, help="pinned release tinystories-trial executable")
    parser.add_argument("--scorer", type=Path, help="separate release race-quality-eval executable")
    parser.add_argument("--verify-only", action="store_true", help="verify input binding without launching either executable")
    args = parser.parse_args(argv)
    try:
        require(bool(args.trainer) == bool(args.scorer) and (args.verify_only or args.trainer is not None),
                "Pass both --trainer and --scorer for execution")
        plan_path = under_root(args.plan)
        output = under_root(args.output).resolve()
        plan, binding = verify_plan(plan_path, output)
        binaries = {}
        if args.trainer:
            trainer, scorer = (under_root(path).resolve(strict=True) for path in (args.trainer, args.scorer))
            require(trainer != scorer and all(path.is_file() and os.access(path, os.X_OK)
                                               for path in (trainer, scorer)),
                    "Select two distinct executable release tools")
            binaries = {"trainer": digest(trainer), "scorer": digest(scorer)}
        if args.verify_only:
            print(json.dumps({
                "qualification": "inputs_verified", "plan_sha256": PLAN_SHA256, "executables": binaries,
                "training_or_scoring_executed": False, **binding,
            }, sort_keys=True, allow_nan=False))
        else:
            run_qualification(plan, binding, output, trainer, scorer, binaries)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
