#!/usr/bin/env python3
"""Qualify and measure the registered TinyStories EXP05 CPU comparison."""

import argparse
from hashlib import sha256
import json
from math import exp, isclose, isfinite
from pathlib import Path
import runpy
from shutil import copytree
from statistics import mean, stdev
from struct import pack
import subprocess
from time import monotonic

import yaml


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "docs/race/experiments"
REGISTRATION = EXPERIMENTS / "RACEEXP05-norm-information/CALIBRATION.yaml"
BASELINE = EXPERIMENTS / "RACEEXP02-matched-baselines/STUDY.yaml"
CONTROL = "experimental-paper-ratio"
CANDIDATE = "experimental-key-norm-gate-v1"
PROFILE = "key-norm-gate-v1"
SCORE_REPLAY_TOLERANCE = 1e-5
TRACE_KEYS = (
    "step", "epoch", "epoch_completed", "selected_windows", "input_count",
    "scheduled_positions", "padded_positions", "supervised_count", "applied_learning_rate",
)
SUPPORT = runpy.run_path(str(ROOT / "race/scripts/race-performance-evaluate.py"))
digest, read_json, write_json, require = (
    SUPPORT[name] for name in ("digest", "read_json", "write_json", "require")
)


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def payload_sha256(path):
    """Hash the aligned Burnpack v1 data section across record metadata changes."""
    raw = path.read_bytes()
    require(raw[:6] == b"NRUB\x01\x00", f"Expected a Burnpack v1 record at {path}")
    metadata_end = 10 + int.from_bytes(raw[6:10], "little")
    data_start = (metadata_end + 255) // 256 * 256
    require(data_start < len(raw), f"No tensor payload at {path}")
    return sha256(raw[data_start:]).hexdigest()


def trace_identity(rows, keys=TRACE_KEYS):
    work = [[row[key] for key in keys] for row in rows]
    return sha256(json.dumps(work, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Study:
    def __init__(self, args):
        self.output = args.output.resolve()
        require(self.output.is_relative_to(ROOT / "target") and self.output != ROOT / "target",
                "Study output must be beneath the ignored target directory")
        self.trainer = args.trainer.resolve()
        self.evaluator = args.evaluator.resolve()
        self.candidate = args.candidate.resolve()
        self.legacy_trainer = args.legacy_trainer.resolve() if args.legacy_trainer else None
        self.legacy_evaluator = args.legacy_evaluator.resolve() if args.legacy_evaluator else None
        self.frozen_calibration = read_yaml(args.frozen_calibration) if args.frozen_calibration else None
        self.registration = read_yaml(REGISTRATION)
        self.recipe = read_yaml(BASELINE)
        self.options = self.recipe["training"]
        self.data = self.recipe["train_and_primary_validation"]
        self.cohort = self.recipe["trajectory_validation"]
        self.tokenizer = self.recipe["tokenizer_sha256"]
        self.rss_cap = self.recipe["supervisor"]["per_child_max_rss_bytes"]
        self.started = monotonic()
        self.deadline = self.started + (360 if args.mode == "preflight" else
                                        self.recipe["supervisor"]["full_campaign_max_wall_seconds"])
        self.host = SUPPORT["capture_host"](self.trainer, self.evaluator)
        require(self.host["worker_count"] >= 3, "Three effective CPU workers are required")
        self.env = SUPPORT["worker_environment"](self.host)
        self.env.update(RAYON_NUM_THREADS="3", OMP_NUM_THREADS="3")
        self.host.update(features=args.features.split(","), features_source="operator_declared")
        registered = self.registration["source_models"]
        self.archive = read_yaml(REGISTRATION.parent / registered["origin"])
        self.archived = {pair["seed"]["id"]: pair for pair in self.archive["pairs"]}
        require(self.archive["study"]["study_sha256"] == digest(BASELINE), "Archived recipe changed")
        self.identity = {
            "mode": args.mode, "host": self.host, "calibration_registration_sha256": digest(REGISTRATION),
            "recipe_sha256": digest(BASELINE), "candidate_executable_sha256": digest(self.candidate),
            "script_sha256": digest(Path(__file__)), "address_space_limit_bytes": self.rss_cap,
        }
        if self.legacy_trainer is not None:
            self.identity["legacy_trainer_sha256"] = digest(self.legacy_trainer)
            self.identity["legacy_evaluator_sha256"] = digest(self.legacy_evaluator)
        if self.frozen_calibration is not None:
            self.identity["frozen_calibration_sha256"] = digest(args.frozen_calibration)
        for data in (self.data, self.cohort):
            path = ROOT / data["manifest"]
            require(digest(path) == data["sha256"], f"Dataset manifest changed at {path}")
            manifest = read_json(path)
            held_out = next(split for split in manifest["splits"] if split["name"] == "validation")
            require(manifest["tokenizer"]["artifact"]["sha256"] == self.tokenizer and
                    held_out["target_tokens"] == data["validation_targets"], "Dataset binding changed")
        self.output.mkdir(parents=True)
        (self.output / "receipts").mkdir()
        write_json(self.output / "identity.json", self.identity)

    def call(self, label, binary, arguments, seconds):
        output = self.output / "receipts" / f"{label}.json"
        budget = min(seconds, self.deadline - monotonic())
        require(budget > 0, "Global study deadline reached")
        print(f"Start {label}", flush=True)
        receipt = SUPPORT["call"](binary, arguments, output, self.env, timeout=budget,
                                  memory_limit=self.rss_cap, sample_interval=0.1)
        require((receipt["resources"]["sampled_rss_peak_bytes"] or 0) < self.rss_cap,
                f"RSS cap reached in {label}")
        write_json(output.with_suffix(".receipt.json"), receipt)
        print(f"Finish {label} in {receipt['wall_ns'] / 1e9:.2f}s", flush=True)
        return output, receipt

    def reject(self, label, binary, arguments, expected):
        command = [str(binary), *map(str, arguments)]
        seconds = min(20, self.deadline - monotonic())
        require(seconds > 0, "Global study deadline reached")
        result = subprocess.run(command, cwd=ROOT, env=self.env, timeout=seconds,
                                capture_output=True, text=True, check=False)
        receipt = {"argv": command, "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
        write_json(self.output / "receipts" / f"{label}.rejection.json", receipt)
        require(result.returncode > 0 and not result.stdout.strip() and
                all(fragment in result.stderr.lower() for fragment in expected),
                f"Expected explicit rejection for {label}, see the rejection receipt")
        return receipt

    def calibrate(self, seed, output):
        source = self.registration["source_models"]
        dev = self.registration["development_input"]
        archived_run = ROOT / source["root"] / seed["id"] / CONTROL
        capture = archived_run / source["capture_checkpoint"]
        initial = archived_run / source["training_initial_checkpoint"]
        anchor = self.archived[seed["id"]]
        require(seed["capture_manifest_sha256"] == digest(capture / "manifest.json") ==
                anchor["primary"][CONTROL]["model_manifest_sha256"], "Calibration source changed")
        require(digest(initial / "manifest.json") == seed["initial_manifest_sha256"] ==
                anchor["primary"][CONTROL]["trajectory"][0]["boundary"]["model_manifest_sha256"],
                "Archived initial model changed")
        require(digest(ROOT / dev["manifest"]) == dev["manifest_sha256"], "Calibration manifest changed")
        calibration = output / "calibration.json"
        self.call(f"{seed['id']}-calibrate", self.candidate, [
            "calibrate", "--source-model", capture, "--source-manifest-sha256", seed["capture_manifest_sha256"],
            "--data", ROOT / dev["manifest"], "--output", calibration, *self.seed_arguments(seed),
        ], 90)
        capsule = read_json(calibration)
        estimator = self.registration["estimator"]
        require(capsule["attention_profile"] == PROFILE and capsule["source_step"] == 1024 and
                capsule["source_model_manifest_sha256"] == seed["capture_manifest_sha256"] and
                capsule["source_training_manifest_sha256"] == self.data["sha256"] and
                capsule["source_config"] == read_json(initial / "config.json") and
                capsule["tokenizer_sha256"] == self.tokenizer and
                capsule["development_manifest_sha256"] == dev["manifest_sha256"] and
                capsule["development_document_id"] == dev["row"] and capsule["development_width"] == dev["width"] and
                capsule["development_token_ids_sha256"] == dev["token_sha256"] and capsule["seeds"] == {
                    "data": seed["data_seed"], "weights": seed["weight_seed"], "planes": seed["plane_seed"],
                }, f"Calibration provenance differs for {seed['id']}")
        layers = estimator["scales_per_seed"]
        require(len(capsule["layer_scales"]) == len(capsule["layer_medians_f64"]) == layers and
                capsule["valid_key_norms_per_layer"] == [estimator["key_norms_per_layer"]] * layers and
                all(isfinite(scale) and scale > 0 and pack("<f", scale) == pack("<f", median)
                    for scale, median in zip(capsule["layer_scales"], capsule["layer_medians_f64"], strict=True)),
                "Invalid frozen scales or calibration counts")
        return initial, calibration

    @staticmethod
    def seed_arguments(seed):
        return ["--data-seed", seed["data_seed"], "--weight-seed", seed["weight_seed"],
                "--plane-seed", seed["plane_seed"]]

    def train(self, seed, route, output, original, calibration, steps, *, legacy=False):
        label = f"{seed['id']}-{route}" + ("-feature-off" if legacy else "")
        options = self.options
        args = ["--route", route, "--config", original / "config.json", "--data", ROOT / self.data["manifest"],
                "--output", output, "--seconds", options["wall_seconds"],
                "--final-save-seconds", options["final_save_seconds"], "--max-updates", steps,
                "--snapshot-every", options["max_updates"], "--worker-wait", options["worker_wait"],
                "--optimizer", options["optimizer"], "--export-initial", *self.seed_arguments(seed)]
        if steps == options["max_updates"]:
            args.extend(["--snapshot-at", "100,256"])
        if route == CANDIDATE:
            args.extend(["--key-norm-calibration", calibration])
        trainer = self.legacy_trainer if legacy else self.trainer
        _, receipt = self.call(f"{label}-train", trainer, args, options["supervisor_wall_seconds"])
        report = read_json(output / "result.json")
        require(report["route"] == route and report["initial_step"] == 0 and
                report["progress"]["optimizer_steps"] == steps and report["stop_reason"] == "max_updates" and
                report["worker_wait"] == options["worker_wait"] and report["rayon_workers"] == options["workers"] and
                report["optimizer"] == options["optimizer"], f"Run did not finish the registered work for {label}")
        require(report["manifest_sha256"] == self.data["sha256"] and report["tokenizer_sha256"] == self.tokenizer,
                f"Training dataset provenance differs for {label}")
        require(report["config"] == read_json(original / "config.json") and report["options"] == {
            "step": {"batch_size": options["batch"], "learning_rate": options["base_learning_rate"],
                     "data_seed": seed["data_seed"], "weight_seed": seed["weight_seed"], "plane_seed": seed["plane_seed"]},
            "accumulation_steps": 1, "warmup_updates": options["warmup_updates"],
        }, f"Resolved model or training recipe differs for {label}")
        anchor = self.archived[seed["id"]]
        require(report["initial_shared_weights_sha256"] == anchor["initial_shared_weights_sha256"],
                f"Initial shared weights differ from EXP02 in {label}")
        initial = output / "initial-model"
        payload = payload_sha256(initial / "model.bpk")
        require(payload == payload_sha256(original / "model.bpk"), f"Initial tensor payload differs in {label}")
        require(digest(initial / "manifest.json") == report["initial_export"]["model_manifest_sha256"],
                f"Initial model digest mismatch in {label}")
        binding = report.get("key_norm_gate")
        if route == CANDIDATE:
            capsule = read_json(calibration)
            require(binding["attention_profile"] == PROFILE, f"Candidate training profile differs in {label}")
        else:
            require(binding is None, f"Unexpected key-norm gate in {label}")
        trace = (output / "steps.jsonl").read_bytes()
        rows = [json.loads(line) for line in trace.splitlines()]
        require([row["step"] for row in rows] == list(range(1, steps + 1)), f"Trace extent differs in {label}")
        layer_counter = "key_norm_gate_v1_layers" if route == CANDIDATE else "experimental_paper_ratio_layers"
        layer_count = report["config"]["model"]["layers"]
        for row in rows:
            lr = options["base_learning_rate"] * min(1, row["step"] / options["warmup_updates"])
            admissions = row["admissions"]
            require(row["gradient_tensors"] > 0 and row["supervised_count"] > 0 and
                    len(row["selected_windows"]) == options["batch"] and isfinite(row["nll_sum"]) and
                    isclose(row["applied_learning_rate"], lr, abs_tol=1e-10) and
                    admissions["chunked_vocab_updates"] == 1 and admissions[layer_counter] == layer_count and
                    sum(value for key, value in admissions.items() if key.endswith("_layers")) == layer_count,
                    f"Invalid step {row['step']} in {label}")
        checkpoints = [0, 100, 256, steps] if steps == options["max_updates"] else [0, steps]
        models = {0: initial}
        for step in checkpoints[1:]:
            path = output / "snapshots" / f"step-{step:010d}"
            boundary = read_json(path / "boundary.json")
            prefix = trace[:boundary["trace_bytes"]]
            require(boundary["step"] == step and boundary["route"] == route and
                    sha256(prefix).hexdigest() == boundary["trace_sha256"] and
                    len(prefix.splitlines()) == step, f"Invalid snapshot boundary at {path}")
            model = path / "model"
            require(digest(model / "manifest.json") == boundary["model_manifest_sha256"],
                    f"Invalid snapshot model digest at {path}")
            if route == CANDIDATE:
                require(boundary["key_norm_gate"] == binding and not (path / "restart").exists(),
                        f"Invalid candidate boundary at {path}")
            else:
                require(digest(path / "restart/manifest.json") == boundary["restart_manifest_sha256"],
                        f"Invalid control restart at {path}")
            models[step] = model
        if route == CANDIDATE:
            for model in models.values():
                manifest = read_json(model / "manifest.json")
                require(manifest["attention_profile"] == PROFILE and manifest["calibration"] == capsule and
                        manifest["calibration_sha256"] == binding["calibration_sha256"],
                        f"Candidate model changed its profile or calibration at {model}")
        evidence = {
            "training_runtime": receipt, "initial_tensor_payload_sha256": payload,
            "initial_shared_weights_sha256": report["initial_shared_weights_sha256"],
            "trace_sha256": sha256(trace).hexdigest(), "ordered_work_sha256": trace_identity(rows),
            "deterministic_updates_sha256": trace_identity(
                rows, TRACE_KEYS + ("nll_sum", "mean_nll", "gradient_tensors", "admissions")),
            "targets": sum(row["supervised_count"] for row in rows), "steps": steps,
            "max_actual_width": max(row["scheduled_positions"] // options["batch"] for row in rows),
        }
        if binding is not None:
            evidence["key_norm_gate"] = binding
        return models, evidence

    def score(self, seed, route, model, data, label, timeout, *, legacy=False):
        args = ["--model", model, "--data", ROOT / data["manifest"], "--split", "validation",
                "--batch-size", self.recipe["scoring"]["batch"], "--length-aware"]
        binary = self.legacy_evaluator if legacy else self.evaluator
        if route == CANDIDATE:
            binary = self.candidate
            args.insert(0, "evaluate")
        output, receipt = self.call(f"{seed['id']}-{route}-{label}", binary, args, timeout)
        report = read_json(output)
        require(report["model_manifest_sha256"] == digest(model / "manifest.json") and
                report["dataset_manifest_sha256"] == data["sha256"] and report["tokenizer_sha256"] == self.tokenizer,
                f"Score provenance differs at {output}")
        if route == CANDIDATE:
            capsule = read_json(model / "manifest.json")
            require(report["key_norm_gate"] == {
                "attention_profile": PROFILE, "calibration_sha256": capsule["calibration_sha256"],
            }, f"Candidate scoring profile differs at {output}")
        metrics = report["validation"]
        count = metrics["supervised_count"]
        require(count == data["validation_targets"] and 0 <= metrics["correct_count"] <= count and
                isfinite(metrics["nll_sum"]) and isclose(metrics["mean_nll"], metrics["nll_sum"] / count) and
                isclose(metrics["perplexity"], exp(metrics["mean_nll"])) and
                isclose(metrics["accuracy"], metrics["correct_count"] / count), f"Invalid score at {output}")
        return {"metrics": metrics, "model_manifest_sha256": report["model_manifest_sha256"], "runtime": receipt}

    def qualification_rejections(self, seed, candidate, control, initial, calibration):
        data = ["--data", ROOT / self.cohort["manifest"], "--split", "validation"]
        self.reject("ordinary-scorer-refuses-candidate", self.legacy_evaluator,
                    ["--model", candidate, *data], ("field",))
        self.reject("candidate-scorer-refuses-control", self.candidate,
                    ["evaluate", "--model", control, *data], ("expected a key-norm-gate-v1 model manifest",))
        stripped = self.output / "stripped-candidate"
        copytree(candidate, stripped)
        path = stripped / "manifest.json"
        path.write_text(json.dumps(read_json(path)["model"]), encoding="utf-8")
        self.reject("ordinary-scorer-refuses-candidate-pack", self.evaluator,
                    ["--model", stripped, *data], ("burnpack", "role"))
        self.reject("feature-off-refuses-candidate-route", self.legacy_trainer,
                    ["--route", CANDIDATE], ("invalid value", CANDIDATE))
        self.reject("candidate-refuses-resume", self.trainer, [
            "--route", CANDIDATE, "--config", initial / "config.json", "--data", ROOT / self.data["manifest"],
            "--output", self.output / "rejected-resume", "--key-norm-calibration", calibration,
            "--resume-snapshot", candidate.parent, *self.seed_arguments(seed),
        ], ("key-norm trial snapshots are model-only and cannot be resumed",))
        require(not (self.output / "rejected-resume").exists(), "Rejected resume created an output")
        tampered = self.output / "tampered-calibration"
        copytree(candidate, tampered)
        path = tampered / "manifest.json"
        manifest = read_json(path)
        manifest["calibration"]["layer_scales"][0] *= 2
        manifest["calibration"]["layer_medians_f64"][0] *= 2
        path.write_text(json.dumps(manifest), encoding="utf-8")
        self.reject("candidate-scorer-refuses-tampered-scale", self.candidate,
                    ["evaluate", "--model", tampered, *data], ("key-norm candidate profile or calibration digest mismatch",))

    def pair(self, seed, initial, calibration, preflight):
        output = self.output / seed["id"]
        steps = 2 if preflight else self.options["max_updates"]
        order = (CONTROL, CANDIDATE) if seed["id"] == "seed-b" else (CANDIDATE, CONTROL)
        trained = {arm: self.train(seed, arm, output / arm, initial, calibration, steps) for arm in order}
        identity = trained[CONTROL][1]["ordered_work_sha256"]
        require(trained[CANDIDATE][1]["ordered_work_sha256"] == identity, "Candidate and control work differ")
        anchor = self.archived[seed["id"]]
        if not preflight:
            require(identity == anchor["matched_ordered_work_sha256"], "Fresh work differs from the Exact anchor")
        scores = self.recipe["scoring"]
        arms = {}
        for arm in order:
            models, evidence = trained[arm]
            data = self.cohort if preflight else self.data
            primary = self.score(seed, arm, models[steps], data, f"primary-{steps}", scores["full_wall_seconds"])
            trajectory = {} if preflight else {
                step: self.score(seed, arm, model, self.cohort, f"trajectory-{step}", scores["trajectory_wall_seconds"])
                for step, model in models.items()
            }
            arms[arm] = {**evidence, "primary": primary, "trajectory": trajectory}
        result = {"seed": seed["id"], "calibration": read_json(calibration), "calibration_file_sha256": digest(calibration),
                  "ordered_work_sha256": identity, "arms": arms}
        if preflight:
            control = trained[CONTROL][0][steps]
            candidate = trained[CANDIDATE][0][steps]
            models, off = self.train(seed, CONTROL, output / "feature-off", initial, calibration, steps, legacy=True)
            require(off["deterministic_updates_sha256"] == arms[CONTROL]["deterministic_updates_sha256"],
                    "Feature-off control updates changed")
            require(payload_sha256(models[steps] / "model.bpk") == payload_sha256(control / "model.bpk"),
                    "Feature-off control trained weights changed")
            legacy_score = self.score(seed, CONTROL, control, self.cohort, "legacy-score", scores["trajectory_wall_seconds"],
                                      legacy=True)
            score_delta = arms[CONTROL]["primary"]["metrics"]["mean_nll"] - legacy_score["metrics"]["mean_nll"]
            require(abs(score_delta) <= SCORE_REPLAY_TOLERANCE,
                    "Same-model score differs from the feature-off scorer by over 1e-5 nats")
            self.qualification_rejections(seed, candidate, control, initial, calibration)
            result["feature_off_control"] = off
            result["feature_off_score"] = legacy_score
            result["common_build_minus_legacy_score_nll"] = score_delta
        else:
            control = arms[CONTROL]["primary"]["metrics"]["mean_nll"]
            candidate = arms[CANDIDATE]["primary"]["metrics"]["mean_nll"]
            exact = anchor["primary"]["burn-exact"]["metrics"]["mean_nll"]
            archived_control = anchor["primary"][CONTROL]["metrics"]["mean_nll"]
            require(abs(control - archived_control) <= SCORE_REPLAY_TOLERANCE,
                    "Unweighted control score replay exceeded 1e-5 nats")
            result.update(control_minus_candidate_nll=control - candidate, exact_anchor_nll=exact,
                          control_minus_exact_nll=control - exact, candidate_minus_exact_nll=candidate - exact,
                          control_replay_delta_nll=control - archived_control)
        write_json(output / "pair-summary.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "campaign"))
    for key in ("trainer", "evaluator", "candidate", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--legacy-trainer", type=Path, help="Feature-off release trainer for preflight")
    parser.add_argument("--legacy-evaluator", type=Path, help="Feature-off release evaluator for preflight")
    parser.add_argument("--frozen-calibration", type=Path, help="Reviewed qualification calibration evidence for campaign")
    parser.add_argument("--features", required=True, help="Comma-separated declared trainer/research features")
    args = parser.parse_args()
    if args.mode == "preflight" and (args.legacy_trainer is None or args.legacy_evaluator is None):
        parser.error("preflight requires --legacy-trainer and --legacy-evaluator")
    if args.mode == "campaign" and (args.legacy_trainer is not None or args.legacy_evaluator is not None):
        parser.error("feature-off executable arguments are for preflight")
    if args.mode == "campaign" and args.frozen_calibration is None:
        parser.error("campaign requires --frozen-calibration")
    study = Study(args)
    seeds = study.registration["source_models"]["seeds"]
    preflight = args.mode == "preflight"
    selected = [seeds[1]] if preflight else seeds
    inputs = {}
    calibrations = {}
    for seed in seeds:
        seed_id = seed["id"]
        output = study.output / seed_id
        output.mkdir()
        initial, path = study.calibrate(seed, output)
        inputs[seed_id] = (initial, path)
        calibration = read_json(path)
        scales = calibration["layer_scales"]
        calibrations[seed_id] = {"file_sha256": digest(path), "effective_layer_scales": scales,
                                 "effective_layer_scale_le_hex": [pack("<f", scale).hex() for scale in scales]}
    if not preflight:
        require(calibrations == study.frozen_calibration["seeds"], "Calibration replay differs from the qualification freeze")
    pairs = [study.pair(seed, *inputs[seed["id"]], preflight) for seed in selected]
    summary = {"identity": study.identity, "calibrations": calibrations,
               "pairs": pairs, "wall_seconds": monotonic() - study.started}
    if not preflight:
        effects = [pair["control_minus_candidate_nll"] for pair in pairs]
        gap = mean(pair["control_minus_exact_nll"] for pair in pairs)
        summary.update(effect_mean_nats=mean(effects), effect_sample_stdev_nats=stdev(effects),
                       effect_range_nats=[min(effects), max(effects)],
                       candidate_to_control_perplexity_ratio=exp(-mean(effects)),
                       mean_gap_closed=mean(effects) / gap if gap > 0 else None,
                       advance_for_confirmation=all(effect > SCORE_REPLAY_TOLERANCE for effect in effects))
    require(digest(study.trainer) == study.host["binary_sha256"] and
            digest(study.evaluator) == study.host["evaluator_sha256"] and
            digest(study.candidate) == study.identity["candidate_executable_sha256"], "Study executable changed")
    path = study.output / "summary.json"
    write_json(path, summary)
    print(f"Verified {args.mode} evidence at {path} sha256 {digest(path)}", flush=True)


if __name__ == "__main__":
    main()
