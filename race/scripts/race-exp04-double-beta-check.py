#!/usr/bin/env python3
"""Verify the double-beta trial, model-only publication, and score routing."""

import argparse
from hashlib import sha256
import json
from math import exp, isclose, isfinite, log1p
import os
from pathlib import Path
import runpy
from shutil import copytree
from struct import pack
from time import monotonic

import yaml


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/race/experiments/RACEEXP02-matched-baselines"
BASELINE_ROOT = ROOT / "target/race-quality-experiments/RACEEXP02-paired-baselines-seeds3-1"
KEY_NORM = ROOT / "target/race-quality-experiments/RACEEXP05-qualification-1/seed-b"
CONTROL = "experimental-paper-ratio"
CANDIDATE = "experimental-double-beta-v1"
PROFILE = "double-beta-v1"
IDENTITY = {"attention_profile": PROFILE, "beta_multiplier": 2.0}
PAIRED_CHECKS = runpy.run_path(str(ROOT / "race/scripts/race-exp05-key-norm.py"))
MONITOR = runpy.run_path(str(ROOT / "race/scripts/race-frozen-probe-supervise.py"))
require, digest, read_json, write_json, payload_sha256, trace_identity, trace_keys = (
    PAIRED_CHECKS[k] for k in ("require", "digest", "read_json", "write_json", "payload_sha256", "trace_identity", "TRACE_KEYS")
)


class Qualification:
    def __init__(self, args):
        self.out = args.output.resolve()
        require(self.out.is_relative_to(ROOT / "target") and self.out != ROOT / "target",
                "Qualification output must be below the ignored target directory")
        self.trainer, self.scorer, self.ordinary_scorer, self.off_trainer, self.key_norm_scorer = (
            getattr(args, key).resolve(strict=True) for key in (
                "trainer", "scorer", "ordinary_scorer", "off_trainer", "key_norm_scorer",
            )
        )
        self.recipe = yaml.safe_load((EVIDENCE / "STUDY.yaml").read_text())
        self.deadline = monotonic() + 360
        self.main_data = self.recipe["train_and_primary_validation"]
        self.validation = self.recipe["trajectory_validation"]
        self.seed = self.recipe["seed_tuples"][1]
        self.initial = BASELINE_ROOT / self.seed["id"] / CONTROL / "initial-model"
        self.tokenizer = self.recipe["tokenizer_sha256"]
        baseline = yaml.safe_load((EVIDENCE / "evidence/RUN_RESULTS.yaml").read_text())
        self.anchor = next(pair for pair in baseline["pairs"] if pair["seed"] == self.seed)
        for entry in (self.main_data, self.validation):
            path = ROOT / entry["manifest"]
            require(digest(path) == entry["sha256"], f"Dataset changed at {path}")
        self.platform = PAIRED_CHECKS["SUPPORT"]["capture_host"](self.trainer, self.ordinary_scorer)
        require(self.platform["worker_count"] >= 3, "Qualification expects three effective CPU workers")
        self.env = os.environ.copy()
        self.env.pop("BURN_DEVICE", None)
        self.env.update(RAYON_NUM_THREADS="3", OMP_NUM_THREADS="3")
        self.out.mkdir(parents=True)
        (self.out / "receipts").mkdir()

    def call(self, label, binary, argv, seconds, rejected=()):
        wall_budget = min(seconds, self.deadline - monotonic())
        require(wall_budget > 0, "Qualification exceeded the global 360-second cap")
        path = self.out / "receipts" / label
        path.mkdir()
        out, err = path / "stdout.log", path / "stderr.log"
        command = [str(binary), *map(str, argv)]
        caps = {"wall_seconds": wall_budget, "max_rss_bytes": self.recipe["supervisor"]["per_child_max_rss_bytes"]}
        row = MONITOR["supervise"](command, out, err, caps, self.env)
        row.update(argv=command, stdout_sha256=digest(out), stderr_sha256=digest(err))
        write_json(path / "receipt.json", row)
        print(label, row["exit_code"], f"{row['wall_seconds']:.2f}s", row["peak_rss_bytes"], flush=True)
        require(row["cutoff"] is None, f"{label} exceeded its limits")
        if rejected:
            require(row["exit_code"] > 0 and not out.read_bytes().strip() and
                    all(expected in err.read_text().lower() for expected in rejected),
                    f"{label} did not reject the artifact or route as expected")
        else:
            require(row["exit_code"] == 0, f"{label} failed; see {err}")
        return out, row

    def trial(self, label, binary, route):
        output = self.out / label
        options = self.recipe["training"]
        data = self.main_data
        args = ["--route", route, "--config", self.initial / "config.json", "--data", ROOT / data["manifest"],
                "--output", output, "--seconds", options["wall_seconds"], "--final-save-seconds", options["final_save_seconds"],
                "--max-updates", 2, "--snapshot-every", options["max_updates"], "--optimizer", "adamw",
                "--worker-wait", options["worker_wait"], "--export-initial",
                "--data-seed", self.seed["data"], "--weight-seed", self.seed["weights"], "--plane-seed", self.seed["planes"]]
        _, receipt = self.call(label, binary, args, options["supervisor_wall_seconds"])
        result = read_json(output / "result.json")
        require(result["route"] == route and result["initial_step"] == 0 and result["progress"]["optimizer_steps"] == 2 and
                result["stop_reason"] == "max_updates" and result["optimizer"] == "adamw" and result["rayon_workers"] == 3 and
                result["manifest_sha256"] == data["sha256"] and result["tokenizer_sha256"] == self.tokenizer,
                f"Unexpected completed trial metadata for {label}")
        require(result["config"] == read_json(self.initial / "config.json") and result["options"] == {
            "step": {"batch_size": options["batch"], "learning_rate": options["base_learning_rate"],
                     "data_seed": self.seed["data"], "weight_seed": self.seed["weights"], "plane_seed": self.seed["planes"]},
            "accumulation_steps": 1, "warmup_updates": options["warmup_updates"],
        } and result["worker_wait"] == options["worker_wait"], f"Resolved recipe changed in {label}")
        raw = (output / "steps.jsonl").read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        require([row["step"] for row in rows] == [1, 2], f"Unexpected trace extent for {label}")
        counter = "double_beta_v1_layers" if route == CANDIDATE else "experimental_paper_ratio_layers"
        for row in rows:
            admissions = row["admissions"]
            require(admissions[counter] == 2 and sum(v for k, v in admissions.items() if k.endswith("_layers")) == 2 and
                    admissions["chunked_vocab_updates"] == 1 and len(row["selected_windows"]) == options["batch"] and
                    row["supervised_count"] > 0 and row["gradient_tensors"] > 0 and isfinite(row["nll_sum"]) and
                    isclose(row["applied_learning_rate"], 0.003 * row["step"] / 100, abs_tol=1e-12),
                    f"Unexpected update admission in {label}")
        initial = output / "initial-model"
        payload = payload_sha256(initial / "model.bpk")
        require(payload == payload_sha256(self.initial / "model.bpk") and
                result["initial_shared_weights_sha256"] == self.anchor["initial_shared_weights_sha256"],
                f"Initial tensors changed in {label}")
        require(digest(initial / "manifest.json") == result["initial_export"]["model_manifest_sha256"],
                f"Initial manifest changed in {label}")
        final = output / "snapshots/step-0000000002"
        bound = read_json(final / "boundary.json")
        model = final / "model"
        require(bound["step"] == 2 and bound["route"] == route and bound["trace_bytes"] == len(raw) and
                bound["trace_sha256"] == sha256(raw).hexdigest() and
                digest(model / "manifest.json") == bound["model_manifest_sha256"], f"Snapshot binding changed in {label}")
        if route == CANDIDATE:
            require(result["double_beta"] == bound["double_beta"] == IDENTITY and not (final / "restart").exists(),
                    "Incorrect candidate profile or unexpected restart directory")
        else:
            require(digest(final / "restart/manifest.json") == bound["restart_manifest_sha256"] and
                    "double_beta" not in result and "double_beta" not in bound,
                    "Unweighted restart failed verification")
        return {"model": model, "initial": initial, "manifest_sha256": bound["model_manifest_sha256"],
                "initial_tensor_payload_sha256": payload, "initial_shared_weights_sha256": result["initial_shared_weights_sha256"],
                "ordered_work_sha256": trace_identity(rows), "training_targets": sum(row["supervised_count"] for row in rows),
                "deterministic_updates_sha256": trace_identity(rows, trace_keys + ("nll_sum", "mean_nll", "gradient_tensors", "admissions")),
                "training_receipt": receipt}

    def score_args(self, model):
        return ["--model", model, "--data", ROOT / self.validation["manifest"], "--split", "validation",
                "--batch-size", self.recipe["scoring"]["batch"], "--length-aware"]

    def score(self, label, scorer, trial):
        out, receipt = self.call(label, scorer, self.score_args(trial["model"]), self.recipe["scoring"]["trajectory_wall_seconds"])
        value = read_json(out)
        require(value["model_manifest_sha256"] == trial["manifest_sha256"] and
                value["dataset_manifest_sha256"] == self.validation["sha256"] and value["tokenizer_sha256"] == self.tokenizer,
                f"Scoring identity changed in {label}")
        metrics = value["validation"]
        count = metrics["supervised_count"]
        require(count == self.validation["validation_targets"] and isfinite(metrics["nll_sum"]) and
                isclose(metrics["nll_sum"] / count, metrics["mean_nll"]) and
                isclose(exp(metrics["mean_nll"]), metrics["perplexity"]) and
                isclose(metrics["correct_count"] / count, metrics["accuracy"]), f"Scoring arithmetic changed in {label}")
        return value, receipt


def beta_layers(path):
    manifest = read_json(path / "manifest.json")
    require({key: manifest[key] for key in IDENTITY} == IDENTITY, "Candidate manifest profile changed")
    layers = manifest["beta_layers"]
    require([layer["layer"] for layer in layers] == [0, 1], "Unexpected candidate layer list")
    for layer in layers:
        expected = 2 * log1p(exp(layer["theta"]))
        require(isclose(layer["effective_beta"], expected, abs_tol=1e-6, rel_tol=1e-6),
                "Candidate beta does not derive from its saved theta")
    return layers


def beta_layer_bits(layers):
    return [(layer["layer"], pack("<ff", layer["theta"], layer["effective_beta"])) for layer in layers]


def rejection_cases(work, control, candidate):
    model = candidate["model"]
    yield ("ordinary-scorer-rejects-candidate", work.ordinary_scorer, work.score_args(model), ("field",))
    yield ("candidate-scorer-rejects-control", work.scorer, work.score_args(control["model"]),
           ("expected a double-beta-v1 model manifest",))
    yield ("candidate-scorer-rejects-key-norm", work.scorer,
           work.score_args(KEY_NORM / "experimental-key-norm-gate-v1/snapshots/step-0000000002/model"),
           ("expected a double-beta-v1 model manifest",))
    yield ("key-norm-scorer-rejects-candidate", work.key_norm_scorer, ["evaluate", *work.score_args(model)],
           ("expected a key-norm-gate-v1 model manifest",))
    stripped = work.out / "stripped-candidate"
    copytree(model, stripped)
    path = stripped / "manifest.json"
    path.write_text(json.dumps(read_json(path)["model"]), encoding="utf-8")
    yield ("ordinary-scorer-rejects-candidate-role", work.ordinary_scorer, work.score_args(stripped), ("burnpack", "role"))
    tampered = work.out / "tampered-candidate"
    copytree(model, tampered)
    path = tampered / "manifest.json"
    outer = read_json(path)
    outer["beta_multiplier"] = 1.0
    path.write_text(json.dumps(outer), encoding="utf-8")
    yield ("candidate-scorer-rejects-tampered-multiplier", work.scorer, work.score_args(tampered),
           ("double-beta candidate profile or multiplier mismatch",))
    outer["beta_multiplier"] = 2.0
    outer["beta_layers"][0]["effective_beta"] *= 2
    path.write_text(json.dumps(outer), encoding="utf-8")
    yield ("candidate-scorer-rejects-tampered-layer", work.scorer, work.score_args(tampered),
           ("double-beta candidate layer metadata differs from the stored parameters",))
    yield ("feature-off-refuses-candidate-route", work.off_trainer, ["--route", CANDIDATE], ("invalid value", CANDIDATE))
    rejected = work.out / "rejected-resume"
    yield ("candidate-refuses-resume", work.trainer, ["--route", CANDIDATE, "--config", work.initial / "config.json",
           "--data", ROOT / work.main_data["manifest"], "--output", rejected, "--resume-snapshot", model.parent],
           ("double-beta trial snapshots are model-only and cannot be resumed",))
    require(not rejected.exists(), "Rejected resume created output")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("trainer", "scorer", "ordinary-scorer", "off-trainer", "key-norm-scorer", "output"):
        args.add_argument("--" + name, type=Path, required=True)
    work = Qualification(args.parse_args())
    control = work.trial("control", work.trainer, CONTROL)
    candidate = work.trial("candidate", work.trainer, CANDIDATE)
    off = work.trial("feature-off-control", work.off_trainer, CONTROL)
    require(control["ordered_work_sha256"] == candidate["ordered_work_sha256"] == off["ordered_work_sha256"],
            "The routes executed different ordered work")
    require(control["deterministic_updates_sha256"] == off["deterministic_updates_sha256"] and
            payload_sha256(control["model"] / "model.bpk") == payload_sha256(off["model"] / "model.bpk"),
            "Feature-off updates changed")
    for name, trial, scorer in (("control", control, work.ordinary_scorer), ("candidate", candidate, work.scorer)):
        trial["score"], trial["score_receipt"] = work.score(name + "-score", scorer, trial)
    require(candidate["score"]["double_beta"] == IDENTITY and
            beta_layer_bits(candidate["score"]["beta_layers"]) == beta_layer_bits(beta_layers(candidate["model"])),
            "Candidate scorer changed its beta profile")
    candidate["initial_beta_layers"] = beta_layers(candidate["initial"])
    earlier = read_json(KEY_NORM / "pair-summary.json")["arms"][CONTROL]["primary"]["metrics"]
    scorer_delta = control["score"]["validation"]["mean_nll"] - earlier["mean_nll"]
    require(abs(scorer_delta) <= 1e-5, "Unweighted same-study scoring replay exceeds 1e-5 nats")
    for label, binary, argv, expected in rejection_cases(work, control, candidate):
        work.call(label, binary, argv, 20, rejected=expected)
    for trial in (control, candidate, off):
        trial.update(model=str(trial["model"]), initial=str(trial["initial"]))
    summary = {"seed": work.seed, "host": work.platform, "control": control, "candidate": candidate,
               "feature_off": off, "prior_control_scoring_delta_nll": scorer_delta}
    out = work.out / "summary.json"
    write_json(out, summary)
    print(out, digest(out), flush=True)


if __name__ == "__main__":
    main()
