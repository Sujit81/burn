#!/usr/bin/env python3
"""Run the sealed three-seed double-beta versus unweighted TinyStories study."""

import argparse
from hashlib import sha256
from math import exp, isfinite
from pathlib import Path
import runpy
from statistics import mean, stdev
from time import monotonic

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
STUDY_SHA256 = "a13c2f4dddb71faeb3529db151aa905b8a738569264c8a00693b520a02f6ba0e"
QUALIFICATION = ROOT / "race/scripts/race-exp04-double-beta-check.py"
BASELINE = "docs/race/experiments/RACEEXP02-matched-baselines"
CHECKS = runpy.run_path(str(QUALIFICATION))
Qualification, CONTROL, CANDIDATE, IDENTITY, digest, read_json, require, write_json, beta_layers, beta_layer_bits = (
    CHECKS[key] for key in (
        "Qualification", "CONTROL", "CANDIDATE", "IDENTITY", "digest", "read_json", "require",
        "write_json", "beta_layers", "beta_layer_bits",
    )
)


def registered_inputs(path):
    content = path.read_bytes()
    require(sha256(content).hexdigest() == STUDY_SHA256, "The study file does not match the frozen registration")
    plan = yaml.safe_load(content)
    for member, expected in plan["bound_file_sha256"].items():
        require(digest(ROOT / member) == expected, f"Registered file changed: {member}")
    old = yaml.safe_load((ROOT / BASELINE / "STUDY.yaml").read_bytes())
    archived = yaml.safe_load((ROOT / BASELINE / "evidence/RUN_RESULTS.yaml").read_bytes())
    require(archived["study"]["study_sha256"] == plan["bound_file_sha256"][f"{BASELINE}/STUDY.yaml"],
            "EXP02 score and recipe binding changed")
    for section in ("train_and_primary_validation", "trajectory_validation"):
        data = plan[section]
        require(data == old[section], f"The registered {section} differs from EXP02")
        manifest = read_json(ROOT / data["manifest"])
        validation = next(split for split in manifest["splits"] if split["name"] == "validation")
        require(manifest["tokenizer"]["artifact"]["sha256"] == plan["tokenizer_sha256"] and
                validation["target_tokens"] == data["validation_targets"] and
                manifest["window"]["max_targets"] == plan["training"]["max_configured_context"],
                f"Dataset scope changed for {section}")
    matched_training = ("workers", "worker_wait", "batch", "optimizer", "base_learning_rate",
                        "warmup_updates", "max_updates", "checkpoints", "max_configured_context")
    matched_scoring = ("batch", "length_aware", "split", "primary_full_checkpoint", "trajectory_checkpoints")
    for section, keys in (("training", matched_training), ("scoring", matched_scoring)):
        require(all(plan[section][key] == old[section][key] for key in keys),
                f"The registered {section} policy differs from EXP02")
    require(plan["tokenizer_sha256"] == old["tokenizer_sha256"], "EXP02 tokenizer changed")

    anchors = {pair["seed"]["id"]: pair for pair in archived["pairs"]}
    for seed in plan["seed_tuples"]:
        anchor = anchors[seed["id"]]
        require(all(seed[key] == anchor["seed"][key] for key in ("id", "data", "weights", "planes")) and
                seed["initial_shared_weights_sha256"] == anchor["initial_shared_weights_sha256"] and
                seed["ordered_work_sha256"] == anchor["matched_ordered_work_sha256"] and
                seed["matched_training_targets"] == anchor["matched_training_targets"] and
                seed["max_actual_width"] == anchor["max_actual_width"] and
                anchor["updates"] == plan["training"]["max_updates"],
                f"EXP02 matched work or seed binding changed for {seed['id']}")
        initial = ROOT / seed["initial_model"]
        require(digest(initial / "manifest.json") == seed["initial_model_manifest_sha256"] and
                read_json(initial / "config.json")["model"]["max_positions"] == plan["training"]["max_configured_context"],
                f"Archived initial parameters or configured context changed for {seed['id']}")
    return plan, anchors


class Study(Qualification):
    def __init__(self, path, started):
        self.recipe, self.anchors = registered_inputs(path)
        self.study_path = path.resolve()
        self.started = started
        self.deadline = started + self.recipe["supervisor"]["full_campaign_max_wall_seconds"]
        self.main_data = self.recipe["train_and_primary_validation"]
        self.validation = self.recipe["trajectory_validation"]
        self.tokenizer = self.recipe["tokenizer_sha256"]
        self.trainer, self.scorer, self.ordinary_scorer = (
            (ROOT / self.recipe["executables"][name]).resolve(strict=True) for name in (
                "tinystories-trial", "race-double-beta-v1", "race-quality-eval",
            )
        )
        self.out = (ROOT / self.recipe["run_directory"]).resolve()
        require(self.out != ROOT / "target" and self.out.is_relative_to(ROOT / "target"),
                "Study output must be below the ignored target directory")
        support = CHECKS["PAIRED_CHECKS"]["SUPPORT"]
        host = support["capture_host"](self.trainer, self.ordinary_scorer)
        require(host["worker_count"] >= 3, "Study expects at least three effective CPU workers")
        host.update(features=self.recipe["features"], features_source="registered binary digests")
        self.env = support["worker_environment"](host)
        self.env.update(RAYON_NUM_THREADS="3", OMP_NUM_THREADS="3")
        self.identity = {
            "schema_version": 1, "run_id": self.recipe["run_id"], "study_sha256": STUDY_SHA256,
            "study_path": str(self.study_path), "host": host,
            "published_implementation_revision": self.recipe["published_implementation_revision"],
            "bound_file_sha256": self.recipe["bound_file_sha256"], "script_sha256": digest(SCRIPT),
            "qualification_helper_sha256": digest(QUALIFICATION),
        }
        require(monotonic() < self.deadline, "Global study deadline reached in preflight")
        self.out.mkdir(parents=True)
        (self.out / "receipts").mkdir()
        write_json(self.out / "identity.json", self.identity)

    def score_checkpoint(self, label, route, checkpoint, data, timeout):
        scorer = self.scorer if route == CANDIDATE else self.ordinary_scorer
        trial = {"model": checkpoint["model"], "manifest_sha256": checkpoint["model_manifest_sha256"]}
        score, receipt = self.score(label, scorer, trial, data=data, timeout=timeout)
        result = {"metrics": score["validation"], "model_manifest_sha256": score["model_manifest_sha256"],
                  "dataset_manifest_sha256": score["dataset_manifest_sha256"], "runtime": receipt}
        if route == CANDIDATE:
            layers = checkpoint["beta_layers"]
            require(score["double_beta"] == IDENTITY and beta_layer_bits(score["beta_layers"]) == beta_layer_bits(layers),
                    f"Candidate beta bindings differ for {label}")
            result.update(double_beta=score["double_beta"], beta_layers=layers)
        else:
            require("double_beta" not in score and "beta_layers" not in score, f"Unexpected control profile for {label}")
        return result

    def pair(self, seed):
        self.seed, self.anchor = seed, self.anchors[seed["id"]]
        self.initial = ROOT / seed["initial_model"]
        steps = self.recipe["training"]["max_updates"]
        checkpoints = self.recipe["training"]["checkpoints"]
        batch = self.recipe["training"]["batch"]
        order = seed["order"]
        require(sorted(order) == sorted((CONTROL, CANDIDATE)), "Invalid registered route order")
        directory = self.out / seed["id"]
        directory.mkdir()
        trained = {}
        for route in order:
            label = f"{seed['id']}/{route}"
            receipt = f"{seed['id']}-{route}"
            # Keep training outputs and receipt labels under the same per-seed prefix.
            report, models, rows = self.train(label, self.trainer, route, steps, checkpoints[1:-1])
            require(report["ordered_work_sha256"] == seed["ordered_work_sha256"] and
                    report["training_targets"] == seed["matched_training_targets"] and
                    len(rows) == steps and all(row["scheduled_positions"] % batch == 0 for row in rows),
                    f"Ordered training work differs from the registered EXP02 arm for {label}")
            width = max(row["scheduled_positions"] // batch for row in rows)
            require(width == seed["max_actual_width"], f"Actual maximum training width changed for {label}")
            if route == CANDIDATE:
                for checkpoint in models.values():
                    layers = beta_layers(checkpoint["model"])
                    checkpoint["beta_layers"] = layers
                    checkpoint["beta_layers_fp32_le_hex"] = [
                        {"layer": layer, "theta_effective_beta": bits.hex()} for layer, bits in beta_layer_bits(layers)
                    ]
            trained[route] = (receipt, report, models, width)
        require(trained[CONTROL][1]["initial_tensor_payload_sha256"] ==
                trained[CANDIDATE][1]["initial_tensor_payload_sha256"], "Paired initial tensors differ")

        scores = self.recipe["scoring"]
        arms = {}
        for route in order:
            label, report, models, width = trained[route]
            primary = self.score_checkpoint(
                f"{label}-primary-{steps}", route, models[steps], self.main_data, scores["full_wall_seconds"],
            )
            trajectory = {
                step: self.score_checkpoint(f"{label}-trajectory-{step}", route, models[step],
                                            self.validation, scores["trajectory_wall_seconds"])
                for step in scores["trajectory_checkpoints"]
            }
            evidence = {
                "training_runtime": report["training_receipt"],
                "trace_sha256": models[steps]["trace_sha256"],
                "ordered_work_sha256": report["ordered_work_sha256"],
                "deterministic_updates_sha256": report["deterministic_updates_sha256"],
                "initial_tensor_payload_sha256": report["initial_tensor_payload_sha256"],
                "initial_shared_weights_sha256": report["initial_shared_weights_sha256"],
                "targets": report["training_targets"], "steps": steps, "max_actual_width": width,
                "checkpoints": {step: {**checkpoint, "model": str(checkpoint["model"])} for step, checkpoint in models.items()},
                "primary": primary, "trajectory": trajectory,
            }
            if route == CANDIDATE:
                evidence["double_beta"] = IDENTITY
            arms[route] = evidence
        control = arms[CONTROL]["primary"]["metrics"]["mean_nll"]
        candidate = arms[CANDIDATE]["primary"]["metrics"]["mean_nll"]
        archived_control = self.anchor["primary"][CONTROL]["metrics"]["mean_nll"]
        replay = control - archived_control
        require(abs(replay) <= self.recipe["control_replay_tolerance_nats"],
                f"Unweighted full-validation replay exceeded tolerance for {seed['id']}")
        exact = self.anchor["primary"]["burn-exact"]["metrics"]["mean_nll"]
        require(isfinite(exact), "Nonfinite archived Exact anchor")
        result = {
            "seed": seed["id"], "seed_tuple": {key: seed[key] for key in ("data", "weights", "planes")},
            "order": order, "ordered_work_sha256": seed["ordered_work_sha256"],
            "matched_training_targets": seed["matched_training_targets"], "arms": arms,
            "control_minus_candidate_nll": control - candidate, "exact_anchor_nll": exact,
            "control_minus_exact_nll": control - exact, "candidate_minus_exact_nll": candidate - exact,
            "control_replay_delta_nll": replay,
        }
        write_json(directory / "pair-summary.json", result)
        return result

    def finish(self, pairs):
        require(len(pairs) == len(self.recipe["seed_tuples"]) == 3, "Missing registered seed pairs")
        require(digest(self.study_path) == STUDY_SHA256 and digest(SCRIPT) == self.identity["script_sha256"] and
                digest(QUALIFICATION) == self.identity["qualification_helper_sha256"],
                "Study registration or runner changed during execution")
        for member, expected in self.recipe["bound_file_sha256"].items():
            require(digest(ROOT / member) == expected, f"Registered file changed during the study: {member}")
        receipts = sorted((self.out / "receipts").rglob("receipt.json"))
        expected_child_count = len(pairs) * 2 * (2 + len(self.recipe["scoring"]["trajectory_checkpoints"]))
        require(len(receipts) == expected_child_count, "Missing per-child telemetry receipts")
        peak_rss = max(read_json(path)["peak_rss_bytes"] for path in receipts)
        effects = [pair["control_minus_candidate_nll"] for pair in pairs]
        gap = mean(pair["control_minus_exact_nll"] for pair in pairs)
        effect = mean(effects)
        elapsed = monotonic() - self.started
        require(monotonic() < self.deadline, "Global study deadline reached before final publication")
        result = {
            "schema_version": 1, "run_id": self.recipe["run_id"], "study_sha256": STUDY_SHA256,
            "identity": self.identity, "pairs": pairs, "campaign_wall_seconds": elapsed,
            "child_peak_rss_bytes": peak_rss, "child_count": len(receipts),
            "effect_mean_nats": effect, "effect_sample_stdev_nats": stdev(effects),
            "effect_range_nats": [min(effects), max(effects)],
            "candidate_to_control_perplexity_ratio": exp(-effect),
            "mean_gap_closed": effect / gap if gap > 0.0 else None,
            "progression_pass": all(gain > self.recipe["minimum_each_seed_gain_nats"] for gain in effects),
        }
        summary = self.out / "summary.json"
        write_json(summary, result)
        print(f"Verified study evidence at {summary} sha256 {digest(summary)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="exact registered DOUBLE_BETA_STUDY.yaml")
    args = parser.parse_args()
    study = Study(args.study, monotonic())
    study.finish([study.pair(seed) for seed in study.recipe["seed_tuples"]])


if __name__ == "__main__":
    main()
