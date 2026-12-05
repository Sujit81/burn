#!/usr/bin/env python3
"""Verify and summarize the frozen reciprocal-readout campaign."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

import yaml


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/race/experiments/RACEEXP12-transfer-distillation/FROZEN_TRANSFER_REGISTRATION.yaml"
RECIPIENTS = ("exact", "paper")
SCHEDULES = ("EE", "EP", "PE", "PP")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return sha256(value).hexdigest()


def sealed(path, expected):
    value = path.read_bytes()
    require(digest(value) == expected, f"digest mismatch: {path.name}")
    return value


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def verify_cohort(plan, dataset):
    source = plan["source"]
    cohort = plan["cohort"]
    earlier = yaml.safe_load((PLAN.parent / source["cohort_exclusions"]).read_bytes())["source"]
    excluded = set()
    revision = source["exclusion_spec_base"]
    for name in git("ls-tree", "-r", "--name-only", revision, "docs/race/experiments").decode().splitlines():
        if name.endswith("spec.json"):
            prior = json.loads(git("show", f"{revision}:{name}"))
            excluded.update(capture["input"]["document_id"] for capture in prior.get("captures", []) if capture["input"]["split"] == "validation")
    for case, sha in earlier["excluded_cohort_validation_sha256"].items():
        content = sealed(ROOT / earlier["excluded_cohort_root"] / case / "validation.jsonl", sha)
        excluded.update(json.loads(line)["document_id"] for line in content.splitlines())
    exclusions = ("\n".join(sorted(excluded)) + "\n").encode("ascii")
    require(len(excluded) == cohort["exclusion_count"] and digest(exclusions) == cohort["excluded_ids_sha256"], "exact prior-story exclusions")
    path = ROOT / dataset["manifest"]
    manifest = json.loads(sealed(path, dataset["manifest_sha256"]))
    tokenizer = manifest["tokenizer"]["artifact"]
    require(tokenizer["sha256"] == dataset["tokenizer_sha256"], "registered tokenizer")
    sealed(path.parent / tokenizer["file"], tokenizer["sha256"])
    artifact = next(part["artifact"] for part in manifest["splits"] if part["name"] == "validation")
    require(artifact["sha256"] == dataset["validation_shard_sha256"], "registered validation shard")
    shard = sealed(path.parent / artifact["file"], artifact["sha256"])
    band_rows = [[] for _ in cohort["width_bands"]]
    for line in shard.splitlines():
        row = json.loads(line)
        name = row["document_id"]
        width = len(row["tokens"]) - 1
        if row["start"] != 0 or name in excluded:
            continue
        for index, (lower, upper) in enumerate(cohort["width_bands"]):
            if lower <= width <= upper:
                rank = digest((cohort["salt"] + name).encode("ascii"))
                band_rows[index].append((rank, name, row["tokens"]))
    require([len(rows) for rows in band_rows] == cohort["eligible_counts"], "registered width populations")
    stories = []
    for index, rows in enumerate(band_rows):
        for _, name, tokens in sorted(rows, key=lambda row: row[:2])[:4]:
            token_bytes = b"".join(token.to_bytes(4, "little") for token in tokens)
            stories.append({"document_id": name, "band": index, "start": 0, "width": len(tokens) - 1, "token_ids_sha256": digest(token_bytes)})
    require(stories == dataset["stories"] and len(stories) == cohort["stories"], "exact subset and complete token spans")
    require(sum(story["width"] for story in stories) == cohort["targets_per_cell"], "registered same-target denominator")


def verify_inputs(plan, spec):
    cfg = plan["execution"]
    require(spec["experiment_id"] == plan["experiment"] and spec["treatment"] == cfg["treatment"], "registered treatment")
    require(spec["schedules"] == plan["operator"]["schedules"] == list(SCHEDULES), "registered layer schedules")
    require(spec["budget"] == {"batch_size": cfg["batch"], "rayon_workers": cfg["workers"], "omp_workers": cfg["workers"], "wall_seconds": cfg["wall_seconds_max"], "max_rss_bytes": cfg["rss_bytes_max"]}, "registered CPU limits")
    expected_pairs = [(seed, step) for seed in cfg["seeds"] for step in cfg["checkpoints"]]
    require([(pair["seed"], pair["step"]) for pair in spec["pairs"]] == expected_pairs, "exact matched checkpoint grid")
    shared = set()
    verified_pairs = []
    for pair in spec["pairs"]:
        paired_models, prior_initializations = [], []
        verified = {"seed": pair["seed"], "step": pair["step"]}
        for recipient in RECIPIENTS:
            source = pair[recipient]
            seal = json.loads(sealed(ROOT / source["archive_seal"], source["archive_seal_sha256"]))
            require(seal["route"] == ("burn-exact" if recipient == "exact" else "experimental-paper-ratio"), "archived route identity")
            row = seal["initial_export"] if pair["step"] == 0 else seal
            require(row["step"] == pair["step"] and row["model_manifest_sha256"] == source["manifest_sha256"], "archived step and model bind")
            path = ROOT / source["model_dir"]
            model = json.loads(sealed(path / "manifest.json", source["manifest_sha256"]))
            attention = {"mode": "exact"} if recipient == "exact" else {
                "mode": "race_paper_ratio", "semantics_version": 1, "tables": 3, "planes_per_table": 3, "beta": {"kind": "learned"},
            }
            require(model["attention"] == attention and model["position_policy"] == "absolute_zero_based", "ordinary attention and position semantics")
            require(model["model"]["layers"] == 2 and model["tokenizer"]["artifact"]["sha256"] == spec["dataset"]["tokenizer_sha256"], "supported model geometry and tokenizer")
            for artifact in (model["config"], model["model_record"], model["tokenizer"]["artifact"]):
                require(len(sealed(path / artifact["file"], artifact["sha256"])) == artifact["bytes"], "exact model bundle member")
            paired_models.append(model["model"])
            if pair["step"] == 0:
                prior_initializations.append(seal["initial_shared_weights_sha256"])
            shared.add(source["manifest_sha256"])
            verified[recipient] = {
                "manifest_sha256": source["manifest_sha256"], "archive_seal_sha256": source["archive_seal_sha256"],
                "model_record_sha256": model["model_record"]["sha256"],
            }
        require(paired_models[0] == paired_models[1], "exact same recipient geometry")
        if pair["step"] == 0:
            require(prior_initializations[0] == prior_initializations[1], "original identical shared initialization seal")
        verified_pairs.append(verified)
    require(len(shared) == cfg["distinct_model_artifacts"], "distinct source artifacts")
    verify_cohort(plan, spec["dataset"])
    return verified_pairs


def summarize_group(rows):
    targets = sum(row["targets"] for row in rows)
    cells = {
        recipient: {schedule: {
            "mean_nll": math.fsum(row["recipients"][recipient][schedule]["nll_sum"] for row in rows) / targets,
            "top1_accuracy": sum(row["recipients"][recipient][schedule]["correct"] for row in rows) / targets,
        } for schedule in SCHEDULES} for recipient in RECIPIENTS
    }
    loss = {recipient: {schedule: arm["mean_nll"] for schedule, arm in schedules.items()} for recipient, schedules in cells.items()}
    exact, paper = (loss[recipient] for recipient in RECIPIENTS)
    return {
        "targets_per_arm": targets,
        "recipients": cells,
        "native_nll_gap": paper["PP"] - exact["EE"],
        "pp_recipient_gain": paper["PP"] - exact["PP"],
        "trunk_readout_interaction": (exact["PP"] - exact["EE"]) - (paper["PP"] - paper["EE"]),
        "layer_effects_vs_ee": {recipient: {
            "early_p_only": schedule["PE"] - schedule["EE"], "late_p_only": schedule["EP"] - schedule["EE"],
            "both_p": schedule["PP"] - schedule["EE"],
            "additional_joint_effect": schedule["PP"] - schedule["PE"] - schedule["EP"] + schedule["EE"],
        } for recipient, schedule in loss.items()},
    }


def inspect(run, plan, spec, verified_pairs):
    cfg = plan["execution"]
    runtime = json.loads((run / "runtime.json").read_bytes())
    raw = sealed(run / "probe.jsonl", runtime["stdout_sha256"])
    sealed(run / "stderr.log", runtime["stderr_sha256"])
    require(runtime["run_id"] == spec["run_id"] and runtime["spec_file_sha256"] == cfg["spec_file_sha256"], "runtime identity")
    require(runtime["limits"] == spec["budget"] and runtime["workers"] == cfg["workers"], "runtime CPU limits")
    require(runtime["exit_code"] == 0 and runtime["cutoff"] is None and 0 < runtime["wall_seconds"] <= cfg["wall_seconds_max"] and 0 < runtime["peak_rss_bytes"] < cfg["rss_bytes_max"], "supervised runtime completion")
    require(type(runtime["child_pid"]) is int and runtime["child_pid"] > 0, "recorded selected child PID")
    cpu = [runtime[field] for field in ("cpu_user_seconds", "cpu_system_seconds", "cpu_seconds")]
    require(all(math.isfinite(value) and value >= 0 for value in cpu) and math.isclose(cpu[0] + cpu[1], cpu[2], rel_tol=0, abs_tol=1e-12), "selected-child CPU accounting")
    peaks = [runtime[field] for field in ("wait4_peak_rss_bytes", "sampled_vm_hwm_peak_bytes")]
    require(all(type(value) is int and value >= 0 for value in peaks) and runtime["peak_rss_bytes"] == max(peaks), "selected-child RSS accounting")
    binary, *arguments = runtime["argv"]
    require(arguments == ["--spec", str(PLAN.with_name(cfg["spec"])), "probe"], "runtime command")
    sealed(Path(binary), runtime["binary_sha256"])
    start, *rows, done = (json.loads(line) for line in raw.splitlines())
    require(start["event"] == "probe_start" and done["event"] == "probe_complete" and start["resolved_spec"] == spec, "complete resolved event stream")
    protocol = start["transfer_protocol"]
    require(start["spec_file_sha256"] == cfg["spec_file_sha256"] and protocol["fit_or_training"] is False, "executed frozen specification")
    require(protocol["recipients"] == list(RECIPIENTS) and protocol["schedules"] == list(SCHEDULES) and protocol["targets_per_cell"] == plan["cohort"]["targets_per_cell"], "executed paired readout grid")
    resolution = start["resolved_spec_sha256"]
    require(resolution == digest(json.dumps(spec, ensure_ascii=False, separators=(",", ":")).encode()), "exact resolved specification seal")
    require(all(event["run_id"] == spec["run_id"] and event["resolved_spec_sha256"] == resolution for event in (start, *rows, done)), "same event identity")
    expected = [(i, j, pair, story) for i, pair in enumerate(spec["pairs"]) for j, story in enumerate(spec["dataset"]["stories"])]
    for row, (pair_index, story_index, pair, story) in zip(rows, expected, strict=True):
        label = f"pair {pair_index}, story {story_index}"
        require(row["event"] == "capture" and row["pair_index"] == pair_index and row["story_index"] == story_index, f"{label} ordered receipt")
        require(row["seed"] == pair["seed"] and row["step"] == pair["step"] and row["story"] == story and row["targets"] == story["width"], f"{label} registered membership and targets")
        require(all(row[f"{name}_manifest_sha256"] == pair[name]["manifest_sha256"] for name in RECIPIENTS), f"{label} recipient binds")
        require(row["native_logits_bitwise"] is True and row["step_zero_logits_bitwise"] is (True if pair["step"] == 0 else None), f"{label} exact native and initialization controls")
        require(set(row["recipients"]) == set(RECIPIENTS), f"{label} complete recipients")
        for schedules in row["recipients"].values():
            require(set(schedules) == set(SCHEDULES), f"{label} all schedules")
            for arm in schedules.values():
                require(math.isfinite(arm["nll_sum"]) and arm["nll_sum"] >= 0 and type(arm["correct"]) is int and 0 <= arm["correct"] <= row["targets"], f"{label} valid scores")
                require(math.isclose(arm["mean_nll"], arm["nll_sum"] / row["targets"], rel_tol=0, abs_tol=1e-12), f"{label} exact loss denominator")
        if pair["step"] == 0:
            require(row["recipients"]["exact"] == row["recipients"]["paper"], f"{label} identical initial schedules")
    require(done["pairs"] == 12 and done["stories"] == 16 and done["captures"] == len(rows) == 192, "complete paired cells")
    require(done["verified_pairs"] == verified_pairs, "verified checkpoint records on completed probe")
    target_total = len(spec["pairs"]) * plan["cohort"]["targets_per_cell"] * len(RECIPIENTS) * len(SCHEDULES)
    require(done["total_scored_targets"] == target_total and done["native_logits_checks"] == len(rows) * 2 and done["step_zero_schedule_checks"] == 3 * 16 * 4, "complete score and bitwise control counts")
    trajectory, seeds, bands = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        trajectory[row["step"]].append(row)
        if row["step"] == cfg["checkpoints"][-1]:
            seeds[row["seed"]].append(row)
            bands[row["story"]["band"]].append(row)
    checkpoint = {step: summarize_group(group) for step, group in trajectory.items()}
    seed_summary = {name: summarize_group(group) for name, group in seeds.items()}
    band_summary = {name: summarize_group(group) for name, group in bands.items()}
    thresholds = plan["gate"]
    terminal_gain = checkpoint[cfg["checkpoints"][-1]]["pp_recipient_gain"]
    band_gains = [group["pp_recipient_gain"] for group in band_summary.values()]
    gates = {
        "pooled_gain": terminal_gain >= thresholds["minimum_pooled_pp_gain"],
        "seed_consistency": all(group["pp_recipient_gain"] > thresholds["minimum_each_seed_pp_gain_exclusive"] for group in seed_summary.values()),
        "width_band_gain": sum(gain > thresholds["gaining_width_band_threshold_exclusive"] for gain in band_gains) >= thresholds["minimum_gaining_width_bands"],
        "width_band_loss": min(band_gains) >= -thresholds["maximum_other_band_pp_loss"],
    }
    return {
        "schema_version": 1, "requirement": plan["requirement"], "run_id": spec["run_id"],
        "registration_sha256": digest(PLAN.read_bytes()), "resolved_spec_sha256": resolution,
        "runtime": runtime, "completion": done, "trajectory": checkpoint, "terminal_by_seed": seed_summary,
        "terminal_by_width_band": band_summary, "gate": {**gates, "transfer_only_nominated": all(gates.values())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        plan = yaml.safe_load(PLAN.read_bytes())
        cfg = plan["execution"]
        spec = json.loads(sealed(PLAN.with_name(cfg["spec"]), cfg["spec_file_sha256"]))
        verified_pairs = verify_inputs(plan, spec)
        if args.run is None:
            result = {"verified_model_pairs": len(spec["pairs"]), "verified_stories": len(spec["dataset"]["stories"]), "targets_per_cell": plan["cohort"]["targets_per_cell"]}
        else:
            result = inspect(args.run, plan, spec, verified_pairs)
        value = yaml.safe_dump(result, sort_keys=False)
        if args.output is None:
            print(value, end="")
        else:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(value)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Invalid frozen transfer evidence: {error}\n")


if __name__ == "__main__":
    main()
