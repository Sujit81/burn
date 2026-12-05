#!/usr/bin/env python3
"""Reproduce the sealed EXP06 cohort and summarize table-phase geometry scores."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess

import yaml


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/race/experiments/RACEEXP06-plane-geometry/TABLE_PHASE_REGISTRATION.yaml"
CONTEXT_METRICS = ("candidate_zero_context_l2", "native_shift_context_l2", "candidate_shift_context_l2")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(content):
    return sha256(content).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def git(*argv):
    return subprocess.check_output(["git", *argv], cwd=ROOT)


def sealed(path, expected):
    content = path.read_bytes()
    require(digest(content) == expected, f"digest mismatch: {path.name}")
    return content


def select_cohort(plan):
    source = plan["source"]
    design = plan["cohort"]
    revision = source["excluded_spec_revision"]
    excluded = set()
    for name in git("ls-tree", "-r", "--name-only", revision, "docs/race/experiments").decode().splitlines():
        if name.endswith("spec.json"):
            earlier = json.loads(git("show", f"{revision}:{name}"))
            excluded.update(c["input"]["document_id"] for c in earlier.get("captures", []) if c["input"]["split"] == "validation")
    for case, sha in source["excluded_cohort_validation_sha256"].items():
        rows = sealed(ROOT / source["excluded_cohort_root"] / case / "validation.jsonl", sha)
        excluded.update(json.loads(line)["document_id"] for line in rows.splitlines())
    excluded_ids = ("\n".join(sorted(excluded)) + "\n").encode("ascii")
    require(len(excluded) == design["exclusion_count"] and digest(excluded_ids) == design["exclusion_ids_sha256"], "preregistered exclusion set")
    manifest = ROOT / source["corpus_manifest"]
    sealed(manifest, source["corpus_manifest_sha256"])
    sealed(manifest.with_name("tokenizer.json"), source["tokenizer_sha256"])
    shard = sealed(manifest.with_name("validation.jsonl"), source["validation_shard_sha256"])
    candidates = [[] for _ in design["width_bands"]]
    for line in shard.splitlines():
        row = json.loads(line)
        name = row["document_id"]
        width = len(row["tokens"]) - 1
        if row["start"] != design["start"] or name in excluded:
            continue
        for band, (lower, upper) in enumerate(design["width_bands"]):
            if lower <= width <= upper:
                rank = digest((design["salt"] + name).encode("ascii"))
                candidates[band].append((rank, name, row))
    count = [len(band) for band in candidates]
    require(count == design["eligible_counts"], "preregistered eligible populations")
    selections = []
    for eligible, expected in zip(candidates, design["spans"], strict=True):
        _, name, row = min(eligible, key=lambda item: item[:2])
        tokens = row["tokens"]
        width = len(tokens) - 1
        queries = [0] + [64 + (2 * index + 1) * (width - 65) // 16 for index in range(8)]
        token_sha = digest(b"".join(token.to_bytes(4, "little") for token in tokens))
        require(expected == {"id": name, "width": width, "query_rows": queries, "token_ids_sha256": token_sha}, "exact registered story, token span and queries")
        targets = [tokens[query + 1] for query in queries]
        require(all(target != 2 for target in targets[1:]), "primary set excludes EOS by construction of the registered spans")
        binding = {
            "manifest": source["corpus_manifest"], "manifest_sha256": source["corpus_manifest_sha256"],
            "tokenizer_sha256": source["tokenizer_sha256"], "split": "validation", "role": "validation",
            "document_id": name, "start": design["start"], "position_start": design["position_start"],
            "width": width, "token_ids_sha256": token_sha, "query_rows": queries,
        }
        selections.append((binding, targets))
    return selections


def preflight(plan):
    settings = plan["execution"]
    source = plan["source"]
    spec = json.loads(sealed(PLAN.with_name(settings["spec"]), settings["spec_file_sha256"]))
    require(spec["experiment_id"] == plan["experiment"] and spec["treatment"] == settings["treatment"], "registered treatment")
    require(spec["arms"] == plan["operator"]["arms"], "registered arms")
    require(spec["budget"] == {
        "batch_size": settings["batch"], "rayon_workers": settings["workers"], "omp_workers": settings["workers"],
        "wall_seconds": settings["wall_seconds_max"], "max_rss_bytes": settings["rss_bytes_max"],
    }, "registered resource limits")
    selected = select_cohort(plan)
    archived = yaml.safe_load(sealed(PLAN.parent / source["prior_result"], source["prior_result_sha256"]))
    models = archived["completion"]["verified_models"]
    prior_raw = sealed(ROOT / source["prior_probe"], archived["runtime"]["stdout_sha256"])
    archived_banks = {}
    for line in prior_raw.splitlines():
        event = json.loads(line)
        if event["event"] == "capture":
            key = event["source_manifest_sha256"]
            bank = {field: event[field] for field in ("prefix_planes_sha256", "saved_beta")}
            require(archived_banks.setdefault(key, bank) == bank, "sealed I52 native-bank identity")
    require(set(archived_banks) == {model["source"]["manifest_sha256"] for model in models}, "complete sealed I52 native banks")
    bindings = [{"source": model["source"], "plane_source": None, "input": entry} for model in models for entry, _ in selected]
    require(len(models) == settings["models"] and spec["captures"] == bindings, "exact archived models and selected validation captures")
    require(digest(canonical(spec["captures"])) == settings["resolved_capture_sha256"], "preregistered capture identity")
    return spec, models, {binding["document_id"]: targets for binding, targets in selected}, archived_banks


def aggregate(rows, arms):
    native_shift = [row["arms"]["native_shift_1024"]["nll"] - row["arms"]["native"]["nll"] for row in rows]
    candidate_shift = [row["arms"]["candidate_shift_1024"]["nll"] - row["arms"]["candidate_zero"]["nll"] for row in rows]
    native_abs = mean(map(abs, native_shift))
    candidate_abs = mean(map(abs, candidate_shift))
    return {
        "targets": len(rows),
        "arms": {arm: {
            "mean_nll": mean(row["arms"][arm]["nll"] for row in rows),
            "top1_accuracy": mean(row["arms"][arm]["greedy_id"] == row["target_id"] for row in rows),
        } for arm in arms},
        "zero_nll_gain": mean(row["arms"]["native"]["nll"] - row["arms"]["candidate_zero"]["nll"] for row in rows),
        "shifted_nll_gain": mean(row["arms"]["native_shift_1024"]["nll"] - row["arms"]["candidate_shift_1024"]["nll"] for row in rows),
        "native_signed_shift": mean(native_shift), "candidate_signed_shift": mean(candidate_shift),
        "native_absolute_shift": native_abs, "candidate_absolute_shift": candidate_abs,
        "absolute_shift_relative_reduction": 1 - candidate_abs / native_abs if native_abs > 0 else None,
    }


def inspect_capture(event, binding, targets, index, plan):
    require(event["event"] == "capture" and event["capture_index"] == index and event["binding"] == binding, f"capture {index} identity")
    require(event["source_manifest_sha256"] == binding["source"]["manifest_sha256"], f"capture {index} model")
    require(event["plane_manifest_sha256"] == event["source_manifest_sha256"], f"capture {index} saved plane source")
    require(event["actual_shape"] == [1, 4, binding["input"]["width"], 16] and event["layer"] == 1, f"capture {index} last-layer shape")
    require(event["rotary_dimension"] == 16 and event["rotary_base"] == 10000 and event["source_max_positions"] == 4096, f"capture {index} rotary source")
    require(event["input_validity"] == event["target_validity"] == "all-valid" and event["verified_next_tokens"] == binding["input"]["width"], f"capture {index} verified span")
    require(event["native_noop_logits_bitwise"] is True, f"capture {index} saved-context reinsert")
    rows = event["rows"]
    require([row["query_row"] for row in rows] == binding["input"]["query_rows"], f"capture {index} registered rows")
    require([row["target_id"] for row in rows] == targets, f"capture {index} actual next tokens")
    require(event["scored_queries"] == event["scores_per_arm"] == 9 and event["primary_queries"] == 8, f"capture {index} score counts")
    checks = plan["checks"]
    require(0 <= event["plane_norm_scaled_error"] <= checks["co_rotation_context_scaled_bound"], f"capture {index} plane norm preservation")
    bounds = {"raw_dot_scaled_error": checks["raw_dot_and_context_scaled_bound"],
              "raw_context_scaled_error": checks["raw_dot_and_context_scaled_bound"],
              "co_rotation_context_scaled_error": checks["co_rotation_context_scaled_bound"],
              "co_rotation_affinity_scaled_error": checks["co_rotation_context_scaled_bound"],
              "native_context_scaled_error": checks["source_context_scaled_bound"]}
    for row in rows:
        label = f"capture {index}, query {row['query_row']}"
        require(row["primary"] is (row["query_row"] >= 64), f"{label} primary membership")
        require(set(row["arms"]) == set(plan["operator"]["arms"]), f"{label} arm scores")
        for arm in row["arms"].values():
            require(math.isfinite(arm["nll"]) and arm["nll"] >= 0 and type(arm["greedy_id"]) is int and 0 <= arm["greedy_id"] < 4096, f"{label} legal score")
        if not row["primary"]:
            require(row["first_key_logits_bitwise"] is True and all(arm == row["arms"]["native"] for arm in row["arms"].values()), f"{label} first-key identity")
        else:
            require(row["first_key_logits_bitwise"] is None, f"{label} first-key identity scope")
        require([head["head"] for head in row["heads"]] == [0, 1, 2, 3], f"{label} head IDs")
        for head in row["heads"]:
            require(all(0 <= head[field] <= bound for field, bound in bounds.items()), f"{label} numerical controls")
            require(all(math.isfinite(head[field]) and head[field] >= 0 for field in CONTEXT_METRICS), f"{label} context comparisons")
    return rows


def summarize(run, plan, spec, models, targets, archived_banks):
    settings = plan["execution"]
    operator = plan["operator"]
    runtime = json.loads((run / "runtime.json").read_bytes())
    raw = sealed(run / "probe.jsonl", runtime["stdout_sha256"])
    sealed(run / "stderr.log", runtime["stderr_sha256"])
    require(runtime["run_id"] == spec["run_id"] and runtime["spec_file_sha256"] == settings["spec_file_sha256"], "runtime spec identity")
    require(runtime["exit_code"] == 0 and runtime["cutoff"] is None and runtime["workers"] == settings["workers"], "runtime completion")
    require(runtime["limits"] == spec["budget"] and 0 < runtime["wall_seconds"] <= settings["wall_seconds_max"] and 0 < runtime["peak_rss_bytes"] < settings["rss_bytes_max"], "runtime limits")
    binary, *arguments = runtime["argv"]
    require(arguments == ["--spec", str(PLAN.with_name(settings["spec"])), "probe"], "requested command and spec")
    sealed(Path(binary), runtime["binary_sha256"])
    require(math.isclose(runtime["cpu_seconds"], runtime["cpu_user_seconds"] + runtime["cpu_system_seconds"], abs_tol=1e-12, rel_tol=0), "per-child CPU accounting")
    require(runtime["peak_rss_bytes"] == max(runtime["wait4_peak_rss_bytes"], runtime["sampled_vm_hwm_peak_bytes"]), "per-child RSS accounting")
    start, *captures, done = (json.loads(line) for line in raw.splitlines())
    resolved = digest(canonical(spec))
    require(start["event"] == "probe_start" and done["event"] == "probe_complete" and start["resolved_spec"] == spec, "complete bound probe")
    require(all(event["run_id"] == spec["run_id"] and event["resolved_spec_sha256"] == resolved for event in (start, *captures, done)), "resolved event identity")
    protocol = start["table_phase_protocol"]
    require(protocol["table_phases"] == operator["table_phases"] and protocol["robustness_shift"] == operator["robustness_shift"] and protocol["slot_count"] == operator["slot_count"], "executed table phases and slot capacity")
    require(protocol["layer"] == "last" and protocol["tables"] == operator["tables"] and protocol["planes_per_table"] == operator["planes_per_table"], "executed layer and table shape")
    require(protocol["executed_arms"] == operator["arms"] and protocol["budget"] == spec["budget"], "executed arms and resource limits")
    require(start["logits_nll_measured"] is start["downstream_substitutions"] is True, "executed downstream scoring")
    require(done["verified_models"] == models and done["measured_captures"] == done["verified_inputs"] == len(captures) == settings["captures"], "full source and input verification")
    require(done["scored_queries"] == done["scores_per_arm"] == settings["primary_targets"] + settings["controls"] and done["primary_queries"] == settings["primary_targets"] and done["measured_layer_head_queries"] == 432, "reported completed score counts")
    primary, controls = [], []
    seeds, stories = defaultdict(list), defaultdict(list)
    banks = {}
    for index, (event, binding) in enumerate(zip(captures, spec["captures"], strict=True)):
        seed = Path(binding["source"]["model_dir"]).parents[3].name
        name = binding["input"]["document_id"]
        bank = {key: event[key] for key in ("prefix_planes_sha256", "candidate_planes_sha256", "saved_beta")}
        prior_bank = archived_banks[binding["source"]["manifest_sha256"]]
        require(all(bank[key] == value for key, value in prior_bank.items()), f"capture {index} archived bank and beta")
        require(re.fullmatch(r"[0-9a-f]{64}", bank["candidate_planes_sha256"]) and bank["candidate_planes_sha256"] != bank["prefix_planes_sha256"], f"capture {index} candidate bank digest")
        require(banks.setdefault(seed, bank) == bank, f"capture {index} model-constant bank")
        for row in inspect_capture(event, binding, targets[name], index, plan):
            if row["primary"]:
                seeds[seed].append(row)
                stories[name].append(row)
                primary.append(row)
            else:
                controls.append(row)
    require([len(rows) for rows in seeds.values()] == [32, 32, 32] and [len(rows) for rows in stories.values()] == [24, 24, 24, 24] and len(controls) == 12, "registered group counts")
    pooled = aggregate(primary, operator["arms"])
    per_seed = {seed: aggregate(rows, operator["arms"]) for seed, rows in seeds.items()}
    per_story = {story: aggregate(rows, operator["arms"]) for story, rows in stories.items()}
    thresholds = plan["gate"]
    reduction = pooled["absolute_shift_relative_reduction"]
    gates = {
        "zero_quality": pooled["zero_nll_gain"] >= thresholds["zero_minimum_pooled_nll_gain"],
        "zero_group_consistency": all(group["zero_nll_gain"] > thresholds["zero_minimum_each_seed_and_story_nll_gain_exclusive"] for group in (*per_seed.values(), *per_story.values())),
        "shift_sensitivity": reduction is not None and reduction >= thresholds["minimum_relative_reduction_mean_absolute_shift"],
        "shifted_quality": pooled["shifted_nll_gain"] >= -thresholds["maximum_pooled_shifted_candidate_nll_increase"],
    }
    all_heads = [head for row in primary + controls for head in row["heads"]]
    return {
        "schema_version": 1, "requirement": plan["requirement"], "run_id": spec["run_id"],
        "registration_sha256": digest(PLAN.read_bytes()), "resolved_spec_sha256": resolved,
        "runtime": runtime, "completion": done, "primary": pooled, "by_seed": per_seed, "by_story": per_story,
        "model_banks": banks,
        "first_key_controls": aggregate(controls, operator["arms"]),
        "maximum_scaled_errors": {field: max(head[field] for head in all_heads) for field in ("raw_dot_scaled_error", "raw_context_scaled_error", "co_rotation_context_scaled_error", "co_rotation_affinity_scaled_error", "native_context_scaled_error")},
        "primary_mean_context_l2": {field: mean(head[field] for row in primary for head in row["heads"]) for field in CONTEXT_METRICS},
        "gate": {**gates, "broader_frozen_test_nominated": all(gates.values())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", help="supervised run directory, omit to verify the cohort")
    parser.add_argument("--output", type=Path, help="new compact YAML path, defaults to stdout")
    args = parser.parse_args()
    try:
        plan = yaml.safe_load(PLAN.read_bytes())
        spec, models, targets, archived_banks = preflight(plan)
        if args.run is None:
            result = {"captures": len(spec["captures"]), "stories": len(targets), "models": len(models), "resolved_spec_sha256": digest(canonical(spec))}
        else:
            result = summarize(args.run, plan, spec, models, targets, archived_banks)
        report = yaml.safe_dump(result, sort_keys=False)
        if args.output is None:
            print(report, end="")
        else:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(report)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Invalid table-phase evidence: {error}\n")


if __name__ == "__main__":
    main()
