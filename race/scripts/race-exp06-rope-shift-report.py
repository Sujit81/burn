#!/usr/bin/env python3
"""Summarize a sealed EXP06 common-RoPE-shift diagnostic."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/race/experiments/RACEEXP06-plane-geometry/ROPE_SHIFT_REGISTRATION.yaml"
ARMS = ("native", "raw_unshifted", "raw_shift_1024", "sketch_shift_1024", "sketch_shift_256")
BOUNDS = (
    "raw_dot_bound_ratio_256", "raw_dot_bound_ratio_1024", "raw_context_bound_ratio_256",
    "raw_context_bound_ratio_1024", "native_context_bound_ratio",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(content):
    return sha256(content).hexdigest()


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def score(rows):
    result = {"targets": len(rows), "arms": {}}
    for arm in ARMS:
        baseline = "raw_unshifted" if arm == "raw_shift_1024" else "native"
        effects = [row["arms"][arm]["nll"] - row["arms"][baseline]["nll"] for row in rows]
        result["arms"][arm] = {
            "baseline": baseline,
            "mean_nll": mean(row["arms"][arm]["nll"] for row in rows),
            "top1_accuracy": mean(row["arms"][arm]["greedy_id"] == row["target_id"] for row in rows),
            "mean_signed_nll_change": mean(effects),
            "mean_absolute_nll_change": mean(map(abs, effects)),
        }
    return result


def check_rows(event, binding, index, inferred, plan):
    width = binding["input"]["width"]
    checks = plan["checks"]
    settings = plan["execution"]
    require(event["capture_index"] == index and event["binding"] == binding, f"capture {index} binding")
    require(event["source_manifest_sha256"] == inferred["source_manifest_sha256"], f"capture {index} source")
    require(event["plane_manifest_sha256"] == event["source_manifest_sha256"], f"capture {index} plane source")
    require(event["actual_shape"] == inferred["actual_shape"] == [1, settings["heads"], width, settings["head_dimension"]], f"capture {index} shape")
    require(event["rotary_dimension"] == settings["rotary_dimension"] and event["rotary_base"] == settings["rotary_base"] and event["source_max_positions"] == settings["context_limit"], f"capture {index} verified rotary configuration")
    require(event["input_validity"] == event["target_validity"] == "all-valid" and event["verified_next_tokens"] == width, f"capture {index} verified span")
    require(event["layer"] == inferred["layer"] and event["saved_beta"] == inferred["saved_beta"], f"capture {index} layer and beta")
    require(event["prefix_planes_sha256"] == inferred["prefix_planes_sha256"], f"capture {index} planes")
    require(event["native_noop_logits_bitwise"] is True, f"capture {index} bitwise insertion")
    rows = event["rows"]
    require([row["query_row"] for row in rows] == binding["input"]["query_rows"], f"capture {index} queried rows")
    require(event["scored_queries"] == event["scores_per_arm"] == len(rows) and event["primary_queries"] == sum(row["query_row"] >= 64 for row in rows), f"capture {index} score counts")
    for row, source_row in zip(rows, inferred["rows"], strict=True):
        query = row["query_row"]
        label = f"capture {index}, query {query}"
        require(row["target_id"] == source_row["target_id"], f"{label} exact target")
        require(row["primary"] is (query >= 64) and row["primary"] is source_row["primary"], f"{label} sample role")
        require(set(row["arms"]) == set(ARMS), f"{label} complete arms")
        for arm in row["arms"].values():
            require(math.isfinite(arm["nll"]) and arm["nll"] >= 0, f"{label} finite target NLL")
            require(type(arm["greedy_id"]) is int and 0 <= arm["greedy_id"] < 4096, f"{label} greedy ID")
        require(row["arms"]["native"] == source_row["arms"]["native"], f"{label} bit-identical prior native score")
        if query > 0:
            prior_raw = source_row["arms"]["raw_softmax"]
            raw = row["arms"]["raw_unshifted"]
            require(abs(raw["nll"] - prior_raw["nll"]) <= checks["raw_downstream_nll_absolute_bound"] and raw["greedy_id"] == prior_raw["greedy_id"], f"{label} independent unshifted raw reference")
        raw_change = row["arms"]["raw_shift_1024"]["nll"] - row["arms"]["raw_unshifted"]["nll"]
        require(abs(raw_change) <= checks["raw_downstream_nll_absolute_bound"], f"{label} invariant raw NLL")
        require(row["raw_downstream_nll_abs"] == abs(raw_change), f"{label} reported raw drift")
        require(row["first_key_logits_bitwise"] is (True if query == 0 else None), f"{label} first-key logit control")
        if query == 0:
            require(all(arm == row["arms"]["native"] for arm in row["arms"].values()), f"{label} single-key score")
        require([head["head"] for head in row["heads"]] == [0, 1, 2, 3], f"{label} ordered heads")
        for head in row["heads"]:
            require(all(0 <= head[field] <= checks["fp64_raw_dot_and_context_scaled_bound_both_shifts"] for field in BOUNDS[:-1]), f"{label} raw geometry bounds")
            require(0 <= head["native_context_bound_ratio"] <= checks["native_to_reference_context_scaled_bound"], f"{label} native context bound")
            for offset in (256, 1024):
                delta = head[f"sketch_context_l2_{offset}"]
                require(math.isfinite(delta) and delta >= 0, f"{label} finite sketch change")
    return rows


def summarize(run, prior):
    plan_bytes = PLAN.read_bytes()
    plan = yaml.safe_load(plan_bytes)
    registration = plan["execution"]
    spec_bytes = PLAN.with_name(registration["spec"]).read_bytes()
    require(digest(spec_bytes) == registration["spec_file_sha256"], "registered spec seal")
    spec = json.loads(spec_bytes)
    require(spec["experiment_id"] == plan["experiment"] and spec["treatment"] == registration["treatment"], "registered treatment")
    require(spec["arms"] == list(ARMS), "registered arm order")
    serialized = json.dumps(spec["captures"], ensure_ascii=False, separators=(",", ":")).encode()
    require(digest(serialized) == plan["source"]["resolved_capture_sha256"], "registered capture seal")
    previous_spec = json.loads((PLAN.parent / plan["source"]["ordered_capture_bindings"]).read_bytes())
    require(spec["captures"] == previous_spec["captures"], "prior exact capture spec")
    run_receipt = json.loads((run / "runtime.json").read_bytes())
    raw = (run / "probe.jsonl").read_bytes()
    require(digest(raw) == run_receipt["stdout_sha256"], "probe bytes seal")
    require(run_receipt["spec_file_sha256"] == digest(spec_bytes) and run_receipt["run_id"] == spec["run_id"], "runtime spec identity")
    require(run_receipt["exit_code"] == 0 and run_receipt["cutoff"] is None, "runtime success")
    require(run_receipt["workers"] == registration["workers"] and run_receipt["limits"] == spec["budget"], "runtime resources")
    require(spec["budget"] == {
        "batch_size": registration["batch"], "rayon_workers": registration["workers"],
        "omp_workers": registration["workers"], "wall_seconds": registration["wall_seconds_max"],
        "max_rss_bytes": registration["rss_bytes_max"],
    }, "registered resource limits")
    require(digest((run / "stderr.log").read_bytes()) == run_receipt["stderr_sha256"], "stderr seal")
    require(registration["wall_seconds_max"] >= run_receipt["wall_seconds"] > 0, "wall limit")
    require(registration["rss_bytes_max"] > run_receipt["peak_rss_bytes"] > 0, "RSS limit")
    start, *captures, completion = (json.loads(line) for line in raw.splitlines())
    expected_resolution = digest(json.dumps(spec, ensure_ascii=False, separators=(",", ":")).encode())
    require(start["event"] == "probe_start" and completion["event"] == "probe_complete", "complete events")
    require(start["resolved_spec"] == spec, "resolved specification")
    protocol = start["rope_shift_protocol"]
    operator = plan["operator"]
    require(all(protocol[field] == operator[field] for field in ("layer", "primary_shift", "auxiliary_shift")), "executed shift scope")
    require(protocol["budget"] == spec["budget"] and protocol["executed_arms"] == list(ARMS), "executed arms and resource limits")
    require(start["logits_nll_measured"] is start["downstream_substitutions"] is True and protocol["primary_query_start"] == 64, "executed downstream scoring protocol")
    require(all(event["run_id"] == spec["run_id"] and event["resolved_spec_sha256"] == expected_resolution for event in (start, *captures, completion)), "event identity")
    prior_raw = prior.read_bytes()
    prior_summary = (PLAN.parent / plan["source"]["prior_result"]).read_bytes()
    require(digest(prior_summary) == plan["source"]["prior_result_sha256"], "published I51 compact result seal")
    verified_prior = yaml.safe_load(prior_summary)
    require(digest(prior_raw) == verified_prior["runtime"]["stdout_sha256"], "independently verified I51 baseline bytes")
    _, *prior_captures, prior_completion = (json.loads(line) for line in prior_raw.splitlines())
    require(completion["verified_models"] == prior_completion["verified_models"], "same verified models")
    require(len(captures) == len(prior_captures) == registration["captures"], "capture count")
    primary, controls = [], []
    seeds, stories = defaultdict(list), defaultdict(list)
    for i, (event, binding, previous) in enumerate(zip(captures, spec["captures"], prior_captures, strict=True)):
        require(event["event"] == "capture" and previous["binding"] == binding, f"capture {i} matches I51")
        for row in check_rows(event, binding, i, previous, plan):
            if row["primary"]:
                primary.append(row)
                seeds[Path(binding["source"]["model_dir"]).parents[3].name].append(row)
                stories[binding["input"]["document_id"]].append(row)
            else:
                controls.append(row)
    require(len(primary) == 51 and len(controls) == 21, "registered target counts")
    require(completion["scored_queries"] == completion["scores_per_arm"] == 72 and completion["primary_queries"] == 51, "complete target counts")
    require(completion["verified_inputs"] == completion["measured_captures"] == len(captures) and completion["measured_layer_head_queries"] == 288, "complete capture and head counts")
    require([len(values) for values in seeds.values()] == [17, 17, 17] and [len(values) for values in stories.values()] == [9, 21, 21], "registered groups")
    eos = [row for row in primary if row["target_id"] == 2]
    other = [row for row in primary if row["target_id"] != 2]
    pooled = score(primary)
    by_seed = {key: score(rows) for key, rows in seeds.items()}
    by_story = {key: score(rows) for key, rows in stories.items()}
    threshold = plan["gate"]
    arm = "sketch_shift_1024"
    metric = "mean_absolute_nll_change"
    pooled_pass = pooled["arms"][arm][metric] >= threshold["minimum_pooled_mean_absolute_nll_shift"]
    group_threshold = threshold["minimum_mean_absolute_nll_shift_per_seed_and_story_exclusive"]
    groups_pass = all(group["arms"][arm][metric] > group_threshold for group in (*by_seed.values(), *by_story.values()))
    heads = [head for row in primary for head in row["heads"]]
    all_rows = primary + controls
    return {
        "schema_version": 1,
        "requirement": plan["requirement"],
        "run_id": spec["run_id"],
        "registration_sha256": digest(plan_bytes),
        "resolved_spec_sha256": expected_resolution,
        "verified_i51_stdout_sha256": digest(prior_raw),
        "runtime": run_receipt,
        "completion": completion,
        "primary": pooled,
        "by_seed": by_seed,
        "by_story": by_story,
        "primary_eos": score(eos),
        "primary_other_targets": score(other),
        "controls": score(controls),
        "all_query_maximum_raw_nll_change": max(abs(row["arms"]["raw_shift_1024"]["nll"] - row["arms"]["raw_unshifted"]["nll"]) for row in all_rows),
        "all_head_maximum_bound_ratios": {
            bound: max(head[bound] for row in all_rows for head in row["heads"]) for bound in BOUNDS
        },
        "primary_mean_context_l2": {shift: mean(head[f"sketch_context_l2_{shift}"] for head in heads) for shift in (256, 1024)},
        "gate": {"pooled_pass": pooled_pass, "seeds_and_stories_pass": groups_pass, "geometry_follow_up_nominated": pooled_pass and groups_pass},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("verified_i51_probe", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = yaml.safe_dump(summarize(args.run, args.verified_i51_probe), sort_keys=False)
        if args.output is None:
            print(result, end="")
        else:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(result)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Invalid RoPE shift evidence: {error}\n")


if __name__ == "__main__":
    main()
