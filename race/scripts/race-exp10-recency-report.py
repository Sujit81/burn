#!/usr/bin/env python3
"""Validate and summarize the frozen last-layer recency probe receipts."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/race/experiments/RACEEXP10-recency-hybrid/LAST_LAYER_ATTRIBUTION.yaml"
ARMS = ("native", "recombined", "raw_softmax", "recent_mass_only", "recent_content_only")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(content):
    return sha256(content).hexdigest()


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def finite(value, low, high):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def score_summary(rows):
    return {
        "targets": len(rows),
        "arms": {
            arm: {
                "mean_nll": mean(row["arms"][arm]["nll"] for row in rows),
                "top1_accuracy": mean(row["arms"][arm]["greedy_id"] == row["target_id"] for row in rows),
                "paired_nll_gain": mean(row["arms"]["native"]["nll"] - row["arms"][arm]["nll"] for row in rows),
            }
            for arm in ARMS
        },
    }


def bound_targets(captures):
    inputs = [capture["input"] for capture in captures]
    manifest_path = ROOT / inputs[0]["manifest"]
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = digest(manifest_bytes)
    manifest = json.loads(manifest_bytes)
    validation = next(part for part in manifest["splits"] if part["name"] == "validation")
    artifact = validation["artifact"]
    shard = (manifest_path.parent / artifact["file"]).read_bytes()
    require(len(shard) == artifact["bytes"] and digest(shard) == artifact["sha256"], "validation shard digest")
    tokenizer_sha = digest((manifest_path.parent / manifest["tokenizer"]["artifact"]["file"]).read_bytes())
    windows = {(entry["document_id"], entry["start"]) for entry in inputs}
    selected = {}
    for line in shard.splitlines():
        row = json.loads(line)
        key = (row["document_id"], row["start"])
        if key in windows:
            require(key not in selected, "duplicate registered validation window")
            selected[key] = row["tokens"]
    result = []
    for entry in inputs:
        require(ROOT / entry["manifest"] == manifest_path and entry["manifest_sha256"] == manifest_sha, "corpus manifest identity")
        require(entry["split"] == entry["role"] == "validation" and entry["tokenizer_sha256"] == tokenizer_sha, "validation role and tokenizer identity")
        tokens = selected[(entry["document_id"], entry["start"])][:entry["width"] + 1]
        require(len(tokens) == entry["width"] + 1, "registered span length")
        require(digest(b"".join(token.to_bytes(4, "little") for token in tokens)) == entry["token_ids_sha256"], "registered token span digest")
        result.append([tokens[query + 1] for query in entry["query_rows"]])
    return result


def inspect_capture(capture, binding, index, registration, model, targets):
    settings = registration["execution"]
    admission = registration["admission"]
    width = binding["input"]["width"]
    recent_window = registration["operator"]["recent_window_including_query"]
    label = f"capture {index}"
    require(capture["capture_index"] == index and capture["binding"] == binding, f"{label} binding")
    require(capture["actual_shape"] == [1, settings["heads"], width, settings["head_dimension"]], f"{label} shape")
    require(capture["layer"] == model["layers"] - 1, f"{label} last layer")
    require(capture["source_manifest_sha256"] == binding["source"]["manifest_sha256"], f"{label} source")
    require(capture["plane_manifest_sha256"] == capture["source_manifest_sha256"], f"{label} plane source")
    require(capture["input_validity"] == capture["target_validity"] == "all-valid" and capture["verified_next_tokens"] == width, f"{label} full-valid span")
    require(capture["native_noop_logits_bitwise"] is True, f"{label} ordinary replay")
    require(finite(capture["max_context_bound_ratio"], 0, 1), f"{label} context replay")
    require(finite(capture["max_recombined_logit_bound_ratio"], 0, 1), f"{label} logit replay")
    nll_replay = admission["recombination_nll_absolute_bound"]
    require(finite(capture["max_recombined_nll_abs"], 0, nll_replay), f"{label} NLL replay")
    rows = capture["rows"]
    require([row["query_row"] for row in rows] == binding["input"]["query_rows"], f"{label} ordered queries")
    require([row["target_id"] for row in rows] == targets, f"{label} actual next tokens")
    require(capture["scored_queries"] == capture["scores_per_arm"] == len(rows), f"{label} score count")
    require(capture["primary_queries"] == sum(query >= recent_window for query in binding["input"]["query_rows"]), f"{label} primary count")
    for row in rows:
        key = f"{label}, query {row['query_row']}"
        visible = row["query_row"] + 1
        require(row["recent_keys"] == min(visible, recent_window), f"{key} recent key count")
        require(row["old_keys"] == max(0, visible - recent_window), f"{key} older key count")
        require(row["primary"] is (visible > recent_window), f"{key} primary role")
        require(row["empty_older_equivalence"] is (None if row["primary"] else True), f"{key} empty-older replay status")
        require(type(row["target_id"]) is int and 0 <= row["target_id"] < model["vocab_size"], f"{key} target ID")
        require(set(row["arms"]) == set(ARMS), f"{key} arm coverage")
        for arm in row["arms"].values():
            require(finite(arm["nll"], 0, math.inf), f"{key} finite NLL")
            require(type(arm["greedy_id"]) is int and 0 <= arm["greedy_id"] < model["vocab_size"], f"{key} greedy ID")
        nll = {arm: row["arms"][arm]["nll"] for arm in ARMS}
        require(abs(nll["recombined"] - nll["native"]) <= nll_replay, f"{key} paired replay")
        require(finite(row["recombined_logit_bound_ratio"], 0, capture["max_recombined_logit_bound_ratio"]), f"{key} logit replay")
        require([head["head"] for head in row["heads"]] == list(range(settings["heads"])), f"{key} head coverage")
        for head in row["heads"]:
            for source in ("native", "exact"):
                recent = head[f"{source}_recent_mass"]
                older = head[f"{source}_older_mass"]
                require(finite(recent, 0, 1) and finite(older, 0, 1), f"{key} probability bounds")
                if row["primary"]:
                    # Rounded recent probability can be 1 with independently positive older mass.
                    require(recent > 0 and older > 0 and abs(recent + older - 1) <= 1e-12, f"{key} nonempty branch masses")
                else:
                    require(recent == 1 and older == 0, f"{key} all-local mass")
            for arm in ARMS:
                data = head[f"{arm}_context_error"]
                require(all(finite(data[field], 0, math.inf) for field in ("l2_to_raw", "max_abs_to_native")), f"{key} context metrics")
        if not row["primary"]:
            for arm, control in (("recent_mass_only", "recombined"), ("recent_content_only", "raw_softmax")):
                require(row["arms"][arm] == row["arms"][control], f"{key} all-local score replay")
                require(all(head[f"{arm}_context_error"] == head[f"{control}_context_error"] for head in row["heads"]), f"{key} all-local context replay")
    return rows


def read_run(run, spec_path, spec_sha, window):
    spec_bytes = spec_path.read_bytes()
    require(digest(spec_bytes) == spec_sha, "preregistered specification digest")
    spec = json.loads(spec_bytes)
    runtime = json.loads((run / "runtime.json").read_bytes())
    output = (run / "probe.jsonl").read_bytes()
    require(runtime["stdout_sha256"] == digest(output), "raw output digest")
    require(runtime["stderr_sha256"] == digest((run / "stderr.log").read_bytes()), "stderr digest")
    require(runtime["spec_file_sha256"] == digest(spec_bytes), "executable specification digest")
    require(runtime["run_id"] == spec["run_id"] and runtime["limits"] == spec["budget"], "runtime specification identity")
    require(runtime["workers"] == 3 and runtime["exit_code"] == 0 and runtime["cutoff"] is None, "runtime completion")
    require(finite(runtime["wall_seconds"], 0, spec["budget"]["wall_seconds"]), "wall limit")
    require(finite(runtime["peak_rss_bytes"], 1, spec["budget"]["max_rss_bytes"] - 1), "RSS limit")
    start, *events, end = (json.loads(line) for line in output.splitlines())
    require(start["event"] == "probe_start" and end["event"] == "probe_complete", "complete probe events")
    require(start["resolved_spec"] == spec, "resolved run specification")
    protocol = start["recency_protocol"]
    require(protocol["executed_arms"] == list(ARMS) and protocol["recent_window"] == window, "executed arms and window")
    require(protocol["last_layer_only"] is start["downstream_substitutions"] is start["logits_nll_measured"] is True, "downstream scoring protocol")
    require(protocol["budget"] == spec["budget"], "executed resource limits")
    resolved = start["resolved_spec_sha256"]
    require(resolved == digest(json.dumps(spec, separators=(",", ":"), ensure_ascii=False).encode()), "resolved specification digest")
    require(all(event["run_id"] == spec["run_id"] and event["resolved_spec_sha256"] == resolved for event in (start, *events, end)), "event run identity")
    require(all(event["event"] == "capture" for event in events), "unexpected events")
    return runtime, spec, resolved, events, end


def summarize(run, plan):
    registration = yaml.safe_load(plan.read_text())
    settings = registration["execution"]
    runtime, spec, resolved, captures, completion = read_run(
        run, plan.with_name(settings["spec"]), settings["spec_file_sha256"], registration["operator"]["recent_window_including_query"],
    )
    baseline_path = plan.parent / registration["prior_sources"]["ordered_capture_bindings"]
    baseline = json.loads(baseline_path.read_bytes())
    require(spec["captures"] == baseline["captures"], "exact inherited validation bindings")
    capture_bytes = json.dumps(spec["captures"], separators=(",", ":"), ensure_ascii=False).encode()
    require(digest(capture_bytes) == registration["prior_sources"]["resolved_capture_sha256"], "preregistered capture digest")
    require(spec["experiment_id"] == registration["experiment"] and spec["treatment"] == settings["treatment"], "registered treatment")
    require(spec["arms"] == list(ARMS), "registered arm order")
    require(spec["budget"] == {
        "batch_size": settings["batch"],
        "rayon_workers": settings["rayon_workers"],
        "omp_workers": settings["omp_workers"],
        "wall_seconds": settings["wall_seconds_max"],
        "max_rss_bytes": settings["rss_bytes_max"],
    }, "registered resource limits")
    admission = registration["admission"]
    require(len(captures) == len(spec["captures"]) == settings["captures"], "capture count")
    seeds = defaultdict(list)
    stories = defaultdict(list)
    eos = []
    non_eos = []
    controls = []
    primary = []
    expected_targets = bound_targets(spec["captures"])
    verified_models = {}
    for index, (capture, binding, targets) in enumerate(zip(captures, spec["captures"], expected_targets, strict=True)):
        directory = Path(binding["source"]["model_dir"])
        manifest_bytes = (ROOT / directory / "manifest.json").read_bytes()
        require(digest(manifest_bytes) == binding["source"]["manifest_sha256"], f"capture {index} local model manifest")
        manifest = json.loads(manifest_bytes)
        require(manifest["tokenizer"]["special_ids"]["eos"] == admission["eos_id"], "EOS ID")
        verified_models.setdefault(directory, {
            "source": binding["source"],
            "config_sha256": manifest["config"]["sha256"],
            "model_record_sha256": manifest["model_record"]["sha256"],
            "tokenizer_sha256": manifest["tokenizer"]["artifact"]["sha256"],
            "max_positions": manifest["model"]["max_positions"],
        })
        rows = inspect_capture(capture, binding, index, registration, manifest["model"], targets)
        seed = directory.parents[3].name
        document = binding["input"]["document_id"]
        for row in rows:
            if row["primary"]:
                primary.append(row)
                seeds[seed].append(row)
                stories[document].append(row)
                (eos if row["target_id"] == admission["eos_id"] else non_eos).append(row)
            else:
                controls.append(row)
    require(len(primary) == admission["primary_queries"] and len(controls) == admission["all_local_control_queries"], "primary and control target counts")
    require(len(eos) == admission["primary_eos_queries"], "EOS target count")
    require(len(seeds) == settings["model_count"] and all(len(group) == admission["primary_per_seed"] for group in seeds.values()), "seed counts")
    require([len(group) for group in stories.values()] == admission["primary_per_story_across_seeds"], "story counts")
    total = len(primary) + len(controls)
    require(completion["verified_models"] == list(verified_models.values()), "completed verified model identities")
    require(completion["verified_inputs"] == completion["measured_captures"] == len(captures), "completed capture count")
    require(completion["scored_queries"] == completion["scores_per_arm"] == total and completion["primary_queries"] == len(primary), "completed score counts")
    require(completion["measured_layer_head_queries"] == settings["heads"] * total and completion["source_calibrations"] == 0, "completed head counts and calibration scope")
    full = score_summary(primary)
    by_seed = {key: score_summary(rows) for key, rows in seeds.items()}
    by_story = {key: score_summary(rows) for key, rows in stories.items()}
    heads = [head for row in primary for head in row["heads"]]
    gate = registration["gate"]
    raw_gain = full["arms"]["raw_softmax"]["paired_nll_gain"]
    raw_pass = raw_gain > gate["raw_softmax_minimum_pooled_gain_exclusive"]
    outcomes = {}
    for arm in ("recent_mass_only", "recent_content_only"):
        pooled = full["arms"][arm]["paired_nll_gain"] >= gate["intervention_minimum_pooled_gain_inclusive"]
        seeds_pass = all(group["arms"][arm]["paired_nll_gain"] > gate["intervention_minimum_each_seed_gain_exclusive"] for group in by_seed.values())
        stories_pass = all(group["arms"][arm]["paired_nll_gain"] > gate["intervention_minimum_each_story_gain_exclusive"] for group in by_story.values())
        outcomes[arm] = {"pooled_pass": pooled, "seeds_pass": seeds_pass, "stories_pass": stories_pass, "pass": pooled and seeds_pass and stories_pass and raw_pass}
    ranked = sorted((arm for arm, outcome in outcomes.items() if outcome["pass"]), key=lambda arm: full["arms"][arm]["paired_nll_gain"], reverse=True)
    ambiguous = len(ranked) == 2 and abs(full["arms"][ranked[0]]["paired_nll_gain"] - full["arms"][ranked[1]]["paired_nll_gain"]) <= admission["recombination_nll_absolute_bound"]
    nominated = ranked[0] if ranked and not ambiguous else None
    return {
        "schema_version": 1,
        "requirement": registration["requirement"],
        "run_id": spec["run_id"],
        "registration_sha256": digest(plan.read_bytes()),
        "resolved_spec_sha256": resolved,
        "runtime": runtime,
        "completion": completion,
        "validation": {
            "same_target_scores": total * len(ARMS),
            "all_native_noop_logits_bitwise": True,
            **{field: max(capture[field] for capture in captures) for field in ("max_context_bound_ratio", "max_recombined_logit_bound_ratio", "max_recombined_nll_abs")},
        },
        "primary": full,
        "by_seed": by_seed,
        "by_story": by_story,
        "primary_eos": score_summary(eos),
        "primary_other_targets": score_summary(non_eos),
        "all_local_controls": score_summary(controls),
        "primary_head_context": {
            "head_queries": len(heads),
            "mean_native_recent_mass": mean(head["native_recent_mass"] for head in heads),
            "mean_exact_recent_mass": mean(head["exact_recent_mass"] for head in heads),
            "exact_recent_rounded_to_one_head_queries": sum(head["exact_recent_mass"] == 1.0 for head in heads),
            "mean_signed_mass_delta": mean(head["exact_recent_mass"] - head["native_recent_mass"] for head in heads),
            "mean_absolute_mass_delta": mean(abs(head["exact_recent_mass"] - head["native_recent_mass"]) for head in heads),
            "mean_l2_to_raw": {arm: mean(head[f"{arm}_context_error"]["l2_to_raw"] for head in heads) for arm in ARMS},
        },
        "gate": {"full_raw_softmax_pass": raw_pass, "interventions": outcomes, "nominated_intervention": nominated, "ambiguous": ambiguous},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="completed supervised run directory")
    parser.add_argument("--output", type=Path, help="new YAML summary path, defaults to stdout")
    args = parser.parse_args()
    try:
        report = yaml.safe_dump(summarize(args.run, PLAN), sort_keys=False)
        if args.output is None:
            print(report, end="")
        else:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(report)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Invalid recency evidence: {error}\n")


if __name__ == "__main__":
    main()
