#!/usr/bin/env python3
"""Render validated RACE performance evidence as standalone HTML."""

import argparse
from datetime import datetime
from hashlib import sha256
from html import escape
from io import StringIO
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from statistics import median
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/race"
REPORT = DOCS / "performance_report.html"
SOURCES = {
    "g03": "RACEG03/FLEX_TRAINING",
    "train": "RACEI02/FLEX_TRAINING",
    "scan": "RACEI05/FLEX_SCAN",
    "cache": "RACEI02/FLEX_CACHE",
    "serve": "RACEF05/FLEX_SERVING",
    "quality": "RACEI01/FLEX_QUALITY",
    "g04": "RACEG04/CUBECL_CPU",
    "j05": "RACEJ05/MATCHED_CACHE_SOURCE",
    "j09": "RACEJ09/FLEX_CUDA_HOST",
    "h04": "RACEH04/HARDWARE",
    "tinystories": "RACEI11/TINYSTORIES_CPU_PREFLIGHT",
}
ROUTES = {
    "exact": "Burn Exact",
    "composed-race": "Composed RACE",
    "native-race": "Native RACE",
}
VARIANTS = {
    "exact": "Burn Exact",
    "paper-p2-l2-fixed": "Paper P2/L2 fixed",
    "paper-p3-l3-fixed": "Paper P3/L3 fixed",
    "paper-p3-l3-learned": "Paper P3/L3 learned",
}
MIXES = {
    "short_solo": "Short solo",
    "heterogeneous_four_way": "Mixed four-way",
    "near_context_four_way": "Near-limit four-way",
}
PHASES = {
    "forward": "Forward",
    "backward": "Backward",
    "optimizer": "AdamW",
    "full_step": "Full step",
}
EVENTS = {"first_token": "First token", "inter_token": "Inter-token", "finish": "Completion"}
CACHE_PHASES = {"prefill": "Prefill", "decode_one": "Width-one decode"}
COLORS = ("#23578f", "#a35018", "#207266", "#7c4b9d")
LINE_STYLES = ("-", "--", "-.", ":")
MARKERS = ("o", "s", "^", "D")
MIB = 2**20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected, context):
    require(actual == expected, f"{context}: {actual!r} != {expected!r}")


def close(actual, expected, context, abs_tol=1e-10):
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=abs_tol),
            f"{context}: {actual!r} != {expected!r}")


def positive(value, context):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0,
            f"{context}: expected a positive finite value, got {value!r}")
    return value


def validate_metadata(value, context):
    """Check all archived SHA-256 fields and finite float values recursively."""
    if isinstance(value, dict):
        for key, child in value.items():
            part = f"{context}.{key}"
            if str(key).endswith("_sha256") or key == "digests":
                digests = child.values() if isinstance(child, dict) else [child]
                for digest in digests:
                    require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest),
                            f"{part}: invalid SHA-256 {digest!r}")
            validate_metadata(child, part)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            validate_metadata(child, f"{context}[{index}]")
    elif isinstance(value, float):
        require(math.isfinite(value), f"{context}: nonfinite value")


def load_archives():
    import yaml

    archives = {}
    for study, path in SOURCES.items():
        file = DOCS / f"evidence/{path}.yaml"
        evidence = yaml.safe_load(file.read_text(encoding="utf-8"))
        equal(evidence["schema_version"], 1, str(file))
        validate_metadata(evidence, study)
        archives[study] = evidence
    archives["tinystories_plan"] = yaml.safe_load((DOCS / "tinystories_comparison.yaml").read_text(encoding="utf-8"))
    return archives


def percentiles(raw_ns, ns_per_unit, context, archived=None):
    ordered = sorted(positive(sample, context) for sample in raw_ns)
    count = positive(len(ordered), f"{context} samples")
    result = {"samples": count}
    for label, percent in (("p50", 50), ("p95", 95)):
        rank = (percent * count + 99) // 100
        result[label] = ordered[rank - 1] / ns_per_unit
    if archived is not None:
        equal(count, archived["samples"], f"{context} count")
        for label in ("p50", "p95"):
            close(result[label], archived[label], f"{context} {label}")
    return result


def rates(units, ns, context):
    return units * 1e9 / positive(ns, context)


def observed_rss(warm, final, archived, context):
    result = max(positive(warm, context), positive(final, context))
    equal(result, archived, context)
    return result


def source_matches(first, second, keys, context):
    for key in keys:
        equal(first[key], second[key], f"{context} {key}")


def token_digest(tokens):
    return sha256(b"".join(token.to_bytes(4, "little") for token in tokens)).hexdigest()


def training_run(run, width, route, expected_count, warmups):
    source = run["source"]
    context = f"training {width} {route}"
    equal((source["backend"], source["dtype"], source["route"], source["tokens"]),
          ("flex", "f32", route, width), context)
    equal(source["config"]["model"]["max_positions"], width, context)
    equal((source["warmups"], source["iterations"]), (warmups, expected_count), context)
    samples = source["samples"]
    equal((len(samples), run["measured_updates"]), (expected_count, expected_count), context)
    lanes = source["lane_supervised_counts"]
    equal(len(lanes), source["batch_size"], context)
    equal(sum(lanes), source["supervised_count"], context)
    require(all(0 < count <= width for count in lanes), f"{context}: invalid lane count")
    # This is the archived paired fixture's generator, including each last target.
    input_ids = (3 + (position * 17 + lane * 23) % 61
                 for lane, count in enumerate(lanes) for position in range(count + 1))
    equal(source["input_sha256"], token_digest(input_ids), f"{context} input digest")
    attention = source["config"]["attention"]
    equal(attention["mode"], "exact" if route == "exact" else "race_paper_ratio", context)
    if route != "exact":
        equal(attention["beta"]["kind"], "learned", context)
    measured_tokens = sum(lanes) * expected_count
    equal(measured_tokens, run["measured_supervised_tokens"], context)
    for sample in samples:
        positive(sample["gradient_tensors"], context)
        positive(sample["mean_nll"], context)
        require(sum(sample[f"{p}_ns"] for p in ("forward", "backward", "optimizer"))
                <= sample["full_step_ns"], f"{context}: step shorter than its timed phases")
    timing = {
        phase: percentiles([row[f"{phase}_ns"] for row in samples], 1e6,
                           f"{context} {phase}", run["latency_ms"][phase])
        for phase in PHASES
    }
    wall = sum(row["full_step_ns"] for row in samples)
    equal(wall, run["measured_full_step_ns"], context)
    rate = rates(measured_tokens, wall, context)
    close(rate, run["supervised_tokens_per_second"], context)
    rss = observed_rss(source["warm_peak_rss_bytes"], source["peak_rss_bytes"],
                       run["observed_peak_rss_bytes"], context)
    return {"timing": timing, "rate": rate, "rss": rss, "wall": wall, "tokens": measured_tokens,
            "source": source, "samples": samples}


def training(archive):
    result = {}
    sw = archive["method"]["warmup_updates_per_process"]
    count = archive["method"]["measured_updates_per_process"]
    for case in archive["cases"]:
        width = case["sequence_width"]
        require(width not in result, f"duplicate training width {width}")
        equal(set(case["route_order"]), set(ROUTES), "training route order")
        equal(set(case["routes"]), set(ROUTES), "training routes")
        runs = {r: training_run(case["routes"][r], width, r, count, sw) for r in ROUTES}
        composed = runs["composed-race"]
        for route, run in runs.items():
            source_matches(run["source"], composed["source"],
                           ("input_sha256", "batch_size", "lane_supervised_counts",
                            "weight_seed", "plane_seed", "learning_rate", "optimizer"),
                           f"training match {width} {route}")
            equal(run["source"]["config"]["model"], composed["source"]["config"]["model"], "model")
            if route != "composed-race":
                ratio = case["ratios_to_composed_race"][route]
                close(run["rate"] / composed["rate"], ratio["supervised_throughput_ratio"], "rate ratio")
                close(run["rss"] / composed["rss"], ratio["peak_process_rss_ratio"], "RSS ratio")
                for label in ("p50", "p95"):
                    close(run["timing"]["full_step"][label] / composed["timing"]["full_step"][label],
                          ratio[f"full_step_{label}_ratio"], f"training ratio {label}")
        equal(runs["native-race"]["source"]["config"], composed["source"]["config"], "RACE settings")
        errors = [abs(a["mean_nll"] - b["mean_nll"]) for a, b in
                  zip(composed["samples"], runs["native-race"]["samples"], strict=True)]
        parity = case["native_vs_composed_mean_nll"]
        for index, (sample, error) in enumerate(zip(parity["per_measured_update"], errors, strict=True)):
            equal(sample["optimizer_update"], sw + index + 1, "loss step")
            close(error, sample["absolute_mean_nll_error"], "mean NLL difference")
        close(max(errors), parity["max_absolute_error"], "maximum mean NLL difference")
        require(max(errors) <= parity["absolute_tolerance"], "native/composed NLL parity failed")
        result[width] = (runs, max(errors), parity["absolute_tolerance"])
    return result


def scan(archive, train_archive):
    equal(archive["binary_sha256"]["baseline"], train_archive["execution"]["binary_sha256"],
          "scan baseline binary shared with I02")
    equal(archive["binary_sha256"]["candidate"], archive["execution"]["binary_sha256"],
          "scan candidate binary")
    method = archive["method"]
    result = {}
    for case in archive["cases"]:
        width = case["sequence_width"]
        require(width not in result, f"duplicate scan width {width}")
        equal(len(case["rounds"]), method["rounds"], "scan rounds")
        versions = {version: [] for version in ("baseline", "candidate")}
        for trial in case["rounds"]:
            equal(set(trial["order"]), set(versions), "scan round order")
            for version in versions:
                run = training_run(trial["runs"][version], width, "composed-race",
                                   method["measured_updates_per_process"], method["warmups"])
                versions[version].append(run)
        groups = {}
        for version, runs in versions.items():
            samples = [sample for run in runs for sample in run["samples"]]
            for run in runs:
                source_matches(run["source"], versions["baseline"][0]["source"],
                               ("input_sha256", "config", "batch_size", "lane_supervised_counts",
                                "weight_seed", "plane_seed", "learning_rate", "optimizer"),
                               f"scan {width} {version}")
                for a, b in zip(run["samples"], versions["baseline"][0]["samples"], strict=True):
                    source_matches(a, b, ("mean_nll", "gradient_tensors"), f"scan parity {width}")
            summary = case[version]
            equal(len(samples), summary["sample_count"], "scan samples")
            timing = {phase: percentiles([s[f"{phase}_ns"] for s in samples], 1e6, "scan") for phase in PHASES}
            for phase in ("full_step", "forward", "backward"):
                close(median([s[f"{phase}_ns"] for s in samples]) / 1e6,
                      summary[f"median_{phase}_ms"], f"scan median {phase}")
            throughput = rates(sum(r["tokens"] for r in runs), sum(r["wall"] for r in runs), "scan")
            close(throughput, summary["supervised_tokens_per_second"], "scan throughput")
            rss = max(r["rss"] for r in runs)
            equal(rss, summary["max_observed_peak_rss_bytes"], "scan process RSS")
            groups[version] = {"timing": timing, "rate": throughput, "rss": rss}
        speedup = groups["baseline"]["timing"]["full_step"]["p50"] / groups["candidate"]["timing"]["full_step"]["p50"]
        close(speedup, case["median_full_step_speedup"], "scan p50 speedup")
        result[width] = (groups, speedup, groups["candidate"]["rate"] / groups["baseline"]["rate"])
    return result


def fit(archive):
    rows = []
    for case in archive["fit"]["cases"]:
        budget = case["budget_bytes"]
        route = case["route"]
        pair = []
        for status in ("accepted", "rejected"):
            record = case[status]
            source, model = record["source"], record["modeled_estimates_bytes"]
            outcome = source["outcome"]
            width = source["tokens"]
            equal((source["route"], source["budget_bytes"], source["config"]["model"]["max_positions"]),
                  (route, budget, width), "fit identity")
            equal(outcome["status"], status, "fit outcome")
            for estimate in model.values():
                positive(estimate, "workspace estimate")
            if status == "accepted":
                equal(outcome["logits_shape"], [source["batch_size"], width, source["config"]["model"]["vocab_size"]],
                      "fit accepted shape")
                require(outcome["finite"] and max(model.values()) <= budget, "fit acceptance")
            else:
                equal(outcome["error"], "BudgetExceeded", "fit error")
                equal(outcome["budget_bytes"], budget, "fit budget")
                equal(outcome["estimated_bytes"], model[outcome["stage"]], "fit estimate")
                require(outcome["estimated_bytes"] > budget, "fit rejection must exceed budget")
            pair.append((width, model, outcome))
        equal(pair[1][0], pair[0][0] + 1, "neighboring workspace widths")
        rows.append((budget, route, *pair))
    return rows


def cache(archive):
    model_by_capacity = {f["context_capacity"]: f["artifacts"] for f in archive["fixtures"]}
    equal(len(model_by_capacity), len(archive["fixtures"]), "unique cache fixture capacities")
    expected_repeats = archive["method"]["measured_repetitions"]
    output = {}
    for case in archive["cases"]:
        capacity, prompt = case["context_capacity"], case["prompt_tokens"]
        require((capacity, prompt) not in output, "duplicate cache case")
        artifacts = model_by_capacity[capacity]
        exact, race = (artifacts[k] for k in ("exact", "race"))
        equal(exact["config"]["model"], race["config"]["model"], "cache topology")
        model = exact["config"]["model"]
        attention = race["config"]["attention"]
        equal(model["max_positions"], capacity, "cache model capacity")
        equal(attention["beta"]["kind"], "fixed", "cache PaperRatio scale")
        slots = attention["tables"] * 2 ** attention["planes_per_table"]
        equal(exact["logical_cache_bytes"], 2 * model["layers"] * model["kv_heads"] * capacity * model["head_dim"] * 4,
              "exact K/V bytes")
        equal(race["logical_cache_bytes"], model["layers"] * model["heads"] * slots * (model["head_dim"] + 1) * 4,
              "RACE A/U bytes")
        for artifact in (exact, race):
            equal(artifact["digests"]["tokenizer.json"], archive["tokenizer_sha256"], "cache tokenizer")
        equal(race["initialization"]["source_manifest_sha256"], exact["digests"]["manifest.json"], "cache source manifest")
        equal(race["initialization"]["source_model_sha256"], exact["digests"]["model.bpk"], "cache source model")
        equal(set(case["route_order"]), set(ROUTES), "cache route order")
        series = {}
        for route in ROUTES:
            src = case["routes"][route]["source"]
            artifact = exact if route == "exact" else race
            equal((src["backend"], src["dtype"], src["route"], src["prompt_tokens"]),
                  ("flex", "f32", route, prompt), "cache placement")
            equal(src["config"], artifact["config"], "cache artifact config")
            equal(src["initialization"], artifact["initialization"], "cache initialization")
            for key, basename in (("manifest_sha256", "manifest.json"), ("config_sha256", "config.json"),
                                  ("model_sha256", "model.bpk"), ("tokenizer_sha256", "tokenizer.json")):
                equal(src[key], artifact["digests"][basename], f"cache {key}")
            equal(src["logical_cache_bytes"], artifact["logical_cache_bytes"], "cache logical bytes")
            output_rows = "all_appended_rows" if route == "exact" else "last_prompt_row"
            equal(src["prefill_logit_rows"], output_rows, "cache API output rows")
            steps = src["decode_steps"]
            ids = src["token_ids"]
            equal(steps, len(ids["forced_decode"]), "forced decode length")
            cycle = ids["prompt_cycle"]
            require(bool(cycle) and prompt > 0, "empty cache prompt or prompt cycle")
            prompt_ids = [ids["bos"], *(cycle[i % len(cycle)] for i in range(prompt - 1))]
            equal(src["input_ids_sha256"], token_digest(prompt_ids + ids["forced_decode"]), "cache token digests")
            equal(src["final_position"], prompt + steps, "cache cursor")
            require(src["final_position"] <= capacity, "cache exceeds capacity")
            equal(src["warmup_repetitions"], archive["method"]["warmup_repetitions"], "cache warmups")
            data = src["measurement"]
            samples = data["samples"]
            equal((len(samples), src["measured_repetitions"]), (expected_repeats, expected_repeats), "cache sample count")
            require(all(len(s["decode_one_ns"]) == steps for s in samples), "cache decode samples per trial")
            raw = {"prefill": [s["prefill_ns"] for s in samples],
                   "decode_one": [t for s in samples for t in s["decode_one_ns"]]}
            account = {}
            for phase, durations in raw.items():
                count = len(durations) * prompt if phase == "prefill" else len(durations)
                equal(count, data[phase]["tokens"], f"cache {phase} token count")
                rate = rates(count, sum(durations), f"cache {phase}")
                close(rate, data[phase]["tokens_per_second"], "cache throughput")
                account[phase] = (percentiles(durations, 1e3, f"cache {phase}", data[phase]["latency_us"]), rate)
            cutoff = data["context_cutoff"]
            if cutoff is not None:
                equal((cutoff["accepted_position"], cutoff["kept_position"], cutoff["proposed_end"]),
                      (capacity, capacity, capacity + 1), "cutoff cursor")
                equal(cutoff["typed_error"], "ExactCacheError::PositionLimit" if route == "exact"
                      else "PrefillError::Cache(CacheError::PositionLimit)", "cutoff error")
                if route != "exact":
                    require(cutoff["same_stamp_valid"] and cutoff["summary_bits_unchanged"], "cutoff rollback")
            rss = observed_rss(data["warm_peak_rss_bytes"], data["final_peak_rss_bytes"],
                               data["observed_peak_rss_bytes"], "cache process RSS")
            series[route] = {"source": src, "rss": rss, "cutoff": cutoff, **account}
        composed = series["composed-race"]
        for route, run in series.items():
            source_matches(run["source"], composed["source"],
                           ("token_ids", "input_ids_sha256", "decode_steps", "final_position"),
                           "cache workload matching")
            if route != "composed-race":
                ratios = case["ratios_to_composed_race"][route]
                close(run["rss"] / composed["rss"], ratios["observed_peak_rss_ratio"], "cache RSS ratio")
                for phase in CACHE_PHASES:
                    close(run[phase][1] / composed[phase][1], ratios[f"{phase}_throughput_ratio"], "cache rate ratio")
        output[capacity, prompt] = series
    return output


def validate_summary(timing, count, context):
    equal(timing["samples"], count, f"{context} samples")
    require(0 < timing["p50"] <= timing["p95"], f"{context}: invalid percentiles")


def serving(archive):
    fixture = archive["fixture"]
    direct = archive["direct_comparator"]
    source_matches(fixture, direct, ("model", "tokenizer_sha256"), "serving comparator identity")
    for route in ("exact", "race"):
        source_matches(fixture[route], direct[route], ("manifest_sha256", "model_sha256",
                       "config_sha256", "attention", "logical_cache_bytes"), f"serving {route}")
    equal(fixture["initialization"], direct["race"]["initialization"], "serving transfer identity")
    equal(fixture["initialization"]["source_manifest_sha256"], direct["exact"]["manifest_sha256"], "serving Exact source")
    equal(fixture["initialization"]["source_model_sha256"], direct["exact"]["model_sha256"], "serving Exact weights")
    require(fixture["shared_projection_probe"]["bitwise_equal"], "serving transfer projection parity")
    equal((direct["latency_unit"], direct["percentile_method"]), ("microseconds", "nearest_rank"), "direct comparator units")
    for case in direct["measurements"]:
        for route in ("exact", "race"):
            repeats = direct["measured_repetitions"]
            validate_summary(case[route]["prefill"], repeats, "direct prefill")
            validate_summary(case[route]["decode_one"], repeats * direct["decode_steps"], "direct decode")
    equal(direct["exact"]["prefill_logit_rows"], "all_appended_rows", "F05 exact prefill")
    equal(direct["race"]["prefill_logit_rows"], "last_prompt_row", "F05 RACE prefill")
    result = {}
    for mix in archive["serving"]:
        name = mix["mix"]
        require(name not in result, f"duplicate serving mix {name}")
        lanes = mix["requests_per_round"]
        equal(lanes, len(mix["request_specifications"]), "serving lane count")
        completed = lanes * mix["measured_rounds"]
        equal(mix["completed_requests"], completed, f"{name} completed")
        equal(mix["http_200_responses"], completed, f"{name} HTTP 200")
        equal(sum(mix["stop_counts"].values()), completed, f"{name} stop counts")
        emitted = mix["emitted_tokens"]
        displayed = {}
        for event in EVENTS:
            count = emitted - completed if event == "inter_token" else completed
            validate_summary(mix["latency_ms"][event], count, f"{name} {event}")
        wall = positive(mix["concurrent_wall_seconds"], "serving wall")
        for quantity, count in (("emitted_tokens_per_second", emitted), ("requests_per_second", completed)):
            displayed[quantity] = count / wall
            close(displayed[quantity], mix["throughput"][quantity], f"{name} {quantity}", abs_tol=5.1e-7)
        per_request = mix["logical_cache_bytes"]["per_request"]
        equal(per_request, direct["race"]["logical_cache_bytes"], "serving per-request logical bytes")
        equal(per_request * lanes, mix["logical_cache_bytes"]["sum_reported_per_round"],
              "serving per-round logical cache")
        positive(mix["server_memory_kib"]["samples"], "serving RSS sample count")
        result[name] = (mix, displayed)
    equal(set(result), set(MIXES), "serving mixes")
    return result


def quality(archive):
    protocol = archive["protocol"]
    data = archive["dataset"]
    seeds = {seed["name"]: seed for seed in protocol["seeds"]}
    split_counts = data["splits"]
    equal(sum(s["documents"] for s in split_counts.values()), protocol["corpus_documents"], "quality corpus")
    workloads = archive["matched_workloads"]
    equal(set(seeds), set(workloads), "quality matched workloads")
    for name, seed in seeds.items():
        progress = workloads[name]["progress"]
        equal(progress["manifest_sha256"], data["manifest_sha256"], "quality data manifest")
        equal(progress["tokenizer_sha256"], data["tokenizer_sha256"], "quality tokenizer")
        equal(progress["completed_epochs"], protocol["epochs"], "quality epochs")
        equal(progress["window_width"], protocol["window_targets"], "quality window width")
        equal(progress["trained_supervised_count"], split_counts["train"]["targets"] * protocol["epochs"],
              "quality target count")
        expected_updates = progress["trained_windows"] // (protocol["batch_size"] * protocol["accumulation_steps"])
        equal(progress["optimizer_steps"], expected_updates, "quality update count")
        equal(progress["schedule_step"], expected_updates, "quality scheduler progress")
        source_matches(progress["options"]["step"], seed, ("data_seed", "weight_seed", "plane_seed"),
                       "quality seed identity")
        source_matches(progress["options"]["step"], protocol, ("batch_size", "learning_rate"),
                       "quality optimizer steps")
        source_matches(progress["options"], protocol, ("accumulation_steps", "warmup_updates"),
                       "quality optimizer options")
    equal(len({w["step_order_sha256"] for w in workloads.values()}), len(seeds), "quality distinct order")

    probes = archive["probes"]["by_length"]
    for case in probes.values():
        pairs = case["pairs"]
        for field in ("target_key_counts", "target_band_counts", "target_value_counts", "counterfactual_target_counts"):
            equal(sum(case[field].values()), pairs, f"quality {field}")
    pairs_checked = set()
    for run in archive["runs"]:
        seed, variant = run["seed"], run["variant"]
        require((seed, variant) not in pairs_checked, f"duplicate quality run {seed} {variant}")
        pairs_checked.add((seed, variant))
        equal(set(run["held_out"]), {"validation", "test"}, "quality held-out splits")
        for split, score in run["held_out"].items():
            count = score["supervised_count"]
            equal(count, split_counts[split]["targets"], f"quality {split} targets")
            require(0 <= score["correct_count"] <= count, "held-out correct count")
            close(score["mean_nll"], score["nll_sum"] / count, "held-out NLL")
            close(score["perplexity"], math.exp(score["mean_nll"]), "held-out perplexity")
            close(score["accuracy"], score["correct_count"] / count, "held-out accuracy")
        equal(set(run["retrieval"]), set(probes), "retrieval lengths")
        for length, outcome in run["retrieval"].items():
            count = outcome["pairs"]
            equal(count, probes[length]["pairs"], "retrieval denominator")
            for scope in ("full", "observed"):
                score = outcome[scope]
                for numerator, proportion in (("top1_correct", "top1_accuracy"),
                                              ("counterfactual_top1_correct", "counterfactual_top1_accuracy"),
                                              ("both_correct", "both_correct_rate"),
                                              ("followed_swap", "followed_swap_rate")):
                    require(0 <= score[numerator] <= count, f"retrieval {numerator}")
                    close(score[proportion], score[numerator] / count, f"retrieval {proportion}")
                require(0 <= score["prediction_changed"] <= count, "retrieval changed count")
                require(score["both_correct"] <= min(score["top1_correct"], score["counterfactual_top1_correct"]),
                        "retrieval both-correct count")
    equal(pairs_checked, {(s, v) for s in seeds for v in VARIANTS}, "quality variants and seeds")
    return archive["runs"]


def evidence(key):
    return f'<a href="evidence/{SOURCES[key]}.yaml">{SOURCES[key].split("/")[0]} archive</a>'


def receipt(key):
    card = SOURCES[key].split("/")[0]
    links = sorted((DOCS / "evidence" / card).glob(f"{card}-I1-*.yaml"))
    return ", ".join(f'<a href="{p.relative_to(DOCS).as_posix()}">{p.stem}</a>' for p in links)


def table(caption, headings, rows, *, markup_cols=()):
    head = "".join(f'<th scope="col">{escape(heading)}</th>' for heading in headings)
    body = []
    for row in rows:
        equal(len(row), len(headings), f"table {caption} row width")
        cells = [str(value) if index in markup_cols else escape(str(value)) for index, value in enumerate(row)]
        body.append('<tr><th scope="row">' + cells[0] + "</th>" +
                    "".join(f"<td>{value}</td>" for value in cells[1:]) + "</tr>")
    return ('<div class="table-wrap"><table><caption>' + escape(caption)
            + f"</caption><thead><tr>{head}</tr></thead><tbody>\n"
            + "\n".join(body) + "\n</tbody></table></div>")


def details(label, body):
    return f"<details><summary>{escape(label)}</summary>\n{body}\n</details>"


def metadata(label, value):
    data = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False)
    return details(label, f"<pre>{escape(data)}</pre>")


def note(text, *sources):
    links = " · ".join(link for key in sources for link in (evidence(key), receipt(key)) if link)
    return f"<p>{escape(text)}" + (f" {links}" if links else "") + "</p>"


def configure_charts():
    cache = ROOT / "target" / "race-report-matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcdefaults()
    plt.rcParams.update({
        "svg.fonttype": "none",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.titleweight": "bold",
        "axes.labelcolor": "#263643",
        "axes.edgecolor": "#7b8a97",
        "xtick.color": "#263643",
        "ytick.color": "#263643",
        "legend.frameon": False,
        "savefig.transparent": True,
    })
    return plt


def chart(plt, title, caption, x_label, y_label, x_ticks, series, *, kind="line", reference=None):
    fig, ax = plt.subplots(figsize=(8.1, 4.0), layout="constrained")
    numeric = kind == "line" and all(type(tick) is int for tick in x_ticks)
    xs = x_ticks if numeric else range(len(x_ticks))
    for index, (label, values) in enumerate(series.items()):
        color = COLORS[index % len(COLORS)]
        if kind == "bar":
            width = 0.8 / len(series)
            positions = [i + (index - (len(series) - 1) / 2) * width for i in range(len(x_ticks))]
            ax.bar(positions, values, width * 0.94, color=color, label=label)
        else:
            ax.plot(xs, values, label=label, color=color,
                    marker=MARKERS[index % len(MARKERS)], linestyle=LINE_STYLES[index % len(LINE_STYLES)])
    if reference is not None:
        level, label = reference
        ax.axhline(level, color="#49545c", linestyle=":", label=label)
    if numeric:
        ax.set_xscale("log", base=2)
        x_label += ", log scale"
    ax.set_xticks(xs, x_ticks)
    ax.set(xlabel=x_label, ylabel=y_label)
    ax.set_title(title, loc="left", fontsize=12)
    ax.grid(axis="y", color="#dee4e8")
    ax.set_axisbelow(True)
    if len(series) > 1 or reference is not None:
        ax.legend(loc="best", ncols=2 if len(series) > 2 else 1, fontsize=9)
    name = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    with plt.rc_context({"svg.hashsalt": f"race-report-v1-{name}"}):
        svg = StringIO()
        fig.savefig(svg, format="svg", metadata={"Date": None, "Creator": "RACE evidence report"})
    plt.close(fig)
    content = svg.getvalue()
    content = "\n".join(line.rstrip() for line in content[content.index("<svg "):].strip().splitlines())
    # Inline plots share one document. Matplotlib's figure and patch IDs are
    # global within each standalone SVG, so namespace their references here.
    content = re.sub(r'(\bid="|\bhref="#|url\(#)([\w:-]+)',
                     lambda match: match[1] + name + "-" + match[2], content)
    content = content.replace("<svg ", f'<svg role="img" aria-labelledby="{name}-title" ', 1)
    tag_end = content.index(">")
    content = content[:tag_end + 1] + f'\n<title id="{name}-title">{escape(title)}</title>' + content[tag_end + 1:]
    return '<figure class="chart">\n' + content + f"\n<figcaption>{escape(caption)}</figcaption>\n</figure>"


def grid(*charts):
    return '<div class="chart-grid">\n' + "\n".join(charts) + "\n</div>"


def amount(value):
    return f"{value:,}"


def decimal(value):
    return f"{value:,.6f}"


def speed(value):
    return f"{value:,.3f}"


def pct(value):
    return f"{100 * value:.3f}%"


def timing_cells(timing):
    return amount(timing["samples"]), decimal(timing["p50"]), decimal(timing["p95"])


def render_summary():
    rows = [
        ("Training scaling", "Measured", "Flex FP32 synthetic B2 updates", evidence("train") + " · " + evidence("g03")),
        ("Flex scan", "Measured", "Paired before/after for composed PaperRatio", evidence("scan")),
        ("Capacity and inference", "Measured and checked", "Flex forced cache calls and logical guards", evidence("cache")),
        ("Serving", "Measured", "Flex loopback SSE on three request mixes", evidence("serve")),
        ("Model quality", "Measured", "Eight finite-work synthetic runs and paired probes", evidence("quality")),
        ("CubeCL CPU and CUDA-feature host", "Correctness and compatibility", "Device and API evidence within the recorded scope",
         evidence("g04") + " · " + evidence("j05") + " · " + evidence("j09")),
        ("CUDA comparison", "Deferred", "Same-device qualification and timing pending", evidence("h04")),
        ("TinyStories comparison", "Bounded preflight", "Training is on hold during CPU work",
         '<a href="#tinystories">TinyStories readiness</a>'),
        ("One-hour synthetic protocol", "Deferred", "The stopped timing campaign left partial Burn Exact evidence",
         '<a href="checkpoint_inference.md">Saved checkpoint results</a>'),
    ]
    return table("Evidence status", ("Area", "Status", "Scope", "Evidence"), rows, markup_cols=(3,))


def render_conditions(archives):
    chunks = []
    training_sources = ("g03", "train", "scan")
    for key in training_sources:
        archive = archives[key]
        lineage = {name: archive[name] for name in ("baseline_revision", "features", "binary_sha256") if name in archive}
        cases = []
        for case in archive["cases"]:
            runs = case["rounds"][0]["runs"] if key == "scan" else case["routes"]
            selected = {}
            for route, run in runs.items():
                source = run["source"]
                selected[route] = {k: source[k] for k in (
                    "config", "input_sha256", "attention_path", "optimizer", "learning_rate", "batch_size",
                    "warmups", "iterations", "lane_supervised_counts", "weight_seed", "plane_seed")}
            cases.append({"sequence_width": case["sequence_width"], "routes": selected})
        data = {"execution": archive["execution"], "method": archive["method"], "lineage": lineage, "cases": cases}
        if key == "train":
            labels = ("budget_bytes", "route")
            data["fit"] = [{**{k: case[k] for k in labels},
                            **{s: case[s]["source"] for s in ("accepted", "rejected")}}
                           for case in archive["fit"]["cases"]]
        chunks.append(details(f"{SOURCES[key].split('/')[0]} training configuration and provenance",
                              note("Archived build, workload and timing boundaries.", key) +
                              metadata("Execution, configurations and hashes", data)))
    archive = archives["cache"]
    cache_meta = {k: v for k, v in archive.items() if k != "cases"}
    cache_meta["workloads"] = [
        {"context_capacity": case["context_capacity"], "prompt_tokens": case["prompt_tokens"],
         **{k: case["routes"]["exact"]["source"][k] for k in ("token_ids", "input_ids_sha256", "decode_steps")}}
        for case in archive["cases"]
    ]
    chunks.append(details("I02 inference configurations and verified artifact lineage",
                          note("Topology, initialization, cache capacity and forced token IDs.", "cache")
                          + metadata("Execution, fixtures and workload hashes", cache_meta)))
    archive = archives["serve"]
    serving_meta = {k: archive[k] for k in ("execution", "method", "fixture")}
    serving_meta["request_mixes"] = [
        {k: mix[k] for k in ("mix", "requests_per_round", "request_specifications", "warm_requests_excluded", "measured_rounds")}
        for mix in archive["serving"]
    ]
    serving_meta["direct_comparator"] = {k: v for k, v in archive["direct_comparator"].items() if k != "measurements"}
    chunks.append(details("F05 serving and direct comparator configurations",
                          note("Artifact provenance, seeded prompt patterns and client event boundaries.", "serve")
                          + metadata("Execution, model, request specs and binary hashes", serving_meta)))
    archive = archives["quality"]
    quality_meta = {k: v for k, v in archive.items() if k != "runs"}
    quality_meta["runs"] = [{k: run[k] for k in ("seed", "variant", "attention", "evidence")} for run in archive["runs"]]
    chunks.append(details("I01 quality protocol, exact settings and evidence identities",
                          note("Dataset splits, paired workloads, actual optimizer configuration and provenance.", "quality")
                          + metadata("Configurations, seeds, resolved controls and hashes", quality_meta)))
    return "\n".join(chunks)


def train_table(data, study):
    rows = []
    for width, (runs, _, _) in data.items():
        for route, run in runs.items():
            timings = [f'{decimal(t["p50"])} / {decimal(t["p95"])}' for t in run["timing"].values()]
            rows.append((width, ROUTES[route], run["timing"]["full_step"]["samples"], amount(run["tokens"]),
                         *timings, speed(run["rate"]), amount(run["rss"])))
    return table(f"{study} training latency, throughput and memory",
                 ("Width", "Route", "Updates", "Measured supervised tokens", "Forward p50 / p95 (ms)",
                  "Backward p50 / p95 (ms)", "AdamW p50 / p95 (ms)", "Full step p50 / p95 (ms)",
                  "Supervised tokens/s", "Observed process VmHWM (bytes)"), rows)


def train_parity(data, study):
    return table(f"{study} native/composed measured mean NLL difference",
                 ("Width", "Maximum absolute difference", "Absolute tolerance"),
                 [(w, f"{err:.8g}", f"{tol:.8g}") for w, (_, err, tol) in data.items()])


def render_training(plt, current, earlier):
    widths = sorted(current)
    total = chart(plt, "I02 full training step", "Nearest-rank median from five measured updates per route and width.",
                  "Sequence width (tokens)", "Full step p50 (ms)", widths,
                  {name: [current[w][0][key]["timing"]["full_step"]["p50"] for w in widths] for key, name in ROUTES.items()})
    work = chart(plt, "I02 supervised throughput", "Total measured supervised targets divided by summed measured full-step time.",
                 "Sequence width (tokens)", "Supervised tokens/s", widths,
                 {name: [current[w][0][key]["rate"] for w in widths] for key, name in ROUTES.items()})
    largest = widths[-1]
    phases = [p for p in PHASES if p != "full_step"]
    phase = chart(plt, f"I02 phase costs at width {largest}", "Each phase median uses the same five updates. The full-step boundary is wider.",
                  "Timed phase", "Phase p50 (ms)", [PHASES[p] for p in phases],
                  {name: [current[largest][0][key]["timing"][p]["p50"] for p in phases] for key, name in ROUTES.items()},
                  kind="bar")
    rss = chart(plt, "I02 training process memory", "Observed Linux process high-water readings include startup, model and workspace.",
                "Sequence width (tokens)", "Process VmHWM (MiB)", widths,
                {name: [current[w][0][key]["rss"] / MIB for w in widths] for key, name in ROUTES.items()})
    return "\n".join([
        note("Exact is masked Burn autodiff decomposition. Composed and native use learned PaperRatio. The timed benchmark uses checked collation and its archived update boundary. Each width and route runs in its own process.", "train"),
        grid(total, work, phase, rss), train_table(current, "I02"), train_parity(current, "I02"),
        details("Earlier G03 cohort, reported separately",
                note("The earlier binary and its samples form a separate three-width diagnostic cohort.", "g03")
                + train_table(earlier, "G03") + train_parity(earlier, "G03")),
    ])


def render_scan(plt, data):
    widths = sorted(data)
    ratios = chart(plt, "I05 composed Flex scan ratios",
                   "Median full-step speedup is baseline time divided by candidate time. Throughput ratio is candidate rate divided by baseline rate.",
                   "Sequence width (tokens)", "Ratio", widths,
                   {"Median step speedup": [data[w][1] for w in widths],
                    "Supervised throughput ratio": [data[w][2] for w in widths]},
                   reference=(1, "Parity at 1.0"))
    summary = table("I05 comparisons within each width",
                    ("Width", "Median step speedup ×", "Throughput ratio ×", "Mean NLL and gradient-count check"),
                    [(w, f"{data[w][1]:.6f}", f"{data[w][2]:.6f}", "All paired updates match") for w in widths])
    rows = []
    for width in widths:
        for label, run in data[width][0].items():
            timing = [f'{decimal(t["p50"])} / {decimal(t["p95"])}' for t in run["timing"].values()]
            rows.append((width, label.capitalize(), run["timing"]["full_step"]["samples"], *timing,
                         speed(run["rate"]), amount(run["rss"])))
    breakdown = table("I05 same-route phase timings and resource use",
                      ("Width", "Binary", "Updates", "Forward p50 / p95 (ms)", "Backward p50 / p95 (ms)",
                       "AdamW p50 / p95 (ms)", "Full step p50 / p95 (ms)", "Supervised tokens/s", "Max process VmHWM (bytes)"), rows)
    return note("Fresh paired runs alternate the baseline and candidate for the same composed learned PaperRatio route. Each width has three rounds with five measured updates per binary and two untimed updates per process.", "scan") + ratios + summary + breakdown


def render_capacity(fit_data, cache_data):
    fit_rows = []
    for budget, route, accepted, rejected in fit_data:
        a, am, _ = accepted
        b, bm, outcome = rejected
        fit_rows.append((amount(budget), ROUTES[route], a, amount(am["configuration"]), amount(am["batched_forward"]),
                         b, outcome["stage"].replace("_", " "), amount(outcome["estimated_bytes"]), outcome["error"]))
    cutoff_rows = []
    for (capacity, prompt), runs in cache_data.items():
        for route, run in runs.items():
            cutoff = run["cutoff"]
            if cutoff is None:
                cutoff_rows.append((capacity, prompt, ROUTES[route], "—", "—", "—", "Short case, probe omitted", "—"))
                continue
            rollback = ("Old stamp and A/U bitwise verified" if cutoff["summary_bits_unchanged"]
                        else "K/V private")
            cutoff_rows.append((capacity, prompt, ROUTES[route], cutoff["accepted_position"], cutoff["proposed_end"],
                                cutoff["kept_position"], cutoff["typed_error"], rollback))
    return "\n".join([
        note("The admitted workspace probes verify finite logits. Rejections report a typed logical guard and the estimate at its failing stage. The probes establish neither a process memory peak nor a physical memory ceiling.", "train"),
        table("Logical workspace budget boundary for B2", ("Budget (bytes)", "Route", "Accepted width",
              "Accepted config estimate (bytes)", "Accepted batch estimate (bytes)", "Rejected width",
              "Rejecting stage", "Rejecting estimate (bytes)", "Error"), fit_rows),
        note("At the capacity endpoint the benchmark tries one additional token. The independent long-capacity short-prompt case carries no cutoff probe.", "cache"),
        table("Typed context cutoff and rollback checks", ("Capacity", "Prompt tokens", "Route",
              "Admitted cursor", "Proposed end", "Retained cursor", "Outcome", "State evidence"), cutoff_rows),
    ])


def render_inference(plt, data):
    long_cases = sorted(shape for shape, runs in data.items() if runs["exact"]["cutoff"] is not None)
    short_cases = sorted(set(data) - set(long_cases))
    charts = []
    for phase, phase_name in CACHE_PHASES.items():
        charts.append(chart(plt, f"I02 {phase_name.lower()} near context limit",
                            "Each point pairs one prompt length with its allocated capacity. Capacity is listed in the table.",
                            "Prompt length including BOS (tokens)", "Checked call p50 (µs)", [p for _, p in long_cases],
                            {label: [data[shape][r][phase][0]["p50"] for shape in long_cases] for r, label in ROUTES.items()}))
    for capacity, prompt in short_cases:
        charts.append(chart(plt, f"I02 short prompt at capacity {capacity}",
                            f"Separate {prompt}-token prompt case isolates a short input at the large allocated context.",
                            "Timed phase", "Checked call p50 (µs)", list(CACHE_PHASES.values()),
                            {label: [data[capacity, prompt][r][phase][0]["p50"] for phase in CACHE_PHASES]
                             for r, label in ROUTES.items()}, kind="bar"))
    for title, field, caption in (
        ("I02 persistent cache payload", lambda run: run["source"]["logical_cache_bytes"],
         "Logical K/V or A/U payload for one session. Workspace and allocator memory are excluded."),
        ("I02 cache process memory", lambda run: run["rss"],
         "Process high-water readings include startup, model, allocator and workspace."),
    ):
        charts.append(chart(plt, title, caption, "Allocated capacity (tokens)", "MiB",
                            [c for c, _ in long_cases],
                            {label: [field(data[shape][r]) / MIB for shape in long_cases] for r, label in ROUTES.items()}))
    calls = []
    resources = []
    for (capacity, prompt), runs in data.items():
        for route, run in runs.items():
            for phase, label in CACHE_PHASES.items():
                timing, rate = run[phase]
                calls.append((capacity, prompt, ROUTES[route], label, *timing_cells(timing), speed(rate)))
            rows = "All appended rows" if run["source"]["prefill_logit_rows"] == "all_appended_rows" else "Last prompt row"
            resources.append((capacity, prompt, ROUTES[route], rows, amount(run["source"]["logical_cache_bytes"]),
                              amount(run["rss"])))
    return "\n".join([
        note("I02 times checked forced-token calls in isolated processes. Exact and RACE prefill project different numbers of vocabulary rows. The Exact reference uses its allocated K/V capacity and can copy full buffers. Decode excludes sampling and transport.", "cache"),
        grid(*charts),
        table("I02 checked cache call latency and forced-token throughput",
              ("Capacity", "Prompt tokens", "Route", "Phase", "Calls", "p50 (µs)", "p95 (µs)", "Committed tokens/s"), calls),
        table("I02 output contract and separate memory measures",
              ("Capacity", "Prompt tokens", "Route", "Prefill logits", "Logical cache (bytes)",
               "Observed process VmHWM (bytes)"), resources),
    ])


def render_serving(plt, archive, result):
    charts = []
    for event, label in EVENTS.items():
        charts.append(chart(plt, f"F05 {label.lower()} latency",
                            "Archived nearest-rank samples are complete client SSE token or terminal frames.",
                            "Loopback request mix", "Latency (ms)", list(MIXES.values()),
                            {p: [result[m][0]["latency_ms"][event][p] for m in MIXES] for p in ("p50", "p95")},
                            kind="bar"))
    latency_rows = []
    load_rows = []
    resource_rows = []
    for name, (mix, fractions) in result.items():
        for event, label in EVENTS.items():
            latency_rows.append((MIXES[name], label, *timing_cells(mix["latency_ms"][event])))
        stop = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in mix["stop_counts"].items())
        load_rows.append((MIXES[name], mix["requests_per_round"], mix["measured_rounds"], mix["warm_requests_excluded"],
                          mix["http_200_responses"], mix["completed_requests"], amount(mix["emitted_tokens"]),
                          f'{mix["concurrent_wall_seconds"]:.9f}', speed(fractions["emitted_tokens_per_second"]),
                          speed(fractions["requests_per_second"]), stop))
        memory = mix["server_memory_kib"]
        cache_bytes = mix["logical_cache_bytes"]
        resource_rows.append((MIXES[name], memory["samples"], amount(memory["after_warmup"]["VmRSS"]),
                              amount(memory["after_warmup"]["VmHWM"]), amount(memory["end_of_measurement"]["VmRSS"]),
                              amount(memory["end_of_measurement"]["VmHWM"]), amount(memory["peak_sampled_VmRSS"]),
                              amount(memory["process_VmHWM"]), amount(cache_bytes["per_request"]),
                              amount(cache_bytes["sum_reported_per_round"])))
    direct = archive["direct_comparator"]
    calls = [
        (row["prompt_tokens"], "Burn Exact" if route == "exact" else "Composed RACE", label,
         *timing_cells(row[route][phase]))
        for row in direct["measurements"] for route in ("exact", "race") for phase, label in CACHE_PHASES.items()
    ]
    return "\n".join([
        note("Serving latency percentiles are archived summaries. Individual client event timestamps are unavailable here. Throughput uses verified completed requests or all emitted IDs divided by summed active concurrent-round wall time. Actual scheduler occupancy was unobserved.", "serve"),
        grid(*charts),
        table("F05 complete SSE client frame latency", ("Request mix", "Event", "Samples", "p50 (ms)", "p95 (ms)"), latency_rows),
        table("F05 request mix, completions and throughput",
              ("Request mix", "Lanes", "Measured rounds", "Warm requests excluded", "HTTP 200",
               "Completed requests", "Emitted tokens", "Active round wall (s)", "Emitted tokens/s",
               "Requests/s", "Stop counts"), load_rows),
        table("F05 process memory and separate logical cache", ("Request mix", "RSS samples",
              "Warm VmRSS (KiB)", "Warm VmHWM (KiB)", "End VmRSS (KiB)", "End VmHWM (KiB)",
              "Peak sampled VmRSS (KiB)", "Process VmHWM (KiB)", "Cache/request (bytes)", "Cache/round (bytes)"),
              resource_rows),
        details("Separate F05 in-process cached API comparison",
                note("The direct comparator uses the same transferred artifacts as the service but does not exercise HTTP. Exact prefill projects every appended row and composed RACE projects the last prompt row. The listed percentiles are archive summaries.", "serve")
                + table(f'F05 direct calls on allocated capacity {direct["model"]["max_positions"]}', ("Prompt tokens", "Route", "Phase", "Calls",
                                                                     "p50 (µs)", "p95 (µs)"), calls)),
    ])


def render_quality(plt, archive, runs):
    protocol = archive["protocol"]
    seeds = [s["name"] for s in protocol["seeds"]]
    variants = list(VARIANTS)
    lengths = sorted(archive["probes"]["by_length"])
    indexed = {(r["seed"], r["variant"]): r for r in runs}
    ppl = chart(plt, "I01 held-out test perplexity", "Token-weighted perplexity computed independently for each seed and variant.",
                "Attention variant", "Perplexity", [VARIANTS[v].replace(" learned", "\nlearned").replace(" fixed", "\nfixed") for v in variants],
                {s: [indexed[s, v]["held_out"]["test"]["perplexity"] for v in variants] for s in seeds}, kind="bar")
    retrieval = []
    for seed in seeds:
        retrieval.append(chart(plt, f"I01 whole-vocabulary top-1 for {seed}",
                               "Each length has its own 32 original prompts. The chart displays separate descriptive cohorts.",
                               "Prompt length including BOS (tokens)", "Correct / original (%)", lengths,
                               {VARIANTS[v]: [100 * indexed[seed, v]["retrieval"][length]["full"]["top1_accuracy"]
                                              for length in lengths] for v in variants},
                               reference=(100 * protocol["retrieval_uniform_chance"]["full"], "Uniform over 64 IDs")))
    scores = []
    probes = []
    for run in runs:
        name = (run["seed"], VARIANTS[run["variant"]])
        for split in ("validation", "test"):
            score = run["held_out"][split]
            scores.append((*name, split.capitalize(), score["batch_count"], amount(score["supervised_count"]),
                           decimal(score["nll_sum"]), decimal(score["mean_nll"]), decimal(score["perplexity"]),
                           f'{score["correct_count"]}/{score["supervised_count"]}', pct(score["accuracy"])))
        for length in lengths:
            cell = run["retrieval"][length]
            count = cell["pairs"]
            for key, label in (("full", "Whole vocabulary"), ("observed", "Four observed values")):
                metrics = cell[key]
                counts = tuple(f"{metrics[k]}/{count}" for k in (
                    "top1_correct", "counterfactual_top1_correct", "both_correct", "followed_swap", "prediction_changed"))
                probes.append((*name, length, label, *counts,
                               decimal(metrics["mean_target_nll"]), decimal(metrics["counterfactual_mean_target_nll"])))
    control = []
    for length in lengths:
        point = archive["probes"]["by_length"][length]
        lag = point["lag_tokens"]
        shortcuts = point["original_shortcuts"]
        control.append((length, point["pairs"], f'{lag["min"]} / {lag["median"]} / {lag["max"]}',
                        pct(shortcuts["first_fact_accuracy"]), pct(shortcuts["last_fact_accuracy"]),
                        pct(shortcuts["lowest_id_observed_accuracy"]), pct(shortcuts["best_constant_id_accuracy"])))
    return "\n".join([
        note("Held-out accuracy is teacher-forced. The token totals include filler and grammar. Probe scores are whole-vocabulary or restricted to the four prompt values. Followed swap includes swaps in either direction, while both correct requires the correct answer in both variants.", "quality"),
        grid(ppl, *retrieval),
        table("I01 held-out token-weighted scores by seed and variant",
              ("Seed", "Variant", "Split", "Batches", "Supervised targets", "NLL sum", "Mean NLL",
               "Perplexity", "Correct / targets", "Accuracy"), scores),
        table("I01 retrieval controls by independent prompt length", ("Prompt tokens", "Pairs", "Lag min / median / max",
              "First fact", "Last fact", "Lowest observed ID", "Best constant ID"), control),
        note(f'Uniform chance is {pct(protocol["retrieval_uniform_chance"]["full"])} across the full vocabulary '
             f'and {pct(protocol["retrieval_uniform_chance"]["observed"])} within the four observed values. '
             "Each length uses a distinct cohort. The 128- and 256-token cases exceed the training window."),
        table("I01 paired retrieval and counterfactual outcomes",
              ("Seed", "Variant", "Prompt tokens", "Candidates", "Original correct", "Counterfactual correct",
               "Both correct", "Followed swap", "Prediction changed", "Original mean target NLL",
               "Counterfactual mean target NLL"), probes),
    ])


def render_capability(archives):
    g04, j05, j09, h04 = (archives[k] for k in ("g04", "j05", "j09", "h04"))
    g04_parity = g04["parity"]
    j05_smoke = j05["verification"]["cpu_smoke"]
    j09_units = j09["verification"]["unit"]
    rows = [
        ("G04 CubeCL CPU FP32", "Runtime correctness",
         f'Projected forward max absolute error {g04_parity["forward_max_absolute_error"]:.3g}, '
         f'Q/K/V gradient {g04_parity["qkv_gradient_max_absolute_error"]:.3g}, and '
         f'learned theta gradient {g04_parity["learned_theta_gradient_max_absolute_error"]:.3g} against Flex.',
         evidence("g04")),
        ("J05 matched last-row cache", "CPU integration",
         f'Capacity {j05_smoke["capacity"]}, prompt {j05_smoke["prompt_tokens"]}, '
         f'{j05_smoke["decode_steps"]} forced steps, and {j05_smoke["measured_trials_per_route"]} smoke trials per route.',
         evidence("j05")),
        ("J09 public CUDA entry", "Host admission and real CPU staging",
         f'{j09_units["ordinary_executions"]} ordinary and '
         f'{j09_units["individually_selected_driver_independent_executions"]} exact host-safe checks. '
         f'{j09_units["device_fixtures_deferred"]} real CUDA fixtures deferred.', evidence("j09")),
        ("H04 CUDA qualification", h04["qualification"], h04["blocked_scope"], evidence("h04")),
        ("Stock Burn module / external framework", "Unmeasured in this archive",
         "Requires its own matched configuration and output contract. No comparable archived times.", ""),
    ]
    return table("Capability and measurement status", ("Scope", "Execution", "Evidence or gap", "Archive"),
                 rows, markup_cols=(3,)) + note(h04["reopen_when"], "h04")


def tinystories_preflight(archive, plan):
    equal(plan["schema_version"], 1, "TinyStories plan schema")
    equal(plan["status"], "preflight", "TinyStories plan status")
    dataset, training = plan["dataset"], plan["training"]
    revision = dataset["revision"]
    require(isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision), "TinyStories pinned source revision")
    equal((training["backend"], training["dtype"]), ("flex", "FP32"), "TinyStories backend and dtype")
    for key in ("train_rows", "context_max", "vocabulary_size"):
        require(type(dataset[key]) is int and dataset[key] > 0, f"TinyStories {key}")
    for key in ("route_wall_limit_hours", "restart_every_seconds"):
        require(type(training[key]) is int and training[key] > 0, f"TinyStories {key}")
    configs = {}
    equal(set(training["routes"]), {"exact", "composed"}, "TinyStories routes")
    equal(training["route_order"], ["composed", "exact"], "TinyStories planned serial order")
    require(isinstance(plan["launch_status"], str) and plan["launch_status"].strip(), "TinyStories launch status")
    for route, relative in training["routes"].items():
        path = (DOCS / relative).resolve()
        require(path.is_relative_to(ROOT / "race/configs/tinystories"), "TinyStories config must be checked in")
        raw = path.read_bytes()
        config = json.loads(raw)
        equal(config["schema_version"], 1, f"TinyStories {route} config schema")
        equal(config["execution"]["device"], training["backend"], f"TinyStories {route} device")
        configs[route] = {"config": config, "path": relative, "sha256": sha256(raw).hexdigest()}
    exact, race = (configs[route]["config"] for route in ("exact", "composed"))
    equal(exact["model"], race["model"], "TinyStories shared geometry")
    model = exact["model"]
    equal((model["vocab_size"], model["max_positions"]), (dataset["vocabulary_size"], dataset["context_max"]),
          "TinyStories vocabulary and context")
    equal(exact["attention"]["mode"], "exact", "TinyStories Exact attention")
    attention = race["attention"]
    equal((attention["mode"], attention["tables"], attention["planes_per_table"], attention["beta"]["kind"]),
          ("race_paper_ratio", 3, 3, "learned"), "TinyStories RACE attention")
    budget = race["execution"]["reference_budget_bytes"]
    require(type(budget) is int and budget > 0, "TinyStories logical RACE workspace")

    require(isinstance(archive["evidence_scope"], str) and archive["evidence_scope"].strip(), "TinyStories evidence scope")
    equal(archive["worker_count"], training["rayon_threads"], "TinyStories Rayon workers")
    workers = archive.get("effective_cpu_workers", training["effective_cpu_workers"])
    equal(workers, training["effective_cpu_workers"], "TinyStories effective CPU workers")
    require(type(archive["worker_count"]) is int and type(workers) is int and 0 < archive["worker_count"] <= workers,
            "TinyStories CPU worker bound")
    quota = archive["cpu_quota"]
    require(isinstance(quota, str) and re.fullmatch(r"[1-9]\d* [1-9]\d*", quota), "TinyStories CPU quota")
    limit = archive["cgroup_memory_limit_bytes"]
    require(type(limit) is int and limit > 0, "TinyStories cgroup memory limit")
    calibrated = {(context, batch, route) for context in (256, 2048) for batch in (2, 4, 8, 16) for route in configs}
    extension = {(dataset["context_max"], training["batch_size_candidate"], route) for route in configs} - calibrated
    cases = {}
    for row in archive["cases"]:
        context, batch, route = (row[key] for key in ("context", "batch_size", "route"))
        require(isinstance(route, str) and route in configs, "TinyStories preflight route")
        campaign_integers(row, ("context", "batch_size"), "TinyStories preflight shape")
        key = (context, batch, route)
        require(key not in cases, f"TinyStories duplicate shape {key}")
        for field in ("context", "batch_size", "optimizer_updates", "supervised_targets", "wall_ns", "cpu_ns", "peak_rss_bytes"):
            require(type(row[field]) is int and row[field] > 0, f"TinyStories {key} {field} must be a positive integer")
        if key in calibrated:
            equal(row["optimizer_updates"], 2, f"TinyStories {key} historical bounded updates")
        equal(row["supervised_targets"], context * batch * row["optimizer_updates"], f"TinyStories {key} full-width targets")
        require(type(row["oom_events"]) is int and row["oom_events"] >= 0, f"TinyStories {key} invalid OOM count")
        campaign_integers(row, (field for field in ("memory_limit_events", "sampled_threads_peak") if field in row),
                          f"TinyStories {key}")
        require(re.fullmatch(r"[0-9a-f]{64}", row["raw_summary_sha256"]) is not None, f"TinyStories {key} raw summary SHA-256")
        cases[key] = row
    require(set(cases) in (calibrated, calibrated | extension), "TinyStories preflight shape pairs")
    if extension and extension <= cases.keys():
        require(len({cases[key]["optimizer_updates"] for key in extension}) == 1, "TinyStories extension update pairing")
    phases = archive.get("phase_diagnostics", [])
    if phases:
        equal(sorted(row["route"] for row in phases), sorted(configs), "TinyStories phase diagnostic routes")
        for row in phases:
            equal((row["context"], row["batch_size"], row["groups"]),
                  (2048, 16, 2), "TinyStories historical phase diagnostic shape")
            campaign_integers(row, ("context", "batch_size", "groups", "setup_ns", "selection_collation_ns", "gradients_ns",
                                    "optimizer_ns", "wall_ns"), "TinyStories phase diagnostic")
            active = sum(row[f"{phase}_ns"] for phase in GROUP_PHASES)
            require(0 < active <= row["wall_ns"] - row["setup_ns"], "TinyStories phase diagnostic timing bounds")
    labels = set()
    for row in archive["inference"]:
        label = row["label"]
        require(isinstance(label, str) and label.strip() and label not in labels, "TinyStories saved-checkpoint label")
        labels.add(label)
        for field in ("validation_perplexity", "test_perplexity"):
            require(positive(row[field], label) >= 1, f"{label} invalid {field}")
        accuracy = row["test_accuracy"]
        require(type(accuracy) in (int, float) and 0 <= accuracy <= 1, f"{label} invalid test accuracy")
        probes = row["probes"]
        require(type(probes) is int and probes > 0, f"{label} invalid probe denominator")
        for field in ("unrestricted_correct", "restricted_correct"):
            require(type(row[field]) is int and 0 <= row[field] <= probes, f"{label} invalid {field}")
        require(re.fullmatch(r"[0-9a-f]{64}", row["model_manifest_sha256"]) is not None, f"{label} model manifest SHA-256")
    require(labels, "TinyStories checkpoint evidence is empty")
    pilot = archive.get("real_pilot")
    if pilot is not None:
        validate_tinystories_pilot(pilot, dataset, training, configs)
    corpus = archive.get("prepared_corpus")
    if corpus is not None:
        splits = corpus["splits"]
        equal(set(splits), {"train", "validation", "test"}, "TinyStories audited splits")
        equal(splits["train"]["rows"], dataset["train_rows"], "TinyStories audited training rows")
        equal(corpus["train_scanned_rows"], dataset["train_rows"] + corpus["excluded_train_overlap"]
              + sum(corpus["rejected_train_rows"].values()), "TinyStories audited source-row accounting")
        equal(corpus["validation_scanned_rows"], splits["validation"]["rows"] + splits["test"]["rows"]
              + corpus["rejected_validation_rows"] + corpus["validation_duplicate_rows"],
              "TinyStories audited holdout accounting")
        for name, split in splits.items():
            campaign_integers(split, ("rows", "targets", "max_width"), f"TinyStories audited {name}")
            widths = [split["width_quantiles"][f"p{p}"] for p in (50, 90, 95, 99)]
            require(0 < split["rows"] <= split["targets"] <= split["rows"] * split["max_width"]
                    and [1, *widths, split["max_width"], dataset["context_max"]]
                    == sorted([1, *widths, split["max_width"], dataset["context_max"]]),
                    f"TinyStories audited {name} width and target accounting")
    for trial in archive.get("optimization_pilots", []):
        equal(sorted(row["route"] for row in trial["runs"]), sorted(configs), "TinyStories optimization pilot routes")
        campaign_integers(trial, ("rows", "batch_size", "bucket_size", "context_max"), "TinyStories optimization pilot")
        require(0 < trial["rows"] < dataset["train_rows"] and 0 < trial["context_max"] <= dataset["context_max"],
                "TinyStories optimization pilot scope")
        for row in trial["runs"]:
            for key in ("targets", "train_wall_ns", "train_cpu_ns", "peak_rss_bytes"):
                require(type(row[key]) is int and row[key] > 0, f"TinyStories optimization pilot {key}")
        source_matches(*trial["runs"], ("targets", "ordered_windows_sha256"), "TinyStories optimization pilot paired work")
    return {"archive": archive, "plan": plan, "configs": configs, "cases": cases}


def validate_tinystories_pilot(pilot, dataset, training, configs):
    campaign_integers(pilot, ("train_rows", "context_max", "observed_max_context", "batch_size", "updates", "workers"),
                      "TinyStories real-data pilot")
    require(0 < pilot["train_rows"] < dataset["train_rows"] and 0 < pilot["observed_max_context"] <= pilot["context_max"]
            <= dataset["context_max"] and pilot["workers"] == training["rayon_threads"] and pilot["batch_size"] > 0,
            "TinyStories real-data pilot scope")
    equal(pilot["updates"], math.ceil(pilot["train_rows"] / pilot["batch_size"]), "TinyStories real-data pilot updates")
    require(isinstance(pilot["prompt"], str) and pilot["prompt"].strip(), "TinyStories real-data pilot prompt")
    equal(sorted(row["route"] for row in pilot["runs"]), sorted(configs), "TinyStories real-data pilot routes")
    for row in pilot["runs"]:
        context = f'TinyStories {row["route"]} real-data pilot'
        campaign_integers(row, ("targets", "validation_targets", "train_wall_ns", "train_cpu_ns", "train_peak_rss_bytes",
                                "generated_tokens", "generation_wall_ns", "generation_cpu_ns", "generation_peak_rss_bytes"), context)
        for key in ("targets", "validation_targets", "train_wall_ns", "train_cpu_ns", "train_peak_rss_bytes",
                    "generation_wall_ns", "generation_peak_rss_bytes"):
            require(row[key] > 0, f"{context}.{key} must be positive")
        for key in ("train_loss", "validation_loss", "validation_perplexity", "validation_accuracy"):
            require(type(row[key]) in (int, float) and math.isfinite(row[key]) and row[key] >= 0,
                    f"{context}.{key} must be finite and nonnegative")
        require(row["validation_accuracy"] <= 1 and row["validation_perplexity"] >= 1,
                f"{context}: invalid validation accuracy or perplexity")
        close(math.log(row["validation_perplexity"]), row["validation_loss"], f"{context} validation perplexity")
        require(isinstance(row["continuation"], str), f"{context}: invalid continuation")
    first, second = pilot["runs"]
    source_matches(first, second, ("targets", "validation_targets"), "TinyStories real-data pilot paired work")


def render_tinystories_pilot(pilot, route_labels, full_rows, wall_hours):
    if pilot is None:
        return ""
    rates_rows, scores, generation = [], [], []
    for run in pilot["runs"]:
        route = route_labels[run["route"]]
        wall_seconds = run["train_wall_ns"] / NANOSECONDS
        rows_per_second = pilot["train_rows"] / wall_seconds
        rates_rows.append((route, decimal(wall_seconds), f'{run["train_cpu_ns"] / run["train_wall_ns"]:.2f}',
                           f'{run["train_peak_rss_bytes"] / MIB:,.1f}', f'{rows_per_second:.2f}',
                           f'{full_rows / rows_per_second / 3600:.2f}'))
        scores.append((route, amount(run["targets"]), f'{run["train_loss"]:.4f}', amount(run["validation_targets"]),
                       f'{run["validation_loss"]:.4f}', f'{run["validation_perplexity"]:.2f}', pct(run["validation_accuracy"])))
        generation.append((route, run["generated_tokens"], decimal(run["generation_wall_ns"] / 1e6),
                           decimal(run["generation_cpu_ns"] / 1e6), f'{run["generation_peak_rss_bytes"] / MIB:.1f}',
                           run["continuation"]))
    provenance = [(label, f'<code>{escape(pilot[key])}</code>') for key, label in (
        ("dataset_manifest_sha256", "Prepared data manifest"), ("pilot_summary_sha256", "Training and evaluation summary"),
        ("inference_timing_sha256", "Generation timing summary")) if key in pilot]
    return "\n".join([
        "<h3>Earlier real-data pilot</h3>",
        note(f'Both routes trained on the same {amount(pilot["train_rows"])} TinyStories rows, with batch {pilot["batch_size"]}, '
             f'{pilot["updates"]} committed groups, and {pilot["workers"]} Rayon workers. The configured maximum was '
             f'{amount(pilot["context_max"])} tokens and the longest observed window was {amount(pilot["observed_max_context"])} tokens.'),
        table("Observed training and projected full-sample wall time", ("Route", "Pilot training wall (s)", "Average CPU cores",
              "Sampled peak RSS (MiB)", "Pilot rows/s", f"Projected {amount(full_rows)}-row pass (h)"), rates_rows),
        note(f'The projection scales the pilot wall time by the training-row count. It uses the earlier context cap, the pilot tokenizer '
             f'and the pilot row-length distribution. Shared corpus preparation and full-corpus validation are outside the estimate. '
             f'Admission requires a pilot at the final configuration and time for validation and hourly recovery under the {wall_hours}-hour route cap.'),
        table("Real-data pilot training and validation scores", ("Route", "Training targets", "Train mean NLL", "Validation targets",
              "Validation mean NLL", "Validation perplexity", "Validation token accuracy"), scores),
        note(f'The exported pilot models used the shared prompt “{pilot["prompt"]}” for greedy continuation.'),
        table("Recorded pilot generation", ("Route", "Generated tokens", "Wrapper wall (ms)", "Wrapper CPU (ms)",
              "Peak RSS (MiB)", "Continuation"), generation),
        details("Real-data pilot provenance", table("Pilot artifacts", ("Artifact", "SHA-256"), provenance, markup_cols=(1,))),
    ])


def render_tinystories_phases(phases, route_labels):
    if not phases:
        return ""
    rows, shares = [], []
    for row in phases:
        active = sum(row[f"{phase}_ns"] for phase in GROUP_PHASES)
        share = 100 * row["selection_collation_ns"] / active
        shares.append(share)
        rows.append((route_labels[row["route"]], row["groups"], decimal(row["setup_ns"] / NANOSECONDS),
                     *(decimal(row[f"{phase}_ns"] / NANOSECONDS) for phase in GROUP_PHASES),
                     f"{share:.4f}%", decimal(row["wall_ns"] / NANOSECONDS)))
    return "\n".join([
        table(f'Earlier full-width phase diagnostic at context {amount(phases[0]["context"])} and batch {phases[0]["batch_size"]}',
              ("Route", "Updates", "Setup (s)", "Selection and collation (s)", "Gradients phase (s)", "AdamW (s)",
               "Selection and collation share", "Trainer wall (s)"), rows),
        note("Setup includes fixture loading and model initialization. The gradients phase includes decoder forward, masked loss, backward, "
             f"gradient handling and finite checks. Selection and collation accounted for {min(shares):.4f}% to {max(shares):.4f}% of the "
             "summed disjoint update phases on the small resident fixture. Explaining CPU use on one million stories requires measurement "
             "of the real loader, queue waits and length buckets."),
    ])


def render_tinystories_optimization(trials, route_labels, full_rows, wall_hours):
    if not trials:
        return ""
    result = []
    for trial in trials:
        for row in trial["runs"]:
            rows_per_second = trial["rows"] * NANOSECONDS / row["train_wall_ns"]
            hours = full_rows / rows_per_second / 3600
            result.append((trial["label"], route_labels[row["route"]], f"{rows_per_second:.2f}", f"{hours:.2f}",
                           f'{row["train_cpu_ns"] / row["train_wall_ns"]:.2f}',
                           f'{row["peak_rss_bytes"] / MIB:,.1f}'))
    minimum_rate = full_rows / (wall_hours * 3600)
    return "\n".join([
        "<h3>Speed tuning on the same TinyStories pilot rows</h3>",
        table("Bounded one-epoch tuning runs", ("Configuration", "Route", "Rows/s", "Projected hours per pass",
              "Average CPU cores", "Peak RSS (MiB)"), result),
        note(f"The {wall_hours}-hour limit requires at least {minimum_rate:.2f} rows/s before full validation and "
             "hourly checkpoint overhead. The tuning pilots preserve every selected row and target. Estimates scale "
             "small-pilot process wall time to the full row count."),
    ])


def render_tinystories(data):
    archive, plan, cases, configs = (data[key] for key in ("archive", "plan", "cases", "configs"))
    dataset, settings = plan["dataset"], plan["training"]
    model = configs["exact"]["config"]["model"]
    quota_us, period_us = (int(value) for value in archive["cpu_quota"].split())
    wall_hours = settings["route_wall_limit_hours"]
    recovery_seconds = settings["restart_every_seconds"]
    route_labels = {"exact": ROUTES["exact"], "composed": ROUTES["composed-race"]}
    training_rows = [
        ("Corpus", f'{dataset["name"]} at {dataset["revision"]}'),
        ("Training sample", f'{amount(dataset["train_rows"])} stories in {dataset["row_order"]}'),
        ("Held-out partitions", dataset["validation_and_test"]),
        ("Tokenizer", f'{dataset["tokenizer"]}, {amount(model["vocab_size"])} tokens'),
        ("Shared decoder", f'{model["layers"]} layers, width {model["width"]}, {model["heads"]} query and {model["kv_heads"]} KV heads, '
                           f'FFN width {model["ffn_width"]}, {amount(settings["shared_trainable_parameters"])} trainable parameters'),
        ("Maximum context", f'{amount(model["max_positions"])} tokens'),
        ("Serial route order", " then ".join(route_labels[route] for route in settings["route_order"])),
        ("Attention and backend", "Learned PaperRatio P3/L3 and Exact, Flex FP32"),
        ("Launch status", plan["launch_status"]),
        ("Composed RACE logical workspace budget",
         f'{amount(configs["composed"]["config"]["execution"]["reference_budget_bytes"])} bytes'),
        ("CPU settings", f'{settings["rayon_threads"]} Rayon workers on {settings["effective_cpu_workers"]} effective CPUs'),
        ("Batch and prefetch candidates", f'{settings["batch_size_candidate"]} stories per batch, '
                                          f'{settings["accumulation_steps"]} accumulation step, '
                                          f'{settings["prefetched_batches_candidate"]} prefetched batches, '
                                          f'{settings["length_bucket_size_candidate"]}-window length buckets'),
        ("Optimizer and schedule", f'{settings["optimizer"]}, peak LR {settings["peak_lr"]}, '
                                   f'{settings["warmup_updates"]} warm-up updates, {settings["warmup_schedule"]}'),
        ("Seeds", ", ".join(f"{key} {value}" for key, value in settings["seeds"].items())),
        ("Epochs", f'{settings["initial_epochs_candidate"]} initially, up to {settings["max_epochs"]} common epochs'),
        ("Hard wall-time cap", f"{wall_hours} hours per route"),
        ("Recovery checkpoints", f"Every {amount(recovery_seconds)} seconds at a committed optimizer-update boundary"),
        ("Checkpoint selection", settings["checkpoint_selection"]),
    ]
    route_rows = [(route_labels[route], f'<a href="{escape(meta["path"])}">RunConfig JSON</a>',
                   f'<code>{meta["sha256"]}</code>') for route, meta in configs.items()]
    pairs = []
    for context, batch in sorted({(context, batch) for context, batch, _ in cases}):
        exact, race = (cases[context, batch, route] for route in route_labels)
        pairs.append((amount(context), batch, exact["optimizer_updates"],
                      *(speed(rates(row["supervised_targets"], row["wall_ns"], "TinyStories process wall")) for row in (exact, race)),
                      *(f'{row["cpu_ns"] / row["wall_ns"]:.2f}' for row in (exact, race)),
                      *(f'{row["peak_rss_bytes"] / MIB:,.1f}' for row in (exact, race)),
                      f'{exact["oom_events"]} / {race["oom_events"]}'))
    raw = [(f"{amount(context)} / {batch}", route_labels[route], row["optimizer_updates"], amount(row["supervised_targets"]),
            decimal(row["wall_ns"] / NANOSECONDS), decimal(row["cpu_ns"] / NANOSECONDS), amount(row["peak_rss_bytes"]),
            row.get("sampled_threads_peak", "—"), row.get("memory_limit_events", "—"),
            f'<code>{row["raw_summary_sha256"]}</code>') for (context, batch, route), row in sorted(cases.items())]
    build_rows = [(label, f'<code>{escape(archive[key])}</code>') for key, label in (
        ("binary_sha256", "Earlier fixture matrix release binary"),
        ("max_context_binary_sha256", "Planned-cap fixture release binary")) if key in archive]
    core_units = [row["cpu_ns"] / row["wall_ns"] for row in cases.values()]
    cap = dataset["context_max"]
    candidate = settings["batch_size_candidate"]
    fit_notes = []
    for context, batch, description in ((2048, 16, "Historical long-context shape"),
                                        (cap, candidate, "Planned-cap shape"), (2048, 2, "Earlier lower-batch shape")):
        if (context, batch, "exact") not in cases:
            fit_notes.append(f'{description} at {amount(context)} positions and batch {batch} is pending a bounded fixture result.')
            continue
        exact, race = (cases[context, batch, route] for route in route_labels)
        fit_notes.append(f'{description} at {amount(context)} positions and batch {batch} sampled '
                         f'{exact["peak_rss_bytes"] / MIB:,.1f} MiB for Exact and {race["peak_rss_bytes"] / MIB:,.1f} MiB for RACE. '
                         f'The respective cgroup OOM event counts were {exact["oom_events"]} and {race["oom_events"]}.')
    checkpoint_rows = [(row["label"], f'{row["validation_perplexity"]:.3f}', f'{row["test_perplexity"]:.3f}', pct(row["test_accuracy"]),
                        f'{row["unrestricted_correct"]}/{row["probes"]}', f'{row["restricted_correct"]}/{row["probes"]}',
                        f'<code>{row["model_manifest_sha256"]}</code>') for row in archive["inference"]]
    logging = plan["logging"]
    log_details = table("Planned records", ("When", "Fields"), [
        (f'Every {logging["update_interval"]} updates', " / ".join(logging["update_fields"])),
        ("Resource observations", " / ".join(logging["resource_fields"])),
        ("Checkpoint evaluation", " / ".join(logging["evaluation_fields"])),
        ("Local output root", logging["location"]),
    ])
    corpus = archive.get("prepared_corpus")
    corpus_info = ""
    if corpus:
        corpus_info = table("Audited prepared corpus", ("Split", "Stories", "Supervised targets", "Median width", "p95 width", "Maximum width"), [
            (name, amount(row["rows"]), amount(row["targets"]), amount(row["width_quantiles"]["p50"]),
             amount(row["width_quantiles"]["p95"]), amount(row["max_width"])) for name, row in corpus["splits"].items()
        ]) + note(f'Pinned source scan recorded {amount(sum(corpus["rejected_train_rows"].values()))} invalid training rows and excluded '
                  f'{amount(corpus["excluded_train_overlap"])} training rows that duplicate held-out text. '
                  'The shared bundle retains a million eligible training stories. Every retained story fits one window.', "tinystories")
    return "\n".join([
        '<p><a href="performance_analysis_plan.md#next-comparison-on-tinystories">Detailed comparison plan</a> · '
        '<a href="tinystories_comparison.yaml">Shared configuration manifest</a></p>',
        table("Planned matched training conditions", ("Control", "Setting"), training_rows),
        note(f'Completing all {amount(dataset["train_rows"])} training stories once within {wall_hours} hours requires at least '
             f'{dataset["train_rows"] / (wall_hours * 3600):.1f} rows/s before validation and checkpoint overhead.'),
        table("Pinned model configuration files", ("Route", "Configuration", "SHA-256"), route_rows, markup_cols=(1, 2)),
        details("Optimizer defaults and planned logs", metadata("AdamW defaults", settings["optimizer_defaults"]) + log_details),
        corpus_info,
        "<h3>Bounded CPU shape diagnostics</h3>",
        note(archive["evidence_scope"], "tinystories"),
        note(f'The release processes ran the routes serially with {archive["worker_count"]} Rayon workers. The CPU quota was '
             f'{amount(quota_us)} µs per {amount(period_us)} µs, and the cgroup memory limit was '
             f'{amount(archive["cgroup_memory_limit_bytes"])} bytes. Targets/s uses full subprocess wall time, including startup '
             'and checkpoint work. The rates are short-process diagnostics.'),
        table("Full-width fixture results per route and shape", ("Context", "Batch", "Updates per route", "Exact process targets/s", "RACE process targets/s",
              "Exact avg. cores", "RACE avg. cores", "Exact peak RSS (MiB)", "RACE peak RSS (MiB)",
              "OOM events Exact / RACE"), pairs),
        note(f'Average process CPU use ranged from {min(core_units):.2f} to {max(core_units):.2f} cores, calculated as process CPU seconds '
             'divided by wall seconds.'),
        *(note(text) for text in fit_notes),
        details("Diagnostic timing, target counts and provenance",
                table("Fixture build identities", ("Artifact", "SHA-256"), build_rows, markup_cols=(1,))
                + table("Per-process fixture records", ("Context / batch", "Route", "Updates", "Targets", "Wall (s)", "CPU (s)",
                        "Peak RSS (bytes)", "Peak sampled threads", "Memory-limit events", "Raw summary SHA-256"), raw, markup_cols=(9,))),
        render_tinystories_phases(archive.get("phase_diagnostics", []), route_labels),
        render_tinystories_pilot(archive.get("real_pilot"), route_labels, dataset["train_rows"], wall_hours),
        render_tinystories_optimization(archive.get("optimization_pilots", []), route_labels,
                                      dataset["train_rows"], wall_hours),
        "<h3>Saved checkpoint inference</h3>",
        note("These saved checkpoints use the historical synthetic data. Whole-vocabulary and four-value top-1 use the same probe prompts "
             "with different candidate sets. The learned variant is the working choice for the TinyStories language-model comparison."),
        table("Saved synthetic checkpoint rescoring", ("Checkpoint", "Validation perplexity", "Test perplexity", "Test token accuracy",
              "Whole-vocabulary top-1", "Four-value top-1", "Model manifest SHA-256"), checkpoint_rows, markup_cols=(6,)),
        details("Raw inference evidence identity",
                f'<p>Saved inference results SHA-256 <code>{escape(archive["inference_sha256"])}</code></p>')
        if archive.get("inference_sha256") else "",
        '<p><a href="checkpoint_inference.md">Full saved-checkpoint evidence, including decoded samples and the stopped campaign exports</a></p>',
        "<h3>Remaining readiness checks</h3>",
        "<ol>" + "".join(f"<li>{escape(check)}</li>" for check in plan["preflight"]) + "</ol>",
    ])


def validated_data(archives):
    return {
        "training": training(archives["train"]),
        "g03": training(archives["g03"]),
        "scan": scan(archives["scan"], archives["train"]),
        "fit": fit(archives["train"]),
        "cache": cache(archives["cache"]),
        "serving": serving(archives["serve"]),
        "quality": quality(archives["quality"]),
        "tinystories": tinystories_preflight(archives["tinystories"], archives["tinystories_plan"]),
    }


def sections(archives, data, plt):
    return {
        "summary": render_summary(),
        "conditions": render_conditions(archives),
        "training": render_training(plt, data["training"], data["g03"]),
        "scan": render_scan(plt, data["scan"]),
        "capacity": render_capacity(data["fit"], data["cache"]),
        "inference": render_inference(plt, data["cache"]),
        "serving": render_serving(plt, archives["serve"], data["serving"]),
        "quality": render_quality(plt, archives["quality"], data["quality"]),
        "capability": render_capability(archives),
        "tinystories": render_tinystories(data["tinystories"]),
    }


SECTION_NAMES = frozenset(("summary", "conditions", "training", "scan", "capacity", "inference",
                           "serving", "quality", "capability", "tinystories"))
MARKER = re.compile(r"<!-- (BEGIN|END) GENERATED ([a-z]+) -->")


def replace_sections(shell, generated):
    markers = list(MARKER.finditer(shell))
    seen = set()
    chunks = []
    cursor = 0
    require(len(markers) == 2 * len(SECTION_NAMES), "expected exactly one pair of markers per section")
    for start, end in zip(markers[::2], markers[1::2], strict=True):
        name = start[2]
        equal((start[1], end[1], end[2]), ("BEGIN", "END", name), "generated marker order")
        require(name in SECTION_NAMES, f"unknown generated marker {name}")
        require(name not in seen, f"duplicate generated marker {name}")
        seen.add(name)
        chunks.extend((shell[cursor:start.end()], "\n", generated[name], "\n"))
        cursor = end.start()
    equal(seen, SECTION_NAMES, "missing generated sections")
    chunks.append(shell[cursor:])
    return "".join(chunks)


CAMPAIGN_ROUTES = {"exact": "Burn Exact", "composed": "Composed RACE"}
CAMPAIGN_CASES = {256: ("T1", ("exact", "composed")), 1024: ("T2", ("exact", "composed"))}
CAMPAIGN_ORDER = [{"width": width, "route": route} for route in CAMPAIGN_ROUTES for width in CAMPAIGN_CASES]
WORK_PHASES = {"warmup": "Warm-up", "measured": "Measured", "continuation": "Continuation"}
GROUP_PHASES = {"selection_collation": "Selection and collation", "gradients": "Forward, loss and gradients",
                "optimizer": "AdamW update"}
MEMORY_STAGES = {"startup": "Startup", "after_warmup": "After warm-up", "cutoff": "Cutoff", "final": "Final"}
INVOCATIONS = {"training": "Timed training", "export": "Equal-work export",
               "cutoff_scoring": "Cutoff scoring", "equal_work_scoring": "Equal-work scoring"}
NANOSECONDS = 10**9


def campaign_integers(fields, keys, context):
    for key in keys:
        require(type(fields[key]) is int and fields[key] >= 0, f"{context}.{key}: expected a nonnegative integer")


def validate_campaign_run(run, width, campaign, dataset):
    context = f"width {width} {run['route']}"
    config, work, timing = (run[key] for key in ("config", "work", "timings"))
    equal(config["model"]["max_positions"], width, f"{context} model capacity")
    attention = config["attention"]
    if run["route"] == "exact":
        equal(attention["mode"], "exact", f"{context} attention mode")
    else:
        equal((attention["mode"], attention["beta"]["kind"]), ("race_paper_ratio", "learned"),
              f"{context} attention mode and scale")

    work_keys = ("groups", "windows", "input_count", "supervised_count", "scheduled_positions",
                 "padded_positions", "microbatch_count", "elapsed_ns")
    for phase in WORK_PHASES:
        part = work[phase]
        campaign_integers(part, work_keys, f"{context}.{phase}")
        require(part["groups"] == part["microbatch_count"] <= part["windows"] <= 2 * part["groups"]
                and part["windows"] * width * 7 // 8 <= part["supervised_count"] == part["input_count"] <= part["scheduled_positions"]
                and part["scheduled_positions"] == width * part["windows"]
                and part["padded_positions"] == part["scheduled_positions"] - part["input_count"]
                and (part["elapsed_ns"] > 0) == (part["groups"] > 0), f"{context}.{phase}: inconsistent work")
    measured = work["measured"]
    warmup = work["warmup"]
    elapsed = measured["elapsed_ns"]
    requested = campaign["requested_ns"]
    equal(warmup["groups"], campaign["warmup_groups"], f"{context} warm-up groups")
    campaign_integers(timing, ("prior_measured_ns", "cutoff_measured_ns", "overshoot_ns", "cutoff_step",
                               "cutoff_epoch", "p50_ns", "p95_ns", "process_wall_ns", "setup_ns",
                               "trace_io_ns", "artifact_io_ns"), context)
    campaign_integers(timing["total_phase_ns"], GROUP_PHASES, f"{context} measured group phases")
    require(timing["prior_measured_ns"] < requested <= elapsed == timing["cutoff_measured_ns"]
            and timing["overshoot_ns"] == elapsed - requested
            and timing["cutoff_step"] == warmup["groups"] + measured["groups"]
            and timing["cutoff_epoch"] > 0 and 0 < timing["p50_ns"] <= timing["p95_ns"] <= elapsed
            and sum(timing["total_phase_ns"][phase] for phase in GROUP_PHASES) == elapsed
            and timing["process_wall_ns"] >= sum(work[phase]["elapsed_ns"] for phase in WORK_PHASES)
            + sum(timing[key] for key in ("setup_ns", "trace_io_ns", "artifact_io_ns")),
            f"{context}: inconsistent measured cutoff or timing")
    snapshots = [run["memory"][stage] for stage in MEMORY_STAGES if run["memory"][stage] is not None]
    require(all(type(value) is int and value > 0 for value in snapshots), f"{context}: invalid process memory snapshots")
    if "max_observed" in run["memory"]:
        equal(run["memory"]["max_observed"], max(snapshots, default=None), f"{context} maximum observed process memory")

    trace_totals = (0, 0, 0)
    for point in run["trace_samples"]:
        interval = tuple(point[key] for key in ("interval_groups", "interval_elapsed_ns", "interval_targets"))
        require(all(type(value) is int and value > 0 for value in interval)
                and type(point["interval_nll_sum"]) in (int, float) and point["interval_nll_sum"] >= 0,
                f"{context}: invalid measured trace bucket")
        trace_totals = tuple(a + b for a, b in zip(trace_totals, interval, strict=True))
        equal(tuple(point[key] for key in ("groups", "elapsed_ns", "supervised_count")), trace_totals,
              f"{context} cumulative trace")
    equal(trace_totals, tuple(measured[key] for key in ("groups", "elapsed_ns", "supervised_count")),
          f"{context} complete measured trace")

    progress = run["checkpoint"]["progress"]
    epoch = campaign["equal_work_epoch"]
    train = dataset["splits"]["train"]
    batch = progress["options"]["step"]["batch_size"]
    require(type(batch) is int and batch == 2, f"{context}: expected batch two")
    groups_per_epoch = math.ceil(train["windows"] / batch)
    groups = epoch * groups_per_epoch
    equal((progress["completed_epochs"], progress["optimizer_steps"], progress["schedule_step"],
           progress["trained_windows"], progress["trained_input_count"], progress["trained_supervised_count"],
           progress["trained_microbatches"], progress["window_width"], progress["manifest_sha256"],
           progress["tokenizer_sha256"]),
          (epoch, groups, groups, epoch * train["windows"], epoch * train["targets"], epoch * train["targets"],
           groups, width, dataset["manifest_sha256"], dataset["tokenizer_sha256"]), f"{context} common checkpoint")
    for key, value in campaign["seed"].items():
        equal(progress["options"]["step"][key], value, f"{context} {key}")
    equal(timing["cutoff_epoch"], math.ceil(timing["cutoff_step"] / groups_per_epoch), f"{context} cutoff epoch")
    equal(sum(work[phase]["groups"] for phase in WORK_PHASES), max(epoch, timing["cutoff_epoch"]) * groups_per_epoch,
          f"{context} completed run groups")

    for boundary in ("cutoff", "equal_work"):
        for split in ("validation", "test"):
            score = run["quality"][boundary]["splits"][split]
            targets = dataset["splits"][split]["targets"]
            campaign_integers(score, ("supervised_count", "correct_count", "batch_count"), f"{context} {boundary} {split}")
            require(score["supervised_count"] == targets and score["batch_count"] == math.ceil(dataset["splits"][split]["windows"] / batch)
                    and score["nll_sum"] >= 0 and score["correct_count"] <= targets, f"{context} {boundary} {split}: invalid score totals")
            close(score["mean_nll"], score["nll_sum"] / targets, f"{context} {boundary} {split} mean NLL")
            close(score["perplexity"], math.exp(score["mean_nll"]), f"{context} {boundary} {split} perplexity")
            close(score["accuracy"], score["correct_count"] / targets, f"{context} {boundary} {split} accuracy")
    provenance = run["provenance"]
    positive(provenance["initial_shared_tensor_count"], f"{context} common initialization tensors")
    equal(provenance["initial_shared_parameter_count"], 74_048, f"{context} shared model parameters")
    route_parameters = (provenance["initial_route_trainable_parameter_count"],
                        provenance["initial_route_frozen_parameter_count"])
    equal(route_parameters, (0, 0) if run["route"] == "exact" else (2, 288), f"{context} attention parameters")
    for name in INVOCATIONS:
        invocation = provenance["invocations"][name]
        argv = invocation["argv"]
        require(isinstance(argv, list) and argv and all(isinstance(arg, str) for arg in argv),
                f"{context} {name}: invalid command")
        positive(invocation["wall_ns"], f"{context} {name} process wall")
    equal(timing["process_wall_ns"], provenance["invocations"]["training"]["wall_ns"], f"{context} training wall time")


def validate_campaign(campaign):
    campaign_integers(campaign, ("schema_version", "requested_ns", "warmup_groups", "equal_work_epoch"), "campaign")
    equal(campaign["schema_version"], 1, "campaign schema version")
    mode = campaign["mode"]
    requested = campaign["requested_ns"]
    require((mode == "scored" and requested >= 3600 * NANOSECONDS)
            or (mode == "smoke" and 0 < requested < 3600 * NANOSECONDS), "campaign mode and duration disagree")
    positive(campaign["equal_work_epoch"], "campaign equal-work epoch")
    equal(campaign["warmup_groups"], 2, "campaign warm-up groups")
    equal(set(campaign["seed"]), {"data_seed", "weight_seed", "plane_seed"}, "campaign seeds")
    campaign_integers(campaign["seed"], campaign["seed"], "campaign seeds")
    environment = campaign["environment"]
    equal((environment["backend"], environment["dtype"], environment["profile"]), ("flex", "f32", "release"),
          "campaign backend, dtype and profile")
    validate_metadata(campaign, "campaign")
    cases = campaign["cases"]
    equal([case["width"] for case in cases], list(CAMPAIGN_CASES), "campaign widths")
    equal(campaign["execution_order"], CAMPAIGN_ORDER, "declared baseline-first execution order")
    starts = {}
    for case in cases:
        width = case["width"]
        dataset = case["dataset"]
        for split in ("train", "validation", "test"):
            part = dataset["splits"][split]
            campaign_integers(part, ("windows", "targets"), f"width {width} {split}")
            require(part["windows"] > 0 and part["windows"] * width * 7 // 8 <= part["targets"] <= part["windows"] * width,
                    f"width {width} {split}: invalid prepared split totals")
        runs = case["runs"]
        equal(tuple(run["route"] for run in runs), CAMPAIGN_CASES[width][1], f"width {width} route order")
        for run in runs:
            validate_campaign_run(run, width, campaign, dataset)
            timestamp = run["provenance"]["invocations"]["training"]["started_utc"]
            starts[width, run["route"]] = datetime.fromisoformat(timestamp)
            require(starts[width, run["route"]].utcoffset() is not None, "Training start must record its timezone")
        first, second = runs
        equal(first["config"]["model"], second["config"]["model"], f"width {width} paired decoder geometry")
        execution = [{key: value for key, value in run["config"]["execution"].items() if key != "reference_budget_bytes"}
                     for run in runs]
        equal(execution[0], execution[1], f"width {width} paired execution settings")
        source_matches(first["provenance"], second["provenance"],
                       ("initial_shared_weights_sha256", "initial_shared_tensor_count", "initial_shared_parameter_count"),
                       f"width {width} paired initialization")
        source_matches(first["checkpoint"], second["checkpoint"], ("progress", "ordered_work_sha256"),
                       f"width {width} paired ordered work")
        for key in ("groups", "windows", "input_count", "supervised_count", "scheduled_positions", "padded_positions", "microbatch_count"):
            equal(first["work"]["warmup"][key], second["work"]["warmup"][key], f"width {width} paired warm-up {key}")
    observed = sorted(starts, key=starts.__getitem__)
    equal(len(set(starts.values())), len(starts), "unique training start times")
    equal(observed, [(item["width"], item["route"]) for item in CAMPAIGN_ORDER], "observed baseline-first execution order")


def campaign_chart(chart_id, title, unit, series, *, axis="minutes"):
    """Render independently sampled, linear time series as an inline SVG."""
    xmax = max(x for points in series.values() for x, _ in points)
    ymax = max(y for points in series.values() for _, y in points)
    ymax = ymax * 1.05 if ymax else 1
    left, top, width, height = 80, 28, 510, 195
    bottom, right = top + height, left + width
    x_label, x_description = {
        "minutes": ("Measured minutes after warm-up", "measured minutes"),
        "epoch": ("Completed epoch", "completed epoch"),
        "update": ("Committed optimizer updates", "committed optimizer update"),
    }[axis]
    svg = [f'<svg viewBox="0 0 620 302" role="img" aria-labelledby="{chart_id}-title" '
           f'aria-describedby="{chart_id}-description">',
           f'<title id="{chart_id}-title">{escape(title)}</title>',
           f'<desc id="{chart_id}-description">{escape(unit)} by {x_description}. Exact values follow in the trace table.</desc>',
           f'<text x="{left}" y="17">{escape(unit)}</text>']
    for tick in range(5):
        fraction = tick / 4
        y, x = bottom - height * fraction, left + width * fraction
        svg.append(f'<path class="gridline" d="M {left} {y} H {right}"/>')
        svg.append(f'<text x="{left - 9}" y="{y + 4}" text-anchor="end">{ymax * fraction:.3g}</text>')
        if axis != "epoch":
            svg.append(f'<path class="axis" d="M {x} {bottom} v 5"/>')
            svg.append(f'<text x="{x}" y="{bottom + 21}" text-anchor="middle">{xmax * fraction:.3g}</text>')
    if axis == "epoch":
        for epoch in range(1, xmax + 1):
            x = left + width * epoch / xmax
            svg.append(f'<path class="axis" d="M {x} {bottom} v 5"/>')
            svg.append(f'<text x="{x}" y="{bottom + 21}" text-anchor="middle">{epoch}</text>')
    svg.append(f'<path class="axis" d="M {left} {top} V {bottom} H {right}"/>')
    svg.append(f'<text x="{(left + right) / 2}" y="{bottom + 43}" text-anchor="middle">{x_label}</text>')
    markers = []
    for index, (label, points) in enumerate(series.items()):
        color = COLORS[index]
        dash = ' stroke-dasharray="6 4"' if index else ""
        coordinates = [(left + x / xmax * width, bottom - y / ymax * height) for x, y in points]
        line = " ".join(f"{x:.2f},{y:.2f}" for x, y in coordinates)
        svg.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2"{dash}/>')
        markers.extend(campaign_marker(x, y, color, index) for x, y in coordinates)
        x = left + index * 185
        svg.append(f'<path d="M {x} 287 h 24" stroke="{color}" stroke-width="2"{dash}/>')
        svg.append(campaign_marker(x + 12, 287, color, index))
        svg.append(f'<text x="{x + 32}" y="291">{escape(label)}</text>')
    svg.extend(markers)
    svg.append("</svg>")
    return '<figure class="chart">' + "\n".join(svg) + f"<figcaption>{escape(title)}</figcaption></figure>"


def campaign_marker(x, y, color, second):
    if second:
        return f'<rect x="{x - 4:.2f}" y="{y - 4:.2f}" width="8" height="8" fill="none" stroke="{color}"/>'
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.3" fill="{color}"/>'


def campaign_section(anchor, title, body):
    return f'<section id="{anchor}"><h2>{escape(title)}</h2>\n{body}\n</section>'


def campaign_conditions(campaign):
    environment = campaign["environment"]
    runtime_fields = {"revision": "Source revision", "lock_sha256": "Cargo.lock SHA-256", "binary_sha256": "Executable SHA-256",
                      "evaluator_sha256": "Evaluator SHA-256", "profile": "Build profile", "features": "Build features",
                      "backend": "Backend", "dtype": "Dtype", "system": "Operating system", "cpu_model": "CPU model",
                      "worker_count": "Worker count", "cpu_affinity": "CPU affinity", "cpu_quota": "CPU quota",
                      "memory_limit": "Memory limit"}
    platform_fields = {"os": "OS", "kernel": "Kernel", "architecture": "Architecture", "python": "Python",
                       "libc": "C library", "virtualization": "Virtualization", "toolchain": "Toolchain",
                       "clock": "Monotonic clock", "clock_resolution_seconds": "Monotonic clock resolution (s)"}
    hardware_fields = {"logical_cpus": "Logical CPUs", "online_cpus": "Online CPUs", "physical_core_count": "Physical cores in affinity set",
                       "cpu_flags": "CPU flags", "numa_nodes": "NUMA nodes", "cgroup_limits": "Cgroup limits",
                       "ram_bytes": "RAM (bytes)", "swap_bytes": "Swap (bytes)", "scratch_fs_bytes": "Scratch storage (bytes)"}

    def settings(fields, entries):
        return [(label, campaign_value(entries.get(key))) for key, label in fields.items()]

    return "\n".join([
        table("Source, build and runtime", ("Setting", "Recorded value"),
              settings(runtime_fields, environment)),
        table("Platform details", ("Setting", "Recorded value"), settings(platform_fields, environment.get("platform") or {})),
        table("Hardware and operating limits", ("Setting", "Recorded value"), settings(hardware_fields, environment.get("hardware") or {})),
        note("A dash marks an unavailable value. Host CPU and memory inventories describe the platform. Affinity, quota, "
             "worker count and cgroup limits describe the recorded workload allocation."),
        metadata("Locked release build provenance", environment["build"]) if environment.get("build") else "",
        table("Campaign settings", ("Setting", "Recorded value"), [
            ("Start (UTC)", campaign["started_utc"]), ("Completion (UTC)", campaign["completed_utc"]),
            ("Measured seconds requested per route and case", decimal(campaign["requested_ns"] / NANOSECONDS)),
            ("Committed warm-up groups per route", campaign["warmup_groups"]),
            ("Common completed epoch", campaign["equal_work_epoch"]),
            ("Data order seed", campaign["seed"]["data_seed"]), ("Weight seed", campaign["seed"]["weight_seed"]),
            ("RACE plane seed", campaign["seed"]["plane_seed"]),
        ]),
        table("Training process order", ("Position", "Case", "Route"), [
            (index, f"{CAMPAIGN_CASES[item['width']][0]} ({item['width']:,} positions)", CAMPAIGN_ROUTES[item["route"]])
            for index, item in enumerate(campaign["execution_order"], 1)
        ]),
        note("Each process trains a Flex FP32 decoder on deterministic prepared synthetic data with right padding. "
             "Burn Exact uses masked exact softmax through the Flex autodiff decomposition in the same decoder. "
             "Composed RACE uses learned PaperRatio. Both Burn baselines run first. "
             "Width 1,024 is the longer initial training context. Compare routes within each case and consider time-order drift."),
    ])


def campaign_value(value):
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def campaign_findings(campaign):
    rows = []
    for case in campaign["cases"]:
        width = case["width"]
        routes = {run["route"]: run for run in case["runs"]}
        exact, race = (routes[key] for key in CAMPAIGN_ROUTES)
        ex, ra = (run["work"]["measured"] for run in (exact, race))
        rate_ratio = rates(ra["supervised_count"], ra["elapsed_ns"], "RACE active rate") / rates(
            ex["supervised_count"], ex["elapsed_ns"], "Exact active rate")
        p50_ratio = exact["timings"]["p50_ns"] / race["timings"]["p50_ns"]
        difference = race["quality"]["equal_work"]["splits"]["test"]["mean_nll"] - exact["quality"]["equal_work"]["splits"]["test"]["mean_nll"]
        rows.append((f"{CAMPAIGN_CASES[width][0]} · {width}", speed(rate_ratio), speed(p50_ratio), f"{difference:+.6f}"))
    return "\n".join([
        table("Observed paired comparisons", ("Case and width", "Active targets/s RACE ÷ Exact (×)",
              "Update p50 Exact ÷ RACE (×)", "Equal-work test mean NLL RACE − Exact"), rows),
        note("Ratios above 1 favor composed RACE. A positive mean NLL difference favors Burn Exact. "
             "Both measured latency and throughput use successful optimizer groups after warm-up. Equal-work test scores "
             "use the common ordered work prefix and exclude differences in number of updates at the measured cutoff."),
    ])


def campaign_provenance(run):
    provenance = run["provenance"]
    checkpoint = run["checkpoint"]
    identities = [
        ("Common initial weights SHA-256", provenance["initial_shared_weights_sha256"]),
        ("Common initialized tensor count", provenance["initial_shared_tensor_count"]),
        ("Raw update-group trace SHA-256", provenance["groups_sha256"]),
        ("Training summary SHA-256", provenance["summary_sha256"]),
        ("Common ordered training-work SHA-256", checkpoint["ordered_work_sha256"]),
        ("Equal-work checkpoint manifest SHA-256", checkpoint["manifest_sha256"]),
        ("Cutoff model export manifest SHA-256", run["quality"]["cutoff"]["model_manifest_sha256"]),
        ("Equal-work model export manifest SHA-256", run["quality"]["equal_work"]["model_manifest_sha256"]),
    ]
    return details(CAMPAIGN_ROUTES[run["route"]] + " configuration, commands and provenance", "\n".join([
        metadata("Resolved model, attention and execution configuration", run["config"]),
        metadata("Equal-work checkpoint progress and optimizer settings", checkpoint["progress"]),
        table("Run and artifact identities", ("Identity", "Recorded value"), identities),
        campaign_commands((label, provenance["invocations"][key]) for key, label in INVOCATIONS.items()),
    ]))


def campaign_commands(invocations):
    rows = [(label, invocation["started_utc"], decimal(invocation["wall_ns"] / NANOSECONDS),
             invocation["stdout_sha256"], invocation["stderr_sha256"],
             '<code>' + escape(json.dumps(invocation["argv"], ensure_ascii=False)) + '</code>')
            for label, invocation in invocations]
    return table("Executed commands and receipts", ("Operation", "Start (UTC)", "Process wall (s)",
                 "Standard output SHA-256", "Standard error SHA-256", "Command argv (JSON)"), rows, markup_cols=(5,))


def campaign_resources(case):
    cpu_rows, activity_rows, sampled_rows, cgroup_rows = [], [], [], []
    preparation = case["dataset"].get("preparation")
    commands = [("Both routes", "Prepare data", preparation)] if preparation else []
    commands.extend((CAMPAIGN_ROUTES[run["route"]], name, run["provenance"]["invocations"][key])
                    for run in case["runs"] for key, name in INVOCATIONS.items())
    for route, name, invocation in commands:
        resources = invocation.get("resources") or {}
        cpu = [decimal(resources[key] / NANOSECONDS) if resources.get(key) is not None else "—"
               for key in ("user_cpu_ns", "system_cpu_ns")]
        cpu_rows.append((route, name, decimal(invocation["wall_ns"] / NANOSECONDS), *cpu))
        activity_rows.append((route, name, *(campaign_value(resources.get(field)) for field in (
            "minor_faults", "major_faults", "voluntary_switches", "involuntary_switches", "block_reads", "block_writes"))))
        sampled_rows.append((route, name, *(campaign_value(resources.get(field)) for field in (
            "sample_count", "sampled_rss_peak_bytes", "sampled_threads_peak", "sample_file_sha256"))))
        cgroup_rows.append((route, name, campaign_value(resources.get("cgroup_cpu_delta")),
                            campaign_value(resources.get("cgroup_memory_delta"))))
    return details("Per-command resource activity", "\n".join([
        table("Command wall time and process CPU time", ("Route", "Command", "Wall (s)", "User CPU (s)", "System CPU (s)"), cpu_rows),
        note("Each row describes the full command. Training wall includes warm-up, measured and continuation work plus setup and I/O. "
             "The group timing table describes spans inside that wall interval. User plus system CPU time can exceed elapsed wall time "
             "when threads run in parallel."),
        table("Process activity counters", ("Route", "Command", "Minor faults", "Major faults", "Voluntary switches",
              "Involuntary switches", "Block inputs (operations)", "Block outputs (operations)"), activity_rows),
        table("Sampled command resource peaks", ("Route", "Command", "Samples", "Peak sampled RSS (bytes)", "Peak sampled threads",
              "Sample file SHA-256"), sampled_rows),
        note("Sampled RSS and thread peaks describe observations at sampling times. Short commands can have few or zero samples. "
             "The cumulative process high-water values in the training table use a separate measurement."),
        table("Shared Linux cgroup counter changes during commands", ("Route", "Command", "CPU counters", "Memory events"), cgroup_rows),
        note("Cgroup deltas are shared with other processes in the same cgroup. CPU keys ending in _usec report microseconds. "
             "Throttling, memory events and other changes can reflect neighboring work. A dash marks unavailable telemetry."),
    ]))


def campaign_timing(case):
    work_rows, cutoff_rows, phase_rows, memory_rows = [], [], [], []
    for run in case["runs"]:
        name = CAMPAIGN_ROUTES[run["route"]]
        timing = run["timings"]
        measured = run["work"]["measured"]
        elapsed = measured["elapsed_ns"]
        wall = timing["process_wall_ns"]
        all_targets = sum(run["work"][key]["supervised_count"] for key in WORK_PHASES)
        for key, phase in WORK_PHASES.items():
            work = run["work"][key]
            work_rows.append((name, phase, *(amount(work[field]) for field in (
                "groups", "windows", "microbatch_count", "input_count", "supervised_count", "scheduled_positions", "padded_positions")),
                decimal(work["elapsed_ns"] / NANOSECONDS)))
        cutoff_rows.append((name, amount(timing["cutoff_step"]), amount(timing["cutoff_epoch"]),
                            decimal(timing["prior_measured_ns"] / NANOSECONDS), decimal(elapsed / NANOSECONDS),
                            decimal(timing["overshoot_ns"] / NANOSECONDS), amount(measured["groups"]),
                            decimal(timing["p50_ns"] / 1e6), decimal(timing["p95_ns"] / 1e6),
                            speed(rates(measured["supervised_count"], elapsed, name)), speed(rates(measured["groups"], elapsed, name)),
                            decimal(wall / NANOSECONDS), speed(rates(all_targets, wall, name))))
        for key, label in GROUP_PHASES.items():
            ns = timing["total_phase_ns"][key]
            phase_rows.append((name, label, decimal(ns / NANOSECONDS), pct(ns / elapsed)))
        for key, label in (("setup_ns", "Setup"), ("trace_io_ns", "Trace I/O"), ("artifact_io_ns", "Artifact I/O")):
            phase_rows.append((name, label, decimal(timing[key] / NANOSECONDS), "—"))
        for key, stage in MEMORY_STAGES.items():
            value = run["memory"][key]
            memory_rows.append((name, stage, amount(value) if value is not None else "—",
                                speed(value / MIB) if value is not None else "—"))
        maximum = max((run["memory"][key] for key in MEMORY_STAGES if run["memory"][key] is not None), default=None)
        memory_rows.append((name, "Maximum observed", amount(maximum) if maximum is not None else "—",
                            speed(maximum / MIB) if maximum is not None else "—"))
    return "\n".join([
        table("Successful update-group work by phase", ("Route", "Phase", "Groups", "Windows", "Microbatches", "Input tokens",
              "Supervised targets", "Scheduled positions", "Padded positions", "Group time (s)"), work_rows),
        table("Measured cutoff, update latency and throughput", ("Route", "Committed step at cutoff", "Epoch at cutoff",
              "Prior active time (s)", "Cutoff active time (s)", "Overrun (s)", "Latency samples", "p50 (ms)", "p95 (ms)",
              "Active targets/s", "Active groups/s", "Training process wall (s)", "Training process targets/s"), cutoff_rows),
        note("The cutoff is the first successful group to meet the requested measured duration. Update percentiles use nearest rank. "
             "Active rates use measured work and summed measured group time. Training process throughput uses all committed training targets "
             "and the duration of the complete training command. Warm-up updates remain in the model, optimizer and data cursor. "
             "Continuation finishes the active epoch and reaches the common checkpoint when it is later. Export and held-out scoring run as separate commands."),
        table("Stage timings", ("Route", "Stage", "Time (s)", "Share of measured group time"), phase_rows),
        note("Selection and collation, model and gradient work, and AdamW are disjoint spans inside measured groups. The gradient stage "
             "includes decoder forward, loss, backward, gradient collection, finite checks and accumulation. Setup and trace and artifact "
             "output are run-level spans included in command wall. The table shows each scope separately."),
        table("Approximate Linux training process VmHWM readings", ("Route", "Snapshot", "Bytes", "MiB"), memory_rows),
        note("Linux VmHWM estimates process-lifetime resident-memory high water. Each reading can reflect earlier stages and accounts "
             "for the process as a whole. Kernel readings can vary between snapshots, so the maximum observed is the largest captured value. "
             "A dash marks an unavailable reading. "
             "The configured RACE logical reference workspace budget is recorded separately in the execution configuration."),
    ])


def campaign_progress(case):
    loss, throughput, rows = {}, {}, []
    for run in sorted(case["runs"], key=lambda run: run["route"] != "exact"):
        name = CAMPAIGN_ROUTES[run["route"]]
        loss[name], throughput[name] = [], []
        for point in run["trace_samples"]:
            x = point["elapsed_ns"] / (60 * NANOSECONDS)
            nll = point["interval_nll_sum"] / point["interval_targets"]
            rate = rates(point["interval_targets"], point["interval_elapsed_ns"], name)
            loss[name].append((x, nll))
            throughput[name].append((x, rate))
            rows.append((name, decimal(x), amount(point["groups"]), amount(point["supervised_count"]),
                         amount(point["interval_groups"]), decimal(point["interval_elapsed_ns"] / NANOSECONDS),
                         amount(point["interval_targets"]), decimal(nll), speed(rate)))
    name = CAMPAIGN_CASES[case["width"]][0]
    return "\n".join([
        note("Each point is the end of a measured bucket. Loss uses the bucket's token-weighted training NLL. Throughput divides "
             "its supervised targets by its completed group time. Points at similar times can represent different amounts of work. "
             "An open square and a filled circle can share the same position when series coincide."),
        grid(campaign_chart(f"{name}-loss", f"{name} training loss during measurement", "Mean training NLL", loss),
             campaign_chart(f"{name}-throughput", f"{name} throughput during measurement", "Supervised targets/s", throughput)),
        details("Measured progress values", table("Measured buckets plotted above", ("Route", "Measured minutes", "Cumulative groups",
                "Cumulative targets", "Bucket groups", "Bucket seconds", "Bucket targets", "Bucket mean NLL", "Bucket targets/s"), rows)),
    ])


def campaign_quality(case):
    sections = []
    for boundary, title in (("cutoff", "Fixed-time cutoff model"), ("equal_work", "Common ordered-work checkpoint")):
        budgets, scores = [], []
        for run in case["runs"]:
            name = CAMPAIGN_ROUTES[run["route"]]
            if boundary == "cutoff":
                work = [run["work"][phase] for phase in ("warmup", "measured")]
                budgets.append((name, run["timings"]["cutoff_epoch"], amount(run["timings"]["cutoff_step"]),
                                amount(sum(part["windows"] for part in work)), amount(sum(part["supervised_count"] for part in work))))
            else:
                progress = run["checkpoint"]["progress"]
                budgets.append((name, progress["completed_epochs"], amount(progress["optimizer_steps"]),
                                amount(progress["trained_windows"]), amount(progress["trained_supervised_count"])))
            for split in ("validation", "test"):
                score = run["quality"][boundary]["splits"][split]
                scores.append((name, split.capitalize(), amount(score["batch_count"]), amount(score["supervised_count"]),
                               decimal(score["nll_sum"]), decimal(score["mean_nll"]), decimal(score["perplexity"]),
                               amount(score["correct_count"]), pct(score["accuracy"])))
        sections.append(f"<h4>{title}</h4>" + table(f"{title} training budget including warm-up",
                        ("Route", "Epoch", "Committed groups", "Windows", "Supervised targets"), budgets)
                        + table(f"{title} teacher-forced held-out scores", ("Route", "Split", "Batches", "Targets", "NLL sum",
                                "Mean NLL", "Perplexity", "Correct targets", "Accuracy"), scores))
    return "\n".join([note("At the measured cutoff the routes can have completed different amounts of training. The equal-work comparison "
                           "uses the verified shared order, group boundaries and target counts at a common completed epoch. Both compare "
                           "token-weighted validation and test scores on the same held-out splits within the case."), *sections])


def campaign_case(case):
    width = case["width"]
    name, _ = CAMPAIGN_CASES[width]
    dataset = case["dataset"]
    preparation = dataset.get("preparation")
    model = case["runs"][0]["config"]["model"]
    race = next(run["config"] for run in case["runs"] if run["route"] == "composed")
    return campaign_section(name, f"{name} · Width {width}", "\n".join([
        note("Burn Exact runs before composed RACE at this width."),
        table("Fixed model size and route-specific parameters", ("Route", "Shared trainable", "Extra trainable", "Frozen planes"), [
            (CAMPAIGN_ROUTES[run["route"]], amount(run["provenance"]["initial_shared_parameter_count"]),
             amount(run["provenance"]["initial_route_trainable_parameter_count"]),
             amount(run["provenance"]["initial_route_frozen_parameter_count"])) for run in case["runs"]
        ]),
        table("Case shape and attention settings", ("Setting", "Recorded value"), [
            ("Context capacity", model["max_positions"]), ("Layers", model["layers"]), ("Decoder width", model["width"]),
            ("Query / K/V heads", f'{model["heads"]} / {model["kv_heads"]}'), ("Head width", model["head_dim"]),
            ("FFN width", model["ffn_width"]), ("Vocabulary size", model["vocab_size"]),
            ("Rotary width / base", f'{model["rotary_dim"]} / {model["rotary_base"]}'),
            ("Composed RACE tables / planes per table", f'{race["attention"]["tables"]} / {race["attention"]["planes_per_table"]}'),
            ("Composed RACE logical workspace limit (bytes)", amount(race["execution"]["reference_budget_bytes"])),
        ]),
        table("Prepared split identities", ("Split", "Windows", "Supervised targets", "SHA-256"),
              [(name.capitalize(), amount(split["windows"]), amount(split["targets"]), split["sha256"])
               for name, split in ((key, dataset["splits"][key]) for key in ("train", "validation", "test"))]),
        table("Prepared dataset identities", ("Artifact", "SHA-256"), [
            ("Prepared manifest", dataset["manifest_sha256"]), ("Tokenizer", dataset["tokenizer_sha256"]),
            ("Source corpus", dataset["source_sha256"]),
        ]),
        details("Data preparation command", campaign_commands((("Prepare data", preparation),))) if preparation else "",
        *(campaign_provenance(run) for run in case["runs"]),
        "<h3>Training timing and memory</h3>", campaign_timing(case),
        campaign_resources(case),
        "<h3>Training progress</h3>", campaign_progress(case),
        "<h3>Held-out model quality</h3>", campaign_quality(case),
    ]))


CAMPAIGN_CSS = """
:root { color-scheme: light; font: 100%/1.5 system-ui, sans-serif; color: #202e39; background: #f5f7f9; }
body { max-width: 78rem; margin: 0 auto; padding: 1.5rem clamp(0.75rem, 3vw, 2.5rem); }
header, section { padding: clamp(0.8rem, 3vw, 1.6rem); margin: 0 0 1.1rem; background: #fff; border: 1px solid #d2dbe2; border-radius: 0.45rem; }
h1, h2, h3, h4 { color: #18364e; line-height: 1.18; }
h1, h2 { margin-top: 0; } h3 { margin-top: 1.75rem; }
a { color: #164d85; } nav ul { display: flex; flex-wrap: wrap; gap: 0.5rem 1.5rem; padding-left: 1.2rem; }
caption { color: #18364e; font-weight: 650; text-align: left; padding: 0.35rem 0; }
.table-wrap { overflow-x: auto; margin: 0.6rem 0 1.25rem; }
table { width: 100%; border-collapse: collapse; text-align: left; font-size: 0.875rem; font-variant-numeric: tabular-nums; }
th, td { padding: 0.42rem 0.58rem; border-bottom: 1px solid #dbe3e9; vertical-align: top; overflow-wrap: anywhere; }
thead { background: #e8eff5; } tbody tr:nth-child(even) { background: #f5f8fa; }
summary { cursor: pointer; font-weight: 650; color: #18364e; } details { margin: 0.7rem 0; padding-left: 0.7rem; border-left: 2px solid #c9d8e4; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; }
.chart-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 27rem), 1fr)); gap: 0.8rem; }
.chart { margin: 0; border: 1px solid #dbe3e9; padding: 0.6rem; }
.chart svg { width: 100%; height: auto; display: block; fill: #243746; font-size: 13px; }
.chart .gridline { stroke: #dee4e8; } .chart .axis { stroke: #607080; fill: none; }
figcaption { font-weight: 650; text-align: center; }
@media print {
  :root { font-size: 9pt; background: #fff; } body { padding: 0; }
  header, section { border: 0; padding: 0; } figure, tr { break-inside: avoid; }
  table { font-size: 7pt; table-layout: fixed; } th, td { padding: 0.2rem; }
}
"""


def render_campaign(campaign, analysis=""):
    validate_campaign(campaign)
    smoke = campaign["mode"] == "smoke"
    title = "RACE Flex training campaign" + (" · Functional smoke" if smoke else " · Scored runs")
    scope = ("This bounded smoke exercises the paired measurement, artifact and scoring pipeline. "
             "Its timing and quality values describe these short runs. The one-hour comparison requires independently scored runs."
             if smoke else "Each shown route and case met its independently requested measured duration. "
             "These timings and quality scores describe the recorded Flex FP32 CPU runs.")
    anchors = [("findings", "Findings"), ("conditions", "Experiment conditions"),
               *((name, f"{name} width {width}") for width, (name, _) in CAMPAIGN_CASES.items())]
    if analysis:
        anchors.append(("analysis", "Authored analysis"))
    anchors.append(("limits", "Scope and next steps"))
    nav = "".join(f'<li><a href="#{anchor}">{escape(label)}</a></li>' for anchor, label in anchors)
    next_step = ("Review these functional results and arrange the four declared one-hour runs after workload and hardware notice. "
                 "Use the resulting matched runs to assess throughput and quality." if smoke else
                 "Repeat both route orders independently at each width to quantify process and order variation. "
                 "Use the stage breakdown to pick profiling targets and extend the comparison to longer contexts and a representative corpus.")
    limits = "\n".join([
        note("Each shape-route cell contains one process and one seed, so percentiles describe within-process updates. "
             "Successive updates share model state and training data. Between-process uncertainty, instrumentation overhead and time to "
             "a predeclared quality target remain unmeasured. Held-out scores cover synthetic teacher-forced next-token prediction."),
        note(next_step),
    ])
    return "\n".join([
        '<!doctype html>', '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{escape(title)}</title><style>{CAMPAIGN_CSS}</style></head><body>",
        f'<header><h1>{escape(title)}</h1>{note(scope)}<nav aria-label="On this page"><ul>{nav}</ul></nav></header>',
        "<main>", campaign_section("findings", "Findings", campaign_findings(campaign)),
        campaign_section("conditions", "Experiment conditions", campaign_conditions(campaign)),
        *(campaign_case(case) for case in campaign["cases"]),
        campaign_section("analysis", "Authored analysis", analysis) if analysis else "",
        campaign_section("limits", "Scope and next steps", limits), "</main></body></html>", "",
    ])


TINYSTORIES_ROUTES = {"composed": ROUTES["composed-race"], "exact": ROUTES["exact"]}


def tinystories_result_score(score, split, batch, context):
    campaign_integers(score, ("supervised_count", "correct_count", "batch_count"), context)
    targets = split["targets"]
    require(0 <= score["correct_count"] <= score["supervised_count"] == targets
            and score["batch_count"] == math.ceil(split["windows"] / batch) and score["nll_sum"] >= 0
            and score["perplexity"] >= 1, f"{context}: score denominators or values differ")
    close(score["mean_nll"], score["nll_sum"] / targets, f"{context} mean NLL")
    close(math.log(score["perplexity"]), score["mean_nll"], f"{context} perplexity")
    close(score["accuracy"], score["correct_count"] / targets, f"{context} accuracy")


def validate_tinystories_result(result):
    validate_metadata(result, "TinyStories result")
    equal((result["schema_version"], result["status"]), (1, "complete"), "TinyStories result schema and completion")
    plan, runs, post = (result[key] for key in ("campaign", "runs", "post_pair"))
    scope = result["scope"]
    equal(plan["scope"], scope, "TinyStories scope")
    equal(result["route_order"], list(TINYSTORIES_ROUTES), "TinyStories execution order")
    require(set(runs) == set(post) == set(TINYSTORIES_ROUTES), "TinyStories complete pair")
    data, epoch_count, cap = (plan[key] for key in ("data", "epochs", "wall_seconds"))
    campaign_integers(plan, ("epochs", "wall_seconds", "rayon_threads", "restart_seconds", "batch_bucket_size", "prefetch_batches"),
                      "TinyStories plan")
    campaign_integers(result, ("post_pair_wall_ns",), "TinyStories result")
    splits = data["splits"]
    for name in ("train", "validation", "test"):
        campaign_integers(splits[name], ("rows", "windows", "targets"), f"TinyStories {name}")
        require(0 < splits[name]["rows"] <= splits[name]["windows"] <= splits[name]["targets"], f"TinyStories {name} work")
    train = splits["train"]
    require((scope == "scored" and train["rows"] == 1_000_000 and cap == 7 * 3600 and data["width"] == 4096
             and plan["restart_seconds"] == 3600 and 1 <= epoch_count <= 5)
            or (scope == "bounded_smoke" and train["rows"] <= 4096 and epoch_count == 1 and 0 < cap <= 180),
            "TinyStories scope, workload or wall limit differs")
    batch = plan["options"]["step"]["batch_size"]
    equal((batch, plan["rayon_threads"], plan["batch_bucket_size"], plan["prefetch_batches"]), (8, 3, 256, 2),
          "TinyStories execution controls")
    exact, race = (plan["configs"][key] for key in ("exact", "composed"))
    equal(exact["model"], race["model"], "TinyStories paired decoder")
    require(0 < data["width"] <= exact["model"]["max_positions"] == 4096,
            "TinyStories prepared context differs from the configured decoder capacity")
    vocab = exact["model"]["vocab_size"]
    equal((exact["execution"]["device"], race["execution"]["device"], exact["attention"]["mode"], race["attention"]["mode"],
           race["attention"]["beta"]["kind"], vocab), ("flex", "flex", "exact", "race_paper_ratio", "learned", 4096),
          "TinyStories paired routes")
    steps = math.ceil(train["windows"] / batch)
    selection = result["selection"]
    for route in TINYSTORIES_ROUTES:
        run = runs[route]
        context = f"TinyStories {route}"
        equal((run["route"], run["status"], len(run["epochs"])), (route, "completed", epoch_count), context)
        require(type(run["wall_ns"]) is int and 0 < run["wall_ns"] <= cap * NANOSECONDS, f"{context}: route wall cap")
        work = run["work"]
        equal((work["targets"], work["steps"], work["workload_sha256"]),
              (train["targets"] * epoch_count, steps * epoch_count, selection["paired_workload_sha256"]), f"{context} paired work")
        losses = []
        for i, epoch in enumerate(run["epochs"], 1):
            checkpoint = epoch["checkpoint"]
            equal((epoch["epoch"], checkpoint["step"], checkpoint["targets"], checkpoint["windows"]),
                  (i, i * steps, train["targets"], train["windows"]), f"{context} epoch {i} checkpoint")
            at_step = (i - 1) * steps
            for segment in checkpoint["segments"]:
                require(segment["first_step"] == at_step + 1 and at_step < segment["last_step"] <= i * steps,
                        f"{context}: accepted segment coverage")
                at_step = segment["last_step"]
            equal(at_step, checkpoint["step"], f"{context} complete accepted epoch prefix")
            require(checkpoint["nll_sum"] >= 0, f"{context}: training NLL")
            losses.append(checkpoint["nll_sum"])
            tinystories_result_score(epoch["validation"], splits["validation"], batch, f"{context} epoch {i} validation")
        # The runner sums each epoch separately, and also totals the full ordered trace.
        require(math.isclose(work["train_mean_nll"], math.fsum(losses) / work["targets"], rel_tol=1e-8),
                f"{context}: training NLL differs from epoch sums")
        close(run["end_to_end_targets_per_second"], rates(work["targets"], run["wall_ns"], context), f"{context} route throughput")
        best = min(run["epochs"], key=lambda epoch: (epoch["validation"]["mean_nll"], epoch["epoch"]))["epoch"]
        equal((run["best_epoch"], selection["routes"][route], post[route]["epoch"]), (best, best, best), f"{context} selected epoch")
        tinystories_result_score(post[route]["test"], splits["test"], batch, f"{context} selected test")
        generation = post[route]["generation"]
        require(generation["decoding"] == "greedy_full_prefix" and generation["stop_reason"] in ("eos", "token_limit")
                and generation["prompt_ids"] and 0 < len(generation["generated_ids"]) <= generation["max_new_tokens"]
                and len(generation["prompt_ids"]) + generation["max_new_tokens"] <= exact["model"]["max_positions"]
                and all(type(token) is int and 0 <= token < vocab for token in generation["prompt_ids"] + generation["generated_ids"]),
                f"{context}: matched generation contract")
    source_matches(runs["composed"]["work"], runs["exact"]["work"], ("ordered_windows_sha256",), "TinyStories ordered windows")
    source_matches(post["composed"]["generation"], post["exact"]["generation"],
                   ("prompt", "prompt_ids", "decoding", "max_new_tokens"), "TinyStories common prompt")


def tinystories_result_artifacts(source, output):
    root = source.parent

    def path(name):
        relative = PurePosixPath(name)
        require(not relative.is_absolute() and relative.parts and ".." not in relative.parts
                and "\\" not in name and ":" not in name, f"invalid campaign artifact path {name!r}")
        member = (root / relative).resolve()
        require(member.is_relative_to(root), f"campaign artifact outside output directory: {name}")
        return member

    def link(name, label):
        member = path(name)
        if not member.is_file():
            return escape(label + " (local file unavailable)")
        try:
            href = quote(Path(os.path.relpath(member, output.parent)).as_posix())
        except ValueError:
            href = member.as_uri()
        return f'<a href="{escape(href)}">{escape(label)}</a>'

    return path, link


def tinystories_training_curve(runs, path):
    segments = {route: [segment for epoch in runs[route]["epochs"] for segment in epoch["checkpoint"]["segments"]]
                for route in TINYSTORIES_ROUTES}
    if any(not path(segment["file"]).is_file() for parts in segments.values() for segment in parts):
        return note("The training curve requires all local accepted step logs. The epoch table uses the completed summary.")

    lines, rows, workloads = {}, [], []
    final_step = runs["composed"]["work"]["steps"]
    bucket_size = math.ceil(final_step / 60)
    for route, label in TINYSTORIES_ROUTES.items():
        points, workload = [], []
        bucket_loss = bucket_targets = total_targets = 0
        for segment in segments[route]:
            member = path(segment["file"])
            digest = sha256()
            with member.open("rb") as stream:
                for step in range(segment["first_step"], segment["last_step"] + 1):
                    line = stream.readline()
                    require(line.endswith(b"\n"), f"incomplete accepted step {step}: {member}")
                    digest.update(line)
                    row = json.loads(line)
                    targets, loss = row["supervised_count"], row["nll_sum"]
                    require(row["step"] == step and type(targets) is int and targets > 0
                            and type(loss) in (int, float) and math.isfinite(loss) and loss >= 0,
                            f"invalid accepted training step {step}: {member}")
                    bucket_targets += targets
                    bucket_loss += loss
                    if step % bucket_size == 0 or step == final_step:
                        total_targets += bucket_targets
                        mean = bucket_loss / bucket_targets
                        points.append((step, mean))
                        workload.append((step, bucket_targets))
                        rows.append((label, amount(step), amount(bucket_targets), amount(total_targets), decimal(mean)))
                        bucket_loss = bucket_targets = 0
            equal(digest.hexdigest(), segment["prefix_sha256"], f"{member} accepted prefix SHA-256")
        equal(total_targets, runs[route]["work"]["targets"], f"{label} accepted training targets")
        lines[label] = points
        workloads.append(workload)
    equal(workloads[0], workloads[1], "TinyStories aligned training buckets")
    return campaign_chart("tinystories-training", "Training NLL by committed update", "Bucket mean training NLL", lines, axis="update") + details(
        "Matched training curve values", table("Accepted update buckets weighted by supervised targets",
        ("Route", "Bucket final update", "Bucket targets", "Cumulative targets", "Mean training NLL"), rows))


def render_tinystories_result(result, source, output, analysis=""):
    validate_tinystories_result(result)
    path, link = tinystories_result_artifacts(source, output)
    plan, runs, post = (result[key] for key in ("campaign", "runs", "post_pair"))
    data = plan["data"]
    timing, epochs, selected, prompts, artifacts, resources = [], [], [], [], [], []
    lines = {label: [] for label in TINYSTORIES_ROUTES.values()}
    for route, label in TINYSTORIES_ROUTES.items():
        run, tail = runs[route], post[route]
        work = run["work"]
        elapsed = run["wall_ns"] / NANOSECONDS
        timing.append((label, elapsed, amount(work["steps"]), amount(work["targets"]), speed(work["targets"] / elapsed),
                       speed(plan["epochs"] * data["splits"]["train"]["rows"] / elapsed), f'{work["train_mean_nll"]:.6f}',
                       run["started_utc"], run["completed_utc"]))
        receipts = set()
        for epoch in run["epochs"]:
            checkpoint = epoch["checkpoint"]
            index = epoch["epoch"]
            train_nll = checkpoint["nll_sum"] / checkpoint["targets"]
            lines[label].append((index, epoch["validation"]["mean_nll"]))
            epochs.append((label, index, amount(checkpoint["step"]), amount(checkpoint["targets"]), f"{train_nll:.6f}",
                           *tinystories_result_score_cells(epoch["validation"])))
            segment_links = []
            for segment in checkpoint["segments"]:
                name = segment["file"]
                receipts.add(str(PurePosixPath(name).with_name("training.invocation.json")))
                segment_links.append(link(name, f'Updates {amount(segment["first_step"])}–{amount(segment["last_step"])}'))
            model = epoch["model"] + "/manifest.json"
            validation = epoch["validation_report"]
            receipts.update(str(PurePosixPath(validation).with_name(name + ".invocation.json")) for name in ("export", "validation"))
            artifacts.append((label, index, link(checkpoint["path"] + "/manifest.json", "Checkpoint manifest"), checkpoint["manifest_sha256"],
                              link(model, "Model manifest"), link(validation, "Validation scores"), " · ".join(segment_links)))
        for name in sorted(receipts):
            member = path(name)
            if not member.is_file():
                continue
            receipt = json.loads(member.read_text(encoding="utf-8"))
            measures = receipt.get("resources") or {}
            resources.append((label, PurePosixPath(name).name.removesuffix(".invocation.json"),
                              decimal(receipt["wall_ns"] / NANOSECONDS),
                              *(decimal(measures[key] / NANOSECONDS) if measures.get(key) is not None else "—"
                                for key in ("user_cpu_ns", "system_cpu_ns")),
                              *(campaign_value(measures.get(key)) for key in ("sample_count", "sampled_rss_peak_bytes", "sampled_threads_peak")),
                              link(name, "Invocation receipt")))
        chosen = run["epochs"][tail["epoch"] - 1]
        selected.append((label, tail["epoch"], "Validation", *tinystories_result_score_cells(chosen["validation"]),
                         link(chosen["validation_report"], "Validation file")))
        selected.append((label, tail["epoch"], "Test", *tinystories_result_score_cells(tail["test"]),
                         link(f"{route}/post-pair/test.json", "Test file")))
        generated = tail["generation"]
        prompts.append((label, tail["epoch"], generated["prompt"], generated["continuation"], len(generated["generated_ids"]),
                        generated["stop_reason"], generated["model_manifest_sha256"],
                        link(f"{route}/post-pair/generation.json", "Generation file")))
    score_columns = ("Targets", "Batches", "Mean NLL", "Perplexity", "Correct", "Accuracy")
    controls = [("Scope", result["scope"]), ("Execution order", " then ".join(TINYSTORIES_ROUTES.values())),
                ("Routes", "Flex FP32 exact softmax and composed learned PaperRatio"),
                ("Context / vocabulary", f'{data["width"]:,} / 4,096'), ("Common epochs", plan["epochs"]),
                ("Route wall cap (s)", plan["wall_seconds"]), ("Recovery interval (s)", plan["restart_seconds"]),
                ("Rayon threads", plan["rayon_threads"]), ("Batch bucket size", plan["batch_bucket_size"]),
                ("Prefetched batches", plan["prefetch_batches"]), ("Data manifest SHA-256", data["manifest_sha256"]),
                ("Tokenizer SHA-256", data["tokenizer_sha256"]), ("BPE codec SHA-256", data["codec_sha256"]),
                ("Ordered work SHA-256", result["selection"]["paired_workload_sha256"]),
                ("Runner SHA-256", plan["runner_sha256"])]
    sections = {
        "conditions": ("Comparison controls", table("Frozen campaign conditions", ("Setting", "Value"), controls)
                       + table("Verified prepared splits", ("Split", "Rows", "Windows", "Targets", "Artifact SHA-256"),
                               [(name, *(amount(part[key]) for key in ("rows", "windows", "targets")), part["artifact"]["sha256"])
                                for name, part in data["splits"].items()])
                       + metadata("Decoder, optimizer, seeds and build settings", {key: plan[key] for key in ("configs", "options", "host")})),
        "training": ("Training duration and matched work",
                     note("Route wall covers the full route, including startup, checkpointing, validation and any recovery within its deadline. "
                          "End-to-end rates use this wall. Test and matched decoding run after checkpoint selection under a separate post-pair clock.")
                     + table("Completed routes", ("Route", "Route wall (s)", "Updates", "Targets", "Route targets/s", "Route rows/s",
                             "Train mean NLL", "Start (UTC)", "Completion (UTC)"), timing)
                     + note(f'Post-pair wall time recorded in this receipt was {decimal(result["post_pair_wall_ns"] / NANOSECONDS)} seconds.')
                     + tinystories_training_curve(runs, path)),
        "quality": ("Matched epochs and selected checkpoints",
                    campaign_chart("tinystories-validation", "Validation NLL by completed epoch", "Mean validation NLL", lines, axis="epoch")
                    + note("A filled circle and an open square can mark the same position when the routes tie. Training and validation scores "
                           "are token-weighted. Selection uses lowest validation mean NLL, with the earliest epoch breaking ties.")
                    + table("Matched completed epochs", ("Route", "Epoch", "Cumulative updates", "Epoch training targets", "Train mean NLL",
                            *score_columns), epochs)
                    + table("Validation and test at each selected epoch", ("Route", "Selected epoch", "Split", *score_columns, "Source"),
                            selected, markup_cols=(9,))),
        "generation": ("Matched prompt decoding",
                       note(f'Both routes use full-prefix greedy decoding with a {post["composed"]["generation"]["max_new_tokens"]}-token limit. '
                            'These are qualitative examples from the selected checkpoints.')
                       + table("Generated continuations", ("Route", "Epoch", "Prompt", "Continuation", "Tokens", "Stop reason",
                               "Model manifest SHA-256", "Source"), prompts, markup_cols=(7,))),
        "provenance": ("Local evidence and resource observations",
                       f'<p>{link(source.name, "Campaign summary JSON")} · {link("paired-training.json", "Paired checkpoint selection")}</p>'
                       + table("Checkpoint, scoring and accepted trace artifacts", ("Route", "Epoch", "Checkpoint", "Checkpoint SHA-256",
                               "Model", "Validation", "Accepted trace ranges"), artifacts, markup_cols=(2, 4, 5, 6))
                       + (table("Available training, export and validation invocation receipts", ("Route", "Command", "Command wall (s)",
                                "User CPU (s)", "System CPU (s)", "Samples", "Sampled peak RSS (bytes)", "Sampled peak threads", "Source"),
                                resources, markup_cols=(8,)) if resources else note("Local invocation receipts are unavailable."))
                       + note("Invocation rows cover available receipts for the accepted training attempts and completed epoch evaluation commands. "
                              "CPU time can exceed wall time under parallel execution. Memory peaks are sampled per command.")),
    }
    if analysis:
        sections["analysis"] = ("Authored analysis", analysis)
    title = "TinyStories matched training pair" if result["scope"] == "scored" else "TinyStories bounded smoke pair"
    nav = "".join(f'<li><a href="#{anchor}">{escape(heading)}</a></li>' for anchor, (heading, _) in sections.items())
    return "\n".join([
        '<!doctype html>', '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{escape(title)}</title><style>{CAMPAIGN_CSS}</style></head><body>",
        f'<header><h1>{escape(title)}</h1><nav aria-label="On this page"><ul>{nav}</ul></nav></header>',
        "<main>", *(campaign_section(anchor, heading, body) for anchor, (heading, body) in sections.items()),
        "</main></body></html>", "",
    ])


def tinystories_result_score_cells(score):
    return (amount(score["supervised_count"]), amount(score["batch_count"]), decimal(score["mean_nll"]),
            decimal(score["perplexity"]), amount(score["correct_count"]), pct(score["accuracy"]))


def historical_report(args):
    import yaml

    try:
        archives = load_archives()
        data = validated_data(archives)
        if args.validate_data:
            counts = {key: len(value) for key, value in data.items()}
            counts["tinystories"] = len(data["tinystories"]["cases"])
            print("Archive validated: " + ", ".join(f"{key}={count}" for key, count in counts.items()))
            return 0

        shell = REPORT.read_bytes().decode("utf-8")
        replace_sections(shell, dict.fromkeys(SECTION_NAMES, ""))
        rendered = replace_sections(shell, sections(archives, data, configure_charts()))
        if rendered != shell:
            if args.check:
                print(f"{REPORT.relative_to(ROOT)} is stale. Run {Path(__file__).relative_to(ROOT)}.", file=sys.stderr)
                return 1
            REPORT.write_bytes(rendered.encode("utf-8"))
        print(f"{REPORT.relative_to(ROOT)} {'verified' if args.check else 'updated'}")
        return 0
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        print(f"RACE report: {error}", file=sys.stderr)
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate the archive and require an up-to-date report")
    mode.add_argument("--validate-data", action="store_true", help="validate the archive without reading or rendering the report")
    mode.add_argument("--campaign", type=Path, help="render a validated campaign JSON file")
    mode.add_argument("--tinystories", type=Path, help="render a completed TinyStories pair summary.json")
    parser.add_argument("--output", type=Path, help="write the campaign report to this HTML file")
    parser.add_argument("--analysis", type=Path, help="embed a trusted UTF-8 HTML fragment in the campaign report")
    args = parser.parse_args()
    source = args.campaign or args.tinystories
    if source is None:
        if args.output is not None or args.analysis is not None:
            parser.error("--output and --analysis require --campaign or --tinystories")
        return historical_report(args)
    if args.output is None:
        parser.error(f"{'--tinystories' if args.tinystories else '--campaign'} requires --output")
    try:
        protected = (source, args.analysis, REPORT)
        require(all(args.output.resolve() != path.resolve() for path in protected if path is not None),
                "campaign output must be separate from input files and the historical report")
        campaign = json.loads(source.read_text(encoding="utf-8"))
        analysis = args.analysis.read_text(encoding="utf-8") if args.analysis is not None else ""
        if args.tinystories is not None:
            require(args.output.suffix.lower() == ".html", "TinyStories output must have an .html extension")
            rendered = render_tinystories_result(campaign, source.resolve(), args.output.resolve(), analysis)
        else:
            rendered = render_campaign(campaign, analysis)
        args.output.write_bytes(rendered.encode("utf-8"))
        print(f"Campaign report written to {args.output}")
        return 0
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        print(f"RACE campaign report: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
