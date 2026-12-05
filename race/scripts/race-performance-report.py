#!/usr/bin/env python3
"""Rebuild the generated sections of the historical RACE report from local evidence."""

import argparse
from hashlib import sha256
from html import escape
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys

import yaml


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
    archives = {}
    for study, path in SOURCES.items():
        file = DOCS / f"evidence/{path}.yaml"
        evidence = yaml.safe_load(file.read_text(encoding="utf-8"))
        equal(evidence["schema_version"], 1, str(file))
        validate_metadata(evidence, study)
        archives[study] = evidence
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
        ("One-hour training protocol", "Planned", "At least 3,600 measured seconds per use case, route, seed and repeat",
         '<a href="performance_analysis_plan.md">Grand performance plan</a>'),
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


def validated_data(archives):
    return {
        "training": training(archives["train"]),
        "g03": training(archives["g03"]),
        "scan": scan(archives["scan"], archives["train"]),
        "fit": fit(archives["train"]),
        "cache": cache(archives["cache"]),
        "serving": serving(archives["serve"]),
        "quality": quality(archives["quality"]),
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
    }


SECTION_NAMES = frozenset(("summary", "conditions", "training", "scan", "capacity", "inference",
                           "serving", "quality", "capability"))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate the archive and require an up-to-date report")
    mode.add_argument("--validate-data", action="store_true", help="validate the archive without reading or rendering the report")
    args = parser.parse_args()
    try:
        archives = load_archives()
        data = validated_data(archives)
        if args.validate_data:
            print("Archive validated: " + ", ".join(f"{key}={len(value)}" for key, value in data.items()))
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


if __name__ == "__main__":
    sys.exit(main())
