#!/usr/bin/env python3
"""Verify the archived EXP07 batch before the release-only readout audit."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
REGISTRATION = ROOT / "docs/race/experiments/RACEEXP07-readout-conditioning/MASKED_BATCH_REGISTRATION.yaml"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return sha256(value).hexdigest()


def read_sealed(path, expected):
    content = path.read_bytes()
    require(digest(content) == expected, f"digest mismatch: {path.name}")
    return content


def read_checkpoint(source):
    trial = ROOT / source["trial_root"]
    before = trial / f"snapshots/step-{source['checkpoint_step']:010d}"
    archive = trial / f"snapshots/step-{source['archive_step']:010d}"
    boundaries = (
        (before, source["checkpoint_step"], source["checkpoint_boundary_sha256"], source["checkpoint_trace_prefix_bytes"], source["checkpoint_trace_prefix_sha256"]),
        (archive, source["archive_step"], source["archive_boundary_sha256"], source["archive_trace_prefix_bytes"], source["archive_trace_prefix_sha256"]),
    )
    trace = (trial / "steps.jsonl").read_bytes()
    for directory, step, seal, byte_count, trace_sha in boundaries:
        boundary = json.loads(read_sealed(directory / "boundary.json", seal))
        require(boundary["step"] == step and boundary["route"] == source["route"], "boundary step and route")
        require(boundary["trace_bytes"] == byte_count and boundary["trace_sha256"] == trace_sha, "declared trace prefix")
        require(len(trace) >= byte_count and trace[byte_count - 1] == 10 and digest(trace[:byte_count]) == trace_sha, "bound trace prefix bytes")
    require(source["checkpoint_step"] + 1 == source["replay_update"], "the archived batch must immediately follow the snapshot")
    replay = trace[source["checkpoint_trace_prefix_bytes"]:source["archive_trace_prefix_bytes"]].split(b"\n", 1)[0]
    require(digest(replay) == source["replay_row_sha256_without_newline"], "first committed update after the checkpoint")
    manifest_path = before / "model/manifest.json"
    manifest = json.loads(read_sealed(manifest_path, source["checkpoint_manifest_sha256"]))
    for member in (manifest["config"], manifest["model_record"], manifest["tokenizer"]["artifact"]):
        value = read_sealed(manifest_path.parent / member["file"], member["sha256"])
        require(len(value) == member["bytes"], "model bundle member size")
    require(manifest["tokenizer"]["artifact"]["sha256"] == source["tokenizer_sha256"], "model tokenizer")
    return json.loads(replay), manifest


def verify_training_shard(source, batch):
    path = ROOT / source["corpus_manifest"]
    manifest = json.loads(read_sealed(path, source["corpus_manifest_sha256"]))
    tokenizer = manifest["tokenizer"]["artifact"]
    require(tokenizer["sha256"] == source["tokenizer_sha256"], "prepared tokenizer identity")
    read_sealed(path.parent / tokenizer["file"], tokenizer["sha256"])
    train = next(split for split in manifest["splits"] if split["name"] == "train")["artifact"]
    require(train["bytes"] == source["train_shard_bytes"] and train["sha256"] == source["train_shard_sha256"], "declared training artifact")
    windows = {item["id"].encode(): item for item in batch["windows"]}
    observed = set()
    shard_sha = sha256()
    size = 0
    with (path.parent / train["file"]).open("rb") as stream:
        for line in stream:
            shard_sha.update(line)
            size += len(line)
            key = line.split(b'"', 4)[3]
            if key not in windows:
                continue
            row = json.loads(line)
            expected = windows[key]
            require(row["document_id"] == expected["id"] and row["start"] == batch["start"] and key not in observed, "registered training window")
            require(len(row["tokens"]) == expected["width"] + 1, "registered training width")
            token_bytes = b"".join(token.to_bytes(4, "little") for token in row["tokens"])
            require(digest(token_bytes) == expected["token_sha256"], "registered ordered token hash")
            observed.add(key)
    require(size == train["bytes"] and shard_sha.hexdigest() == train["sha256"], "whole training shard integrity")
    require(observed == windows.keys(), "exact registered train windows")


def preflight(plan):
    source = plan["source"]
    batch = plan["real_batch"]
    replay, model = read_checkpoint(source)
    require(replay["step"] == source["replay_update"], "archived update identity")
    ordering = [{"document_id": window["id"], "start": batch["start"]} for window in batch["windows"]]
    require(replay["selected_windows"] == ordering, "committed ordered windows")
    widths = [window["width"] for window in batch["windows"]]
    require(len(widths) == batch["shape"][0] and max(widths) == batch["shape"][2], "B8 padded shape")
    require(sum(widths) == replay["supervised_count"] == batch["supervised"], "exact supervised targets")
    require(len(widths) * max(widths) - sum(widths) == replay["padded_positions"] == batch["padded"], "exact padded positions")
    require(batch["nll_sum"] == replay["nll_sum"] and batch["mean_nll"] == replay["mean_nll"], "archived loss identity")
    shape = model["model"]
    require(shape["heads"] == batch["shape"][1] and shape["head_dim"] == batch["shape"][3] and shape["layers"] == batch["decoder_layers"], "exact checkpoint geometry")
    verify_training_shard(source, batch)
    return {
        "checkpoint_step": source["checkpoint_step"], "archived_update": source["replay_update"],
        "archive_trace_prefix_sha256": source["archive_trace_prefix_sha256"],
        "archived_row_sha256": source["replay_row_sha256_without_newline"],
        "verified_shard_sha256": source["train_shard_sha256"],
        "shape": batch["shape"], "lane_widths": widths, "supervised": batch["supervised"],
        "padded": batch["padded"], "archived_mean_nll": replay["mean_nll"],
    }


def check_layers(plan, layers):
    batch = plan["real_batch"]
    checks = plan["checks"]
    batch_size, heads, width, _ = batch["shape"]
    streams = batch_size * heads
    require(len(layers) == batch["decoder_layers"], "every decoder layer observed")
    samples = [
        {0, 15, 16, 31, 32, window["width"] - 1, window["width"], width - 1} & set(range(width))
        for window in batch["windows"]
    ]
    masked = sum(sum(query >= window["width"] for query in rows) for window, rows in zip(batch["windows"], samples, strict=True)) * heads
    count = sum(map(len, samples)) * heads
    for index, layer in enumerate(layers):
        label = f"layer {index}"
        require(layer["shape"] == batch["shape"] and layer["slots"] == batch["slots"], f"{label} actual readout shape")
        require(layer["block_width"] == batch["scan_width"] and layer["blocks_per_stream"] == batch["blocks_per_lane"], f"{label} scan block coverage")
        require(layer["boundary_states"] == streams * batch["blocks_per_lane"] and layer["final_states"] == streams, f"{label} actual tape state coverage")
        require(layer["sampled_queries"] == count and layer["sampled_valid_queries"] == count - masked and layer["sampled_masked_queries"] == masked, f"{label} sampled query roles")
        require(layer["all_masked_queries_zero"] == batch["padded"] * heads and layer["exact_padded_tail_state"] is True, f"{label} exact mask controls")
        require(layer["bitwise_sampled_context_replay"] is True, f"{label} actual forward context identity")
        require(math.isfinite(layer["minimum_valid_denominator"]) and layer["minimum_valid_denominator"] > 0, f"{label} positive readout support")
        for stage in ("summary_tape", "summary_final"):
            require(all(0 <= layer[stage][field] <= checks["mass_and_weighted_contribution_scaled_tolerance"] for field in ("mass_scaled_error", "weighted_scaled_error")), f"{label} {stage} FP64 agreement")
        require(0 <= layer["context_scaled_error"] <= checks["context_scaled_tolerance"], f"{label} FP32 context agreement")
        for field in ("denominator_scaled_error", "numerator_scaled_error"):
            require(0 <= layer[field] <= checks["mass_and_weighted_contribution_scaled_tolerance"], f"{label} {field}")
        for field in ("direct_vs_slot_denominator_scaled_error", "direct_vs_slot_numerator_scaled_error", "direct_vs_slot_context_scaled_error"):
            require(0 <= layer[field] <= checks["fp64_independent_scaled_tolerance"], f"{label} {field}")


def check_synthetic(plan, result):
    fixture = plan["cancellation"]
    require(result["shape"] == fixture["shape"] and result["workers"] == plan["execution"]["synthetic_worker_parity"], "synthetic geometry and worker counts")
    require(result["valid_lane_zero"] == fixture["valid_lane_zero"] and result["all_invalid_lane"] == 1, "synthetic visibility")
    require(all(result[field] is True for field in ("worker_pool_parity_bitwise", "ignored_payload_parity_bitwise", "future_change_prefix_parity_bitwise")), "synthetic worker and causal parity")
    require(result["layer"]["all_masked_queries_zero"] == 61 and result["layer"]["exact_padded_tail_state"] is True, "synthetic all-invalid lane")
    require(result["fp32_q17_denominator"] == result["fp64_q17_denominator"] == fixture["query_17_fp64_mass"], "synthetic denominator")
    require(result["fp64_q17_context"] == fixture["query_17_expected_context"], "synthetic independent FP64 context")
    require(result["fp32_q17_numerator"] == [0.0, 0.75] and result["fp32_q17_context"][0] == fixture["query_17_expected_fp32_cancellation_channel"], "expected FP32 cancellation")
    live = result["fp32_q17_context"][1]
    require(abs(live - fixture["query_17_expected_context"][1]) <= plan["checks"]["context_scaled_tolerance"], "synthetic noncancelled channel")


def audit_summary(path, plan, verified):
    raw = path.read_bytes()
    marker = b"RACEI54_EVIDENCE "
    events = [json.loads(line.partition(marker)[2]) for line in raw.splitlines() if marker in line]
    require(len(events) == 1, "one exact archive test evidence event")
    require(b"test result: ok. 1 passed; 0 failed" in raw, "exact archive test passed")
    event = events[0]
    source = plan["source"]
    batch = plan["real_batch"]
    fields = (
        "checkpoint_step", "archive_step", "checkpoint_manifest_sha256", "checkpoint_boundary_sha256",
        "checkpoint_trace_prefix_bytes", "checkpoint_trace_prefix_sha256", "archive_boundary_sha256",
        "archive_trace_prefix_bytes", "archive_trace_prefix_sha256", "train_shard_sha256",
        "train_shard_bytes", "tokenizer_sha256",
    )
    expected = {key: source[key] for key in fields}
    expected.update({key: batch[key] for key in ("shape", "supervised", "padded", "windows")})
    expected.update(replay_step=source["replay_update"], trace_row_sha256_without_newline=source["replay_row_sha256_without_newline"], data_manifest_sha256=source["corpus_manifest_sha256"])
    require(event["fixture"] == expected, "actual Rust observation binds the independently verified fixture")
    require(event["steps_updated"] == plan["execution"]["steps_updated"] == 0, "frozen no-update audit")
    check_layers(plan, event["layers"])
    check_synthetic(plan, event["synthetic"])
    loss = event["loss"]
    tolerance = plan["checks"]["chunked_dense_and_archived_nll_tolerance"]
    require(loss["mean_nll_tolerance"] == tolerance, "executed loss tolerance")
    require(loss["ordinary_observed_chunked_bitwise"] is loss["ordinary_observed_hidden_bitwise"] is True, "observer preserves ordinary evaluation values")
    require(loss["archive_nll_sum"] == batch["nll_sum"] and loss["archive_mean_nll"] == verified["archived_mean_nll"], "independently sealed archive loss")
    for mode in ("chunked", "dense", "archive"):
        total = loss[f"{mode}_nll_sum"]
        mean_nll = loss[f"{mode}_mean_nll"]
        require(math.isfinite(total) and math.isfinite(mean_nll) and abs(mean_nll - total / batch["supervised"]) <= 1e-6, f"{mode} sum-to-mean denominator")
    for left, right in (("chunked", "dense"), ("chunked", "archive"), ("dense", "archive")):
        difference = abs(loss[f"{left}_mean_nll"] - loss[f"{right}_mean_nll"])
        require(difference <= tolerance, f"{left} versus {right} mean loss")
        require(math.isclose(difference, loss[f"{left}_{right}_mean_abs_delta"], abs_tol=1e-12, rel_tol=0), f"{left} versus {right} reported loss delta")
    return {"schema_version": 1, "requirement": plan["requirement"], "test_log_sha256": digest(raw), "preflight": verified, **event}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-log", type=Path, help="completed exact Rust archive test log")
    parser.add_argument("--output", type=Path, help="new YAML summary path for a completed audit")
    args = parser.parse_args()
    try:
        registration = REGISTRATION.read_bytes()
        plan = yaml.safe_load(registration)
        verified = {"registration_sha256": digest(registration), **preflight(plan)}
        if args.audit_log is None:
            require(args.output is None, "an output path requires a verified archive test log")
            print(json.dumps(verified, sort_keys=True))
        else:
            report = yaml.safe_dump(audit_summary(args.audit_log, plan, verified), sort_keys=False)
            if args.output is None:
                print(report, end="")
            else:
                with args.output.open("x", encoding="utf-8") as stream:
                    stream.write(report)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Invalid masked readout input: {error}\n")


if __name__ == "__main__":
    main()
