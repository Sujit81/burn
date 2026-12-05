#!/usr/bin/env python3
"""Time a bounded, matched TinyStories pilot on the release Flex CPU path."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[2]
ROUTES = {"exact": "exact.json", "composed": "race.json"}


def summarize_steps(path):
    order = sha256()
    total_loss = 0.0
    targets = 0
    steps = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            steps += 1
            if (row["step"] != steps or row["gradient_tensors"] <= 0 or not math.isfinite(row["nll_sum"])
                    or not math.isclose(row["applied_learning_rate"], 0.003 * min(steps, 100) / 100)):
                raise ValueError(f"invalid optimizer trace at step {steps} in {path}")
            order.update(json.dumps(row["selected_windows"], separators=(",", ":")).encode())
            order.update(b"\n")
            total_loss += row["nll_sum"]
            targets += row["supervised_count"]
    if targets == 0:
        raise ValueError(f"missing supervised updates in {path}")
    return {"steps": steps, "targets": targets, "train_mean_nll": total_loss / targets,
            "ordered_windows_sha256": order.hexdigest()}


def build_features(value):
    features = [name.strip() for name in value.split(",")]
    if any(not name or any(char.isspace() for char in name) for name in features):
        raise argparse.ArgumentTypeError("expected comma-separated Cargo feature names")
    if len(set(features)) != len(features):
        raise argparse.ArgumentTypeError("Cargo feature names must be distinct")
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/race-language-model")
    parser.add_argument("--evaluator", type=Path, default=ROOT / "target/release/examples/race-quality-eval")
    parser.add_argument("--build-features", type=build_features, metavar="FEATURES",
                        help="Comma-separated Cargo features declared for both release binaries")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--bucket-size", type=int, default=256, help="Zero uses the unbucketed seeded order")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT / "target" or not output.is_relative_to(ROOT / "target"):
        parser.error("output must be below the ignored repository target directory")
    if args.batch_size < 1 or args.bucket_size < 0 or args.bucket_size % args.batch_size:
        parser.error("bucket size must be zero or a positive multiple of batch size")

    support = runpy.run_path(str(ROOT / "race/scripts/race-performance-evaluate.py"))
    manifest_path = args.data.resolve()
    manifest = support["read_json"](manifest_path)
    train = manifest["splits"][0]
    rows = len(train["document_ids"])
    if manifest["schema_version"] != 2 or train["name"] != "train" or not 1 <= rows <= 4096:
        parser.error("pilot requires a TinyStories v2 manifest of at most 4,096 training rows")
    binary, evaluator = args.binary.resolve(), args.evaluator.resolve()
    host = support["capture_host"](binary, evaluator)
    host.update(features=args.build_features,
                features_source="operator_declared" if args.build_features is not None else "undeclared")
    if host["worker_count"] < 3:
        parser.error("the comparison pilot requires three effective CPU workers")
    env = support["worker_environment"](host)
    env.update(RAYON_NUM_THREADS="3", OMP_NUM_THREADS="3")
    memory = support["fit_memory_budget"]()["process_address_limit_bytes"]
    call = support["call"]
    write_json = support["write_json"]
    output.mkdir(parents=True)
    results = {}
    for route, config_name in ROUTES.items():
        config = support["read_json"](ROOT / "race/configs/tinystories" / config_name)
        config["model"]["max_positions"] = manifest["window"]["max_targets"]
        config["model"]["vocab_size"] = manifest["tokenizer"]["vocab_size"]
        config_path = output / f"{route}.config.json"
        write_json(config_path, config)
        checkpoint = output / f"{route}-checkpoint"
        step_log = output / f"{route}-steps.jsonl"
        command = ["train-epochs", "--config", config_path, "--data", manifest_path,
                   "--epochs", 1, "--batch-size", args.batch_size, "--learning-rate", 0.003,
                   "--warmup-updates", 100, "--data-seed", 29, "--weight-seed", 42, "--plane-seed", 99,
                   "--step-log", step_log, "--length-aware", "--prefetch-batches", 2, "--save", checkpoint]
        if args.bucket_size:
            command += ["--length-bucket-size", args.bucket_size]
        print(f"{route}: training {rows:,} pilot rows", flush=True)
        invocation = call(binary, command, output / f"{route}-training.json", env, timeout=600,
                          memory_limit=memory, sample_interval=0.1)
        steps = summarize_steps(step_log)
        if steps["targets"] != train["target_tokens"]:
            raise ValueError(f"{route} did not score every planned training target")
        model = output / f"{route}-model"
        call(binary, ["export-model", "--checkpoint", checkpoint, "--output", model],
             output / f"{route}-export.json", env)
        validation = output / f"{route}-validation.json"
        call(evaluator, ["--model", model, "--data", manifest_path, "--split", "validation",
                         "--length-aware", "--batch-size", args.batch_size], validation, env)
        rates = {"rows_per_second": rows * 1e9 / invocation["wall_ns"],
                 "projected_million_rows_hours": invocation["wall_ns"] / 1e9 * 1_000_000 / rows / 3600}
        results[route] = {**steps, **rates, "invocation": invocation,
                          "validation": support["read_json"](validation)["validation"]}
        print(f"{route}: {rates['rows_per_second']:.2f} rows/s, "
              f"{rates['projected_million_rows_hours']:.2f} h per million-row epoch", flush=True)
    if results["exact"]["ordered_windows_sha256"] != results["composed"]["ordered_windows_sha256"]:
        raise ValueError("routes committed different ordered training windows")
    digest = support["digest"]
    if digest(binary) != host["binary_sha256"] or digest(evaluator) != host["evaluator_sha256"]:
        raise ValueError("pilot executables changed after their initial SHA-256 capture")
    write_json(output / "pilot-summary.json", {
        "scope": "bounded one-epoch pilot; wall excludes separate export and validation",
        "rows": rows, "batch_size": args.batch_size, "bucket_size": args.bucket_size,
        "rayon_threads": 3, "manifest_sha256": digest(manifest_path), "runs": results,
        "host": host, "executables": {"training": str(binary), "evaluator": str(evaluator)},
        "worker_environment": {name: env.get(name) for name in
                               ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "CARGO_BUILD_JOBS", "BURN_DEVICE")},
        "process_address_limit_bytes": memory,
    })


if __name__ == "__main__":
    main()
