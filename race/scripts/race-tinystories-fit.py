#!/usr/bin/env python3
"""Check full-context Flex update memory for the proposed TinyStories model shape."""

import argparse
import json
import math
from pathlib import Path
from random import Random
import runpy


ROOT = Path(__file__).resolve().parents[2]
CONTEXT = 2048
MAX_CONTEXT = 4096
VOCAB_SIZE = 4096
BATCH_SIZE = 2
PEAK_LR = 0.003
WARMUP_UPDATES = 100


def create_shape_fixture(directory, context, training_rows):
    tokens = [f"t{i}" for i in range(3, VOCAB_SIZE)]
    tokenizer = directory / "tokenizer.json"
    tokenizer.write_text(json.dumps({
        "schema_version": 1,
        "kind": "whitespace",
        "vocabulary": ["<pad>", "<bos>", "<eos>", *tokens],
        "special_ids": {"pad": 0, "bos": 1, "eos": 2},
    }), encoding="utf-8")
    rng = Random(260405)
    source = directory / "shape-fixture.jsonl"
    count = training_rows + 2
    while count - 2 * max(1, count // 10) < training_rows:
        count += 1
    with source.open("x", encoding="utf-8") as stream:
        for index in range(count):
            text = " ".join(rng.choices(tokens, k=context - 1))
            stream.write(json.dumps({"id": f"shape-{index:02}", "text": text}) + "\n")
    return source, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/race-language-model")
    parser.add_argument("--evaluator", type=Path, default=ROOT / "target/release/examples/race-quality-eval")
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--workers", type=int, help="Rayon workers for training; defaults to the CPU quota")
    parser.add_argument("--race-workspace-mib", type=int, default=512)
    args = parser.parse_args()
    if not 2 <= args.context <= MAX_CONTEXT or min(args.batch_size, args.updates, args.race_workspace_mib) < 1:
        parser.error("context must be 2 to 4096 and batch size, updates, and workspace must be positive")
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "target") or output == ROOT / "target":
        parser.error("--output must be a new directory below the repository target directory")

    support = runpy.run_path(str(ROOT / "race/scripts/race-performance-evaluate.py"))
    host = support["capture_host"](args.binary.resolve(), args.evaluator.resolve())
    environment = support["worker_environment"](host)
    workers = args.workers if args.workers is not None else host["worker_count"]
    if not 1 <= workers <= host["worker_count"]:
        parser.error("--workers must be between one and the effective CPU quota")
    environment.update({"RAYON_NUM_THREADS": str(workers), "OMP_NUM_THREADS": str(workers)})
    memory = support["fit_memory_budget"]()
    call = support["call"]
    write_json = support["write_json"]
    output.mkdir(parents=True)
    source, tokenizer = create_shape_fixture(output, args.context, args.batch_size * args.updates)
    prepared = output / "prepared"
    binary = args.binary.resolve()
    call(binary, ["prepare-data", "--input", source, "--tokenizer", tokenizer,
                  "--window", args.context, "--output", prepared],
         output / "prepare.log", environment)
    signatures = []
    runs = {}
    for route in ("exact", "composed"):
        config = support["config_for"](args.context, route)
        config["model"]["vocab_size"] = VOCAB_SIZE
        if route == "composed":
            config["execution"]["reference_budget_bytes"] = args.race_workspace_mib * 2**20
        config_path = output / f"{route}.config.json"
        write_json(config_path, config)
        report_path = output / f"{route}.epoch.json"
        invocation = call(binary, [
            "train-epochs", "--data", prepared / "manifest.json", "--config", config_path,
            "--batch-size", args.batch_size, "--learning-rate", PEAK_LR,
            "--warmup-updates", WARMUP_UPDATES, "--epochs", 1,
            "--data-seed", 29, "--weight-seed", 42, "--plane-seed", 99,
            "--save", output / f"{route}-checkpoint",
        ], report_path, environment, timeout=300,
            memory_limit=memory["process_address_limit_bytes"], sample_interval=0.05)
        report = support["read_json"](report_path)
        steps = report["steps"]
        events = invocation["resources"]["cgroup_memory_delta"]
        if (report["progress"]["completed_epochs"] != 1 or len(steps) != args.updates
                or any(step["supervised_count"] != args.batch_size * args.context
                       or step["gradient_tensors"] == 0 or not math.isfinite(step["mean_nll"])
                       or not math.isclose(step["applied_learning_rate"],
                                           PEAK_LR * min(step["step"], WARMUP_UPDATES) / WARMUP_UPDATES)
                       for step in steps)
                or any(events.get(key, 0) for key in ("max", "oom", "oom_kill"))):
            raise RuntimeError(f"{route} did not pass the full-width update and memory checks")
        signatures.append([step["selected_windows"] for step in steps])
        runs[route] = {"steps": len(steps), "progress": report["progress"], "invocation": invocation}
        peak = invocation["resources"]["sampled_rss_peak_bytes"]
        print(f"{route}: {len(steps)} full-width updates, sampled peak RSS {peak / 2**20:.1f} MiB", flush=True)
    if signatures[0] != signatures[1]:
        raise RuntimeError("fit routes consumed different ordered training windows")
    write_json(output / "fit-summary.json", {
        "scope": "shape-matched synthetic fixture with full-width batches, not TinyStories corpus loading",
        "context": args.context, "batch_size": args.batch_size, "rayon_threads": workers,
        "host": host, "memory_admission": memory, "runs": runs,
    })


if __name__ == "__main__":
    main()
