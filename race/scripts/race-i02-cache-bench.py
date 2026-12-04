"""Measure isolated, matched Flex cache prefill and forced one-token decode."""

import argparse
from hashlib import sha256
import itertools
import json
import math
import os
from pathlib import Path
import platform
from runpy import run_path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic_ns

import yaml


F05 = run_path(str(Path(__file__).with_name("race-f05-serving-bench.py")))
G03 = run_path(str(Path(__file__).with_name("race-g03-training-bench.py")))
ROOT = F05["ROOT"]
FIXTURES = F05["FIXTURES"]
check = F05["check"]
digest = F05["digest"]
run = F05["run"]

CAPACITIES = (64, 512, 1024, 2048)
ROUTES = ("exact", "composed-race", "native-race")
DECODE_STEPS = 4
WARMUPS = 2
REPETITIONS = 12
RACE_BUDGET_BYTES = 512 * 1024 * 1024
RACE_ATTENTION = {"mode": "race_paper_ratio", "semantics_version": 1,
                  "tables": 3, "planes_per_table": 3, "beta": {"kind": "fixed"}}
TIMEOUT = 180


def fixture_inputs(training, root, env):
    data = root / "data"
    run(training, env, "prepare-data", "--input", FIXTURES / "documents.jsonl",
        "--tokenizer", FIXTURES / "tokenizer.json", "--output", data, "--window", "4", "--seed", "17")
    defaults = root / "defaults"
    run(training, env, "--run-dir", defaults)
    config = json.loads((defaults / "resolved-config.json").read_bytes())
    check(config["model"] == {**G03["MODEL"], "max_positions": 64}, "pinned decoder geometry changed")
    return data / "manifest.json", config


def bundle_digests(directory):
    return {path.name: digest(path) for path in directory.iterdir()}


def prepare_pair(training, env, root, capacities_config, capacity):
    data, defaults = capacities_config
    model = {**defaults["model"], "max_positions": capacity}
    configs = {
        "exact": {**defaults, "model": model, "attention": {"mode": "exact"},
                  "execution": {"device": "flex"}},
        "race": {**defaults, "model": model, "attention": RACE_ATTENTION,
                 "execution": {"device": "flex", "reference_budget_bytes": RACE_BUDGET_BYTES}},
    }
    root.mkdir()
    for name, config in configs.items():
        (root / f"{name}.json").write_text(json.dumps(config), encoding="utf-8")
    checkpoint, exact, race = (root / name for name in ("checkpoint", "exact", "race"))
    run(training, env, "train-epochs", "--data", data, "--config", root / "exact.json",
        "--epochs", "1", "--save", checkpoint, "--batch-size", "8", "--accumulation-steps", "4",
        "--data-seed", "29", "--weight-seed", "42")
    run(training, env, "export-model", "--checkpoint", checkpoint, "--output", exact)
    transfer = json.loads(run(training, env, "init-from-exact", "--source", exact,
                              "--config", root / "race.json", "--output", race, "--plane-seed", "99"))

    artifacts = {}
    for name, directory in (("exact", exact), ("race", race)):
        fingerprints = bundle_digests(directory)
        manifest = json.loads((directory / "manifest.json").read_bytes())
        check(manifest["model"] == model and manifest["attention"] == configs[name]["attention"]
              and manifest["config"]["sha256"] == fingerprints["config.json"]
              and manifest["model_record"]["sha256"] == fingerprints["model.bpk"]
              and manifest["tokenizer"]["artifact"]["sha256"] == fingerprints["tokenizer.json"]
              and json.loads((directory / "config.json").read_bytes()) == configs[name],
              f"{name} export geometry, attention or member digests differ at capacity {capacity}")
        artifacts[name] = {"config": configs[name], "digests": fingerprints,
                           "initialization": manifest.get("initialization")}
    exact_hashes, race_hashes = (artifacts[name]["digests"] for name in ("exact", "race"))
    initialization = {"kind": "from_exact", "source_manifest_sha256": exact_hashes["manifest.json"],
                      "source_model_sha256": exact_hashes["model.bpk"], "plane_seed": 99}
    check(artifacts["exact"]["initialization"] is None
          and artifacts["race"]["initialization"] == transfer["initialization"] == initialization
          and transfer["manifest_sha256"] == race_hashes["manifest.json"]
          and transfer["tokenizer_sha256"] == race_hashes["tokenizer.json"] == exact_hashes["tokenizer.json"]
          and transfer["projection_probe"]["bitwise_equal"] is True
          and transfer["attention"] == RACE_ATTENTION and transfer["mode"] == "paper-ratio-fixed",
          f"D04 common-weight provenance does not match the pair at capacity {capacity}")
    mappings = transfer["mapped_tensors"]
    check(len(mappings) == len({tensor["path"] for tensor in mappings}) == 19
          and all(tensor["dtype"] == "f32" and tensor["layout"] == "row_major" for tensor in mappings),
          f"D04 mappings differ at capacity {capacity}")
    artifacts["exact"]["logical_cache_bytes"] = 8 * model["layers"] * model["kv_heads"] * capacity * model["head_dim"]
    slots = RACE_ATTENTION["tables"] * 2 ** RACE_ATTENTION["planes_per_table"]
    artifacts["race"]["logical_cache_bytes"] = 4 * model["layers"] * model["heads"] * slots * (1 + model["head_dim"])
    return {
        "artifacts": artifacts,
        "shared_projection_probe": transfer["projection_probe"],
        "mapped_tensors": {"count": len(mappings), "layout": "row_major", "dtype": "f32"},
    }


def expected_sequence(tokenizer, prompt_tokens):
    specials = tokenizer["special_ids"]
    reserved = set(specials.values())
    cycle = list(itertools.islice((token for token in range(len(tokenizer["vocabulary"]))
                                   if token not in reserved), 2))
    check(len(cycle) == 2, "verified tokenizer has fewer than two ordinary IDs")
    decode = list(itertools.islice(itertools.cycle(cycle), DECODE_STEPS))
    prompt = [specials["bos"], *itertools.islice(itertools.cycle(cycle), prompt_tokens - 1)]
    stream = b"".join(token.to_bytes(4, "little") for token in (*prompt, *decode))
    return {"bos": specials["bos"], "prompt_cycle": cycle, "forced_decode": decode}, sha256(stream).hexdigest()


def validate_route(report, route, fixture, tokenizer, prompt_tokens, repetitions, process_wall_ns):
    name = "exact" if route == "exact" else "race"
    artifact = fixture["artifacts"][name]
    hashes = artifact["digests"]
    config = artifact["config"]
    capacity = config["model"]["max_positions"]
    final_position = prompt_tokens + DECODE_STEPS
    expected_fields = {
        "schema_version": 1, "backend": "flex", "dtype": "f32", "route": route,
        "config": config, "initialization": artifact["initialization"],
        "manifest_sha256": hashes["manifest.json"], "config_sha256": hashes["config.json"],
        "tokenizer_sha256": hashes["tokenizer.json"], "model_sha256": hashes["model.bpk"],
        "logical_cache_bytes": artifact["logical_cache_bytes"], "prompt_tokens": prompt_tokens,
        "decode_steps": DECODE_STEPS, "final_position": final_position,
        "prefill_logit_rows": "all_appended_rows" if name == "exact" else "last_prompt_row",
        "warmup_repetitions": WARMUPS, "measured_repetitions": repetitions,
    }
    for field, expected in expected_fields.items():
        check(report[field] == expected, f"{route}, capacity {capacity} reports unexpected {field}")
    ids, input_hash = expected_sequence(tokenizer, prompt_tokens)
    check(report["token_ids"] == ids and report["input_ids_sha256"] == input_hash,
          f"{route}, capacity {capacity} used different prompt or forced IDs")

    measurement = report["measurement"]
    warm_rss, final_rss = (measurement[field] for field in ("warm_peak_rss_bytes", "final_peak_rss_bytes"))
    check(all(type(count) is int and count > 0 and count % 1024 == 0 for count in (warm_rss, final_rss))
          and measurement["observed_peak_rss_bytes"] == max(warm_rss, final_rss),
          f"{route}, capacity {capacity} reports invalid Linux VmHWM")
    samples = measurement["samples"]
    check(len(samples) == repetitions and all(len(sample["decode_one_ns"]) == DECODE_STEPS for sample in samples),
          f"{route}, capacity {capacity} sample count differs")
    prefill = [sample["prefill_ns"] for sample in samples]
    decode = [elapsed for sample in samples for elapsed in sample["decode_one_ns"]]
    check(sum(prefill) + sum(decode) <= process_wall_ns, f"{route}, capacity {capacity} summed timing exceeds process wall")
    for phase, observations, tokens in (("prefill", prefill, prompt_tokens * repetitions),
                                        ("decode_one", decode, DECODE_STEPS * repetitions)):
        check(all(type(elapsed) is int and elapsed > 0 for elapsed in observations),
              f"{route}, capacity {capacity} invalid {phase} sample")
        ordered = sorted(observations)
        count = len(ordered)
        stats = measurement[phase]
        check(stats["tokens"] == tokens and stats["latency_us"]["samples"] == count,
              f"{route}, capacity {capacity} incorrect {phase} token or sample count")
        for rank in (50, 95):
            expected_us = ordered[(rank * count + 99) // 100 - 1] / 1e3
            check(math.isclose(stats["latency_us"][f"p{rank}"], expected_us, rel_tol=1e-12),
                  f"{route}, capacity {capacity} incorrect {phase} p{rank}")
        check(math.isclose(stats["tokens_per_second"], tokens * 1e9 / sum(observations), rel_tol=1e-12),
              f"{route}, capacity {capacity} incorrect {phase} throughput")

    cutoff = None
    if final_position == capacity:
        cutoff = {
            "accepted_position": capacity, "proposed_end": capacity + 1, "kept_position": capacity,
            "typed_error": ("ExactCacheError::PositionLimit" if name == "exact"
                            else "PrefillError::Cache(CacheError::PositionLimit)"),
            "same_stamp_valid": None if name == "exact" else True,
            "summary_bits_unchanged": None if name == "exact" else True,
        }
    check(measurement["context_cutoff"] == cutoff, f"{route}, capacity {capacity} cutoff result differs")


def run_route(comparator, env, route, bundle, fixture, tokenizer, prompt_tokens, repetitions):
    command = [comparator, "--isolated", route, bundle, str(prompt_tokens), str(repetitions)]
    started = monotonic_ns()
    with subprocess.Popen(command, cwd=ROOT, env=env, encoding="utf-8",
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            stdout, stderr = process.communicate(timeout=TIMEOUT)
        except subprocess.TimeoutExpired as error:
            process.kill()
            _, stderr = process.communicate()
            raise RuntimeError(f"{route}, prompt {prompt_tokens} timed out\n{stderr}") from error
    elapsed = monotonic_ns() - started
    check(process.returncode == 0, f"{route}, prompt {prompt_tokens} failed\n{stderr}")
    report = json.loads(stdout)
    validate_route(report, route, fixture, tokenizer, prompt_tokens, repetitions, elapsed)
    return {"process_id": process.pid, "process_wall_ns": elapsed, "source": report}


def relative_results(routes):
    baseline = routes["composed-race"]["source"]["measurement"]
    ratios = {}
    for route in ("exact", "native-race"):
        measured = routes[route]["source"]["measurement"]
        ratios[route] = {
            "observed_peak_rss_ratio": measured["observed_peak_rss_bytes"] / baseline["observed_peak_rss_bytes"],
            **{f"{phase}_throughput_ratio": measured[phase]["tokens_per_second"] / baseline[phase]["tokens_per_second"]
               for phase in ("prefill", "decode_one")},
        }
    return ratios


def measure(training, comparator, capacities, repetitions, workspace, env):
    capacities_config = fixture_inputs(training, workspace, env)
    cases = []
    fixtures = []
    tokenizer_digest = digest(FIXTURES / "tokenizer.json")
    for capacity in capacities:
        root = workspace / str(capacity)
        fixture = prepare_pair(training, env, root, capacities_config, capacity)
        artifacts = fixture["artifacts"]
        check(artifacts["exact"]["digests"]["tokenizer.json"] == tokenizer_digest,
              f"exported tokenizer differs from the shared fixture at capacity {capacity}")
        fixtures.append({"context_capacity": capacity, **fixture})
        tokenizer = json.loads((root / "exact" / "tokenizer.json").read_bytes())
        prompts = [capacity - DECODE_STEPS]
        if capacity == max(CAPACITIES):
            prompts.append(16)
        for index, prompt_tokens in enumerate(prompts):
            rotation = (CAPACITIES.index(capacity) + index) % len(ROUTES)
            order = ROUTES[rotation:] + ROUTES[:rotation]
            routes = {}
            for route in order:
                print(f"Measuring {route}, capacity {capacity}, prompt {prompt_tokens}", flush=True)
                bundle = root / ("exact" if route == "exact" else "race")
                routes[route] = run_route(comparator, env, route, bundle, fixture, tokenizer, prompt_tokens, repetitions)
            cases.append({"context_capacity": capacity, "prompt_tokens": prompt_tokens,
                          "route_order": list(order), "routes": routes,
                          "ratios_to_composed_race": relative_results(routes)})
        for artifact, metadata in artifacts.items():
            check(bundle_digests(root / artifact) == metadata["digests"],
                  f"{artifact} export changed during cache benchmark at capacity {capacity}")
    return {
        "prepared_manifest_sha256": digest(capacities_config[0]),
        "tokenizer_sha256": tokenizer_digest,
        "training": {"split_seed": 17, "window": 4, "epochs": 1, "batch_size": 8,
                     "accumulation_steps": 4, "data_seed": 29, "weight_seed": 42, "plane_seed": 99},
        "fixtures": fixtures,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_binary", type=Path, help="release native-Flex/autodiff example binary")
    parser.add_argument("comparator_binary", type=Path, help="release native-Flex cache comparator")
    parser.add_argument("--output", required=True, type=Path, help="new YAML file under target/")
    parser.add_argument("--capacities", type=int, choices=CAPACITIES, nargs="+", default=CAPACITIES)
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Linux is required for process VmHWM reporting")
    training, comparator = args.training_binary.resolve(), args.comparator_binary.resolve()
    if training == comparator or not all(path.is_file() and os.access(path, os.X_OK)
                                        for path in (training, comparator)):
        parser.error("provide distinct executable training and comparator binaries")
    output = args.output.resolve()
    target = (ROOT / "target").resolve()
    if not output.is_relative_to(target) or output.suffix.lower() not in (".yaml", ".yml"):
        parser.error("--output must use a YAML extension and be under this checkout's target directory")
    if output.exists() or args.output.is_symlink():
        parser.error("--output must name a new file")
    if len(set(args.capacities)) != len(args.capacities) or not 1 <= args.repetitions <= 64:
        parser.error("capacities must be unique and --repetitions must be from 1 to 64")

    worker_environment = {name: os.environ.get(name, "4")
                          for name in ("CARGO_BUILD_JOBS", "RAYON_NUM_THREADS", "OMP_NUM_THREADS")}
    if any(not value.isdecimal() or int(value) <= 0 for value in worker_environment.values()):
        parser.error("worker environment values must be positive integers")
    env = {**os.environ, **worker_environment}
    execution = G03["execution_metadata"](comparator, worker_environment)
    execution["training_binary_sha256"] = digest(training)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="race-i02-cache-fixtures-") as directory:
        data = measure(training, comparator, args.capacities, args.repetitions, Path(directory), env)
    check(execution["binary_sha256"] == digest(comparator)
          and execution["training_binary_sha256"] == digest(training),
          "an executable changed during measurement")
    report = {
        "schema_version": 1,
        "execution": execution,
        "method": {
            "scope": "Single-request checked Flex CPU FP32 cache inference. This comparison uses different attention semantics for Exact and fixed PaperRatio.",
            "artifacts": "A seeded Exact smoke checkpoint is exported at each capacity from common data and settings. The RACE bundle is an immediate D04 transfer from that Exact export. Both RACE routes load the same verified immutable bundle.",
            "processes": "One fresh serial process per route, capacity, and prompt length. A new batch-one cache session is allocated outside each timed trial. The route order rotates by case.",
            "workload": "Each trial appends the same unpadded BOS-led cyclic prompt and then four forced IDs one at a time. Every committed position is checked. The largest capacity also has a 16-token prompt case.",
            "timing": "Time each checked call through returned logits, including its internal validation and finite-value check. Excludes model load, session allocation, sampling, extra host readback, and cutoff probes.",
            "prefill_logits": "Exact returns and checks logits for every appended row. Both RACE routes return and check the last prompt row. Exact Flex attention composes over its allocated K/V capacity and staging can copy full buffers.",
            "warmup_repetitions": WARMUPS,
            "measured_repetitions": args.repetitions,
            "percentiles": "Nearest rank in microseconds. Prefill has one sample per measured trial and decode pools four width-one samples per trial.",
            "throughput": "Actually committed input tokens per phase divided by its summed measured time. This measures forced decode kernel calls through the checked API, excluding token generation and transport.",
            "rss": "Maximum of the Linux process VmHWM readings after warmup and after the final timed trial. Includes startup, model, allocator, and workspaces. Readings are approximate and cutoff probes occur after both snapshots.",
            "context_cutoff": "At full capacity, attempt to append one additional ordinary ID. Observe the typed limit error and unchanged public cursor. RACE also verifies the old stamp and bitwise-preserved A/U; Exact K/V is private to its session.",
            "workspace": "The 512 MiB configured RACE logical admission budget and logical persistent cache bytes describe different quantities. These shapes and process peaks do not establish a physical memory limit or an unmeasured crossover.",
        },
        **data,
    }
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent) as pending:
        yaml.safe_dump(report, pending, sort_keys=False)
        pending.flush()
        os.link(pending.name, output)
    print(output)


if __name__ == "__main__":
    main()
