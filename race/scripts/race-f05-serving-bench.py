"""Measure the local Flex service and matched-weight caches on the smoke model."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import platform
from select import select
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Barrier, Event, Thread
from time import monotonic_ns

import yaml


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "examples/race-language-model/fixtures"
WORKERS = 4
TIMEOUT = 60
MEMORY_POLL_SECONDS = 0.01
PLANE_SEED = 99
MIXES = {
    "short_solo": [(8, 8)],
    "heterogeneous_four_way": [(8, 8), (13, 12), (18, 16), (23, 20)],
    "near_context_four_way": [(44, 12), (49, 16), (53, 16), (59, 12)],
}
PATTERNS = [(3, 4, 5, 6), (7, 8, 9, 10), (11, 12, 13, 14), (15, 16, 17, 18)]
SEEDS = [41, 43, 47, 53]


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as source:
        return sha256(source.read()).hexdigest()


def run(binary, env, *args):
    result = subprocess.run([binary, *args], cwd=ROOT, env=env, capture_output=True,
                            text=True, timeout=TIMEOUT, check=False)
    check(result.returncode == 0, f"{binary.name} {args[0]} failed: {result.stderr}")
    return result.stdout


def prepare_pair(training, service, root, env):
    data = root / "data"
    checkpoint = root / "checkpoint"
    exact, race = root / "exact", root / "race"
    run(training, env, "prepare-data", "--input", FIXTURES / "documents.jsonl",
        "--tokenizer", FIXTURES / "tokenizer.json", "--output", data, "--window", "4", "--seed", "17")
    run(service, env, "--run-dir", root / "defaults")
    race_config = json.loads((root / "defaults/resolved-config.json").read_text())
    race_config["attention"] = {"mode": "race_paper_ratio", "semantics_version": 1,
                                "tables": 3, "planes_per_table": 3, "beta": {"kind": "fixed"}}
    exact_config = {**race_config, "attention": {"mode": "exact"},
                    "execution": {key: value for key, value in race_config["execution"].items()
                                  if key != "reference_budget_bytes"}}
    model = race_config["model"]
    check(model["max_positions"] == 64, "serving mixes require the pinned context-64 smoke settings")
    for name, config in [("exact", exact_config), ("race", race_config)]:
        (root / f"{name}.json").write_text(json.dumps(config), encoding="utf-8")
    run(training, env, "train-epochs", "--data", data / "manifest.json", "--config", root / "exact.json",
        "--epochs", "1", "--save", checkpoint, "--batch-size", "8", "--accumulation-steps", "4",
        "--data-seed", "29", "--weight-seed", "42")
    run(training, env, "export-model", "--checkpoint", checkpoint, "--output", exact)
    transfer = json.loads(run(service, env, "init-from-exact", "--source", exact,
                              "--config", root / "race.json", "--output", race,
                              "--plane-seed", str(PLANE_SEED)))
    fingerprints = {}
    manifests = {}
    for name, directory in [("exact", exact), ("race", race)]:
        manifest = json.loads((directory / "manifest.json").read_text())
        manifests[name] = manifest
        fingerprints[name] = {
            "manifest_sha256": digest(directory / "manifest.json"),
            "config_sha256": digest(directory / "config.json"),
            "model_sha256": digest(directory / "model.bpk"),
            "attention": manifest["attention"],
        }
        check(manifest["model"] == model, f"{name} geometry differs from the prepared model")
        check(manifest["config"]["sha256"] == fingerprints[name]["config_sha256"],
              f"{name} config digest mismatch")
        check(manifest["model_record"]["sha256"] == fingerprints[name]["model_sha256"],
              f"{name} record digest mismatch")
    tokenizer_sha = digest(race / "tokenizer.json")
    check(tokenizer_sha == digest(exact / "tokenizer.json"), "matched model tokenizers differ")
    check(all(manifest["tokenizer"]["artifact"]["sha256"] == tokenizer_sha for manifest in manifests.values()),
          "manifest tokenizer identity differs from the verified bytes")
    initialization = {
        "kind": "from_exact", "source_manifest_sha256": fingerprints["exact"]["manifest_sha256"],
        "source_model_sha256": fingerprints["exact"]["model_sha256"], "plane_seed": PLANE_SEED,
    }
    check(transfer["initialization"] == manifests["race"]["initialization"] == initialization,
          "RACE export does not declare the expected trained Exact source")
    check(transfer["manifest_sha256"] == fingerprints["race"]["manifest_sha256"]
          and transfer["tokenizer_sha256"] == tokenizer_sha and transfer["mode"] == "paper-ratio-fixed"
          and transfer["projection_probe"]["bitwise_equal"] is True, "native common-weight transfer probe failed")
    mappings = transfer["mapped_tensors"]
    check(len(mappings) == len({tensor["path"] for tensor in mappings}) == 19
          and all(tensor["dtype"] == "f32" and tensor["layout"] == "row_major" for tensor in mappings),
          "native common-weight mappings must be unique FP32 row-major tensors")
    cache_bytes = {
        "exact": 8 * model["layers"] * model["kv_heads"] * model["max_positions"] * model["head_dim"],
        "race": 4 * model["layers"] * model["heads"] * 3 * 2**3 * (1 + model["head_dim"]),
    }
    for name, count in cache_bytes.items():
        fingerprints[name]["logical_cache_bytes"] = count
    fixture = {
        "model": model,
        "training": {"split_seed": 17, "window": 4, "epochs": 1, "batch_size": 8,
                     "accumulation_steps": 4, "data_seed": 29, "weight_seed": 42,
                     "prepared_manifest_sha256": digest(data / "manifest.json")},
        "tokenizer_sha256": tokenizer_sha,
        "initialization": initialization,
        "shared_projection_probe": transfer["projection_probe"],
        "mapped_tensors": {"count": len(mappings), "dtype": "f32", "layout": "row_major"},
        **fingerprints,
    }
    return exact, race, fixture, json.loads((race / "tokenizer.json").read_text())


def compare_caches(binary, env, exact, race, fixture):
    result = json.loads(run(binary, env, exact, race))
    check(result["schema_version"] == 1 and result["backend"] == "flex" and result["dtype"] == "f32",
          "unexpected direct comparator schema or backend")
    check(result["model"] == fixture["model"] and result["tokenizer_sha256"] == fixture["tokenizer_sha256"],
          "direct comparator model or tokenizer mismatch")
    for mode in ("exact", "race"):
        check(all(result[mode][field] == value for field, value in fixture[mode].items()),
              f"direct {mode} comparator does not match the prepared export")
    check(result["warmup_repetitions"] > 0 and result["measured_repetitions"] > 0 and result["decode_steps"] > 0,
          "direct latency measurements need warmup and positive sample counts")
    check(result["latency_unit"] == "microseconds" and result["percentile_method"] == "nearest_rank",
          "unexpected direct comparator latency definition")
    check([row["prompt_tokens"] for row in result["measurements"]] == [4, 16, 32, 56],
          "direct comparator prompt sweep changed")
    for row in result["measurements"]:
        for mode in ("exact", "race"):
            for phase, multiplier in [("prefill", 1), ("decode_one", result["decode_steps"])]:
                latency = row[mode][phase]
                check(latency["samples"] == multiplier * result["measured_repetitions"]
                      and math.isfinite(latency["p50"]) and math.isfinite(latency["p95"])
                      and 0 < latency["p50"] <= latency["p95"], f"invalid direct comparator latency: {row}")
    return result


@contextmanager
def serve(binary, env, artifact, concurrency, stderr_path):
    with stderr_path.open("w+", encoding="utf-8") as errors, subprocess.Popen(
        [binary, "serve", "--model", artifact, "--listen", "127.0.0.1:0",
         "--max-sessions", str(concurrency), "--queue-capacity", str(concurrency), "--stream-capacity", "4"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=errors, text=True,
    ) as process:
        try:
            ready, _, _ = select([process.stdout], [], [], TIMEOUT)
            check(ready, "service did not announce its loopback address")
            address = process.stdout.readline().strip()
            check(address.startswith("127.0.0.1:"), f"unexpected service startup output: {address!r}")
            port = int(address.rsplit(":", 1)[1])
            check(0 < port < 65536, f"invalid bound port: {port}")
            yield process.pid, port
        except Exception as error:
            errors.seek(0)
            diagnostic = errors.read()
            raise RuntimeError(f"loopback measurement failed: {error}\n{diagnostic}") from error
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def healthy(port):
    connection = HTTPConnection("127.0.0.1", port, timeout=TIMEOUT)
    try:
        connection.request("GET", "/health")
        with connection.getresponse() as response:
            check(response.status == 200 and json.loads(response.read())["status"] == "ok",
                  f"loopback health was {response.status}")
    finally:
        connection.close()


def validate_report(report, fixture, tokenizer, payload, rendered, deltas):
    ids = report["generated_ids"]
    special = tokenizer["special_ids"]
    prompt = len(payload["tokens"])
    budget = payload["max_new_tokens"]
    room = fixture["model"]["max_positions"] - prompt
    check(report["mode"] == "paper-ratio-fixed"
          and report["manifest_sha256"] == fixture["race"]["manifest_sha256"]
          and report["tokenizer_sha256"] == fixture["tokenizer_sha256"], "wrong benchmark export identity")
    check(report["prompt_token_count"] == prompt
          and report["committed_position"] == prompt + max(0, len(ids) - 1)
          and report["logical_cache_bytes"] == fixture["race"]["logical_cache_bytes"],
          f"invalid prompt, position or cache accounting: {report}")
    check(0 <= len(ids) <= min(budget, room)
          and all(type(index) is int and 0 <= index < len(tokenizer["vocabulary"])
                  and index not in [special["pad"], special["bos"]] for index in ids)
          and special["eos"] not in ids[:-1], f"invalid emitted IDs: {report}")
    if ids and ids[-1] == special["eos"]:
        reason = "eos"
    elif len(ids) == budget:
        reason = "token_limit"
    else:
        check(len(ids) == room, f"generation ended before any limit: {report}")
        reason = "context_limit"
    check(report["stop_reason"] == reason, f"unexpected stopping reason: {report}")
    text = " ".join(tokenizer["vocabulary"][index] for index in ids if index != special["eos"])
    check(rendered == report["text"] == text and deltas == max(0, len(ids) - 1),
          f"stream text or token-event count does not match the report: {report}")


def timed_stream(port, barrier, payload, fixture, tokenizer):
    connection = HTTPConnection("127.0.0.1", port, timeout=TIMEOUT)
    encoded = json.dumps(payload).encode("utf-8")
    try:
        connection.connect()
        barrier.wait(timeout=TIMEOUT)
        sent = monotonic_ns()
        connection.request("POST", "/generate", encoded, {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status} generation failure: {response.read()!r}")
            check((response.getheader("Content-Type") or "").startswith("text/event-stream"),
                  "generation did not return SSE")
            event, data = None, []
            terminal = None
            report = None
            token_events = []
            pieces = []
            for raw in response:
                line = raw.decode("utf-8").rstrip("\r\n")
                if line.startswith("event:"):
                    event = line.removeprefix("event:").strip()
                elif line.startswith("data:"):
                    data.append(line.removeprefix("data:").lstrip())
                elif not line and data:
                    received = monotonic_ns()
                    check(terminal is None, "stream emitted another event after completion")
                    message = json.loads("\n".join(data))
                    if event == "delta":
                        check(isinstance(message["text"], str) and message["text"], "empty or invalid delta")
                        pieces.append(message["text"])
                        token_events.append(received)
                    elif event == "done":
                        report = message["report"]
                        pieces.append(message["delta"])
                        terminal = received
                    else:
                        raise RuntimeError(f"unexpected SSE event {event}: {message!r}")
                    event, data = None, []
            check(terminal is not None and not data, "stream closed without a complete terminal event")
            validate_report(report, fixture, tokenizer, payload, "".join(pieces), len(token_events))
            # The terminal event carries the last emitted ID, even if that ID is EOS with no text.
            if len(report["generated_ids"]) > len(token_events):
                token_events.append(terminal)
            return sent, terminal, token_events, report
    except BaseException:
        barrier.abort()
        raise
    finally:
        connection.close()


def sample_round(pool, port, payloads, fixture, tokenizer):
    barrier = Barrier(len(payloads))
    futures = [pool.submit(timed_stream, port, barrier, payload, fixture, tokenizer)
               for payload in payloads]
    return [future.result() for future in futures]


def process_memory(pid):
    fields = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in ("VmRSS", "VmHWM"):
            count, unit = value.split()
            check(unit == "kB", f"unexpected process memory unit {unit}")
            fields[name] = int(count)
    check(set(fields) == {"VmRSS", "VmHWM"}, f"could not read resident memory for service {pid}")
    return fields


@contextmanager
def observe_memory(pid):
    samples = [process_memory(pid)]
    quit_sampling = Event()
    failures = []

    def sample():
        while not quit_sampling.wait(MEMORY_POLL_SECONDS):
            try:
                samples.append(process_memory(pid))
            except Exception as error:
                failures.append(error)
                return

    worker = Thread(target=sample)
    worker.start()
    try:
        yield samples
    finally:
        quit_sampling.set()
        worker.join()
    if failures:
        raise failures[0]
    samples.append(process_memory(pid))


def percentiles_ns(observations):
    ordered = sorted(observations)
    check(ordered and ordered[0] >= 0, "missing or invalid latency samples")
    return {"samples": len(ordered), **{
        f"p{percentile}": round(ordered[math.ceil(percentile * len(ordered) / 100) - 1] / 1e6, 6)
        for percentile in (50, 95)
    }}


def measure_service(binary, env, artifact, fixture, tokenizer, workspace, rounds):
    results = []
    special = tokenizer["special_ids"]
    for name, mix in MIXES.items():
        lanes = len(mix)
        specifications = [
            {"prompt_tokens": width, "max_new_tokens": budget, "prompt_pattern_ids": list(pattern),
             "temperature": 0.9, "top_k": 16, "seed": seed}
            for (width, budget), pattern, seed in zip(mix, PATTERNS, SEEDS)
        ]
        payloads = [
            {"tokens": [special["bos"], *[pattern[index % len(pattern)] for index in range(width - 1)]],
             "max_new_tokens": budget, "temperature": 0.9, "top_k": 16, "seed": seed, "stream": True}
            for (width, budget), pattern, seed in zip(mix, PATTERNS, SEEDS)
        ]
        with serve(binary, env, artifact, lanes, workspace / f"{name}.stderr") as (pid, port):
            healthy(port)
            with ThreadPoolExecutor(max_workers=lanes) as pool:
                sample_round(pool, port, payloads, fixture, tokenizer)
                with observe_memory(pid) as memory:
                    timed = [sample_round(pool, port, payloads, fixture, tokenizer) for _ in range(rounds)]
            healthy(port)

        active_wall_ns = sum(max(reply[1] for reply in round_) - min(reply[0] for reply in round_)
                             for round_ in timed)
        check(active_wall_ns > 0, "empty timed serving workload")
        active_wall_s = active_wall_ns / 1e9
        replies = [reply for round_ in timed for reply in round_]
        first_token_ns = [events[0] - sent for sent, _, events, _ in replies if events]
        inter_token_ns = [b - a for _, _, events, _ in replies for a, b in zip(events, events[1:])]
        finish_ns = [terminal - sent for sent, terminal, _, _ in replies]
        counts = Counter(report["stop_reason"] for _, _, _, report in replies)
        emitted = sum(len(events) for _, _, events, _ in replies)
        check(emitted == sum(len(report["generated_ids"]) for _, _, _, report in replies),
              "time-stamped token events differ from the generated ID count")
        results.append({
            "mix": name,
            "requests_per_round": lanes,
            "request_specifications": specifications,
            "warm_requests_excluded": lanes,
            "measured_rounds": rounds,
            "http_200_responses": len(replies),
            "completed_requests": len(replies),
            "emitted_tokens": emitted,
            "stop_counts": dict(sorted(counts.items())),
            "latency_ms": {"first_token": percentiles_ns(first_token_ns),
                           "inter_token": percentiles_ns(inter_token_ns), "finish": percentiles_ns(finish_ns)},
            "concurrent_wall_seconds": round(active_wall_s, 9),
            "throughput": {"emitted_tokens_per_second": round(emitted / active_wall_s, 6),
                           "requests_per_second": round(len(replies) / active_wall_s, 6)},
            "server_memory_kib": {"after_warmup": memory[0], "end_of_measurement": memory[-1],
                                  "peak_sampled_VmRSS": max(row["VmRSS"] for row in memory),
                                  "process_VmHWM": max(row["VmHWM"] for row in memory), "samples": len(memory)},
            "logical_cache_bytes": {"per_request": fixture["race"]["logical_cache_bytes"],
                                    "sum_reported_per_round": sum(reply[3]["logical_cache_bytes"] for reply in timed[0])},
        })
    return results


def host_file(path):
    try:
        return Path(path).read_text().strip()
    except FileNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_binary", type=Path)
    parser.add_argument("service_binary", type=Path)
    parser.add_argument("comparator_binary", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="YAML output path under target/")
    parser.add_argument("--rounds", type=int, default=24, help="measured rounds per mix (default: 24)")
    args = parser.parse_args()
    binaries = [path.resolve(strict=True) for path in
                [args.training_binary, args.service_binary, args.comparator_binary]]
    if any(not path.is_file() or not os.access(path, os.X_OK) for path in binaries):
        parser.error("all binary paths must be executable files")
    output = args.output.resolve()
    if not output.is_relative_to((ROOT / "target").resolve()) or output == (ROOT / "target").resolve():
        parser.error("--output must be under this checkout's target directory")
    if output.suffix.lower() not in (".yaml", ".yml"):
        parser.error("--output must use a YAML extension")
    if args.rounds <= 0:
        parser.error("--rounds must be positive")

    output.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CARGO_BUILD_JOBS": str(WORKERS), "RAYON_NUM_THREADS": str(WORKERS),
           "OMP_NUM_THREADS": str(WORKERS)}
    with TemporaryDirectory(dir=output.parent, prefix="race-f05-fixture-") as directory:
        workspace = Path(directory)
        exact, race, fixture, tokenizer = prepare_pair(binaries[0], binaries[1], workspace, env)
        serving = measure_service(binaries[1], env, race, fixture, tokenizer, workspace, args.rounds)
        comparator = compare_caches(binaries[2], env, exact, race, fixture)
    result = {
        "schema_version": 1,
        "fixture": fixture,
        "execution": {
            "backend": "flex", "dtype": "f32", "worker_count": WORKERS, "http_transport": "loopback SSE",
            "platform": platform.platform(), "available_affinity_cpus": len(os.sched_getaffinity(0)),
            "cgroup_cpu_max": host_file("/sys/fs/cgroup/cpu.max"),
            "cgroup_memory_max": host_file("/sys/fs/cgroup/memory.max"),
            "binary_sha256": {name: digest(binary) for name, binary in zip(["training", "service", "comparator"], binaries)},
        },
        "method": {
            "scope": "Descriptive results for this small Flex smoke model and loopback host.",
            "prompt": "Verified BOS followed by cyclic repetition of each lane's recorded pattern to its prompt length.",
            "first_token": "Monotonic client time just before request send to the first complete SSE frame corresponding to an emitted token. TCP is preconnected.",
            "inter_token": "Successive complete SSE frames corresponding to emitted tokens. Deltas contain text only. The terminal report carries all IDs and its frame is timed for the final emitted token, including EOS.",
            "finish": "Request send to the complete terminal SSE frame. Reads through EOF verify completion outside this timestamp.",
            "concurrent_wall": "Sum of each measured round's earliest send to latest terminal arrival; excludes warmup, setup and inter-round gaps.",
            "throughput": "Offered concurrent client load over the summed active-round wall. The driver does not collect scheduler batch occupancy telemetry.",
            "http_completion": "Only HTTP 200 responses with a successful verified SSE terminal event are counted. Any HTTP, service or verification failure aborts the run.",
            "latency_percentiles": "Nearest rank over pooled event samples in each mix. Warm round excluded.",
            "memory": "Linux server-process VmRSS sampled after warmup and during measured rounds. VmHWM includes startup and warmup. RSS includes allocator and workspace; Python client and comparator memory are outside the service PID.",
            "memory_poll_interval_ms": MEMORY_POLL_SECONDS * 1000,
            "logical_cache": "Sum of independently reported persistent summary bytes for one round. It is distinct from process memory and does not assert simultaneous slot residency.",
            "direct_comparator": "In-process warmed cached Exact and RACE on the matched native exports, with boundaries reported by the comparator.",
        },
        "serving": serving,
        "direct_comparator": comparator,
    }
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            yaml.safe_dump(result, pending, sort_keys=False)
            pending.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    print(output)


if __name__ == "__main__":
    main()
