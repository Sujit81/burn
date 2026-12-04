"""Measure matched Exact and RACE training updates on CPU Flex."""

import argparse
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile
from time import monotonic_ns

import yaml


ROOT = Path(__file__).resolve().parents[2]
ROUTES = ("exact", "composed-race", "native-race")
DEFAULT_SEQUENCE_WIDTHS = (64, 256, 1024)
SEQUENCE_WIDTHS = (64, 128, 256, 512, 1024, 2048)
ROTATION_WIDTHS = (*DEFAULT_SEQUENCE_WIDTHS, 128, 512, 2048)
PHASES = ("forward", "backward", "optimizer", "full_step")
WORKERS = 4
WARMUPS = 2
DEFAULT_ITERATIONS = 5
TIMEOUT_SECONDS = 180
NLL_ABSOLUTE_TOLERANCE = 1e-4
WEIGHT_SEED = 42
PLANE_SEED = 99
LEARNING_RATE = 0.001
RACE_BUDGET_BYTES = 512 * 1024 * 1024
FIT_BUDGETS = (512 * 1024, 16 * 1024 * 1024)
MODEL = {
    "width": 64, "heads": 4, "kv_heads": 4, "head_dim": 16, "layers": 2,
    "ffn_width": 128, "vocab_size": 64, "rotary_dim": 16, "rotary_base": 10000,
}
RACE_ATTENTION = {
    "mode": "race_paper_ratio", "semantics_version": 1, "tables": 3,
    "planes_per_table": 3, "beta": {"kind": "learned"},
}


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def workload_sha256(lane_counts):
    """The paired workload has one final target ID after each lane's input span."""
    digest = sha256()
    for lane, supervised_count in enumerate(lane_counts):
        for position in range(supervised_count + 1):
            token_id = 3 + (position * 17 + lane * 23) % 61
            digest.update(token_id.to_bytes(4, "little"))
    return digest.hexdigest()


def run_route(binary, env, route, sequence_width, iterations):
    label = f"{route}, sequence width {sequence_width}"
    command = [binary, route, str(sequence_width), str(WARMUPS), str(iterations)]
    print(f"Measuring {label}", flush=True)
    started = monotonic_ns()
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, encoding="utf-8") as process:
        try:
            stdout, stderr = process.communicate(timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as error:
            process.kill()
            _, stderr = process.communicate()
            raise RuntimeError(f"{label} timed out after {TIMEOUT_SECONDS}s\n{stderr}") from error
    elapsed = monotonic_ns() - started
    check(process.returncode == 0, f"{label} exited {process.returncode}\n{stderr}")
    try:
        report = json.loads(stdout)
        validate_report(report, route, sequence_width, iterations, elapsed)
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"{label} returned invalid benchmark JSON: {error}") from error
    return {
        "process_id": process.pid,
        "process_wall_ns": elapsed,
        "source": report,
        **summarize(report),
    }


def validate_report(report, route, sequence_width, iterations, process_wall_ns):
    label = f"{route}, sequence width {sequence_width}"
    check(isinstance(report, dict), f"{label} report is not an object")
    check(report["schema_version"] == 1 and report["backend"] == "flex"
          and report["dtype"] == "f32" and report["route"] == route,
          f"{label} report identity, backend or dtype differs")
    check(report["tokens"] == sequence_width and report["warmups"] == WARMUPS
          and report["iterations"] == iterations and report["batch_size"] == 2,
          f"{label} workload geometry or iteration count differs")
    check(report["weight_seed"] == WEIGHT_SEED and report["plane_seed"] == PLANE_SEED
          and report["optimizer"] == "adamw_default" and report["learning_rate"] == LEARNING_RATE,
          f"{label} initialization or optimizer settings differ")
    config = report["config"]
    attention = {"mode": "exact"} if route == "exact" else RACE_ATTENTION
    budget = None if route == "exact" else RACE_BUDGET_BYTES
    check(config["schema_version"] == 1 and config["model"] == {**MODEL, "max_positions": sequence_width}
          and config["attention"] == attention and config["execution"]["device"] == "flex"
          and config["execution"].get("reference_budget_bytes") == budget,
          f"{label} decoder geometry, attention or execution config differs")
    lane_counts = [sequence_width, sequence_width - sequence_width // 8]
    check(report["lane_supervised_counts"] == lane_counts and report["supervised_count"] == sum(lane_counts)
          and report["input_sha256"] == workload_sha256(lane_counts),
          f"{label} synthetic raw IDs or supervised counts differ")
    bounds = report["timing_boundaries"]
    check(set(bounds) == {*PHASES, "synchronization"}
          and all(isinstance(value, str) and value for value in bounds.values())
          and isinstance(report["attention_path"], str) and report["attention_path"]
          and isinstance(report["memory_method"], str) and "/proc/self/status VmHWM" in report["memory_method"],
          f"{label} measured boundaries, attention path or memory method missing")

    warm_rss, peak_rss = report["warm_peak_rss_bytes"], report["peak_rss_bytes"]
    check(all(type(count) is int and count > 0 and count % 1024 == 0 for count in (warm_rss, peak_rss)),
          f"{label} reports invalid Linux resident high water")
    samples = report["samples"]
    check(isinstance(samples, list) and len(samples) == iterations, f"{label} measured sample count differs")
    for number, sample in enumerate(samples, WARMUPS + 1):
        step_label = f"{label}, update {number}"
        durations = [sample[f"{phase}_ns"] for phase in PHASES]
        check(all(type(duration) is int and duration > 0 for duration in durations)
              and sum(durations[:-1]) <= durations[-1], f"{step_label} reports inconsistent phase timing")
        nll = sample["mean_nll"]
        check(type(nll) in (int, float) and math.isfinite(nll) and nll > 0,
              f"{step_label} reports invalid mean NLL")
        count = sample["gradient_tensors"]
        check(type(count) is int and count > 0, f"{step_label} reports an invalid gradient count")
    check(sum(sample["full_step_ns"] for sample in samples) <= process_wall_ns,
          f"{label} measured time exceeds the child process wall time")
    check(len({sample["gradient_tensors"] for sample in samples}) == 1,
          f"{label} gradient counts differ between measured updates")


def percentiles(samples_ns):
    ordered = sorted(samples_ns)
    count = len(ordered)
    return {"samples": count, **{
        f"p{rank}": ordered[(rank * count + 99) // 100 - 1] / 1e6 for rank in (50, 95)
    }}


def summarize(report):
    samples = report["samples"]
    full_ns = sum(sample["full_step_ns"] for sample in samples)
    supervised = report["supervised_count"] * len(samples)
    return {
        "measured_updates": len(samples),
        "measured_supervised_tokens": supervised,
        "measured_full_step_ns": full_ns,
        "supervised_tokens_per_second": supervised * 1e9 / full_ns,
        "observed_peak_rss_bytes": max(report["warm_peak_rss_bytes"], report["peak_rss_bytes"]),
        "latency_ms": {phase: percentiles([sample[f"{phase}_ns"] for sample in samples])
                       for phase in PHASES},
    }


def compare_routes(routes, sequence_width):
    baseline = routes["composed-race"]
    expected = baseline["source"]
    for route, metrics in routes.items():
        source = metrics["source"]
        for field in ("input_sha256", "lane_supervised_counts", "supervised_count", "batch_size",
                      "warmups", "iterations", "weight_seed", "plane_seed", "optimizer",
                      "learning_rate", "timing_boundaries", "memory_method"):
            check(source[field] == expected[field],
                  f"{route}, sequence width {sequence_width} differs from composed RACE in {field}")
    native = routes["native-race"]["source"]
    errors = []
    for update, (actual, reference) in enumerate(zip(native["samples"], expected["samples"]), WARMUPS + 1):
        check(actual["gradient_tensors"] == reference["gradient_tensors"],
              f"native and composed gradient counts differ at sequence width {sequence_width}, update {update}")
        error = abs(actual["mean_nll"] - reference["mean_nll"])
        check(error <= NLL_ABSOLUTE_TOLERANCE,
              f"native and composed mean NLL differ by {error:.9g} at sequence width {sequence_width}, update {update}")
        errors.append({"optimizer_update": update, "absolute_mean_nll_error": error})

    relative = {}
    baseline_full = baseline["latency_ms"]["full_step"]
    for route in ("native-race", "exact"):
        result = routes[route]
        result_full = result["latency_ms"]["full_step"]
        relative[route] = {
            "peak_process_rss_ratio": result["observed_peak_rss_bytes"] / baseline["observed_peak_rss_bytes"],
            "supervised_throughput_ratio": (result["supervised_tokens_per_second"]
                                            / baseline["supervised_tokens_per_second"]),
            "full_step_p50_ratio": result_full["p50"] / baseline_full["p50"],
            "full_step_p95_ratio": result_full["p95"] / baseline_full["p95"],
        }
    return {
        "native_vs_composed_mean_nll": {
            "absolute_tolerance": NLL_ABSOLUTE_TOLERANCE,
            "max_absolute_error": max(row["absolute_mean_nll_error"] for row in errors),
            "per_measured_update": errors,
        },
        "ratios_to_composed_race": relative,
    }


def host_file(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None


def execution_metadata(binary, worker_environment):
    affinity = sorted(os.sched_getaffinity(0))
    cpu_info = host_file("/proc/cpuinfo") or ""
    cpu_model = next((line.partition(":")[2].strip() for line in cpu_info.splitlines()
                      if line.partition(":")[0].strip() == "model name"), platform.processor() or None)
    cpu_max = host_file("/sys/fs/cgroup/cpu.max")
    quota = None
    if cpu_max:
        limit, period = cpu_max.split()
        if limit != "max":
            quota = int(limit) / int(period)
    return {
        "backend": "flex", "dtype": "f32", "required_cargo_profile": "release",
        "binary_name": binary.name, "binary_sha256": digest(binary),
        "platform": platform.platform(), "machine": platform.machine(), "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(), "available_affinity_cpus": len(affinity),
        "affinity_cpu_ids": affinity, "cgroup_cpu_max": cpu_max, "cgroup_cpu_quota_cpus": quota,
        "cgroup_memory_max": host_file("/sys/fs/cgroup/memory.max"),
        "worker_count": int(worker_environment["RAYON_NUM_THREADS"]),
        "worker_environment": worker_environment,
    }


def measure(binary, sequence_widths, iterations, execution, env):
    cases = []
    timing_boundaries = None
    for sequence_width in sequence_widths:
        offset = ROTATION_WIDTHS.index(sequence_width) % len(ROUTES)
        order = ROUTES[offset:] + ROUTES[:offset]
        routes = {route: run_route(binary, env, route, sequence_width, iterations) for route in order}
        comparisons = compare_routes(routes, sequence_width)
        bounds = routes["exact"]["source"]["timing_boundaries"]
        check(timing_boundaries is None or bounds == timing_boundaries,
              f"timed boundaries changed at sequence width {sequence_width}")
        timing_boundaries = dict(bounds)
        cases.append({"sequence_width": sequence_width, "route_order": list(order),
                      "routes": routes, **comparisons})
    return {
        "schema_version": 1,
        "execution": execution,
        "method": {
            "processes": "One fresh serial subprocess per route and sequence width. Route order rotates by sequence width.",
            "workload": "Deterministic synthetic paired token IDs with right padding. Raw rows, seeds, geometry and AdamW settings match across routes at each width.",
            "workload_digest": "SHA-256 of concatenated unpadded lane IDs as little-endian u32, including each final paired target.",
            "optimizer": "Default AdamW settings with learning rate 0.001. Every warmup and measured sample runs a real update.",
            "warmup_updates_per_process": WARMUPS,
            "measured_updates_per_process": iterations,
            "timing_boundaries": timing_boundaries,
            "latency_percentiles": "Nearest rank of measured per-update wall durations in milliseconds. Raw samples are in nanoseconds.",
            "throughput": "Total supervised tokens in measured updates divided by the sum of their full-step wall times.",
            "memory": "Maximum of two Rust process VmHWM readings from Linux /proc/self/status, after warmup and after the final measured step. Linux RSS accounting is approximate and the readings can decrease slightly. Includes startup, warmup, model, allocator and workspaces.",
            "scope": "Descriptive single-host timings for these padded CPU Flex FP32 shapes. Exact is the matched masked-attention performance baseline with different semantics. Loss parity applies to native and composed RACE only.",
        },
        "cases": cases,
    }


def fit_estimates(route, tokens):
    """Independently calculate the logical bytes for the fixed learned sketch."""
    # [B,H,T,D] = [2,4,T,16], L=3, P=3, S=24, masked training.
    # RunConfig checks a composed B1 example even for the native model.
    configuration = 26_800 * tokens + 7_232
    if route == "composed-race":
        batched = 53_600 * tokens + 13_760
    else:
        # Per-token assignments/readout/mask storage, fixed assignment storage,
        # plus summary, suffix, row scratch, checkpoint and bounded replay.
        chunks = (tokens + 15) // 16
        batched = 19_460 * tokens + 696 + 32 * (832 + 408 * (chunks + min(tokens, 16)))
    return {"configuration": configuration, "batched_forward": batched}


def run_fit(binary, env, route, tokens, budget):
    print(f"Probing {route}, sequence width {tokens}, logical cap {budget} bytes", flush=True)
    command = [binary, "--fit", route, str(tokens), str(budget)]
    process = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, encoding="utf-8",
                             timeout=TIMEOUT_SECONDS, check=False)
    check(process.returncode == 0, f"fit probe failed ({process.returncode}): {process.stderr}")
    source = json.loads(process.stdout)
    check(source["schema_version"] == 1 and source["kind"] == "logical_budget_fit"
          and source["backend"] == "flex" and source["dtype"] == "f32" and source["route"] == route
          and source["tokens"] == tokens and source["budget_bytes"] == budget and source["batch_size"] == 2
          and source["weight_seed"] == WEIGHT_SEED and source["plane_seed"] == PLANE_SEED,
          "fit report identity or workload differs")
    config = {"schema_version": 1, "model": {**MODEL, "max_positions": tokens}, "attention": RACE_ATTENTION,
              "execution": {"device": "flex", "reference_budget_bytes": budget}}
    check(source["config"] == config, "fit report model, attention or execution setting differs")
    estimates = fit_estimates(route, tokens)
    blocking = next(((stage, cost) for stage, cost in estimates.items() if cost > budget), None)
    if blocking is None:
        counts = [tokens, tokens - tokens // 8]
        expected = {"status": "accepted", "stage": "batched_forward", "logits_shape": [2, tokens, MODEL["vocab_size"]],
                    "finite": True, "lane_supervised_counts": counts, "input_sha256": workload_sha256(counts)}
    else:
        stage, estimated = blocking
        expected = {"status": "rejected", "stage": stage, "error": "BudgetExceeded", "estimated_bytes": estimated,
                    "budget_bytes": budget}
    check(source["outcome"] == expected, f"fit outcome differs for {route}, T={tokens}, {budget} bytes: {source['outcome']}")
    return {"source": source, "modeled_estimates_bytes": estimates}


def measure_fit(binary, env):
    cases = []
    for budget in FIT_BUDGETS:
        for route in ("composed-race", "native-race"):
            rejected = next(tokens for tokens in range(1, max(SEQUENCE_WIDTHS) + 1)
                            if max(fit_estimates(route, tokens).values()) > budget)
            accepted = run_fit(binary, env, route, rejected - 1, budget)
            failure = run_fit(binary, env, route, rejected, budget)
            cases.append({"budget_bytes": budget, "route": route, "accepted": accepted, "rejected": failure})
    return {
        "method": "Each adjacent width runs in a fresh process with the same masked B2 FP32 Flex training inputs."
                  " Admission calls public Decoder::init and the selected training forward. An admitted probe checks all"
                  " logits for finiteness. Native includes its backward workspace in the forward admission estimate."
                  " These are typed logical model guards, separate from physical memory or a completed training step.",
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="built release race-train-bench executable")
    parser.add_argument("--output", type=Path, required=True, help="new YAML report path")
    parser.add_argument("--tokens", type=int, choices=SEQUENCE_WIDTHS, nargs="+", default=DEFAULT_SEQUENCE_WIDTHS,
                        help="sequence widths to measure (default: 64 256 1024)")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS,
                        help="measured updates per process after two warmups (default: 5)")
    parser.add_argument("--fit", action="store_true", help="also verify adjacent RACE logical workspace cutoffs")
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Linux is required for process resident high-water reporting")
    binary = args.binary.resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error("binary must be an executable file")
    output = args.output.absolute()
    if output.suffix.lower() not in (".yaml", ".yml"):
        parser.error("--output must use a YAML extension")
    if output.exists() or output.is_symlink():
        parser.error("--output must name a new file")
    if len(set(args.tokens)) != len(args.tokens) or not 1 <= args.iterations <= 50:
        parser.error("sequence widths must be unique and --iterations must be from 1 to 50")

    worker_environment = {
        name: os.environ.get(name, str(WORKERS))
        for name in ("CARGO_BUILD_JOBS", "RAYON_NUM_THREADS", "OMP_NUM_THREADS")
    }
    if any(not value.isdecimal() or int(value) <= 0 for value in worker_environment.values()):
        parser.error("workflow worker environment values must be positive integers")
    env = {**os.environ, **worker_environment}
    execution = execution_metadata(binary, worker_environment)
    report = measure(binary, args.tokens, args.iterations, execution, env)
    if args.fit:
        report["fit"] = measure_fit(binary, env)
    check(execution["binary_sha256"] == digest(binary), "benchmark executable changed during measurement")

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent) as pending:
        yaml.safe_dump(report, pending, sort_keys=False)
        pending.flush()
        os.link(pending.name, output)
    print(output)


if __name__ == "__main__":
    main()
