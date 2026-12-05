#!/usr/bin/env python3
"""Observe a matched, bounded TinyStories update prefix on the full prepared corpus."""

import argparse
import ctypes
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import runpy
import signal
import subprocess
import sys
from time import sleep


ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).with_name("race-tinystories-run.py")
GROUPS = 1024
BLOCK = 128
ROUTE_SECONDS = 360
POLL_SECONDS = 0.1


class Prefix:
    def __init__(self, settings):
        self.settings = settings
        self.workload = sha256()
        self.raw = sha256()
        self.windows = set()
        self.rows = []

    def collect(self, stream, observe):
        s = self.settings
        while len(self.rows) < GROUPS:
            offset = stream.tell()
            line = stream.readline()
            if not line.endswith(b"\n"):
                stream.seek(offset)
                break
            row = json.loads(line)
            step = len(self.rows) + 1
            selected = row["selected_windows"]
            micro = row["microbatches"]
            targets = row["supervised_count"]
            rate = s["RATE"] * min(step, s["WARMUP"]) / s["WARMUP"]
            s["require"](row["step"] == step and row["epoch"] == 1 and len(selected) == s["BATCH"]
                         and row["microbatch_count"] == len(micro) == 1 and micro[0]["selected_windows"] == selected
                         and row["input_count"] == micro[0]["input_count"] == micro[0]["supervised_count"] == targets
                         and len(selected) <= targets <= s["BATCH"] * s["CONTEXT"]
                         and math.isclose(row["applied_learning_rate"], rate)
                         and row["gradient_tensors"] > 0 and math.isfinite(row["nll_sum"]) and row["nll_sum"] >= 0,
                         f"invalid calibration update at step {step}")
            for window in selected:
                identity = (window["document_id"], window["start"])
                document, start = identity
                s["require"](isinstance(document, str) and document.startswith("0-train-")
                             and type(start) is int and start >= 0 and start % s["CONTEXT"] == 0
                             and identity not in self.windows, f"invalid or repeated window at step {step}")
                self.windows.add(identity)
            fields = [row[key] for key in ("step", "epoch", "selected_windows", "input_count", "supervised_count",
                                           "microbatch_count", "applied_learning_rate")]
            self.workload.update(json.dumps(fields, separators=(",", ":")).encode() + b"\n")
            self.raw.update(line)
            self.rows.append((observe(), targets))

    def metrics(self, train):
        s = self.settings
        warmup = s["WARMUP"]
        ns = s["NS"]
        warmup_ns = self.rows[warmup - 1][0]
        warmup_targets = sum(targets for _, targets in self.rows[:warmup])
        total_targets = sum(targets for _, targets in self.rows)
        measured_ns = self.rows[-1][0] - warmup_ns
        measured_targets = total_targets - warmup_targets
        planned_groups = math.ceil(train["windows"] / s["BATCH"])
        blocks = []
        for first in range(warmup, GROUPS, BLOCK):
            end = min(first + BLOCK, GROUPS)
            elapsed = self.rows[end - 1][0] - self.rows[first - 1][0]
            targets = sum(count for _, count in self.rows[first:end])
            blocks.append({"first_step": first + 1, "last_step": end, "elapsed_ns": elapsed, "targets": targets,
                           "targets_per_second": targets * ns / elapsed if elapsed else None})
        s["require"](measured_ns > 0 and measured_targets > 0, "post-warmup observation has no elapsed time or targets")
        return {"prefix_groups": GROUPS, "prefix_windows": len(self.windows), "prefix_targets": total_targets,
                "workload_sha256": self.workload.hexdigest(), "prefix_sha256": self.raw.hexdigest(),
                "warmup_groups": warmup, "warmup_targets": warmup_targets, "launch_through_warmup_ns": warmup_ns,
                "post_warmup_ns": measured_ns, "post_warmup_targets": measured_targets,
                "post_warmup_targets_per_second": measured_targets * ns / measured_ns,
                "post_warmup_blocks": blocks, "planned_epoch_groups": planned_groups,
                "planned_epoch_targets": train["targets"],
                "projection_by_groups_seconds": (warmup_ns + measured_ns * (planned_groups - warmup)
                                                 / (GROUPS - warmup)) / ns,
                "projection_by_targets_seconds": (warmup_ns + measured_ns * (train["targets"] - warmup_targets)
                                                  / measured_targets) / ns}


def child_limits(settings, deadline, memory):
    parent = os.getpid()
    libc = ctypes.CDLL(None, use_errno=True)

    def apply():
        # Keep the direct trainer tied to this controller even if the controller
        # receives SIGKILL. Linux preserves the real-time timer across exec.
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
            os._exit(125)
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.setitimer(signal.ITIMER_REAL, settings["remaining"](deadline))

    return apply


def observe_prefix(child, trace, prefix, settings, support, started, deadline, telemetry):
    trace_open_ns = None
    next_sample = 0
    samples = []
    stream = None
    clock = settings["clock"]
    try:
        while True:
            remaining = settings["remaining"](deadline)
            if stream is None and trace.is_file():
                stream = trace.open("rb")
                trace_open_ns = clock() - started
            if stream is not None:
                prefix.collect(stream, lambda: clock() - started)
            if len(prefix.rows) == GROUPS:
                stopped = clock()
                settings["require"](stopped < deadline and child.poll() is None,
                                    "trainer exited or reached its deadline at the cutoff")
                child.kill()
                return trace_open_ns, stopped, stream.tell(), samples
            if child.poll() is not None:
                raise ValueError(f"trainer exited ({child.returncode}) before the matched prefix")
            elapsed = clock() - started
            if elapsed >= next_sample:
                sample = support["proc_sample"](child.pid, elapsed)
                if sample is not None:
                    samples.append(sample)
                    telemetry.write(json.dumps(sample) + "\n")
                next_sample = elapsed + settings["NS"]
            sleep(min(POLL_SECONDS, remaining))
    finally:
        if stream is not None:
            stream.close()


def run_route(route, config, binary, data, out, environment, memory, settings, support):
    out.mkdir()
    trace = out / "steps.jsonl"
    save = out / "unexpected-full-epoch"
    config_path = out / "config.json"
    support["write_json"](config_path, config)
    s = settings
    command = list(map(str, (binary, "train-epochs", "--config", config_path, "--data", data["manifest"],
                             "--epochs", 1, "--batch-size", s["BATCH"], "--learning-rate", s["RATE"],
                             "--accumulation-steps", s["OPTIONS"]["accumulation_steps"], "--warmup-updates", s["WARMUP"],
                             "--data-seed", s["SEEDS"]["data_seed"], "--weight-seed", s["SEEDS"]["weight_seed"],
                             "--plane-seed", s["SEEDS"]["plane_seed"], "--length-aware", "--length-bucket-size", s["BUCKET"],
                             "--prefetch-batches", s["PREFETCH"], "--step-log", trace, "--save", save)))
    support["write_json"](out / "command.json", command)
    cgroup = support["cgroup_directory"]()
    names = ("cpu.stat", "memory.events")
    before = {name: support["integer_stats"](cgroup / name) for name in names}
    prefix = Prefix(s)
    with s["exclusive"](s["WORKER_LOCK"]) as lock, (out / "trainer.stdout").open("xb") as stdout, \
            (out / "trainer.stderr").open("xb") as stderr, \
            (out / "resources.jsonl").open("x", encoding="utf-8", buffering=1) as telemetry:
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        started_utc = support["now"]()
        started = s["clock"]()
        deadline = started + ROUTE_SECONDS * s["NS"]
        print(f"{route}: observe {GROUPS:,} committed updates, hard deadline {ROUTE_SECONDS}s", flush=True)
        child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stdout, stderr=stderr,
                                 pass_fds=(lock.fileno(),), preexec_fn=child_limits(s, deadline, memory))
        try:
            opened, stopped, offset, samples = observe_prefix(child, trace, prefix, s, support, started, deadline, telemetry)
        except (Exception, KeyboardInterrupt) as error:
            support["write_json"](out / "failure.json", {"error": str(error), "observed_groups": len(prefix.rows),
                                                        "wall_ns": s["clock"]() - started})
            raise
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
    wall = s["clock"]() - started
    s["require"](child.returncode == -signal.SIGKILL and not save.exists(), "expected deliberate prefix stop without epoch output")
    with trace.open("rb") as stream:
        stream.seek(offset)
        tail = stream.read()
    deltas = {name: support["counter_delta"](before[name], support["integer_stats"](cgroup / name)) for name in names}
    memory_events = deltas["memory.events"]
    report = {"route": route, "started_utc": started_utc, "wall_ns": wall, "returncode": child.returncode,
              "trace_open_observed_ns": opened, "launch_to_stop_signal_ns": stopped - started,
              "post_cutoff_complete_rows": tail.count(b"\n"), "post_cutoff_torn_bytes": len(tail.rsplit(b"\n", 1)[-1]),
              "trace_sha256": support["digest"](trace), "resources_sha256": support["digest"](out / "resources.jsonl"),
              "resources": {**support["usage_delta"](usage), "sample_count": len(samples),
                            "sampled_rss_peak_bytes": max((row["rss_bytes"] for row in samples if row["rss_bytes"] is not None), default=None),
                            "sampled_threads_peak": max((row["threads"] for row in samples if row["threads"] is not None), default=None),
                            "cgroup_cpu_delta": deltas["cpu.stat"], "cgroup_memory_delta": memory_events},
              **prefix.metrics(data["splits"]["train"])}
    support["write_json"](out / "report.json", report)
    s["require"](not any(memory_events.get(key, 0) for key in ("max", "oom", "oom_kill")),
                 f"memory boundary hit during {route}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-bounded-calibration", action="store_true", required=True,
                        help="Authorize only this bounded preflight while the scored campaign remains on hold")
    parser.add_argument("--data", type=Path, required=True, help="Verified prepared one-million-row manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="New directory below target/")
    parser.add_argument("--binary", type=Path, required=True, help="Flex/AD release trainer")
    parser.add_argument("--binary-sha256", required=True, help="SHA-256 from the reviewed release build")
    args = parser.parse_args()

    s = runpy.run_path(str(RUNNER))
    support, _, prep = s["support_functions"]()
    require, digest = s["require"], support["digest"]
    output, binary = args.output.resolve(), args.binary.resolve()
    require(output != s["TARGET"] and output.is_relative_to(s["TARGET"]) and not output.exists(),
            "output must be a new directory below target/")
    require(digest(binary) == args.binary_sha256, "trainer SHA-256 differs from its release build")
    host = support["capture_host"](binary, binary)
    host.pop("evaluator_sha256")
    require(host["worker_count"] == s["EFFECTIVE_CPUS"], "TinyStories worker admission failed")
    env = support["worker_environment"](host)
    env.update(RAYON_NUM_THREADS=str(s["WORKERS"]), OMP_NUM_THREADS=str(s["WORKERS"]))
    data = s["prepared_dataset"](args.data.resolve(), True, support, prep)
    configs = s["fixed_configs"](support)
    require(data["splits"]["train"]["windows"] > GROUPS * s["BATCH"], "prefix must end well before the epoch boundary")
    s["COORDINATION"].mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, s["interrupted"])
    with s["exclusive"](s["OWNER_LOCK"]):
        output.mkdir(parents=True)
        settings = {"scope": "bounded_calibration", "data": data, "routes": list(configs), "configs": configs,
                    "host": host, "options": s["OPTIONS"], "length_bucket_size": s["BUCKET"],
                    "prefetch_batches": s["PREFETCH"], "rayon_threads": s["WORKERS"], "poll_seconds": POLL_SECONDS,
                    "hard_wall_seconds_per_route": ROUTE_SECONDS, "calibrator_sha256": digest(Path(__file__)),
                    "campaign_runner_sha256": digest(RUNNER),
                    "method": "Observation time of complete committed step rows, with 128-group blocks after warmup.",
                    "projection_scope": "Descriptive prefix extrapolation including measured startup and warmup. "
                                        "Hourly recovery, checkpoint/export and evaluation are excluded and need separate allowance."}
        support["write_json"](output / "calibration.json", settings)
        results = {}
        for route, config in configs.items():
            require(digest(binary) == args.binary_sha256, "trainer changed before route launch")
            headroom = support["fit_memory_budget"]()
            result = run_route(route, config, binary, data, output / route, env,
                               headroom["process_address_limit_bytes"], s, support)
            require(digest(binary) == args.binary_sha256, "trainer changed during route")
            results[route] = {"memory_admission": headroom, **result}
        first, second = results.values()
        keys = ("workload_sha256", "prefix_groups", "prefix_windows", "prefix_targets", "post_warmup_targets")
        require(all(first[key] == second[key] for key in keys), "routes did not commit the same calibrated prefix")
        support["write_json"](output / "summary.json", {"schema_version": 1, **settings, "matched": True, "runs": results})
    print(f"Matched TinyStories calibration: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print(f"TinyStories calibration: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
