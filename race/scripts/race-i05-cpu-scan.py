"""Compare the same composed Flex training workload before and after FP32 scan parallelism."""

import argparse
import os
from pathlib import Path
from runpy import run_path
from statistics import median

import yaml


G03 = run_path(str(Path(__file__).with_name("race-g03-training-bench.py")))
ROOT = G03["ROOT"]
WIDTHS = (64, 256, 1024, 2048)
ITERATIONS = 5


def workload(report):
    # Whole step appears in both reports. Compare the optimizer workload and numerical output.
    return (
        report["input_sha256"], report["lane_supervised_counts"], report["supervised_count"],
        report["config"], report["weight_seed"], report["plane_seed"],
        report["optimizer"], report["learning_rate"],
        [(sample["mean_nll"], sample["gradient_tensors"]) for sample in report["samples"]],
    )


def summary(rounds, side):
    runs = [row["runs"][side] for row in rounds]
    samples = [sample for run in runs for sample in run["source"]["samples"]]
    return {
        "sample_count": len(samples),
        "median_full_step_ms": median(sample["full_step_ns"] for sample in samples) / 1e6,
        "median_forward_ms": median(sample["forward_ns"] for sample in samples) / 1e6,
        "median_backward_ms": median(sample["backward_ns"] for sample in samples) / 1e6,
        "supervised_tokens_per_second": (
            1e9 * sum(run["measured_supervised_tokens"] for run in runs)
            / sum(run["measured_full_step_ns"] for run in runs)
        ),
        "max_observed_peak_rss_bytes": max(run["observed_peak_rss_bytes"] for run in runs),
    }


def compare(binaries, workers, rounds):
    env = {**os.environ, **workers}
    cases = []
    for width in WIDTHS:
        replicas = []
        for index in range(rounds):
            order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
            runs = {}
            for side in order:
                print(f"{side}, T={width}, round {index + 1}", flush=True)
                runs[side] = G03["run_route"](binaries[side], env, "composed-race", width, ITERATIONS)
            G03["check"](workload(runs["baseline"]["source"]) == workload(runs["candidate"]["source"]),
                         f"inputs, optimizer policy or measured numerical outputs differed at T={width}")
            replicas.append({"order": list(order), "runs": runs})
        baseline, candidate = (summary(replicas, side) for side in binaries)
        cases.append({
            "sequence_width": width, "rounds": replicas, "baseline": baseline, "candidate": candidate,
            "median_full_step_speedup": baseline["median_full_step_ms"] / candidate["median_full_step_ms"],
        })
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="pre-change release benchmark executable")
    parser.add_argument("candidate", type=Path, help="candidate release benchmark executable")
    parser.add_argument("--baseline-revision", required=True)
    parser.add_argument("--output", type=Path, required=True, help="new YAML report under target/")
    parser.add_argument("--rounds", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    binaries = {side: getattr(args, side).resolve() for side in ("baseline", "candidate")}
    if not all(path.is_file() and os.access(path, os.X_OK) for path in binaries.values()):
        parser.error("each executable must be a built release benchmark")
    execution = {
        side: G03["digest"](path) for side, path in binaries.items()
    }
    if len(set(execution.values())) != 2:
        parser.error("baseline and candidate must have distinct binary hashes")
    output = args.output.resolve()
    target = (ROOT / "target").resolve()
    if not output.is_relative_to(target) or output.suffix != ".yaml" or output.exists() or args.output.is_symlink():
        parser.error("--output must name a new .yaml file under target/")
    workers = {
        name: os.environ.get(name, "4") for name in ("CARGO_BUILD_JOBS", "RAYON_NUM_THREADS", "OMP_NUM_THREADS")
    }
    if len(set(workers.values())) != 1 or not all(n.isdecimal() and int(n) > 0 for n in workers.values()):
        parser.error("apply the same positive worker count to Cargo, Rayon and OpenMP")
    report = {
        "schema_version": 1,
        "baseline_revision": args.baseline_revision,
        "features": ["native-flex", "autodiff"],
        "binary_sha256": execution,
        "execution": G03["execution_metadata"](binaries["candidate"], workers),
        "method": {
            "route": "Composed learned PaperRatio with the G03 paired masked training fixture.",
            "processes": "Alternate pre-change and candidate in fresh serial processes, with the same settings and workload.",
            "rounds": args.rounds,
            "warmups": G03["WARMUPS"],
            "measured_updates_per_process": ITERATIONS,
            "scope": "Descriptive CPU full-step and phase timings from release benchmarks. Report equal measured losses and gradient counts.",
        },
        "cases": compare(binaries, workers, args.rounds),
    }
    G03["check"](execution == {side: G03["digest"](path) for side, path in binaries.items()},
                 "a benchmark executable changed during measurement")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(report, stream, sort_keys=False)
    print(output)


if __name__ == "__main__":
    main()
