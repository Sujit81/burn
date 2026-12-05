#!/usr/bin/env python3
"""Run one registered frozen probe and record resource usage for its own child."""

import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[2]
POLL_SECONDS = 0.05
MAX_SPEC_BYTES = 256 * 1024
RUN_ID = re.compile(r"RACEEXP[0-9]{2}-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+-[1-9][0-9]*")
VM_HWM = re.compile(r"^VmHWM:[ \t]+([0-9]+) kB$", re.M)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_spec(path):
    with path.open("rb") as stream:
        content = stream.read(MAX_SPEC_BYTES + 1)
    if len(content) > MAX_SPEC_BYTES:
        raise ValueError("probe spec exceeds 256 KiB")
    spec = json.loads(content)
    if not isinstance(spec, dict):
        raise ValueError("probe spec must be a JSON object")
    run_id = spec.get("run_id")
    if not isinstance(run_id, str) or len(run_id) > 128 or not RUN_ID.fullmatch(run_id):
        raise ValueError("invalid frozen probe run_id")
    budget = spec.get("budget")
    if not isinstance(budget, dict):
        raise ValueError("probe spec must declare a budget")
    for field, required in (("batch_size", 1), ("rayon_workers", 3), ("omp_workers", 3)):
        if type(budget.get(field)) is not int or budget[field] != required:
            raise ValueError("frozen probes require batch one and three Rayon and OMP workers")
    for field, maximum in (("wall_seconds", 600), ("max_rss_bytes", 8 * 1024**3)):
        if type(budget.get(field)) is not int or not 0 < budget[field] <= maximum:
            raise ValueError(f"invalid frozen probe budget for {field}")
    return run_id, budget, sha256(content).hexdigest()


def sample_hwm(pid):
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        return 0
    match = VM_HWM.search(status)
    return int(match[1]) * 1024 if match else 0


def reap(process, flags):
    # Only wait4 reaps this PID. Setting returncode keeps the Popen destructor
    # from trying to wait again. No poll(), wait() or communicate() is used.
    pid, status, usage = os.wait4(process.pid, flags)
    if pid == 0:
        return None
    process.returncode = os.waitstatus_to_exitcode(status)
    return usage


def stop_and_reap(process):
    # The direct child is unreaped, so its isolated group ID cannot be recycled.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return reap(process, 0)


def supervise(argv, stdout, stderr, budget, environment):
    """Launch exactly one process and measure it through its own wait4 result."""
    process = None
    interrupted = None

    def request_stop(signum, _frame):
        nonlocal interrupted
        interrupted = signal.Signals(signum).name

    previous_handlers = {
        signum: signal.signal(signum, request_stop) for signum in (signal.SIGINT, signal.SIGTERM)
    }
    sampled_peak = 0
    cutoff = None
    try:
        with stdout.open("xb") as out, stderr.open("xb") as err:
            started = monotonic()
            process = subprocess.Popen(
                argv, env=environment, cwd=ROOT, stdout=out, stderr=err, start_new_session=True,
            )
            deadline = started + budget["wall_seconds"]
            while (usage := reap(process, os.WNOHANG)) is None:
                sampled_peak = max(sampled_peak, sample_hwm(process.pid))
                remaining = deadline - monotonic()
                if interrupted is not None:
                    cutoff = interrupted
                elif sampled_peak >= budget["max_rss_bytes"]:
                    cutoff = "RSS limit"
                elif remaining <= 0:
                    cutoff = "wall limit"
                if cutoff:
                    usage = stop_and_reap(process)
                    break
                sleep(min(POLL_SECONDS, remaining))
            wall_seconds = monotonic() - started
    finally:
        if process is not None and process.returncode is None:
            stop_and_reap(process)
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)

    wait4_peak = usage.ru_maxrss * 1024
    peak_rss = max(sampled_peak, wait4_peak)
    if cutoff is None:
        if interrupted is not None:
            cutoff = interrupted
        elif peak_rss >= budget["max_rss_bytes"]:
            cutoff = "RSS limit"
        elif wall_seconds > budget["wall_seconds"]:
            cutoff = "wall limit"
    return {
        "child_pid": process.pid,
        "exit_code": process.returncode,
        "cutoff": cutoff,
        "wall_seconds": wall_seconds,
        "cpu_seconds": usage.ru_utime + usage.ru_stime,
        "cpu_user_seconds": usage.ru_utime,
        "cpu_system_seconds": usage.ru_stime,
        "peak_rss_bytes": peak_rss,
        "wait4_peak_rss_bytes": wait4_peak,
        "sampled_vm_hwm_peak_bytes": sampled_peak,
        "telemetry_method": {
            "cpu": "Linux wait4 for the selected child PID; user plus system CPU time",
            "rss": "max of Linux wait4 ru_maxrss and sampled /proc child VmHWM, converted from KiB",
            "wall": "monotonic from child launch through reap",
            "sample_interval_seconds": POLL_SECONDS,
            "cutoff": "SIGKILL to the isolated process group when a deadline, RSS sample or signal is detected",
        },
    }


def publish(path, value):
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".runtime-", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="local release race-quality-experiment executable")
    parser.add_argument("spec", type=Path, help="registered JSON probe spec")
    parser.add_argument("target_parent", type=Path, help="parent of the new run directory under repo target/")
    args = parser.parse_args()
    try:
        if sys.platform != "linux":
            raise ValueError("frozen probe supervision requires Linux wait4 and procfs")
        run_id, budget, spec_sha256 = read_spec(args.spec)
        binary = args.binary.resolve(strict=True)
        spec = args.spec.resolve(strict=True)
        binary_sha256 = digest(binary)
        parent = args.target_parent.resolve()
        if not parent.is_relative_to((ROOT / "target").resolve()):
            raise ValueError("the run parent must be inside repo target/")
        run = parent / run_id
        run.mkdir(parents=True, exist_ok=False)
        stdout = run / "probe.jsonl"
        stderr = run / "stderr.log"
        argv = [str(binary), "--spec", str(spec), "probe"]
        environment = os.environ.copy()
        environment.pop("BURN_DEVICE", None)
        environment.update(RAYON_NUM_THREADS="3", OMP_NUM_THREADS="3")
        usage = supervise(argv, stdout, stderr, budget, environment)
        receipt = {
            "schema_version": 1,
            "run_id": run_id,
            "argv": argv,
            "binary_sha256": binary_sha256,
            "spec_file_sha256": spec_sha256,
            "platform": platform.platform(),
            "limits": budget,
            "workers": 3,
            **usage,
            "stdout": str(stdout),
            "stdout_sha256": digest(stdout),
            "stderr": str(stderr),
            "stderr_sha256": digest(stderr),
        }
        publish(run / "runtime.json", receipt)
        print(json.dumps(receipt, sort_keys=True))
        if usage["cutoff"] is not None or usage["exit_code"] != 0:
            with stderr.open("rb") as stream:
                stream.seek(max(stderr.stat().st_size - 4000, 0))
                print(stream.read().decode("utf-8", errors="replace"), file=sys.stderr)
            return 1
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
