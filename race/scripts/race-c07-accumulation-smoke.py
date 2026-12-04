"""Compare token-weighted gradient accumulation and large-batch training on Flex."""

import json
from math import isclose
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "target/release/race-language-model"
FIXTURES = ROOT / "examples/race-language-model/fixtures"
GROUPS = (4, 2, 4, 2, 4)
TARGET_COUNTS = (112, 54, 112, 54, 124)


def run(*args, check=True):
    result = subprocess.run([BINARY, *args], capture_output=True, text=True, check=False)
    if check:
        assert result.returncode == 0, result.stderr
    return result


def main():
    help_text = run("train-smoke", "--help").stdout
    assert "Maximum train windows per microbatch" in help_text
    with TemporaryDirectory(dir=ROOT / "target", prefix="race-c07-") as directory:
        prepared = Path(directory) / "prepared"
        run(
            "prepare-data", "--input", FIXTURES / "documents.jsonl",
            "--tokenizer", FIXTURES / "tokenizer.json", "--output", prepared,
            "--window", "4", "--seed", "17",
        )
        args = (
            "train-smoke", "--data", prepared / "manifest.json", "--updates", str(len(GROUPS)),
            "--warmup-updates", "3", "--learning-rate", "0.001", "--eval-batch-size", "2",
            "--data-seed", "29", "--weight-seed", "42", "--plane-seed", "99",
        )

        def report(batch, accumulation):
            return json.loads(run(
                *args, "--batch-size", str(batch), "--accumulation-steps", str(accumulation),
            ).stdout)

        accumulated, large = report(8, 4), report(32, 1)
        assert accumulated["accumulation_steps"] == 4 and large["accumulation_steps"] == 1
        assert accumulated["warmup_updates"] == large["warmup_updates"] == 3
        assert accumulated["optimizer_steps"] == large["optimizer_steps"] == len(GROUPS)
        assert accumulated["trained_microbatches"] == sum(GROUPS)
        assert large["trained_microbatches"] == len(GROUPS)
        for name in ("config", "manifest_sha256", "tokenizer_sha256", "optimizer_config", "validation_windows"):
            assert accumulated[name] == large[name]
        total_targets = sum(TARGET_COUNTS)
        assert accumulated["trained_supervised_count"] == large["trained_supervised_count"] == total_targets
        assert accumulated["trained_input_count"] == large["trained_input_count"] == total_targets

        paired_steps = zip(accumulated["steps"], large["steps"], strict=True)
        for index, (micro_step, large_step) in enumerate(paired_steps, 1):
            assert micro_step["step"] == large_step["step"] == index
            assert micro_step["epoch"] == large_step["epoch"] == (index + 1) // 2
            assert micro_step["microbatch_count"] == GROUPS[index - 1]
            assert large_step["microbatch_count"] == 1
            assert micro_step["selected_windows"] == large_step["selected_windows"]
            group = micro_step["microbatches"]
            grouped_windows = [window for batch in group for window in batch["selected_windows"]]
            assert grouped_windows == micro_step["selected_windows"]
            expected_targets = TARGET_COUNTS[index - 1]
            assert sum(batch["supervised_count"] for batch in group) == expected_targets
            assert micro_step["supervised_count"] == large_step["supervised_count"] == expected_targets
            assert isclose(micro_step["mean_nll"], large_step["mean_nll"], rel_tol=1e-5)
            assert micro_step["applied_learning_rate"] == large_step["applied_learning_rate"]
            assert isclose(micro_step["applied_learning_rate"], 0.001 * min(index, 3) / 3, rel_tol=1e-12)

        for name in ("initial_validation", "final_validation"):
            assert accumulated[name]["supervised_count"] == large[name]["supervised_count"] == 11
            assert isclose(accumulated[name]["mean_nll"], large[name]["mean_nll"], rel_tol=1e-5)
        invalid = run(*args, "--accumulation-steps", "0", check=False)
        assert invalid.returncode != 0 and "accumulation" in invalid.stderr.lower(), invalid

    print(f"Matched {len(GROUPS)} updates on {sum(TARGET_COUNTS)} targets across groups {GROUPS}.")
    print("Short groups retained their epoch tails. Warmup, losses, and held-out scores matched the large batches.")


if __name__ == "__main__":
    main()
