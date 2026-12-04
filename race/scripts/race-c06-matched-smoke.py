"""Verify matched Exact and PaperRatio training and held-out metrics on Flex."""

from copy import deepcopy
from hashlib import sha256
import json
from math import exp, isclose, isfinite
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "target/release/race-language-model"
FIXTURES = ROOT / "examples/race-language-model/fixtures"
UPDATES = 16
BATCH_SIZE = 8
EXPECTED_TRAIN_ORDER = "a0d088d8c3aad0518ca089ad063cf1db324eafbbd9b42a158f4dc18eb3391aae"


def run(*args, check=True):
    result = subprocess.run([BINARY, *args], capture_output=True, text=True, check=False)
    if check:
        assert result.returncode == 0, result.stderr
    return result


def window_id(row):
    return row["document_id"], row["start"]


def read_split(prepared, name):
    path = prepared / f"{name}.jsonl"
    return {window_id(row): len(row["tokens"]) - 1 for row in map(json.loads, path.read_text().splitlines())}


def verify_evaluation(metrics, target_count, batch_count):
    assert metrics["supervised_count"] == target_count
    assert metrics["batch_count"] == batch_count
    assert isfinite(metrics["nll_sum"]) and metrics["nll_sum"] > 0
    assert isclose(metrics["mean_nll"], metrics["nll_sum"] / target_count, rel_tol=1e-6)
    assert isclose(metrics["perplexity"], exp(metrics["mean_nll"]), rel_tol=1e-6)
    assert 0 <= metrics["correct_count"] <= target_count
    assert isclose(metrics["accuracy"], metrics["correct_count"] / target_count, abs_tol=1e-7)


def verify_workload(report, train, validation):
    assert report["batch_size"] == BATCH_SIZE and report["optimizer_steps"] == UPDATES
    assert report["window_width"] == 4
    assert report["optimizer"] == "adamw" and report["learning_rate"] == 0.001
    assert (report["data_seed"], report["weight_seed"], report["plane_seed"]) == (29, 42, 99)
    assert list(map(window_id, report["validation_windows"])) == list(validation)
    assert len(report["steps"]) == UPDATES
    train_order, total_targets, seen = [], 0, set()
    epoch = 1
    for index, step in enumerate(report["steps"], 1):
        assert (step["step"], step["epoch"]) == (index, epoch)
        windows = list(map(window_id, step["selected_windows"]))
        assert len(windows) == min(BATCH_SIZE, len(train) - len(seen))
        assert len(set(windows)) == len(windows) and not set(windows).intersection(seen)
        target_count = sum(train[window] for window in windows)
        assert step["supervised_count"] == step["input_count"] == target_count
        assert isfinite(step["mean_nll"]) and step["gradient_tensors"] > 0
        assert isclose(step["mean_nll"], step["nll_sum"] / target_count, rel_tol=1e-6)
        total_targets += target_count
        train_order.append(windows)
        seen.update(windows)
        if len(seen) == len(train):
            epoch += 1
            seen.clear()
    assert report["trained_supervised_count"] == report["trained_input_count"] == total_targets == 456
    order_bytes = json.dumps(train_order, separators=(",", ":")).encode()
    assert sha256(order_bytes).hexdigest() == EXPECTED_TRAIN_ORDER
    return train_order


def main():
    with TemporaryDirectory(dir=ROOT / "target", prefix="race-c06-") as directory:
        root = Path(directory)
        prepared = root / "prepared"
        manifest = prepared / "manifest.json"
        run(
            "prepare-data", "--input", FIXTURES / "documents.jsonl",
            "--tokenizer", FIXTURES / "tokenizer.json", "--output", prepared,
            "--window", "4", "--seed", "17",
        )
        train, validation = (read_split(prepared, name) for name in ("train", "validation"))
        assert (len(train), sum(train.values()), len(validation), sum(validation.values())) == (47, 166, 3, 11)
        assert {doc for doc, _ in train}.isdisjoint(doc for doc, _ in validation)
        run("--run-dir", root / "defaults")
        paper = json.loads((root / "defaults/resolved-config.json").read_text())
        exact = deepcopy(paper)
        exact["attention"] = {"mode": "exact"}
        exact["execution"].pop("reference_budget_bytes")

        args = (
            "train-smoke", "--data", manifest, "--updates", str(UPDATES),
            "--batch-size", str(BATCH_SIZE), "--learning-rate", "0.001",
            "--data-seed", "29", "--weight-seed", "42", "--plane-seed", "99",
        )
        matched = None
        for mode, config in (("exact", exact), ("paper_ratio", paper)):
            config_path = root / f"{mode}.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            def report(eval_batch_size):
                return json.loads(run(*args, "--config", config_path, "--eval-batch-size", str(eval_batch_size)).stdout)

            result = report(2)
            assert result["config"] == config
            assert result["manifest_sha256"] == sha256(manifest.read_bytes()).hexdigest()
            assert result["tokenizer_sha256"] == sha256((prepared / "tokenizer.json").read_bytes()).hexdigest()
            workload = verify_workload(result, train, validation)
            if matched is None:
                matched = workload, result["trained_supervised_count"], result["optimizer_config"]
            assert (workload, result["trained_supervised_count"], result["optimizer_config"]) == matched

            initial, final = (result[name] for name in ("initial_validation", "final_validation"))
            for metrics in (initial, final):
                verify_evaluation(metrics, 11, 2)
            assert final["mean_nll"] < initial["mean_nll"], (initial, final)

            regrouped = report(3)
            assert regrouped["steps"] == result["steps"]
            for name in ("initial_validation", "final_validation"):
                verify_evaluation(regrouped[name], 11, 1)
                assert isclose(result[name]["mean_nll"], regrouped[name]["mean_nll"], rel_tol=1e-6)
                assert result[name]["correct_count"] == regrouped[name]["correct_count"]

            print(
                f"{mode}: {UPDATES} updates on {result['trained_supervised_count']} targets; "
                f"held-out NLL {initial['mean_nll']:.8f} to {final['mean_nll']:.8f}, "
                f"perplexity {initial['perplexity']:.8f} to {final['perplexity']:.8f} on 11 targets."
            )

        held_out = prepared / "validation.jsonl"
        held_out.write_bytes(held_out.read_bytes() + b"\n")
        invalid = run(*args, check=False)
        assert invalid.returncode != 0 and "validation" in invalid.stderr.lower(), invalid

    print("Verified matched epoch order and optimizer settings, held-out batch invariance, and tamper rejection.")


if __name__ == "__main__":
    main()
