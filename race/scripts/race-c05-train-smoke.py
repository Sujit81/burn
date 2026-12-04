"""Check one locked-release Flex training step against the prepared fixture."""

from copy import deepcopy
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "target/release/race-language-model"
FIXTURES = ROOT / "examples/race-language-model/fixtures"


def invoke(*args):
    return subprocess.run([BINARY, *args], capture_output=True, text=True, check=False)


def successful(*args):
    result = invoke(*args)
    assert result.returncode == 0, result.stderr
    return result.stdout


def main():
    with TemporaryDirectory(dir=ROOT / "target", prefix="race-c05-") as directory:
        root = Path(directory)
        prepared = root / "prepared"
        manifest_path = prepared / "manifest.json"
        successful(
            "prepare-data", "--input", FIXTURES / "documents.jsonl",
            "--tokenizer", FIXTURES / "tokenizer.json", "--output", prepared,
            "--window", "4", "--seed", "17",
        )
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        train_split = next(split for split in manifest["splits"] if split["name"] == "train")
        batch_size = train_split["window_count"]
        train_windows = [json.loads(line) for line in (prepared / "train.jsonl").read_text().splitlines()]
        train_window_ids = sorted((row["document_id"], row["start"]) for row in train_windows)

        successful("--run-dir", root / "defaults")
        paper = json.loads((root / "defaults/resolved-config.json").read_bytes())
        exact = deepcopy(paper)
        exact["attention"] = {"mode": "exact"}
        exact["execution"].pop("reference_budget_bytes")
        learned = deepcopy(paper)
        learned["attention"]["beta"] = {"kind": "learned"}

        args = (
            "train-step", "--data", manifest_path, "--batch-size", str(batch_size),
            "--learning-rate", "0.001", "--data-seed", "29",
            "--weight-seed", "42", "--plane-seed", "99",
        )
        selected_windows = None
        for mode, config in (("exact", exact), ("paper_fixed", paper), ("paper_learned", learned)):
            config_path = root / f"{mode}.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            report = json.loads(successful(*args, "--config", config_path))
            assert report["config"] == config
            assert report["optimizer_steps"] == 1
            assert report["gradient_tensors"] > 0
            assert report["learning_rate"] == 0.001
            assert (report["data_seed"], report["weight_seed"], report["plane_seed"]) == (29, 42, 99)
            assert report["batch_size"] == batch_size
            assert report["window_width"] == 4
            assert report["manifest_sha256"] == sha256(manifest_bytes).hexdigest()
            assert report["tokenizer_sha256"] == sha256((prepared / "tokenizer.json").read_bytes()).hexdigest()
            window_ids = [(row["document_id"], row["start"]) for row in report["selected_windows"]]
            assert sorted(window_ids) == train_window_ids
            if selected_windows is None:
                selected_windows = window_ids
            assert window_ids == selected_windows
            assert report["supervised_count"] == train_split["target_tokens"]
            assert isfinite(report["nll_sum"]) and report["nll_sum"] > 0
            assert isclose(
                report["mean_nll"], report["nll_sum"] / report["supervised_count"], rel_tol=1e-6,
            )
            if mode == "paper_fixed":
                assert json.loads(successful(*args, "--config", config_path)) == report
            print(f"{mode}: {report['supervised_count']} supervised targets, mean NLL {report['mean_nll']:.8f}")

        wrong = deepcopy(paper)
        wrong["model"]["vocab_size"] += 1
        wrong_config = root / "wrong-vocabulary.json"
        wrong_config.write_text(json.dumps(wrong), encoding="utf-8")
        result = invoke(*args, "--config", wrong_config)
        assert result.returncode != 0 and "vocab" in result.stderr.lower(), result

        tokenizer_path = prepared / "tokenizer.json"
        tokenizer_path.write_bytes(tokenizer_path.read_bytes() + b"\n")
        result = invoke(*args)
        assert result.returncode != 0 and "tokenizer" in result.stderr.lower(), result

    print("Matched run inputs and verified repeatability, vocabulary rejection, and tokenizer integrity.")


if __name__ == "__main__":
    main()
