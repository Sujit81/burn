"""Compare a verified epoch checkpoint resume with uninterrupted release training."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from shutil import copytree
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "target/release/race-language-model"
FIXTURES = ROOT / "examples/race-language-model/fixtures"
MEMBERS = {"manifest.json", "config.json", "tokenizer.json", "model.bpk", "optim.bpk", "progress.json"}
FIRST_RESUMED_GROUP = "2ef67ba06ffc442c52610d8b3a205aeec4aa96a81eb2f9fbc2ed879e15c5cfa8"


def run(*args, check=True):
    result = subprocess.run([BINARY, *args], capture_output=True, text=True, check=False)
    if check:
        assert result.returncode == 0, result.stderr
    return result


def prepare(directory, seed):
    run(
        "prepare-data", "--input", FIXTURES / "documents.jsonl",
        "--tokenizer", FIXTURES / "tokenizer.json", "--output", directory,
        "--window", "4", "--seed", str(seed),
    )
    return directory / "manifest.json"


def verify_bundle(path):
    files = {member.name: member.read_bytes() for member in path.iterdir()}
    assert files.keys() == MEMBERS
    manifest = json.loads(files["manifest.json"])
    assert manifest["schema_version"] == 1 and manifest["kind"] == "epoch_checkpoint"
    model = manifest["model"]
    entries = (manifest["progress"], manifest["optimizer"], model["config"], model["tokenizer"]["artifact"], model["model_record"])
    for entry in entries:
        member = files[entry["file"]]
        assert entry["bytes"] == len(member)
        assert entry["sha256"] == sha256(member).hexdigest()
    assert manifest["progress"]["file"] == "progress.json"
    assert manifest["optimizer"]["file"] == "optim.bpk"
    return files


def main():
    with TemporaryDirectory(dir=ROOT / "target", prefix="race-d02-") as directory:
        root = Path(directory)
        data = prepare(root / "prepared", 17)
        run("--run-dir", root / "defaults")
        config = json.loads((root / "defaults/resolved-config.json").read_bytes())
        config["attention"]["beta"] = {"kind": "learned"}
        config_path = root / "learned.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        args = (
            "train-epochs", "--data", data, "--config", config_path,
            "--batch-size", "8", "--accumulation-steps", "4", "--warmup-updates", "4",
            "--learning-rate", "0.001", "--data-seed", "29", "--weight-seed", "42", "--plane-seed", "99",
        )
        uninterrupted_path, first_path, resumed_path = (root / name for name in ("full", "first", "resumed"))
        full = json.loads(run(*args, "--epochs", "2", "--save", uninterrupted_path).stdout)
        first = json.loads(run(*args, "--epochs", "1", "--save", first_path).stdout)
        first_files = verify_bundle(first_path)
        resumed = json.loads(run(
            "resume", "--checkpoint", first_path, "--data", data,
            "--epochs", "1", "--save", resumed_path,
        ).stdout)
        assert first_files == verify_bundle(first_path)
        full_files, resumed_files = verify_bundle(uninterrupted_path), verify_bundle(resumed_path)
        assert json.loads(first_files["progress.json"]) == first["progress"]
        assert json.loads(full_files["progress.json"]) == full["progress"]
        assert json.loads(resumed_files["progress.json"]) == resumed["progress"]
        assert first["config"] == full["config"] == resumed["config"] == config
        assert resumed["initial_progress"] == first["progress"]
        assert resumed["progress"] == full["progress"]
        for epochs, progress in ((1, first["progress"]), (2, resumed["progress"])):
            assert progress["completed_epochs"] == epochs
            assert progress["schedule_step"] == progress["optimizer_steps"] == 2 * epochs
            assert progress["trained_windows"] == 47 * epochs
            assert progress["trained_microbatches"] == 6 * epochs
            assert progress["trained_input_count"] == progress["trained_supervised_count"] == 166 * epochs
            assert progress["manifest_sha256"] == sha256(data.read_bytes()).hexdigest()
            assert progress["tokenizer_sha256"] == sha256((data.parent / "tokenizer.json").read_bytes()).hexdigest()
        assert first["steps"] + resumed["steps"] == full["steps"]
        assert [step["step"] for step in full["steps"]] == [1, 2, 3, 4]
        assert [step["epoch"] for step in full["steps"]] == [1, 1, 2, 2]
        assert [step["microbatch_count"] for step in full["steps"]] == [4, 2, 4, 2]
        assert [step["supervised_count"] for step in full["steps"]] == [112, 54, 112, 54]
        next_step = resumed["steps"][0]
        order = json.dumps(next_step["selected_windows"], separators=(",", ":")).encode()
        assert sha256(order).hexdigest() == FIRST_RESUMED_GROUP
        assert isclose(next_step["applied_learning_rate"], 0.00075, rel_tol=1e-12)

        interrupted = root / "interrupted"
        copytree(first_path, interrupted, ignore=lambda _path, _names: ["manifest.json"])
        invalid = run("resume", "--checkpoint", interrupted, "--data", data, "--epochs", "1", check=False)
        assert invalid.returncode != 0 and "manifest" in invalid.stderr.lower(), invalid

        corrupted = root / "corrupted"
        copytree(first_path, corrupted)
        optimizer = corrupted / "optim.bpk"
        optimizer.write_bytes(optimizer.read_bytes() + b"\x00")
        invalid = run("resume", "--checkpoint", corrupted, "--data", data, "--epochs", "1", check=False)
        assert invalid.returncode != 0 and "optim" in invalid.stderr.lower(), invalid

        stale = prepare(root / "different-split", 18)
        invalid = run("resume", "--checkpoint", first_path, "--data", stale, "--epochs", "1", check=False)
        assert invalid.returncode != 0 and ("manifest" in invalid.stderr.lower() or "dataset" in invalid.stderr.lower()), invalid

    print("Resume replay matched four uninterrupted optimizer updates over 332 supervised targets.")
    print("The first resumed update used the same ordered group and 0.00075 learning rate.")
    print("Existing checkpoint bytes were preserved. Interrupted, corrupt and stale-data resumes were rejected.")


if __name__ == "__main__":
    main()
