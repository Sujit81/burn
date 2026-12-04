"""Compare a trained checkpoint to a fresh plain-Flex inference process."""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from shutil import copytree
from struct import pack
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "examples/race-language-model/fixtures"
TOKENS = "1,3,4,5"
MODE = "paper-ratio-learned"


def run(binary, *args, check=True):
    result = subprocess.run([binary, *args], capture_output=True, text=True, check=False)
    if check:
        assert result.returncode == 0, result.stderr
    return result


def rejected(binary, expected_error, *args):
    result = run(binary, *args, check=False)
    assert result.returncode != 0 and expected_error in result.stderr.lower(), result
    assert not result.stdout.strip()


def mismatched_plane_shape(pack):
    metadata_end = 10 + int.from_bytes(pack[6:10], "little")
    metadata = pack[10:metadata_end]
    # Keep the plane descriptor and tensor payload lengths unchanged.
    original = b"\x65shape\x83\x03\x03\x10"  # [3, 3, 16]
    swapped = b"\x65shape\x83\x03\x10\x03"   # [3, 16, 3]
    assert metadata.count(original) == 2
    return pack[:10] + metadata.replace(original, swapped, 1) + pack[metadata_end:]


def main(training, inference):
    assert training.resolve() != inference.resolve()
    with TemporaryDirectory(dir=ROOT / "target", prefix="race-d03-") as directory:
        root = Path(directory)
        data, checkpoint, export = (root / name for name in ("data", "checkpoint", "export"))
        run(
            training, "prepare-data", "--input", FIXTURES / "documents.jsonl",
            "--tokenizer", FIXTURES / "tokenizer.json", "--output", data,
            "--window", "4", "--seed", "17",
        )
        run(training, "--run-dir", root / "defaults")
        config = json.loads((root / "defaults/resolved-config.json").read_bytes())
        config["attention"]["beta"] = {"kind": "learned"}
        config_path = root / "learned.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        run(
            training, "train-epochs", "--data", data / "manifest.json", "--config", config_path,
            "--epochs", "1", "--save", checkpoint, "--batch-size", "8", "--accumulation-steps", "4",
            "--data-seed", "29", "--weight-seed", "42", "--plane-seed", "99",
        )
        checkpoint_bytes = {path.name: path.read_bytes() for path in checkpoint.iterdir()}
        export_args = ("export-model", "--checkpoint", checkpoint)
        report = json.loads(run(
            training, *export_args, "--output", export, "--probe-tokens", TOKENS, "--start-position", "2",
        ).stdout)
        before = {path.name: path.read_bytes() for path in export.iterdir()}
        assert set(before) == {"manifest.json", "config.json", "tokenizer.json", "model.bpk"}
        assert report["mode"] == MODE and report["attention"] == config["attention"]
        assert report["source_completed_epochs"] == 1 and report["source_optimizer_steps"] == 2

        help_text = run(inference, "--help").stdout
        assert "logits" in help_text
        assert "export-model" not in help_text and "train-epochs" not in help_text
        probe_args = ("logits", "--model", export, "--tokens", TOKENS, "--start-position", "2")
        actual = json.loads(run(
            inference, *probe_args, "--expect-mode", MODE, "--tokenizer", export / "tokenizer.json",
        ).stdout)
        assert json.loads(run(inference, *probe_args).stdout) == actual
        for field in ("mode", "attention", "start_position", "token_count"):
            assert actual[field] == report["source_probe"][field]
        assert actual["start_position"] == 2 and actual["token_count"] == 4
        assert len(actual["logits"]) == config["model"]["vocab_size"] == 64
        assert all(isfinite(value) for value in actual["logits"])
        assert pack("<64f", *actual["logits"]) == pack("<64f", *report["source_probe"]["logits"])
        assert actual["manifest_sha256"] == report["manifest_sha256"] == sha256(before["manifest.json"]).hexdigest()
        assert actual["tokenizer_sha256"] == report["tokenizer_sha256"] == sha256(before["tokenizer.json"]).hexdigest()
        zero_offset = json.loads(run(inference, "logits", "--model", export, "--tokens", TOKENS).stdout)
        assert zero_offset["start_position"] == 0 and zero_offset["logits"] != actual["logits"]

        rejected(inference, "mode", *probe_args, "--expect-mode", "paper-ratio-fixed")
        tokenizer = json.loads(before["tokenizer.json"])
        words = tokenizer["vocabulary"]
        words[3], words[4] = words[4], words[3]
        incompatible = root / "other-tokenizer.json"
        incompatible.write_text(json.dumps(tokenizer), encoding="utf-8")
        rejected(inference, "tokenizer", *probe_args, "--tokenizer", incompatible)
        rejected(inference, "token", "logits", "--model", export, "--tokens", "1,64")
        rejected(inference, "position", "logits", "--model", export, "--tokens", TOKENS, "--start-position", "62")

        incomplete = root / "incomplete"
        copytree(export, incomplete, ignore=lambda _path, _names: ["model.bpk"])
        rejected(inference, "model.bpk", "logits", "--model", incomplete, "--tokens", TOKENS)
        corrupted = root / "corrupted"
        copytree(export, corrupted)
        (corrupted / "model.bpk").write_bytes(before["model.bpk"] + b"\0")
        rejected(inference, "checksum", "logits", "--model", corrupted, "--tokens", TOKENS)
        wrong_shape = root / "wrong-shape"
        copytree(export, wrong_shape)
        mutated = mismatched_plane_shape(before["model.bpk"])
        (wrong_shape / "model.bpk").write_bytes(mutated)
        manifest = json.loads(before["manifest.json"])
        manifest["model_record"]["sha256"] = sha256(mutated).hexdigest()
        (wrong_shape / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        rejected(inference, "shape mismatch", "logits", "--model", wrong_shape, "--tokens", TOKENS)

        invalid_export = root / "invalid-export"
        rejected(training, "token", *export_args, "--output", invalid_export, "--probe-tokens", "1,64")
        assert not invalid_export.exists()
        rejected(training, "directory", *export_args, "--output", export)
        assert before == {path.name: path.read_bytes() for path in export.iterdir()}
        assert checkpoint_bytes == {path.name: path.read_bytes() for path in checkpoint.iterdir()}

    print("Fresh plain Flex returned all 64 logits bit-for-bit from the learned PaperRatio checkpoint probe.")
    print("The diagnostic rejected incompatible modes, tokenizers and plane geometry, invalid prompts, and missing or corrupt files.")


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
