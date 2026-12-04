"""Verify native Exact-to-RACE initialization from a trained release export."""

from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "target/release/race-language-model"
FIXTURES = ROOT / "examples/race-language-model/fixtures"


def run(*args, check=True, binary=BINARY):
    result = subprocess.run([binary, *args], capture_output=True, text=True, check=False)
    if check:
        assert result.returncode == 0, result.stderr
    return result


def rejected(expected_error, *args):
    result = run(*args, check=False)
    assert result.returncode != 0 and expected_error in result.stderr.lower(), result
    assert not result.stdout.strip()


def contents(directory):
    return {member.name: member.read_bytes() for member in directory.iterdir()}


def main(training):
    assert training != BINARY.resolve()
    with TemporaryDirectory(dir=ROOT / "target", prefix="race-d04-") as directory:
        root = Path(directory)
        data, checkpoint, source, target = (root / name for name in ("data", "checkpoint", "exact", "race"))
        run(
            "prepare-data", "--input", FIXTURES / "documents.jsonl", "--tokenizer", FIXTURES / "tokenizer.json",
            "--output", data, "--window", "4", "--seed", "17",
        )
        run("--run-dir", root / "defaults")
        race = json.loads((root / "defaults/resolved-config.json").read_bytes())
        race["attention"]["beta"] = {"kind": "learned"}
        exact = deepcopy(race)
        exact["attention"] = {"mode": "exact"}
        exact["execution"].pop("reference_budget_bytes")
        exact_config = root / "exact.json"
        race_config = root / "race.json"
        exact_config.write_text(json.dumps(exact), encoding="utf-8")
        race_config.write_text(json.dumps(race), encoding="utf-8")
        run(
            "train-epochs", "--data", data / "manifest.json", "--config", exact_config,
            "--epochs", "1", "--save", checkpoint, "--batch-size", "8", "--accumulation-steps", "4",
            "--data-seed", "29", "--weight-seed", "42", binary=training,
        )
        run("export-model", "--checkpoint", checkpoint, "--output", source, binary=training)
        original = contents(source)
        source_manifest = json.loads(original["manifest.json"])
        assert source_manifest["schema_version"] == 1

        args = ("init-from-exact", "--source", source, "--config", race_config, "--plane-seed", "99")
        report = json.loads(run(*args, "--output", target).stdout)
        exported = contents(target)
        assert exported.keys() == {"manifest.json", "config.json", "tokenizer.json", "model.bpk"}
        assert exported["tokenizer.json"] == original["tokenizer.json"]
        assert json.loads(exported["config.json"]) == race
        manifest = json.loads(exported["manifest.json"])
        assert manifest["schema_version"] == 2
        assert report["initialization"] == manifest["initialization"] == {
            "kind": "from_exact", "source_manifest_sha256": sha256(original["manifest.json"]).hexdigest(),
            "source_model_sha256": source_manifest["model_record"]["sha256"], "plane_seed": 99,
        }
        assert report["mode"] == "paper-ratio-learned" and report["attention"] == race["attention"]
        assert report["manifest_sha256"] == sha256(exported["manifest.json"]).hexdigest()
        assert report["tokenizer_sha256"] == sha256(exported["tokenizer.json"]).hexdigest()

        mappings = report["mapped_tensors"]
        assert len({entry["path"] for entry in mappings}) == len(mappings) == 19
        assert all(entry["dtype"] == "f32" and entry["layout"] == "row_major" for entry in mappings)
        for projection in ("query", "key", "value", "output"):
            matches = [entry for entry in mappings if entry["path"].endswith(f".{projection}.weight")]
            assert len(matches) == 2 and all(entry["shape"] == [64, 64] for entry in matches)
        initialized = report["initialized_tensors"]
        assert len(initialized) == len({entry["path"] for entry in initialized}) == 4
        assert sorted(entry["shape"] for entry in initialized if entry["role"] == "frozen_planes") == [[3, 3, 16]] * 2
        assert sorted(entry["shape"] for entry in initialized if entry["role"] == "learned_theta") == [[1]] * 2
        probe = report["projection_probe"]
        assert probe["layers"] == 2 and probe["bitwise_equal"] is True
        assert probe["qkv_shape"] == [1, 4, probe["tokens"], 16]
        assert probe["output_shape"] == [1, probe["tokens"], 64]

        prompt = ("--tokens", "1,3,4,5", "--start-position", "2")
        exact_logits = json.loads(run("logits", "--model", source, *prompt, "--expect-mode", "exact").stdout)
        race_logits = json.loads(run("logits", "--model", target, *prompt, "--expect-mode", "paper-ratio-learned").stdout)
        assert all(isfinite(value) for value in race_logits["logits"])
        assert len(race_logits["logits"]) == 64 and race_logits["logits"] != exact_logits["logits"]

        incompatible = deepcopy(race)
        incompatible["model"].update(heads=2, kv_heads=2, head_dim=32, rotary_dim=32)
        incompatible_config = root / "incompatible.json"
        incompatible_config.write_text(json.dumps(incompatible), encoding="utf-8")
        invalid = root / "invalid"
        rejected("topology", "init-from-exact", "--source", source, "--config", incompatible_config, "--plane-seed", "99", "--output", invalid)
        assert not invalid.exists()
        rejected("exact", "init-from-exact", "--source", target, "--config", race_config, "--plane-seed", "99", "--output", invalid)
        assert not invalid.exists()
        rejected("directory", *args, "--output", target)
        assert contents(target) == exported and contents(source) == original

        tampered = root / "tampered"
        copytree(target, tampered)
        manifest["initialization"]["plane_seed"] = 100
        (tampered / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        rejected("provenance", "logits", "--model", tampered, *prompt)
        manifest.pop("initialization")
        manifest["schema_version"] = 1
        (tampered / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        rejected("role", "logits", "--model", tampered, *prompt)

    print("Copied 19 common tensors and preserved bitwise parity of both layers' shared projections.")
    print("Verified fresh RACE planes and learned theta descriptors, loadable v1 and v2 outputs, and source provenance.")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
