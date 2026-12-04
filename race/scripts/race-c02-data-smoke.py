"""Verify the local prepared-data fixture through the Flex release binary."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "examples/race-language-model/fixtures"
BINARY = ROOT / "target/release/race-language-model"
SPLITS = ("train", "validation", "test")
WINDOW = 4
SEED = 17


def digest(data):
    return sha256(data).hexdigest()


def jsonl(data):
    return [json.loads(line) for line in data.splitlines()]


def prepare(output, *, seed=SEED, documents=None, tokenizer=None):
    return subprocess.run(
        [
            str(BINARY), "prepare-data",
            "--input", str(documents or FIXTURES / "documents.jsonl"),
            "--tokenizer", str(tokenizer or FIXTURES / "tokenizer.json"),
            "--output", str(output),
            "--seed", str(seed), "--window", str(WINDOW),
            "--source-revision", "fixture-v1", "--source-license", "MIT",
        ],
        capture_output=True, text=True, check=False,
    )


def verify(output, documents, tokenizer, seed):
    manifest_bytes = (output / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    assert (output / "manifest.sha256").read_text() == f"{digest(manifest_bytes)}  manifest.json\n"
    assert manifest["schema_version"] == 1
    assert manifest["split"]["seed"] == seed
    assert manifest["window"]["stride"] == manifest["window"]["max_targets"] == WINDOW
    source = (FIXTURES / "documents.jsonl").read_bytes()
    assert manifest["source"] == {
        "format": "utf8_jsonl", "text_field": "text", "sha256": digest(source),
        "bytes": len(source), "documents": len(documents), "excluded_documents": 0,
        "invalid_rows": 0, "declared_revision": "fixture-v1", "declared_license": "MIT",
    }
    original_tokenizer = (FIXTURES / "tokenizer.json").read_bytes()
    assert (output / "tokenizer.json").read_bytes() == original_tokenizer
    assert manifest["tokenizer"]["artifact"] == {
        "file": "tokenizer.json", "bytes": len(original_tokenizer),
        "sha256": digest(original_tokenizer),
    }
    assert manifest["tokenizer"]["vocab_size"] == len(tokenizer["vocabulary"]) == 64
    special = tokenizer["special_ids"]
    assert manifest["tokenizer"]["special_ids"] == special

    vocabulary = {word: index for index, word in enumerate(tokenizer["vocabulary"])}
    sequences = {
        row["id"]: [special["bos"], *(vocabulary[word] for word in row["text"].split()), special["eos"]]
        for row in documents
    }
    assert len(sequences) == len(documents)
    ranked = sorted(sequences, key=lambda doc: (digest(seed.to_bytes(8, "little") + doc.encode()), doc))
    assert len(ranked) >= 3, "The smoke fixture must exercise all three splits."
    holdout = max(1, len(ranked) // 10)
    expected_splits = (ranked[:-2 * holdout], ranked[-2 * holdout:-holdout], ranked[-holdout:])
    for name, document_ids, shard in zip(SPLITS, expected_splits, manifest["splits"], strict=True):
        assert shard["name"] == name and shard["document_ids"] == document_ids
        path = output / f"{name}.jsonl"
        data = path.read_bytes()
        assert shard["artifact"] == {"file": path.name, "bytes": len(data), "sha256": digest(data)}
        expected_rows = []
        for doc in document_ids:
            tokens = sequences[doc]
            for start in range(0, len(tokens) - 1, WINDOW):
                expected_rows.append({
                    "document_id": doc, "start": start, "tokens": tokens[start:start + WINDOW + 1],
                })
        assert jsonl(data) == expected_rows
        assert shard["window_count"] == len(expected_rows)
        assert shard["document_tokens"] == sum(len(sequences[doc]) for doc in document_ids)
        assert shard["stored_tokens"] == sum(len(row["tokens"]) for row in expected_rows)
        assert shard["target_tokens"] == sum(len(sequences[doc]) - 1 for doc in document_ids)
    return expected_splits


def main():
    documents = jsonl((FIXTURES / "documents.jsonl").read_bytes())
    tokenizer = json.loads((FIXTURES / "tokenizer.json").read_bytes())
    with TemporaryDirectory(dir=ROOT / "target", prefix="race-c02-") as directory:
        root = Path(directory)
        first, second, reseeded = (root / name for name in ("first", "second", "reseeded"))
        for output, seed in ((first, SEED), (second, SEED), (reseeded, SEED + 1)):
            result = prepare(output, seed=seed)
            assert result.returncode == 0, result.stderr
        ranks = verify(first, documents, tokenizer, SEED)
        assert ranks != verify(reseeded, documents, tokenizer, SEED + 1)
        original = {path.name: path.read_bytes() for path in first.iterdir()}
        assert original == {path.name: path.read_bytes() for path in second.iterdir()}

        result = prepare(first, seed=SEED + 1)
        assert result.returncode != 0
        assert original == {path.name: path.read_bytes() for path in first.iterdir()}
        bad_documents = root / "duplicates.jsonl"
        duplicate = {"id": "duplicate", "text": "  " + documents[0]["text"].replace(" ", "  ")}
        bad_documents.write_bytes((FIXTURES / "documents.jsonl").read_bytes().rstrip(b"\n")
                                  + b"\n" + json.dumps(duplicate).encode() + b"\n")
        invalid = root / "invalid"
        result = prepare(invalid, documents=bad_documents)
        assert result.returncode != 0 and "duplicate token sequence" in result.stderr
        assert not invalid.exists()

        bad_tokenizer = deepcopy(tokenizer)
        bad_tokenizer["special_ids"]["bos"] = tokenizer["special_ids"]["pad"]
        bad_path = root / "bad-tokenizer.json"
        bad_path.write_text(json.dumps(bad_tokenizer), encoding="utf-8")
        result = prepare(invalid, tokenizer=bad_path)
        assert result.returncode != 0 and "must be distinct" in result.stderr
        assert not invalid.exists()

        legacy = root / "legacy"
        subprocess.run([str(BINARY), "--run-dir", str(legacy)], check=True, capture_output=True)
        assert (legacy / "resolved-config.json").is_file()

    print(f"Reconstructed seed {SEED} train/validation/test counts: {tuple(map(len, ranks))}.")
    print("Verified tokenizer identity, per-shard digests, ordered document windows, and exact repeat bytes.")
    print("Reseeding changed split membership. Invalid inputs and existing outputs were rejected. The run-config CLI still works.")


if __name__ == "__main__":
    main()
