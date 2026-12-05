#!/usr/bin/env python3
"""Prepare pinned TinyStories rows and one shared byte-level BPE vocabulary."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from itertools import batched
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
URL = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REVISION}/data"
TRAIN = (
    ("train-00000-of-00004-2d5a1467fff1081b.parquet", "77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b"),
    ("train-00001-of-00004-5852b56a2bd28fd9.parquet", "e2f173a6dcc2b5895183e8ad376e115bd5c06764eb0cfc01ce1add156b2d017f"),
    ("train-00002-of-00004-a26307300439e943.parquet", "cac73cd1a0973a7fccde022a5a5c78f8ba58ea6849541835c58e7c5fc747f2ef"),
    ("train-00003-of-00004-d243063613e5a057.parquet", "862514ae75723ddd339337f1ef7617b88f82290dcddd57445e1d38d257ca7891"),
)
VALIDATION = ("validation-00000-of-00001-869c898b519ad725.parquet", "33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab")
CONTEXT = 4096
VOCABULARY = 4096
SPECIAL = {"pad": 0, "bos": 1, "eos": 2}
SPECIAL_TEXT = ["<pad>", "<bos>", "<eos>"]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def artifact(path):
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}


def download(cache, shard):
    name, expected = shard
    path = cache / name
    if path.is_file():
        if digest(path) != expected:
            raise ValueError(f"SHA-256 mismatch for cached {name}")
        return path
    temporary = None
    try:
        hasher = sha256()
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as stream:
            temporary = Path(stream.name)
            with urlopen(f"{URL}/{name}", timeout=60) as response:
                while block := response.read(2**20):
                    hasher.update(block)
                    stream.write(block)
        if hasher.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for downloaded {name}")
        temporary.replace(path)
        return path
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def rows(path, limit=None):
    import pyarrow.parquet as parquet

    position = 0
    for batch in parquet.ParquetFile(path).iter_batches(batch_size=1024, columns=["text"]):
        for text in batch.column(0).to_pylist():
            if position == limit:
                return
            yield position, text
            position += 1


def rejection_reason(text):
    if not isinstance(text, str):
        return "non_text"
    if not text.strip():
        return "blank_text"
    if any(special in text for special in SPECIAL_TEXT):
        return "literal_reserved_token"
    return None


def content_key(text):
    return sha256(" ".join(text.split()).encode()).digest()


def holdout(path, limit):
    by_text = {}
    rejected = []
    accepted = 0
    for identity, text in rows(path, limit):
        if reason := rejection_reason(text):
            rejected.append({"row": identity, "reason": reason})
            continue
        accepted += 1
        by_text.setdefault(content_key(text), (identity, text))
    ranked = sorted(by_text.items())
    if len(ranked) < 2:
        raise ValueError("at least two distinct official validation rows are required")
    partitions = []
    for prefix, name, chosen in ((1, "validation", ranked[::2]), (2, "test", ranked[1::2])):
        ordered = sorted(value for _, value in chosen)
        partitions.append((name, [(f"{prefix}-{name}-{i:08d}", text) for i, text in ordered]))
    return by_text.keys(), partitions, rejected, accepted - len(by_text)


def select_training(cache, pool, first, forbidden, limit, destination):
    import pyarrow.parquet as parquet

    count = 0
    excluded = 0
    used = []
    rejected = []
    scanned = {}
    pending = first
    with destination.open("x", encoding="utf-8") as selected:
        for index in range(len(TRAIN)):
            path = pending.result()
            used.append(artifact(path))
            next_shard = TRAIN[index + 1] if index + 1 < len(TRAIN) else None
            if next_shard and limit - count > parquet.ParquetFile(path).metadata.num_rows:
                pending = pool.submit(download, cache, next_shard)
            else:
                pending = None
            for position, text in rows(path):
                scanned[path.name] = position + 1
                if reason := rejection_reason(text):
                    rejected.append({"shard": path.name, "row": position, "reason": reason})
                    continue
                if content_key(text) in forbidden:
                    excluded += 1
                    continue
                selected.write(json.dumps([f"0-train-{index:02d}-{position:08d}", text]) + "\n")
                count += 1
                if count == limit:
                    return used, excluded, rejected, scanned
            if next_shard and pending is None:
                pending = pool.submit(download, cache, next_shard)
    raise ValueError(f"only {count} eligible training rows available, expected {limit}")


def selected_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def train_tokenizer(source, count, vocabulary):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocabulary, special_tokens=SPECIAL_TEXT,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tokenizer.train_from_iterator((text for _, text in selected_rows(source)), trainer=trainer, length=count)
    if tokenizer.get_vocab_size() != vocabulary:
        raise ValueError(f"selected rows could not train the required {vocabulary:,}-token vocabulary")
    if [tokenizer.token_to_id(token) for token in SPECIAL_TEXT] != list(SPECIAL.values()):
        raise ValueError("tokenizer assigned unexpected special token IDs")
    for text in ('One day, the fox ran.', 'Double  space,\nline break.', 'Café — 🦊'):
        if tokenizer.decode(tokenizer.encode(text).ids) != text:
            raise ValueError("byte-level BPE roundtrip failed")
    return tokenizer


def encode_split(directory, name, source, tokenizer, context):
    path = directory / f"{name}.jsonl"
    ids = []
    document_tokens = stored_tokens = window_count = 0
    with path.open("x", encoding="utf-8") as stream:
        for batch in batched(source, 128):
            encoded = tokenizer.encode_batch([text for _, text in batch], add_special_tokens=False)
            for (identity, _), document in zip(batch, encoded, strict=True):
                if any(token < 3 for token in document.ids):
                    raise ValueError(f"unexpected special token in {identity}")
                ids.append(identity)
                tokens = [SPECIAL["bos"], *document.ids, SPECIAL["eos"]]
                document_tokens += len(tokens)
                for start in range(0, len(tokens) - 1, context):
                    window = tokens[start:start + context + 1]
                    stream.write(json.dumps({"document_id": identity, "start": start, "tokens": window},
                                            separators=(",", ":")) + "\n")
                    stored_tokens += len(window)
                    window_count += 1
    return {"name": name, "document_ids": ids, "artifact": artifact(path), "window_count": window_count,
            "document_tokens": document_tokens, "stored_tokens": stored_tokens,
            "target_tokens": stored_tokens - window_count}


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, separators=(",", ":"), ensure_ascii=False)
        stream.write("\n")


def prepare(output, cache, train_rows, eval_rows, vocabulary, context):
    output.parent.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        directory = Path(temporary) / "bundle"
        directory.mkdir()
        source = directory / "selected-train.jsonl"
        with ThreadPoolExecutor(max_workers=2) as pool:
            validation = pool.submit(download, cache, VALIDATION)
            train = pool.submit(download, cache, TRAIN[0])
            validation = validation.result()
            forbidden, eval_splits, rejected_validation, duplicate_validation = holdout(validation, eval_rows)
            consumed, excluded, rejected_train, train_scan = select_training(
                cache, pool, train, forbidden, train_rows, source)
        print(f"Selected {train_rows:,} usable training rows. Fitting shared BPE.", flush=True)
        tokenizer = train_tokenizer(source, train_rows, vocabulary)
        codec = directory / "tinystories-bpe.json"
        tokenizer.save(str(codec))
        bridge = directory / "tokenizer.json"
        write_json(bridge, {"schema_version": 1, "kind": "whitespace",
                            "vocabulary": [*SPECIAL_TEXT, *(f"t{i}" for i in range(3, vocabulary))],
                            "special_ids": SPECIAL, "byte_bpe_sha256": digest(codec)})
        splits = [encode_split(directory, "train", selected_rows(source), tokenizer, context)]
        splits += [encode_split(directory, name, entries, tokenizer, context) for name, entries in eval_splits]
        lineage = directory / "source-lineage.json"
        write_json(lineage, {"revision": REVISION, "train": consumed, "validation": artifact(validation),
                             "train_selection": artifact(source), "excluded_train_overlap": excluded,
                             "train_scan_rows": train_scan, "rejected_train_rows": rejected_train,
                             "rejected_validation_rows": rejected_validation,
                             "validation_duplicate_rows": duplicate_validation,
                             "official_validation_scan_cap": eval_rows, "codec": artifact(codec)})
        write_json(directory / "manifest.json", {
            "schema_version": 2,
            "source": {"format": "tinystories-hf-parquet", "text_field": "text", "sha256": digest(lineage),
                       "bytes": sum(shard["bytes"] for shard in consumed) + validation.stat().st_size,
                       "documents": sum(len(split["document_ids"]) for split in splits),
                       "excluded_documents": 0, "invalid_rows": 0, "declared_revision": REVISION,
                       "declared_license": "CDLA-Sharing-1.0"},
            "tokenizer": {"schema_version": 1, "kind": "whitespace", "artifact": artifact(bridge),
                          "vocab_size": vocabulary, "special_ids": SPECIAL,
                          "unknown_tokens": "reject", "reserved_tokens_in_text": "reject"},
            "split": {"algorithm": "external-presplit-v1", "seed": 0,
                      "duplicate_documents": "preserve-source-rows"},
            "window": {"max_targets": context, "stride": context,
                       "special_token_placement": "bos_once_at_document_start_eos_once_at_document_end"},
            "splits": splits,
        })
        (directory / "manifest.sha256").write_text(f"{digest(directory / 'manifest.json')}  manifest.json\n")
        directory.rename(output)
    print(f"Prepared {train_rows:,} TinyStories training rows at {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / "target/race-performance/tinystories-cache")
    parser.add_argument("--train-rows", type=int, default=1_000_000)
    parser.add_argument("--eval-rows", type=int, help="Small-pilot cap on official validation rows")
    parser.add_argument("--vocabulary-size", type=int, default=VOCABULARY)
    parser.add_argument("--context", type=int, default=CONTEXT)
    args = parser.parse_args()
    output, cache = args.output.resolve(), args.cache.resolve()
    private = ROOT / "target"
    if any(path == private or not path.is_relative_to(private) for path in (output, cache)):
        parser.error("output and cache must be below the ignored repository target directory")
    if output.exists() or output == cache or output.is_relative_to(cache) or cache.is_relative_to(output):
        parser.error("output must be a new directory separate from the download cache")
    if not 1 <= args.train_rows <= 1_000_000 or (args.eval_rows is not None and args.eval_rows < 2):
        parser.error("train rows must be between one and 1,000,000 and eval rows must be at least two")
    if not 259 <= args.vocabulary_size <= VOCABULARY:
        parser.error("vocabulary size must be between 259 and 4096")
    if not 2 <= args.context <= CONTEXT:
        parser.error("context must be between 2 and 4096")
    prepare(output, cache, args.train_rows, args.eval_rows, args.vocabulary_size, args.context)


if __name__ == "__main__":
    main()
