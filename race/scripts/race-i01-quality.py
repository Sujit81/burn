"""Measure matched Flex perplexity and synthetic associative retrieval for Exact and RACE."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from random import Random
from statistics import median
import subprocess

import yaml


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "target"
TOKENIZER = ROOT / "examples/race-language-model/fixtures/tokenizer.json"
TOKENIZER_SHA256 = "36e964dea87ecbc7ffc0e94098e87581eb1d7068278260fe182330290ad7c61b"
SPLIT_SEED, CORPUS_SEED, PROBE_SEED = 17, 260401, 260402
SEEDS = (("seed-a", 29, 42, 99), ("seed-b", 113, 71, 163))
WINDOW, BATCH, EPOCHS, WARMUP = 64, 8, 8, 8
LR = 0.003
ADAMW = {"amsgrad": False, "beta_1": 0.9, "beta_2": 0.999, "cautious_weight_decay": False,
         "epsilon": 1e-5, "grad_clipping": None, "weight_decay": 0.0001}
LENGTHS = (32, 64, 128, 256)
SPLITS = ("train", "validation", "test")
PAD, BOS, EOS = 0, 1, 2
KEY_MARKER, VALUE_MARKER, QUERY_MARKER = 11, 12, 13
KEYS = (15, 16, 17, 18)
VALUES = tuple(range(3, 11))
FILLER = tuple(range(25, 36))
MODEL = {
    "width": 32, "heads": 2, "kv_heads": 2, "head_dim": 16, "layers": 2,
    "ffn_width": 64, "vocab_size": 64, "max_positions": 256,
    "rotary_dim": 16, "rotary_base": 10000,
}
VARIANTS = (
    ("exact", "exact", None),
    ("paper-p2-l2-fixed", "paper-ratio-fixed", (2, 2, "fixed")),
    ("paper-p3-l3-fixed", "paper-ratio-fixed", (3, 3, "fixed")),
    ("paper-p3-l3-learned", "paper-ratio-learned", (3, 3, "learned")),
)
WORKER_ENV = {name: "4" for name in ("CARGO_BUILD_JOBS", "RAYON_NUM_THREADS", "OMP_NUM_THREADS")}


def check(condition, evidence):
    if not condition:
        raise RuntimeError(evidence)


def digest(data):
    return sha256(data).hexdigest()


def json_line(value):
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode()


def write_json(path, value):
    with path.open("xb") as found:
        found.write(json_line(value))


def run(binary, *args, timeout=120):
    command = [str(binary), *map(str, args)]
    result = subprocess.run(command, cwd=ROOT, env={**os.environ, **WORKER_ENV},
                            capture_output=True, timeout=timeout, check=False)
    check(result.returncode == 0,
          f"{Path(binary).name} {args[0]} failed ({result.returncode}): {result.stderr.decode(errors='replace')}")
    return result.stdout


def read_json_report(binary, path, *args, timeout=120):
    output = run(binary, *args, timeout=timeout)
    if path is not None:
        path.write_bytes(output)
    report = json.loads(output)
    check(isinstance(report, dict), f"expected JSON object from {Path(binary).name} {args[0]}")
    return report


def filler(rng, length):
    runs = [rng.choice(FILLER) for _ in range((length + 3) // 4)]
    return [runs[index // 4] for index in range(length)]


def place_in_bands(rng, ids, begin, end, blocks):
    """Place each block inside one jittered, disjoint position band."""
    positions = []
    for band, block in enumerate(blocks):
        start = begin + (end - begin) * band // len(blocks)
        stop = begin + (end - begin) * (band + 1) // len(blocks)
        position = rng.randrange(start, stop - len(block) + 1)
        ids[position:position + len(block)] = block
        positions.append(position)
    return positions


def fact_blocks(order, mapping):
    return [[KEY_MARKER, key, VALUE_MARKER, mapping[KEYS.index(key)]] for key in order]


def make_documents(vocabulary, count, path):
    rng = Random(CORPUS_SEED)
    mappings = set()
    token_rows = {}
    with path.open("xb") as corpus:
        for index in range(count):
            mapping = tuple(rng.sample(VALUES, len(KEYS)))
            while mapping in mappings:
                mapping = tuple(rng.sample(VALUES, len(KEYS)))
            mappings.add(mapping)
            ids = filler(rng, WINDOW - 1)
            place_in_bands(rng, ids, 0, 46, fact_blocks(rng.sample(KEYS, len(KEYS)), mapping))
            query_keys = rng.sample(KEYS, len(KEYS))
            queries = [[QUERY_MARKER, key, mapping[KEYS.index(key)]] for key in query_keys]
            place_in_bands(rng, ids, 46, len(ids), queries)
            doc_id = f"association-{index:03d}"
            token_rows[doc_id] = [BOS, *ids, EOS]
            corpus.write(json_line({"id": doc_id, "text": " ".join(vocabulary[token] for token in ids)}))
    check(len({tuple(ids) for ids in token_rows.values()}) == count, "duplicate document token rows")
    return token_rows, mappings


def probe_mapping(rng, key, target_value, used):
    slot = KEYS.index(key)
    swap_slot = rng.choice([index for index in range(len(KEYS)) if index != slot])
    while True:
        values = rng.sample([value for value in VALUES if value != target_value], len(KEYS) - 1)
        values.insert(slot, target_value)
        alternate = values.copy()
        alternate[slot], alternate[swap_slot] = alternate[swap_slot], alternate[slot]
        primary, swapped = tuple(values), tuple(alternate)
        if primary not in used and swapped not in used:
            used.update((primary, swapped))
            return primary, swapped, KEYS[swap_slot]


def make_probes(documents, corpus_mappings, count):
    rng = Random(PROBE_SEED)
    used = set(corpus_mappings)
    probes = []
    seen = set()
    for length in LENGTHS:
        key_bands = [(key, band) for key in KEYS for band in range(4)] * 2
        targets = list(VALUES) * 4
        rng.shuffle(key_bands)
        rng.shuffle(targets)
        for index, ((key, band), target) in enumerate(zip(key_bands[:count], targets[:count])):
            mapping, swapped, swap_key = probe_mapping(rng, key, target, used)
            order = rng.sample([candidate for candidate in KEYS if candidate != key], len(KEYS) - 1)
            order.insert(band, key)
            ids = filler(rng, length)
            ids[0] = BOS
            ids[-2:] = [QUERY_MARKER, key]
            starts = place_in_bands(rng, ids, 1, length - 2, fact_blocks(order, mapping))
            alternate = ids.copy()
            for position, block in zip(starts, fact_blocks(order, swapped)):
                alternate[position + 3] = block[-1]
            probe = {
                "id": f"retrieval-{length:03d}-{index:02d}", "length": length,
                "target_key": key, "target": target, "counterfactual_target": swapped[KEYS.index(key)],
                "swap_key": swap_key, "fact_order": order, "fact_starts": starts,
                "observed_values": [mapping[KEYS.index(fact)] for fact in order], "target_band": band,
                "lag": length - 1 - (starts[band] + 3), "ids": ids, "counterfactual_ids": alternate,
            }
            verify_probe(probe, documents, corpus_mappings, seen)
            probes.append(probe)
    return probes


def verify_probe(probe, documents, corpus_mappings, seen):
    length, key, swap = probe["length"], probe["target_key"], probe["swap_key"]
    positions, order = probe["fact_starts"], probe["fact_order"]
    ids, other = probe["ids"], probe["counterfactual_ids"]
    check(Counter(ids) == Counter(other), "counterfactual changed token multiset")
    changed = [position for position, (a, b) in enumerate(zip(ids, other)) if a != b]
    check(changed == sorted([positions[order.index(item)] + 3 for item in (key, swap)]),
          "counterfactual changed tokens outside the two chosen fact values")
    for prompt, answer in ((ids, probe["target"]), (other, probe["counterfactual_target"])):
        check(len(prompt) == length <= MODEL["max_positions"] and prompt[0] == BOS
              and prompt[-2:] == [QUERY_MARKER, key] and prompt.count(QUERY_MARKER) == 1,
              "retrieval prompt boundary or query grammar differs")
        fact_positions = set()
        mapping = {}
        for fact_key, position in zip(order, positions):
            check(1 <= position <= length - 6 and prompt[position:position + 3] == [KEY_MARKER, fact_key, VALUE_MARKER],
                  "retrieval fact grammar differs")
            fact_positions.update(range(position, position + 4))
            mapping[fact_key] = prompt[position + 3]
        signature = tuple(mapping[item] for item in KEYS)
        check(len(set(signature)) == len(KEYS) and set(signature) <= set(VALUES)
              and mapping[key] == answer and signature not in corpus_mappings,
              "retrieval mapping, answer, or corpus isolation differs")
        check(all(token in FILLER for index, token in enumerate(prompt[1:-2], 1)
                  if index not in fact_positions) and prompt.count(answer) == 1,
              "retrieval filler exposes a mapped value")
        encoded = tuple(prompt)
        check(encoded not in seen
              and all(prompt != row[index:index + length] for row in documents.values()
                      for index in range(len(row) - length + 1)),
              "retrieval prompt is duplicated or present verbatim in the corpus")
        seen.add(encoded)


def verify_member(directory, artifact, filename):
    check(artifact["file"] == filename, f"expected canonical member {filename}")
    data = (directory / filename).read_bytes()
    check((len(data), digest(data)) == (artifact["bytes"], artifact["sha256"]),
          f"bundle member {directory / filename} disagrees with its manifest")
    return data


def verify_prepared(prepared, corpus, token_rows, tokenizer):
    payload = (prepared / "manifest.json").read_bytes()
    manifest = json.loads(payload)
    source = manifest["source"]
    check(manifest["schema_version"] == 1 and manifest["split"]["seed"] == SPLIT_SEED
          and manifest["window"]["max_targets"] == manifest["window"]["stride"] == WINDOW
          and (prepared / "manifest.sha256").read_bytes() == f"{digest(payload)}  manifest.json\n".encode()
          and (source["sha256"], source["bytes"]) == (digest(corpus), len(corpus))
          and source["documents"] == len(token_rows) and source["excluded_documents"] == source["invalid_rows"] == 0,
          "prepared dataset manifest disagrees with source, protocol or checksum")
    check(verify_member(prepared, manifest["tokenizer"]["artifact"], "tokenizer.json") == tokenizer
          and manifest["tokenizer"]["special_ids"] == {"pad": PAD, "bos": BOS, "eos": EOS}
          and manifest["tokenizer"]["vocab_size"] == MODEL["vocab_size"], "prepared tokenizer differs")
    ordered = sorted(token_rows, key=lambda name: (digest(SPLIT_SEED.to_bytes(8, "little") + name.encode()), name))
    held_out = len(ordered) // 10
    expected_sets = (ordered[:-2 * held_out], ordered[-2 * held_out:-held_out], ordered[-held_out:])
    check([shard["name"] for shard in manifest["splits"]] == list(SPLITS), "unexpected split layout")
    reports = {}
    for expected, shard in zip(expected_sets, manifest["splits"]):
        name = shard["name"]
        raw = verify_member(prepared, shard["artifact"], f"{name}.jsonl")
        rows = [json.loads(line) for line in raw.splitlines()]
        check(shard["document_ids"] == expected
              and rows == [{"document_id": doc_id, "start": 0, "tokens": token_rows[doc_id]} for doc_id in expected]
              and shard["window_count"] == len(expected)
              and shard["document_tokens"] == shard["stored_tokens"] == len(expected) * (WINDOW + 1)
              and shard["target_tokens"] == len(expected) * WINDOW,
              f"{name} differs from expected seeded, disjoint prepared windows")
        reports[name] = {"documents": len(expected), "windows": len(rows), "targets": shard["target_tokens"],
                         "sha256": shard["artifact"]["sha256"]}
    return {"manifest_sha256": digest(payload), "splits": reports}, expected_sets[0]


def settings(sketch):
    if sketch is None:
        attention, execution = {"mode": "exact"}, {"device": "flex"}
    else:
        planes, tables, beta = sketch
        attention = {"mode": "race_paper_ratio", "semantics_version": 1, "tables": tables,
                     "planes_per_table": planes, "beta": {"kind": beta}}
        execution = {"device": "flex", "reference_budget_bytes": 128 * 1024 * 1024}
    return {"schema_version": 1, "model": MODEL, "attention": attention, "execution": execution}


def verify_train(report, config, manifest_sha, train_documents, epochs, seeds):
    data_seed, weight_seed, plane_seed = seeds
    options = {"step": {"batch_size": BATCH, "learning_rate": LR, "data_seed": data_seed,
                        "weight_seed": weight_seed, "plane_seed": plane_seed},
               "accumulation_steps": 1, "warmup_updates": WARMUP}
    batches = math.ceil(len(train_documents) / BATCH)
    check(report["config"] == config, "training used a different model or execution config")
    progress = report["progress"]
    initial = report["initial_progress"]
    expected = {
        "schema_version": 1, "manifest_sha256": manifest_sha, "tokenizer_sha256": TOKENIZER_SHA256,
        "window_width": WINDOW, "completed_epochs": epochs, "optimizer_steps": epochs * batches,
        "trained_windows": epochs * len(train_documents), "trained_input_count": epochs * len(train_documents) * WINDOW,
        "trained_supervised_count": epochs * len(train_documents) * WINDOW, "trained_microbatches": epochs * batches,
        "schedule_step": epochs * batches, "optimizer_config": ADAMW, "options": options,
    }
    counters = ("completed_epochs", "optimizer_steps", "trained_windows", "trained_input_count",
                "trained_supervised_count", "trained_microbatches", "schedule_step")
    check(progress == expected and initial == {**expected, **dict.fromkeys(counters, 0)},
          "epoch progress or options disagree with the pinned workload")
    steps = report["steps"]
    check(len(steps) == epochs * batches, "training report has an incomplete step list")
    ordered, schedule = [], []
    for epoch in range(epochs):
        seen = []
        for batch in range(batches):
            offset = epoch * batches + batch
            step = steps[offset]
            selected = step["selected_windows"]
            count = min(BATCH, len(train_documents) - batch * BATCH) * WINDOW
            rate = step["applied_learning_rate"]
            check((step["step"], step["epoch"], step["microbatch_count"]) == (offset + 1, epoch + 1, 1)
                  and math.isclose(rate, LR * min((offset + 1) / WARMUP, 1), rel_tol=1e-12)
                  and step["input_count"] == step["supervised_count"] == count
                  and len(selected) == count // WINDOW and all(row["start"] == 0 for row in selected)
                  and len(step["microbatches"]) == 1 and step["microbatches"][0]["selected_windows"] == selected
                  and step["microbatches"][0]["input_count"] == step["microbatches"][0]["supervised_count"] == count
                  and step["gradient_tensors"] > 0 and math.isfinite(step["mean_nll"])
                  and math.isclose(step["mean_nll"], step["nll_sum"] / count, rel_tol=1e-6),
                  f"unexpected step workload or metric at epoch {epoch + 1}, batch {batch + 1}")
            seen.extend(row["document_id"] for row in selected)
            ordered.append(selected)
            schedule.append(rate)
        check(Counter(seen) == Counter(train_documents), f"epoch {epoch + 1} is not one train permutation")
    return {"progress": progress, "step_order_sha256": digest(json_line(ordered)),
            "learning_rate_schedule_sha256": digest(json_line(schedule))}


def verify_model_members(directory, manifest, config, tokenizer):
    check(manifest["schema_version"] == 1 and manifest["kind"] == "model_export"
          and manifest["position_policy"] == "absolute_zero_based"
          and manifest["attention"] == config["attention"] and manifest["model"] == config["model"]
          and "initialization" not in manifest, "model manifest does not describe this fresh training run")
    check(json.loads(verify_member(directory, manifest["config"], "config.json")) == config,
          "artifact configuration differs from training")
    check(verify_member(directory, manifest["tokenizer"]["artifact"], "tokenizer.json") == tokenizer
          and manifest["tokenizer"]["special_ids"] == {"pad": PAD, "bos": BOS, "eos": EOS},
          "artifact tokenizer differs from prepared data")
    verify_member(directory, manifest["model_record"], "model.bpk")


def verify_checkpoint(directory, config, tokenizer, progress):
    raw = (directory / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    check(manifest["schema_version"] == 1 and manifest["kind"] == "epoch_checkpoint",
          "unexpected checkpoint format")
    verify_model_members(directory, manifest["model"], config, tokenizer)
    check(json.loads(verify_member(directory, manifest["progress"], "progress.json")) == progress,
          "checkpoint progress differs from the training report")
    verify_member(directory, manifest["optimizer"], "optim.bpk")
    return digest(raw)


def verify_evaluation(report, config, dataset, manifest_sha):
    check(report["config"] == config and report["model_manifest_sha256"] == manifest_sha
          and report["dataset_manifest_sha256"] == dataset["manifest_sha256"]
          and report["tokenizer_sha256"] == TOKENIZER_SHA256,
          "evaluation is not bound to the trained export and prepared corpus")
    for name in ("validation", "test"):
        metrics = report[name]
        targets = dataset["splits"][name]["targets"]
        check(metrics["supervised_count"] == targets
              and metrics["batch_count"] == math.ceil(dataset["splits"][name]["windows"] / BATCH)
              and math.isfinite(metrics["nll_sum"]) and metrics["nll_sum"] >= 0
              and math.isclose(metrics["mean_nll"], metrics["nll_sum"] / targets, rel_tol=1e-6)
              and math.isclose(metrics["perplexity"], math.exp(metrics["mean_nll"]), rel_tol=1e-6)
              and 0 <= metrics["correct_count"] <= targets
              and math.isclose(metrics["accuracy"], metrics["correct_count"] / targets, abs_tol=1e-7),
              f"{name} perplexity/accuracy disagrees with actual scored token counts")
    return {name: report[name] for name in ("validation", "test")}


def score_probe(binary, export, mode, attention, manifest_sha, ids):
    report = read_json_report(binary, None, "logits", "--model", export, "--tokens", ",".join(map(str, ids)),
                              "--expect-mode", mode, "--tokenizer", TOKENIZER)
    check(report["manifest_sha256"] == manifest_sha and report["tokenizer_sha256"] == TOKENIZER_SHA256
          and report["mode"] == mode and report["attention"] == attention
          and report["start_position"] == 0 and report["token_count"] == len(ids)
          and len(report["logits"]) == MODEL["vocab_size"] and all(map(math.isfinite, report["logits"])),
          "retrieval logits disagree with expected export, profile or prompt")
    return report


def rank(scores, candidates, target):
    ordered = sorted(candidates, key=lambda token: (-scores[token], token))
    maximum = scores[ordered[0]]
    log_partition = math.log(math.fsum(math.exp(scores[token] - maximum) for token in ordered))
    return {"predicted_id": ordered[0], "target_rank": ordered.index(target) + 1,
            "target_nll": (maximum - scores[target]) + log_partition}


def probe_metrics(report, candidates, target):
    scores = report["logits"]
    return {"full": rank(scores, range(len(scores)), target), "observed": rank(scores, candidates, target)}


def retrieval_cells(probes, trials):
    reports = {}
    for length in LENGTHS:
        rows = [(probe, trial) for probe, trial in zip(probes, trials) if probe["length"] == length]
        count = len(rows)
        results = {"pairs": count}
        for label in ("full", "observed"):
            correct, modified_correct, both, follows, changes = 0, 0, 0, 0, 0
            original_nll, swapped_nll = [], []
            for probe, trial in rows:
                orig, cf = trial["original"][label], trial["counterfactual"][label]
                target, swapped_target = probe["target"], probe["counterfactual_target"]
                prediction, switched = orig["predicted_id"], cf["predicted_id"]
                correct += prediction == target
                modified_correct += switched == swapped_target
                both += prediction == target and switched == swapped_target
                follows += ((prediction, switched) in ((target, swapped_target), (swapped_target, target)))
                changes += prediction != switched
                original_nll.append(orig["target_nll"])
                swapped_nll.append(cf["target_nll"])
            results[label] = {
                "top1_correct": correct, "top1_accuracy": correct / count,
                "mean_target_nll": math.fsum(original_nll) / count,
                "counterfactual_top1_correct": modified_correct, "counterfactual_top1_accuracy": modified_correct / count,
                "counterfactual_mean_target_nll": math.fsum(swapped_nll) / count,
                "both_correct": both, "both_correct_rate": both / count,
                "followed_swap": follows, "followed_swap_rate": follows / count, "prediction_changed": changes,
            }
        reports[length] = results
    return reports


def describe_probes(probes, standard):
    results = {}
    for length in LENGTHS:
        cells = [probe for probe in probes if probe["length"] == length]
        targets = Counter(probe["target"] for probe in cells)
        swaps = Counter(probe["counterfactual_target"] for probe in cells)
        positions = Counter(probe["target_band"] for probe in cells)
        keys = Counter(probe["target_key"] for probe in cells)
        count = len(cells)
        if standard:
            pair_counts = Counter((probe["target_key"], probe["target_band"]) for probe in cells)
            check(count == 32 and pair_counts == dict.fromkeys(((key, band) for key in KEYS for band in range(4)), 2)
                  and targets == dict.fromkeys(VALUES, 4), f"unbalanced standard probe design at length {length}")
        lags = [probe["lag"] for probe in cells]
        results[length] = {
            "pairs": count, "target_key_counts": dict(sorted(keys.items())), "target_band_counts": dict(sorted(positions.items())),
            "target_value_counts": dict(sorted(targets.items())), "counterfactual_target_counts": dict(sorted(swaps.items())),
            "lag_tokens": {"min": min(lags), "median": median(lags), "max": max(lags)},
            "original_shortcuts": {
                "first_fact_accuracy": sum(probe["target"] == probe["observed_values"][0] for probe in cells) / count,
                "last_fact_accuracy": sum(probe["target"] == probe["observed_values"][-1] for probe in cells) / count,
                "lowest_id_observed_accuracy": sum(probe["target"] == min(probe["observed_values"]) for probe in cells) / count,
                "best_constant_id_accuracy": max(targets.values()) / count,
            },
        }
    return results


def measure_run(binary, evaluator, directory, prepared, dataset, train_documents, tokenizer, probes, seed, variant, epochs):
    _, data_seed, weight_seed, plane_seed = seed
    label, mode, sketch = variant
    print(f"Training and scoring {seed[0]} {label}", flush=True)
    directory.mkdir()
    config, config_path = settings(sketch), directory / "run.json"
    write_json(config_path, config)
    data = prepared / "manifest.json"
    checkpoint, export = directory / "checkpoint", directory / "model"
    train_path, export_path = directory / "train-report.json", directory / "export-report.json"
    training = read_json_report(
        binary, train_path, "train-epochs", "--data", data, "--config", config_path, "--batch-size", BATCH,
        "--learning-rate", LR, "--data-seed", data_seed, "--weight-seed", weight_seed, "--plane-seed", plane_seed,
        "--accumulation-steps", 1, "--warmup-updates", WARMUP, "--epochs", epochs, "--save", checkpoint, timeout=1200,
    )
    workload = verify_train(training, config, dataset["manifest_sha256"], train_documents,
                            epochs, (data_seed, weight_seed, plane_seed))
    checkpoint_sha = verify_checkpoint(checkpoint, config, tokenizer, workload["progress"])
    source_probe = probes[0]["ids"]
    exported = read_json_report(binary, export_path, "export-model", "--checkpoint", checkpoint, "--output", export,
                                "--probe-tokens", ",".join(map(str, source_probe)))
    model_payload = (export / "manifest.json").read_bytes()
    model_manifest = json.loads(model_payload)
    model_sha = digest(model_payload)
    verify_model_members(export, model_manifest, config, tokenizer)
    check(exported["manifest_sha256"] == model_sha and exported["tokenizer_sha256"] == TOKENIZER_SHA256
          and exported["source_completed_epochs"] == epochs and exported["mode"] == mode
          and exported["attention"] == config["attention"]
          and exported["source_optimizer_steps"] == workload["progress"]["optimizer_steps"],
          "model export does not match the completed training run")

    evaluation_path = directory / "evaluation.json"
    metrics = read_json_report(evaluator, evaluation_path, "--model", export, "--data", data, "--batch-size", BATCH)
    held_out = verify_evaluation(metrics, config, dataset, model_sha)
    trial_file = directory / "retrieval.jsonl"
    trials = []
    with trial_file.open("xb") as raw:
        for index, probe in enumerate(probes):
            primary = score_probe(binary, export, mode, config["attention"], model_sha, probe["ids"])
            swapped = score_probe(binary, export, mode, config["attention"], model_sha, probe["counterfactual_ids"])
            if index == 0:
                check(all(primary[key] == value for key, value in exported["source_probe"].items()),
                      "checkpoint source probe differs from the fresh verified model export")
            trial = {"probe_id": probe["id"], "target": probe["target"], "counterfactual_target": probe["counterfactual_target"],
                     "original": probe_metrics(primary, probe["observed_values"], probe["target"]),
                     "counterfactual": probe_metrics(swapped, probe["observed_values"], probe["counterfactual_target"])}
            trials.append(trial)
            raw.write(json_line({**trial, "original_report": primary, "counterfactual_report": swapped}))

    evidence = {
        "checkpoint_manifest_sha256": checkpoint_sha, "model_manifest_sha256": model_sha,
        "model_record_sha256": model_manifest["model_record"]["sha256"],
        "reports_sha256": {report.name: digest(report.read_bytes()) for report in (train_path, export_path, evaluation_path, trial_file)},
    }
    return workload, {"seed": seed[0], "variant": label, "attention": config["attention"], "held_out": held_out,
                      "retrieval": retrieval_cells(probes, trials), "evidence": evidence}


def metadata(quick, epochs, count, seeds):
    return {
        "scope": "quick_nonacceptance" if quick else "standard", "backend": "flex", "dtype": "f32",
        "training_path": "composed reference RACE and Exact through the published epoch runner",
        "model": MODEL, "epochs": epochs, "batch_size": BATCH, "window_targets": WINDOW, "accumulation_steps": 1,
        "optimizer": "adamw_default", "learning_rate": LR, "warmup_updates": WARMUP,
        "corpus_documents": count, "split_seed": SPLIT_SEED, "corpus_seed": CORPUS_SEED, "probe_seed": PROBE_SEED,
        "seeds": [{"name": name, "data_seed": data, "weight_seed": weight, "plane_seed": plane}
                  for name, data, weight, plane in seeds],
        "corpus_grammar": "63 text tokens per document: four shuffled key K value V facts in the first 46 tokens and four shuffled query K V answers in the final 17, with predictable neutral runs of four where facts and queries leave space. BOS and EOS produce one 64-target window. No mapping is reused across corpus documents or probe variants.",
        "retrieval_grammar": "BOS, four keys with distinct randomized values and jittered fact positions, neutral filler, then query K. There is no previous query or answer echo. Probe length includes BOS. Lag is the distance from the mapped value to the final queried key. Separate lengths use separate synthetic examples.",
        "retrieval_scores": "Full top-1 is last-row argmax across 64 IDs. Observed top-1 restricts to four values supplied in the prompt. Both use lower ID for ties. Followed swap means the original and counterfactual predictions exchange the two swapped values in either direction, so it includes switches in the wrong direction. Both correct requires the correct target in both prompts.",
        "retrieval_uniform_chance": {"full": 1 / MODEL["vocab_size"], "observed": 1 / len(KEYS)},
        "shortcut_scores": "First and last select the first or last factual value. All four observed values occur once, so an observed frequency rule with lower-ID tie breaking is the lowest-ID rule. Best constant ID uses the empirical target distribution.",
        "limitations": [
            "This is a small, synthetic Flex FP32 comparison. It does not establish a quality threshold, generalization to natural language, or an accelerator result.",
            "Whole-corpus token-weighted perplexity scores filler and grammar as well as factual answers. Neutral filler accounts for 35 of 64 supervised targets per document, including locally predictable repeated tokens.",
            "Lengths 128 and 256 extrapolate beyond the 64 training inputs. Per-length rates are descriptive for different prompts and two matched seed cohorts, not a controlled per-prompt length trend.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="built release Flex/Autodiff RACE CLI")
    parser.add_argument("--evaluator", type=Path, required=True, help="built release race-quality-eval example")
    parser.add_argument("--output", type=Path, required=True, help="new run directory inside target")
    parser.add_argument("--summary", type=Path, required=True, help="new YAML summary file")
    parser.add_argument("--quick", action="store_true", help="small nonacceptance verification run")
    args = parser.parse_args()
    binary, evaluator = args.binary.resolve(), args.evaluator.resolve()
    output, summary = args.output.resolve(), args.summary.absolute()
    if not all(path.is_file() and os.access(path, os.X_OK) for path in (binary, evaluator)):
        parser.error("--binary and --evaluator must be executable files")
    if output == TARGET or not output.is_relative_to(TARGET) or output.exists():
        parser.error("--output must be a new directory beneath target")
    if summary.suffix.lower() not in (".yml", ".yaml") or summary.exists() or summary.is_symlink():
        parser.error("--summary must be a new YAML file")
    tokenizer = TOKENIZER.read_bytes()
    check(digest(tokenizer) == TOKENIZER_SHA256, "workspace fixture tokenizer bytes differ from the pinned protocol")
    vocabulary = json.loads(tokenizer)["vocabulary"]
    count, epochs, seeds, probe_count = (20, 1, SEEDS[:1], 4) if args.quick else (160, EPOCHS, SEEDS, 32)
    protocol = metadata(args.quick, epochs, count, seeds)

    output.mkdir(parents=True)
    write_json(output / "protocol.json", protocol)
    corpus_path = output / "documents.jsonl"
    documents, mappings = make_documents(vocabulary, count, corpus_path)
    probes = make_probes(documents, mappings, probe_count)
    probe_design = describe_probes(probes, standard=not args.quick)
    probe_path = output / "probes.jsonl"
    with probe_path.open("xb") as handle:
        for probe in probes:
            handle.write(json_line(probe))
    prepared = output / "prepared"
    run(binary, "prepare-data", "--input", corpus_path, "--tokenizer", TOKENIZER,
        "--output", prepared, "--window", WINDOW, "--seed", SPLIT_SEED, "--source-revision", "race-i01-synthetic-v1")
    corpus = corpus_path.read_bytes()
    dataset, train_documents = verify_prepared(prepared, corpus, documents, tokenizer)
    result = {
        "schema_version": 1, "protocol": protocol,
        "execution": {"workers": WORKER_ENV, "host": platform.platform(),
                      "python": platform.python_version(), "cli_sha256": digest(binary.read_bytes()),
                      "evaluator_sha256": digest(evaluator.read_bytes()), "driver_sha256": digest(Path(__file__).read_bytes())},
        "dataset": {"source_sha256": digest(corpus), "tokenizer_sha256": TOKENIZER_SHA256, **dataset},
        "probes": {"sha256": digest(probe_path.read_bytes()), "by_length": probe_design},
        "matched_workloads": {}, "runs": [],
    }
    for seed in seeds:
        output.joinpath(seed[0]).mkdir()
        matched = None
        for variant in VARIANTS:
            workload, comparison = measure_run(binary, evaluator, output / seed[0] / variant[0], prepared, dataset,
                                               train_documents, tokenizer, probes, seed, variant, epochs)
            if matched is None:
                matched = workload
            check(workload == matched, f"training workload differs within paired seed {seed[0]}")
            result["runs"].append(comparison)
        result["matched_workloads"][seed[0]] = matched
    check(len({entry["step_order_sha256"] for entry in result["matched_workloads"].values()}) == len(seeds),
          "different data order seeds produced identical schedule digests")
    summary.parent.mkdir(parents=True, exist_ok=True)
    with summary.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(result, stream, sort_keys=False, width=100)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
