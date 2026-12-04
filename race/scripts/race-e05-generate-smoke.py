"""Exercise cached generation in a fresh plain-Flex process from a trained export."""

import json
from hashlib import sha256
from math import exp, fsum
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "examples/race-language-model/fixtures"


def run(binary, *args):
    result = subprocess.run([binary, *args], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    return result.stdout


def reject(binary, expected_error, *args):
    result = subprocess.run([binary, *args], capture_output=True, text=True, check=False)
    assert result.returncode != 0 and not result.stdout.strip(), result
    assert expected_error in result.stderr.lower(), result.stderr


def train_and_export(training, root, profile):
    data, checkpoint, export = (root / name for name in ("data", "checkpoint", "export"))
    run(
        training, "prepare-data", "--input", FIXTURES / "documents.jsonl",
        "--tokenizer", FIXTURES / "tokenizer.json", "--output", data,
        "--window", "4", "--seed", "17",
    )
    run(training, "--run-dir", root / "defaults")
    config = json.loads((root / "defaults/resolved-config.json").read_bytes())
    if profile == "repo-bucket-mean":
        config["attention"]["mode"] = "race_repo_bucket_mean"
        config["attention"].pop("beta")
    else:
        config["attention"]["beta"] = {"kind": profile.removeprefix("paper-ratio-")}
    config["model"]["max_positions"] = 16
    config_path = root / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    run(
        training, "train-epochs", "--data", data / "manifest.json", "--config", config_path,
        "--epochs", "1", "--save", checkpoint, "--batch-size", "8", "--accumulation-steps", "4",
        "--data-seed", "29", "--weight-seed", "42", "--plane-seed", "99",
    )
    run(training, "export-model", "--checkpoint", checkpoint, "--output", export)
    return export, config


def token_arg(ids):
    return ",".join(map(str, ids))


def main(training, inference, profile):
    assert training != inference
    assert profile in ("paper-ratio-fixed", "paper-ratio-learned", "repo-bucket-mean")
    with TemporaryDirectory(dir=ROOT / "target", prefix="race-e05-") as directory:
        export, config = train_and_export(training, Path(directory), profile)
        before = {path.name: path.read_bytes() for path in export.iterdir()}
        tokenizer = json.loads(before["tokenizer.json"])
        vocab = tokenizer["vocabulary"]
        pad, bos, eos = (tokenizer["special_ids"][name] for name in ("pad", "bos", "eos"))
        help_text = run(inference, "--help")
        assert "generate" in help_text and "train-epochs" not in help_text
        attention = config["attention"]
        model = config["model"]
        limit = model["max_positions"]
        slots = attention["tables"] * 2 ** attention["planes_per_table"]
        cache_bytes = 4 * model["layers"] * model["heads"] * slots * (1 + model["head_dim"])

        def full_prefix_logits(prefix):
            diagnostic = json.loads(run(
                inference, "logits", "--model", export, "--tokens", token_arg(prefix),
                "--expect-mode", profile,
            ))
            return diagnostic["logits"]

        def ordered_ids(logits):
            eligible = (token for token in range(len(logits)) if token not in (pad, bos))
            return sorted(eligible, key=lambda token: (-logits[token], token))

        def expected_greedy(prefix, budget):
            generated = []
            count = min(budget, limit - len(prefix))
            for _ in range(count):
                generated.append(ordered_ids(full_prefix_logits(prefix + generated))[0])
                if generated[-1] == eos:
                    return generated, "eos"
            return generated, "token_limit" if count == budget else "context_limit"

        command = ("generate", "--model", export)

        def generate(budget, *arguments):
            return json.loads(run(inference, *command, "--max-new-tokens", str(budget), *arguments))

        def check_report(report, prefix, expected_ids, reason):
            assert report["mode"] == profile, report
            assert report["manifest_sha256"] == sha256(before["manifest.json"]).hexdigest(), report
            assert report["tokenizer_sha256"] == sha256(before["tokenizer.json"]).hexdigest(), report
            assert report["generated_ids"] == expected_ids, report
            assert report["stop_reason"] == reason, report
            assert report["prompt_token_count"] == len(prefix), report
            assert report["committed_position"] == len(prefix) + max(0, len(expected_ids) - 1), report
            assert report["logical_cache_bytes"] == cache_bytes, report
            assert report["text"] == " ".join(vocab[index] for index in expected_ids if index != eos), report

        for word_id in (token for token in range(len(vocab)) if token not in (pad, bos, eos)):
            prompt = [bos, word_id, 4, 5]
            expected_ids, reason = expected_greedy(prompt, 4)
            if len(expected_ids) > 1:
                break
        else:
            raise AssertionError("the fixture must exercise a cached continuation beyond the first token")

        ids = ("--tokens", token_arg(prompt))
        greedy = generate(4, *ids, "--greedy")
        check_report(greedy, prompt, expected_ids, reason)
        assert generate(4, "--prompt", " ".join(vocab[token] for token in prompt[1:])) == greedy
        assert generate(4, "--tokens", token_arg(prompt[1:]), "--prepend-bos", "--greedy") == greedy
        singleton = generate(4, *ids, "--temperature", "0.8", "--top-k", "1", "--seed", "16")
        check_report(singleton, prompt, expected_ids, reason)

        sampling = (*ids, "--temperature", "0.9", "--top-k", "8", "--top-p", "0.85", "--seed", "41")
        sampled = generate(4, *sampling)
        assert sampled == generate(4, *sampling)
        sampled_ids = sampled["generated_ids"]
        assert 1 <= len(sampled_ids) <= 4 and all(token not in (pad, bos) for token in sampled_ids)
        assert eos not in sampled_ids[:-1]
        assert sampled_ids[-1] == eos or len(sampled_ids) == 4
        for position, sampled_token in enumerate(sampled_ids):
            logits = full_prefix_logits(prompt + sampled_ids[:position])
            top = ordered_ids(logits)[:8]
            weights = [exp((logits[token] - logits[top[0]]) / 0.9) for token in top]
            threshold = 0.85 * fsum(weights)
            retained = []
            for token, weight in zip(top, weights):
                retained.append(token)
                threshold -= weight
                if threshold <= 0:
                    break
            assert sampled_token in retained, (sampled_token, retained)
        check_report(sampled, prompt, sampled_ids, "eos" if sampled_ids[-1] == eos else "token_limit")

        final_prompt = prompt + [4] * (limit - len(prompt))
        full = generate(2, "--tokens", token_arg(final_prompt))
        check_report(full, final_prompt, [], "context_limit")
        almost_full = final_prompt[:-1]
        expected_ids, reason = expected_greedy(almost_full, 2)
        check_report(generate(2, "--tokens", token_arg(almost_full)), almost_full, expected_ids, reason)

        reject(inference, "max-new-tokens must be positive", *command, *ids, "--max-new-tokens", "0")
        reject(inference, "contains pad", *command, "--tokens", token_arg([bos, pad]), "--max-new-tokens", "1")
        reject(inference, "unknown token", *command, "--prompt", "not-in-vocabulary", "--max-new-tokens", "1")
        reject(
            inference, "position", *command, "--tokens", token_arg([3] * limit),
            "--prepend-bos", "--max-new-tokens", "1",
        )
        reject(inference, "--temperature", *command, *ids, "--max-new-tokens", "1", "--top-p", "0.7")
        reject(inference, "--seed", *command, *ids, "--max-new-tokens", "1", "--temperature", "0.9")
        assert before == {path.name: path.read_bytes() for path in export.iterdir()}

    print(f"Fresh plain Flex {profile} matched full-prefix greedy and kept {cache_bytes} logical cache bytes.")
    print("Seeded sampling repeated exactly, and text/ID prompts, terminal cursor and token/context limits passed.")


if __name__ == "__main__":
    training_bin, inference_bin, *profiles = sys.argv[1:]
    for profile in profiles or ["paper-ratio-learned"]:
        main(Path(training_bin).resolve(), Path(inference_bin).resolve(), profile)
