"""Verify matching generation for the composed, native Flex and automatic readouts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from shutil import copytree
import subprocess
from tempfile import TemporaryDirectory


F04 = run_path(str(Path(__file__).with_name("race-f04-service-smoke.py")))
ROOT = F04["ROOT"]
PROFILES = ("paper-ratio-fixed", "paper-ratio-learned", "repo-bucket-mean")
BUDGET = 8
NATIVE_FEATURE_ERROR = "native Flex cache readout requires the native-flex feature"


def bundle_digests(bundle):
    return {path.name: sha256(path.read_bytes()).hexdigest() for path in bundle.iterdir()}


def expect_failure(binary, message, *arguments):
    result = subprocess.run([binary, *arguments], capture_output=True, text=True,
                            check=False, timeout=F04["TIMEOUT"])
    assert result.returncode != 0 and not result.stdout.strip(), result
    assert message in result.stderr, result.stderr


def greedy_prompt(binary, bundle, tokenizer):
    vocabulary = tokenizer["vocabulary"]
    reserved = set(tokenizer["special_ids"].values())
    for token, word in enumerate(vocabulary):
        if token in reserved:
            continue
        prompt = " ".join((word, vocabulary[4], vocabulary[5]))
        arguments = ("--prompt", prompt, "--max-new-tokens", str(BUDGET), "--greedy")
        report = F04["cli"](binary, bundle, *arguments)
        if len(report["text"].split()) >= 2:
            return prompt, arguments, report
    raise AssertionError("the trained bundle must generate two words to exercise cached decode")


def check_report(report, profile, config, tokenizer, digests, prompt):
    vocabulary = tokenizer["vocabulary"]
    pad, bos, eos = (tokenizer["special_ids"][name] for name in ("pad", "bos", "eos"))
    prompt_count = 1 + len(prompt.split())
    model, attention = config["model"], config["attention"]
    room = model["max_positions"] - prompt_count
    slots = attention["tables"] * 2 ** attention["planes_per_table"]
    cache_bytes = 4 * model["layers"] * model["heads"] * slots * (1 + model["head_dim"])
    ids = report["generated_ids"]
    assert 2 <= len(ids) <= min(BUDGET, room), report
    assert all(type(token) is int and 0 <= token < len(vocabulary)
               and token not in (pad, bos) for token in ids), report
    assert eos not in ids[:-1], report
    if ids[-1] == eos:
        reason = "eos"
    else:
        assert len(ids) == min(BUDGET, room), report
        reason = "token_limit" if BUDGET <= room else "context_limit"
    assert report == {
        "mode": profile,
        "manifest_sha256": digests["manifest.json"],
        "tokenizer_sha256": digests["tokenizer.json"],
        "generated_ids": ids,
        "text": " ".join(vocabulary[token] for token in ids if token != eos),
        "prompt_token_count": prompt_count,
        "stop_reason": reason,
        "committed_position": prompt_count + len(ids) - 1,
        "logical_cache_bytes": cache_bytes,
    }, report


def check_cli_choices(plain, native, bundle, arguments, expected):
    for binary, readouts in [(plain, ("composed", "auto")),
                             (native, (None, "composed", "auto", "native-flex"))]:
        for readout in readouts:
            option = ("--readout", readout) if readout is not None else ()
            actual = F04["cli"](binary, bundle, *arguments, *option)
            assert actual == expected, (str(binary), readout, actual, expected)


def check_service_choices(plain, native, bundle, prompt, greedy):
    basic = {"prompt": prompt, "max_new_tokens": BUDGET}
    first, second = greedy["text"].split()[:2]
    cut = max(1, len(first) // 2)
    stopping = {**basic, "stop": [first[cut:] + " " + second[:1]]}
    stopped = {**greedy, "text": first[:cut], "generated_ids": greedy["generated_ids"][:2],
               "stop_reason": "stop_sequence", "committed_position": greedy["prompt_token_count"] + 1}
    seeded = {"tokens": [3, 4, 5], "prepend_bos": True, "max_new_tokens": 4,
              "temperature": 0.9, "top_k": 8, "top_p": 0.85, "seed": 41}
    seeded_report = F04["cli"](
        plain, bundle, "--readout", "composed", "--tokens", "3,4,5", "--prepend-bos",
        "--max-new-tokens", "4", "--temperature", "0.9", "--top-k", "8", "--top-p", "0.85", "--seed", "41",
    )
    for binary, readout in [(plain, "auto"), (native, "composed"),
                            (native, "native-flex"), (native, "auto")]:
        with F04["serve"](binary, bundle, readout=readout) as port:
            with F04["request"](port, "/health") as response:
                assert response.status == 200 and json.loads(response.read())["status"] == "ok"
            for payload, expected in [(basic, greedy), (seeded, seeded_report), (stopping, stopped)]:
                result = F04["post_json"](port, payload)
                streamed = F04["stream_report"](port, payload)
                assert result == streamed == expected, (str(binary), readout, payload, result, streamed, expected)


def check_corrupt_bundle(plain, native, bundle, directory):
    corrupt = directory / "corrupt-export"
    copytree(bundle, corrupt)
    tokenizer = corrupt / "tokenizer.json"
    tokenizer.write_bytes(tokenizer.read_bytes() + b"\n")
    for binary in (plain, native):
        expect_failure(binary, "checksum mismatch", "generate", "--readout", "auto",
                       "--model", corrupt, "--prompt", "red blue", "--max-new-tokens", "1")
        expect_failure(binary, "checksum mismatch", "serve", "--readout", "auto",
                       "--model", corrupt, "--listen", "127.0.0.1:0")


def main(training, plain, native):
    assert plain != native, "provide separate plain and native inference builds"
    with TemporaryDirectory(dir=ROOT / "target", prefix="race-h03-") as directory:
        root = Path(directory)
        missing = root / "missing-export"
        expect_failure(plain, NATIVE_FEATURE_ERROR, "generate", "--readout", "native-flex",
                       "--model", missing, "--prompt", "red blue", "--max-new-tokens", "1")
        expect_failure(plain, NATIVE_FEATURE_ERROR, "serve", "--readout", "native-flex",
                       "--model", missing, "--listen", "127.0.0.1:0")

        for profile in PROFILES:
            profile_root = root / profile
            profile_root.mkdir()
            bundle, config = F04["TRAIN_AND_EXPORT"](training, profile_root, profile)
            before = bundle_digests(bundle)
            tokenizer = json.loads((bundle / "tokenizer.json").read_bytes())
            prompt, arguments, greedy = greedy_prompt(plain, bundle, tokenizer)
            check_report(greedy, profile, config, tokenizer, before, prompt)
            check_cli_choices(plain, native, bundle, arguments, greedy)
            if profile == "paper-ratio-learned":
                check_service_choices(plain, native, bundle, prompt, greedy)
                check_corrupt_bundle(plain, native, bundle, profile_root)
            assert bundle_digests(bundle) == before, profile
            print(f"{profile} CLI readout choices matched the composed report and kept the export unchanged.")

    print("Native and fallback loopback JSON and SSE matched the CLI and suppressed a cross-token stop.")
    print("Explicit native use without the feature failed before reading the bundle, and auto reported checksum failures.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_binary", type=Path)
    parser.add_argument("plain_service_binary", type=Path)
    parser.add_argument("native_service_binary", type=Path)
    paths = parser.parse_args()
    main(paths.training_binary.resolve(), paths.plain_service_binary.resolve(), paths.native_service_binary.resolve())
