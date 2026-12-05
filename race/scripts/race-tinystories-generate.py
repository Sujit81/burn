#!/usr/bin/env python3
"""Generate with the verified shared TinyStories byte-level codec on either route."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/race-language-model")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.workers < 1:
        parser.error("max-new-tokens and workers must be positive")

    from tokenizers import Tokenizer

    model_manifest = (args.model / "manifest.json").read_bytes()
    model_digest = sha256(model_manifest).hexdigest()
    max_positions = json.loads(model_manifest)["model"]["max_positions"]
    bridge_path = args.model / "tokenizer.json"
    bridge_bytes = bridge_path.read_bytes()
    bridge_digest = sha256(bridge_bytes).hexdigest()
    bridge = json.loads(bridge_bytes)
    codec_bytes = args.codec.read_bytes()
    if sha256(codec_bytes).hexdigest() != bridge.get("byte_bpe_sha256"):
        raise ValueError("codec digest differs from the exported model's tokenizer")
    tokenizer = Tokenizer.from_str(codec_bytes.decode("utf-8"))
    ids = bridge["special_ids"]
    if (tokenizer.get_vocab_size() != len(bridge["vocabulary"])
            or any(tokenizer.token_to_id(f"<{kind}>") != identity for kind, identity in ids.items())):
        raise ValueError("codec and exported model vocabulary disagree")
    prompt = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if any(token in ids.values() for token in prompt):
        raise ValueError("prompt cannot contain a literal reserved token")

    prefix = [ids["bos"], *prompt]
    if len(prefix) > max_positions:
        raise ValueError(f"prompt has {len(prefix)} positions; model capacity is {max_positions}")
    steps = min(args.max_new_tokens, max_positions - len(prefix) + 1)
    generated = []
    env = os.environ.copy()
    env.pop("BURN_DEVICE", None)
    env.update(RAYON_NUM_THREADS=str(args.workers), OMP_NUM_THREADS=str(args.workers))
    binary = args.binary.resolve()
    for _ in range(steps):
        report = json.loads(subprocess.check_output([
            str(binary), "logits", "--model", str(args.model.resolve()), "--tokenizer",
            str(bridge_path.resolve()), "--tokens", ",".join(map(str, prefix + generated)),
        ], cwd=ROOT, env=env, timeout=120))
        if (report["manifest_sha256"] != model_digest
                or report["tokenizer_sha256"] != bridge_digest):
            raise ValueError("model or tokenizer identity changed during generation")
        logits = report["logits"]
        if len(logits) != tokenizer.get_vocab_size() or not all(math.isfinite(x) for x in logits):
            raise ValueError("invalid model vocabulary scores")
        allowed = (i for i in range(len(logits)) if i not in (ids["pad"], ids["bos"]))
        token = max(allowed, key=logits.__getitem__)
        generated.append(token)
        if token == ids["eos"]:
            break
    stop = "token_limit" if len(generated) == args.max_new_tokens else "context_limit"
    if generated[-1] == ids["eos"]:
        stop = "eos"
    print(json.dumps({"prompt": args.prompt, "prompt_ids": prefix, "generated_ids": generated,
                      "continuation": tokenizer.decode(generated), "stop_reason": stop,
                      "model_manifest_sha256": model_digest}, ensure_ascii=False))


if __name__ == "__main__":
    main()
