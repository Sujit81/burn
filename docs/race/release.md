# RACE release handoff

This branch contains the experimental Burn RACE decoder, training and checkpoint commands, immutable model exports, and cached generation. The verified model uses equal query and KV heads, causal full-prefix attention and FP32 on Flex CPU. Native Flex and composed Flex execute the same saved attention profile. [Supported configurations](evidence/RACEH03/CAPABILITIES.yaml) · [Expansion decision](evidence/RACEI03/EXPANSION.yaml)

## Build, train and generate

From the repository root, start a fresh shell with `bash -e` so a failed command stops the run. Keep the locked dependencies available locally. The checked Cloud environment provides four effective CPU workers. The commands use the small checked-in whitespace vocabulary and create a fresh working directory under `target`. This is the default fixed PaperRatio profile.

```bash
export CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4
cargo +stable build --release --offline --locked -p race-language-model \
  --features native-flex,autodiff,service --bin race-language-model

race_binary=target/release/race-language-model
race_fixture=examples/race-language-model/fixtures
race_run=$(mktemp -d target/race-release.XXXXXX)

"$race_binary" prepare-data --input "$race_fixture/documents.jsonl" \
  --tokenizer "$race_fixture/tokenizer.json" --output "$race_run/data" \
  --window 4 --seed 17 > "$race_run/data.json"

"$race_binary" train-epochs --data "$race_run/data/manifest.json" --epochs 1 \
  --batch-size 8 --accumulation-steps 4 --data-seed 29 --weight-seed 42 \
  --plane-seed 99 --save "$race_run/checkpoint" > "$race_run/train.json"

"$race_binary" resume --checkpoint "$race_run/checkpoint" \
  --data "$race_run/data/manifest.json" --epochs 1 \
  --save "$race_run/resumed" > "$race_run/resume.json"

"$race_binary" export-model --checkpoint "$race_run/resumed" \
  --output "$race_run/model" > "$race_run/export.json"

"$race_binary" logits --model "$race_run/model" --tokens 1,3,4 \
  --expect-mode paper-ratio-fixed --tokenizer "$race_fixture/tokenizer.json" \
  > "$race_run/logits.json"

for race_readout in composed native-flex auto; do
  "$race_binary" generate --model "$race_run/model" --readout "$race_readout" \
    --prompt 'red blue' --max-new-tokens 4 --greedy > "$race_run/$race_readout.json"
done
cmp "$race_run/composed.json" "$race_run/native-flex.json"
cmp "$race_run/composed.json" "$race_run/auto.json"
printf '%s\n' "$race_run"
```

Resume uses the full checkpoint and original prepared-data directory, including its manifest, tokenizer and split shards. The checkpoint holds the model, optimizer and epoch progress. For generation, keep the self-contained model-only export directory together, including its manifest and tokenizer. The CLI prints a JSON report containing generated token IDs, text and the stop reason. [Resume verification](evidence/RACED02/RACED02-I1-96a9c35e660d.yaml) · [Generation verification](evidence/RACEE05/RACEE05-I1-1be784df39b0.yaml)

## Serve on loopback

Run the following in the same shell. Port zero lets the service choose a free loopback port. The first line in `listen.txt` holds the address. The subshell stops the service after comparing the HTTP responses with the same CLI request.

```bash
(
  "$race_binary" serve --model "$race_run/model" --readout auto \
    --listen 127.0.0.1:0 --max-sessions 4 --queue-capacity 4 --stream-capacity 1 \
    > "$race_run/listen.txt" 2> "$race_run/server.log" &
  race_service_pid=$!
  trap 'kill "$race_service_pid" 2>/dev/null || true; wait "$race_service_pid" 2>/dev/null || true' EXIT
  for race_attempt in $(seq 1 100); do
    if test -s "$race_run/listen.txt"; then break; fi
    kill -0 "$race_service_pid" || exit 1
    sleep 0.05
  done
  IFS= read -r race_address < "$race_run/listen.txt"
  case "$race_address" in 127.0.0.1:*) ;; *) exit 1 ;; esac
  curl --noproxy 127.0.0.1 -fsS --max-time 20 "http://$race_address/health" \
    > "$race_run/health.json"
  curl --noproxy 127.0.0.1 -fsS --max-time 20 -H 'Content-Type: application/json' \
    -d '{"prompt":"red blue","max_new_tokens":4}' "http://$race_address/generate" \
    > "$race_run/http.json"
  curl --noproxy 127.0.0.1 -fsSN --max-time 20 -H 'Content-Type: application/json' \
    -d '{"prompt":"red blue","max_new_tokens":4,"stream":true}' \
    "http://$race_address/generate" > "$race_run/http.sse"

  python3 -B - "$race_run" <<'PY'
from pathlib import Path
import json
import sys

root = Path(sys.argv[1])
def load(name):
    return json.loads((root / name).read_bytes())

cli = load("auto.json")
assert load("train.json")["progress"]["completed_epochs"] == 1
assert load("resume.json")["progress"]["completed_epochs"] == 2
assert load("export.json")["source_completed_epochs"] == 2
assert load("health.json")["status"] == "ok"
assert load("http.json") == cli
assert load("logits.json")["token_count"] == 3
event, done, pieces = None, [], []
for line in (root / "http.sse").read_text().splitlines():
    if line.startswith("event:"):
        event = line.split(":", 1)[1].strip()
    elif line.startswith("data:"):
        payload = json.loads(line.split(":", 1)[1])
        if event == "delta":
            pieces.append(payload["text"])
        elif event == "done":
            pieces.append(payload["delta"])
            done.append(payload["report"])
assert done == [cli] and "".join(pieces) == cli["text"]
print("Verified two training epochs, the exported model, CLI parity and loopback JSON/SSE.")
print(f"Generated IDs: {cli['generated_ids']}; stop: {cli['stop_reason']}")
PY
)
```

The loopback service also covers request limits, seeded sampling, cross-token stop strings, cancellation and listener recovery after descriptor pressure. [Service and crash regression](evidence/RACEF04/RACEF04-I1-ee27b9ac0303.yaml) · [Release dispatch and recovery replay](evidence/RACEH03/RACEH03-I1-3f3be7270e61.yaml)

## Feature matrix

| Feature set | Verified scope |
|---|---|
| `flex` | Prepare data and load validated Flex FP32 exports. RACE cache inference supports fixed and learned PaperRatio and RepoBucketMean. Exact has a separate fixed-capacity K/V comparison path and is available through `logits`. |
| `flex,autodiff` | Composed decoder training, held-out evaluation, epoch resume and model export. The released training CLI uses the composed training path. |
| `native-flex` | Direct FP32 cache prefill, carried appends and decode with all three RACE profiles. `auto` selects native on builds with this feature and composed on ordinary Flex builds. Default selection is composed. A verified live model keeps its chosen readout. |
| `native-flex,autodiff` | Opt-in native projected training forward and backward in all three profiles, plus the verified learned PaperRatio decoder route. Requires default disabled autodiff checkpointing. |
| `service` | Loopback HTTP and streaming SSE on the selected verified Flex cache route. The feature includes Flex. |
| `native-cubecl-cpu` | Direct unfused FP32 projected training context, including forward and gradients. [CubeCL CPU verification](evidence/RACEG04/CUBECL_CPU.yaml) |

The RACE config requires one KV head per query head. Supported artifacts keep the native Burn model topology and tokenizer. RACEDEC044 records what must be verified before expanding precision, model families, devices or visibility. [Capability evidence](evidence/RACEH03/CAPABILITIES.yaml) · [Expansion checks](evidence/RACEI03/EXPANSION.yaml)

CUDA source covers the projected operator, an explicit single-request library cache loader and `generate --cuda-device <INDEX>` with `flex,native-cubecl-cuda`. The loader accepts verified RACE bundles. Generation uses the verified tokenizer, one-shot prefill and host sampling through the shared generation loop. The CUDA feature builds in release and its host-safe checks pass. CUDA device parity and performance remain deferred. [CUDA host evidence](evidence/RACEJ06/HOST_VALIDATION.yaml) [Operator source](evidence/RACEJ01/CUDA_SOURCE.yaml) · [Cache source](evidence/RACEJ02/CUDA_CACHE_SOURCE.yaml) · [Generation source](evidence/RACEJ03/CUDA_GENERATION_SOURCE.yaml)

The public `cubecl_cuda_forward` API accepts plain FP32 Flex inputs with these features. It
checks the input placement and the logical upload and workspace budget, stages tensors on CUDA
device `0`, and returns CUDA-resident context and summaries. A driverless host returns a typed
unavailable-device error. Actual CUDA staging parity awaits a qualified device. [CUDA input placement](operator_contract.md#cuda-input-placement) · [Flex staging evidence](evidence/RACEJ09/FLEX_CUDA_HOST.yaml)

The Exact comparison cache has an explicit CUDA loader and a last-row append that projects one vocabulary row. The existing all-row Flex comparator still supports its scoring and benchmark workloads. Same-device CUDA parity and rollback remain deferred. [Exact comparator source](evidence/RACEJ04/CUDA_EXACT_SOURCE.yaml)

The cache comparator accepts `--matched flex <exact-export> <race-export> <prompt-tokens> <repetitions>` for the paired last-row CPU workload. The CUDA selector uses `cuda:<INDEX>` with the CUDA feature. Reports include bundle digests, common token IDs, per-route logical cache bytes and pair-scoped memory readings. The CUDA-enabled comparator passed the Flex workload and returned the checked unavailable-device error for the CUDA selector on the host. CUDA parity and performance remain deferred. [Matched comparator evidence](evidence/RACEJ05/MATCHED_CACHE_SOURCE.yaml)

## Measurements and remaining work

- At 2,048 Flex CPU training positions, the sampled median AdamW step was 91.83 ms for native PaperRatio and 1,080.89 ms for masked Exact. Native used 70.13 MiB peak process RSS, compared with 939.16 MiB for Exact. [Training measurements and logical budgets](evidence/RACEI02/FLEX_TRAINING.yaml)
- Native PaperRatio had the lowest median prefill time in the 2,044-token Flex CPU cache case. Composed PaperRatio had the lower one-token append median of the two RACE routes at all sampled shapes. Use the workload-specific timing and memory results when choosing a route. [Cache measurements](evidence/RACEI02/FLEX_CACHE.yaml) · [Loopback serving measurements](evidence/RACEF05/FLEX_SERVING.yaml)
- The matched synthetic quality run found test perplexities of 4.2927–4.3609 for Exact and 4.2751–4.3939 for PaperRatio. All eight models scored zero paired retrieval successes at 128 and 256 tokens under that training budget. [Quality measurements](evidence/RACEI01/FLEX_QUALITY.yaml)
- **RACEI05** adds Rayon dispatch for large composed FP32 prefix scans and preserves the serial kernel for small shapes. On the paired CPU benchmark, median steps fell at 1,024 and 2,048 positions. The 256-position aggregate throughput fell. The I02 timings describe the pre-change release. [CPU scan comparison](evidence/RACEI05/FLEX_SCAN.yaml)
- **RACEH04 / RACEDEF054** remains deferred after CUDA host validation because the environment exposes no CUDA device. GPU measurement requires a real GPU and verified RACE and Exact cache routes on that device. [Hardware qualification](evidence/RACEH04/HARDWARE.yaml) · [Requirement tracker](IMPLEMENTATION_TRACKER.yaml)

Use the archived commands and fixtures to rerun the checks and measurements on a qualified environment. Check the current branch and record state with `python3 -B docs/race/workflow.py status`. [Handoff inventory](evidence/RACEI04/HANDOFF.yaml) · [Project roadmap](tasks.md)
