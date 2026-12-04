#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$script_dir/../.."
req=$1
stage=$2
summary=$3
shift 3
receipt_output=$(python3 -B docs/race/workflow.py run "$req" "$stage" -- "$@")
receipt=$(python3 -B -c 'import sys, yaml; print(yaml.safe_load(sys.stdin)["receipt"])' <<< "$receipt_output")
python3 -B "$script_dir/race-card.py" stage "$req" "$stage" Passed main "$summary" "receipt=$receipt"
printf '%s\n' "$receipt"
