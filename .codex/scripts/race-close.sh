#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$script_dir/../.."
req=$1
next=$2
review_summary=$3
scope=$4
reviewed_fingerprint=${5:?Pass the independently reviewed candidate fingerprint as the fifth argument}
fp=$(python3 -B docs/race/workflow.py fingerprint "$req" | awk '/^fingerprint:/{print $2}')
if [[ ! "$reviewed_fingerprint" =~ ^[0-9a-f]{64}$ || "$fp" != "$reviewed_fingerprint" ]]; then
  printf 'The reviewed fingerprint does not match the current candidate for %s.\n' "$req" >&2
  exit 1
fi

python3 -B docs/race/workflow.py check >/dev/null
work_log=docs/race/WORK_LOG.yaml
original_work_log=$(cat -- "$work_log" && printf .)
trap 'printf "%s" "${original_work_log%.}" >"$work_log"' EXIT
python3 -B "$script_dir/race-card.py" stage "$req" RV Passed reviewer "$review_summary" "fingerprint=$fp"
for stage in FX RV2 Q2 U2 I2; do
  python3 -B "$script_dir/race-card.py" stage "$req" "$stage" Skipped main "The final reviewed candidate required no further repairs."
done
python3 -B docs/race/workflow.py gate "$req"
trap - EXIT
python3 -B "$script_dir/race-card.py" stage "$req" CL Passed main "Closed after independent review and acceptance checks." "fingerprint=$fp"
python3 -B "$script_dir/race-card.py" archive "$req"
u1=$(python3 -B - "$req" <<'PY'
from pathlib import Path
import sys
import yaml

card = yaml.safe_load(Path("docs/race/WORK_LOG.yaml").read_text())["cards"][-1]
assert card["requirement_id"] == sys.argv[1]
attempts = card["cycles"][-1]["attempts"]
print(next(row["receipt"] for row in attempts if row["stage"] == "U1" and row["result"] == "Passed"))
PY
)
test -n "$u1"
python3 -B "$script_dir/race-card.py" verified "$req" "$next" "$u1|Command recorded in U1 receipt|Passed|$scope" "WORK_LOG.yaml|python3 -B docs/race/workflow.py gate $req|Passed|Independent review and closure gate."
python3 -B docs/race/workflow.py check
