import os
import ast
from hashlib import sha256
from pathlib import Path
import re

import yaml

os.chdir(Path(__file__).resolve().parents[2])

source = Path("examples/race-language-model/src/race/readout.rs").read_text()
fixture = yaml.safe_load(Path("docs/race/fixtures/causal_oracle_v1.yaml").read_text())
assert fixture["semantics_version"] == 1
assert fixture["epsilon"] == 1e-6


def rust_array(name):
    match = re.search(rf"\bconst {name}: [^=]*=\s*(\[.*?\]);\n", source, re.S)
    if not match:
        raise ValueError(f"Missing Rust oracle array {name}")
    return ast.literal_eval(match[1])


for name in ("QUERY", "KEY", "VALUE", "PLANES"):
    assert rust_array(name) == fixture["inputs"][name.lower()], f"{name}: fixture copy drift"

outputs = fixture["expected"]["RepoBucketMean"]
for name, field in (
    ("REPO_CONTEXT", "context"),
    ("REPO_MASS", "final_mass"),
    ("REPO_WEIGHTED_VALUES", "final_weighted_values"),
):
    assert rust_array(name) == outputs[field], f"{name}: fixture copy drift"
print("Rust Q/K/V, planes, and all 41 RepoBucketMean context and summary values match the pinned causal fixture.")

receipt_path = Path("docs/race/evidence/RACEA03/RACEA03-I1-89b3b19078ba.yaml")
receipt = yaml.safe_load(receipt_path.read_text())
assert receipt["result"] == "Passed"
log = Path(receipt["log"]).read_bytes()
assert sha256(log).hexdigest() == receipt["log_sha256"]
upstream = fixture["sources"]["upstream"]
assert f"Upstream {upstream['revision']} SHA256 {upstream['sha256']}".encode() in log
assert b"Upstream RepoBucketMean maximum absolute errors" in log
print(f"The A03 receipt ties the fixture to author revision {upstream['revision']}.")
