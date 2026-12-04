import os
import ast
from pathlib import Path
import re

import yaml

os.chdir(Path(__file__).resolve().parents[2])

source = Path("examples/race-language-model/src/race/readout.rs").read_text()
fixture = yaml.safe_load(Path("docs/race/fixtures/causal_oracle_v1.yaml").read_text())
assert fixture["semantics_version"] == 1


def rust_array(name):
    match = re.search(rf"\bconst {name}: [^=]*=\s*(\[.*?\]);\n", source, re.S)
    if not match:
        raise ValueError(f"Missing Rust oracle array {name}")
    return ast.literal_eval(match[1])


for name in ("QUERY", "KEY", "VALUE", "PLANES"):
    assert rust_array(name) == fixture["inputs"][name.lower()], f"{name}: fixture copy drift"

outputs = fixture["expected"]["PaperRatio"]
for name, field in (("CONTEXT", "context"), ("MASS", "final_mass"), ("WEIGHTED_VALUES", "final_weighted_values")):
    assert rust_array(name) == outputs[field], f"{name}: fixture copy drift"
print("Rust Q/K/V, planes, and all 41 PaperRatio context and summary values match the pinned causal fixture.")
