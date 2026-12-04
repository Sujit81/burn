import os
import ast
from hashlib import sha256
from pathlib import Path
import re

import yaml

os.chdir(Path(__file__).resolve().parents[2])

source_dir = Path("examples/race-language-model/src/race")
source = (source_dir / "assignment.rs").read_text()
fixture_path = Path("docs/race/fixtures/assignment_contract_v1.yaml")
fixture = yaml.safe_load(fixture_path.read_text())
assert fixture["semantics_version"] == 1


def rust_array(name):
    match = re.search(rf"\bconst {name}: [^=]*=\s*(\[.*?\]);\n", source, re.S)
    if not match:
        raise ValueError(f"Missing Rust fixture array {name}")
    array = re.sub(r"\[([0-9.]+); (\d+)\]",
                   lambda match: "[" + ", ".join([match[1]] * int(match[2])) + "]",
                   match[1])
    return ast.literal_eval(array)


assert rust_array("PLANES") == fixture["planes"]
assert rust_array("VECTORS") == fixture["inputs"]["query"] + fixture["inputs"]["key"]
for mode, constant in (("PaperRatio", "PAPER"), ("RepoBucketMean", "REPO")):
    expected = fixture["modes"][mode]["expected_assignments"]
    flattened = [
        [value for table in row for value in table]
        for tensor in ("query", "key") for row in expected[tensor]
    ]
    assert rust_array(constant) == flattened, f"{mode}: fixture copy drift"
    print(f"{mode}: {len(flattened)} rows and {sum(map(len, flattened))} probabilities match the v1 fixture")
print(f"{len(fixture['planes'])} plane tables and all 4 projected inputs match")
print(f"{sha256(fixture_path.read_bytes()).hexdigest()} {fixture_path}")
