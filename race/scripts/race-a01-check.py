"""Independent acceptance check for the first RACE work card."""
import os
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import sys
import yaml

os.chdir(Path(__file__).resolve().parents[2])
if len(sys.argv) != 2 or sys.argv[1] not in {"quality", "numeric"}:
    raise SystemExit("Usage: race-a01-check.py [quality|numeric]")

document = Path("docs/race/operator_contract.md")
fixture = Path("docs/race/fixtures/mode_contract_v1.yaml")
assert document.is_file()
raw = yaml.safe_load(fixture.read_text())
assert raw["semantics_version"] == 1
eps = Fraction(raw["repo_bucket_mean_epsilon"])
assert eps == Fraction(1, 10**6)
cases = {case["id"]: case for case in raw["cases"]}
assert len(cases) == len(raw["cases"])
assert {"unequal_bucket_mass", "multi_table_reduction"} <= cases.keys()

def numeric(node):
    if isinstance(node, list):
        return [numeric(child) for child in node]
    return Fraction(node)

for name, case in cases.items():
    query, key, values = (numeric(case[k]) for k in ("query_assignments", "key_assignments", "values"))
    valid = case["validity"]
    assert len(query) == len(key) == len(values) == len(valid) and all(type(i) is bool for i in valid)
    assert len(query) >= 1
    L, R, D = len(query[0]), len(query[0][0]), len(values[0])
    assert L > 0 and R > 0 and D > 0
    for tensor in (query, key):
        for step in tensor:
            assert len(step) == L
            assert all(len(row) == R and sum(row) == 1 and min(row) >= 0 for row in step)
    assert all(len(row) == D for row in values)
    if sys.argv[1] == "quality":
        continue
    paper, repo = [], []
    for t in range(len(query)):
        prefix = [j for j in range(t + 1) if valid[j]]
        scores = [sum(query[t][l][r] * key[j][l][r] for l in range(L) for r in range(R))
                  for j in prefix]
        # Compute PaperRatio directly in token space with explicit pairwise overlaps.
        paper.append([
            sum(score * values[j][d] for score, j in zip(scores, prefix, strict=True)) / sum(scores)
            if valid[t] and sum(scores) else 0 for d in range(D)
        ])
        # Compute the effective token weights after the repository's bucket normalization.
        masses = [[sum(key[j][l][r] for j in prefix) for r in range(R)] for l in range(L)]
        weights = [sum(query[t][l][r] * key[j][l][r] / (masses[l][r] + eps)
                       for l in range(L) for r in range(R)) for j in prefix]
        repo.append([sum(w * values[j][d] for w, j in zip(weights, prefix, strict=True))
                     if valid[t] else 0 for d in range(D)])
    assert paper == numeric(case["expected_context"]["PaperRatio"]), (name, paper)
    assert repo == numeric(case["expected_context"]["RepoBucketMean"]), (name, repo)
    assert paper != repo, name
    if name == "unequal_bucket_mass":
        assert L == 1
        assert any(len({sum(key[j][0][r] for j in range(t + 1) if valid[j])
                        for r in range(R)}) > 1 for t in range(len(key)) if valid[t])
    if name == "multi_table_reduction":
        assert L > 1
        assert any([x / L for x in row] != row for row in repo)
    print(f"{name}: both modes match direct exact-rational readouts")
for path in (document, fixture):
    print(sha256(path.read_bytes()).hexdigest(), path)
