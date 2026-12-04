import os
import itertools
import math
from hashlib import sha256
from pathlib import Path
import sys
import yaml

os.chdir(Path(__file__).resolve().parents[2])
if len(sys.argv) != 2 or sys.argv[1] not in {"quality", "numeric"}:
    raise SystemExit("Usage: race-a02-verify.py [quality|numeric]")

contract = Path("docs/race/assignment_contract.md")
fixture = Path("docs/race/fixtures/assignment_contract_v1.yaml")
data = yaml.safe_load(fixture.read_text())
assert data["semantics_version"] == 1
tol = data["comparison_atol"]
assert 0 < tol <= 1e-12
planes = data["planes"]
assert (len(planes), len(planes[0]), len(planes[0][0])) == (2, 2, 3)
corners = list(itertools.product((-1, 1), repeat=2))
assert data["corner_matrix"] == [list(row) for row in zip(*corners)]
assert data["expected_table_sum"] == 1
profiles = {"PaperRatio": ("unit_l2", "fixed", 1.0),
            "RepoBucketMean": ("supplied", "inverse_sqrt_head_dim", 1 / math.sqrt(3))}
assert set(data["modes"]) == set(profiles)
mode_outputs = []
for mode, (norm_mode, beta_mode, beta) in profiles.items():
    profile = data["modes"][mode]
    assert (profile["preprocessing"], profile["beta_policy"]) == (norm_mode, beta_mode)
    assert math.isclose(profile["expected_beta"], beta, abs_tol=tol, rel_tol=0)
    output = []
    for kind in ("query", "key"):
        for row, prepared, weights in zip(data["inputs"][kind],
                                          profile["expected_preprocessed"][kind],
                                          profile["expected_assignments"][kind], strict=True):
            assert len(row) == len(prepared) == 3
            assert len(weights) == len(planes)
            assert all(len(t) == len(corners) and min(t) > 0 for t in weights)
            norm = math.sqrt(sum(x*x for x in row))
            x = [v/norm for v in row] if norm and norm_mode == "unit_l2" else row
            assert all(abs(a-b) <= tol for a,b in zip(x, prepared, strict=True))
            for table, expected in zip(planes, weights, strict=True):
                assert abs(sum(expected) - 1) <= tol
                if sys.argv[1] == "numeric":
                    # The corner softmax factorizes into one binary distribution per bit.
                    z = [beta * math.tanh(sum(a*b for a,b in zip(plane,x,strict=True))) for plane in table]
                    actual = [math.prod(1 / (1 + math.exp(-2 * sign * val)) for sign,val in zip(corner,z))
                              for corner in corners]
                    assert all(abs(a-b) <= tol for a,b in zip(actual,expected,strict=True)), (mode, kind)
                    output.extend(actual)
    mode_outputs.append(output)
if sys.argv[1] == "numeric":
    assert any(abs(a-b) > tol for a,b in zip(*mode_outputs,strict=True))
    print("Both profiles match independent factorized corner probabilities and differ on non-unit inputs.")
for path in (contract, fixture):
    print(sha256(path.read_bytes()).hexdigest(), path)
