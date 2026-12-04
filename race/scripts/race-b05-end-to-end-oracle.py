import os
import ast
from copy import deepcopy
from math import exp, fsum, log1p, sqrt
from pathlib import Path
import re
import runpy

import yaml

os.chdir(Path(__file__).resolve().parents[2])

source_dir = Path("docs/race/fixtures")
ref = runpy.run_path(str(source_dir / "verify_causal_oracle.py"))
fixture = yaml.safe_load((source_dir / "causal_oracle_v1.yaml").read_text())
gradient = yaml.safe_load((source_dir / "gradient_visibility_v1.yaml").read_text())["end_to_end"]
inputs = fixture["inputs"]
upstream = gradient["output_adjoints"]
step = gradient["f64_reference_step"]
theta_initial = gradient["paper_learned_theta_initial"]


def loss(args, mode, theta=None):
    q, k, v = [args[name] for name in ("query", "key", "value")]
    repo = mode == "RepoBucketMean"
    if not repo:
        q, k = [[ref["unit"](row) for row in rows] for rows in (q, k)]
    beta = (1 / sqrt(len(q[0]))) if repo else (1 if theta is None else log1p(exp(theta)))
    q, k = [ref["soft_assignments"](rows, args["planes"], beta) for rows in (q, k)]
    context, _, _ = ref["prefix_causal"](q, k, v, fixture["epsilon"] if repo else None)
    return fsum(a * b for row, adj in zip(context, upstream, strict=True)
                for a, b in zip(row, adj, strict=True))


result = {}
for mode in ("PaperRatio", "RepoBucketMean"):
    gradients = {}
    for name in ("query", "key", "value"):
        grads = []
        for row_index, row in enumerate(inputs[name]):
            for column_index, value in enumerate(row):
                probe = deepcopy(inputs)
                probe[name][row_index][column_index] = value + step
                above = loss(probe, mode)
                probe[name][row_index][column_index] = value - step
                below = loss(probe, mode)
                grads.append((above - below) / (2 * step))
        gradients[name] = grads
    result[mode] = gradients
result["PaperRatio"]["theta"] = (loss(inputs, "PaperRatio", theta_initial + step)
                                  - loss(inputs, "PaperRatio", theta_initial - step)) / (2 * step)
source = Path("examples/race-language-model/src/race/gradients.rs").read_text()


def rust_constant(name):
    match = re.search(rf"\bconst {name}: [^=]*= (.*?);\n", source, re.S)
    if not match:
        raise ValueError(f"Missing Rust oracle constant {name}")
    return ast.literal_eval(match[1])


assert rust_constant("ADJOINTS") == upstream
assert rust_constant("THETA_INITIAL") == theta_initial
assert rust_constant("ATOL") == gradient["fp32_gradient_tolerance"]["atol"]
assert rust_constant("RTOL") == gradient["fp32_gradient_tolerance"]["rtol"]
for mode, name in (("PaperRatio", "PAPER_QKV"), ("RepoBucketMean", "REPO_QKV")):
    actual = rust_constant(name)
    expected = [result[mode][key] for key in ("query", "key", "value")]
    assert len(actual) == len(expected)
    errors = [abs(x - y) for a, b in zip(actual, expected, strict=True)
              for x, y in zip(a, b, strict=True)]
    assert max(errors) <= 3e-10, f"{mode}: gradient expectation drift"
    print(f"{mode}: matched {len(errors)} independent f64 coordinate derivatives, max absolute difference {max(errors):.3g}")
theta_error = abs(rust_constant("PAPER_THETA") - result["PaperRatio"]["theta"])
assert theta_error <= 3e-10
print(f"Learned PaperRatio theta derivative {result['PaperRatio']['theta']:.12g}, expected constant difference {theta_error:.3g}")

