"""Check the v1 causal fixtures with scalar f64 and optional pinned PyTorch CPU FP32.

Run `python3 -B docs/race/fixtures/verify_causal_oracle.py` with PyYAML.
Add `--upstream /path/to/race_common.py` to also check the authors' pinned implementation.
"""

import argparse
from hashlib import sha256
from itertools import product
from math import acos, exp, fsum, hypot, pi, sqrt, tanh
from pathlib import Path

import yaml


def dot(left, right):
    return fsum(x * y for x, y in zip(left, right, strict=True))


def unit(vector):
    norm = hypot(*vector)
    return [component / (norm or 1.0) for component in vector]


def soft_assignments(tokens, planes, beta):
    corners = list(product((-1, 1), repeat=len(planes[0])))
    assignments = []
    for token in tokens:
        buckets = []
        for table in planes:
            projection = [beta * tanh(dot(plane, token)) for plane in table]
            logits = [dot(corner, projection) for corner in corners]
            shift = max(logits)
            weights = [exp(logit - shift) for logit in logits]
            total = fsum(weights)
            buckets.extend(weight / total for weight in weights)
        assignments.append(buckets)
    return assignments


def weighted_sum(weights, values):
    return [dot(weights, column) for column in zip(*values, strict=True)]


def normalized_readout(weights, values, denominator):
    if denominator == 0:
        return [0.0] * len(values[0])
    return [value / denominator for value in weighted_sum(weights, values)]


def pairwise_causal(query, keys, values, kernel):
    context = []
    for end, token in enumerate(query, start=1):
        weights = [kernel(token, key) for key in keys[:end]]
        context.append(normalized_readout(weights, values[:end], fsum(weights)))
    return context


def prefix_causal(query, keys, values, epsilon):
    mass = [0.0] * len(keys[0])
    weighted_values = [[0.0] * len(values[0]) for _ in mass]
    context = []
    for query_row, key_row, value in zip(query, keys, values, strict=True):
        for slot, key_weight in enumerate(key_row):
            mass[slot] += key_weight
            for d, component in enumerate(value):
                weighted_values[slot][d] += key_weight * component
        if epsilon is None:
            context.append(normalized_readout(query_row, weighted_values, dot(query_row, mass)))
        else:
            bucket_weights = [q / (a + epsilon) for q, a in zip(query_row, mass, strict=True)]
            context.append(weighted_sum(bucket_weights, weighted_values))
    return context, mass, weighted_values


def check_close(label, actual, expected, *, atol, rtol):
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise AssertionError(f"{label}: shape mismatch")
        return max(
            check_close(f"{label}[{i}]", a, e, atol=atol, rtol=rtol)
            for i, (a, e) in enumerate(zip(actual, expected, strict=True))
        )
    error = abs(actual - expected)
    if not error <= atol + rtol * abs(expected):
        raise AssertionError(f"{label}: got {actual:.17g}, expected {expected:.17g}, error {error:.3g}")
    return error


def check_snapshot(label, actual, expected, tolerance):
    errors = [
        f"{name}={check_close(f'{label}.{name}', array, expected[name], **tolerance):.3g}"
        for name, array in actual.items()
    ]
    print(f"{label} maximum absolute errors: {', '.join(errors)}")


def verify_scalar(fixture):
    inputs = fixture["inputs"]
    expected = fixture["expected"]
    tolerance = fixture["tolerances"]["scalar_f64"]
    raw_query, raw_keys, values = (inputs[name] for name in ("query", "key", "value"))
    planes = inputs["planes"]
    query_unit, key_unit = ([unit(token) for token in array] for array in (raw_query, raw_keys))
    power = len(planes[0])

    def angular_weight(query, key):
        cosine = min(1.0, max(-1.0, dot(query, key)))
        return (1.0 - acos(cosine) / pi) ** power

    if any(not hypot(*token) for token in raw_query + raw_keys):
        raise ValueError("The exact angular fixture requires nonzero Q and K vectors")
    angular_context = pairwise_causal(query_unit, key_unit, values, angular_weight)
    angular_error = check_close(
        "Exact powered angular", angular_context, expected["exact_powered_angular_context"], **tolerance
    )
    print(f"Exact powered angular maximum absolute error: {angular_error:.3g}")

    profiles = (
        ("PaperRatio", query_unit, key_unit, 1.0, None),
        ("RepoBucketMean", raw_query, raw_keys, 1.0 / sqrt(len(raw_query[0])), fixture["epsilon"]),
    )
    for mode, query, keys, beta, epsilon in profiles:
        query_assignments = soft_assignments(query, planes, beta)
        key_assignments = soft_assignments(keys, planes, beta)
        context, mass, weighted_values = prefix_causal(query_assignments, key_assignments, values, epsilon)
        check_snapshot(
            f"Scalar {mode}",
            {
                "query_assignments": query_assignments,
                "key_assignments": key_assignments,
                "context": context,
                "final_mass": mass,
                "final_weighted_values": weighted_values,
            },
            expected[mode],
            tolerance,
        )
        if mode == "PaperRatio":
            pairwise = pairwise_causal(query_assignments, key_assignments, values, dot)
            error = check_close("PaperRatio pairwise versus prefix", pairwise, context, **tolerance)
            print(f"PaperRatio pairwise versus prefix maximum absolute error: {error:.3g}")


def verify_upstream(fixture, path):
    source = path.read_bytes()
    pin = fixture["sources"]["upstream"]
    digest = sha256(source).hexdigest()
    if digest != pin["sha256"]:
        raise ValueError(f"{path}: SHA256 {digest} does not match {pin['revision']} ({pin['sha256']})")

    import torch

    # Execute the verified bytes directly so a module cache cannot bypass the pin.
    upstream = {"__name__": "pinned_race_common"}
    exec(compile(source, str(path), "exec"), upstream)

    def tensor(array):
        return torch.tensor(array, dtype=torch.float32, device="cpu")

    inputs = fixture["inputs"]
    query, keys, values = (tensor(inputs[name])[None, None] for name in ("query", "key", "value"))
    planes = tensor(inputs["planes"])
    tables, bits, width = planes.shape
    planes_t = planes.reshape(tables * bits, width).T.contiguous()
    corners_t = tensor(list(product((-1, 1), repeat=bits))).T.contiguous()
    with torch.inference_mode():
        key_assignments, query_assignments, packed_value, _ = upstream["soft_hash_probs"](
            query, keys, values, planes_t, corners_t, tables, bits, M=1, share_planes=True
        )
        context, mass, weighted_values = upstream["race_prefix_ref"](
            key_assignments, query_assignments, packed_value
        )

    print(f"Upstream {pin['revision']} SHA256 {digest}; PyTorch {torch.__version__}, CPU FP32")
    check_snapshot(
        "Upstream RepoBucketMean",
        {
            "query_assignments": query_assignments[0].tolist(),
            "key_assignments": key_assignments[0].tolist(),
            "context": context[0].tolist(),
            "final_mass": mass[0].tolist(),
            "final_weighted_values": weighted_values[0].tolist(),
        },
        fixture["expected"]["RepoBucketMean"],
        fixture["tolerances"]["upstream_fp32"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, metavar="RACE_COMMON_PY", help="run the pinned CPU reference")
    args = parser.parse_args()
    with Path(__file__).with_name("causal_oracle_v1.yaml").open(encoding="utf-8") as stream:
        fixture = yaml.safe_load(stream)
    if fixture["semantics_version"] != 1 or fixture["epsilon"] != 1e-6:
        raise ValueError("Expected causal semantics v1 with RepoBucketMean epsilon 1e-6")
    verify_scalar(fixture)
    if args.upstream is not None:
        verify_upstream(fixture, args.upstream)


if __name__ == "__main__":
    main()
