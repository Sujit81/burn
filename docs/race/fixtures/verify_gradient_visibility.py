"""Check v1 masking and causal gradients with CPU Python and PyYAML.

Run `python3 -B docs/race/fixtures/verify_gradient_visibility.py`.
The fixture also records the later end-to-end gradient comparison contract.
"""

from copy import deepcopy
from math import fsum, isfinite
from pathlib import Path

import yaml

from verify_causal_oracle import check_close, dot, normalized_readout, weighted_sum


INPUT_GRADIENTS = (
    ("query_assignments", "d_query_assignments"),
    ("key_assignments", "d_key_assignments"),
    ("value", "d_value"),
)


def direct_context(query, keys, values, validity, epsilon):
    """Compute causal weights in token space, without prefix state or adjoints."""
    context = []
    for t, (query_row, valid) in enumerate(zip(query, validity, strict=True)):
        if not valid:
            context.append([0.0] * len(values[0]))
            continue
        visible = [j for j in range(t + 1) if validity[j]]
        prefix_keys = [keys[j] for j in visible]
        prefix_values = [values[j] for j in visible]
        if epsilon is None:
            weights = [dot(query_row, key) for key in prefix_keys]
            context.append(normalized_readout(weights, prefix_values, fsum(weights)))
        else:
            bucket_weights = [
                q / (fsum(column) + epsilon)
                for q, column in zip(query_row, zip(*prefix_keys, strict=True), strict=True)
            ]
            context.append(weighted_sum([dot(bucket_weights, key) for key in prefix_keys], prefix_values))
    return context


def prefix_adjoint(query, keys, values, output_adjoints, validity, epsilon):
    """Build inclusive summaries, then apply analytic local adjoints in reverse order."""
    slots, width = len(keys[0]), len(values[0])
    mass = [0.0] * slots
    weighted_values = [[0.0] * width for _ in mass]
    context = [[0.0] * width for _ in validity]
    prefix = []
    for t, (query_row, key_row, value, valid) in enumerate(zip(query, keys, values, validity, strict=True)):
        if not valid:
            continue
        mass = [a + k for a, k in zip(mass, key_row, strict=True)]
        weighted_values = [
            [u + k * v for u, v in zip(row, value, strict=True)]
            for row, k in zip(weighted_values, key_row, strict=True)
        ]
        prefix.append((t, mass, weighted_values))
        if epsilon is None:
            context[t] = normalized_readout(query_row, weighted_values, dot(query_row, mass))
        else:
            weights = [q / (a + epsilon) for q, a in zip(query_row, mass, strict=True)]
            context[t] = weighted_sum(weights, weighted_values)

    d_query = [[0.0] * slots for _ in validity]
    d_keys = [[0.0] * slots for _ in validity]
    d_values = [[0.0] * width for _ in validity]
    mass_adjoint = [0.0] * slots
    weighted_adjoint = [[0.0] * width for _ in mass]
    for t, a, u in reversed(prefix):
        g = output_adjoints[t]
        projection = [dot(g, row) for row in u]
        if epsilon is None:
            denominator = dot(query[t], a)
            output_projection = dot(g, context[t])
            if denominator > 0:
                for s, q in enumerate(query[t]):
                    d_query[t][s] = (projection[s] - a[s] * output_projection) / denominator
                    mass_adjoint[s] -= q * output_projection / denominator
                    for d, g_d in enumerate(g):
                        weighted_adjoint[s][d] += q * g_d / denominator
        else:
            for s, q in enumerate(query[t]):
                denominator = a[s] + epsilon
                d_query[t][s] = projection[s] / denominator
                mass_adjoint[s] -= q * projection[s] / denominator**2
                for d, g_d in enumerate(g):
                    weighted_adjoint[s][d] += q * g_d / denominator

        # Even with zero local readout, carry adjoints arriving from future valid queries.
        d_keys[t] = [
            adjoint + dot(row, values[t]) for adjoint, row in zip(mass_adjoint, weighted_adjoint, strict=True)
        ]
        d_values[t] = weighted_sum(keys[t], weighted_adjoint)

    return {
        "context": context,
        "final_mass": mass,
        "final_weighted_values": weighted_values,
        "d_query_assignments": d_query,
        "d_key_assignments": d_keys,
        "d_value": d_values,
    }


def heads(inputs):
    return zip(
        *(inputs[name] for name in ("query_assignments", "key_assignments", "value", "output_adjoints")), strict=True
    )


def weighted_loss(inputs, validity, epsilon):
    return fsum(
        dot(context_row, adjoint)
        for q, k, v, output_adjoints in heads(inputs)
        for context_row, adjoint in zip(direct_context(q, k, v, validity, epsilon), output_adjoints, strict=True)
    )


def check_differences(label, inputs, validity, epsilon, actual, policy):
    probe = deepcopy(inputs)
    step = policy["step"]
    tolerance = policy["tolerance"]
    max_error = 0.0
    count = 0
    for name, gradient in INPUT_GRADIENTS:
        for h, tokens in enumerate(probe[name]):
            for t, row in enumerate(tokens):
                for i, center in enumerate(row):
                    if not isfinite(center) or (name != "value" and validity[t] and not step < center < 1.0 - step):
                        raise ValueError(f"{label}.{name}[{h}][{t}][{i}]: outside the finite-difference domain")
                    row[i] = center + step
                    upper = weighted_loss(probe, validity, epsilon)
                    row[i] = center - step
                    lower = weighted_loss(probe, validity, epsilon)
                    row[i] = center
                    error = check_close(
                        f"{label}.{gradient}[{h}][{t}][{i}]",
                        (upper - lower) / (2 * step),
                        actual[h][gradient][t][i],
                        **tolerance,
                    )
                    max_error = max(max_error, error)
                    count += 1
    return count, max_error


def check_assignment_rows(label, query, keys, validity, tables):
    slots = len(query[0])
    buckets, remainder = divmod(slots, tables)
    if remainder or not buckets or buckets & (buckets - 1):
        raise ValueError(f"{label}: expected L tables of R=2^P buckets")
    for name, tokens in (("query", query), ("key", keys)):
        for t, (row, valid) in enumerate(zip(tokens, validity, strict=True)):
            if len(row) != slots:
                raise ValueError(f"{label}.{name}[{t}]: expected {slots} assignments")
            if not valid:
                continue
            for start in range(0, slots, buckets):
                table = row[start : start + buckets]
                if any(not 0.0 <= weight <= 1.0 for weight in table):
                    raise ValueError(f"{label}.{name}[{t}]: expected probabilities in [0, 1]")
                check_close(f"{label}.{name}[{t}] table {start // buckets} mass", fsum(table), 1.0, atol=1e-12, rtol=0.0)


def check_case(case, mode, epsilon, tolerances, difference_policy):
    label = f"{case['id']} {mode}"
    inputs, validity = case["inputs"], case["validity"]
    actual = []
    prefix_len = sum(validity)
    if validity != [True] * prefix_len + [False] * (len(validity) - prefix_len):
        raise ValueError(f"{label}: expected a right-padded validity mask")
    for h, (q, k, v, adjoints) in enumerate(heads(inputs)):
        check_assignment_rows(f"{label} head {h}", q, k, validity, case["tables"])
        result = prefix_adjoint(q, k, v, adjoints, validity, epsilon)
        check_close(
            f"{label} head {h} direct context", direct_context(q, k, v, validity, epsilon), result["context"], **tolerances
        )

        for name in ("context", "d_query_assignments", "d_key_assignments", "d_value"):
            for row in result[name][prefix_len:]:
                if any(value != 0.0 for value in row):
                    raise AssertionError(f"{label}.{name}: masked row must be exactly zero")
        if 0 < prefix_len < len(validity):
            trimmed = prefix_adjoint(
                q[:prefix_len], k[:prefix_len], v[:prefix_len], adjoints[:prefix_len], validity[:prefix_len], epsilon
            )
            for name, expected in trimmed.items():
                observed = result[name] if name.startswith("final_") else result[name][:prefix_len]
                check_close(f"{label}.{name} padding invariance", observed, expected, atol=0.0, rtol=0.0)
        actual.append(result)

    expected = case["expected"][mode]
    snapshot_error = max(
        check_close(f"{label}.{name}", [head[name] for head in actual], expected[name], **tolerances)
        for name in actual[0]
    )
    report = f"{label}: snapshot max abs error {snapshot_error:.3g}"
    if case["finite_differences"]:
        count, error = check_differences(label, inputs, validity, epsilon, actual, difference_policy)
        report += f", {count} finite differences max abs error {error:.3g}"
    print(report)


def main():
    with Path(__file__).with_name("gradient_visibility_v1.yaml").open(encoding="utf-8") as stream:
        fixture = yaml.safe_load(stream)
    if fixture["semantics_version"] != 1 or fixture["epsilon"] != 1e-6:
        raise ValueError("Expected semantics v1 with RepoBucketMean epsilon 1e-6")
    for case in fixture["cases"]:
        for mode, epsilon in (("PaperRatio", None), ("RepoBucketMean", fixture["epsilon"])):
            check_case(case, mode, epsilon, fixture["snapshot_tolerance"], fixture["finite_difference"])


if __name__ == "__main__":
    main()
