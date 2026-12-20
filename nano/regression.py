"""Compare two JSON results from compare.py. Use the same machine and flags."""

import argparse
import json
import math
import statistics
from pathlib import Path


def compare(base, trial, tolerance):
    if not 0 <= tolerance < 1:
        raise ValueError("tolerance must be in [0,1)")
    for field in ("model_bytes", "backend", "context", "generated", "units"):
        if base[field] != trial[field]:
            raise ValueError(f"different {field}")
    if not base["cases"] or base["cases"].keys() != trial["cases"].keys():
        raise ValueError("input lengths differ")
    changes = []
    for n, b in base["cases"].items():
        a = trial["cases"][n]
        if (
            not a["samples"]
            or len(a["samples"]) != len(b["samples"])
            or a["prompt_sha256"] != b["prompt_sha256"]
        ):
            raise ValueError(f"input or sample count mismatch at {n}")
        for i, name in enumerate(base["units"]):

            def median(case, column):
                values = [pair[column] for pair in case["samples"]]
                if not all(math.isfinite(x) and x > 0 for x in values):
                    raise ValueError("invalid throughput")
                return statistics.median(values)

            before, after = median(b, i), median(a, i)
            changes.append(
                (n, name, after / before - 1, after < before * (1 - tolerance))
            )
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()
    changes = compare(
        json.loads(args.baseline.read_text()),
        json.loads(args.candidate.read_text()),
        args.tolerance,
    )
    for n, name, delta, fail in changes:
        print(n, name, f"{delta:+.2%}", "REGRESSION" if fail else "OK")
    raise SystemExit(int(any(row[-1] for row in changes)))
