"""Summarize paired single-pass runs without dropping failed or capped answers."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from .fresh100 import extended, requests


def read(path, engine, cases):
    rows = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row["case"]
        if row["engine"] != engine or key in rows or row["trial"] != 1:
            raise ValueError(
                f"{path} must contain exactly one timed {engine} trial per case"
            )
        if key not in cases or row["limit"] != cases[key][3]:
            raise ValueError(f"{key} has the wrong suite or cap")
        if not (0 < row["ttft"] < row["total"] and 1 <= row["n"] <= row["limit"]):
            raise ValueError(f"{key} has invalid timing or length")
        if not row["stop"] and row["n"] != row["limit"]:
            raise ValueError(f"{key} terminated early")
        if (cases[key][2] is None) != (row["check"] is None):
            raise ValueError(f"{key} has inconsistent answer checks")
        rows[key] = row
    if rows.keys() != cases.keys():
        raise ValueError(f"Incomplete run in {path}")
    return rows


def compare(paths, cases):
    runs = [read(p, "basalt" if i == 0 else "qalt", cases) for i, p in enumerate(paths)]
    for key in cases:
        if len({(r[key]["input_hash"], r[key]["prompt"]) for r in runs}) != 1:
            raise ValueError(f"Prompt mismatch for {key}")
        if (
            len(
                {(r[key]["output_hash"], r[key]["n"], r[key]["stop"]) for r in runs[1:]}
            )
            != 1
        ):
            raise ValueError(f"QALT output mismatch for {key}")
    return runs


def rate(row):
    return (row["n"] - 1) / (row["total"] - row["ttft"])


def summary(rows):
    elapsed = sum(r["total"] for r in rows)
    decode = sum(r["total"] - r["ttft"] for r in rows)
    speed = sum(r["n"] - 1 for r in rows) / decode
    return speed, elapsed, median(r["ttft"] for r in rows)


def holdout(key):
    return int(key[-2:]) % 5 == 0


def export_csv(path, cases, runs):
    fields = ["n", "ttft", "total", "stop", "visible_chars", "check", "steps"]
    labels = ["basalt", "qalt"] if len(runs) == 2 else ["basalt", "previous", "qalt"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "case",
                "split",
                "prompt_tokens",
                "limit",
                "request",
                *[f"{label}_{name}" for label in labels for name in ("tok_s", *fields)],
                "delta_pct",
                "wall_saved_s",
            ]
        )
        for k, (_, text, _, cap) in cases.items():
            rows = [d[k] for d in runs]
            b, q = rows[0], rows[-1]
            prompt = text.splitlines()[-1] if k.startswith("long") else text
            out.writerow(
                [
                    k,
                    "holdout" if holdout(k) else "dev",
                    b["prompt"],
                    cap,
                    prompt,
                    *[
                        v
                        for row in rows
                        for v in (
                            round(rate(row), 3),
                            *(row.get(name) for name in fields),
                        )
                    ],
                    round((rate(q) / rate(b) - 1) * 100, 2) if rate(b) else "",
                    round(b["total"] - q["total"], 4),
                ]
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--previous", type=Path)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--extended10", action="store_true")
    args = ap.parse_args()
    cases = {row[0]: row for row in (extended() if args.extended10 else requests())}
    paths = [p for p in (args.baseline, args.previous, args.candidate) if p is not None]
    runs = compare(paths, cases)
    print("Each run shows decode tok/s, total seconds and median first-token seconds.")
    print(
        "Wins compare current QALT against Basalt for decode, completion and first token."
    )
    for group in ("chat", "code", "write", "task", "long", "dev", "holdout", "all"):
        keys = [
            k
            for k in cases
            if k.startswith(group)
            or group == "all"
            or group == ("holdout" if holdout(k) else "dev")
        ]
        if not keys:
            continue
        b, q = runs[0], runs[-1]
        wins = (
            sum(rate(q[k]) > rate(b[k]) for k in keys),
            sum(q[k]["total"] < b[k]["total"] for k in keys),
            sum(q[k]["ttft"] < b[k]["ttft"] for k in keys),
        )
        print(
            group,
            len(keys),
            *[tuple(round(x, 4) for x in summary([d[k] for k in keys])) for d in runs],
            wins,
        )
    for p, rows in zip(paths, runs):
        print(
            p.name,
            "strict misses",
            [k for k, r in rows.items() if r["check"] is False],
            "no visible answer",
            [k for k, r in rows.items() if not r["visible_chars"]],
        )
    if args.csv:
        if args.csv.suffix.lower() != ".csv":
            ap.error("Use a .csv output file")
        export_csv(args.csv, cases, runs)


if __name__ == "__main__":
    main()
