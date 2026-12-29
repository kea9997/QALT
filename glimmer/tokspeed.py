"""Offline Quality 500 aggregate export. No network, inference or raw transcripts."""

import argparse
import json
import math
import re
from datetime import date
from pathlib import Path
from statistics import median

from .quality_cases import SIZES, cases

MODEL = "Muse-Glimmer-1.5-30B-NVFP4-Uncensored"
DRAFT = "Muse-Glimmer-1.5-30B-NVFP4-assistant"
VERSION = re.compile(r"\d{1,3}\.\d{1,3}\.\d{1,3}(?:[.-](?:dev|rc|beta)\d{1,4})?")


def require(value):
    if not value:
        raise ValueError("Unsupported or incomplete Quality 500 report")


def gpu_label(name):
    match = re.fullmatch(
        r"(?:NVIDIA )?(?:GeForce )?(RTX [2354]\d{3}(?: Ti)?(?: SUPER)?(?: Laptop)?)(?: GPU)?",
        str(name),
    )
    return match[1].replace("SUPER", "Super") if match else ""


def aggregate(c, gpu, rows, profile):
    mode = c["mode"]
    require(mode in SIZES and len(rows) == (2 if mode == "competitive" else 1))
    require(type(c["seed"]) is int and 0 <= c["seed"] <= 2147483647)
    require(type(c["ctx"]) is int and 4096 <= c["ctx"] <= 1048576)
    day = date.fromisoformat(c["date"]).isoformat()
    engines = []
    for name, version, s in rows:
        require(VERSION.fullmatch(version))
        n = SIZES[mode]
        require(s["n"] == n)
        for key in ("passed", "native_stop"):
            require(type(s[key]) is int and 0 <= s[key] <= n)
        for key in ("decode_tok_s", "prompt_tok_s", "ttft_median_ms", "elapsed_s"):
            require(
                type(s[key]) in (int, float)
                and math.isfinite(s[key])
                and 0 < s[key] <= 1e6
            )
        engines.append(
            {
                "engine": name,
                "version": version,
                "passed": s["passed"],
                "stop": s["native_stop"],
                "decode": s["decode_tok_s"],
                "prefill": s["prompt_tok_s"],
                "first": s["ttft_median_ms"],
                "seconds": s["elapsed_s"],
            }
        )
    return {
        "format": "tokspeed-engine/1",
        "suite": "quality500-v1",
        "mode": mode,
        "model": profile,
        "gpu": gpu,
        "detection": "sensor" if gpu else "unknown",
        "date": day,
        "ctx": c["ctx"],
        "seed": c["seed"],
        "slots": 1,
        "greedy": True,
        "reuse": False,
        "engines": engines,
    }


def export(data):
    c = data["config"]
    require(c["version"] == 1 and c["model"] == MODEL and c["assistant"] == DRAFT)
    require(c["slots"] == 1 and c["greedy"] is True and c["reuse"] is False)
    require(
        c["warmup"]
        == "ddf19aab33fd5dfebbcf9b6ee43e9662a98bf38195f92329526786bce0234a12"
    )
    names = {gpu_label(sample.get("name")) for sample in data.get("samples", [])}
    gpu = names.pop() if len(names) == 1 else ""
    scores = data["scores"]
    require(set(scores) == set(data["versions"]) and set(scores) <= {"qalt", "basalt"})
    rows = [
        (key, data["versions"][key], scores[key]["overall"]) for key in sorted(scores)
    ]
    return aggregate(c, gpu, rows, "glimmer-1.5-30b-nvfp4")


def sm86(lines):
    """Separate FP16 SM86 harness. Exclude prefix replays and multi-round logs."""
    c, *records = map(json.loads, lines)
    require(
        c["model"] == "INT4-uncensored"
        and c["assistant"] == "INT4-assistant-KO-DFlash2"
    )
    require(c["kv"] in ("static", "auto"))
    rows = [r for r in records if "round" in r]
    n = len(rows)
    mode = {50: "quick", 100: "standard", 500: "full"}[n]
    require(all(r["round"] == 0 and r["cached"] == 0 for r in rows))
    require([r["key"] for r in rows] == [x.key for x in cases(mode, c["seed"])])
    first = [r["first"] for r in rows]
    s = {
        "n": n,
        "passed": sum(r["verdict"] == "pass" for r in rows),
        "native_stop": sum(r["stop"] for r in rows),
        "elapsed_s": round(sum(r["seconds"] for r in rows), 4),
        "ttft_median_ms": round(median(first) * 1000, 2),
        "prompt_tok_s": round(sum(r["prompt"] for r in rows) / sum(first), 3),
        "decode_tok_s": round(
            sum(r["generated"] - 1 for r in rows) / sum(r["decode_s"] for r in rows), 3
        ),
    }
    return aggregate(
        dict(c, mode=mode, ctx=262144),
        gpu_label(c["gpu"]),
        [("qalt", c["version"], s)],
        "glimmer-1.5-30b-int4-sm86",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="details.json or SM86 benchmark .jsonl"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        with args.source.open(encoding="utf-8-sig") as f:
            if args.source.suffix == ".jsonl":
                result = sm86(f)
            else:
                data = json.load(f)
                samples = args.source.with_name("samples.json")
                if samples.is_file():
                    data["samples"] = json.loads(samples.read_text("utf8"))
                result = export(data)
    except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
        parser.error("Unsupported or incomplete Quality 500 report")
    with args.output.open("x", encoding="utf8") as dest:
        json.dump(result, dest, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
