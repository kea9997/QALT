"""Validate input identity before scoring or comparing any runs."""

import argparse
import json
import math
from collections import Counter
from datetime import date
from pathlib import Path
from statistics import median

from .agent_tools import load_unique_json
from .quality500 import CONTEXT, VERSION, fingerprint, prepare
from .quality_cases import GROUPS, SIZES
from .quality_score import calculate, expression, grade, same


def validate(rows, engine, work, config):
    if not rows or len(rows) != len(work) or len(rows) != SIZES[config["mode"]]:
        raise ValueError("Incomplete run")
    version = rows[0]["engine_version"]
    if not version:
        raise ValueError("Missing engine version")
    for r, (case, _, header) in zip(rows, work, strict=True):
        if (
            r["engine"] != engine
            or r["engine_version"] != version
            or not same(r["config"], config)
        ):
            raise ValueError(f"Mixed runs at {case.key}")
        if not same({k: r[k] for k in header}, header):
            raise ValueError(f"Case, prompt, cap or order mismatch at {case.key}")
        if not (
            type(r["generated"]) is int
            and 0 < r["generated"] <= case.cap
            and type(r["stop"]) is bool
            and 0 <= r["first_s"] <= r["end_s"]
            and math.isfinite(r["end_s"])
            and r["end_s"] > 0
        ):
            raise ValueError(f"Invalid measurements at {case.key}")
        r["verdict"] = grade(case, r)


def summarize(rows):
    n = len(rows)
    elapsed = sum(r["end_s"] for r in rows)
    decode_s = sum(r["end_s"] - r["first_s"] for r in rows)
    generated = sum(r["generated"] for r in rows)
    ends = sorted(r["end_s"] for r in rows)
    first = sorted(r["first_s"] for r in rows)
    return {
        "n": n,
        "passed": sum(r["verdict"] == "pass" for r in rows),
        "native_stop": sum(r["stop"] for r in rows),
        "visible_or_call": sum(bool(r["answer"].strip() or r["calls"]) for r in rows),
        "elapsed_s": round(elapsed, 4),
        "input": sum(r["prompt"] for r in rows),
        "generated": generated,
        "output_per_wall_s": round(generated / elapsed, 3),
        "prompt_tok_s": round(sum(r["prompt"] for r in rows) / sum(first), 3)
        if sum(first)
        else None,
        "decode_tok_s": round((generated - n) / decode_s, 3) if decode_s else None,
        "ttft_median_ms": round(median(first) * 1000, 2),
        "ttft_p95_ms": round(first[math.ceil(0.95 * n) - 1] * 1000, 2),
        "end_median_s": round(median(ends), 4),
        "end_p95_s": round(ends[math.ceil(0.95 * n) - 1], 4),
        "errors": dict(Counter(r["verdict"] for r in rows if r["verdict"] != "pass")),
    }


def compare(b, q):
    if not b or len(b) != len(q):
        raise ValueError("Missing paired rows")
    results = Counter()
    for a, z in zip(b, q, strict=True):
        if any(
            not same(a[k], z[k])
            for k in ("key", "config", "input_hash", "prompt", "cap", "case_hash")
        ):
            raise ValueError("Mismatched pair")
        x, y = a["verdict"] == "pass", z["verdict"] == "pass"
        results[
            "both"
            if x and y
            else "basalt_only"
            if x
            else "qalt_only"
            if y
            else "neither"
        ] += 1
    bs = sum(r["end_s"] for r in b)
    qs = sum(r["end_s"] for r in q)
    return {
        **{k: results[k] for k in ("both", "qalt_only", "basalt_only", "neither")},
        "same_token_output": sum(
            a["output_hash"] == z["output_hash"] for a, z in zip(b, q)
        ),
        "qalt_lower_latency": sum(z["end_s"] < a["end_s"] for a, z in zip(b, q)),
        "qalt_lower_ttft": sum(z["first_s"] < a["first_s"] for a, z in zip(b, q)),
        "qalt_time_saved_pct": round(100 * (1 - qs / bs), 3),
    }


def sections(rows):
    yield "overall", rows
    for g in GROUPS:
        yield g, [r for r in rows if r["key"].startswith(g + "-")]
    for target in sorted({r["target"] for r in rows if r["target"]}):
        yield f"long {target // 1024}K", [r for r in rows if r["target"] == target]
    for label in ("quick", "standard"):
        if len(rows) > SIZES[label]:
            yield label + " subset", rows[: SIZES[label]]


def markdown(data):
    cfg = data["config"]
    lines = [
        "# QALT Quality Benchmark 500",
        "",
        f"{cfg['mode'].title()} · seed {cfg['seed']} · template date {cfg['date']} · {cfg['model']} · {cfg['assistant']}",
        "",
        "Greedy, one request at a time, cold prefix, 262,144 context. One warm-up before each run.",
        "The timer includes prefill and generation. Basalt uses the native pipe. QALT runs in process.",
        "",
        "|Group|Engine|Pass|Stop|Time (s)|TTFT p50 / p95 (ms)|End p50 / p95 (s)|Output tokens|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group in next(iter(data["scores"].values())):
        for engine, groups in data["scores"].items():
            s = groups[group]
            lines.append(
                f"|{group}|{engine} {data['versions'][engine]}|{s['passed']}/{s['n']}|{s['native_stop']}|{s['elapsed_s']:.2f}|{s['ttft_median_ms']} / {s['ttft_p95_ms']}|{s['end_median_s']} / {s['end_p95_s']}|{s['generated']}|"
            )
    if "paired" in data:
        a = data["paired"]["overall"]
        lines.extend(
            [
                "",
                "## Paired results",
                "",
                f"Both passed {a['both']}, QALT only {a['qalt_only']}, Basalt only {a['basalt_only']}, both missed {a['neither']}.",
                f"QALT had lower completion latency on {a['qalt_lower_latency']} requests and lower time to first token on {a['qalt_lower_ttft']}.",
                f"Matching generated token sequences {a['same_token_output']}.",
            ]
        )
    lines.extend(["", "## Misses", ""])
    for engine, errors in data["misses"].items():
        lines.append(f"### {engine}")
        lines.append("")
        lines.extend(
            [f"- {key} · {reason}" for key, reason in errors.items()] or ["All passed."]
        )
        lines.append("")
    lines.extend(
        [
            "Synthetic tasks with repeated templates. Subsets overlap and are not extra trials.",
            "Code is a single integer expression tested on 20 vectors. Tools are parsed, never invoked.",
            "Dialogue histories are fixed and replayed without persistent KV. No open-ended writing is graded.",
        ]
    )
    return "\n".join(lines) + "\n"


def detailed(data, work, rows):
    """Embed only public case content and final answers as inert JSON."""
    items = []
    for i, (case, _, header) in enumerate(work):
        question = "\n".join(m["content"] for m in case.messages if m["role"] == "user")
        if case.target:
            question = question.rsplit("\n\n", 1)[-1]
        item = {
            "key": case.key,
            "prompt": header["prompt"],
            "target": header["target"],
            "question": question,
            "expected": case.expected[:3] if case.group == "code" else case.expected,
        }
        for name, results in rows.items():
            item[name] = {
                k: results[i][k]
                for k in ("answer", "calls", "verdict", "first_s", "end_s", "generated")
            }
            if case.group == "code" and results[i]["verdict"] == "wrong_result":
                node = expression(results[i]["answer"].strip())
                for x, y, want in case.expected:
                    got = calculate(node, x, y)
                    if not same(got, want):
                        item[name]["counterexample"] = (
                            f"f({x}, {y}) → {got}  (expected {want})"
                        )
                        break
        items.append(item)
    return {**data, "items": items}


def offline_html(data, work, rows):
    return render_html(detailed(data, work, rows))


def render_html(data):
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False).replace(
        "<", r"\u003c"
    )
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    return template.replace("__BENCHMARK_DATA__", payload)


def report(directory, model):
    rows = {}
    for engine in ("basalt", "qalt"):
        path = Path(directory) / (engine + ".jsonl")
        if path.exists():
            rows[engine] = [
                load_unique_json(line) for line in path.read_text("utf8").splitlines()
            ]
    if not rows or not all(rows.values()):
        raise ValueError("Missing results")
    config = next(iter(rows.values()))[0]["config"]
    if config["mode"] == "competitive" and len(rows) != 2:
        raise ValueError("Competitive requires both engines")
    a = argparse.Namespace(
        model=Path(model),
        seed=config["seed"],
        date=date.fromisoformat(config["date"]),
        mode=config["mode"],
    )
    tok, work = prepare(a)
    warm = tok.apply_chat_template(
        [{"role": "user", "content": "Return just the integer 73."}],
        reasoning_effort="low",
        tokenize=True,
    )
    expected = {
        "version": VERSION,
        "ctx": CONTEXT,
        "slots": 1,
        "greedy": True,
        "reuse": False,
        "model": a.model.name,
        "warmup": fingerprint(warm),
    }
    if any(not same(config[k], v) for k, v in expected.items()):
        raise ValueError("Unexpected benchmark configuration")
    groups = {}
    for engine, items in rows.items():
        validate(items, engine, work, config)
        groups[engine] = dict(sections(items))
    data = {
        "config": config,
        "versions": {k: v[0]["engine_version"] for k, v in rows.items()},
        "scores": {
            k: {name: summarize(g) for name, g in v.items()} for k, v in groups.items()
        },
        "misses": {
            k: {r["key"]: r["verdict"] for r in v if r["verdict"] != "pass"}
            for k, v in rows.items()
        },
    }
    if len(rows) == 2:
        data["paired"] = {
            name: compare(v, groups["qalt"][name])
            for name, v in groups["basalt"].items()
        }
    (Path(directory) / "summary.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", "utf8"
    )
    (Path(directory) / "report.md").write_text(markdown(data), "utf8")
    details = detailed(data, work, rows)
    (Path(directory) / "details.json").write_text(
        json.dumps(details, ensure_ascii=False, allow_nan=False), "utf8"
    )
    (Path(directory) / "report.html").write_text(render_html(details), "utf8")
    for k, v in data["scores"].items():
        print(k, v["overall"])
    return data
