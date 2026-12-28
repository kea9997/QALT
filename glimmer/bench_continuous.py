"""Compare two resident engines under a FIFO backlog with two or four running slots.

Run once per engine, then use "report basalt.jsonl qalt.jsonl". The Basalt
clock includes native pipe transit. Both exclude model loading, tokenization
and trial zero. Per-request times are relative to the common queue arrival.
"""

import argparse
import json
import math
import os
import subprocess
import sys
from collections import deque
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from statistics import median
from time import perf_counter

from .compare_basalt import digest, log_generation
from .nvfp4 import ASSISTANT, DEFAULT, STOP, Engine, encode
from .nvfp4_chat import TextTokenizer

CASES = ("uneven", "equal", "long-first", "refill")


def edits(tok):
    """Sparse edits, fixed-length generation. No assistant prefix or cached rows."""
    snippets = [
        (
            "python",
            "def summarize(records):",
            '    {key} = sum(item["{key}"] for item in records)',
            "incoming",
            "received",
        ),
        (
            "typescript",
            "function metrics(data: Metric[]) {",
            "  const {key} = data.map(row => row.{key});",
            "outgoing",
            "sent",
        ),
        (
            "rust",
            "fn report(batch: &[Reading]) {",
            "    let {key}: f64 = batch.iter().map(|r| r.{key}).sum();",
            "cached",
            "stored",
        ),
        (
            "sql",
            "SELECT",
            "    SUM({key}) AS total_{key},",
            "total_dropped",
            "discarded",
        ),
    ]
    keys = [
        "incoming",
        "outgoing",
        "cached",
        "dropped",
        "queued",
        "waiting",
        "active",
        "completed",
        "pending",
        "failed",
        "slow",
        "expired",
        "missing",
        "late",
        "invalid",
        "skipped",
        "blocked",
        "retries",
        "hits",
        "misses",
        "reads",
        "writes",
        "jobs",
        "sessions",
    ]
    prompts = []
    for lang, header, line, old, new in snippets:
        code = header + "\n" + "\n".join(line.format(key=k) for k in keys)
        code += {
            "sql": "\n    COUNT(*) AS rows_count FROM counters;",
            "python": "\n    return locals()",
        }.get(lang, "\n}")
        prompt = f"Replace every occurrence of `{old}` with `{new}` in this {lang} code. Return the entire edited file verbatim in a single code fence. No other changes.\n```{lang}\n{code}\n```"
        prompts.append(encode(tok, prompt, "low"))
    return prompts, [256] * 4


def workloads(tok):
    a, b, c, d = [
        encode(tok, prompt, "low")
        for prompt in (
            "Write a complete Python LRU cache module with type hints, docs and 12 tests.",
            "Explain the biology of coral reefs in a detailed 1200 word article with examples.",
            "Write a complete Rust program that parses CSV, groups rows by date and prints a report. Include ten unit tests.",
            "Write a 1500 word travel guide for taking the train across Canada with a detailed itinerary for each day.",
        )
    ]
    long = encode(tok, log_generation(1000)[1], "low")
    return {
        "uneven": ([a, b, c, d], [192, 64, 128, 192]),
        "equal": ([a, b, c, d], [128] * 4),
        "long-first": ([long, b], [128, 128]),
        "refill": ([a, b, long, d], [192, 64, 128, 192]),
    }


def basalt_batch(proc, prompts, limits, max_slots=2, stats=None):
    """Route admission tokens and batch tokens by slot generation.

    Pre-encode every request before starting the timer. One queued BGEN
    replaces each BDONE, even if the other slot is still decoding.
    """
    if max_slots not in (2, 4) or len(prompts) != len(limits) or not prompts:
        raise ValueError("Invalid slot ceiling or batch")
    active = set()
    peak = 0
    ids = [",".join(map(str, seq)) for seq in prompts]
    out = [[] for _ in ids]
    first, end = [None] * len(ids), [None] * len(ids)
    slots = {}
    admitting = deque()
    pending = deque(range(len(ids)))

    def admit(slot, more=False):
        index = pending.popleft()
        slots[slot] = index
        admitting.append(slot)
        hint = " more=1" if more else ""
        proc.stdin.write(f"BGEN {slot} {limits[index]}{hint} {ids[index]}\n")
        if not more:
            proc.stdin.flush()

    start = perf_counter()
    initial = min(len(ids), max_slots)
    for i in range(initial):
        admit(i, more=i + 1 < initial)
    while slots:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Basalt exited while generating")
        fields = line.split()
        if not fields:
            continue
        tag = fields[0]
        if tag in ("ERR", "BAD", "BERR", "BWAIT"):
            raise RuntimeError(line)
        if tag == "REUSED" and int(fields[1]):
            raise RuntimeError("Unexpected prompt cache hit")
        if tag == "DONE":
            if len(fields) >= 6 and fields[5] not in ("length", "stop"):
                raise RuntimeError(line)
            continue
        if tag not in ("T", "BT", "BADM", "BDONE"):
            continue
        if tag in ("T", "BADM") and not admitting:
            raise RuntimeError(line)
        slot = admitting[0] if tag == "T" else int(fields[1])
        if slot not in slots:
            raise RuntimeError(line)
        index = slots[slot]
        now = perf_counter() - start
        if tag in ("T", "BT"):
            if not out[index]:
                first[index] = now
            out[index].extend(map(int, fields[1 if tag == "T" else 2 :]))
            continue
        if tag == "BADM":
            if admitting.popleft() != slot or fields[2] not in ("0", "1", "2"):
                raise RuntimeError(line)
            if fields[2] != "0":
                active.add(slot)
                peak = max(peak, len(active))
                continue
        elif fields[3] not in ("length", "stop") or int(fields[2]) != len(out[index]):
            raise RuntimeError(line)
        end[index] = now
        active.discard(slot)
        del slots[slot]
        if pending:
            admit(slot)
    if stats is not None:
        stats["peak_slots"] = peak
    return out, first, end


@contextmanager
def basalt(a, stats):
    env = os.environ.copy()
    env["PATH"] = (
        str(Path(sys.prefix) / "Lib/site-packages/nvidia/cu13/bin/x86_64")
        + os.pathsep
        + env["PATH"]
    )
    cmd = [
        a.exe,
        "--serve",
        "--model",
        a.pack,
        "--greedy",
        "--spec",
        "16",
        "--kv",
        "nvfp4",
        "--max-context",
        str(a.ctx),
        "--max-running",
        str(a.slots),
        "--stop-eos",
        "--eos-ids",
        ",".join(map(str, STOP)),
        "--prompt-cache",
        "0",
        "--conversation-cache-mib",
        "0",
        "--conversation-cache-disk-mib",
        "0",
    ]
    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf8",
        env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        try:
            for line in proc.stdout:
                if line.startswith("READY"):
                    break
                if line.startswith("ERR"):
                    raise RuntimeError(line)
            else:
                raise RuntimeError("No Basalt READY")

            def run(prompts, limits):
                basalt_batch(
                    proc, [[i + 1] for i in range(a.slots)], [1] * a.slots, a.slots
                )
                return basalt_batch(proc, prompts, limits, a.slots, stats)

            yield run
        finally:
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.wait(timeout=12)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    proc.kill()


@contextmanager
def qalt(a, stats):
    from .pair_decode import PairDecoder

    e = Engine(
        a.model,
        a.ctx,
        a.chunk,
        True,
        a.assistant,
        answer_budget=False,
        number_grammar=False,
        paged_kv=a.paged_kv,
    )
    try:
        print("chunk", e.chunk, file=sys.stderr)
        if a.engine == "qalt":
            decoder = PairDecoder(e, max_slots=a.slots)

            def run(prompts, limits):
                result = decoder.batch(prompts, limits)
                stats["peak_slots"] = decoder.peak_slots
                stats["edit_steps"] = sum(getattr(decoder, "edit_steps", ()))
                stats["available_slots"] = len(decoder.slots)
                pages = [getattr(slot, "paged_kv", None) for slot in decoder.slots]
                stats["paged_kv"] = any(p is not None for p in pages)
                if stats["paged_kv"]:
                    stats["mapped_bytes"] = [p.mapped_bytes if p else 0 for p in pages]
                return result

            yield run
        else:

            def serial(prompts, limits):
                outputs, first, end = [], [], []
                start = perf_counter()

                def emit(_):
                    if len(first) == len(outputs):
                        first.append(perf_counter() - start)

                for ids, cap in zip(prompts, limits):
                    tokens, _ = e.generate(ids, cap, reuse=False, on_tokens=emit)
                    end.append(perf_counter() - start)
                    outputs.append(tokens)
                return outputs, first, end

            stats["paged_kv"] = getattr(e, "paged_kv", None) is not None
            stats["peak_slots"] = 1
            yield serial
    finally:
        e.g.close()


def verify(row):
    count = len(row["prompt"])
    if count not in (2, 4) or any(
        len(row[k]) != count for k in ("hashes", "cap", "n", "ttft", "end", "outputs")
    ):
        raise ValueError("Missing result")
    slots = row.get("slots", 1 if row["engine"] == "serial" else 2)
    if type(slots) is not int or slots not in (
        (1,) if row["engine"] == "serial" else (2, 4)
    ):
        raise ValueError("Invalid slot ceiling")
    if "peak_slots" in row:
        peak = row["peak_slots"]
        if type(peak) is not int or not 1 <= peak <= min(slots, count):
            raise ValueError("Invalid peak slots")
    if any(type(x) is not int or x < 1 for k in ("cap", "n", "prompt") for x in row[k]):
        raise ValueError("Invalid token count")
    if row["cap"] != row["n"]:
        raise ValueError(f"Different generated lengths in {row['case']}: {row['n']}")
    if not all(
        t and e and 0 < t <= e and math.isfinite(e)
        for t, e in zip(row["ttft"], row["end"])
    ):
        raise ValueError("Invalid clock")


def compare(base, candidate, serial=None, *, aggregate=False):
    def index(rows, engines):
        data = {}
        for row in rows:
            verify(row)
            key = (row["case"], row["trial"])
            if row["engine"] not in engines or key in data or row["trial"] < 0:
                raise ValueError("Unexpected engine or duplicate trial")
            data[key] = row
        return data

    b, q = index(base, {"basalt"}), index(candidate, {"qalt"})
    controls = index(serial, {"serial"}) if serial is not None else None
    if b.keys() != q.keys() or not b:
        raise ValueError("Unmatched workloads")
    ceilings = {row.get("slots", 2) for data in (b, q) for row in data.values()}
    if len(ceilings) != 1:
        raise ValueError("Unequal or inconsistent slot ceilings")
    slots = ceilings.pop()
    last = max(t for _, t in b)
    if last < 1:
        raise ValueError("Missing timed runs")
    cases = list(dict.fromkeys(k[0] for k in b))
    faster = {"ttft": 0, "end": 0}
    for name in cases:
        ref = b.get((name, 0))
        report = {"case": name, "trials": last, "slots": slots}
        for label, data in (("basalt", b), ("qalt", q)):
            rows = [data.get((name, t)) for t in range(last + 1)]
            if not ref or any(
                not r
                or any(
                    r[k] != ref[k] for k in ("ctx", "date", "hashes", "prompt", "cap")
                )
                for r in rows
            ):
                raise ValueError("Missing trials or unequal work")
            timed = rows[1:]
            report[label] = median(sum(r["n"]) / max(r["end"]) for r in timed)
            if all("peak_slots" in row for row in timed):
                report[label + "_peak_slots"] = [row["peak_slots"] for row in timed]
            if label == "qalt" and all("mapped_bytes" in row for row in timed):
                report["qalt_mapped_bytes_after_batch"] = [
                    sum(row["mapped_bytes"]) for row in timed
                ]
            for field in ("ttft", "end"):
                report[label + "_" + field] = [
                    median(x) for x in zip(*(r[field] for r in rows[1:]))
                ]
        for field in faster:
            faster[field] += sum(
                left < right
                for left, right in zip(
                    report["qalt_" + field], report["basalt_" + field], strict=True
                )
            )
        report["improvement_pct"] = 100 * (report["qalt"] / report["basalt"] - 1)
        if controls is not None:
            control = controls.get((name, 0))
            if not control or any(
                control[k] != ref[k] for k in ("ctx", "date", "hashes", "prompt", "cap")
            ):
                raise ValueError("Missing or mismatched serial control")
            report["serial_matches"] = [
                all(q[name, t]["outputs"][i] == expected for t in range(last + 1))
                for i, expected in enumerate(control["outputs"])
            ]
        yield report
    if aggregate:
        # A complete trial is a series of separate workloads. Sum wall
        # durations first, then take the median rate over complete trials.
        tokens = sum(sum(b[name, 0]["n"]) for name in cases)
        requests = sum(len(b[name, 0]["n"]) for name in cases)
        total = {
            "case": "total",
            "trials": last,
            "slots": slots,
            "requests_per_trial": requests,
            "tokens_per_trial": tokens,
        }
        for label, data in (("basalt", b), ("qalt", q)):
            seconds = [
                sum(max(data[name, t]["end"]) for name in cases)
                for t in range(1, last + 1)
            ]
            total[label + "_seconds"] = seconds
            total[label] = median(tokens / sec for sec in seconds)
        # Report request-wise medians and individual trial pairs separately.
        # Pair by trial index only. The engines run at different times.
        total["timed_requests"] = requests * last
        for field, count in faster.items():
            total["faster_median_" + field] = count
            total["faster_timed_" + field] = sum(
                left < right
                for name in cases
                for t in range(1, last + 1)
                for left, right in zip(
                    q[name, t][field], b[name, t][field], strict=True
                )
            )
        total["improvement_pct"] = 100 * (total["qalt"] / total["basalt"] - 1)
        if controls is not None:
            total["matched_timed_outputs"] = sum(
                actual == expected
                for name in cases
                for t in range(1, last + 1)
                for actual, expected in zip(
                    q[name, t]["outputs"], controls[name, 0]["outputs"]
                )
            )
            total["timed_outputs"] = requests * last
        yield total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["report"]:
        p.add_argument(
            "files",
            type=Path,
            nargs="+",
            help="Combined measurements, or separate Basalt and QALT files",
        )
        p.add_argument(
            "--serial", type=Path, help="Optional serial control run with --repeat 0"
        )
        p.add_argument(
            "--aggregate",
            action="store_true",
            help="Append aggregate throughput from the sum of case times in each timed trial",
        )
        args = p.parse_args(sys.argv[2:])
        if len(args.files) not in (1, 2) or (len(args.files) == 1 and args.serial):
            p.error(
                "Use a single combined file or two engine files with optional --serial"
            )
        if args.serial:
            args.files.append(args.serial)
        runs = [
            [
                json.loads(line)
                for line in path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            for path in args.files
        ]
        if len(runs) == 1:
            combined = runs[0]
            names = ("basalt", "qalt", "serial")
            if any(r["engine"] not in names for r in combined):
                p.error("Unknown engine in combined measurements")
            runs = [[r for r in combined if r["engine"] == name] for name in names]
            if not runs[-1]:
                runs.pop()
        for row in compare(*runs, aggregate=args.aggregate):
            print(json.dumps(row))
        return
    p.add_argument("--engine", required=True, choices=["basalt", "qalt", "serial"])
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cases", nargs="+", choices=(*CASES, "edit"), default=CASES)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--model", type=Path, default=DEFAULT)
    p.add_argument("--assistant", type=Path, default=ASSISTANT)
    p.add_argument(
        "--exe",
        default="downloads/basalt011/dist/basalt-v0.11.0-windows-x64/bin/basalt.exe",
    )
    p.add_argument("--pack", default="downloads/basalt010/bzz.basalt")
    p.add_argument("--ctx", type=int, default=262144)
    p.add_argument("--date", type=date.fromisoformat, default=date.today())
    p.add_argument("--chunk", type=int)
    p.add_argument("--slots", type=int, choices=(2, 4), default=2)
    p.add_argument(
        "--no-paged-kv",
        action="store_false",
        dest="paged_kv",
        help="Use contiguous KV on QALT or the serial reference",
    )
    a = p.parse_args()
    if (
        a.repeat < 0
        or len(set(a.cases)) != len(a.cases)
        or ((a.chunk is not None or not a.paged_kv) and a.engine == "basalt")
    ):
        p.error("Invalid repeat count, duplicate case or QALT-only configuration")
    tok = TextTokenizer(a.model)
    tok.template.globals["strftime_now"] = a.date.strftime
    cases = workloads(tok)
    if "edit" in a.cases:
        cases["edit"] = edits(tok)
    for name in a.cases:
        prompts, limits = cases[name]
        if any(len(ids) + cap + 15 > a.ctx for ids, cap in zip(prompts, limits)):
            p.error("Insufficient context")
    stats = {}
    with (
        (basalt if a.engine == "basalt" else qalt)(a, stats) as run,
        a.output.open("w", encoding="utf8") as file,
    ):
        for trial in range(a.repeat + 1):
            for name in a.cases:
                prompts, limits = cases[name]
                out, first, end = run(prompts, limits)
                row = {
                    "engine": a.engine,
                    "slots": a.slots if a.engine != "serial" else 1,
                    **stats,
                    "date": a.date.isoformat(),
                    "ctx": a.ctx,
                    "trial": trial,
                    "case": name,
                    "prompt": list(map(len, prompts)),
                    "hashes": list(map(digest, prompts)),
                    "cap": limits,
                    "n": list(map(len, out)),
                    "outputs": list(map(digest, out)),
                    "ttft": first,
                    "end": end,
                    "tps": sum(map(len, out)) / max(end),
                }
                verify(row)
                line = json.dumps(row)
                print(line, file=file, flush=True)
                print(line, flush=True)


if __name__ == "__main__":
    main()
