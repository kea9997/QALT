"""Compare two resident engines under a FIFO backlog with two running slots.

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


def basalt_batch(proc, prompts, limits):
    """Route admission tokens and batch tokens by slot generation.

    Pre-encode every request before starting the timer. One queued BGEN
    replaces each BDONE, even if the other slot is still decoding.
    """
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
    admit(0, True)
    admit(1)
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
        slot = admitting[0] if tag == "T" else int(fields[1])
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
                continue
        elif fields[3] not in ("length", "stop") or int(fields[2]) != len(out[index]):
            raise RuntimeError(line)
        end[index] = now
        del slots[slot]
        if pending:
            admit(slot)
    return out, first, end


@contextmanager
def basalt(a):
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
        "2",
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
                basalt_batch(proc, [[1], [2]], [1, 1])
                return basalt_batch(proc, prompts, limits)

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
def qalt(a):
    from .pair_decode import PairDecoder

    e = Engine(
        a.model,
        a.ctx,
        a.chunk,
        True,
        a.assistant,
        answer_budget=False,
        number_grammar=False,
    )
    try:
        print("chunk", e.chunk, file=sys.stderr)
        if a.engine == "qalt":
            yield PairDecoder(e).batch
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

            yield serial
    finally:
        e.g.close()


def verify(row):
    count = len(row["prompt"])
    if count not in (2, 4) or any(
        len(row[k]) != count for k in ("hashes", "cap", "n", "ttft", "end", "outputs")
    ):
        raise ValueError("Missing result")
    if row["cap"] != row["n"]:
        raise ValueError(f"Different generated lengths in {row['case']}: {row['n']}")
    if not all(
        t and e and 0 < t <= e and math.isfinite(e)
        for t, e in zip(row["ttft"], row["end"])
    ):
        raise ValueError("Invalid clock")


def compare(base, candidate, serial=None):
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
    last = max(t for _, t in b)
    if last < 1:
        raise ValueError("Missing timed runs")
    for name in dict.fromkeys(k[0] for k in b):
        ref = b.get((name, 0))
        report = {"case": name, "trials": last}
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
            report[label] = median(sum(r["n"]) / max(r["end"]) for r in rows[1:])
            for field in ("ttft", "end"):
                report[label + "_" + field] = [
                    median(x) for x in zip(*(r[field] for r in rows[1:]))
                ]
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
        for row in compare(*runs):
            print(json.dumps(row))
        return
    p.add_argument("--engine", required=True, choices=["basalt", "qalt", "serial"])
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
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
    a = p.parse_args()
    if (
        a.repeat < 0
        or len(set(a.cases)) != len(a.cases)
        or (a.chunk is not None and a.engine == "basalt")
    ):
        p.error("Invalid repeat count, duplicate case or QALT-only chunk setting")
    tok = TextTokenizer(a.model)
    tok.template.globals["strftime_now"] = a.date.strftime
    cases = workloads(tok)
    for name in a.cases:
        prompts, limits = cases[name]
        if any(len(ids) + cap + 15 > a.ctx for ids, cap in zip(prompts, limits)):
            p.error("Insufficient context")
    with (
        (basalt if a.engine == "basalt" else qalt)(a) as run,
        a.output.open("w", encoding="utf8") as file,
    ):
        for trial in range(a.repeat + 1):
            for name in a.cases:
                prompts, limits = cases[name]
                out, first, end = run(prompts, limits)
                row = {
                    "engine": a.engine,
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
                line = json.dumps(row)
                print(line, file=file, flush=True)
                print(line, flush=True)
                verify(row)


if __name__ == "__main__":
    main()
