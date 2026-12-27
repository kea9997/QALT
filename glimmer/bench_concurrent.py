"""Resident NVFP4 comparisons with fixed token IDs. Run with -m glimmer.bench_concurrent."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from time import perf_counter

from .compare_basalt import digest, ledger, log_generation
from .nvfp4 import ASSISTANT, DEFAULT, STOP, Engine, answer, encode
from .nvfp4_chat import TextTokenizer


def workloads(tok, lengths):
    for length in lengths:
        # Vary the records, with a real query at one third of the document.
        rows = length // 17
        while True:
            _, text, expected = ledger(rows)
            ids = encode(tok, text, "low")
            if len(ids) <= length:
                break
            rows -= 10
            if rows < 1:
                raise ValueError("The template exceeds this workload size")
        yield str(length), [ids], expected
    yield (
        "pair",
        [
            encode(tok, task, "low")
            for task in (
                "Write a complete Python LRU cache module with type hints, docs and 12 tests.",
                "Explain the biology of coral reefs in a detailed 1200 word article with examples.",
            )
        ],
        None,
    )
    yield (
        "pair-long",
        [
            encode(tok, log_generation(250)[1], "low"),
            encode(
                tok,
                "Read the following observations.\n"
                + "\n".join(
                    f"Day {i} temperature {i % 27} rainfall {i % 7} mm."
                    for i in range(300)
                )
                + "\nWrite a Python script with 12 tests to summarize this weather data.",
                "low",
            ),
        ],
        None,
    )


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
    ) as p:

        def lines():
            for line in p.stdout:
                if line.startswith(("ERR", "BAD ", "BERR")):
                    raise RuntimeError(line)
                yield line.split()
            raise RuntimeError("Basalt exited")

        def run(prompts, cap):
            solo = len(prompts) == 1
            command = "".join(
                ("GEN" if solo else f"BGEN {i}")
                + f" {cap}"
                + (" more=1 " if i + 1 < len(prompts) else " ")
                + ",".join(map(str, ids))
                + "\n"
                for i, ids in enumerate(prompts)
            )
            out = [[] for _ in prompts]
            first, end = [None] * len(out), [None] * len(out)
            start = perf_counter()
            p.stdin.write(command)
            p.stdin.flush()
            admission = 0
            for fields in lines():
                if fields[0] == "BADM":
                    if int(fields[1]) != admission:
                        raise RuntimeError(fields)
                    if int(fields[2]) == 0:
                        end[admission] = perf_counter() - start
                    admission += 1
                    if all(end):
                        return out, first, end
                    continue
                if fields[0] == "DONE" and not solo:
                    continue
                if fields[0] == "REUSED" and int(fields[1]):
                    raise RuntimeError("unexpected reuse")
                if fields[0] in ("T", "BT"):
                    i = admission if fields[0] in ("T", "DONE") else int(fields[1])
                    if not out[i]:
                        first[i] = perf_counter() - start
                    out[i].extend(map(int, fields[1 if fields[0] == "T" else 2 :]))
                elif fields[0] in ("DONE", "BDONE"):
                    i = admission if fields[0] in ("T", "DONE") else int(fields[1])
                    end[i] = perf_counter() - start
                    if all(end):
                        return out, first, end

        try:
            for fields in lines():
                if fields[0] == "READY":
                    break

            def bench(prompts, cap):
                run([[1 + i] for i in range(len(prompts))], 1)
                return run(prompts, cap)

            yield bench
        finally:
            if p.poll() is None:
                try:
                    p.stdin.write("QUIT\n")
                    p.stdin.flush()
                    p.wait(timeout=12)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    p.kill()


@contextmanager
def qalt(a):
    e = Engine(
        DEFAULT,
        a.ctx,
        a.chunk,
        True,
        ASSISTANT,
        answer_budget=False,
        number_grammar=False,
    )
    print("chunk", e.chunk, file=sys.stderr)

    from .pair_decode import PairDecoder

    def bench(prompts, cap):
        if len(prompts) == 2 and pair:
            return pair.generate(prompts, [cap, cap])
        out, first, end = [], [], []
        start = perf_counter()
        for ids in prompts:

            def emit(tokens):
                if len(first) == len(out):
                    first.append(perf_counter() - start)

            tokens, _stats = e.generate(ids, cap, reuse=False, on_tokens=emit)
            end.append(perf_counter() - start)
            out.append(tokens)
        return out, first, end

    try:
        pair = PairDecoder(e) if not a.serial else None
        yield bench
    finally:
        e.g.close()


def compare(basalt_rows, qalt_rows):
    """Require matching input IDs, budgets and complete trials before reporting medians."""
    from statistics import median

    def index(rows, name):
        data = {}
        for row in rows:
            if row["engine"] != name or row["trial"] < 0:
                raise ValueError("Wrong engine or trial")
            key = row["case"], row["trial"]
            if key in data:
                raise ValueError("Duplicate measurement")
            data[key] = row
        return data

    b, q = index(basalt_rows, "basalt"), index(qalt_rows, "qalt")
    if not b or b.keys() != q.keys():
        raise ValueError("Unmatched trials")
    last = max(t for _, t in b)
    if last < 1:
        raise ValueError("No timed trials")
    for case in dict.fromkeys(k[0] for k in b):
        if (case, 0) not in b:
            raise ValueError("Missing warm-up")
        reference = b[case, 0]
        paired = len(reference["prompt"]) == 2
        metrics = []
        for engine in (b, q):
            readings = []
            for trial in range(last + 1):
                row = engine.get((case, trial))
                if not row or any(
                    row[k] != reference[k]
                    for k in ("prompt", "hashes", "date", "ctx", "cap")
                ):
                    raise ValueError("Mismatched workload")
                if paired:
                    if row["n"] != [row["cap"]] * 2:
                        raise ValueError("Different generated lengths")
                    value = sum(row["n"]) / max(row["end"])
                else:
                    if row["check"] is not True:
                        raise ValueError("Retrieval failed")
                    value = row["ttft"][0]
                if trial:
                    readings.append(value)
            metrics.append(median(readings))
        base, candidate = metrics
        gain = (candidate / base - 1) if paired else (1 - candidate / base)
        yield {
            "case": case,
            "metric": "aggregate_tok_s" if paired else "ttft_s",
            "trials": last,
            "basalt": base,
            "qalt": candidate,
            "improvement_pct": gain * 100,
        }


def main():
    if sys.argv[1:2] == ["report"]:
        report = argparse.ArgumentParser(description="Compare two JSONL runs")
        report.add_argument("files", nargs=2, type=Path, metavar="JSONL")
        runs = [
            [
                json.loads(line)
                for line in f.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            for f in report.parse_args(sys.argv[2:]).files
        ]
        for row in compare(*runs):
            print(json.dumps(row))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["basalt", "qalt"])
    parser.add_argument(
        "--exe",
        default="downloads/basalt011/dist/basalt-v0.11.0-windows-x64/bin/basalt.exe",
    )
    parser.add_argument("--pack", default="downloads/basalt010/bzz.basalt")
    parser.add_argument("--ctx", type=int, default=262144)
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=date.today(),
        help="Pin template date (YYYY-MM-DD)",
    )
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--chunk", type=int)
    parser.add_argument("--lengths", type=int, nargs="*", default=[4096, 16384, 32768])
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--limit", type=int, default=256)
    a = parser.parse_args()
    tok = TextTokenizer(DEFAULT)
    tok.template.globals["strftime_now"] = a.date.strftime
    if a.engine == "basalt" and (a.serial or a.chunk):
        parser.error("--serial and --chunk are QALT-only")
    if any(n < 512 for n in a.lengths) or a.limit <= 0 or a.repeat < 0:
        parser.error(
            "Need at least 512 prompt tokens, a positive output budget and nonnegative repeats"
        )
    cases = list(workloads(tok, a.lengths))
    if any(
        len(ids) + (96 if check else a.limit) > a.ctx
        for _, prompts, check in cases
        for ids in prompts
    ):
        parser.error("A benchmark workload exceeds the requested context")
    with (basalt if a.engine == "basalt" else qalt)(a) as run:
        for trial in range(a.repeat + 1):
            for case, prompts, expected in cases:
                cap = 96 if expected else a.limit
                out, first, end = run(prompts, cap)
                if not all(
                    ids and len(ids) <= cap and (len(ids) == cap or ids[-1] in STOP)
                    for ids in out
                ):
                    raise ValueError("incomplete generation")
                print(
                    json.dumps(
                        {
                            "engine": a.engine,
                            "ctx": a.ctx,
                            "serial": a.serial,
                            "date": a.date.isoformat(),
                            "trial": trial,
                            "case": case,
                            "prompt": list(map(len, prompts)),
                            "hashes": list(map(digest, prompts)),
                            "cap": cap,
                            "n": list(map(len, out)),
                            "outputs": list(map(digest, out)),
                            "ttft": first,
                            "end": end,
                            "tps": sum(map(len, out)) / max(end),
                            "check": answer(tok, out[0]).strip() == expected
                            if expected
                            else None,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
