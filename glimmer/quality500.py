"""Single-stream paired quality runs. See docs/QUALITY500.md."""

import argparse
import json
import os
import re
from contextlib import contextmanager
from datetime import date
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from . import __version__
from .quality_cases import cases

VERSION = 1
CONTEXT = 262144


def fingerprint(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def render(tok, case):
    def encode(messages):
        return tok.apply_chat_template(
            messages, reasoning_effort="low", tools=case.tools, tokenize=True
        )

    messages = case.messages
    if case.target:
        # Keep only complete rows. Verify both the requested length and the lookup oracle.
        lines, query = messages[0]["content"].rsplit("\n\n", 1)
        header, *rows = lines.splitlines()
        width = len(tok.encode(rows[0] + "\n"))
        base = len(encode([{"role": "user", "content": header + "\n\n" + query}]))
        count = (case.target - base) // width
        text = "\n".join([header, *rows[:count]])
        key = re.search(r"item (\d+)", query)[1]
        hits = re.findall(rf"^item {key} \| \w+ (\d+) ", text, re.MULTILINE)
        if hits != ([] if case.expected == "MISSING" else [case.expected]):
            raise ValueError(f"Retrieval oracle mismatch {case.key}")
        messages = [{"role": "user", "content": text + "\n\n" + query}]
    ids = encode(messages)
    if case.target and not case.target - 32 <= len(ids) <= case.target + 4:
        raise ValueError(f"Unexpected length {case.key}: {len(ids)}")
    if len(ids) + case.cap + 16 > CONTEXT:
        raise ValueError("Prompt too long")
    return ids


def prepare(a):
    from .nvfp4_chat import TextTokenizer

    tok = TextTokenizer(a.model)
    tok.template.globals["strftime_now"] = a.date.strftime
    work = []
    seen = set()
    for c in cases(a.mode, a.seed):
        ids = render(tok, c)
        meta = {
            "key": c.key,
            "prompt": len(ids),
            "target": c.target,
            "cap": c.cap,
            "input_hash": fingerprint(ids),
            "case_hash": fingerprint(vars(c)),
        }
        if meta["input_hash"] in seen:
            raise ValueError(f"Duplicate input {c.key}")
        seen.add(meta["input_hash"])
        work.append((c, ids, meta))
    return tok, work


@contextmanager
def backend(a):
    if a.engine == "basalt":
        from .compare_basalt import basalt

        with basalt(a) as run:

            def invoke(ids, limit):
                out, first, end, _ = run(ids, limit)
                return out, first, end

            yield invoke
    else:
        from .bench_continuous import qalt

        with qalt(
            argparse.Namespace(
                **{**vars(a), "engine": "serial", "chunk": None, "paged_kv": True}
            ),
            {},
        ) as run:

            def invoke(ids, limit):
                out, first, end = run([ids], [limit])
                return out[0], first[0], end[0]

            yield invoke


def extract(tok, out, c):
    from .agent_tools import load_unique_json
    from .local_api import response_parts
    from .nvfp4 import STOP

    if not out or len(out) > c.cap:
        raise ValueError("Invalid output length")
    stop = out[-1] in STOP
    functions = {t["function"]["name"]: t["function"] for t in c.tools or []}
    try:
        text, calls = response_parts(tok.decode(out), functions, stop, native_stop=stop)
        parsed = [
            [f["name"], load_unique_json(f["arguments"])]
            for f in (call["function"] for call in calls)
        ]
        payload = {"answer": text, "calls": parsed}
        json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
    except (ValueError, TypeError, RecursionError, OverflowError):
        payload = {"answer": "", "calls": [], "malformed": True}
    return {
        **payload,
        "stop": stop,
        "generated": len(out),
        "output_hash": fingerprint(out),
    }


def run(a, progress=None):
    os.environ["QALT_SPARSE_GLOBAL"] = "0"
    tok, work = prepare(a)
    warm = tok.apply_chat_template(
        [{"role": "user", "content": "Return just the integer 73."}],
        reasoning_effort="low",
        tokenize=True,
    )
    meta = {
        "version": VERSION,
        "mode": a.mode,
        "seed": a.seed,
        "date": a.date.isoformat(),
        "ctx": a.ctx,
        "model": a.model.name,
        "assistant": a.assistant.name,
        "slots": 1,
        "greedy": True,
        "reuse": False,
        "warmup": fingerprint(warm),
    }
    engine_version = __version__ if a.engine == "qalt" else a.basalt_version
    path = a.directory / (a.engine + ".jsonl")
    if path.exists():
        raise FileExistsError(path)
    a.directory.mkdir(parents=True, exist_ok=True)
    print(
        a.engine,
        len(work),
        "cases",
        sum(len(ids) for _, ids, _ in work),
        "input tokens",
        flush=True,
    )
    if progress:
        progress("loading", a.engine)
    with backend(a) as generate:
        if progress:
            progress("warmup", a.engine)
        generate(warm, 128)
        start = perf_counter()
        with path.open("x", encoding="utf8") as f:
            for i, (case, ids, header) in enumerate(work, 1):
                if progress:
                    progress("running", a.engine, case)
                tokens, first, end = generate(ids, case.cap)
                row = {
                    **header,
                    **extract(tok, tokens, case),
                    "config": meta,
                    "engine": a.engine,
                    "engine_version": engine_version,
                    "first_s": first,
                    "end_s": end,
                }
                print(
                    json.dumps(row, ensure_ascii=False, allow_nan=False),
                    file=f,
                    flush=True,
                )
                if progress:
                    progress("completed", a.engine, case, row)
                if i % 10 == 0:
                    print(
                        a.engine, i, round(perf_counter() - start, 1), "s", flush=True
                    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("qalt", "basalt", "competitive", "report", "check")
    )
    p.add_argument("--mode", choices=("quick", "standard", "full"), default="full")
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--assistant", type=Path)
    p.add_argument("--exe", type=Path)
    p.add_argument("--pack", type=Path)
    p.add_argument("--basalt-version")
    p.add_argument("--seed", type=int, default=1512)
    p.add_argument("--date", type=date.fromisoformat, default=date.today())
    a = p.parse_args()
    a.ctx = CONTEXT
    if a.action == "check":
        _, work = prepare(a)
        print(
            len(work),
            sum(len(ids) for _, ids, _ in work),
            max(len(ids) for _, ids, _ in work),
        )
        return
    if a.action != "report" and not a.assistant:
        p.error("Supply --assistant for an inference run")
    if a.action in ("basalt", "competitive") and not (
        a.exe and a.pack and a.basalt_version
    ):
        p.error("Supply --exe, --pack and --basalt-version")
    if a.action == "competitive":
        a.mode = "competitive"
        if any(
            (a.directory / (name + ".jsonl")).exists() for name in ("basalt", "qalt")
        ):
            p.error("Competitive requires a fresh result directory")
    for engine in ("basalt", "qalt") if a.action == "competitive" else (a.action,):
        if engine != "report":
            a.engine = engine
            run(a)
    from .quality_report import report

    report(a.directory, a.model)


if __name__ == "__main__":
    main()
