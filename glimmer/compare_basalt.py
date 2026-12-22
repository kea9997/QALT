"""Resident single-request benchmark on the same Muse token IDs, without prefix reuse."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np

from .bench_nvfp4 import CASES
from .nvfp4 import ASSISTANT, DEFAULT, STOP, Engine, answer, encode
from .nvfp4_chat import TextTokenizer

TASKS = CASES + (
    (
        "explain",
        "비가 내리는 원리를 초등학생에게 한국어로 세 문장으로 설명해 줘.",
        None,
    ),
    (
        "code",
        "Write a Python function to merge overlapping intervals. Include unit tests for five edge cases.",
        None,
    ),
    (
        "story",
        "바닷가 작은 서점에서 시작되는 추리소설의 첫 장을 한국어로 1000자 정도 써 줘.",
        None,
    ),
    (
        "retrieve",
        "Remember the number 871245."
        + " apple" * 4096
        + " What number did I tell you to remember? Reply with digits only.",
        "871245",
    ),
)


def ledger(lines):
    records = [
        f"Parcel {i + 1000} arrived on dock {(17 * i + 9) % 53 + 1} with tracking number {(271931 * i + 147251) % 900000 + 100000}."
        for i in range(lines)
    ]
    key = lines // 3
    return (
        f"ledger{lines}",
        "Read this shipping log.\n"
        + "\n".join(records)
        + f"\nWhat is the tracking number for parcel {key + 1000}? Reply with just the six digits.",
        str((271931 * key + 147251) % 900000 + 100000),
    )


LONG_CASES = (TASKS[-1], ledger(500), ledger(1000), ledger(2000))


def log_generation(lines):
    """Hold the generation task constant while varying the input length."""
    log = ledger(lines)[1].rsplit("\n", 1)[0]
    return (
        f"parser{lines}",
        log + "\nWrite a complete Python module to parse these lines, validate fields, "
        "flag malformed entries and duplicate parcel IDs, and summarize counts by dock. "
        "Include a command-line interface, type hints, and at least ten unit tests. "
        "Return Python code only.",
        None,
    )


GENERATION_CASES = (log_generation(250), log_generation(1000))
LONG_SUITE = (*LONG_CASES, *GENERATION_CASES)

# These fixed workloads have also been used for proposal calibration.
WORKLOADS = {
    "chat": (
        (
            "weekend",
            "이번 주말에 비가 온대. 집에서 가족이 같이 할 수 있는 놀이 세 가지를 준비물과 함께 추천해 줘.",
            None,
        ),
        (
            "bread",
            "오븐 없이 식빵을 바삭하게 굽는 방법을 초보자에게 짧게 설명해 줘.",
            None,
        ),
    ),
    "coding": (
        (
            "dedup",
            "Write a Python function called unique_by_key that removes duplicates from a list of dictionaries while preserving order. Include type hints, a docstring and three tests.",
            None,
        ),
        (
            "timeout",
            "TypeScript로 Promise에 시간 제한을 적용하는 withTimeout 함수를 구현하고 타이머 정리와 사용 예제도 보여 줘.",
            None,
        ),
    ),
    "codecheck": (
        (
            "chunks",
            "Implement a typed Python generator that batches any iterable into tuples of size n. Reject invalid sizes, keep the final short batch, and include pytest tests for a generator and empty input. Return code only.",
            None,
        ),
        (
            "indexby",
            "TypeScript로 객체 배열을 키별로 묶어 Map을 반환하는 제네릭 groupBy 함수를 작성해 줘. 외부 라이브러리 없이 중복 키와 빈 배열을 처리하고 테스트 세 개를 넣어 줘. 코드만 출력해 줘.",
            None,
        ),
    ),
    "writing": (
        (
            "station",
            "폐역의 유실물 보관함에서 내일 날짜가 찍힌 편지를 발견한 역무원의 이야기를 한국어 1인칭 시점으로 800자 정도 써 줘.",
            None,
        ),
        (
            "robot",
            "길 잃은 로봇과 정원사가 나누는 대화극을 써 줘. 서로 다른 말투로 유머를 살리고 마지막에 반전이 있게 해 줘.",
            None,
        ),
    ),
}


def digest(ids):
    return sha256(np.asarray(ids, "<i4").tobytes()).hexdigest()[:16]


def short_suite():
    """Pair all short tasks with their established output caps."""
    for key in ("chat", "coding", "writing", "codecheck"):
        for case in WORKLOADS[key]:
            yield (*case, 384 if key == "codecheck" else 256)
    for name, prompt, check in WORKLOADS["coding"]:
        yield (name + "768", prompt, check, 768)


def suite_subset(names):
    """Re-run any mix of the two suites with the original caps and order requested."""
    catalog = {case[0]: case for case in short_suite()}
    catalog.update({case[0]: (*case, 384) for case in LONG_SUITE})
    if len(set(names)) != len(names):
        raise ValueError("Specify each suite case only once")
    return [catalog[name] for name in names]


@contextmanager
def basalt(args):
    env = os.environ.copy()
    if os.name == "nt":
        env["PATH"] = (
            str(Path(sys.prefix) / "Lib/site-packages/nvidia/cu13/bin/x86_64")
            + os.pathsep
            + env["PATH"]
        )
    cmd = [
        str(args.exe),
        "--serve",
        "--model",
        str(args.pack),
        "--greedy",
        "--spec",
        "16",
        "--kv",
        "nvfp4",
        "--max-context",
        str(args.ctx),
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
        env=env,
        encoding="utf8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as p:

        def lines():
            for line in p.stdout:
                if line.startswith(("ERR", "BAD")):
                    raise RuntimeError(line)
                yield line
            raise RuntimeError("Basalt exited unexpectedly")

        def generate(ids, limit):
            payload = f"GEN {limit} " + ",".join(map(str, ids)) + "\n"
            tokens, first, cached = [], None, None
            start = perf_counter()
            p.stdin.write(payload)
            p.stdin.flush()
            for line in lines():
                if line.startswith("T "):
                    if not tokens:
                        first = perf_counter()
                    tokens.append(int(line[2:]))
                elif line.startswith("REUSED "):
                    cached = int(line.split()[1])
                elif line.startswith("DONE "):
                    end = perf_counter()
                    if not tokens or cached != 0 or len(tokens) > limit:
                        raise RuntimeError((line, len(tokens), cached))
                    return tokens, first - start, end - start, {"done": line.strip()}

        try:
            for line in lines():
                if line.startswith("READY "):
                    break

            def bench(ids, limit):
                # Replace the live slot with a disjoint one-token prompt outside the timed region.
                generate([1], 1)
                return generate(ids, limit)

            yield bench
        finally:
            if p.poll() is None:
                try:
                    p.stdin.write("QUIT\n")
                    p.stdin.flush()
                    p.wait(timeout=15)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    p.kill()


@contextmanager
def qalt(args):
    e = Engine(
        DEFAULT,
        args.ctx,
        args.chunk,
        True,
        ASSISTANT,
        grouped=not args.scalar_decode,
        prompt_lookup=not args.no_prompt_lookup,
        residual_draft=not args.bf16_draft,
        compact_draft=not args.full_draft_vocab,
        native_attention=not args.bf16_attention,
        v160_attention=args.v160_attention is not False,
        number_grammar=not args.no_number_grammar,
        answer_budget=not args.no_answer_budget,
    )
    outputs = {}

    def bench(ids, limit, *, concise=False):
        first = None

        def on_tokens(tokens):
            nonlocal first
            if first is None:
                first = perf_counter()

        cpu_start = process_time()
        start = perf_counter()
        tokens, stats = e.generate(
            ids, limit, on_tokens=on_tokens, reuse=False, concise=concise
        )
        total = perf_counter() - start
        cpu = process_time() - cpu_start
        if args.verify_target:
            previous = outputs.setdefault((tuple(ids), limit, concise), tokens)
            if previous != tokens:
                raise ValueError(
                    f"Inconsistent speculative output at {len(ids)} input tokens"
                )
        return (
            tokens,
            first - start,
            total,
            {
                "steps": stats["steps"],
                "chunk": e.chunk,
                "native_attention": e.native_attention,
                "bf16_qkv_layers": sum(not layer.qkv.residual for layer in e.layers),
                "bf16_o_layers": sum(not layer.o.residual for layer in e.layers),
                "native_draft_head": stats["native_draft_head"],
                "device_steps": stats["device_steps"],
                "fused_steps": stats["fused_steps"],
                "lookup_steps": stats["lookup_steps"],
                "tail_steps": stats["tail_steps"],
                "compact_steps": stats["compact_steps"],
                "number_grammar": stats["number_grammar"],
                "constrained_steps": stats["constrained_steps"],
                "answer_transition": stats["answer_transition"],
                "cpu_seconds": cpu,
            },
        )

    try:
        yield bench
        if args.verify_target:
            # Reuse the weights only. A distinct graph key omits draft taps.
            e.draft = None
            for (ids, limit, concise), expected in outputs.items():
                actual, _ = e.generate(list(ids), limit, reuse=False, concise=concise)
                if actual != expected:
                    raise ValueError(
                        f"Target-only output differs at {len(ids)} input tokens"
                    )
                print(
                    f"Target matched all {len(actual)} tokens at {len(ids)} input tokens",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        e.g.close()


def report(paths, *, require_same_output=False, require_same_tokens=False):
    """Validate paired requests before aggregating. Trial 0 is warm-up."""
    inputs = outputs = limits = None
    for path in paths:
        data = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        rows = [r for r in data if r["trial"] > 0]
        trials = sorted({r["trial"] for r in rows})
        names = list(dict.fromkeys(r["case"] for r in rows))
        req = {(r["trial"], r["case"]): r["input_hash"] for r in rows}
        if not rows or len(req) != len(rows) or len(req) != len(names) * len(trials):
            raise ValueError(f"Incomplete runs in {path}")
        if inputs is not None and req != inputs:
            raise ValueError("Mismatched prompts or repetitions")
        inputs = req
        # Older local results predate the explicit limit field.
        caps = {(r["trial"], r["case"]): r["limit"] for r in rows if "limit" in r}
        if caps and (len(caps) != len(req) or any(r["n"] > r["limit"] for r in rows)):
            raise ValueError("Incomplete or exceeded output limits")
        if limits and caps and limits != caps:
            raise ValueError("Mismatched output limits")
        limits = caps
        if require_same_output or require_same_tokens:
            fields = (
                "hashes, lengths, stops and steps"
                if require_same_output
                else "hashes, lengths and stops"
            )
            current = {
                (r["trial"], r["case"]): (
                    r["output_hash"],
                    r["n"],
                    r["stop"],
                    r.get("steps") if require_same_output else None,
                )
                for r in rows
            }
            if outputs is not None:
                for key, value in current.items():
                    if outputs[key] != value:
                        raise ValueError(f"Mismatch in output {fields} for {key}")
                print(f"Output {fields} match for {len(current)} requests")
            outputs = current
        for r in rows:
            if r["check"] is False:
                raise ValueError(f"Answer check failed on {r['case']}")
        print(rows[0]["engine"], len(trials), "trials")
        print("case       input  output  TTFT(s)    tok/s   total(s)")
        for name in names:
            group = [r for r in rows if r["case"] == name]
            n, ttft, tg, total = [
                median(r[k] for r in group) for k in ("n", "ttft", "tg", "total")
            ]
            print(
                f"{name:10} {group[0]['prompt']:5d} {n:6g}  {ttft:7.4f}  {tg:7.2f}   {total:7.4f}"
            )
        more = [
            ("coding768", tuple(c for c in short_suite() if c[-1] == 768)),
            ("retrieval", LONG_CASES),
            ("long code", GENERATION_CASES),
        ]
        for title, cases in [*WORKLOADS.items(), *more, ("Suite", ())]:
            subset = {case[0] for case in cases}
            if not subset.issubset(names):
                continue
            elapsed, rates = [], []
            for trial in trials:
                group = [
                    r
                    for r in rows
                    if r["trial"] == trial and (not subset or r["case"] in subset)
                ]
                elapsed.append(sum(r["total"] for r in group))
                rates.append(
                    sum(r["n"] - 1 for r in group)
                    / sum(r["total"] - r["ttft"] for r in group)
                )
            print(f"{title} median {median(rates):.2f} tok/s, {median(elapsed):.4f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine", choices=["basalt", "qalt"], nargs="?")
    ap.add_argument("--report", nargs=2, type=Path, metavar=("BASELINE", "CANDIDATE"))
    ap.add_argument(
        "--require-same-tokens",
        action="store_true",
        help="Check token hashes, lengths and termination while allowing the verification step count to change",
    )
    ap.add_argument(
        "--no-prompt-lookup",
        action="store_true",
        help="Use the QALT draft without prompt candidates",
    )
    ap.add_argument(
        "--require-same-output",
        action="store_true",
        help="Reject token or verification-step changes when comparing two builds of the same engine",
    )
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument(
        "--concise",
        action="store_true",
        help="Benchmark the short-answer system instruction and reduced reasoning budget",
    )
    ap.add_argument(
        "--no-answer-budget",
        action="store_true",
        help="Let reasoning consume the full output budget",
    )
    attention = ap.add_mutually_exclusive_group()
    ap.add_argument(
        "--no-number-grammar",
        action="store_true",
        help="Disable the final answer constraint for explicit number-only requests",
    )
    attention.add_argument(
        "--bf16-first",
        dest="v160_attention",
        action="store_false",
        help="Keep BF16 QKV activations through the first four target layers",
    )
    attention.add_argument(
        "--v160-attention",
        action="store_true",
        help="Use the uniform NVFP4 attention projection policy from v1.6.0",
    )
    attention.add_argument(
        "--bf16-attention",
        action="store_true",
        help="Restore the earlier target attention projections for up to 512 rows",
    )
    ap.add_argument(
        "--bf16-draft", action="store_true", help="Keep BF16 assistant activations"
    )
    ap.add_argument(
        "--full-draft-vocab",
        action="store_true",
        help="Score every token in the assistant even on short ASCII and Korean requests",
    )
    ap.add_argument(
        "--scalar-decode", action="store_true", help="Run the previous QALT decode path"
    )
    ap.add_argument(
        "--verify-target",
        action="store_true",
        help="After timing, compare all QALT output IDs against target-only greedy generation",
    )
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--limit", type=int, default=384)
    group = ap.add_mutually_exclusive_group()
    group.add_argument(
        "--extended10",
        action="store_true",
        help="Two fresh examples per category with 768 output tokens",
    )
    group.add_argument(
        "--fresh100",
        action="store_true",
        help="100 distinct requests with fixed caps and a separate warm-up",
    )
    group.add_argument(
        "--short-suite",
        action="store_true",
        help="Compare chat, writing and all three short coding pairs at their fixed caps",
    )
    group.add_argument(
        "--long-suite",
        action="store_true",
        help="Compare exact retrieval and fixed-length code generation in one resident run",
    )
    group.add_argument("--cases", nargs="+", choices=[t[0] for t in TASKS])
    group.add_argument(
        "--subset",
        nargs="+",
        choices=[case[0] for case in (*short_suite(), *LONG_SUITE)],
        help="Select names from either suite, keeping their original output limits",
    )
    group.add_argument(
        "--workloads",
        nargs="?",
        const="all",
        choices=["all", *WORKLOADS],
        help="Run chat, coding and writing by default, or select a category. Use codecheck for two independent coding prompts",
    )
    group.add_argument(
        "--long-generation",
        action="store_true",
        help="Generate Python code from about 4K and 16K input tokens. Require both outputs to reach --limit",
    )
    group.add_argument(
        "--long-inputs",
        action="store_true",
        help="Test digit retrieval and three shipping logs",
    )
    ap.add_argument(
        "--exe",
        type=Path,
        default=Path(
            "downloads/basalt010/dist/basalt-v0.10.0-windows-x64/bin/basalt.exe"
        ),
    )
    ap.add_argument("--pack", type=Path, default=Path("downloads/basalt010/bzz.basalt"))
    ap.set_defaults(v160_attention=None)
    args = ap.parse_args()
    if args.report:
        return report(
            args.report,
            require_same_output=args.require_same_output,
            require_same_tokens=args.require_same_tokens,
        )
    if args.require_same_output or args.require_same_tokens:
        ap.error("Output checks require --report")
    if (
        args.scalar_decode
        or args.verify_target
        or args.no_prompt_lookup
        or args.bf16_draft
        or args.full_draft_vocab
        or args.bf16_attention
        or args.v160_attention is not None
        or args.no_number_grammar
        or args.no_answer_budget
    ) and args.engine != "qalt":
        ap.error(
            "--no-answer-budget, --v160-attention, --bf16-first, --no-number-grammar, --bf16-attention, --bf16-draft, --full-draft-vocab, --scalar-decode, --no-prompt-lookup and --verify-target require qalt"
        )
    if args.concise and (
        args.engine != "qalt" or args.no_answer_budget or args.long_generation
    ):
        ap.error(
            "--concise requires QALT with answer budgeting and variable-length generation"
        )
    if not args.engine or min(args.limit, args.repeat) < 1:
        ap.error("Supply an engine, positive --limit and positive --repeat")
    tok = TextTokenizer(DEFAULT)
    suite = TASKS
    if args.long_suite:
        suite = LONG_SUITE
    elif args.long_inputs:
        suite = LONG_CASES
    elif args.long_generation:
        suite = GENERATION_CASES
    elif args.workloads == "all":
        # Keep the original six-prompt comparison stable across versions.
        suite = [
            case for key in ("chat", "coding", "writing") for case in WORKLOADS[key]
        ]
    elif args.workloads:
        suite = WORKLOADS[args.workloads]
    requests = (
        short_suite() if args.short_suite else ((*case, args.limit) for case in suite)
    )
    if args.subset:
        try:
            requests = suite_subset(args.subset)
        except ValueError as exc:
            ap.error(str(exc))
    fresh = args.fresh100 or args.extended10
    if fresh:
        from .fresh100 import extended
        from .fresh100 import requests as new_requests

        requests = list(extended() if args.extended10 else new_requests())
    if args.concise:
        requests = list(requests)
        texts = {k: t for k, t, _, _ in requests}
    cases = [
        (k, encode(tok, t, "low"), check, limit)
        for k, t, check, limit in requests
        if not args.cases or k in args.cases
    ]
    styles = {}
    if args.concise:
        from .nvfp4_chat import prepare_request

        for i, (k, ids, check, limit) in enumerate(cases):
            # Keep both hashes so the normal paired report still rejects
            # different system prompts. User content and caps are unchanged.
            text = texts[k]
            rendered, short = prepare_request(
                tok,
                [{"role": "user", "content": text}],
                "low",
                limit,
                concise=True,
                ctx=args.ctx,
            )
            styles[k] = (short, digest(ids))
            cases[i] = k, rendered, check, limit
    fixed = {k for k, _, _ in GENERATION_CASES}
    exact = (
        {k for k, _, _ in LONG_CASES}
        if args.long_inputs or args.long_suite or args.subset
        else set()
    )
    with (basalt if args.engine == "basalt" else qalt)(args) as bench:
        if fresh:
            for _, text, _ in (*CASES, LONG_CASES[0]):
                bench(encode(tok, text, "low"), 96)
            exact = {k for k, _, check, _ in cases if check is not None}
        for i in range(1 if fresh else 0, args.repeat + 1):
            for k, ids, check, limit in cases:
                if args.concise:
                    short, original = styles[k]
                    out, ttft, total, extra = bench(ids, limit, concise=short)
                    extra.update(concise=short, standard_input_hash=original)
                else:
                    out, ttft, total, extra = bench(ids, limit)
                if fresh and args.engine == "qalt":
                    # Allow offline replay of this synthetic suite after timing.
                    extra["token_ids"] = out
                result = answer(tok, out)
                if k in fixed and len(out) != limit:
                    raise ValueError(
                        f"{k} stopped before the fixed output length of {limit}"
                    )
                if len(out) != limit and out[-1] not in STOP:
                    raise RuntimeError((k, len(out), out[-1]))
                print(
                    json.dumps(
                        dict(
                            engine=args.engine,
                            case=k,
                            trial=i,
                            prompt=len(ids),
                            limit=limit,
                            input_hash=digest(ids),
                            n=len(out),
                            output_hash=digest(out),
                            ttft=ttft,
                            total=total,
                            tg=(len(out) - 1) / (total - ttft),
                            stop=out[-1] in STOP,
                            check=(
                                result.strip() == check
                                if k in exact
                                else check in result
                                if check
                                else None
                            ),
                            sample=result[:100],
                            visible_chars=len(result),
                            **extra,
                        ),
                        ensure_ascii=False,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
