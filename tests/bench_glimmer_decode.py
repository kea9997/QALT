"""Interleave warmed GPU configurations, checking all output IDs per prompt."""

import argparse
import json
import statistics
from datetime import date

from glimmer.host_prefix import EditCheckpoints, HostPrefix
from glimmer.nvfp4 import ASSISTANT, DEFAULT, STOP, DecodeOptions, Engine, answer
from glimmer.nvfp4_chat import TextTokenizer, prepare_request


def options(flags):
    if flags == "default":
        return Engine.decode_options
    if set(flags) - set("awfsnc"):
        raise ValueError(flags)
    return DecodeOptions(
        "w" in flags,
        "f" in flags,
        "s" in flags,
        "n" in flags,
        0 if "c" in flags else 100,
    )


def prompts(tok):
    from tests.bench_glimmer_host import workload

    yield "return", workload(tok, 18432, 4096)[2]
    cases = {
        "chat": "기차 여행을 처음 하는 가족에게 서울에서 강릉까지 2박 3일 여행 계획을 자세히 작성해 줘.",
        "code": "Write a Python implementation of a TTL cache with tests, eviction and thread safety. Explain design tradeoffs.",
        "json": "Return a JSON array of 100 objects with fields id, name, city and price. Use a realistic Korean shop inventory.",
        "long": "Below are service observations.\n"
        + "Latency was nominal except during the night maintenance interval.\n" * 900
        + "Explain how to plan a reliability study. Give concrete examples.",
        "32k": "A sequence of observation reports.\n"
        + "Water levels were within normal operating range.\n" * 4200
        + "Describe a detailed inspection procedure.",
    }
    for name, text in cases.items():
        yield (
            name,
            tok.apply_chat_template(
                [{"role": "user", "content": text}],
                reasoning_effort="xhigh",
                tokenize=True,
            ),
        )


def bench(e, ns):
    times = {}
    for name, ids in prompts(TextTokenizer(DEFAULT)):
        if name not in ns.cases.split(","):
            continue
        print(name, len(ids), flush=True)
        e.clear_prefix()
        e.generate(ids, 1, reuse=True)
        ref = None
        choices = ns.modes.split(",")
        for flags in choices:
            e.decode_options = options(flags)
            e.generate(ids, ns.warm, reuse=True)
        for loop in range(ns.repeat):
            for mode in choices if loop % 2 == 0 else choices[::-1]:
                e.decode_options = options(mode)
                out, r = e.generate(ids, ns.limit, reuse=True)
                if ref is None:
                    ref = out
                same = out == ref
                print(
                    json.dumps(
                        [
                            name,
                            mode,
                            loop,
                            r["generated"],
                            r["tg"],
                            r["steps"],
                            r["verify_widths"],
                            same,
                        ]
                    ),
                    flush=True,
                )
                if not same:
                    idx = next(
                        (i for i, (x, y) in enumerate(zip(ref, out)) if x != y),
                        min(len(ref), len(out)),
                    )
                    raise RuntimeError(f"token mismatch: {mode} {name} at {idx}")
                times.setdefault((name, mode), []).append((len(out) - 1, r["decode_s"]))
    for (name, mode), pairs in times.items():
        print(
            name,
            mode,
            "median",
            round(statistics.median(n / t for n, t in pairs), 2),
            "aggregate",
            round(sum(n for n, t in pairs) / sum(t for n, t in pairs), 2),
        )


def compare_fresh(e, ns):
    from glimmer.fresh100 import requests

    tok = TextTokenizer(DEFAULT)
    if ns.template_date:
        print("Benchmark template date", ns.template_date, flush=True)
        tok.template.globals["strftime_now"] = ns.template_date.strftime
    modes = ["previous", "updated"] if ns.compare_formats else ns.modes.split(",")
    metrics = {key: [] for key in modes}

    def config(key):
        return Engine.decode_options if ns.compare_formats else options(key)

    print(
        "n mode decode_tok_s total_s identical stopped exact steps generated model_tok_s",
        flush=True,
    )
    for key in modes:
        e.decode_options = config(key)
        ids = dict(prompts(tok))["chat"]
        e.generate(ids, 64)
    for index, (label, text, check, limit) in enumerate(requests()):
        pairs = {}
        inputs = {}
        for key in modes if index % 2 == 0 else modes[::-1]:
            ids, short = prepare_request(
                tok,
                [{"role": "user", "content": text}],
                "low",
                limit,
                concise=True,
                ctx=e.ctx,
                compact_formats=key != "previous",
            )
            inputs[key] = ids
            e.decode_options = config(key)
            out, stats = e.generate(ids, limit, concise=short, reuse=False)
            visible = answer(tok, out).strip()
            pairs[key] = (out, stats, visible)
        ref = pairs[modes[0]][0]
        for key, (out, stats, visible) in pairs.items():
            same_input = inputs[key] == inputs[modes[0]]
            if (check is not None and not same_input) or len(out) > limit:
                raise RuntimeError(f"Changed checked prompt or exceeded cap: {label}")
            if not visible or out[-1] not in STOP:
                print(
                    "unfinished", label, key, len(out), limit, len(visible), flush=True
                )
            if out != ref and same_input:
                raise RuntimeError(f"Greedy output differs on identical input: {label}")
            if not same_input:
                print("style", label, key, len(out), limit, flush=True)
            metrics[key].append(
                (
                    len(out) - 1,
                    stats["decode_s"],
                    stats["prefill_s"],
                    out == ref,
                    out[-1] in STOP and bool(visible),
                    check is not None and visible == check,
                    stats["steps"],
                    6 * bool(stats["answer_transition"]),
                )
            )
        if index % 10 == 9:
            for key, rows in metrics.items():
                n, d, p, same, ok, exact, steps, markers = map(sum, zip(*rows))
                print(
                    len(rows),
                    key,
                    round(n / d, 2),
                    round(d + p, 2),
                    same,
                    ok,
                    exact,
                    steps,
                    n + len(rows),
                    round((n - markers) / d, 2),
                    flush=True,
                )
    if ns.compare_formats and not all(row[4] for row in metrics["updated"]):
        raise RuntimeError(
            "Expected a visible answer and natural stop for every updated request"
        )
    if any(sum(row[5] for row in rows) != 19 for rows in metrics.values()):
        raise RuntimeError("One or more of the 19 exact answers failed")


def edited(e, limit):
    tok = TextTokenizer(DEFAULT)

    # Keep the edit beyond the first checkpoint and outside the live ring.
    def sample(tag):
        text = "Write a report on these measurements.\n"
        text += "Water levels were within normal operating range.\n" * 2550
        text += f"Exception: inspection record {tag}.\n"
        text += "The valve readings were normal.\n" * 2270
        text += "Mention the inspection record first, then discuss the risks."
        return tok.apply_chat_template(
            [{"role": "user", "content": text}], reasoning_effort="low", tokenize=True
        )

    before, after = sample("YELLOW-47"), sample("GREEN-82")
    e.clear_prefix()
    e.decode_options = Engine.decode_options
    e.host_prefix = HostPrefix()
    e.edit_cache = EditCheckpoints()
    e.generate(before, 16, reuse=True)
    print("edit", len(after), "checkpoints", list(e.edit_cache.windows), flush=True)
    reused, b = e.generate(after, limit, reuse=True)
    e.clear_prefix()
    cold, a = e.generate(after, limit, reuse=False)
    print(
        "edit",
        b["host_action"],
        b["cached"],
        "restore_ms",
        b["host_ms"],
        "cold_s",
        a["ttft"],
        "warm_s",
        b["ttft"],
        "exact",
        reused == cold,
        "widths",
        b["verify_widths"],
        flush=True,
    )
    if reused != cold or b["host_action"] != "edit" or not b["cached"]:
        raise RuntimeError("Invalid edit checkpoint")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modes", default="a,default")
    p.add_argument("--cases", default="chat,code,json,long")
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--warm", type=int, default=32)
    p.add_argument(
        "--edit",
        action="store_true",
        help="Also compare an edited prompt with a cold prefill",
    )
    p.add_argument(
        "--fresh",
        action="store_true",
        help="Alternate two configurations on the concise 100-prompt suite",
    )
    p.add_argument(
        "--template-date",
        type=date.fromisoformat,
        help="Fix the date for replay of --fresh synthetic inputs only",
    )
    p.add_argument(
        "--compare-formats",
        action="store_true",
        help="Compare old and updated low-effort instructions with identical decoder settings",
    )
    ns = p.parse_args()
    if ns.compare_formats:
        ns.fresh = True
    e = Engine(DEFAULT, 262144, None, True, ASSISTANT)
    try:
        if ns.fresh:
            compare_fresh(e, ns)
        else:
            bench(e, ns)
        if ns.edit:
            edited(e, ns.limit)
    finally:
        e.g.close()


if __name__ == "__main__":
    main()
