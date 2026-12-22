"""Run with python -m tests.bench_glimmer_host on an otherwise idle GPU."""

import argparse
import json
from statistics import mean
from time import perf_counter

from glimmer.host_prefix import MIN_TOKENS, EditCheckpoints, HostPrefix
from glimmer.nvfp4 import ASSISTANT, DEFAULT, DecodeOptions, Engine
from glimmer.nvfp4_chat import TextTokenizer, prepare_chat


def workload(tok, size, middle):
    def prompt(body):
        return tok.apply_chat_template(
            [{"role": "user", "content": body}], reasoning_effort="low", tokenize=True
        )

    rows = "The station has a spare filter and two brass valves.\n"
    full = prompt(
        "Read this inventory.\n"
        + rows * (1 + (size + 96) // len(tok.encode(rows)))
        + "The last item is KITE-718. Return the last item and explain briefly why records need IDs."
    )
    question = " Which number is larger, 12 or 15? Reply only with a number."
    short = prompt(
        "Count:"
        + " item" * max(0, middle - len(prompt("Count:" + question)))
        + question
    )
    # The first pass commits the shared input prefix with one uncommitted prediction.
    return full[:size], short, full


def benchmark(engine, inputs, limit, compare_decode=False):
    reference = None
    results = []
    for mode in "ABBA":
        engine.clear_prefix()
        use_host = compare_decode or mode == "B"
        engine.host_prefix = HostPrefix() if use_host else None
        if compare_decode:
            engine.edit_cache = EditCheckpoints()
            engine.decode_options = (
                DecodeOptions() if mode == "A" else Engine.decode_options
            )
        outputs, stats = [], []
        start = perf_counter()
        for prompt, budget in zip(inputs, (1, 16, limit), strict=True):
            prepare_chat(engine, prompt)
            out, row = engine.generate(prompt, budget, reuse=True)
            outputs.append(out)
            stats.append(row)
        elapsed = perf_counter() - start
        if reference is None:
            reference = outputs
        mid, last = stats[1:]
        row = {
            "mode": mode,
            "total_s": round(elapsed, 4),
            "save_ms": mid["host_ms"],
            "restore_ms": last["host_ms"],
            "mib": round(last["host_bytes"] / 2**20, 2),
            "cached": last["cached"],
            "ttft_s": last["ttft"],
            "tg": last["tg"],
            "steps": last["steps"],
            "accepted": last["accepted"],
            "output": len(outputs[-1]),
            "exact": outputs == reference,
        }
        print(json.dumps(row), flush=True)
        if use_host and (
            last["host_action"] != "restore" or last["cached"] != len(inputs[0])
        ):
            raise RuntimeError("No full prefix restore")
        if not use_host and last["cached"] >= MIN_TOKENS:
            raise RuntimeError("Baseline unexpectedly retained the long prefix")
        if not row["exact"]:
            raise RuntimeError("Greedy token IDs changed")
        results.append(row)
    for mode in "AB":
        subset = [r for r in results if r["mode"] == mode]
        print(
            mode,
            {
                key: round(mean(r[key] for r in subset), 4)
                for key in ("total_s", "ttft_s", "tg", "save_ms", "restore_ms")
            },
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prefix", type=int, default=18432)
    p.add_argument("--middle", type=int, default=4096)
    p.add_argument("--limit", type=int, default=128)
    p.add_argument(
        "--compare-decode",
        action="store_true",
        help="Keep RAM restore enabled and compare the legacy and current decoder",
    )
    args = p.parse_args()
    tok = TextTokenizer(DEFAULT)
    inputs = workload(tok, args.prefix, args.middle)
    if args.prefix < MIN_TOKENS or max(map(len, inputs)) + max(args.limit, 16) > 262144:
        p.error("Choose a long prefix and a suffix within the context.")
    engine = Engine(DEFAULT, 262144, None, True, ASSISTANT)
    try:
        print("sizes", list(map(len, inputs)), "chunk", engine.chunk, flush=True)
        engine.generate(inputs[1], 16, reuse=True)
        benchmark(engine, inputs, args.limit, args.compare_decode)
    finally:
        engine.clear_prefix()
        engine.g.close()


if __name__ == "__main__":
    main()
