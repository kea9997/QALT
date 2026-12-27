"""Exact checks for paged KV with a separate, unpaged serial reference.

Use --mode flat or --mode paged in separate processes with the same arguments.
Then run python -m glimmer.bench_kv_quality report flat.jsonl paged.jsonl.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from .compare_basalt import digest, ledger
from .fresh100 import requests
from .guards import PhraseLoopGuard, RepeatTokenGuard, max_repeat_token_limit
from .nvfp4 import ASSISTANT, DEFAULT, STOP, Engine, answer, encode
from .nvfp4_chat import TextTokenizer, prepare_request

# Two just over each of 8192 and 16384 tokens. Re-admit two in a
# different order to exercise physical page and slot reuse after a batch.
LEDGERS = (1015, 505, 1020, 515)
REPLAY = (515, 1020)


def fresh_cases():
    cases = [case for case in requests() if case[2] is not None]
    if len(cases) != 19:
        raise ValueError("The fresh100 exact subset has changed")
    return cases


def inputs(tok, ctx):
    fresh = []
    for name, text, expected, limit in fresh_cases():
        ids, short = prepare_request(
            tok,
            [{"role": "user", "content": text}],
            "low",
            limit,
            concise=True,
            ctx=ctx,
        )
        fresh.append((name, ids, expected, limit, short))
    lookups = {}
    for rows in LEDGERS:
        name, text, expected = ledger(rows)
        ids = encode(tok, text, "low")
        if len(ids) <= (16384 if rows >= 1000 else 8192):
            raise ValueError(f"{name} does not cross the intended token boundary")
        lookups[rows] = (name, ids, expected, 96, False)
    if any(
        len(ids) + cap + 15 > ctx for _, ids, _, cap, _ in [*fresh, *lookups.values()]
    ):
        raise ValueError("The requested context is too small for the full suite")
    return fresh, lookups


def check_output(tok, tokens, expected, cap):
    if not tokens or len(tokens) > cap:
        raise ValueError("Invalid completion length")
    text = answer(tok, tokens).strip()
    guards = RepeatTokenGuard(max_repeat_token_limit()), PhraseLoopGuard()
    loop = any(g.observe(token) for token in tokens for g in guards)
    return {
        "n": len(tokens),
        "output_hash": digest(tokens),
        "exact": text == expected,
        "visible": bool(text),
        "stop": tokens[-1] in STOP,
        "loop": loop,
    }


def run(a):
    from .pair_decode import PairDecoder

    tok = TextTokenizer(a.model)
    tok.template.globals["strftime_now"] = a.date.strftime
    fresh, lookups = inputs(tok, a.ctx)
    paged = a.mode == "paged"
    engine = Engine(a.model, a.ctx, None, True, a.assistant, paged_kv=paged)
    try:
        if (getattr(engine, "paged_kv", None) is not None) != paged:
            raise RuntimeError("Requested cache backend was not active")
        with a.output.open("w", encoding="utf8") as output:

            def record(group, case, tokens, peak=1):
                name, ids, expected, limit, short = case
                row = dict(
                    mode=a.mode,
                    model=a.model.name,
                    assistant=a.assistant.name,
                    date=a.date.isoformat(),
                    ctx=a.ctx,
                    group=group,
                    case=name,
                    prompt=len(ids),
                    input_hash=digest(ids),
                    cap=limit,
                    concise=short,
                    peak_slots=peak,
                    **check_output(tok, tokens, expected, limit),
                )
                print(json.dumps(row), file=output, flush=True)

            def serial(case):
                _, ids, _, limit, short = case
                return engine.generate(ids, limit, concise=short, reuse=False)[0]

            for case in fresh:
                record("fresh", case, serial(case))
            decoder = PairDecoder(engine, max_slots=4) if paged else None
            for group, keys in (("retrieval", LEDGERS), ("replay", REPLAY)):
                cases = [lookups[key] for key in keys]
                if decoder is None:
                    for case in cases:
                        record(group, case, serial(case))
                else:
                    outputs, _, _ = decoder.batch(
                        [x[1] for x in cases], [x[3] for x in cases]
                    )
                    for case, tokens in zip(cases, outputs, strict=True):
                        record(group, case, tokens, decoder.peak_slots)
                    if group == "retrieval" and a.stress_remap:
                        # No active request. Check that a still-captured graph
                        # works after backing a full primary and remapping peers.
                        peers = decoder.slots[1:]
                        for peer in peers:
                            peer.paged_kv.ensure(0, shrink=True)
                            peer.rings.trim()
                        primary = engine.paged_kv
                        primary.ensure(a.ctx)
                        full = primary.mapped_bytes
                        primary.ensure(0, shrink=True)
                        if full != primary.bytes_for(a.ctx) or primary.mapped_bytes:
                            raise RuntimeError("Full KV mapping did not round trip")
                        again, _, _ = decoder.batch(
                            [x[1] for x in cases], [x[3] for x in cases]
                        )
                        if outputs != again:
                            raise RuntimeError("Output changed after remapping KV")
                        print(
                            json.dumps(
                                {
                                    "full_bytes": full,
                                    "remap_matches": len(again),
                                    "peak_slots": decoder.peak_slots,
                                }
                            ),
                            flush=True,
                        )
    finally:
        engine.g.close()


def compare(flat, paged):
    expected = {("fresh", case[0]) for case in fresh_cases()}
    for group, keys in (("retrieval", LEDGERS), ("replay", REPLAY)):
        expected.update((group, f"ledger{key}") for key in keys)

    def index(rows, mode):
        table = {}
        for row in rows:
            key = row["group"], row["case"]
            if row["mode"] != mode or key in table:
                raise ValueError("Duplicate case or wrong backend")
            if not 0 < row["n"] <= row["cap"]:
                raise ValueError("Invalid completion length")
            table[key] = row
        if table.keys() != expected:
            raise ValueError("Missing or unexpected quality cases")
        return table

    left, right = index(flat, "flat"), index(paged, "paged")
    settings = (
        "model",
        "assistant",
        "date",
        "ctx",
        "input_hash",
        "prompt",
        "cap",
        "concise",
    )
    for key in expected:
        if any(left[key][field] != right[key][field] for field in settings):
            raise ValueError(f"Mismatched controls for {key}")
    for group in ("fresh", "retrieval", "replay"):
        keys = sorted(k for k in expected if k[0] == group)
        result = {"group": group, "count": len(keys)}
        for mode, table in (("flat", left), ("paged", right)):
            result[mode] = {
                field: sum(table[key][field] for key in keys)
                for field in ("exact", "visible", "stop", "loop")
            }
            result[mode]["peak_slots"] = max(table[k]["peak_slots"] for k in keys)
        result["mismatches"] = [
            k[1]
            for k in keys
            if any(
                left[k][field] != right[k][field]
                for field in ("output_hash", "n", "exact", "stop", "loop", "visible")
            )
        ]
        result["failed"] = [
            k[1]
            for k in keys
            if any(
                not row["exact"] or not row["stop"] or row["loop"] or not row["visible"]
                for row in (left[k], right[k])
            )
        ]
        if group == "replay":
            result["replay_changes"] = [
                k[1]
                for k in keys
                if any(
                    table[k]["output_hash"] != table["retrieval", k[1]]["output_hash"]
                    for table in (left, right)
                )
            ]
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["report"]:
        parser.add_argument("files", nargs=2, type=Path)
        args = parser.parse_args(sys.argv[2:])
        rows = [
            [
                json.loads(line)
                for line in path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            for path in args.files
        ]
        failed = False
        for result in compare(*rows):
            print(json.dumps(result))
            failed |= bool(
                result["mismatches"] or result["failed"] or result.get("replay_changes")
            )
        if failed:
            raise SystemExit(1)
        return
    parser.add_argument("--mode", choices=("flat", "paged"), required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--assistant", type=Path, default=ASSISTANT)
    parser.add_argument("--date", type=date.fromisoformat, default=date.today())
    parser.add_argument(
        "--stress-remap",
        action="store_true",
        help="Check full primary allocation and cold page replay in paged mode",
    )
    parser.add_argument("--ctx", type=int, default=262144)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
