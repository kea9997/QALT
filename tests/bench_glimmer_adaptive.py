"""Interleaved single-stream GPU benchmark. Run from an idle GPU with -m tests.bench_glimmer_adaptive."""

import argparse
import json
from statistics import median

from glimmer.nvfp4 import ASSISTANT, DEFAULT, STOP, Engine, Sampler
from glimmer.nvfp4_chat import TextTokenizer

CASES = {
    "ko_think": "세 통에 물이 8, 0, 0리터 있고 용량은 8, 5, 3리터다. 물을 버리지 않고 4리터씩 나누는 최단 경로를 한국어로 논증해 줘.",
    "ko_prose": "폐선 직전의 밤 기차에서 만난 두 사람을 주인공으로 감각적인 한국어 단편 소설을 1200자 정도 써 줘.",
    "en_think": "Prove why the shortest paths in an unweighted graph are found in BFS discovery order. Include examples.",
    "code": "Implement a Python LRU cache with a capacity limit, TTL expiration, and unit tests.",
    "tool": "Call lookup once with city names Seoul, Busan, Tokyo, Taipei, Manila, Paris, Rome, London, Madrid, Vienna, Berlin and dates 2027-01-01 through 2027-01-07 in ISO format.",
    "json": "Return only a JSON list of 40 small Korean cities and their region, rank and estimated population.",
}
TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Fetch forecasts for cities and dates.",
        "parameters": {
            "type": "object",
            "properties": {
                k: {"type": "array", "items": {"type": "string"}}
                for k in ("cities", "dates")
            },
            "required": ["cities", "dates"],
        },
    },
}


def inputs(tok, name):
    text = CASES[name]
    tools = [TOOL] if name == "tool" else None
    ids = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tools=tools,
        reasoning_effort="xhigh",
        tokenize=True,
    )
    if name == "ko_prose":
        ids += tok.encode(" to=user<|message|>")
    if name == "tool":
        ids += tok.encode(" to=lookup<|message|>")
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=192)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0)
    ap.add_argument("--seed", type=int, default=1512)
    ap.add_argument("--modes", default="on,off,auto")
    ap.add_argument("--cases", default=",".join(CASES))
    a = ap.parse_args()
    tok = TextTokenizer(DEFAULT)
    cases = {n: inputs(tok, n) for n in a.cases.split(",")}
    modes = a.modes.split(",")
    e = Engine(DEFAULT, 262144, None, True, ASSISTANT)
    draft = e.draft

    def run(ids, mode, limit):
        e.clear_prefix()
        e.draft = None if mode == "off" else draft
        try:
            sampler = (
                Sampler(temperature=a.temperature, seed=a.seed, top_k=256, top_p=1.0)
                if a.temperature
                else None
            )
            return e.generate(ids, limit, tools=True, draft_mode=mode, sampling=sampler)
        finally:
            e.draft = draft

    results = {m: [] for m in modes}
    refs = {}
    try:
        for mode in modes:
            run(next(iter(cases.values())), mode, 32)
        for i in range(a.repeat):
            for name, ids in cases.items():
                for mode in modes[:: (-1 if i % 2 else 1)]:
                    out, s = run(ids, mode, a.limit)
                    ref = refs.setdefault(name, out)
                    diff = next(
                        (
                            k
                            for k, (x, y) in enumerate(zip(ref, out, strict=False))
                            if x != y
                        ),
                        None,
                    )
                    if diff is None and len(ref) != len(out):
                        diff = min(len(ref), len(out))
                    row = {
                        "case": name,
                        "mode": mode,
                        "rep": i,
                        "n": len(out),
                        "tg": s["tg"],
                        "sec": round(s["decode_s"], 5),
                        "hit": round(100 * s["accepted"] / max(1, s["proposed"]), 2),
                        "step": round((len(out) - 1) / max(1, s["steps"]), 2),
                        "diff": diff,
                        "stop": out[-1] in STOP,
                        "paused": s.get("draft_paused_steps", 0),
                        "switches": s.get("draft_pauses", 0),
                    }
                    results[mode].append(row)
                    print(json.dumps(row), flush=True)
        for mode, rows in results.items():
            speed = sum(r["n"] - 1 for r in rows) / sum(r["sec"] for r in rows)
            print(
                json.dumps(
                    {
                        "mode": mode,
                        "overall": round(speed, 2),
                        "median": median(r["tg"] for r in rows),
                        "diffs": sum(r["diff"] is not None for r in rows),
                    }
                ),
                flush=True,
            )
    finally:
        e.g.close()


if __name__ == "__main__":
    main()
