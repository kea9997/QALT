"""Compare target-only and DFlash-2 on identical prompts, including every token."""

import argparse
import json
import time

from .__main__ import answer, encode
from .nvfp4 import ASSISTANT, DEFAULT, STOP, Engine

CASES = (
    ("math", "Calculate 39+52. Reply only with the number.", "91"),
    ("korean", "대한민국의 수도 이름만 한국어로 답해 주세요.", "서울"),
    (
        "python",
        "Write a Python function named square that returns x squared. Code only.",
        "def square",
    ),
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--limit", type=int, default=256)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument(
        "--versus-linear",
        action="store_true",
        help="Compare tree verification against linear DFlash",
    )

    ap.add_argument(
        "--long", type=int, default=0, help="extra filler tokens in a retrieval probe"
    )
    ap.add_argument(
        "--follow-up",
        action="store_true",
        help="Check prefix reuse after the last long retrieval",
    )
    args = ap.parse_args()
    if args.follow_up and not args.long:
        ap.error("--follow-up requires --long")
    if args.repeat < 1 or args.long < 0:
        ap.error("Require positive --repeat and nonnegative --long")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        DEFAULT, local_files_only=True, trust_remote_code=False
    )
    cases = list(CASES)
    if args.long:
        cases.append(
            (
                "retrieval",
                "Remember the number 871245."
                + " apple" * args.long
                + " What number did I tell you to remember? Reply with digits only.",
                "871245",
            )
        )
    prompts = [
        (name, encode(tok, text, "low"), expected) for name, text, expected in cases
    ]
    load = time.perf_counter()
    engine = Engine(DEFAULT, args.ctx, args.chunk, True, ASSISTANT)
    print(
        json.dumps(
            {
                "load_seconds": round(time.perf_counter() - load, 2),
                "ctx": args.ctx,
                "allocated_gib": round(engine.g.allocated / 2**30, 3),
            }
        ),
        flush=True,
    )
    draft = engine.draft
    success = True
    try:
        for name, ids, expected in prompts:
            baseline = None
            for mode in (("linear" if args.versus_linear else "target"), "dflash"):
                engine.tree = mode == "dflash"
                engine.draft = draft if mode != "target" else None
                # Captured target graphs may or may not write draft features.
                for iteration in range(args.repeat):
                    save = (
                        args.follow_up
                        and name == "retrieval"
                        and mode == "dflash"
                        and iteration == args.repeat - 1
                    )
                    tokens, stats = engine.generate(ids, args.limit, reuse=save)
                    if baseline is None:
                        baseline = tokens
                    text = answer(tok, tokens)
                    passed = (
                        expected in text and tokens[-1] in STOP and tokens == baseline
                    )
                    success &= passed
                    print(
                        json.dumps(
                            {
                                "case": name,
                                "mode": mode,
                                "iteration": iteration + 1,
                                "same_ids": tokens == baseline,
                                "pass": passed,
                                "answer": text,
                                **stats,
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
        if args.follow_up:
            messages = [
                {"role": "user", "content": cases[-1][1]},
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": "Repeat those same digits, no explanation.",
                },
            ]
            prompt = tok.apply_chat_template(
                messages,
                reasoning_effort="low",
                tokenize=False,
                add_generation_prompt=True,
            )
            follow = tok.encode(prompt, add_special_tokens=False)
            reply, stats = engine.generate(follow, args.limit, reuse=True)
            visible = answer(tok, reply)
            passed = (
                visible == expected
                and stats["cached"] >= len(ids) - 4
                and reply[-1] in STOP
            )
            success &= passed
            print(
                json.dumps(
                    {"case": "follow-up", "pass": passed, "answer": visible, **stats}
                ),
                flush=True,
            )
    finally:
        engine.g.close()
    if not success:
        raise SystemExit("One or more probe checks failed")


if __name__ == "__main__":
    main()
