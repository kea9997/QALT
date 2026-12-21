"""Single-request QALT text CLI for Glimmer. No network listeners."""

import argparse
import sys
from pathlib import Path


def encode(tokenizer, text, effort):
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        reasoning_effort=effort,
        add_generation_prompt=True,
        tokenize=False,
    )
    return tokenizer.encode(chat, add_special_tokens=False)


def answer(tokenizer, tokens):
    decoded = tokenizer.decode(tokens, skip_special_tokens=False)
    marker = " to=user<|message|>"
    if marker not in decoded:
        return ""
    value = decoded.split(marker, 1)[1]
    return value.split("<|eot|>", 1)[0].split("<|endoftext|>", 1)[0].strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check", action="store_true", help="Run numerical checks before loading"
    )
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--assistant", type=Path, help="matching DFlash-2 directory")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--split", type=int, default=24)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=2048)
    ap.add_argument(
        "--effort", default="low", choices=["low", "medium", "high", "xhigh"]
    )
    ap.add_argument(
        "--stage-only",
        action="store_true",
        help="Disable parallel verification and vocabulary sharding",
    )
    ap.add_argument("--serial", action="store_true", help="Disable overlapped prefill")
    ap.add_argument("--prompt", help="User message (defaults to stdin)")
    args = ap.parse_args()
    text = args.prompt if args.prompt is not None else sys.stdin.read()
    if not text.strip():
        ap.error("Missing prompt")
    from transformers import AutoTokenizer

    from .engine import Glimmer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids = encode(tokenizer, text, args.effort)
    if args.limit < 1 or len(ids) + args.limit > args.ctx:
        ap.error(f"Check prompt length ({len(ids)}), generation limit and context")
    if args.check:
        from .check import test

        test()
    model = Glimmer(
        args.model,
        ctx=args.ctx,
        split=args.split,
        chunk=args.chunk,
        assistant=args.assistant,
        pipeline=not args.serial,
        parallel=not args.stage_only,
    )
    tokens, d = model.generate(ids, args.limit)
    visible = answer(tokenizer, tokens)
    print(
        f"{d['prompt']} in · {len(tokens)} out · prefill {d['pp']:.1f} tok/s · decode {d['tg']:.1f} tok/s · {d['total']:.2f}s",
        file=sys.stderr,
    )
    if not visible:
        sys.exit("No user-facing answer. Check the token budget.")
    print(visible)
    if tokens[-1] not in {200001, 200008}:
        print("Output limit reached.", file=sys.stderr)


if __name__ == "__main__":
    main()
