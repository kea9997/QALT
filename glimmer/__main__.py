"""Single-request QALT text CLI for Glimmer. No network listeners."""

import argparse
import os
import sys
from pathlib import Path

from .reasoning import DEFAULT_EFFORT, EFFORTS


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
    for frame in decoded.split("<|eom|>"):
        frame = frame.removeprefix("<|start|>assistant").removeprefix(" ")
        marker = "to=user<|message|>"
        if frame.startswith(marker):
            value = frame[len(marker) :]
            return value.split("<|eot|>", 1)[0].split("<|endoftext|>", 1)[0].strip()
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check", action="store_true", help="Run numerical checks before loading"
    )
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--assistant", help="DFlash-2 directory, 'ko', 'stock', or 'none'")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--single-gpu", action="store_true", help="Use only --lead-gpu")
    ap.add_argument(
        "--lead-gpu",
        type=int,
        choices=(0, 1),
        default=1,
        help="CUDA ordinal for the first stage and DFlash",
    )
    ap.add_argument(
        "--split",
        type=int,
        default=36,
        help="Number of layers on the lead GPU during generation",
    )
    ap.add_argument(
        "--prefill-split",
        type=int,
        help="Lead GPU layers in pipelined prefill (up to 32 by default with parallel DFlash)",
    )
    ap.add_argument(
        "--helper-layers",
        type=int,
        default=0,
        help="Last N first-stage layers with FFN assistance from the second GPU",
    )
    ap.add_argument(
        "--gate-groups",
        type=int,
        default=2,
        help="Extra second-stage gate groups on the lead GPU (0 to 16)",
    )
    ap.add_argument(
        "--tp52",
        choices=("full", "overlap", "ffn"),
        help="Experimental tensor sharding on all 52 DFlash verification layers",
    )
    ap.add_argument(
        "--tp-groups",
        type=int,
        default=8,
        help="Lead stage FFN groups on the peer (1-20)",
    )
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=2048)
    ap.add_argument("--effort", default=DEFAULT_EFFORT, choices=EFFORTS)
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
    if args.single_gpu:
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if args.assistant is not None or os.getenv("QALT_ASSISTANT", "").strip():
        from .local_api import int4_assistant

        try:
            args.assistant = int4_assistant(args.assistant)
        except ValueError as exc:
            ap.error(str(exc))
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
        devices=(args.lead_gpu,)
        if args.single_gpu
        else (args.lead_gpu, 1 - args.lead_gpu),
        split=args.split,
        prefill_split=args.prefill_split,
        helper_layers=args.helper_layers,
        gate_groups=args.gate_groups,
        tp52=args.tp52,
        tp_groups=args.tp_groups,
        chunk=args.chunk,
        assistant=args.assistant,
        pipeline=not (args.serial or args.single_gpu),
        parallel=not (args.stage_only or args.single_gpu),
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
