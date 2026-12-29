"""Single-GPU SM86 regression harness. Run on an idle device only."""

import argparse
import json
from datetime import date
from pathlib import Path
from time import perf_counter

from glimmer import __version__
from glimmer.quality500 import extract, fingerprint, prepare
from glimmer.quality_score import grade


def main():
    import torch

    from glimmer.sm86_engine import Sm86Engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("assistant", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1512)
    parser.add_argument("--date", type=date.fromisoformat, default=date.today())
    parser.add_argument(
        "--mode", choices=("quick", "standard", "full"), default="quick"
    )
    parser.add_argument("--count", type=int)
    parser.add_argument("--rounds", type=int, default=1)
    a = parser.parse_args()
    tok, work = prepare(a)
    torch.cuda.set_device(a.device)
    e = Sm86Engine(
        a.model,
        ctx=262144,
        assistant=a.assistant,
        device=a.device,
        number_grammar=False,
        answer_budget=False,
    )
    stage = e.inner.stages[0]

    def request(prompt, limit, *, reuse=False):
        start = perf_counter()
        output, stats = e.generate(prompt, limit, reuse=reuse)
        elapsed = perf_counter() - start
        row = {
            "hash": fingerprint(output),
            "prompt": len(prompt),
            "generated": len(output),
            "cached": stats["cached"],
            "shared": stats.get("shared_prefix", 0),
            "seconds": elapsed,
            "first": stats["prefill_s"],
            "decode_s": stats["decode_s"],
            "allocated": stats["allocated_gib"],
            "cap": stats.get("global_kv_tokens", e.ctx),
        }
        return output, row

    def encode(text):
        return tok.apply_chat_template(
            [{"role": "user", "content": text}], reasoning_effort="low", tokenize=True
        )

    with a.out.open("x", encoding="utf8") as f:

        def write(**row):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)

        write(
            version=__version__,
            gpu=torch.cuda.get_device_name(a.device),
            assistant=a.assistant.name,
            model=a.model.name,
            kv=getattr(stage, "kv_mode", "static"),
            seed=a.seed,
            date=a.date.isoformat(),
            reserved_mib=round(torch.cuda.memory_reserved() / 2**20),
            initial_mib=round(torch.cuda.memory_allocated() / 2**20),
        )
        warm = encode("Return just the integer 73.")
        for _ in range(2):
            request(warm, 128)
        for i in range(a.rounds):
            for c, ids, meta in work[: a.count]:
                out, row = request(ids, c.cap)
                payload = extract(tok, out, c)
                write(
                    round=i,
                    key=c.key,
                    input_hash=meta["input_hash"],
                    verdict=grade(c, payload),
                    stop=payload["stop"],
                    **row,
                )
        print("Quality done", flush=True)
        # Shared context, then a different branch longer than a local ring.
        # Never splice generated KV from the preceding branch into this input.
        base = encode(
            "The common numerical key is 73. " + "Neutral background material. " * 5000
        )
        for i in range(5):
            tail = encode(f"Document {i}. " + f"Case {i} detail. " * 1700)[-4096:]
            prompt = base[:8192] + tail + encode("Return just the integer 73.")[-32:]
            out, row = request(prompt, 32, reuse=True)
            write(branch=i, input_hash=fingerprint(prompt), **row)
        if getattr(e.inner, "elastic_kv", False):
            from glimmer.sm86_kv import reserve

            for need in (32768, 65536, 131072, 196608, 262144, 1024, 1024, 1024):
                reserve(stage, need, len(e.previous))
                write(
                    requested=need,
                    capacity=stage.global_cap,
                    allocated_mib=round(torch.cuda.memory_allocated() / 2**20),
                )
            reference = out
            out, row = request(prompt, 32, reuse=True)
            write(replay=True, same=out == reference, **row)
    e.close()


if __name__ == "__main__":
    main()
