"""Matched greedy throughput, identical Tekken token IDs. Run engines sequentially."""

import argparse
import hashlib
import json
import os
import statistics
import urllib.request
from pathlib import Path

from bench import make_code_prompt
from engine import Engine, Tekken
from gguf_index import directory


def llama(port, ids):
    body = {
        "prompt": ids,
        "n_predict": 128,
        "temperature": 0,
        "cache_prompt": False,
        "ignore_eos": True,
        "seed": 1,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=360) as resp:
        t = json.load(resp)["timings"]
    if t["prompt_n"] != len(ids) or t["predicted_n"] != 128:
        raise ValueError(f"unexpected token counts: {t}")
    return [t["prompt_per_second"], t["predicted_per_second"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("backend", choices=["llama", "qalt", "mtp"])
    ap.add_argument("output", type=Path)
    ap.add_argument("--port", type=int, default=18196)
    ap.add_argument(
        "--long", action="store_true", help="also measure one 130,944-token run"
    )
    args = ap.parse_args()
    if args.output.exists():
        ap.error("choose a new output file")
    path = Path(os.environ["NANO_MODEL_PATH"])
    mtp = args.backend == "mtp"
    if args.backend == "llama":
        tok = Tekken(directory(path)[0])

        def run(ids):
            return llama(args.port, ids)
    else:
        engine = Engine(mtp=mtp, fast=True)
        tok = engine.tok

        def run(ids):
            out, t = engine.generate(ids, 128, mtp=mtp, force=True, prefix_cache=False)
            if len(out) != 128 or t["cached_tokens"]:
                raise ValueError("wrong output length or cache reuse")
            return [t["pp"], t["tg"]]

    cases = {}
    data = {
        "backend": args.backend,
        "model_bytes": path.stat().st_size,
        "context": 131072 if args.backend == "llama" else engine.context_length,
        "generated": 128,
        "units": ["prefill_tok_s", "decode_tok_s"],
        "cases": cases,
    }
    run(make_code_prompt(tok, 1024))
    for n in [512, 4096, 16384] + ([130944] if args.long else []):
        ids = make_code_prompt(tok, n)
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        samples = []
        for _ in range(1 if n > 16384 else 3):
            row = [round(x, 2) for x in run(ids)]
            print(args.backend, n, row, flush=True)
            samples.append(row)
        cases[str(n)] = {
            "prompt_sha256": digest,
            "samples": samples,
            "median": [statistics.median(c) for c in zip(*samples)],
        }
        args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
