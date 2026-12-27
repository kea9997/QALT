"""Reproducible, loopback-only timing probe for OpenAI-style chat servers."""

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import statistics
import time
from pathlib import Path

PROMPTS = (
    "List six practical steps for planning a weekend hike. Use one sentence per step.",
    "Write a short Python function to merge overlapping ranges. Include two small tests.",
    "Explain how a rainbow forms in six sentences for a curious child.",
    "Write an eight-line story about an astronaut returning a borrowed book.",
)


def probe(port, model, key, prompt, limit=256, timeout=180):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": limit,
        "temperature": 0,
        "reasoning_effort": "low",
    }
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    start = time.perf_counter()
    first = finish = None
    count = 0
    chunks = []
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
        res = conn.getresponse()
        if res.status != 200:
            raise ValueError(f"Chat request failed (HTTP {res.status})")
        for line in res:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            item = json.loads(data)
            if item.get("error"):
                raise ValueError("Stream reported an error")
            usage = item.get("usage") or {}
            count = usage.get("completion_tokens") or count
            for choice in item.get("choices", []):
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    if first is None:
                        first = time.perf_counter()
                    chunks.append(delta["content"])
                finish = choice.get("finish_reason") or finish
        else:
            raise ValueError("Incomplete stream (missing [DONE])")
        if first is None or not finish:
            raise ValueError("No final answer or missing finish_reason")
        duration = time.perf_counter() - start
        return {
            "seconds": round(duration, 5),
            "first_text_ms": round((first - start) * 1000, 1),
            "completion_tokens": count or None,
            "finish": finish,
            "output_sha256": hashlib.sha256("".join(chunks).encode()).hexdigest(),
            "device": res.getheader("X-QALT-GPU"),
        }
    finally:
        conn.close()


def measure(port, model, key="", parallel=1, rounds=1, progress=None):
    if not (1 <= port <= 65535 and 1 <= parallel <= 4 and 1 <= rounds <= 25):
        raise ValueError("Invalid port, parallelism or round count")
    prompts = PROMPTS * rounds
    probe(port, model, key, "What is 8 times 7? Reply with the number only.", 128)
    rows = []
    with concurrent.futures.ThreadPoolExecutor(parallel) as pool:
        start = time.perf_counter()
        for row in pool.map(lambda p: probe(port, model, key, p), prompts):
            rows.append(row)
            if progress:
                progress(len(rows), len(prompts))
        elapsed = time.perf_counter() - start
    counts = [r["completion_tokens"] for r in rows]
    return {
        "suite": "qalt-short-v1",
        "model": model,
        "parallel": parallel,
        "requests": len(rows),
        "wall_s": round(elapsed, 4),
        "median_first_text_ms": round(
            statistics.median(r["first_text_ms"] for r in rows), 1
        ),
        "end_to_end_tps": round(sum(counts) / elapsed, 2) if all(counts) else None,
        "stops": sum(r["finish"] == "stop" for r in rows),
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=18090)
    p.add_argument("--model", required=True)
    p.add_argument(
        "--key-env",
        default=None,
        help="Environment variable for this server only",
    )
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    try:
        if args.out and args.out.exists():
            p.error("Select a new report path")
        result = measure(
            args.port,
            args.model,
            os.getenv(args.key_env or "QALT_API_KEY", "")
            if args.key_env or args.port == 18090
            else "",
            args.parallel,
            args.rounds,
            lambda i, n: print(f"{i}/{n}", flush=True),
        )
        report = json.dumps(result, indent=2, allow_nan=False)
        if args.out:
            with args.out.open("x", encoding="utf-8") as f:
                f.write(report + "\n")
        print(report)
    except (OSError, ValueError, http.client.HTTPException) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
