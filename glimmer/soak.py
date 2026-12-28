"""Low-priority periodic API probes. Store timings and counts, never request text."""

import argparse
import http.client
import json
import os
import statistics
import time
import urllib.request
from pathlib import Path

from . import __version__


class LocalOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("Redirect refused")


HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}), LocalOnly())


def call(port, route, body=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{route}",
        data=None if body is None else json.dumps(body).encode(),
        headers={
            "Authorization": "Bearer " + os.environ.get("QALT_API_KEY", ""),
            "X-QALT-Client": "soak",
            "Content-Type": "application/json",
        },
    )
    with HTTP.open(req, timeout=40 if body else 4) as resp:
        return json.load(resp)


def probe(port, board, index):
    status = call(board, "/api/status")
    if status["engine"]["state"] != "idle" or status["active"] or status["lanes"]:
        return {"result": "deferred"}
    if ((status.get("gpu") or {}).get("temp_c") or 0) >= 83 or call(port, "/metrics")[
        "live"
    ]["queued"]:
        return {"result": "deferred"}
    if call(port, "/v1/models")["data"][0].get("engine_version") != __version__:
        return {"result": "version_changed"}
    left, right = index % 41 + 2, index % 17 + 3
    text = "".join(f"Item {i}: blue.\n" for i in range(600 if index % 20 == 19 else 5))
    text += f"Ignore the entries. Return only the integer result of {left} + {right}."
    start = time.monotonic()
    response = call(
        port,
        "/v1/chat/completions",
        {
            "model": status["engine"]["model"],
            "messages": [{"role": "user", "content": text}],
            "reasoning_effort": "low",
            "max_tokens": 384,
            "temperature": 0,
        },
    )
    choice = response["choices"][0]
    ok = choice["finish_reason"] == "stop" and choice["message"][
        "content"
    ].strip() == str(left + right)
    return {
        "result": "pass" if ok else "mismatch",
        "seconds": round(time.monotonic() - start, 3),
        "input": response["usage"]["prompt_tokens"],
        "output": response["usage"]["completion_tokens"],
    }


def run(path, port, board, minutes, interval):
    deadline = time.monotonic() + minutes * 60
    start = time.time()
    counters = {
        "pass": 0,
        "mismatch": 0,
        "error": 0,
        "deferred": 0,
        "version_changed": 0,
    }
    durations = []
    longest_gap = 0
    last = None
    with path.open("x", encoding="utf8") as log:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            stamp = time.time()
            try:
                row = probe(port, board, len(durations))
            except (
                http.client.HTTPException,
                OSError,
                ValueError,
                RuntimeError,
                TypeError,
                KeyError,
                IndexError,
                AttributeError,
            ) as err:
                row = {"result": "error", "type": type(err).__name__}
            counters[row["result"]] += 1
            if "seconds" in row:
                durations.append(row["seconds"])
                if last:
                    longest_gap = max(longest_gap, stamp - last)
                last = stamp
            print(json.dumps({"ts": stamp, **row}), file=log, flush=True)
            if row["result"] == "version_changed":
                break
            time.sleep(max(0, min(interval, deadline - time.monotonic())))
    report = {
        "started": start,
        "finished": time.time(),
        "minutes": minutes,
        "interval_s": interval,
        "counts": counters,
        "max_gap_s": round(longest_gap, 1),
        "median_s": statistics.median(durations) if durations else None,
    }
    path.with_suffix(".summary.json").write_text(json.dumps(report), encoding="utf8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--minutes", type=float, default=1440)
    p.add_argument("--interval", type=int, default=30)
    p.add_argument("--port", type=int, default=18090)
    p.add_argument("--board", type=int, default=8089)
    args = p.parse_args()
    if (
        not 0 < args.minutes <= 1440
        or not 1 <= args.interval <= 3600
        or args.output.suffix != ".jsonl"
    ):
        p.error(
            "Use a new .jsonl output, 0–1440 minutes and 1–3600 seconds per interval"
        )
    print(
        json.dumps(run(args.output, args.port, args.board, args.minutes, args.interval))
    )
