"""Loopback agent benchmark. Only synthetic data, no tool execution.

Each cycle has two station lookups per session, each followed by a synthetic
tool result and an exact answer check. TTFT measures the first non-empty SSE
delta (including reasoning), completion includes [DONE]. Both include queue
time and client retries. The server's own TTFT is reported separately.
Latency percentiles cover successful requests only. A timed run finishes
the current stage, or stops early after three completely failed cycles.
"""

import argparse
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
from statistics import median
from time import monotonic, sleep

TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_station",
        "description": "Get the current departure platform for a station.",
        "parameters": {
            "type": "object",
            "properties": {"station": {"type": "string"}},
            "required": ["station"],
            "additionalProperties": False,
        },
    },
}

SYSTEM = (
    "You are a railway assistant. Historical maintenance notes follow.\n"
    + "".join(
        f"Report {i:04d}: track inspection completed, signals checked, "
        "all passenger gates open, no delays reported during this shift.\n"
        for i in range(110)
    )
    + "For every new station request, call lookup_station once. After the tool "
    "returns, reply with only its platform code. Never reuse an earlier result."
)
STATIONS = [
    "RIVERTON",
    "OAKLAND",
    "BOSTON",
    "DOVER",
    "SALEM",
    "AUSTIN",
    "DENVER",
    "PORTLAND",
]
CODES = ["ORCHID", "COBALT", "CRIMSON", "FALCON", "MAPLE", "LOTUS", "IVORY", "CORAL"]
CLIENT_ERRORS = (
    OSError,
    HTTPException,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    RecursionError,
    OverflowError,
)


def headers(session=None):
    result = {"Content-Type": "application/json"}
    key = os.environ.get("QALT_API_KEY")
    if key:
        result["Authorization"] = "Bearer " + key
    if session:
        result["X-QALT-Session"] = session
    return result


def vram(port):
    """Best effort device-wide usage in MiB, sampled between cycles."""
    client = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        client.request("GET", "/metrics", headers=headers())
        with client.getresponse() as response:
            if response.status == 200:
                gpus = json.load(response)["hardware"]["gpus"]
                return [int(g["mem_used"]) for g in gpus]
    except CLIENT_ERRORS:
        pass
    finally:
        client.close()
    return None


def parse_stream(response, row, start):
    calls, text, finish, usage = [], [], None, None
    for line in response:
        if monotonic() - start > 120:
            raise TimeoutError
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        chunk = json.loads(payload)
        if "error" in chunk:
            row["error"] = "stream_error"
            return
        if chunk.get("usage"):
            usage = chunk["usage"]
            row["prompt_tokens"] = int(usage["prompt_tokens"])
            row["completion_tokens"] = int(usage["completion_tokens"])
            row["cached_tokens"] = int(usage["prompt_tokens_details"]["cached_tokens"])
            row["batch_size"] = int(
                chunk.get("effective_settings", {}).get("batch_size", 1)
            )
            ttft = chunk.get("timings", {}).get("ttft_ms")
            if type(ttft) in (int, float) and math.isfinite(ttft):
                row["server_ttft_ms"] = ttft
        for choice in chunk.get("choices", []):
            part = choice["delta"]
            if "ttft_ms" not in row and any(
                part.get(k) for k in ("content", "reasoning_content", "tool_calls")
            ):
                row["ttft_ms"] = round((monotonic() - start) * 1000, 2)
            text.append(part.get("content") or "")
            # Native QALT sends the complete list in a single delta.
            calls.extend(part.get("tool_calls") or [])
            finish = choice.get("finish_reason") or finish
    else:
        raise ValueError("missing DONE")
    if not usage or not finish or "ttft_ms" not in row:
        raise ValueError("missing usage, finish or payload")
    return finish, calls, "".join(text).strip()


def validate(reply, row, station, code):
    finish, calls, text = reply
    if row["prompt_tokens"] <= 2048:
        row["error"] = "short_prefix"
    elif finish == "length":
        row["error"] = "length"
    elif row["stage"] == "tool":
        if finish == "tool_calls" and len(calls) == 1:
            call = calls[0]
            fn = call["function"]
            args = fn["arguments"]
            if (
                call.get("type") == "function"
                and isinstance(call.get("id"), str)
                and call["id"]
                and fn["name"] == "lookup_station"
                and (json.loads(args) if isinstance(args, str) else args)
                == {"station": station}
            ):
                return [
                    {"role": "assistant", "content": None, "tool_calls": calls},
                    {
                        "role": "tool",
                        "name": "lookup_station",
                        "tool_call_id": call["id"],
                        "content": f"Departure platform code is {code}.",
                    },
                ]
        row["error"] = "wrong_tool"
    elif finish == "stop" and not calls and text == code:
        return [{"role": "assistant", "content": text}]
    else:
        row["error"] = "wrong_answer"


def request(args, cycle, lane, turn, stage, history):
    index = 2 * lane + turn
    station = STATIONS[(index + cycle) % len(STATIONS)]
    code = CODES[(index + 3 * cycle) % len(CODES)]
    if stage == "tool":
        history.append(
            {
                "role": "user",
                "content": f"Call lookup_station exactly once with station set to {station}. "
                "After the lookup, reply only with the platform code.",
            }
        )
    data = json.dumps(
        {
            "messages": history,
            "tools": [TOOL],
            "stream": True,
            "stream_options": {"include_usage": True},
            "include_reasoning": True,
            "temperature": 0,
            "seed": 1512 + index,
            "reasoning_effort": "low",
            "max_tokens": 1024,
        }
    ).encode()
    row = {
        "kind": "request",
        "cycle": cycle,
        "lane": lane,
        "turn": turn,
        "stage": stage,
        "retries": 0,
        "error": None,
    }
    start = monotonic()
    try:
        while True:
            client = HTTPConnection("127.0.0.1", args.port, timeout=120)
            try:
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    data,
                    headers(f"qalt-agent-{cycle}-{lane}"),
                )
                with client.getresponse() as response:
                    if response.status == 200:
                        reply = parse_stream(response, row, start)
                        if reply:
                            history.extend(validate(reply, row, station, code) or [])
                        break
                    if (
                        response.status not in (429, 503)
                        or row["retries"] >= args.retries
                    ):
                        row["error"] = f"http_{response.status}"
                        break
            finally:
                client.close()
            row["retries"] += 1
            sleep(0.25 * row["retries"])
    except (OSError, HTTPException):
        row["error"] = "connection"
    except CLIENT_ERRORS:
        row["error"] = "invalid_response"
    row["complete_ms"] = round((monotonic() - start) * 1000, 2)
    return row


class Summary:
    """Keep only latency samples in memory during a long soak."""

    def __init__(self):
        self.totals = {
            "kind": "summary",
            "requests": 0,
            "passed": 0,
            "errors": Counter(),
            "retries": 0,
            "cached_tokens": 0,
            "prompt_tokens": 0,
            "batch_sizes": Counter(),
        }
        self.times = {"ttft_ms": [], "complete_ms": []}

    def add(self, row):
        self.totals["requests"] += 1
        self.totals["retries"] += row["retries"]
        if row["error"]:
            self.totals["errors"][row["error"]] += 1
            return
        self.totals["passed"] += 1
        self.totals["batch_sizes"][row["batch_size"]] += 1
        for key in ("cached_tokens", "prompt_tokens"):
            self.totals[key] += row[key]
        for metric, values in self.times.items():
            values.append(row[metric])

    def result(self):
        out = self.totals.copy()
        for metric, values in self.times.items():
            if values:
                values.sort()
                out[metric] = {
                    "p50": round(median(values), 2),
                    "p95": values[math.ceil(0.95 * len(values)) - 1],
                }
        return out


def run(args, output):
    def log(row):
        print(json.dumps(row, allow_nan=False), file=output, flush=True)

    summary = Summary()
    start = monotonic()
    deadline = start + args.minutes * 60 if args.minutes else None
    cycle = failures = finished = 0
    with ThreadPoolExecutor(args.sessions) as pool:
        while monotonic() < deadline if deadline is not None else cycle < args.repeat:
            histories = {
                i: [{"role": "system", "content": SYSTEM}] for i in range(args.sessions)
            }
            for turn in range(2):
                for stage in ("tool", "answer"):
                    if not histories or (deadline and monotonic() >= deadline):
                        break
                    pending = [
                        pool.submit(request, args, cycle, i, turn, stage, history)
                        for i, history in histories.items()
                    ]
                    for task in pending:
                        row = task.result()
                        log(row)
                        summary.add(row)
                        if row["error"]:
                            del histories[row["lane"]]
                        elif stage == "answer" and turn == 1:
                            finished += 1
            if args.metrics:
                log(
                    {
                        "kind": "telemetry",
                        "cycle": cycle,
                        "vram_used_mib": vram(args.port),
                        "elapsed_s": round(monotonic() - start, 3),
                    }
                )
            cycle += 1
            failures = 0 if histories else failures + 1
            if failures >= 3:
                break
    result = summary.result()
    result.update(
        cycles=cycle,
        sessions=args.sessions,
        finished_sessions=finished,
        elapsed_s=round(monotonic() - start, 3),
    )
    log(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument("--sessions", type=int, choices=(2, 3, 4), default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--repeat", type=int, default=1)
    mode.add_argument(
        "--minutes",
        type=float,
        help="Stop submitting new stages after this many minutes (max 1440)",
    )
    parser.add_argument(
        "--metrics", action="store_true", help="Sample /metrics after each cycle"
    )
    parser.add_argument(
        "--retries",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="Only retry HTTP 429 or 503",
    )
    parser.add_argument("--output", help="New JSONL file (default stdout)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.repeat < 1:
        parser.error("invalid port or repeat count")
    if args.minutes is not None and not 0 < args.minutes <= 1440:
        parser.error("--minutes must be in (0, 1440]")
    if args.output:
        with open(args.output, "x", encoding="utf-8") as output:
            result = run(args, output)
        print(json.dumps(result))
    else:
        result = run(args, sys.stdout)
    return int(bool(result["errors"]) or not result["finished_sessions"])


if __name__ == "__main__":
    sys.exit(main())
