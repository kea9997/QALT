"""Local-only smoke and timing checks. Synthetic tool calls are never executed."""

import argparse
import hashlib
import json
import os
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from statistics import median
from time import perf_counter


def tool(name, field, value, seed):
    schema = {
        "type": "object",
        "properties": {field: {"type": "string"}},
        "required": [field],
        "additionalProperties": False,
    }
    return {
        "messages": [
            {
                "role": "user",
                "content": f"Call {name} exactly once with {field} set to {value}. Use the tool now.",
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": "Retrieve the requested information.",
                    "parameters": schema,
                },
            }
        ],
        "seed": seed,
        "max_tokens": 1024,
    }


def cases():
    a = {
        "messages": [
            {
                "role": "user",
                "content": "Write a detailed tutorial on growing basil in containers.",
            }
        ],
        "temperature": 0.67,
        "top_k": 48,
        "top_p": 0.92,
        "repetition_penalty": 1.12,
        "seed": 1842,
        "max_tokens": 256,
    }
    b = {
        "messages": [
            {
                "role": "user",
                "content": "Write a long short story about a train that can travel in time.",
            }
        ],
        "temperature": 0.88,
        "top_k": 112,
        "top_p": 0.97,
        "seed": 911,
        "max_tokens": 224,
    }
    c = tool("lookup_station", "station", "RIVERTON", 727)
    d = tool("find_book", "title", "SUNRISE", 312)
    followup = {
        **c,
        "messages": [
            {
                "role": "user",
                "content": "What is the departure platform for RIVERTON? Reply only with the platform code.",
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_one",
                        "type": "function",
                        "function": {
                            "name": "lookup_station",
                            "arguments": json.dumps({"station": "RIVERTON"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_one",
                "name": "lookup_station",
                "content": "Departure platform code is ORCHID.",
            },
        ],
    }

    def long_prompt(code, seed):
        return {
            **a,
            "max_tokens": 128,
            "seed": seed,
            "messages": [
                {
                    "role": "user",
                    "content": f"Remember the secret color {code}.\n"
                    + "This is unrelated background material. " * 900
                    + "\nRepeat just the secret color from the first line.",
                }
            ],
        }

    return {
        "long": (long_prompt("CRIMSON", 32), long_prompt("COBALT", 67)),
        "followup": (followup, d),
        "sampling": (a, b),
        "tools": (c, d),
        "mixed": (a, c),
        "greedy-sampled": ({**b, "temperature": 0}, a),
        "sampled-greedy": (a, {**b, "temperature": 0}),
    }


def ask(port, body, gate=None, stream=False):
    data = {
        **body,
        "stream": stream,
        "reasoning_effort": "low",
        "include_reasoning": True,
    }
    if stream:
        data["stream_options"] = {"include_usage": True}
    key = os.environ.get("QALT_API_KEY", "")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    # Finish both TCP handshakes before releasing the request barrier.
    client = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        client.connect()
        encoded = json.dumps(data).encode()
        if gate:
            gate.wait(timeout=10)
        started = perf_counter()
        client.request("POST", "/v1/chat/completions", encoded, headers)
        with client.getresponse() as res:
            if res.status != 200:
                raise RuntimeError(
                    res.status, json.load(res).get("error", {}).get("code")
                )
            if stream:
                rows = [json.loads(x[6:]) for x in res if x.startswith(b"data: {")]
                if any("error" in row for row in rows):
                    raise ValueError("Stream error")
                msgs = [x["choices"][0]["delta"] for x in rows if x.get("choices")]
                result = rows[-1]
            else:
                result = json.load(res)
                msgs = [result["choices"][0]["message"]]
    finally:
        client.close()
    calls = [
        (fn["name"], json.loads(fn["arguments"]))
        for msg in msgs
        for call in msg.get("tool_calls", [])
        for fn in [call["function"]]
    ]
    followup = body["messages"][-1]["role"] == "tool"
    if body.get("tools") and not followup:
        fn = body["tools"][0]["function"]
        field = fn["parameters"]["required"][0]
        value = body["messages"][-1]["content"].split(" set to ")[1].split(".")[0]
        if calls != [(fn["name"], {field: value})]:
            raise ValueError("Unexpected synthetic tool result", calls)
    elif calls:
        raise ValueError("Unexpected tool call")
    parts = [
        "".join(m.get(k) or "" for m in msgs) for k in ("content", "reasoning_content")
    ]
    prompt = body["messages"][-1]["content"]
    if prompt.startswith("Remember the secret color"):
        color = prompt.split(".")[0].split()[-1]
        if color not in parts[0].upper():
            raise ValueError("Wrong color in long-context reply")
    if followup and "ORCHID" not in parts[0].upper():
        raise ValueError("Missing platform in tool follow-up")
    digest = hashlib.sha256(
        json.dumps([parts, calls], sort_keys=True).encode()
    ).hexdigest()[:16]
    return (
        digest,
        result["usage"]["completion_tokens"],
        result["effective_settings"]["draft_mode"],
        round(perf_counter() - started, 5),
    )


def clear_prefix(dashboard):
    if dashboard:
        origin = f"http://127.0.0.1:{dashboard}"
        req = urllib.request.Request(
            origin + "/api/reset-kv",
            b"{}",
            headers={"Origin": origin, "Content-Type": "application/json"},
        )
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            req, timeout=10
        ) as r:
            r.read()


def run(port, repeat, names, stream, dashboard=None):
    with ThreadPoolExecutor(2) as pool:
        for name in names:
            pair = cases()[name]
            times = [[], []]
            for trial in range(repeat + 1):
                serial, joint = None, None
                for parallel in (False, True) if trial % 2 == 0 else (True, False):
                    gate = threading.Barrier(2) if parallel else None
                    if parallel:
                        clear_prefix(dashboard)
                        start = perf_counter()
                        joint = list(
                            pool.map(
                                lambda x, gate=gate: ask(port, x, gate, stream), pair
                            )
                        )
                        elapsed = perf_counter() - start
                    else:
                        serial = []
                        elapsed = 0.0
                        for x in pair:
                            clear_prefix(dashboard)
                            start = perf_counter()
                            serial.append(ask(port, x, None, stream))
                            elapsed += perf_counter() - start
                    if trial:
                        times[int(parallel)].append(elapsed)
                same = [r[:2] for r in serial] == [r[:2] for r in joint]
                print(
                    json.dumps(
                        {
                            "case": name,
                            "trial": trial,
                            "serial": serial,
                            "parallel": joint,
                            "match": same,
                        }
                    ),
                    flush=True,
                )
                if not same or any(r[2] != "paired" for r in joint):
                    raise ValueError("Output mismatch or requests ran serially")
            if repeat:
                s, p = map(median, times)
                print(
                    json.dumps(
                        {"case": name, "serial_s": s, "paired_s": p, "speedup": s / p}
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=28778)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument(
        "--reset-dashboard-port",
        type=int,
        help="Reset KV between tests on an isolated benchmark server",
    )
    ap.add_argument("names", nargs="*")
    args = ap.parse_args()
    run(
        args.port,
        args.repeat,
        args.names or list(cases()),
        args.stream,
        args.reset_dashboard_port,
    )
