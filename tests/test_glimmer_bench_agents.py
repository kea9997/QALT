"""Synthetic SSE responses only. No network or model required."""

import io
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from glimmer import bench_agents as bench


def options(**kwargs):
    defaults = {
        "port": 12345,
        "repeat": 1,
        "sessions": 2,
        "metrics": False,
        "minutes": None,
        "retries": 0,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def stream(delta, finish):
    data = io.BytesIO()
    for part, reason in [
        ({"role": "assistant", "content": ""}, None),
        ({"reasoning_content": "private reasoning"}, None),
        (delta, None),
        ({}, finish),
    ]:
        data.write(
            b"data: "
            + json.dumps(
                {
                    "choices": [{"delta": part, "finish_reason": reason}],
                }
            ).encode()
            + b"\n\n"
        )
    usage = {
        "prompt_tokens": 3012,
        "completion_tokens": 19,
        "prompt_tokens_details": {"cached_tokens": 2500},
    }
    data.write(
        b"data: "
        + json.dumps(
            {
                "usage": usage,
                "effective_settings": {"batch_size": 2},
                "timings": {"ttft_ms": 42.5},
                "choices": [],
            }
        ).encode()
        + b"\n\ndata: [DONE]\n\n"
    )
    data.seek(0)
    data.status = 200
    return data


class AgentTests(unittest.TestCase):
    def test_two_session_roundtrip(self):
        sessions = {}

        class Client:
            def __init__(self, host, port, timeout):
                self.host = host

            def request(self, method, path, body, headers):
                self.messages = json.loads(body)["messages"]
                session = headers["X-QALT-Session"]
                sessions.setdefault(session, []).append(
                    (self.host, headers["Authorization"], len(self.messages))
                )

            def getresponse(self):
                last = self.messages[-1]
                if last["role"] == "user":
                    station = last["content"].split("set to ")[1].split(".")[0]
                    fn = {
                        "name": "lookup_station",
                        "arguments": json.dumps({"station": station}),
                    }
                    call = {"id": "call1", "type": "function", "function": fn}
                    return stream({"tool_calls": [call]}, "tool_calls")
                code = last["content"].split()[-1].rstrip(".")
                return stream({"content": code}, "stop")

            def close(self):
                pass

        out = io.StringIO()
        with (
            patch.object(bench, "HTTPConnection", Client),
            patch.dict(os.environ, QALT_API_KEY="secret"),
        ):
            result = bench.run(options(), out)
        self.assertEqual(len(sessions), 2)
        for calls in sessions.values():
            self.assertEqual(
                calls, [("127.0.0.1", "Bearer secret", n) for n in (2, 4, 6, 8)]
            )
        self.assertEqual(result["passed"], 8)
        self.assertEqual(result["finished_sessions"], 2)
        self.assertEqual(result["batch_sizes"], {2: 8})
        self.assertEqual(result["cached_tokens"], 20000)
        for private in ("secret", "private reasoning", "ORCHID", "RIVERTON", "call1"):
            self.assertNotIn(private, out.getvalue())

    def test_wrong_station_or_answer(self):
        row = {"stage": "tool", "prompt_tokens": 3000}
        call = {
            "type": "function",
            "id": "call1",
            "function": {"name": "lookup_station", "arguments": {"station": "OAKLAND"}},
        }
        bench.validate(("tool_calls", [call], ""), row, "RIVERTON", "ORCHID")
        self.assertEqual(row["error"], "wrong_tool")
        row["stage"] = "answer"
        bench.validate(("stop", [], "COBALT"), row, "RIVERTON", "ORCHID")
        self.assertEqual(row["error"], "wrong_answer")

    def test_transient_error_and_truncated_stream(self):
        retry = io.BytesIO(b"private")
        retry.status = 503
        bad = io.BytesIO(b'data: {"choices":[]}\n')
        bad.status = 200
        with (
            patch.object(bench, "HTTPConnection") as http,
            patch.object(bench, "sleep"),
        ):
            http.return_value.getresponse.side_effect = [retry, bad]
            row = bench.request(options(retries=1), 0, 0, 0, "tool", [])
        self.assertEqual((row["error"], row["retries"]), ("invalid_response", 1))

    def test_outage_stops_soak(self):
        with patch.object(bench, "HTTPConnection", side_effect=ConnectionRefusedError):
            result = bench.run(options(minutes=1440), io.StringIO())
        self.assertEqual(result["errors"], {"connection": 6})
        self.assertEqual(result["finished_sessions"], 0)

    def test_soak_never_submits_after_deadline(self):
        with (
            patch.object(bench, "monotonic", side_effect=[0, 59, 60, 60, 60, 60]),
            patch.object(bench, "HTTPConnection") as http,
        ):
            result = bench.run(options(minutes=1), io.StringIO())
        http.assert_not_called()
        self.assertEqual(result["requests"], 0)

    def test_percentiles_only_include_passes(self):
        rows = [
            {
                "ttft_ms": i,
                "complete_ms": i + 10,
                "error": None,
                "cached_tokens": 0,
                "prompt_tokens": 2300,
                "batch_size": 1,
                "retries": 0,
            }
            for i in range(1, 21)
        ]
        summary = bench.Summary()
        for row in rows + [{"error": "length", "retries": 1}]:
            summary.add(row)
        result = summary.result()
        self.assertEqual(result["ttft_ms"], {"p50": 10.5, "p95": 19})
        self.assertEqual(result["complete_ms"], {"p50": 20.5, "p95": 29})
        self.assertEqual(result["retries"], 1)
