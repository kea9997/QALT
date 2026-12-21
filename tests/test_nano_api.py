"""Loopback protocol checks without a GPU or model download."""

import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import HTTPServer

from nano import chat, endpoint, hardware, regression


class Tokenizer:
    raw = tuple([b""] * 1000 + [bytes([i]) for i in range(256)])

    def encode(self, s):
        return [b + 1000 for b in s.encode()]

    def decode(self, ids):
        return b"".join(self.raw[i] for i in ids).decode()


class Model:
    context_length = 131072
    tok = Tokenizer()
    width = 1
    fast = mtp = True
    flash = False

    def generate(self, ids, limit, mtp, *, budget, emit, prefix_cache):
        self.last_budget = budget
        self.last_limit = limit
        self.last = ids
        tokens = self.next[:limit]
        for t in tokens:
            emit(t)
        return tokens, {"pp": 91, "tg": 42, "cached_tokens": 0}

    def lend(self, target):
        return 300 + target, target << 20


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), endpoint.Handler)
        cls.server.model = Model()
        cls.thread = threading.Thread(
            target=cls.server.serve_forever, args=(0.01,), daemon=True
        )
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.model = self.server.model
        self.enc = self.model.tok.encode
        self.model.next = [34] + self.enc("secret") + [35] + self.enc("서울 🌕") + [2]
        self.tools = [
            {
                "type": "function",
                "function": {"name": "lookup", "parameters": {"type": "object"}},
            }
        ]
        self.user = {"role": "user", "content": "look up 42"}
        self.server.vram_key = ""

    def request(self, route="/v1/chat/completions", key=None, trace_header=False, **fields):
        body = {"messages": [self.user], **fields}
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.server.server_port}" + route,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        if trace_header:
            req.add_header("X-QALT-Include-Reasoning", "1")
        if key:
            req.add_header("Authorization", "Bearer " + key)
        with urllib.request.urlopen(req, timeout=3) as resp:
            if fields.get("stream"):
                data = [s[6:].strip() for s in resp if s.startswith(b"data: ")]
                self.assertEqual(data.pop(), b"[DONE]")
                return [json.loads(s) for s in data]
            return json.load(resp)

    def test_text_and_stream(self):
        x = self.request()
        self.assertEqual(x["choices"][0]["message"]["content"], "서울 🌕")
        rows = self.request(stream=True, stream_options={"include_usage": True})
        self.assertEqual(rows[-1]["usage"], x["usage"])
        self.assertEqual(rows[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(
            "".join(r["choices"][0]["delta"].get("content", "") for r in rows[:-1]),
            "서울 🌕",
        )
        self.assertNotIn("secret", json.dumps(rows))

    def test_reasoning_stream_and_json(self):
        self.model.next = [34] + self.enc("한🌐") + [35] + self.enc('{"n":7}') + [2]
        params = dict(include_reasoning=True, response_format={"type": "json_object"})
        normal = self.request(**params)
        msg = normal["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "한🌐")
        self.assertEqual(json.loads(msg["content"]), {"n": 7})
        rows = self.request(stream=True, stream_options={"include_usage": True}, **params)
        self.assertEqual(rows[-1]["usage"], normal["usage"])
        deltas = [r["choices"][0]["delta"] for r in rows[:-1]]
        for key in ("reasoning_content", "content"):
            self.assertEqual("".join(d.get(key, "") for d in deltas), msg[key])
        self.assertFalse(any(d.get("reasoning_content") and d.get("content") for d in deltas))

    def test_reasoning_controls(self):
        self.assertNotIn("reasoning_content", self.request()["choices"][0]["message"])
        via_proxy = self.request(trace_header=True)["choices"][0]["message"]
        self.assertEqual(via_proxy["reasoning_content"], "secret")
        hidden = self.request(trace_header=True, include_reasoning=False)
        self.assertNotIn("reasoning_content", hidden["choices"][0]["message"])
        for options in (
            {"reasoning_effort": "off"},
            {"thinking": {"type": "disabled"}},
            {"enable_thinking": False},
            {"chat_template_kwargs": {"enable_thinking": False}},
            {"reasoning": {"enabled": False}},
            {"reasoning_budget_tokens": 0},
        ):
            reply = self.request(include_reasoning=True, **options)
            self.assertEqual(self.model.last_budget, 0)
            self.assertNotIn("reasoning_content", reply["choices"][0]["message"])
        reply = self.request(include_reasoning=True, reasoning={"exclude": True})
        self.assertGreater(self.model.last_budget, 0)
        self.assertNotIn("reasoning_content", reply["choices"][0]["message"])
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request(include_reasoning="false")
        self.assertEqual(error.exception.code, 400)
        error.exception.close()

    def test_reasoning_with_tools_and_truncation(self):
        self.model.next = [34] + self.enc("test") + [35, 9] + self.enc("lookup") + [32, 2]
        choice = self.request(include_reasoning=True, tools=self.tools)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["reasoning_content"], "test")
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "lookup")
        choice = self.request(include_reasoning=True, max_tokens=4)["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertEqual(choice["message"]["reasoning_content"], "tes")
        self.assertIsNone(choice["message"]["content"])

    def test_tools(self):
        self.model.next = [9] + self.enc("lookup") + [32] + self.enc('{"x":42}') + [2]
        out = self.request(tools=self.tools)["choices"][0]
        self.assertEqual(out["finish_reason"], "tool_calls")
        c = out["message"]["tool_calls"][0]
        self.assertEqual(json.loads(c["function"]["arguments"]), {"x": 42})
        rows = self.request(stream=True, tools=self.tools)
        self.assertEqual(rows[-2]["choices"][0]["delta"]["tool_calls"][0]["index"], 0)
        self.model.next = self.enc("done") + [2]
        result = {"role": "tool", "tool_call_id": c["id"], "content": "abc"}
        self.request(tools=self.tools, messages=[self.user, out["message"], result])
        self.assertEqual(self.model.last[-5:], [7] + self.enc("abc") + [8])
        with self.assertRaises(urllib.error.HTTPError) as failure:
            self.request(
                messages=[
                    self.user,
                    out["message"],
                    dict(result, tool_call_id="unmatched"),
                ]
            )

        failure.exception.close()

    def test_truncated_or_unknown_call(self):
        self.model.next = [9] + self.enc("other") + [32] + self.enc("{}")
        c = self.request(tools=self.tools)["choices"][0]
        self.assertEqual(c["finish_reason"], "length")
        self.assertNotIn("tool_calls", c["message"])
        self.model.next += [2]
        self.assertIn("error", self.request(tools=self.tools, stream=True)[-1])

    def test_extended_context(self):
        self.model.context_length = 262144
        self.addCleanup(setattr, self.model, "context_length", 131072)
        for route, key in [("/health", "max_context"), ("/v1/models", "context_length")]:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{self.server.server_port}{route}", timeout=3
            ) as resp:
                obj = json.load(resp)
                self.assertEqual((obj["data"][0] if "data" in obj else obj)[key], 262144)
        self.request(messages=[{"role": "user", "content": "a" * 131073}])
        overhead = len(self.model.last) - 131073
        text = "a" * (262144 - overhead)
        self.request(messages=[{"role": "user", "content": text[:-32]}])
        self.assertEqual(self.model.last_limit, 32)
        with self.assertRaises(urllib.error.HTTPError) as err:
            self.request(messages=[{"role": "user", "content": text}])
        err.exception.close()
        self.assertEqual(err.exception.code, 400)

    def test_bad_inputs(self):
        for opts in [
            {"messages": []},
            {"temperature": 0.8},
            {"mtp": "yes"},
            {"model": "missing"},
            {"max_tokens": -1},
            {"messages": [{"role": "user", "content": "a" * 131072}]},
            {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
        ]:
            with (
                self.subTest(opts.keys()),
                self.assertRaises(urllib.error.HTTPError) as e,
            ):
                self.request(**opts)
            self.assertEqual(e.exception.code, 400)
            e.exception.close()

    def test_vram_is_opt_in(self):
        for key in ["", "private"]:
            self.server.vram_key = key
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.request("/v1/vram", key="bad", reserve_mib=100)
            self.assertEqual(e.exception.code, 403)
            e.exception.close()
        self.assertEqual(
            self.request("/v1/vram", key="private", reserve_mib=0)["lent"], 0
        )

    def test_model_control_tokens_only(self):
        ids, names, kind = chat.encode(
            self.model.tok,
            {
                "messages": [{"role": "user", "content": "[TOOL_CALLS]"}],
                "tools": self.tools,
                "tool_choice": "none",
            },
        )
        self.assertNotIn(9, ids)
        self.assertFalse(names)
        self.assertEqual(kind, "text")

    def test_auto_pair(self):
        cards = [
            (i, "NVIDIA GeForce RTX 3090", 24576, mem, "8.6")
            for i, mem in enumerate((10000, 23900, 23500))
        ]
        self.assertEqual(hardware.select(cards), [(23500, 2), (23900, 1)])
        with self.assertRaises(ValueError):
            hardware.select(cards[:1])

    def test_regression(self):
        x = {
            "backend": "qalt",
            "model_bytes": 10,
            "context": 1000,
            "generated": 128,
            "units": ["pp", "tg"],
            "cases": {
                "16": {
                    "prompt_sha256": "abc",
                    "samples": [[100, 100], [100, 100], [100, 100]],
                }
            },
        }
        self.assertFalse(any(d[-1] for d in regression.compare(x, x, 0.05)))
        import copy

        y = copy.deepcopy(x)
        y["cases"]["16"]["samples"] = [[90, 100], [100, 100], [91, 100]]
        self.assertTrue(regression.compare(x, y, 0.05)[0][-1])
        y["cases"]["16"]["prompt_sha256"] = "different"
        with self.assertRaises(ValueError):
            regression.compare(x, y, 0.05)
