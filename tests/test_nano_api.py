"""Loopback protocol checks without a GPU or model download."""

import ctypes as ct
import io
import json
import os
import threading
import unittest
import urllib.error
import urllib.request
from http.server import HTTPServer
from types import SimpleNamespace
from unittest.mock import Mock, patch

from glimmer.guards import NonFiniteLogits
from nano import chat, endpoint, engine, hardware, regression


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

    def generate(self, ids, limit, mtp, *, budget, emit, prefix_cache, stop_when=None):
        self.last_budget = budget
        self.last_limit = limit
        self.last = ids
        tokens = []
        for t in self.next[:limit]:
            tokens.append(t)
            emit(t)
            if stop_when and stop_when(tokens):
                break
        return tokens, {"pp": 91, "tg": 42, "cached_tokens": 0, **getattr(self, "stats", {})}

    def lend(self, target):
        return 300 + target, target << 20


class FakeLib:
    """Predict by absolute position and check the same successor shift as libnano."""

    def __init__(self, tokens, prompt_size):
        self.tokens = tokens
        self.prompt_size = prompt_size
        self.resets = 0
        self.drafts = []
        self.score = 1.0
        self.reject = False

    def reserve_nano(self, size):
        pass

    def reset_nano(self):
        self.resets += 1
        self.target = []
        self.head = []

    def predict(self, pos):
        index = pos - self.prompt_size
        return self.tokens[index] if index < len(self.tokens) else 2

    def prefix_nano(self, tokens, n, width, mtp, hit, cache, first):
        self.target = tokens[:n]
        self.head = tokens[1:n if first is not None else n + 1] if mtp else []
        ct.cast(hit, ct.POINTER(ct.c_int))[0] = n if cache else 0
        if first is not None:
            first[0] = self.tokens[0]

    def step_nano(self, tokens, n, nout, out, scores):
        self.last = n
        self.target.extend(tokens[:n])
        for i in range(nout):
            out[i] = self.predict(len(self.target) - nout + i + 1)
            scores[i] = self.score

    def draft_nano(self, tokens, n, out, logits):
        self.head.extend(tokens[:n])
        if len(self.head) != len(self.target) or self.head[:-1] != self.target[1:]:
            raise AssertionError("draft and target KV out of sync")
        self.drafts.append((tokens[:n], bool(logits)))
        if logits:
            out[0] = 999 if self.reject else self.predict(len(self.head) + 1)

    def undo_nano(self):
        self.target.pop()

    def block_nano(self, token, k, out):
        for i in range(k):
            out[i] = self.predict(len(self.target) + i + 1)

    def keep_nano(self, keep):
        del self.target[keep - self.last:]


class SamplingLib(FakeLib):
    pre_nano = True

    def __init__(self, tokens, prompt_size):
        super().__init__(tokens, prompt_size)
        self.samples = []
        self.undos = 0
        self.bad_row = None

    def prefix_sample_nano(self, tokens, n, width, mtp, hit, cache, first, score, *args):
        self.record("prefix", 1, *args)
        super().prefix_nano(tokens, n, width, mtp, hit, cache, first)
        score[0] = self.score

    def step_sample_nano(self, tokens, n, nout, out, scores, *args):
        self.record(tokens[:n], nout, *args)
        super().step_nano(tokens, n, nout, out, scores)
        if self.bad_row is not None and self.bad_row < nout:
            scores[self.bad_row] = float("nan")

    def record(self, tokens, nout, temperature, top_p, top_k, penalty, recent, n, seed, pos):
        self.samples.append((tokens, nout, recent[:n], pos, seed, temperature, top_p, top_k, penalty))

    def undo_nano(self):
        self.undos += 1
        super().undo_nano()


class EngineTests(unittest.TestCase):
    prompt = [1, 3, 4]
    phrase = [101, 102] * 80

    def model(self, tokens, flash=False, lib=FakeLib):
        m = engine.Engine.__new__(engine.Engine)
        m.lib = lib(tokens, len(self.prompt))
        m.context_length = 1024
        m.flash, m.mtp, m.width = flash, not flash, 7
        m._in1, m._in2 = engine.ints([0]), engine.ints([0, 0])
        m._step_out, m._step_val = engine.ints([0] * 8), (ct.c_float * 8)()
        m._draft_out = engine.ints([0])
        return m

    def test_sampling_mtp_match_and_rollback(self):
        tokens = [101, 102, 103, 104, 2]
        seed = (1 << 64) - 17
        for reject in (False, True):
            with self.subTest(reject=reject):
                m = self.model(tokens, lib=SamplingLib)
                m.lib.reject = reject
                out, stats = m.generate(self.prompt, limit=5, mtp=True, temperature=0.5,
                                        top_p=0.95, top_k=42, repetition_penalty=1.2, seed=seed)
                self.assertEqual(out, tokens)
                self.assertEqual(m.lib.target, self.prompt + out[:-1])
                self.assertEqual(m.lib.undos, 3 if reject else 0)
                self.assertEqual(stats["accepted"], 0 if reject else 2)
                self.assertEqual(stats["drafts"], 3 if reject else 2)
                self.assertEqual([s[3] for s in m.lib.samples], [0, 1, 2, 3, 4] if reject else [0, 1, 3])
                self.assertEqual(m.lib.samples[1][:2], ([101, 999 if reject else 102], 2))
                for _, _, recent, pos, *params in m.lib.samples:
                    self.assertEqual(recent, out[:pos])
                    self.assertEqual(params, [seed, 0.5, 0.95, 42, 1.2])

    def test_optional_sampling_abi(self):
        with patch.object(engine.ct, "CDLL", return_value=Mock()) as cdll:
            lib = engine.loadlib("mock")
            for name, argc in (("step_sample_nano", 13), ("prefix_sample_nano", 16)):
                fn = getattr(lib, name)
                self.assertIs(fn.restype, ct.c_char_p)
                self.assertEqual(len(fn.argtypes), argc)
                self.assertEqual(fn.argtypes[-2:], [ct.c_ulonglong, ct.c_ulonglong])
                self.assertEqual(fn.argtypes[-8:-4], [ct.c_float, ct.c_float, ct.c_int, ct.c_float])
            del cdll.return_value.step_sample_nano
            del cdll.return_value.prefix_sample_nano
            self.assertIs(engine.loadlib("legacy"), lib)

    @patch.dict(os.environ, NATIVE_SERIAL="")
    def test_sampling_prefix_and_window(self):
        tokens = list(range(200, 332)) + [2]
        for size in (16, 19):
            self.prompt = list(range(1, size + 1))
            m = self.model(tokens, lib=SamplingLib)
            m.fast = True
            out, stats = m.generate(self.prompt, limit=140, prefix_cache=True, mtp=True,
                                    temperature=0.8, seed=1000)
            self.assertEqual(out, tokens)
            self.assertEqual(stats["cached_tokens"], 16)
            self.assertEqual(m.lib.samples[0][:5], ("prefix" if size == 16 else [19], 1, [], 0, 1000))
            self.assertGreater(m.lib.samples[-1][3], 128)
            for _, _, recent, pos, *_ in m.lib.samples:
                self.assertEqual(recent, tokens[max(0, pos - 128):pos])

    @patch.dict(os.environ, NATIVE_SERIAL="")
    def test_sampling_nonfinite(self):
        for row in (0, 1):
            m = self.model([101, 102, 2], lib=SamplingLib)
            m.lib.bad_row = row
            with self.assertRaises(NonFiniteLogits):
                m.generate(self.prompt, mtp=True, temperature=1)
        self.prompt = list(range(16))
        m = self.model([2], lib=SamplingLib)
        m.fast = True
        m.lib.score = float("inf")
        with self.assertRaises(NonFiniteLogits):
            m.generate(self.prompt, temperature=1)

    @patch.dict(os.environ, NATIVE_SERIAL="")
    def test_greedy_dispatch_and_legacy_library(self):
        self.prompt = list(range(16))
        m = self.model([111, 2], lib=SamplingLib)
        m.fast = True
        with (patch.object(m.lib, "step_nano", wraps=m.lib.step_nano) as step,
              patch.object(m.lib, "prefix_nano", wraps=m.lib.prefix_nano) as prefix):
            self.assertEqual(m.generate(self.prompt, temperature=0, top_k=1)[0], [111, 2])
            step.assert_called_once()
            prefix.assert_called_once()
            self.assertEqual(m.lib.samples, [])
        m.generate(self.prompt, repetition_penalty=1.1)
        self.assertEqual([s[0] for s in m.lib.samples], ["prefix", [111]])
        legacy = self.model([2])
        with self.assertRaisesRegex(RuntimeError, "Sampling requires updated libnano.so"):
            legacy.generate(self.prompt, temperature=0.5)
        self.assertEqual(legacy.generate(self.prompt)[0], [2])

    def test_repeat_guard_and_opt_out(self):
        m = self.model([101] * 8 + [2])
        with patch.dict(os.environ, QALT_MAX_REPEAT_TOKEN="4"):
            out, stats = m.generate(self.prompt, limit=400, mtp=True)
            self.assertEqual(out, [101] * 4)
            self.assertTrue(stats["repeat_breaker"])
            self.assertEqual(m.lib.resets, 2)
            self.assertEqual(m.generate(self.prompt, max_repeat_token=1)[0], [101])
            self.assertEqual(m.generate(self.prompt, guards=False)[0], [101] * 8 + [2])

    def test_stop_on_first_or_inside_verified_block(self):
        for count in (1, 2, 3):
            m = self.model([101, 102, 103, 104, 2])
            seen = []
            out, stats = m.generate(
                self.prompt, mtp=True, emit=seen.append, stop_when=lambda ids: len(ids) == count
            )
            self.assertEqual(out, [101, 102, 103][:count])
            self.assertEqual(seen, out)
            self.assertTrue(stats["stopped_early"])
            self.assertFalse(stats["repeat_breaker"])
            self.assertEqual(stats["draft_n_accepted"], int(count > 1))
            self.assertEqual(m.lib.resets, 2)

    @patch.dict(os.environ, NATIVE_SERIAL="")
    def test_cached_prefill_and_early_reset(self):
        for size in (16, 19):
            self.prompt = list(range(1, size + 1))
            m = self.model([34, 101, 201, 202, 2])
            m.fast = True
            m.lib.pre_nano = True
            params = dict(mtp=True, prefix_cache=True, budget=0)
            out, stats = m.generate(self.prompt, **params)
            self.assertEqual(out, [34, 35, 201, 202, 2])
            self.assertEqual(m.lib.target, self.prompt + out[:-1])
            self.assertEqual(stats["cached_tokens"], 16)
            self.assertEqual(m.lib.resets, 0)
            out, stats = m.generate(self.prompt, stop_when=lambda ids: len(ids) == 2, **params)
            self.assertEqual(out, [34, 35])
            self.assertTrue(stats["stopped_early"])
            self.assertEqual(m.lib.resets, 1)
            self.assertEqual((m.lib.target, m.lib.head), ([], []))

    def test_reasoning_recovery_and_kv_alignment(self):
        for mtp, flash, reject in ((False, False, False), (True, False, False),
                                   (True, False, True), (True, True, False)):
            for prefix in ([], [100]):
                with self.subTest(mtp=mtp, flash=flash, reject=reject, prefix=prefix):
                    tokens = prefix + [34] + self.phrase + [999, 201, 202, 2]
                    m = self.model(tokens, flash)
                    m.lib.reject = reject
                    seen = []
                    out, stats = m.generate(self.prompt, limit=400, mtp=mtp, emit=seen.append)
                    self.assertEqual(out, prefix + [34] + self.phrase + [35, 201, 202, 2])
                    self.assertEqual(seen, out)
                    self.assertEqual(m.lib.target, self.prompt + out[:-1])
                    self.assertTrue(stats["phrase_recovered"])
                    self.assertFalse(stats["repeat_breaker"])
                    self.assertEqual(stats["draft_n_accepted"], stats["accepted"])
                    self.assertEqual(stats["draft_n"], stats["drafts"])
                    self.assertEqual(stats["ttft_ms"], stats["prompt_s"] * 1000)
                    if mtp and not flash and not prefix:
                        self.assertIn((self.phrase[-2:] if not reject else [102], False), m.lib.drafts)

    def test_answer_loop_and_second_reasoning_loop_break(self):
        for prefix in ([], [34] + self.phrase + [35, 34]):
            m = self.model(prefix + self.phrase + [201, 2])
            out, stats = m.generate(self.prompt, limit=400, mtp=True)
            self.assertEqual(out, prefix + self.phrase)
            self.assertEqual(stats["phrase_recovered"], bool(prefix))
            self.assertTrue(stats["repeat_breaker"])
            self.assertEqual(m.lib.resets, 2)

    def test_reasoning_budget_and_mtp_priming(self):
        for budget in (0, 1, 2):
            for prefix in ([], [100]):
                start = prefix + [34] + [102] * budget
                m = self.model(start + [103, 201, 2])
                out, stats = m.generate(self.prompt, mtp=True, budget=budget)
                self.assertEqual(out, start + [35, 201, 2])
                self.assertEqual(m.lib.target, self.prompt + out[:-1])
                if len(start) % 2:
                    self.assertFalse(next(logits for ids, logits in m.lib.drafts if ids[-1] == start[-1]))
                self.assertGreater(stats["draft_n_accepted"], 0)

    def test_non_finite_logits(self):
        for bad in (float("nan"), float("inf"), -float("inf")):
            m = self.model([2])
            m.lib.score = bad
            with self.assertRaises(NonFiniteLogits):
                m.generate(self.prompt)
        with self.assertRaises(NonFiniteLogits):
            engine.check(b"invalid argmax score or token id")


class InMemorySocket:
    """Exercise urllib and the real request handler when loopback is prohibited."""

    def __init__(self, server):
        self.server = server
        self.request = io.BytesIO()

    def sendall(self, data):
        self.request.write(data)

    def makefile(self, mode):
        self.request.seek(0)
        response = io.BytesIO()
        peer = SimpleNamespace(
            settimeout=lambda timeout: None,
            makefile=lambda mode, size: self.request,
            sendall=response.write,
        )
        endpoint.Handler(peer, ("127.0.0.1", 0), self.server)
        response.seek(0)
        return response

    def close(self):
        self.request.close()


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.server = HTTPServer(("127.0.0.1", 0), endpoint.Handler)
        except PermissionError:
            cls.server = SimpleNamespace(server_port=18196, model=Model())

            def connect(connection):
                connection.sock = InMemorySocket(cls.server)

            cls.enterClassContext(patch("http.client.HTTPConnection.connect", connect))
            return
        cls.server.model = Model()
        cls.thread = threading.Thread(
            target=cls.server.serve_forever, args=(0.01,), daemon=True
        )
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        if not isinstance(cls.server, HTTPServer):
            return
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

    def test_stop_visible_only_across_utf8_and_token_boundaries(self):
        before = [34] + self.enc("🌕END") + [35] + self.enc("서울 🌕EN! ")
        match = self.enc("🌕END")
        self.model.next = before + match + self.enc("discarded") + [2]
        for stop in ("🌕END", ["missing", "🌕END"]):
            reply = self.request(stop=stop, include_reasoning=True)
            choice = reply["choices"][0]
            self.assertEqual(choice["finish_reason"], "stop")
            self.assertEqual(choice["message"]["reasoning_content"], "🌕END")
            self.assertEqual(choice["message"]["content"], "서울 🌕EN! ")
            self.assertEqual(reply["usage"]["completion_tokens"], len(before + match))
            rows = self.request(stop=stop, stream=True, stream_options={"include_usage": True})
            self.assertEqual(rows[-1]["usage"], reply["usage"])
            self.assertEqual(rows[-2]["choices"][0]["finish_reason"], "stop")
            chunks = [r["choices"][0]["delta"].get("content", "") for r in rows[:-1]]
            self.assertEqual("".join(chunks), "서울 🌕EN! ")

    def test_stop_flushes_partial_prefix_and_ignores_tool_payload(self):
        for suffix, reason in (([], "length"), ([2], "stop")):
            self.model.next = self.enc("abcEN") + suffix
            choice = self.request(stop="END")["choices"][0]
            self.assertEqual(choice["message"]["content"], "abcEN")
            self.assertEqual(choice["finish_reason"], reason)
        self.model.next = [9] + self.enc("lookup") + [32] + self.enc('{"q":"END"}') + [2]
        choice = self.request(tools=self.tools, stop=["lookup", "END"])["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        args = choice["message"]["tool_calls"][0]["function"]["arguments"]
        self.assertEqual(json.loads(args), {"q": "END"})

    def test_stop_validation(self):
        self.assertEqual(chat.resolve_stop_sequences({"stop": None}), ())
        self.assertEqual(chat.resolve_stop_sequences({"stop": list("abcd")}), tuple("abcd"))
        for stop in ("", [], ["a", ""], [None], [1], ["a"] * 5, True, 1, {}):
            with self.subTest(stop=stop), self.assertRaises(urllib.error.HTTPError) as err:
                self.request(stop=stop, stream=True)
            self.assertEqual(err.exception.code, 400)
            err.exception.close()

    def test_answer_reserve_and_budget_caps(self):
        for limit, reserve in (
            (1, 16), (64, 16), (255, 63), (256, 128), (4095, 128), (4096, 1024),
            (16383, 1024), (16384, 2048), (32767, 2048), (32768, 4096),
        ):
            self.assertEqual(chat.answer_reserve(limit), reserve)
            self.request(max_tokens=limit, reasoning_budget_tokens=99999)
            self.assertEqual(self.model.last_budget, max(0, limit - reserve))
        for limit, budget in ((4, 0), (256, 128), (4096, 1024)):
            self.request(max_tokens=limit)
            self.assertEqual(self.model.last_budget, budget)
        self.request(max_tokens=256, reasoning_budget_tokens=12)
        self.assertEqual(self.model.last_budget, 12)

    def test_tool_loop_thresholds_and_canonical_batches(self):
        def call(name, args):
            return {"function": {"name": name, "arguments": args}}

        def blocked(*batches):
            history = [{"role": "assistant", "tool_calls": batch} for batch in batches[:-1]]
            return chat.is_cross_turn_tool_loop(history, batches[-1])

        a = [call("read", {"x": 1, "y": 2}), call("grep", {})]
        b = [call("shell", {"cmd": "ls"})]
        c = [call("shell", {"cmd": "pwd"})]
        self.assertTrue(blocked(a, [call("grep", "{}"), call("read", '{"y":2,"x":1}')]))
        self.assertFalse(blocked(b, b))
        self.assertTrue(blocked(b, b, b))
        self.assertFalse(blocked(b, c, b))
        self.assertTrue(blocked(b, c, b, c))
        self.assertFalse(blocked(a + b, a + b))
        self.assertFalse(chat.is_cross_turn_tool_loop(
            [{"role": "assistant", "tool_calls": a}, self.user], a
        ))

    def test_tool_loop_suppressed_before_streaming(self):
        self.tools[0]["function"]["name"] = "read"
        call = {"id": "prev", "function": {"name": "read", "arguments": "{}"}}
        messages = [self.user, {"role": "assistant", "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "prev", "content": "result"}]
        for prefix in ("", "Already read."):
            self.model.next = self.enc(prefix) + [9] + self.enc("read") + [32, 2]
            choice = self.request(messages=messages, tools=self.tools)["choices"][0]
            self.assertEqual(choice["finish_reason"], "stop")
            self.assertNotIn("tool_calls", choice["message"])
            text = choice["message"]["content"]
            if prefix:
                self.assertEqual(text, prefix)
            else:
                self.assertIn("loop", text)
            rows = self.request(messages=messages, tools=self.tools, stream=True)
            self.assertEqual(rows[-1]["choices"][0]["finish_reason"], "stop")
            deltas = [r["choices"][0]["delta"] for r in rows]
            self.assertTrue(all("tool_calls" not in delta for delta in deltas))
            self.assertEqual("".join(d.get("content", "") for d in deltas), text)

    def test_health_and_timings(self):
        with urllib.request.urlopen(
            f"http://127.0.0.1:{self.server.server_port}/health", timeout=3
        ) as response:
            health = json.load(response)
        self.assertEqual(health["version"], "1.9.0")
        self.assertEqual(health["backend"], "qalt-native")
        for key in ("guards", "stop_sequences", "streaming", "tools"):
            self.assertIs(health[key], True)
        stats = dict(cached_tokens=7, drafts=8, accepted=6, ttft_ms=12.5,
                     repeat_breaker=False, phrase_recovered=True)
        with patch.object(self.model, "stats", stats, create=True):
            reply = self.request()
            rows = self.request(stream=True, stream_options={"include_usage": True})
        timing = reply["timings"]
        self.assertEqual(rows[-1]["timings"], timing)
        expected = dict(stats, prompt_n=len(self.model.last) - 7, cache_n=7,
                        draft_n=8, draft_n_accepted=6, prompt_per_second=91, predicted_per_second=42)
        for key, value in expected.items():
            self.assertEqual(timing[key], value)

    def test_non_finite_http_error_does_not_stop_server(self):
        with patch.object(self.model, "generate", side_effect=NonFiniteLogits("bad score")):
            for stream in (False, True):
                with self.assertRaises(urllib.error.HTTPError) as err:
                    self.request(stream=stream)
                with err.exception as response:
                    self.assertEqual(response.code, 500)
                    self.assertEqual(json.load(response)["error"]["code"], "non_finite_logits")

        def fail_after_token(*args, emit, **kwargs):
            emit(self.enc("a")[0])
            raise NonFiniteLogits("bad score")

        with patch.object(self.model, "generate", side_effect=fail_after_token):
            rows = self.request(stream=True)
            self.assertEqual(rows[-1]["error"]["code"], "non_finite_logits")
        self.assertEqual(self.request()["choices"][0]["finish_reason"], "stop")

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

    def test_sampling_settings_and_seed(self):
        generate = self.model.generate
        calls = []

        def sampled(*args, **kwargs):
            calls.append({k: kwargs.pop(k) for k in
                          ("temperature", "top_p", "top_k", "repetition_penalty", "seed")})
            return generate(*args, **kwargs)

        with (patch.object(self.model, "generate", side_effect=sampled),
              patch.object(endpoint.secrets, "randbits", side_effect=[2**64 - 1, 42]) as randbits):
            reply = self.request(temperature=0.5, top_p=0.95, seed=1000)
            self.assertEqual(calls[0], dict(temperature=0.5, top_p=0.95, top_k=0,
                                            repetition_penalty=1.0, seed=1000))
            self.assertEqual(reply["effective_settings"], dict(reasoning_effort="low",
                             enable_thinking=True, temperature=0.5, top_p=0.95))
            rows = self.request(stream=True, temperature=1, top_k=513, repetition_penalty=1.2,
                                seed=None, enable_thinking=False)
            self.assertEqual(rows[-1]["effective_settings"], dict(reasoning_effort="off",
                             enable_thinking=False, temperature=1, top_p=1.0))
            self.assertEqual(calls[1], dict(temperature=1, top_p=1.0, top_k=513,
                                            repetition_penalty=1.2, seed=2**64 - 1))
            self.request(temperature=0.7)
            self.assertEqual(calls[2]["seed"], 42)
            self.request(repetition_penalty=1.1)
            self.assertEqual(calls[3]["seed"], 0)
            self.assertEqual([c.args for c in randbits.call_args_list], [(64,), (64,)])
        greedy = self.request(top_p=0.8, top_k=3, seed=123)
        self.assertEqual(greedy["effective_settings"]["temperature"], 0)

    def test_legacy_sampling_error_keeps_server_available(self):
        error = engine.SamplingUnavailable("Sampling requires updated libnano.so")
        with patch.object(self.model, "generate", side_effect=error):
            with self.assertRaises(urllib.error.HTTPError) as exc:
                self.request(temperature=1)
            self.assertEqual(exc.exception.code, 500)
            self.assertEqual(json.load(exc.exception)["error"]["message"], str(error))
            exc.exception.close()
        self.assertEqual(self.request()["choices"][0]["finish_reason"], "stop")

    def test_bad_inputs(self):
        for opts in [
            {"messages": []},
            {"temperature": -0.1},
            {"top_p": 0},
            {"top_p": 1.5},
            {"top_k": -1},
            {"repetition_penalty": 0.5},
            {"top_k": 1.5},
            {"seed": 1.5},
            {"temperature": float("nan")},
            {"repetition_penalty": float("inf")},
            *({key: value} for key in ("temperature", "top_p", "top_k", "repetition_penalty", "seed")
              for value in (True, False, "1", [], {})),
            *({key: None} for key in ("temperature", "top_p", "top_k", "repetition_penalty")),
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
