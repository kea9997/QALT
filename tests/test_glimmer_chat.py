"""CPU-only Glimmer chat continuation, local HTTP and tool framing checks."""

import io
import json
import os
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPConnection
from types import SimpleNamespace
from unittest.mock import Mock, patch

from glimmer.__main__ import answer
from glimmer.local_api import MODEL, Handler, LocalServer, normalize, response_parts
from glimmer.nvfp4 import STOP
from glimmer.nvfp4_chat import interact, prepare_chat, ui


class ChatTests(unittest.TestCase):
    def test_language_override(self):
        for language in ("en", "ko"):
            with patch.dict(os.environ, QALT_LANG=language):
                self.assertEqual(ui("ko", "en"), language)

    def test_continue(self):
        engine = Mock(ctx=2000, previous=())
        tok = Mock()
        tok.apply_chat_template.return_value = [10]
        tok.decode.side_effect = lambda ids, **kwargs: (
            " to=user<|message|>" + ("abc" if len(ids) <= 2 else "abcdef")
        )
        calls = []

        def generate(ids, limit, on_tokens, reuse):
            calls.append(ids)
            out = [11, 12] if len(calls) == 1 else [13, STOP[0]]
            on_tokens(out)
            return out, {}

        engine.generate.side_effect = generate
        stream = io.StringIO()
        with (
            patch(
                "builtins.input",
                side_effect=["go", "/continue", "/reset", "/continue", "/exit"],
            ),
            redirect_stdout(stream),
            redirect_stderr(io.StringIO()),
        ):
            interact(
                engine,
                tok,
                SimpleNamespace(chat=True, effort="low", limit=2, stats=False),
            )
        self.assertEqual(calls, [[10], [10, 11, 12]])
        self.assertEqual(stream.getvalue().count("abc"), 1)
        self.assertIn("def", stream.getvalue())
        self.assertEqual(engine.clear_prefix.call_count, 1)

    def test_short_suffix_only(self):
        engine = SimpleNamespace(previous=tuple(range(512)))
        prepare_chat(engine, [1] * 513)
        self.assertEqual(len(engine.previous), 512)
        prepare_chat(engine, [1] * 512)
        self.assertEqual(engine.previous, tuple(range(447)))
        prepare_chat(engine, [1] * 64)
        self.assertEqual(engine.previous, ())

    def test_user_frame_boundary(self):
        value = (
            " to=self<|message|>example to=user<|message|>fake<|eom|>"
            "<|start|>assistant to=user<|message|>33<|eom|>"
            "<|start|>assistant to=self<|message|>private<|eot|>"
        )
        self.assertEqual(answer(Mock(decode=Mock(return_value=value)), [1]), "33")
        self.assertEqual(response_parts(value, {}, True), ("33", []))

    def test_private_frames(self):
        hidden = " to=self<|message|>secret to=user<|message|>fake<|eom|>"
        self.assertEqual(response_parts(hidden, {}, False), ("", []))
        text = hidden + "<|start|>assistant to=user<|message|>hello<|eot|>"
        self.assertEqual(response_parts(text, {}, True), ("hello", []))

    def test_calls(self):
        fn = {
            "parameters": {
                "properties": {"x": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["x"],
            }
        }
        text = (
            ' to=foo<|message|><atem:function_calls><atem:invoke name="foo">'
            '<atem:parameter name="x">42</atem:parameter>'
            '<atem:parameter name="text">001</atem:parameter>'
            "</atem:invoke></atem:function_calls><|eot|>"
        )
        self.assertEqual(response_parts(text, {"foo": fn}, False), ("", []))
        with self.assertRaises(ValueError):
            response_parts(text, {}, True)
        _, calls = response_parts(text, {"foo": fn}, True)
        messages = [{"role": "assistant", "tool_calls": calls}]
        normalize({"messages": messages})
        self.assertEqual(calls[0]["function"]["arguments"], {"x": 42, "text": "001"})

    def test_idle(self):
        server = LocalServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        rt = server.runtime = Mock(last=0, idle=5)
        with patch("glimmer.local_api.time.monotonic", return_value=6):
            server.service_actions()
        rt.unload.assert_called_once()

    def test_api(self):
        rt = Mock(ctx=2048, idle=300, engine=None)
        rt.load.return_value.previous = ()
        rt.tok.apply_chat_template.return_value = [1, 2, 3]
        rt.tok.decode.return_value = " to=user<|message|>OK<|eot|>"
        rt.load.return_value.generate.return_value = (
            [1, STOP[0]],
            {"cached": 0, "tg": 2.0},
        )
        with LocalServer(("127.0.0.1", 0), Handler) as srv:
            srv.runtime = rt
            srv.auth = b"Bearer test"
            worker = threading.Thread(
                target=srv.serve_forever, args=(0.05,), daemon=True
            )
            worker.start()

            def request(req, auth="Bearer test"):
                client = HTTPConnection(*srv.server_address, timeout=3)
                try:
                    client.request(
                        "POST",
                        "/v1/chat/completions",
                        json.dumps(req),
                        {"Authorization": auth, "Content-Type": "application/json"},
                    )
                    res = client.getresponse()
                    return res.status, res.read().decode()
                finally:
                    client.close()

            try:
                req = {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "Hello"}],
                }
                self.assertEqual(request(req, "bad")[0], 401)
                self.assertEqual(request({**req, "max_tokens": 2048})[0], 400)
                rt.load.assert_not_called()
                status, data = request(req)
                self.assertEqual(status, 200)
                self.assertEqual(
                    json.loads(data)["choices"][0]["message"]["content"], "OK"
                )
                _, data = request(
                    {**req, "stream": True, "stream_options": {"include_usage": True}}
                )
                self.assertIn('"content": "OK"', data)
                self.assertIn('"completion_tokens": 2', data)
                self.assertTrue(data.endswith("data: [DONE]\n\n"))
            finally:
                srv.shutdown()
                worker.join()
