"""Exercise both console listeners against a fake model with no GPU or tailnet."""

import json
import threading
import unittest
from http.client import HTTPConnection
from unittest.mock import Mock, patch

from glimmer.dashboard import Dashboard, Web
from glimmer.local_api import DEFAULT, MODEL, Handler, LocalServer, Runtime, normalize
from glimmer.nvfp4 import STOP, DecodeOptions, Engine
from glimmer.pair_api import LaneMonitor


class LoadCycleTests(unittest.TestCase):
    def test_decode_and_cache_can_be_disabled_independently(self):
        with (
            patch("glimmer.local_api.TextTokenizer"),
            patch(
                "glimmer.local_api.Engine",
                side_effect=lambda *a, **kw: Engine.__new__(Engine),
            ),
        ):
            old = Runtime(262144, 120, legacy_decode=True).load()
            self.assertEqual(old.decode_options, DecodeOptions())
            self.assertIsNotNone(old.edit_cache)
            new = Runtime(262144, 120, host_prefix=False).load()
            self.assertTrue(new.decode_options.adaptive)
            self.assertIsNone(new.edit_cache)

    def test_reset_kv_during_standby_preserves_weights_only(self):
        with patch("glimmer.local_api.TextTokenizer"):
            rt = Runtime(262144, 0)
        board = Dashboard(rt, MODEL, DEFAULT, Handler, 0, None)
        self.addCleanup(board.servers[0].server_close)
        weights = rt.warm_snapshot = Mock()
        rt._host_prefix.saved = Mock(size=64)
        board.execute(Mock(path="/api/reset-kv"), {})
        self.assertIsNone(rt._host_prefix.saved)
        self.assertEqual(rt._host_prefix.used_bytes, 0)
        self.assertIs(rt.warm_snapshot, weights)
        weights.release.assert_not_called()

    def test_effort(self):
        base = {"messages": [{"role": "user", "content": "15+4"}]}
        for effort in ("low", "medium", "high", "xhigh"):
            for option in (
                {"reasoning_effort": effort},
                {"reasoning": {"effort": effort}},
                {"chat_template_kwargs": {"reasoning_effort": effort}},
            ):
                self.assertEqual(normalize({**base, **option})[-1], effort)
        self.assertEqual(normalize(base)[-1], "xhigh")
        with self.assertRaises(ValueError):
            normalize({**base, "reasoning_effort": "unsupported"})

    def test_batch_completion_is_immediate_and_never_revives_old_turns(self):
        with patch("glimmer.local_api.TextTokenizer"):
            rt = Runtime(262144, 0)
        rt.engine = Mock(previous=(), pair_decoder=None)
        board = Dashboard(rt, MODEL, DEFAULT, Handler, 0, None)
        self.addCleanup(board.servers[0].server_close)
        a, b = LaneMonitor(board), LaneMonitor(board)
        a.begin("api", 10, "high", "default")
        b.begin("hermes", 20, "low", "reasoning_effort")
        a.progress(1)
        b.progress(2)
        self.assertEqual(board.telemetry.snapshot()["active"]["source"], "api")
        stats = {
            "prompt": 20,
            "generated": 2,
            "cached": 0,
            "ttft": 1,
            "pp": 20,
            "tg": 5,
            "proposed": 1,
            "accepted": 1,
            "steps": 1,
            "lookup_steps": 0,
            "fused_steps": 1,
        }
        b.finish(stats, "stop", 0)
        snap = board.telemetry.snapshot()
        self.assertEqual(snap["recent_turns"][-1]["source"], "hermes")
        self.assertEqual(snap["active"]["source"], "api")
        c = LaneMonitor(board)
        c.begin("api", 22, "low", "default")
        a.close()
        c.progress(3)
        self.assertEqual(board.telemetry.snapshot()["active"]["prompt_tokens"], 22)
        rt.unload()
        c.close()
        snap = board.telemetry.snapshot()
        self.assertFalse(snap["recent_turns"])
        self.assertEqual(snap["usage"]["clients"]["total"]["hermes"]["count"], 1)

    def test_unload_resets_every_measurement(self):
        with patch("glimmer.local_api.TextTokenizer"):
            rt = Runtime(262144, 120)
        with LocalServer(("127.0.0.1", 0), Handler) as api:
            api.runtime = rt
            board = api.dashboard = Dashboard(rt, MODEL, DEFAULT, Handler, 0, None)
            self.addCleanup(board.servers[0].server_close)
            stats = {
                "prompt": 10,
                "generated": 5,
                "cached": 1,
                "ttft": 1,
                "pp": 9,
                "tg": 4,
                "proposed": 0,
                "accepted": 0,
                "steps": 0,
                "lookup_steps": 0,
                "fused_steps": 1,
                "verify_widths": {12: 1},
            }
            for mode in ("manual", "idle", "error"):
                rt.engine = Mock(previous=())
                rt.begin()
                rt.progress(1)
                rt.record(10, stats, "stop")
                board.begin("web", 10, "high", "reasoning_effort")
                turn = board.finish(stats, "stop", 0)
                self.assertEqual(turn["verify_widths"], {"16": 0, "12": 1, "8": 0})
                board.sync()
                board.execute(Mock(path="/api/reset-kv"), {})
                self.assertEqual(len(board.telemetry.turns), 1)
                if mode == "manual":
                    board.execute(Mock(path="/api/model/unload"), {})
                elif mode == "idle":
                    rt.last = -1000
                    api.service_actions()
                else:
                    rt.unload()
                s = board.telemetry.snapshot()
                self.assertIsNone(rt.engine)
                self.assertFalse(s["recent_turns"])
                self.assertFalse(rt.requests)
                self.assertIsNone(rt.first_token)
                self.assertEqual(rt.tok_s, 0)
                self.assertFalse(s["active"])
                self.assertEqual(s["engine"]["state"], "standby")
                self.assertEqual(s["cumulative"]["count"], 0)
                self.assertIsNone(s["cumulative"]["decode_tok_s"])


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        api = cls.api = LocalServer(("127.0.0.1", 0), Handler)
        api.auth = b"Bearer private-test-key"
        rt = cls.rt = api.runtime = Mock(ctx=262144, idle=300, engine=None, last=0)
        # Obtain an ephemeral port for each listener, including the Serve backend.
        board = cls.board = api.dashboard = Dashboard(
            rt, MODEL, DEFAULT, Handler, 0, None
        )
        remote = type(board.servers[0])(
            ("127.0.0.1", 0), board.servers[0].RequestHandlerClass
        )
        remote.runtime, remote.dashboard = rt, board
        board.servers.append(remote)
        board.telemetry.monitor = lambda stop: None
        board.identity = ("test-node.example", "test-user")
        board.start()
        cls.worker = threading.Thread(
            target=api.serve_forever, args=(0.01,), daemon=True
        )
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.api.shutdown()
        cls.worker.join(2)
        cls.api.server_close()
        cls.board.close()

    def setUp(self):
        self.rt.engine = None
        self.rt.idle = 300
        self.board.sync()
        self.board.telemetry.turns.clear()
        self.origin = f"http://127.0.0.1:{self.board.port}"
        self.remote = {"Host": "test-node.example", "Tailscale-User-Login": "test-user"}

    def request(self, path, body=None, headers=None, listener=0):
        srv = self.api if listener is None else self.board.servers[listener]
        client = HTTPConnection(*srv.server_address, timeout=3)
        try:
            client.request(
                "POST" if body is not None else "GET",
                path,
                json.dumps(body) if body is not None else None,
                {"Content-Type": "application/json", **(headers or {})},
            )
            res = client.getresponse()
            return res.status, res.read().decode()
        finally:
            client.close()

    def test_windows_login_shortcuts(self):
        import tempfile
        from pathlib import Path

        from glimmer import windows_login

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.lnk"
            with (
                patch.object(
                    windows_login, "profile", return_value=(path, (b"standby", b"load"))
                ),
                patch.object(windows_login, "disabled_by_windows", return_value=False),
            ):
                self.assertFalse(windows_login.configure()["enabled"])
                for preload, expected in ((True, b"load"), (False, b"standby")):
                    settings = {"enabled": True, "preload": preload}
                    self.assertEqual(
                        windows_login.configure(settings)["preload"], preload
                    )
                    self.assertEqual(path.read_bytes(), expected)
                windows_login.configure({"enabled": False, "preload": False})
                self.assertFalse(path.exists())
                path.write_bytes(b"another program")
                with self.assertRaises(OSError):
                    windows_login.configure({"enabled": False, "preload": False})
                self.assertEqual(path.read_bytes(), b"another program")

    def test_windows_login_local_only(self):
        path = "/api/windows-login"
        options = {"enabled": True, "preload": True}
        auth = {"Origin": self.origin}
        remote = {**self.remote, "Origin": "https://test-node.example"}
        with patch("glimmer.windows_login.configure", return_value=options) as backend:
            self.assertEqual(self.request(path, options)[0], 403)
            self.assertEqual(self.request(path, headers=remote, listener=1)[0], 403)
            self.assertEqual(self.request(path, options, remote, listener=1)[0], 403)
            backend.assert_not_called()
            self.assertEqual(self.request(path)[0], 200)
            backend.assert_called_once_with(None)
            self.assertEqual(self.request(path, options, auth)[0], 200)
            backend.assert_called_with(options)
        for bad in (
            {"enabled": False, "preload": True},
            {"enabled": True, "preload": 1},
            {"enabled": "true", "preload": True},
            {**options, "command": "untrusted"},
            {},
        ):
            self.assertEqual(self.request(path, bad, auth)[0], 400)

    def test_flow_dashboard_and_lane_privacy(self):
        code, html = self.request("/flow")
        self.assertEqual(code, 200)
        self.assertIn('<script nonce="', html)
        self.assertEqual(html.count("fetch('/api/status"), 1)
        self.assertIn('id="glimmerMonitor"', html)
        self.assertIn('id="usageDialog"', html)
        self.assertIn('id="flowReading"', html)
        self.assertNotIn("setInterval(animate", html)
        self.assertNotIn("sequence++", html)
        for route in ("/", "/chat"):
            status, console = self.request(route)
            self.assertEqual(status, 200)
            self.assertIn('id="modelFlow"', console)
            self.assertIn('id="send"', console)
            self.assertEqual(console.count("fetch('/api/status"), 1)
        for panel in (
            "chat",
            "input",
            "structure",
            "strip",
            "nodes",
            "speedCard",
            "miniVitals",
        ):
            self.assertIn(f'id="{panel}"', html)
        self.assertNotIn("private-test-key", html)
        self.assertEqual(self.request("/flow", headers={"Host": "example.org"})[0], 403)
        self.assertEqual(self.request("/flow", listener=1)[0], 403)
        self.rt.engine = Mock(
            pair_decoder=Mock(
                live_lanes=[
                    None,
                    (120, 8, 1, 12, None, 20, 6),
                    None,
                    (50, 0, 0, None, None),
                ]
            )
        )
        rows = self.board.telemetry.snapshot()["lanes"]
        self.assertEqual([r["slot"] for r in rows], [2, 4])
        self.assertEqual(
            set(rows[0]),
            {
                "slot",
                "input",
                "output",
                "lookup",
                "cached",
                "decode",
                "proposed",
                "accepted",
            },
        )
        self.assertEqual((rows[0]["proposed"], rows[0]["accepted"]), (20, 6))
        self.assertIsNone(rows[1]["accepted"])
        self.rt.engine = None
        self.assertEqual(self.board.telemetry.snapshot()["lanes"], [])

    def test_benchmark(self):
        status, html = self.request("/benchmark")
        self.assertEqual(status, 200)
        self.assertIn("qalt-short-v1", html)
        self.assertIn('<script nonce="', html)
        self.assertNotIn("__QALT_PROMPTS__", html)
        self.assertNotIn("private-test-key", html)
        self.assertEqual(
            self.request("/benchmark", headers={"Host": "example.org"})[0], 403
        )

    def test_center_access(self):
        for path in ("/benchmark", "/api/bench/status", "/api/bench/history"):
            self.assertEqual(
                self.request(path, headers=self.remote, listener=1)[0], 200
            )
            wrong = {**self.remote, "Tailscale-User-Login": "other"}
            self.assertEqual(self.request(path, headers=wrong, listener=1)[0], 403)
        self.assertIn("bcDialog", self.request("/")[1])
        self.assertIn("qalt-short-v1", self.request("/benchmark/speed")[1])
        self.assertEqual(self.request("/api/bench/result?../job.json")[0], 404)
        self.assertEqual(self.request("/api/bench/html?foo")[0], 404)
        for endpoint in ("start", "cancel"):
            path = "/api/bench/" + endpoint
            self.assertEqual(
                self.request(path, {}, {"Origin": "https://wrong"})[0], 403
            )
            self.assertEqual(
                self.request(path, {"path": "x"}, {"Origin": self.origin})[0], 400
            )

    def test_ignored_post_is_bounded_and_does_not_parse_content(self):
        from email.message import Message

        request = Mock()
        request.headers = Message()
        request.headers["Content-Length"] = "4"
        request.rfile.read1.side_effect = [b"ab", b"cd"]
        request.connection.gettimeout.return_value = 15
        Web._discard_small_body(request)
        self.assertEqual(
            [c.args for c in request.rfile.read1.call_args_list], [(4,), (2,)]
        )
        request.connection.settimeout.assert_called_with(15)
        request.rfile.reset_mock()
        for length in ("4097", "-1", "bad", "0"):
            request.headers.replace_header("Content-Length", length)
            Web._discard_small_body(request)
        request.headers.replace_header("Content-Length", "2")
        request.headers["Content-Length"] = "2"
        Web._discard_small_body(request)
        del request.headers["Content-Length"]
        request.headers["Content-Length"] = "2"
        request.headers["Transfer-Encoding"] = "chunked"
        Web._discard_small_body(request)
        request.rfile.read1.assert_not_called()

    def test_isolation(self):
        status, html = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn("QALT", html)
        self.assertNotIn("private-test-key", html)
        self.assertEqual(self.request("/v1/models")[0], 404)
        self.assertEqual(self.request("/v1/models", listener=None)[0], 401)
        self.assertEqual(self.request("/", headers={"Host": "wrong.example"})[0], 403)
        for login in [None, "wrong-user"]:
            headers = {"Host": self.remote["Host"]}
            if login:
                headers["Tailscale-User-Login"] = login
            self.assertEqual(self.request("/", headers=headers, listener=1)[0], 403)
        self.assertEqual(self.request("/", headers=self.remote, listener=1)[0], 200)
        self.assertEqual(self.request("/", listener=1)[0], 403)
        self.assertEqual(self.request("/api/model/unload", {}, self.remote, 1)[0], 403)
        self.assertEqual(
            self.request("/api/model/unload", {}, {"Origin": "https://evil.example"})[
                0
            ],
            403,
        )
        self.assertEqual(
            self.request("/api/kv-snapshot/save", {}, {"Origin": self.origin})[0], 404
        )

    def test_controls(self):
        headers = {**self.remote, "Origin": "https://test-node.example"}

        def control(path, data=None):
            code = self.request("/api/" + path, data or {}, headers, 1)[0]
            # The HTTP body can arrive just before the CUDA owner clears
            # its pending command and publishes the final idle state.
            with self.board.telemetry.lock:
                pending = self.board.pending
            if pending:
                self.assertTrue(pending[2].wait(2))
            return code

        with patch("glimmer.dashboard.free_vram_mib", return_value=100):
            self.assertEqual(control("model/load"), 503)
        self.assertEqual(control("config", {"auto_load": False}), 400)
        self.assertEqual(control("config", {"idle_unload_min": 15}), 200)
        self.assertEqual(self.rt.idle, 900)
        self.assertEqual(control("config", {"idle_unload_min": 5}), 200)
        self.board.transition("generating")
        self.assertEqual(control("model/unload"), 409)
        self.assertEqual(self.request("/api/status")[0], 200)
        self.board.sync()
        self.assertEqual(control("model/unload"), 200)
        self.assertEqual(self.rt.unload.call_count, 1)

    def test_web_stream_and_telemetry(self):
        rt = self.rt
        rt.tok.apply_chat_template.return_value = [1, 2, 3]
        rt.tok.decode.return_value = " to=user<|message|>OK<|eot|>"
        engine = rt.load.return_value
        engine.previous = ()

        def generate(ids, limit, **kwargs):
            self.assertIs(threading.current_thread(), self.worker)
            kwargs["on_prefix"](1)
            kwargs["on_tokens"]([1])
            return [1, STOP[0]], {
                "prompt": 3,
                "generated": 2,
                "cached": 1,
                "ttft": 0.1,
                "pp": 20,
                "tg": 11,
                "proposed": 2,
                "accepted": 1,
                "steps": 1,
                "lookup_steps": 0,
                "fused_steps": 1,
            }

        engine.generate.side_effect = generate
        body = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "private prompt"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        with patch("glimmer.dashboard.free_vram_mib", return_value=24000):
            code, response = self.request(
                "/v1/chat/completions", body, {"Origin": self.origin}
            )
        self.assertEqual(code, 200)
        self.assertIn("data: [DONE]", response)
        self.assertIn('"metrics"', response)
        status = self.request("/api/status")[1]
        self.assertNotIn("private prompt", status)
        turn = json.loads(status)["recent_turns"][-1]
        self.assertEqual(turn["source"], "web")
        self.assertEqual(turn["reasoning_effort"], "xhigh")
        self.assertEqual(turn["effort_source"], "default")
        self.assertEqual(turn["decode_tok_s"], 11)
        self.assertEqual(turn["acceptance_pct"], 50)
        data = json.loads(status)
        self.assertEqual(data["cumulative"]["count"], 1)
        self.assertEqual(data["usage"]["total"]["count"], 1)
        self.assertEqual(data["usage"]["total"]["cached"], turn["cached_tokens"])
        self.assertEqual(data["cumulative"]["decode_tok_s"], 11)
        check = json.loads(self.request("/api/status?since=" + data["revision"])[1])
        self.assertNotIn("recent_turns", check)
        self.assertEqual(check["cumulative"], data["cumulative"])
        self.assertIn(
            "recent_turns", json.loads(self.request("/api/status?since=old")[1])
        )
