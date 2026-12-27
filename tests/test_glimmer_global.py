"""No CUDA, external network or model weights required."""

import http.client
import json
import secrets
import tempfile
import threading
import unittest
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from glimmer import launch, pool, speedcheck


class DeviceTests(unittest.TestCase):
    def test_inventory(self):
        rows = "0, NVIDIA RTX 3090, 8.6, 24576, 22000, 609.15\n1, RTX 3090, 8.6, 24576, 1000, 609.15\n"
        with patch("subprocess.check_output", return_value=rows):
            cards = launch.inventory()
        self.assertEqual(launch.select(cards, "linux", 0), cards[:1])
        self.assertEqual(launch.select(cards, "linux"), cards)
        with self.assertRaises(ValueError):
            launch.select(cards, "win32")
        self.assertEqual(
            launch.GPU(0, "RTX 5090", "12.0", 24463, 22300, "620").backend("win32"),
            "nvfp4",
        )
        self.assertIsNone(
            launch.GPU(0, "RTX 5080", "12.0", 16384, 15000, "620").backend("win32")
        )

    def test_missing_shard(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            self.assertTrue(launch.missing(path))
            (path / "config.json").write_text("{}")
            (path / "model.safetensors.index.json").write_text(
                '{"weight_map":{"w":"x.safetensors"}}'
            )
            self.assertTrue(launch.missing(path))
            (path / "x.safetensors").touch()
            self.assertFalse(launch.missing(path))

    def test_occupied_listener(self):
        with (
            ThreadingHTTPServer(("127.0.0.1", 0), Stub) as running,
            self.assertRaisesRegex(ValueError, "occupied"),
        ):
            launch.preflight([running.server_port])

    def test_collisions(self):
        for ports in ([1, 1], [0, 1], [65536]):
            with self.assertRaises(ValueError):
                launch.preflight(ports)


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.a = pool.Worker(10001, 0, "m", 2048)
        self.b = pool.Worker(10002, 1, "m", 2048)
        self.states = {self.a: "ready", self.b: "ready"}
        self.enterContext(
            patch.object(pool.Worker, "state", lambda worker: self.states[worker])
        )
        self.p = pool.Pool([self.a, self.b], timeout=0.03, waiting=1)

    def test_compatibility(self):
        with self.assertRaises(ValueError):
            pool.Pool([self.a, self.a])
        with self.assertRaises(ValueError):
            pool.Pool([self.a, pool.Worker(10002, 1, "m", 4096)])
        with self.assertRaises(ValueError):
            pool.token("short")

    def test_affinity_never_queues_behind_busy_gpu(self):
        with self.p.reserve(b"session") as w:
            self.p.remember(b"session", w)
        with self.p.reserve(b"session") as repeated:
            self.assertEqual(w, repeated)
            with self.p.reserve(b"session") as other:
                self.assertNotEqual(repeated, other)
                with self.assertRaises(pool.Busy), self.p.reserve():
                    self.fail()
        self.assertFalse(self.p.in_use)

    def test_selection(self):
        self.states[self.a] = "cold"
        with self.p.reserve() as w:
            self.assertEqual(w, self.b)
        self.states[self.b] = "offline"
        with self.p.reserve() as w:
            self.assertEqual(w, self.a)
        self.states[self.a] = "offline"
        with self.assertRaises(ConnectionError), self.p.reserve():
            self.fail()
        self.states[self.b] = "ready"
        with self.p.reserve() as w:
            self.assertEqual(w, self.b)

    def test_exception_releases_slot(self):
        with self.assertRaises(RuntimeError), self.p.reserve():
            raise RuntimeError()
        self.assertFalse(self.p.in_use)


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        response = {
            "/health": {
                "status": "ok",
                "service": "qalt-native",
                "loaded": True,
                "model": "m",
                "device": 0,
                "max_context": 2048,
            },
            "/metrics": {"engine": {"model": "m"}, "live": {"state": "idle"}},
            "/v1/models": {"data": [{"id": "m"}]},
        }[self.path]
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(response).encode())

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.server.headers_seen.append(self.headers)
        if self.server.drop:
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],"usage":{"completion_tokens":2}}\n\ndata: [DONE]\n\n'
        )


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.stack = self.enterContext(ExitStack())
        self.up = self.start(ThreadingHTTPServer(("127.0.0.1", 0), Stub))
        self.up.headers_seen = []
        self.up.drop = False
        self.key = secrets.token_urlsafe(32)
        p = pool.Pool([pool.Worker.discover(self.up.server_port)])
        self.gw = self.start(pool.Gateway(0, p, self.key))

    def start(self, server):
        self.stack.enter_context(server)
        thread = threading.Thread(
            target=server.serve_forever, args=(0.01,), daemon=True
        )
        thread.start()
        self.stack.callback(server.shutdown)
        return server

    def test_authorization_and_metrics(self):
        with self.assertRaises(ValueError):
            pool.get_json(self.gw.server_port, "/v1/models")
        info = pool.get_json(self.gw.server_port, "/v1/models", pool.token(self.key))
        self.assertEqual(info["data"][0]["available_slots"], 1)
        conn = http.client.HTTPConnection(*self.gw.server_address, timeout=3)
        self.addCleanup(conn.close)
        conn.request(
            "GET",
            "/health",
            headers={
                "Origin": "https://example.org",
                "Authorization": pool.token(self.key),
            },
        )
        self.assertEqual(conn.getresponse().status, 401)

    def test_forward_only_opaque_session_tag(self):
        import hashlib

        for label in ("one", "two", "one"):
            conn = http.client.HTTPConnection(*self.gw.server_address, timeout=4)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps(
                        {
                            "model": "m",
                            "messages": [{"role": "user", "content": "hello"}],
                        }
                    ),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": pool.token(self.key),
                        "X-QALT-Session": label,
                    },
                )
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                response.read()
            finally:
                conn.close()
            self.assertEqual(
                self.up.headers_seen[-1]["X-QALT-Session"],
                hashlib.sha256(label.encode()).hexdigest(),
            )

    def test_stream_and_report(self):
        result = speedcheck.measure(self.gw.server_port, "m", self.key)
        self.assertEqual(len(self.up.headers_seen), 5)
        self.assertTrue(all("Authorization" not in h for h in self.up.headers_seen))
        self.assertEqual(result["stops"], 4)
        self.assertEqual(result["rows"][0]["device"], "0")
        self.assertNotIn(self.key, json.dumps(result))
        self.assertNotIn(speedcheck.PROMPTS[0], json.dumps(result))

    def test_no_replay(self):
        self.up.drop = True
        with self.assertRaisesRegex(ValueError, "503"):
            speedcheck.probe(self.gw.server_port, "m", self.key, "test")
        self.assertEqual(len(self.up.headers_seen), 1)
        self.assertFalse(self.gw.pool.in_use)
