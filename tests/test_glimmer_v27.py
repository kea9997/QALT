"""Regression tests for local usage, telemetry and managed installs."""

import hashlib
import io
import json
import os
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from glimmer import releases, soak
from glimmer.dashboard import Web
from glimmer.pair_decode import decode_group
from glimmer.performance import TokenUsage
from glimmer.sm120 import GPU


class V27Tests(unittest.TestCase):
    def test_old_history_untagged_and_unknown_sources(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "log.json"
            usage = TokenUsage("model", base)
            row = {
                "ts": time.time(),
                "prompt_tokens": 10,
                "cached_tokens": 3,
                "completion_tokens": 7,
            }
            usage.add(row)
            usage.flush()
            data = json.loads(usage.path.read_bytes())
            del data["clients"]
            usage.path.write_text(json.dumps(data))
            usage = TokenUsage("model", base)
            for tag in ("Hermes", "codex", "gemini", "unknown-private-label"):
                usage.add(dict(row, source=tag))
            usage.flush()
            self.assertNotIn(b"private", usage.path.read_bytes())
            snap = TokenUsage("model", base).snapshot()
            self.assertEqual(snap["month"]["prompt"], 50)
            for span in ("today", "week", "month", "total"):
                self.assertEqual(
                    set(snap["clients"][span]), {"hermes", "codex", "gemini", "api"}
                )
                self.assertEqual(snap["clients"][span]["hermes"]["cached"], 3)

    def test_worker_limits_and_test_traffic(self):
        from glimmer.launch import worker_options
        from glimmer.performance import Performance

        self.assertEqual(worker_options("int4", 24000)[-1], "1")
        self.assertEqual(worker_options("nvfp4", 22000)[-1], "2")
        self.assertEqual(worker_options("nvfp4", 23000)[-1], "4")
        perf = Performance("model")
        perf.add({"source": "soak"})
        self.assertFalse(perf.turns)
        self.assertEqual(perf.usage.snapshot()["total"]["count"], 0)

    def test_gpu_clock_units_and_reset(self):
        g = SimpleNamespace(phase_host=[1, 1000001, 3000001, 3500001], latest_phase={})
        GPU.publish_phase(g, "batch")
        self.assertEqual(
            g.latest_phase,
            {"mode": "batch", "draft_ms": 1, "verify_ms": 2, "kv_ms": 0.5},
        )
        GPU.publish_phase(g, "input")
        self.assertEqual(g.latest_phase, {"input_ms": 3.5})
        g.phase_host = [0] * 4
        GPU.publish_phase(g, "batch")
        self.assertEqual(g.latest_phase, {"input_ms": 3.5})

    def test_greedy_queue(self):
        args = ([0, 1, 2, 3], [128, 64, 128, 64], [1, 2, 3, 4], [0, 1, 0, 1])
        self.assertEqual(decode_group(*args)[0], [1, 3])
        self.assertEqual(
            decode_group(*args, throughput=True), ([0, 1, 2, 3], (4, 4, 4, 4))
        )

    def test_defer_live_requests_and_hot_cards(self):
        for s in (
            {"active": True, "lanes": []},
            {"active": False, "lanes": [], "gpu": {"temp_c": 84}},
        ):
            with patch.object(
                soak, "call", return_value=dict(engine={"state": "idle"}, **s)
            ) as call:
                self.assertEqual(soak.probe(2, 3, 0), {"result": "deferred"})
                call.assert_called_once()

    def test_remote_install_blocked(self):
        server = SimpleNamespace(server_port=8, dashboard=SimpleNamespace(port=9))
        web = SimpleNamespace(server=server, reply=lambda code, data: code)
        self.assertEqual(Web.releases(web, {"action": "install"}), 403)


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        ctx = patch.object(releases, "STORE", Path(d.name).resolve() / "store")
        ctx.start()
        self.addCleanup(ctx.stop)

    @staticmethod
    def kit(path="src/chat.html"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for name, data in (
                ("glimmer/launch.py", "pass"),
                ("glimmer/__init__.py", '__version__ = "9.1.0"'),
                (path, "html"),
            ):
                z.writestr("QALT-v9.1.0/" + name, data)
        return buf.getvalue()

    def test_reject_untrusted_kit(self):
        with self.assertRaises(ValueError):
            releases.stage("v9.1.0", self.kit(), "wrong")
        for path in ("../escape", "CON/out", "C:/dest", "a/./b", "a\\b", "a /x"):
            data = self.kit(path)
            with self.assertRaises(ValueError):
                releases.stage("v9.1.0", data, hashlib.sha256(data).hexdigest())
        self.assertEqual(releases.state()["active"], "original")

    def test_stable_supersedes_same_version_preview(self):
        with patch.object(
            releases, "latest", return_value=("v2.7.0", "kit.zip", "digest")
        ):
            with patch.object(releases, "__version__", "2.7.0.dev0"):
                self.assertTrue(releases.manage("check")["upgrade"])
            with patch.object(releases, "__version__", "2.7.0"):
                self.assertFalse(releases.manage("check")["upgrade"])

    def test_rollback_and_reselect(self):
        blob = self.kit()
        digest = hashlib.sha256(blob).hexdigest()
        with (
            patch.dict(os.environ, QALT_MANAGED="1"),
            patch.object(releases.sys, "platform", "win32"),
            patch.object(
                releases, "latest", return_value=("v9.1.0", "kit.zip", digest)
            ),
            patch.object(releases, "download", return_value=blob),
        ):
            with self.assertRaises(ValueError):
                releases.manage("install", "v8.1.0")
            self.assertEqual(releases.manage("install", "v9.1.0")["active"], "v9.1.0")
            self.assertEqual(
                releases.manage("rollback", "original")["active"], "original"
            )
            self.assertEqual(releases.manage("rollback", "v9.1.0")["active"], "v9.1.0")
