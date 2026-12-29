"""Unit tests for warm sleep, persistent HostPrefix, and smart auto-unload."""

import ctypes as C
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import numpy as np

from glimmer.dashboard import Dashboard
from glimmer.host_prefix import HostPrefix
from glimmer.local_api import (
    ASSISTANT,
    DEFAULT,
    MODEL,
    Handler,
    LocalServer,
    Runtime,
    resolve_assistant,
)
from glimmer.nvfp4 import Engine
from glimmer.smart_unload import (
    ProbeState,
    SmartUnloadConfig,
    SmartUnloadMonitor,
    parse_preempt_apps,
)
from glimmer.warm_sleep import WarmConfig, WarmSnapshot, _pack_slabs_tight


def _fake_engine(kv_local_ptr=100, kv_global_ptr=2000, draft_ptr=5000, tokens=None):
    e = Engine.__new__(Engine)
    e.layers = [
        Obj(local=True, cap=4096, kv=C.c_void_p(kv_local_ptr)),
        Obj(local=False, cap=262144, kv=C.c_void_p(kv_global_ptr)),
    ]
    e.draft = Obj(layers=[Obj(cap=4096, cache=C.c_void_p(draft_ptr))])
    e.previous_draft = e.draft
    e.previous = tuple(range(2048)) if tokens is None else tuple(tokens)
    e.written = len(e.previous) + 4
    e.draft_floor = 0
    e.edit_cache = None
    e.host_prefix = None
    e.g = Mock()
    e.g.free_memory.return_value = 2000 << 20
    e.g.get.side_effect = lambda p, n, kind: np.full(n, p.value & 0xFF, dtype=np.uint8)
    return e


class PersistentHostPrefixTests(unittest.TestCase):
    def setUp(self):
        self.mem = patch("glimmer.host_prefix.enough_memory", return_value=True)
        self.mem.start()
        self.addCleanup(self.mem.stop)

    def test_sleep_prefix_restores_across_new_engine_pointers(self):
        hp = HostPrefix()
        e1 = _fake_engine(100, 2000, 5000, tokens=range(2048))
        saved = hp.archive_for_sleep(e1)
        self.assertGreater(saved, 0)
        self.assertTrue(hp.saved.from_sleep)

        # Fresh engine after warm wake has completely different CUDA addresses.
        e2 = _fake_engine(9100, 92000, 95000, tokens=())
        hit, action, size = hp.swap(e2, tuple(range(2048)) + (999,), 0)
        self.assertEqual(action, "restore")
        self.assertEqual(hit, 2048)
        self.assertEqual(size, saved)
        put_ptrs = [call.args[1].value for call in e2.g.put.call_args_list]
        self.assertEqual(
            put_ptrs,
            [9100, 92000, 92000 + 262144 * 256, 95000],
        )

    def test_layout_mismatch_drops_slot(self):
        hp = HostPrefix()
        e1 = _fake_engine(100, 2000, 5000, tokens=range(2048))
        self.assertGreater(hp.archive_for_sleep(e1), 0)

        e2 = _fake_engine(100, 2000, 5000, tokens=())
        e2.layers[1].cap = 131072
        self.assertEqual(hp.swap(e2, tuple(range(2048)) + (7,), 0), (0, None, 0))
        self.assertIsNone(hp.saved)
        e2.g.put.assert_not_called()

    def test_byte_size_mismatch_skips_upload(self):
        hp = HostPrefix()
        e1 = _fake_engine(100, 2000, 5000, tokens=range(2048))
        self.assertGreater(hp.archive_for_sleep(e1), 0)
        hp.saved.blocks[0] = np.zeros(16, dtype=np.uint8)

        e2 = _fake_engine(100, 2000, 5000, tokens=())
        self.assertEqual(hp.swap(e2, tuple(range(2048)) + (7,), 0), (0, None, 0))
        e2.g.put.assert_not_called()


class SmartUnloadTests(unittest.TestCase):
    def make_monitor(self, **overrides):
        cfg = SmartUnloadConfig(enabled=True, **overrides)
        return SmartUnloadMonitor(cfg)

    def test_parse_preempt_apps(self):
        apps = parse_preempt_apps(r" C:\Games\Cyberpunk2077.EXE , blender.exe , ")
        self.assertEqual(apps, frozenset({"cyberpunk2077.exe", "blender.exe"}))

    def test_cuda_compute_urgent_cold_vs_warm(self):
        m = self.make_monitor()
        st = ProbeState(compute_app="python.exe")
        # Protected during very short grace window.
        self.assertEqual(
            m.evaluate(
                loaded=True,
                idle_seconds=1.0,
                has_warm_snapshot=False,
                warm_sleep_seconds=0.0,
                state=st,
            ),
            (None, None),
        )
        # Without warm snapshot -> instant cold unload (no RAM copy delay).
        self.assertEqual(
            m.evaluate(
                loaded=True,
                idle_seconds=3.0,
                has_warm_snapshot=False,
                warm_sleep_seconds=0.0,
                state=st,
            ),
            ("cold_unload", "cuda_compute:python.exe"),
        )
        # With warm snapshot already cached -> instant sleep.
        self.assertEqual(
            m.evaluate(
                loaded=True,
                idle_seconds=3.0,
                has_warm_snapshot=True,
                warm_sleep_seconds=0.0,
                state=st,
            ),
            ("sleep", "cuda_compute:python.exe"),
        )

    def test_fullscreen_and_graphics_confirmation(self):
        m = self.make_monitor(min_idle_s=10.0)
        # Active turn protected during grace window.
        fs = ProbeState(fullscreen_game=True)
        self.assertEqual(
            m.evaluate(
                loaded=True,
                idle_seconds=5.0,
                has_warm_snapshot=False,
                warm_sleep_seconds=0.0,
                state=fs,
            ),
            (None, None),
        )
        self.assertEqual(
            m.evaluate(
                loaded=True,
                idle_seconds=12.0,
                has_warm_snapshot=False,
                warm_sleep_seconds=0.0,
                state=fs,
            ),
            ("sleep", "fullscreen_game"),
        )
        # Single poll of graphics app does not trigger; 2 consecutive polls do.
        gfx1 = ProbeState(graphics_app="blender.exe", graphics_streak=1)
        self.assertEqual(
            m.evaluate(
                loaded=True,
                idle_seconds=20.0,
                has_warm_snapshot=False,
                warm_sleep_seconds=0.0,
                state=gfx1,
            ),
            (None, None),
        )
        gfx2 = ProbeState(graphics_app="blender.exe", graphics_streak=2)
        self.assertEqual(
            m.evaluate(
                loaded=True,
                idle_seconds=20.0,
                has_warm_snapshot=False,
                warm_sleep_seconds=0.0,
                state=gfx2,
            ),
            ("sleep", "gpu_app:blender.exe"),
        )

    def test_vram_pressure_avoids_self_trigger(self):
        m = self.make_monitor(min_idle_s=10.0)
        # Near loaded baseline free VRAM (1800 MiB) -> no trigger.
        near = ProbeState(free_vram_mib=1700, other_gpu_proc=True, vram_low_streak=3)
        self.assertEqual(
            m.evaluate(
                loaded=True,
                idle_seconds=20.0,
                has_warm_snapshot=False,
                warm_sleep_seconds=0.0,
                loaded_free_mib=1800,
                state=near,
            ),
            (None, None),
        )
        # Drops below threshold with another GPU process -> sleep.
        low = ProbeState(free_vram_mib=600, other_gpu_proc=True, vram_low_streak=2)
        self.assertEqual(
            m.evaluate(
                loaded=True,
                idle_seconds=20.0,
                has_warm_snapshot=False,
                warm_sleep_seconds=0.0,
                loaded_free_mib=1800,
                state=low,
            ),
            ("sleep", "vram_pressure"),
        )
        # No other GPU process -> no trigger.
        solo = ProbeState(free_vram_mib=600, other_gpu_proc=False, vram_low_streak=5)
        self.assertEqual(
            m.evaluate(
                loaded=True,
                idle_seconds=20.0,
                has_warm_snapshot=False,
                warm_sleep_seconds=0.0,
                loaded_free_mib=1800,
                state=solo,
            ),
            (None, None),
        )

    def test_battery_ram_pressure_and_cold_idle(self):
        m = self.make_monitor(
            battery_idle_s=30.0, cold_idle_s=3600.0, ram_floor_mib=8192
        )
        bat = ProbeState(on_battery=True)
        self.assertEqual(
            m.evaluate(
                loaded=True,
                idle_seconds=20.0,
                has_warm_snapshot=False,
                warm_sleep_seconds=0.0,
                state=bat,
            ),
            (None, None),
        )
        self.assertEqual(
            m.evaluate(
                loaded=True,
                idle_seconds=31.0,
                has_warm_snapshot=False,
                warm_sleep_seconds=0.0,
                state=bat,
            ),
            ("sleep", "battery_power"),
        )
        ram_low = ProbeState(avail_ram_mib=4096)
        self.assertEqual(
            m.evaluate(
                loaded=False,
                idle_seconds=0.0,
                has_warm_snapshot=True,
                warm_sleep_seconds=10.0,
                state=ram_low,
            ),
            ("drop_warm", "ram_pressure"),
        )
        ok_ram = ProbeState(avail_ram_mib=32768)
        self.assertEqual(
            m.evaluate(
                loaded=False,
                idle_seconds=0.0,
                has_warm_snapshot=True,
                warm_sleep_seconds=3601.0,
                state=ok_ram,
            ),
            ("drop_warm", "cold_idle"),
        )


class WarmSlabAndRuntimeTests(unittest.TestCase):
    def test_pack_slabs_tight(self):
        entries, sizes = _pack_slabs_tight(
            [("a", 60), ("b", 60), ("c", 150), ("d", 10)], slab_bytes=100
        )
        self.assertEqual(entries["a"], (0, 0, 60))
        self.assertEqual(entries["b"], (1, 0, 60))
        self.assertEqual(entries["c"], (2, 0, 150))
        self.assertEqual(entries["d"], (3, 0, 10))
        self.assertEqual(sizes, [60, 60, 150, 10])

    def test_runtime_sleep_preserves_host_prefix_and_warm_snapshot(self):
        cfg = WarmConfig(
            model_path=str(DEFAULT.resolve()),
            ctx=262144,
            chunk=4608,
            has_lt=True,
            has_draft=True,
            has_draft_head=True,
            grouped=True,
            residual_draft=True,
            native_attention=True,
            v160_attention=False,
        )
        fake_snap = WarmSnapshot(
            cfg, {}, None, {"x": (0, 0, 4)}, [np.zeros(4, np.uint8)], 4
        )
        with (
            patch("glimmer.local_api.TextTokenizer"),
            patch("glimmer.host_prefix.enough_memory", return_value=True),
            patch("glimmer.local_api.WarmSnapshot.capture", return_value=fake_snap),
            patch(
                "glimmer.local_api.Engine",
                side_effect=lambda *a, **kw: _fake_engine(100, 2000, 5000, range(2048)),
            ),
            patch("glimmer.local_api.available_ram_mib", return_value=32768),
        ):
            rt = Runtime(262144, 0, warm_sleep=True)
            with LocalServer(("127.0.0.1", 0), Handler) as api:
                api.runtime = rt
                board = api.dashboard = Dashboard(rt, MODEL, DEFAULT, Handler, 0, None)
                self.addCleanup(board.servers[0].server_close)
                rt.load()
                self.assertIsNotNone(rt._host_prefix)
                rt.sleep(reason="fullscreen_game")
                self.assertIsNone(rt.engine)
                self.assertIs(rt.warm_snapshot, fake_snap)
                self.assertIsNotNone(rt._host_prefix.saved)
                snap = board.telemetry.snapshot()
                self.assertTrue(snap["engine"]["warm_sleep"])
                self.assertEqual(
                    snap["engine"]["last_unload_reason"], "fullscreen_game"
                )
                # Manual cold unload frees warm snapshot.
                rt.unload(cold=True, reason="manual")
                self.assertIsNone(rt.warm_snapshot)
                self.assertIsNone(rt._host_prefix.saved)
                self.assertEqual(rt._host_prefix.used_bytes, 0)
                self.assertFalse(board.telemetry.snapshot()["engine"]["warm_sleep"])
                # Always-loaded (--idle 0) does not auto-sleep on elapsed time.
                rt.load()
                rt.last = -10000
                api.service_actions()
                self.assertIsNotNone(rt.engine)
                rt.unload(cold=True, reason="shutdown")
                self.assertIsNone(rt._host_prefix.saved)

    def test_assistant_override_priority_and_forwarding(self):
        env_path = Path("env-assistant")
        cli_path = Path("cli-assistant")
        with patch.dict("os.environ", {}, clear=False):
            with patch("os.environ.get", return_value=""):
                self.assertEqual(resolve_assistant(None), Path(ASSISTANT))
            with patch.dict("os.environ", {"QALT_ASSISTANT": str(env_path)}):
                self.assertEqual(resolve_assistant(None), env_path)
                self.assertEqual(resolve_assistant(cli_path), cli_path)
        seen = {}

        def fake_engine(model, ctx, chunk, graphs, assistant, **kw):
            seen["assistant"] = assistant
            return _fake_engine(100, 2000, 5000, ())

        with (
            patch("glimmer.local_api.TextTokenizer"),
            patch("glimmer.local_api.Engine", side_effect=fake_engine),
        ):
            rt = Runtime(262144, 0, assistant=cli_path)
            rt.load()
        self.assertEqual(seen["assistant"], cli_path)


if __name__ == "__main__":
    unittest.main()
