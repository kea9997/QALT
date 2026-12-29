import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from glimmer import sm86_kv as kv
from glimmer.host_prefix import frontier


class PolicyTests(unittest.TestCase):
    def test_pressure_and_hysteresis(self):
        def choose(n, current=65536, free=4 << 30, count=0):
            return kv.capacity(262144, n, current, free, count, 13312)

        self.assertEqual(choose(65537), 81920)
        self.assertEqual(choose(65537, free=0), 67584)
        self.assertEqual(choose(4132), 65536)
        self.assertEqual(choose(4132, count=3), 16384)
        self.assertEqual(choose(4132, free=0), 6144)
        self.assertEqual(choose(262144), 262144)
        with self.assertRaises(ValueError):
            choose(262145)

    def test_pressure_never_discards_a_live_prefix(self):
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch")
        stage = SimpleNamespace(
            dev=0,
            kv_mode="auto",
            ctx=262144,
            small_turns=0,
            global_cap=262144,
            global_pool=SimpleNamespace(nbytes=3328 << 20),
        )
        with (
            patch.object(torch.cuda, "mem_get_info", return_value=(0, 0)),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(kv, "bind") as bind,
        ):
            kv.reserve(stage, 1024, 12342)
            bind.assert_called_once_with(stage, 14336, 12342)
            with self.assertRaises(ValueError):
                kv.reserve(stage, 1024, 262145)

    def test_no_implicit_quantization(self):
        with patch.dict(os.environ, clear=False):
            os.environ.pop("QALT_SM86_KV", None)
            self.assertEqual(kv.mode(), "auto")
            os.environ["QALT_SM86_KV"] = "INT8"
            self.assertEqual(kv.mode(), "int8")
            os.environ["QALT_SM86_KV"] = "i4"
            with self.assertRaises(ValueError):
                kv.mode()

    def test_branch_match_and_draft_tail(self):
        previous = (1,) * 8200
        prompt = [1] * 8192 + [2] * 4096
        self.assertEqual(frontier(previous, prompt, 2048), 8192)
        self.assertEqual(frontier(previous, prompt[:10240], 2048), 6144)
        self.assertEqual(frontier(previous, prompt[:6144], 2048), 0)
        w = kv.Window(8192, [])
        self.assertTrue(w.matches(previous, prompt))
        self.assertFalse(w.matches(previous, prompt[:10240]))
        self.assertFalse(w.matches(previous[:8191], prompt))
        prompt[8191] = 7
        self.assertFalse(w.matches(previous, prompt))
        self.assertEqual(frontier(previous, prompt, 2048), 6144)

    def test_wrap_and_restore(self):
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch")
        buf = torch.arange(4096)
        layer = SimpleNamespace(window=2048, k=buf, v=buf.clone(), cap=4096)
        stage = SimpleNamespace(layers=[layer], dev=0)
        with patch.object(torch.cuda, "mem_get_info", return_value=(1 << 30, 2 << 30)):
            checkpoint = kv.checkpoint(stage, 5120)
        layer.k.fill_(-1)
        checkpoint.restore(stage)
        self.assertEqual(layer.k[1023].item(), 1023)
        self.assertEqual(layer.k[1024].item(), -1)
        self.assertEqual(layer.k[3072].item(), -1)
        self.assertEqual(layer.k[3073].item(), 3073)

    def test_resize_keeps_prefix_and_invalidates_graphs(self):
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch")
        for mode in ("int8", "auto"):
            layer = SimpleNamespace(window=0)
            local = SimpleNamespace(window=2048, k=torch.zeros(8), v=torch.zeros(8))
            stage = SimpleNamespace(
                kv_mode=mode,
                dev="cpu",
                layers=[local, layer],
                graphs={},
                kv_transfer=None,
            )
            kv.bind(stage, 4)
            layer.k.fill_(7)
            layer.v.fill_(11)
            stage.graphs[1] = object()
            kv.bind(stage, 16, 4)
            self.assertFalse(stage.graphs)
            self.assertTrue((layer.k[:4] == 7).all())
            self.assertTrue((layer.v[:4] == 11).all())
            self.assertEqual(
                stage.kv_caps.tolist(), [8, 8] if mode == "int8" else [8, 8, 16, 16]
            )
            self.assertEqual(layer.k.data_ptr(), stage.global_pool.data_ptr())
