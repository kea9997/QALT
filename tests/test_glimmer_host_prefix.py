"""CPU checks for QALT host snapshots and adaptive verification."""

import ctypes as C
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

from glimmer.host_prefix import MAX_BYTES, EditCheckpoints, HostPrefix, enough_memory
from glimmer.nvfp4 import Engine, verify_width
from glimmer.nvfp4_chat import prepare_chat


class HostTests(unittest.TestCase):
    def test_width_policy(self):
        self.assertEqual(verify_width(503, 5, [1] * 6), 16)
        self.assertEqual(verify_width(50000, 400, [1] * 6), 16)
        self.assertEqual(verify_width(50000, 400, [3] * 6), 16)
        self.assertEqual(verify_width(50000, 400, [6] * 6), 16)
        self.assertEqual(verify_width(50000, 8, [6] * 6), 8)
        self.assertEqual(verify_width(50000, 12, [6] * 6), 12)

    def test_edit_rebuilds_draft_and_restores_wrapped_ring(self):
        e = self.e
        e.edit_cache = edits = EditCheckpoints()
        e.g.get.side_effect = lambda p, n, kind: Obj(nbytes=n, ptr=p.value)
        n = 4 * 4096 + 100
        edits.capture(e, n)
        self.assertEqual(len(edits.windows[n]), 2)
        self.assertEqual(edits.restore(e, self.tokens[: n + 2047]), (0, 0))
        wrong = list(self.tokens)
        wrong[n - 1] = -1
        self.assertEqual(edits.restore(e, wrong), (0, 0))
        wrong[n - 1] = n - 1
        wrong[n] = -1
        self.assertEqual(edits.restore(e, wrong), (n, 2047 * 1024))
        self.assertEqual(e.draft_floor, n)
        self.assertEqual(e.g.put.call_count, 2)
        e.clear_prefix()
        self.assertFalse(edits.windows)

    def test_edit_eviction(self):
        edits = EditCheckpoints()
        self.assertEqual(edits.plan(0, 8192, 4608), ())
        self.assertEqual(edits.plan(0, 100352, 4096), (98304, 86016, 36864))
        edits.windows = {k: [] for k in (8192, 16384, 24576)}
        edits.plan(16000, 17000, 4096)
        self.assertEqual(list(edits.windows), [8192])

    def test_edit_memory_bound_and_draft_change(self):
        e = self.e
        edits = EditCheckpoints()
        for n in (4096, 8192, 12288, 16384):
            edits.capture(e, n)
        self.assertEqual(sorted(edits.windows), [8192, 12288, 16384])
        with patch("glimmer.host_prefix.enough_memory", return_value=False):
            edits.capture(e, 17408)
        self.assertEqual(sorted(edits.windows), [8192, 12288, 16384])
        e.draft = object()
        self.assertEqual(edits.restore(e, self.tokens), (0, 0))
        e.g.put.assert_not_called()

    def setUp(self):
        self.mem = patch("glimmer.host_prefix.enough_memory", return_value=True)
        self.mem.start()
        self.addCleanup(self.mem.stop)
        e = self.e = Engine.__new__(Engine)
        e.host_prefix = HostPrefix()
        e.layers = [
            Obj(local=True, cap=4096, kv=C.c_void_p(1)),
            Obj(local=False, cap=262144, kv=C.c_void_p(1000)),
        ]
        e.draft = Obj(layers=[Obj(cap=4096, cache=C.c_void_p(2))])
        e.previous_draft = e.draft
        e.previous = self.tokens = tuple(range(20000))
        e.written, e.draft_floor = 20013, 17800
        e.g = Mock()
        e.g.get.side_effect = lambda p, n, kind: (p.value, n)

    def save(self):
        e = self.e
        prepare_chat(e, [4] * 64)
        count, action, size = e.host_prefix.swap(e, [4] * 64, 0)
        self.assertEqual((count, action, size), (0, "save", 4096 * 5120 + 20000 * 288))
        e._clear_active()

    def test_roundtrip(self):
        self.save()
        e = self.e
        hit, action, _ = e.host_prefix.swap(e, self.tokens + (7,), 0)
        self.assertEqual((hit, action, e.draft_floor), (20000, "restore", 17800))
        self.assertIsNone(e.host_prefix.saved)
        expected = [
            (1, 4096 * 1024),
            (1000, 20000 * 256),
            (1000 + 262144 * 256, 20000 * 32),
            (2, 4096 * 4096),
        ]
        self.assertEqual([c.args[0] for c in e.g.put.call_args_list], expected)
        self.assertTrue(
            all(c.args[1].value == c.args[0][0] for c in e.g.put.call_args_list)
        )
        e.g.sync.assert_called_once()

    def test_mismatch_and_coverage(self):
        self.save()
        e = self.e
        for pos in [0, 17500, 19846]:
            prompt = (*self.tokens[:pos], -1, *self.tokens[pos + 1 :])
            self.assertEqual(e.host_prefix.swap(e, prompt, 0), (0, None, 0))
        e.g.put.assert_not_called()
        self.assertEqual(e.host_prefix.swap(e, self.tokens, 19900), (19900, None, 0))
        self.assertEqual(e.host_prefix.swap(e, self.tokens, 0)[0], 19999)

    def test_draft_change(self):
        self.save()
        self.e.draft = None
        self.assertEqual(self.e.host_prefix.swap(self.e, self.tokens, 0), (0, None, 0))
        self.assertIsNone(self.e.host_prefix.saved)

    def test_reset(self):
        self.save()
        self.e.clear_prefix()
        self.assertIsNone(self.e.host_prefix.saved)
        self.assertEqual(self.e.host_prefix.swap(self.e, self.tokens, 0), (0, None, 0))

    def test_memory_failure(self):
        self.assertFalse(enough_memory(MAX_BYTES + 1))
        e = self.e
        e.g.get.side_effect = MemoryError()
        self.assertEqual(e.host_prefix.swap(e, [1], 0), (0, None, 0))
        self.assertIsNone(e.host_prefix.saved)
        self.assertEqual(e.previous, self.tokens)

    def test_skip_short_and_reused(self):
        e = self.e
        self.assertEqual(e.host_prefix.swap(e, self.tokens, 19999), (19999, None, 0))
        e.previous = self.tokens[:16000]
        self.assertEqual(e.host_prefix.swap(e, [4] * 64, 0), (0, None, 0))
        e.g.get.assert_not_called()

    def test_partial_upload_not_reusable(self):
        self.save()
        e = self.e
        e.previous = (7, 8, 9)
        e.g.put.side_effect = RuntimeError("driver error")
        with self.assertRaises(RuntimeError):
            e.host_prefix.swap(e, self.tokens, 0)
        self.assertEqual(e.previous, ())
        self.assertIsNone(e.host_prefix.saved)
