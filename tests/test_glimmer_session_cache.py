"""CPU-only tests of session isolation on a reused NVFP4 lane."""

import ctypes as C
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

from glimmer.host_prefix import EditCheckpoints, HostPrefix
from glimmer.nvfp4 import Engine


class SessionCacheTests(unittest.TestCase):
    def setUp(self):
        mem = patch("glimmer.host_prefix.enough_memory", return_value=True)
        mem.start()
        self.addCleanup(mem.stop)
        self.host = HostPrefix(128 << 20)
        self.e = self.lane()

    def lane(self):
        e = Engine.__new__(Engine)
        e.ctx = 65536
        e.host_prefix = self.host
        e.layers = [
            Obj(local=True, cap=4096, kv=C.c_void_p(1)),
            Obj(local=False, cap=65536, kv=C.c_void_p(10)),
        ]
        e.draft = Obj(layers=[Obj(cap=4096, cache=C.c_void_p(100))])
        e.g = Mock()
        e.g.get.side_effect = lambda p, n, dtype: Obj(nbytes=n, marker=e.marker)
        e.edit_cache = EditCheckpoints()
        e.block_kv = Mock()
        e._clear_active()
        return e

    def publish(self, marker, count=2048):
        e = self.e
        e.marker = marker
        e.previous = tuple(range(count))
        e.previous_draft = e.draft
        e.written = count + 15
        e.draft_floor = max(0, count - 2048)
        e.bounds_end = count // 64
        return e.previous + (-1,)

    def test_identical_prompts_are_isolated_and_resume_only_their_own_kv(self):
        e = self.e
        e.select_session("alpha")
        prompt = self.publish(11)
        e.edit_cache.windows[1024] = []
        e.block_kv.reset_mock()
        e.select_session("alpha")
        self.assertEqual(e.prefix_length(prompt), 2048)
        e.g.get.assert_not_called()
        e.block_kv.clear.assert_not_called()
        self.assertTrue(e.edit_cache.windows)
        e.select_session("beta")
        e.block_kv.clear.assert_called_once()
        self.assertFalse(e.edit_cache.windows)
        self.assertEqual((e.bounds_end, e.written, e.prefix_length(prompt)), (0, 0, 0))
        self.assertEqual(self.host.swap(e, prompt, 0), (0, None, 0))
        e.g.put.assert_not_called()
        self.publish(22)
        e.select_session("")
        self.assertTrue(e.matches_session(""))
        self.assertFalse(e.matches_session("alpha"))
        self.assertFalse(e.matches_session("beta"))
        self.assertEqual(e.prefix_length(prompt), 0)
        self.assertEqual(self.host.swap(e, prompt, 0), (0, None, 0))
        self.assertEqual(len(self.host.slots), 2)
        for session, marker in (("alpha", 11), ("beta", 22)):
            e.select_session(session)
            e.g.put.reset_mock()
            self.assertEqual(self.host.swap(e, prompt, 0)[:2], (2048, "restore"))
            self.assertEqual(
                {c.args[0].marker for c in e.g.put.call_args_list}, {marker}
            )
        self.assertEqual(self.host.used_bytes, 0)

    def test_sleep_wake_preserves_opaque_key_and_clear_removes_all(self):
        e = self.e
        label = "private-label-한글"
        e.select_session(label)
        prompt = self.publish(7)
        self.assertGreater(self.host.archive_for_sleep(e), 0)
        self.assertIsInstance(self.host.saved.session_key, bytes)
        self.assertNotIn(label, repr(self.host.saved))
        e.host_prefix = None
        e.clear_prefix()
        other = self.lane()
        for session in ("", "unrelated"):
            other.select_session(session)
            self.assertEqual(self.host.swap(other, prompt, 0), (0, None, 0))
        other.g.put.assert_not_called()
        other.select_session(label)
        self.assertEqual(self.host.swap(other, prompt, 0)[:2], (2048, "restore"))
        self.e = other
        self.publish(9)
        other.select_session("next")
        self.assertTrue(self.host.slots)
        other.clear_prefix()
        self.assertFalse(other._session_key)
        self.assertFalse(self.host.slots)
        self.assertEqual(self.host.used_bytes, 0)

    def test_archive_copies_only_committed_rows_including_wrapped_draft(self):
        e = self.e
        e.select_session("one")
        prompt = self.publish(7, count=5000)
        e.select_session("two")
        expected = [
            (1, 4096 * 1024),
            (10, 5000 * 256),
            (10 + 65536 * 256, 5000 * 32),
            (100 + 2952 * 4096, 1144 * 4096),
            (100, 904 * 4096),
        ]
        self.assertEqual(
            [(c.args[0].value, c.args[1]) for c in e.g.get.call_args_list], expected
        )
        e.select_session("one")
        self.assertEqual(self.host.swap(e, prompt, 0)[:2], (5000, "restore"))
        self.assertEqual(
            [(c.args[1].value, c.args[0].nbytes) for c in e.g.put.call_args_list],
            expected,
        )

    def test_short_tagged_snapshots_share_one_lru_budget(self):
        e = self.e
        e.select_session("one")
        self.publish(1, 2047)
        e.select_session("two")
        e.g.get.assert_not_called()
        self.publish(2)
        e.select_session("three")
        size = 2048 * (1024 + 288 + 4096)
        self.assertEqual(self.host.used_bytes, size)
        self.host.budget_bytes = size
        prompt = self.publish(3)
        e.select_session("four")
        self.assertEqual(self.host.used_bytes, size)
        self.assertEqual(len(self.host.slots), 1)
        e.select_session("two")
        self.assertEqual(self.host.swap(e, prompt, 0), (0, None, 0))

    def test_trimmed_pages_are_never_read_or_reused(self):
        e = self.e
        e.select_session("one")
        e.paged_kv = Obj(capacity=0)
        prompt = self.publish(1)
        e.select_session("one")
        self.assertEqual(e.prefix_length(prompt), 0)
        self.publish(2)
        e.select_session("two")
        e.paged_kv.capacity = 4096
        e.rings = Obj(mapped_bytes=0)
        self.publish(3)
        e.select_session("three")
        self.assertFalse(self.host.slots)
        e.g.get.assert_not_called()

    def test_trimmed_ring_defers_restore_until_slot_is_mapped(self):
        e = self.e
        e.select_session("one")
        prompt = self.publish(1)
        e.select_session("two")
        e.select_session("one")
        e.rings = Obj(mapped_bytes=0)
        self.assertEqual(self.host.swap(e, prompt, 0), (0, None, 0))
        self.assertTrue(self.host.slots)
        e.g.put.assert_not_called()
        e.rings.mapped_bytes = 4096 * 5120
        self.assertEqual(self.host.swap(e, prompt, 0)[:2], (2048, "restore"))

    def test_global_clear_also_invalidates_cached_peers(self):
        primary = self.e
        peer = self.e = self.lane()
        peer.host_prefix = None
        primary.pair_decoder = Obj(slots=(primary, peer))
        peer.select_session("one")
        prompt = self.publish(5)
        self.assertEqual(peer.prefix_length(prompt), 2048)
        primary.clear_prefix()
        self.assertTrue(peer.matches_session(""))
        self.assertEqual(peer.prefix_length(prompt), 0)

    def test_legacy_traffic_and_disabled_host_cache(self):
        e = self.e
        prompt = self.publish(1)
        e.select_session("")
        self.assertEqual(e.prefix_length(prompt), 2048)
        e.select_session("one")
        self.assertFalse(self.host.slots)
        e.host_prefix = None
        self.publish(2)
        e.select_session("two")
        self.assertEqual(e.prefix_length(prompt), 0)
        e.g.get.assert_not_called()

    def test_shorter_peer_context_skips_oversized_snapshot(self):
        e = self.e
        e.select_session("one")
        self.publish(1, 5000)
        e.select_session("two")
        e.ctx = 4096
        e.select_session("one")
        e.paged_kv = Mock()
        self.assertTrue(e.matches_session("one"))
        self.assertEqual(self.host.swap(e, tuple(range(4096)), 0), (0, None, 0))
        e.paged_kv.ensure.assert_not_called()
        e.g.put.assert_not_called()
