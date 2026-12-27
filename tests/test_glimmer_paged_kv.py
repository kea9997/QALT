"""Validate CUDA VMM layout and failure paths with a strict CPU-only driver."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from glimmer.host_prefix import HostPrefix, Snapshot, layout_signature, regions
from glimmer.paged_kv import PagedKV, RingArena
from glimmer.sm120 import GPU, P

PAGE = 2 << 20
BASE = 1 << 38


class Driver:
    def __init__(self):
        self.reserved = 0
        self.live = set()
        self.sizes = {}
        self.physical = {}
        self.accessible = set()
        self.count = 0
        self.fail = (None, 0)
        self.supported = True

    def cuDeviceGetAttribute(self, out, attr, device):
        assert (attr, device) == (102, 0)
        out._obj.value = int(self.supported)
        return 0

    def cuMemGetAllocationGranularity(self, out, prop, kind):
        assert prop._obj.location.id == 0 and kind == 0
        out._obj.value = PAGE
        return 0

    def cuMemAddressReserve(self, out, size, alignment, hint, flags):
        assert alignment.value == PAGE and size.value % PAGE == 0
        out._obj.value = BASE
        self.reserved = size.value
        return 0

    def cuMemCreate(self, handle, size, prop, flags):
        assert size.value > 0 and size.value % PAGE == 0
        self.count += 1
        if self.fail == ("create", self.count):
            return 2
        handle._obj.value = self.count
        self.live.add(self.count)
        self.sizes[self.count] = size.value
        return 0

    def cuMemMap(self, addr, size, offset, handle, flags):
        assert handle.value in self.live and size.value == self.sizes[handle.value]
        assert BASE <= addr.value and addr.value + size.value <= BASE + self.reserved
        assert addr.value % PAGE == 0 and offset.value == 0
        if self.fail == ("map", self.count):
            return 1
        for page in range(addr.value, addr.value + size.value, PAGE):
            assert page not in self.physical
            self.physical[page] = handle.value
        return 0

    def cuMemSetAccess(self, addr, size, desc, count):
        assert desc._obj.flags == 3 and count.value == 1
        if self.fail == ("access", len(self.accessible)):
            return 1
        for page in range(addr.value, addr.value + size.value, PAGE):
            assert page in self.physical
            self.accessible.add(page)
        return 0

    def cuMemRelease(self, handle):
        self.live.remove(handle.value)
        return 0

    def cuMemUnmap(self, addr, size):
        handle = self.physical[addr.value]
        assert size.value == self.sizes[handle]
        for page in range(addr.value, addr.value + size.value, PAGE):
            assert self.physical[page] == handle
            del self.physical[page]
            self.accessible.discard(page)
        return 0

    def cuMemAddressFree(self, ptr, size):
        assert ptr.value == BASE and size.value == self.reserved
        assert not self.live and not self.physical and not self.accessible
        self.reserved = 0
        return 0


class PagedKVTests(unittest.TestCase):
    def setUp(self):
        self.d = Driver()
        self.g = SimpleNamespace(d=self.d, allocated=1234, sync=Mock())

    def arena(self, ctx=262144):
        arena = PagedKV(self.g, ctx)
        self.addCleanup(arena.close)
        return arena

    def test_lazy_global_planes_and_stable_pointers(self):
        a = self.arena()
        self.assertEqual(a.page_bytes, PAGE)
        self.assertEqual(len(a.ptrs), 13)
        ptrs = [p.value for p in a.ptrs]
        self.assertEqual(a.mapped_bytes, 0)
        self.assertEqual(a.capacity, 0)
        self.assertEqual(a.bytes_for(0), 0)
        self.assertEqual(a.bytes_for(8192), 13 * 2 * PAGE)
        self.assertEqual(a.bytes_for(8193), 13 * 3 * PAGE)
        self.assertEqual(a.bytes_for(65537), 13 * 11 * PAGE)
        self.assertEqual(a.bytes_for(a.ctx), 13 * a.ctx * 288)
        a.ensure(8192)
        self.assertEqual(a.capacity, 8192)
        expected = {base + offset for base in ptrs for offset in (0, 256 * a.ctx)}
        self.assertEqual(self.d.accessible, expected)
        a.ensure(8193)
        self.assertEqual(a.capacity, 16384)
        a.ensure(5)
        self.assertEqual(a.capacity, 16384)
        self.g.sync.assert_not_called()
        a.ensure(1, shrink=True)
        self.g.sync.assert_called_once()
        self.assertEqual(self.d.accessible, expected)
        self.assertEqual([p.value for p in a.ptrs], ptrs)
        a.ensure(0, shrink=True)
        self.assertEqual(self.d.accessible, set())
        self.assertEqual(self.g.allocated, 1234)
        self.assertTrue(self.d.reserved)
        a.close()
        self.assertEqual(self.d.reserved, 0)
        with self.assertRaises(RuntimeError):
            a.ensure(1)

    def test_unaligned_context_and_shared_data_scale_page(self):
        for ctx in (4096, 8193, 16123, 65535, 65536, 131075):
            with self.subTest(ctx=ctx):
                a = self.arena(ctx)
                for n in (1, 4096, ctx - 15, ctx, 16, 0):
                    a.ensure(n, shrink=True)
                    expected = set()
                    if n:
                        for ptr in a.ptrs:
                            for first, end in (
                                (0, n * 256),
                                (ctx * 256, ctx * 256 + n * 32),
                            ):
                                expected.update(
                                    ptr.value + i * PAGE
                                    for i in range(first // PAGE, (end - 1) // PAGE + 1)
                                )
                    self.assertEqual(self.d.accessible, expected)
                    self.assertEqual(a.mapped_bytes, a.bytes_for(n))
                    self.assertEqual(self.g.allocated, 1234 + len(expected) * PAGE)
                    self.assertGreaterEqual(a.capacity, n)
                    self.assertLessEqual(a.capacity, ctx)
                    self.assertEqual(a.bytes_for(a.capacity), a.mapped_bytes)
                    if a.capacity < ctx:
                        self.assertGreater(a.bytes_for(a.capacity + 1), a.mapped_bytes)
                a.close()

    def test_partial_growth_rolls_back_and_retry_preserves_prefix(self):
        for op in ("create", "map", "access"):
            with self.subTest(op=op):
                a = self.arena()
                a.ensure(1)
                original = self.d.physical.copy()
                self.d.fail = (
                    op,
                    len(self.d.accessible) + 2 if op == "access" else self.d.count + 3,
                )
                with self.assertRaises(MemoryError if op == "create" else RuntimeError):
                    a.ensure(16384)
                self.assertEqual(self.d.live, set())
                self.assertEqual(self.d.physical, original)
                self.assertEqual(self.d.accessible, set(original))
                self.assertEqual(a.capacity, 8192)
                self.assertEqual(self.g.allocated, 1234 + a.bytes_for(1))
                self.d.fail = (None, 0)
                a.ensure(16384)
                self.assertEqual(a.capacity, 16384)
                a.close()
                self.assertEqual(self.g.allocated, 1234)

    def test_invalid_ranges_are_rejected_before_allocating(self):
        with self.assertRaises(ValueError):
            self.arena(0)
        self.d.supported = False
        with self.assertRaises(RuntimeError):
            self.arena()
        self.assertEqual(self.d.reserved, 0)
        self.d.supported = True
        a = self.arena()
        for n in (-1, a.ctx + 1):
            with self.assertRaises(ValueError):
                a.ensure(n)
        self.assertFalse(self.d.physical)

    def test_ring_slot_is_one_lazy_allocation_and_remaps_at_same_address(self):
        self.g.kv_arenas = []
        with self.assertRaises(ValueError):
            GPU.reserve_rings(self.g, 0)
        self.assertFalse(self.g.kv_arenas)
        ring = GPU.reserve_rings(self.g, 2 * PAGE + 1)
        self.addCleanup(ring.close)
        self.assertEqual(self.g.kv_arenas, [ring])
        self.assertEqual(ring.bytes_for(), 3 * PAGE)
        self.assertEqual(ring.mapped_bytes, 0)
        self.assertEqual(ring.ptr.value, BASE)
        self.assertFalse(self.d.physical)
        ring.map()
        ring.map()
        self.assertEqual(self.d.count, 1)
        self.assertEqual(ring.mapped_bytes, 3 * PAGE)
        self.assertEqual(self.g.allocated, 1234 + ring.bytes_for())
        self.assertEqual(self.d.accessible, {BASE, BASE + PAGE, BASE + 2 * PAGE})
        self.g.sync.assert_not_called()
        ring.trim()
        ring.trim()
        self.g.sync.assert_called_once()
        self.assertEqual(ring.ptr.value, BASE)
        self.assertEqual(self.d.reserved, 3 * PAGE)
        self.assertEqual(ring.mapped_bytes, 0)
        self.assertEqual(self.g.allocated, 1234)
        ring.map()
        self.assertEqual(ring.ptr.value, BASE)
        self.assertEqual(self.d.count, 2)
        ring.close()
        self.assertEqual(self.g.sync.call_count, 2)
        self.assertEqual(self.g.allocated, 1234)
        self.assertEqual(self.d.reserved, 0)
        self.assertIsNone(ring.ptr.value)
        with self.assertRaises(RuntimeError):
            ring.map()

    def test_ring_mapping_failure_keeps_the_slot_reusable(self):
        for op in ("create", "map", "access"):
            with self.subTest(op=op):
                ring = RingArena(self.g, 8 * PAGE)
                self.addCleanup(ring.close)
                self.d.fail = (op, 0 if op == "access" else self.d.count + 1)
                with self.assertRaises(MemoryError if op == "create" else RuntimeError):
                    ring.map()
                self.assertFalse(self.d.live or self.d.physical or self.d.accessible)
                self.assertEqual(ring.mapped_bytes, 0)
                self.assertEqual(self.g.allocated, 1234)
                self.d.fail = (None, 0)
                ring.map()
                self.assertEqual(ring.mapped_bytes, 8 * PAGE)
                ring.close()

    def test_host_restore_oom_retains_both_prefixes_and_edit_windows(self):
        arena = self.arena()
        arena.ensure(16384)
        host = HostPrefix()
        self.g.put = Mock()
        engine = SimpleNamespace(
            g=self.g,
            layers=[
                SimpleNamespace(local=True, cap=4096, kv=P(1)),
                SimpleNamespace(local=False, cap=arena.ctx, kv=arena.ptrs[0]),
            ],
            draft=None,
            paged_kv=arena,
            edit_cache=SimpleNamespace(windows={8192: []}),
            _clear_active=Mock(),
        )
        tokens = tuple(range(18000))
        blocks = [SimpleNamespace(nbytes=n) for _, n in regions(engine, len(tokens))]
        saved = Snapshot(
            tokens,
            len(tokens),
            0,
            layout_signature(engine),
            blocks,
            sum(block.nbytes for block in blocks),
        )
        host.saved = saved
        prompt = tokens[:16384] + (-1,)
        self.d.fail = ("create", self.d.count + 2)
        self.assertEqual(host.swap(engine, prompt, 8192), (8192, None, 0))
        self.assertIs(host.saved, saved)
        self.assertEqual(host.used_bytes, saved.size)
        self.assertEqual(arena.capacity, 16384)
        self.assertEqual(engine.edit_cache.windows, {8192: []})
        engine._clear_active.assert_not_called()
        self.g.put.assert_not_called()
        self.d.fail = (None, 0)
        self.assertEqual(
            host.swap(engine, prompt, 8192), (16384, "restore", saved.size)
        )
        self.assertGreaterEqual(arena.capacity, len(tokens))
        self.assertIsNone(host.saved)
        self.assertEqual(host.used_bytes, 0)
        self.assertFalse(engine.edit_cache.windows)
        engine._clear_active.assert_called_once()
        self.assertEqual(self.g.put.call_count, len(blocks))
