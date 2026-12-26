"""Synthetic INT4 snapshots, including CPU-only and optional CUDA round trips."""

import gc
import os
import subprocess
import sys
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

from glimmer import sm86_warm as warm

torch = warm.torch

if torch is not None:
    try:
        from glimmer.draft import Conv, DraftLayer, Proposer
        from glimmer.engine import Embedding, Glimmer, Layer, Stage
        from glimmer.ops import Q4
    except (ImportError, OSError):
        # No native operators are needed to exercise the weight layout on CPU.
        Glimmer, Stage, Layer, Embedding, Q4, Proposer, DraftLayer, Conv = (
            type(name, (), {})
            for name in (
                "Glimmer",
                "Stage",
                "Layer",
                "Embedding",
                "Q4",
                "Proposer",
                "DraftLayer",
                "Conv",
            )
        )


class ImportTests(unittest.TestCase):
    def test_without_torch_or_kernels(self):
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                """
import sys
sys.modules['torch'] = None
from glimmer import sm86_warm as w
assert w.torch is None and 'glimmer.ops' not in sys.modules
assert w.Sm86WarmSnapshot.capture(None) is None
assert w.Sm86HostPrefix().saved is None
""",
            ],
            check=True,
        )

    def test_budget_config(self):
        with patch.dict(os.environ, {"QALT_HOST_PREFIX_MIB": "invalid"}):
            self.assertEqual(warm.Sm86HostPrefix().budget, 4096 << 20)
        with patch.dict(os.environ, {"QALT_HOST_PREFIX_MIB": "13"}):
            self.assertEqual(warm.Sm86HostPrefix().budget, 13 << 20)
            self.assertEqual(warm.Sm86HostPrefix(budget_bytes=-1).budget, 0)


class Engine:
    model_path = Path("model")
    device = "cpu"
    chunk = 2048
    local_cap = 4096
    ctx = 20000
    previous = ()
    previous_draft = None
    written = draft_floor = 0

    @property
    def _draft_key(self):
        return self.inner.draft

    def publish(self, count, token=1, origin=0):
        self.previous = (token,) * count
        self.previous_draft = self._draft_key
        self.written = count + 3
        self.draft_floor = origin
        if self.inner.draft is not None:
            self.inner.draft.origin = origin
            self.inner.draft.bias.fill_(origin)


def synthetic(*, device="cpu", draft=True, shared=True, full=False):
    """Small projections, real layer ordering and independent runtime buffers."""
    e = Engine()
    e.device = device
    e.assistant_path = Path("assistant") if draft else None
    e.inner = inner = object.__new__(Glimmer)
    inner.ctx, inner.chunk = e.ctx, e.chunk
    stage = object.__new__(Stage)
    inner.stages = inner.prefill_stages = [stage]
    inner.prefill_bytes = [8]
    stage.dev, stage.ctx, stage.local_cap = device, e.ctx, e.local_cap
    stage.fast_attn = False
    stage.graphs = {"old": object()}
    serial = 0

    def tensor(dtype=torch.float32):
        nonlocal serial
        serial += 1
        return torch.full((2, 2), serial % 251, dtype=dtype, device=device)

    def linear(bits=16):
        q = object.__new__(Q4)
        q.w, q.meta, q.mt = tensor(torch.uint8), tensor(torch.half), tensor(torch.half)
        q.bits, q.n, q.k, q.cached = bits, 16, 256, None
        if not bits:
            q.warps, q.fast = 4, True
        return q

    stage.trig = tensor()
    stage.embed = object.__new__(Embedding)
    stage.embed.q = tensor(torch.uint8)
    stage.embed.z, stage.embed.s = tensor(torch.half), tensor(torch.half)
    stage.head = linear()
    stage.layers = []
    for i in range(52 if full else 4):
        layer = object.__new__(Layer)
        layer.i = i
        layer.window = 2048 if i % 4 != 3 else 0
        layer.cap = e.local_cap if layer.window else e.ctx
        layer.k = torch.full((layer.cap, 1, 1), i + 1, device=device, dtype=torch.half)
        layer.v = torch.full_like(layer.k, -i - 1)
        layer.qkvg, layer.out, layer.gu, layer.down = [linear() for _ in range(4)]
        layer.pre, layer.post, layer.middle, layer.end, layer.next = [
            tensor() for _ in range(5)
        ]
        stage.layers.append(layer)
    stage.layers[0].gu.cached = tensor(torch.half)
    stage.layers[0].out = linear(0)
    inner.draft = None
    if draft:
        inner.draft = d = object.__new__(Proposer)
        d.stage = stage
        d.graph = object()
        d.rank, d.pred, d.succ = tensor(torch.half), tensor(), tensor()
        d.fc, d.kv = linear(), linear()
        d.hidden, d.norm, d.kn = tensor(), tensor(), tensor()
        d.head = stage.head if shared else linear(12)
        d.ids = torch.full((16,), 999, device=device, dtype=torch.long)
        d.ids[0] = 7
        d.arange = torch.arange(16, device=device)
        d.cq = torch.tensor([0, 16], device=device, dtype=torch.int32)
        d.origin = 0
        d.bias = torch.zeros(1, device=device, dtype=torch.long)
        d.cache = torch.full((5, 2, 8192, 1, 1), 33, device=device, dtype=torch.half)
        d.layers = []
        for i in range(5):
            block = object.__new__(DraftLayer)
            block.pre, block.post, block.qn, block.kn, block.qkn = [
                tensor() for _ in range(5)
            ]
            block.qkv, block.o, block.gu, block.down = [linear() for _ in range(4)]
            block.ca, block.cm = object.__new__(Conv), object.__new__(Conv)
            for conv in (block.ca, block.cm):
                conv.base, conv.kernel = tensor(), tensor(torch.half)
            block.cache = d.cache[i]
            block.k, block.v = block.cache.unbind()
            d.layers.append(block)
    return e


def weights(inner):
    """Independent inventory of all immutable tensors on the synthetic objects."""
    found = {}

    def visit(obj, path):
        if isinstance(obj, torch.Tensor):
            found[path] = obj.cpu().clone()
        elif isinstance(obj, list):
            for i, child in enumerate(obj):
                visit(child, f"{path}.{i}")
        elif hasattr(obj, "__dict__"):
            for name, child in vars(obj).items():
                if name in ("k", "v", "stage", "cache", "bias", "kv_ptrs", "kv_caps"):
                    continue
                if (
                    name == "head"
                    and child is inner.stages[0].head
                    and obj is inner.draft
                ):
                    continue
                if name not in ("stream", "graph", "graphs", "dev", "d"):
                    visit(child, f"{path}.{name}")

    visit(inner.stages[0], "stage")
    visit(inner.draft, "draft")
    if inner.draft is not None:
        found["draft.ids"][0] = 999
    return found


@unittest.skipIf(torch is None, "requires torch")
class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.ram = self.enterContext(
            patch.object(warm, "enough_warm_ram", return_value=True)
        )
        self.enterContext(patch.object(warm, "available_ram_mib", return_value=8192))

    def round_trip(self, device):
        e = synthetic(device=device, full=True)
        e.publish(5000, origin=2048)
        expected = weights(e.inner)
        old = [
            weakref.ref(x) for x in (e.inner, e.inner.draft, e.inner.stages[0].head.w)
        ]
        prefix = warm.Sm86HostPrefix()
        size = prefix.archive_for_sleep(e)
        self.assertGreater(size, 0)
        snap = warm.Sm86WarmSnapshot.capture(e)
        self.assertEqual(snap.total_bytes, sum(t.nbytes for t in expected.values()))
        self.ram.assert_called_once_with(snap.total_bytes, 8)
        self.assertGreater(snap.created_at, 0)
        self.assertGreaterEqual(snap.capture_ms, 0)
        self.assertTrue(snap.head_shared)
        self.assertEqual(snap._inner.stages[0].head.w.device.type, "cpu")
        e.previous_draft = e.inner = None
        gc.collect()
        self.assertTrue(all(ref() is None for ref in old))
        with (
            patch.object(Q4, "__init__", side_effect=AssertionError("repacked")),
            patch.object(Glimmer, "__init__", side_effect=AssertionError("disk load")),
        ):
            e.inner = inner = snap.build_inner(device, graphs=False)
        self.assertIsInstance(inner, Glimmer)
        self.assertFalse(inner.graphs)
        self.assertIs(inner.stages, inner.prefill_stages)
        stage, draft = inner.stages[0], inner.draft
        actual = weights(inner)
        self.assertEqual(actual.keys(), expected.keys())
        for name, t in expected.items():
            self.assertEqual(actual[name].dtype, t.dtype, name)
            self.assertTrue(torch.equal(actual[name], t), name)
        self.assertIs(stage.head, draft.head)
        self.assertIs(stage, draft.stage)
        self.assertEqual(len(stage.layers), 52)
        self.assertEqual(len(draft.layers), 5)
        self.assertEqual(stage.graphs, {})
        self.assertIsNone(draft.graph)
        self.assertEqual((draft.origin, draft.bias.item()), (0, 0))
        self.assertEqual((stage.head.bits, stage.head.n, stage.head.k), (16, 16, 256))
        self.assertEqual(stage.layers[0].out.warps, 4)
        self.assertEqual(
            stage.kv_ptrs.tolist(),
            [x.data_ptr() for layer in stage.layers for x in (layer.k, layer.v)],
        )
        self.assertEqual(
            stage.kv_caps.tolist(), [l.cap for l in stage.layers for _ in range(2)]
        )
        for i, layer in enumerate(draft.layers):
            self.assertEqual(layer.k.data_ptr(), draft.cache[i, 0].data_ptr())
            self.assertEqual(layer.v.data_ptr(), draft.cache[i, 1].data_ptr())
        restored = prefix.maybe_restore(e, e.previous + (2,), 0)
        self.assertEqual(restored[:2], (5000, size))
        self.assertIs(e.previous_draft, draft)
        self.assertEqual(draft.bias.item(), 2048)
        self.assertEqual(stage.layers[-1].v[4999].item(), -52)
        self.assertEqual(draft.layers[-1].k[2951].item(), 33)
        host_ref = weakref.ref(snap._inner.stages[0].trig)
        snap.release()
        self.assertIsNone(host_ref())
        self.assertEqual(snap.total_bytes, 0)
        self.assertFalse(snap.matches("model", "assistant", e.ctx, e.chunk, device))
        with self.assertRaises(RuntimeError):
            snap.build_inner(device)

    def test_cpu_round_trip(self):
        self.round_trip("cpu")

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(), "requires CUDA"
    )
    def test_cuda_round_trip(self):
        self.round_trip(0)

    def test_config_and_independent_head(self):
        e = synthetic(shared=False)
        snap = warm.Sm86WarmSnapshot.capture(e)
        cfg = ["model", "assistant", e.ctx, e.chunk, "cpu"]
        self.assertTrue(snap.matches(*cfg))
        for i, wrong in enumerate(("other", None, 123, 999, 1)):
            bad = cfg.copy()
            bad[i] = wrong
            self.assertFalse(snap.matches(*bad))
        with self.assertRaises(ValueError):
            snap.build_inner(1)
        self.assertFalse(snap.head_shared)
        inner = snap.build_inner("cpu")
        self.assertIsNot(inner.draft.head, inner.stages[0].head)
        self.assertEqual(inner.draft.head.bits, 12)
        self.assertTrue(torch.equal(inner.draft.head.w, e.inner.draft.head.w))

    def test_no_draft_and_repeat_wake(self):
        e = synthetic(draft=False)
        snap = warm.Sm86WarmSnapshot.capture(e, model_path="explicit")
        self.assertTrue(snap.matches("explicit", None, e.ctx, e.chunk, "cpu"))
        e.inner.stages[0].trig.zero_()
        first = snap.build_inner("cpu")
        self.assertIsNone(first.draft)
        self.assertFalse(first.stages[0].taps)
        first.stages[0].trig.zero_()
        second = snap.build_inner("cpu")
        self.assertTrue(second.stages[0].trig.all())
        self.assertNotEqual(
            first.stages[0].kv_ptrs.tolist(), second.stages[0].kv_ptrs.tolist()
        )

    def test_low_ram_before_any_copy(self):
        self.ram.return_value = False
        with patch.object(warm, "_host", side_effect=AssertionError("unexpected copy")):
            self.assertIsNone(
                warm.Sm86WarmSnapshot.capture(synthetic(), reserve_gib=12)
            )
        self.assertEqual(self.ram.call_args.args[1], 12)


@unittest.skipIf(torch is None, "requires torch")
class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.available = self.enterContext(
            patch.object(warm, "available_ram_mib", return_value=8192)
        )
        self.cache = warm.Sm86HostPrefix(warm.DEFAULT_BUDGET)
        self.e = synthetic()

    def test_complete_rings_global_slice_and_slid_draft(self):
        e = self.e
        e.publish(16384, origin=12288)
        layers = e.inner.stages[0].layers
        for i, layer in enumerate(layers):
            layer.k[:, 0, 0] = torch.arange(layer.cap) % 100 + i
            layer.v.copy_(-layer.k)
        d = e.inner.draft
        d.cache[:, :, :4096] = torch.arange(4096).reshape(-1, 1, 1) % 200
        expected = [(l.k.clone(), l.v.clone()) for l in layers]
        active = d.cache[:, :, :4096].clone()
        size = self.cache.save(e)
        self.assertEqual(size, (3 * 4096 + 16384) * 4 + active.nbytes + d.bias.nbytes)
        self.assertEqual(
            self.cache.saved.draft.cache.untyped_storage().nbytes(), active.nbytes
        )
        self.assertEqual(self.cache.saved.global_kv[0][0].shape[0], 16384)
        self.assertEqual(self.cache.save(e), 0)
        self.assertEqual(len(self.cache.slots), 1)
        for layer in layers:
            layer.k.fill_(-999)
            layer.v.fill_(-999)
        d.cache.fill_(-999)
        d.bias.zero_()
        d.origin = 0
        prompt = e.previous + (2,)
        e.previous = ()
        e.previous_draft = None
        e.written = e.draft_floor = 0
        hit, moved, ms = self.cache.maybe_restore(e, prompt, 0)
        self.assertEqual((hit, moved), (16384, size))
        self.assertGreaterEqual(ms, 0)
        self.assertEqual(e.previous, prompt[:-1])
        self.assertEqual((e.written, e.draft_floor), (16387, 12288))
        self.assertIs(e.previous_draft, d)
        self.assertEqual((d.origin, d.bias.item()), (12288, 12288))
        self.assertTrue(torch.equal(d.cache[:, :, :4096], active))
        self.assertTrue((d.cache[:, :, 4096:] == -999).all())
        for layer, pair in zip(layers, expected):
            for actual, saved in zip((layer.k, layer.v), pair):
                end = layer.cap if layer.window else hit
                self.assertTrue(torch.equal(actual[:end], saved[:end]))
                self.assertTrue((actual[end:] == -999).all())

    def test_sleep_threshold_and_no_draft(self):
        e = synthetic(draft=False)
        e.publish(1023)
        self.assertEqual(self.cache.archive_for_sleep(e), 0)
        e.publish(1024)
        self.assertEqual(self.cache.save(e), 0)
        size = self.cache.archive_for_sleep(e)
        self.assertGreater(size, 0)
        prompt = e.previous + (2,)
        self.assertIsNone(self.cache.maybe_restore(e, e.previous, 0))
        self.assertIsNone(self.cache.maybe_restore(e, prompt, 1))
        fresh = synthetic(draft=False)
        self.assertEqual(self.cache.maybe_restore(fresh, prompt, 0)[:2], (1024, size))
        self.assertIsNone(fresh.previous_draft)
        self.assertIsNone(self.cache.saved.draft)

    def test_gain_mismatch_and_ring_safety(self):
        e = synthetic(draft=False)
        e.publish(16383)
        self.assertEqual(self.cache.save(e), 0)
        e.publish(16384)
        self.assertGreater(self.cache.save(e), 0)
        prompt = e.previous + (0,)
        sentinel = e.inner.stages[0].layers[0].k
        sentinel.zero_()
        self.assertIsNone(self.cache.maybe_restore(e, (2,) + prompt, 0))
        self.assertIsNone(self.cache.maybe_restore(e, prompt, 12289))
        # Despite a long common prefix, rejected rows overwrote required history.
        self.assertIsNone(self.cache.maybe_restore(e, prompt[:14337] + (0,), 0))
        self.assertFalse(sentinel.any())
        self.assertEqual(self.cache.maybe_restore(e, prompt, 12288)[0], 16384)
        self.assertEqual(
            self.cache.maybe_restore(e, prompt[:14338] + (0,), 0)[0], 14338
        )

    def test_lru_promotion_eviction_and_clear(self):
        e = synthetic(draft=False)
        e.publish(16384, 1)
        first = e.previous + (0,)
        size = self.cache.save(e)
        self.cache.budget = 2 * size
        e.publish(16384, 2)
        second = e.previous + (0,)
        self.assertEqual(self.cache.save(e), size)
        self.assertIsNotNone(self.cache.maybe_restore(e, first, 0))
        e.publish(16384, 3)
        self.assertEqual(self.cache.save(e), size)
        self.assertEqual(self.cache.used_bytes, 2 * size)
        self.assertEqual([s.tokens[0] for s in self.cache.slots], [1, 3])
        self.assertIsNone(self.cache.maybe_restore(e, second, 0))
        self.cache.budget = size
        self.assertEqual(self.cache.saved.tokens[0], 3)
        self.assertEqual(self.cache.used_bytes, size)
        self.cache.clear()
        self.assertEqual(self.cache.used_bytes, 0)
        self.assertIsNone(self.cache.saved)
        self.assertIsNone(self.cache.maybe_restore(e, first, 0))

    def test_budget_and_ram_refusal_before_copy(self):
        e = self.e
        e.publish(1024)
        with patch.object(warm, "_host", side_effect=AssertionError("unexpected copy")):
            self.cache.budget = 1
            self.assertEqual(self.cache.archive_for_sleep(e), 0)
            self.cache.budget = warm.DEFAULT_BUDGET
            self.available.return_value = 4096
            self.assertEqual(self.cache.archive_for_sleep(e), 0)
        self.available.return_value = 4097
        self.assertGreater(self.cache.archive_for_sleep(e), 0)

    def test_production_kv_layout_and_exact_byte_boundary(self):
        # Exercise the full 3090 geometry without allocating hundreds of MiB in CI.
        e = synthetic(full=True)
        e.publish(16384, origin=12288)
        for layer in e.inner.stages[0].layers:
            layer.k = torch.empty((layer.cap, 2, 128), dtype=torch.half, device="meta")
            layer.v = torch.empty_like(layer.k)
        e.inner.draft.cache = torch.empty(
            (5, 2, 8192, 8, 128), dtype=torch.half, device="meta"
        )
        size = (156 << 20) + 16384 * (13 << 10) + (80 << 20) + 8
        with patch.object(warm, "_host", side_effect=lambda t: t):
            self.cache.budget = size - 1
            self.assertEqual(self.cache.save(e), 0)
            self.cache.budget = size
            self.assertEqual(self.cache.save(e), size)
        self.assertEqual(len(self.cache.saved.local), 39)
        self.assertEqual(len(self.cache.saved.global_kv), 13)
        self.assertEqual(self.cache.saved.draft.cache.shape, (5, 2, 4096, 8, 128))

    def test_swap_preserves_displaced_prefix_with_one_slot(self):
        e = synthetic(draft=False)
        e.publish(16384, 1)
        prompt = e.previous + (0,)
        size = self.cache.save(e)
        self.cache.budget = size
        e.publish(16384, 2)
        displaced = e.previous
        self.assertEqual(self.cache.swap(e, prompt, 0), (16384, "restore", size))
        self.assertEqual(e.previous, prompt[:-1])
        self.assertEqual(self.cache.saved.tokens, displaced)
        self.assertEqual(self.cache.used_bytes, size)

    def test_allocator_failure_does_not_publish_partial_snapshot(self):
        self.e.publish(1024)
        with patch.object(
            torch.Tensor,
            "to",
            side_effect=RuntimeError("DefaultCPUAllocator: out of memory"),
        ):
            self.assertEqual(self.cache.archive_for_sleep(self.e), 0)
            self.assertIsNone(warm.Sm86WarmSnapshot.capture(self.e))
        self.assertIsNone(self.cache.saved)
        self.assertEqual(self.cache.used_bytes, 0)

    def test_incompatible_draft_model_and_layout(self):
        e = self.e
        e.publish(1024)
        e.previous_draft = None
        self.assertEqual(self.cache.archive_for_sleep(e), 0)
        e.previous_draft = e.inner.draft
        self.assertGreater(self.cache.archive_for_sleep(e), 0)
        prompt = e.previous + (2,)
        for attr, value in (
            ("assistant_path", "other"),
            ("model_path", "other"),
            ("local_cap", 8192),
        ):
            with patch.object(e, attr, value):
                self.assertIsNone(self.cache.maybe_restore(e, prompt, 0))
        self.assertIsNone(self.cache.maybe_restore(synthetic(draft=False), prompt, 0))
        e.inner.stages[0].layers[-1].k = torch.empty((20000, 1, 2))
        self.assertIsNone(self.cache.maybe_restore(e, prompt, 0))

    def test_failed_upload_invalidates_live_prefix(self):
        e = self.e
        e.publish(1024)
        self.assertGreater(self.cache.archive_for_sleep(e), 0)
        with (
            patch.object(
                torch.Tensor, "copy_", side_effect=RuntimeError("transfer failed")
            ),
            self.assertRaisesRegex(RuntimeError, "transfer failed"),
        ):
            self.cache.maybe_restore(e, e.previous + (7,), 0)
        self.assertEqual(
            (e.previous, e.previous_draft, e.written, e.draft_floor), ((), None, 0, 0)
        )


if __name__ == "__main__":
    unittest.main()
