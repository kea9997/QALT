"""SM86 prefill routing and synthetic CUDA parity. No model files required."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from glimmer import sm86_engine as sm

# The adapter already handles both a missing torch package and a missing .so.
BACKEND = sm.Glimmer is not None
if BACKEND:
    import torch

    from glimmer import engine, ops

MODE = "QALT_SM86_INT8_PREFILL"


class TapWindowTests(unittest.TestCase):
    def test_adapter_releases_on_prefill_failure(self):
        model = sm.Sm86Engine.__new__(sm.Sm86Engine)
        model.ctx, model.host_prefix = 4096, None
        model.number_grammar = model.answer_budget = False
        model._clear_active()
        model.inner = Mock(draft=None)
        model._prefill = Mock(side_effect=RuntimeError("prefill failed"))
        with self.assertRaisesRegex(RuntimeError, "prefill failed"):
            model.generate([1] * 64, 1)
        model.inner.release_prefill_scratch.assert_called_once_with()

    def test_prefill_window(self):
        for length, cached, expected in (
            (4096, 0, [False, False, True, True]),
            (4097, 0, [False, False, True, True, True]),
            (4097, 3000, [True, True]),
        ):
            with self.subTest(length=length, cached=cached):
                model = sm.Sm86Engine.__new__(sm.Sm86Engine)
                model.chunk = 1024
                flags = []

                def run(ids, offset, *, need_taps, flags=flags, **kwargs):
                    flags.append(need_taps)
                    return [7], [ids] if need_taps else []

                model.inner = SimpleNamespace(run=run, draft=Mock())
                prompt = list(range(length))
                tensors = SimpleNamespace(
                    cat=lambda rows: [x for row in rows for x in row]
                )
                with patch.object(sm, "torch", tensors, create=True):
                    token, taps, begin = model._prefill(prompt, cached, None, None)
                self.assertEqual(flags, expected)
                self.assertEqual(begin, max(length - 2048, cached))
                self.assertEqual((token, taps), (7, [prompt[begin:]]))


@unittest.skipUnless(BACKEND, "Requires torch and kernels.so")
class RoutingTests(unittest.TestCase):
    def test_int8_padding_and_layout(self):
        w = torch.randint(-127, 128, (128, 256), dtype=torch.int8)
        for m in (64, 73, 2048):
            a = torch.randint(-127, 128, (m, 256), dtype=torch.int8)
            with patch.object(torch, "_int_mm", wraps=torch._int_mm) as mm:
                y = ops.int8_mm(a, w)
            padded, b = mm.call_args.args
            self.assertEqual(padded.shape, ((m + 7) & ~7, 256))
            self.assertEqual(padded[m:].count_nonzero(), 0)
            self.assertEqual(b.stride(), (1, 256))
            self.assertEqual(b.data_ptr(), w.data_ptr())
            torch.testing.assert_close(y, a.int() @ w.int().T)

    def test_modes(self):
        with patch.dict(os.environ):
            os.environ.pop(MODE, None)
            self.assertEqual(engine.int8_prefill_mode(), "all")
            for expected, values in (
                ("all", ["1", "on", "True", "all"]),
                ("mlp", ["mlp", " MLP "]),
                ("off", ["off", "0", "false"]),
            ):
                for value in values:
                    os.environ[MODE] = value
                    self.assertEqual(engine.int8_prefill_mode(), expected)
            os.environ[MODE] = "invalid"
            with self.assertRaises(ValueError):
                engine.int8_prefill_mode()

    def test_stage_dispatch_and_taps(self):
        stage = engine.Stage.__new__(engine.Stage)
        stage.first, stage.last, stage.taps = True, False, True
        stage.local_cap, stage.trig, stage.transfers = 4096, None, {}
        stage.embed = lambda ids: torch.ones(len(ids), 2)
        layer = Mock(i=1, pre=1)
        stage.layers = [layer]
        for rows, bits, mode, enabled in (
            (1, 16, "all", False),
            (16, 16, "all", False),
            (63, 16, "all", False),
            (64, 16, "all", True),
            (73, 16, "mlp", True),
            (73, 16, "off", False),
            (73, 12, "all", False),
            (73, 0, "all", False),
        ):
            layer.qkvg.bits = bits
            args = torch.arange(rows), torch.tensor([0]), False
            with patch.dict(os.environ, {MODE: mode}):
                _, taps = stage.forward(*args)
                self.assertEqual(len(taps), 1)
                prefill = layer.call_args.args[-1]
                self.assertEqual(prefill is not None, enabled)
                if enabled:
                    self.assertEqual(prefill.mode, mode)
                self.assertEqual(stage.forward(*args, need_taps=False)[1], [])
                self.assertIs(layer.call_args.args[-1], prefill)
                stage.release_prefill_scratch()
                self.assertIsNone(stage._prefill)

    def test_attention_exceptions(self):
        layer = engine.Layer.__new__(engine.Layer)
        layer.tp = layer.parallel = layer.k = layer.v = None
        layer.window, layer.cap = 0, 128
        layer.post = layer.middle = layer.end = layer.next = None
        layer.down, layer.gu = Mock(), Mock()
        x = torch.ones(64, 2)
        for i, mode in ((0, "all"), (3, "all"), (4, "all"), (51, "mlp")):
            layer.i = i
            layer.qkvg, layer.out = Mock(return_value=x), Mock()
            prefill = Mock(mode=mode)
            prefill.linear.return_value = x
            with (
                patch.object(engine, "flash"),
                patch.object(engine, "invoke"),
                patch.object(engine, "gate"),
                patch.object(engine, "norm", return_value=x),
            ):
                layer(x, x, None, None, None, None, None, None, None, 64, prefill)
            exact = i < 4 or mode == "mlp"
            self.assertEqual(layer.qkvg.called, exact)
            self.assertEqual(layer.out.attention.called, exact)
            self.assertEqual(prefill.linear.call_count, 0 if exact else 2)
            prefill.mlp.assert_called_once_with(layer.gu, layer.down, x)

    def test_cache_precedence(self):
        x = torch.ones(64, 2)
        for cached_gu, cached_down in ((True, True), (True, False), (False, True)):
            gu = Mock(cached=x if cached_gu else None, return_value=x)
            down = Mock(cached=x if cached_down else None, return_value=x)
            prefill = engine._Int8Prefill("all")
            with (
                patch.object(engine, "gate", return_value=x),
                patch.object(engine, "quant_i8", return_value=(x, x)),
                patch.object(prefill, "_mm", return_value=(x, x, x)) as mm,
                patch.object(engine, "dequant_i32", return_value=x),
            ):
                prefill.mlp(gu, down, x)
            self.assertEqual(gu.called, cached_gu)
            self.assertEqual(down.called, cached_down)
            self.assertEqual(mm.call_count, 2 - cached_gu - cached_down)
            if mm.called:
                self.assertIs(mm.call_args.args[0], down if cached_gu else gu)

    def test_generate_releases_on_success_and_error(self):
        model = engine.Glimmer.__new__(engine.Glimmer)
        model.pipeline, model.ctx, model.chunk = False, 8192, 1024
        model.draft = Mock()
        stage = engine.Stage.__new__(engine.Stage)
        model.prefill_stages = model.stages = [stage]
        flags = []

        def run(ids, offset, *, need_taps, **kwargs):
            stage._prefill = object()
            flags.append(need_taps)
            return [7], [torch.tensor(ids)] if need_taps else []

        model.run = run
        model.generate([1] * 4096, 1, branching=False)
        self.assertEqual(flags, [False, False, True, True])
        self.assertIsNone(stage._prefill)
        model.draft.reset_window.assert_called_once_with(2048)
        stage._prefill = object()
        model.run = Mock(side_effect=RuntimeError("prefill failed"))
        with self.assertRaisesRegex(RuntimeError, "prefill failed"):
            model.generate([1] * 64, 1)
        self.assertIsNone(stage._prefill)


@unittest.skipUnless(
    BACKEND and torch.cuda.is_available(), "Requires CUDA and kernels.so"
)
class CudaPrefillTests(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator(device="cuda").manual_seed(319)

    def weights(self, n, k):
        opts = {"device": "cuda", "generator": self.g}
        packed = torch.randint(256, (n, k // 2), dtype=torch.uint8, **opts)
        shape = (n, k // 256)
        offset = torch.rand(shape, **opts).sub_(8).half()
        scale = torch.rand(shape, **opts).add_(0.5).div_(4.6 * k**0.5).half()
        return ops.Q4(packed, offset, scale, 16)

    def compare(self, got, ref, error=0.015, cosine=0.9998):
        self.assertEqual(got.shape, ref.shape)
        got, ref = got.float().flatten(), ref.float().flatten()
        rel = (got - ref).norm() / ref.norm()
        sim = torch.dot(got, ref) / (got.norm() * ref.norm())
        self.assertLess(rel.item(), error)
        self.assertGreater(sim.item(), cosine)

    def test_plane_layout(self):
        for k in (256, 4096, 6656, 19968):
            w = self.weights(48, k)
            w.meta[0, :, 1].zero_()
            w.meta[1, :, 1].neg_()
            scratch = torch.empty(48 * k + 16, dtype=torch.int8, device="cuda")
            scratch.fill_(-128)
            q, scale = w.to_i8(scratch)
            self.assertEqual(q.data_ptr(), scratch.data_ptr())
            self.assertEqual(q.dtype, torch.int8)
            self.assertEqual(q.shape, (48, k))
            self.assertTrue((scratch[-16:] == -128).all())
            self.assertTrue((q[0] == 0).all())
            off, sc = w.meta.float().unbind(-1)
            bound = torch.maximum((off * sc).abs(), ((off + 15) * sc).abs())
            expected = bound.amax(1).clamp_min(1e-8) / 127
            torch.testing.assert_close(scale, expected, atol=0, rtol=1e-6)
            self.compare(q.float() * scale[:, None], w.dense())
            with self.assertRaises(ValueError):
                w.to_i8(scratch[:10])

    def test_projection(self):
        w = self.weights(8704, 6656)
        qw, ws = w.to_i8()
        for m in (64, 73, 2048):
            x = torch.randn(m, w.k, device="cuda", dtype=torch.half, generator=self.g)
            x[0].zero_()
            a, xs = ops.quant_i8(x)
            expected = x.float().abs().amax(1).clamp_min(1e-8) / 127
            torch.testing.assert_close(xs, expected, atol=0, rtol=1e-6)
            self.assertTrue((a[0] == 0).all())
            self.compare(a.float() * xs[:, None], x)
            y = ops.int8_mm(a, qw)
            self.assertEqual(y.shape, (m, w.n))
            self.assertEqual(y.dtype, torch.int32)
            out = ops.dequant_i32(y, xs, ws)
            self.assertEqual(out.dtype, torch.half)
            self.compare(out, x @ w.dense().T, error=0.02)

    def test_fused_swiglu(self):
        gu = torch.randint(
            -500000,
            500001,
            (73, 39936),
            device="cuda",
            generator=self.g,
            dtype=torch.int32,
        )
        gu[0].zero_()
        xs = torch.rand(73, device="cuda", generator=self.g) * 0.002
        ws = torch.rand(39936, device="cuda", generator=self.g) * 0.004
        q, s = ops.swiglu_i32_to_i8(gu, xs, ws)
        gu16 = (gu.float() * xs[:, None] * ws).half()
        ref, rs = ops.quant_i8(ops.gate(gu16))
        self.compare(q.float() * s[:, None], ref.float() * rs[:, None])
        self.assertTrue((q[0] == 0).all())

    def test_full_layer_and_transient_storage(self):
        def linear(dev, *names):
            n, k = next(shapes)
            return self.weights(n, k)

        shapes = iter(((8704, 6656), (6656, 4096), (39936, 6656), (6656, 19968)))
        f = SimpleNamespace(
            linear=linear, read=lambda *a: torch.zeros(6656, device="cuda")
        )
        stage = engine.Stage(f, "cuda", 4, 5, 128, False, 128)
        data = torch.randn(73, 6656, device="cuda", generator=self.g)
        pos = torch.zeros(1, device="cuda", dtype=torch.int32)
        with patch.dict(os.environ, {MODE: "off"}):
            baseline, _ = stage.forward(data, pos, False, offset=0)
        self.assertIsNone(stage._prefill)
        with patch.dict(os.environ, {MODE: "all"}):
            result, _ = stage.forward(data, pos, False, offset=0)
            self.compare(result, baseline, error=0.07, cosine=0.997)
            ptr = stage._prefill.scratch.data_ptr()
            stage.forward(data, pos, False, offset=0)
            self.assertEqual(ptr, stage._prefill.scratch.data_ptr())
        allocated = torch.cuda.memory_allocated()
        stage.release_prefill_scratch()
        self.assertIsNone(stage._prefill)
        self.assertGreaterEqual(allocated - torch.cuda.memory_allocated(), 39936 * 6656)
