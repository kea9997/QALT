"""Small SM86 operator checks. No weights or inference services required."""

import ctypes as C
import importlib.util
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from glimmer.guards import NonFiniteLogits
from glimmer.nvfp4 import LOGIT_SOFTCAP, OUTPUT_MULTIPLIER, VOCAB, Sampler

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_KERNELS_SO = Path("glimmer/kernels.so").is_file()
if HAS_TORCH and HAS_KERNELS_SO:
    import torch

    from glimmer import tree
    from glimmer.engine import Glimmer, Layer, Stage, handoff_kv, local_capacity, rotary
    from glimmer.ops import SampleBuffers, invoke, lib


class Draw:
    """Feed Blackwell's SplitMix64 draw to the G16 CPU distribution."""

    def __init__(self, seed, step, row):
        mask = (1 << 64) - 1
        x = seed ^ (step * 0xD6E8FEB86659FD93) ^ (row * 0x9E3779B97F4A7C15)
        x = (x + 0x9E3779B97F4A7C15) & mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        self.u = ((x ^ (x >> 31)) >> 11) / (1 << 53)

    def choice(self, ids, p):
        self.ids, self.probs = ids, p
        return ids[min(len(ids) - 1, np.searchsorted(p.cumsum(), self.u, side="right"))]


def reference(sampler, step, row, scores, recent):
    ref = Sampler(
        float(np.float32(sampler.temperature)),
        float(np.float32(sampler.top_p)),
        sampler.top_k,
        float(np.float32(sampler.repetition_penalty)),
        seed=0,
    )
    ref.rng = Draw(sampler.gpu_seed, step, row)
    return ref.select(scores.astype(np.float32), recent[-128:])


def logits(rows):
    scores = np.full((rows, VOCAB), -100, dtype=np.float16)
    scores[:, -320:] = np.linspace(-15, 15, 320, dtype=np.float16)
    return scores


@unittest.skipUnless(HAS_TORCH and HAS_KERNELS_SO, "Requires torch and kernels.so")
class CoreTests(unittest.TestCase):
    def test_model_layout_and_head_sharing(self):
        # Construct all 52 real layer objects on meta without allocating weights.
        config = {
            "model_type": "muse_glimmer_text",
            "num_hidden_layers": 52,
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sliding_window": 2048,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "vocab_size": VOCAB,
            "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 13,
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
        }
        shapes = {
            "q_proj": (8704, 6656),
            "o_proj": (6656, 4096),
            "gate_proj": (39936, 6656),
            "down_proj": (6656, 19968),
            "lm_head": (VOCAB, 6656),
        }

        def linear(dev, name, *others):
            n, k = shapes[name.split(".")[-1]]
            return SimpleNamespace(n=n, k=k)

        with (
            patch.object(
                Path, "read_text", return_value=json.dumps({"text_config": config})
            ),
            patch("glimmer.engine.Shards") as shards,
            patch("glimmer.engine.Embedding"),
            patch(
                "glimmer.draft.Proposer",
                side_effect=lambda *args: SimpleNamespace(head=None),
            ),
            patch("torch.cuda.Stream"),
            patch("torch.cuda.device"),
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.empty_cache"),
        ):
            shards.return_value.read.return_value = torch.empty(6656, device="meta")
            shards.return_value.linear.side_effect = linear
            opts = {"devices": ("meta",), "assistant": "dummy", "prefill_cache": False}
            model = Glimmer(".", ctx=262144, **opts)
            stage = model.stages[0]
            self.assertIs(stage.head, model.draft.head)
            self.assertEqual(stage.kv_caps.numel(), 104)
            self.assertEqual(
                [len(l.k) for l in stage.layers], [4096, 4096, 4096, 262144] * 13
            )
            self.assertEqual(
                sum(l.k.nbytes + l.v.nbytes for l in stage.layers), 3484 << 20
            )
            other = Glimmer(".", ctx=32, draft_bits=12, **opts)
            self.assertIsNot(other.stages[0].head, other.draft.head)
            with self.assertRaises(ValueError):
                Glimmer(".", ctx=262145, **opts)

    def test_stage_ring_dispatch(self):
        # Exercise real Stage + Layer branching, replacing only device operations.
        layer = Layer.__new__(Layer)
        layer.i, layer.pre, layer.cap, layer.window = 24, 1, 4096, 2048
        layer.k = torch.empty(4096, 2, 128, dtype=torch.half)
        layer.v = torch.empty_like(layer.k)
        layer.tp = layer.parallel = None
        layer.post = layer.middle = layer.end = layer.next = None
        layer.qkvg = layer.down = lambda x: x
        layer.gu = SimpleNamespace(swiglu=lambda x: x)
        layer.out = SimpleNamespace(attention=lambda z, a: z)
        stage = Stage.__new__(Stage)
        stage.first = stage.last = stage.taps = False
        stage.fast_attn, stage.layers, stage.trig = True, [layer], None
        stage.local_cap, stage.dev = 4096, "cpu"

        def run(pos, n, info=None, capture=False):
            return stage.forward(
                torch.ones(n, 2),
                torch.tensor([pos], dtype=torch.int32),
                False,
                info=info,
                offset=pos,
                capture=capture,
            )

        with (
            patch("glimmer.engine.invoke") as call,
            patch("glimmer.engine.flash") as flash,
            patch("glimmer.engine.norm", side_effect=lambda x, *args: x),
            patch("glimmer.tree.packed") as packed,
            patch("glimmer.tree.attend") as attend,
        ):
            run(2048, 2048)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(flash.call_args.args[1].data_ptr(), layer.k.data_ptr())
            self.assertEqual(flash.call_args.args[4].tolist(), [0, 4096])
            for pos, n in ((2049, 2048), (4090, 16), (4096, 1), (262128, 16)):
                run(pos, n)
                self.assertIs(call.call_args.args[0], lib.gather_local_kv)
                self.assertEqual(call.call_args.args[-3:], (pos - 2047, 2047 + n, 4096))
                self.assertEqual(flash.call_args.args[4].tolist(), [0, 2047 + n])
            run(4096, 1, capture=True)
            self.assertIs(call.call_args.args[0], lib.gather_local_kv_graph)
            info = torch.zeros(32, dtype=torch.int32)
            for pos in [*range(4090, 4111), 262128]:
                run(pos, 16, info)
                self.assertIs(call.call_args.args[0], lib.treekv)
                self.assertEqual(packed.call_args.args[-3:], (2048, 2048, 4096))
            attend.assert_not_called()
            layer.window, layer.cap = 0, 262144
            run(8192, 16, info)
            self.assertEqual(packed.call_args.args[-3:], (0, 8192, 262144))
            run(8193, 16, info)
            attend.assert_called_once()

    def test_sampler_config_and_status(self):
        b = SampleBuffers.__new__(SampleBuffers)
        b.host = torch.empty(136, dtype=torch.int32)
        b.words = b.host.numpy()
        b.cfg = torch.empty_like(b.host)
        s = Sampler(seed=121)
        s.gpu_step = 0xFFFFFFFF
        b.prepare(s, list(range(130)))
        cfg = b.cfg.numpy().view(np.uint32)
        self.assertEqual(int(cfg[0]) | int(cfg[1]) << 32, s.gpu_seed)
        self.assertEqual(cfg[2:4].tolist(), [0xFFFFFFFF, 64])
        np.testing.assert_allclose(cfg[4:7].view(np.float32), [0.6, 0.95, 1.05])
        self.assertEqual(cfg[7:].tolist(), [128, *range(2, 130)])
        b.prepare(s, [])
        self.assertEqual((cfg[2], cfg[7]), (0, 0))
        s.top_k = 257
        with self.assertRaises(ValueError):
            b.prepare(s, [])
        with self.assertRaises(NonFiniteLogits):
            b.finish((torch.tensor([[1, 2], [0, 1]]), None), s, [])
        self.assertNotEqual(
            lib.sample_logits_fp16(None, 0, VOCAB, None, 0, None, None, None, None), 0
        )

    def test_selector_full_history(self):
        table = torch.zeros((15, 272))
        table[:, :16] = torch.arange(16)
        history = torch.zeros(262145, dtype=torch.int32)
        for length in (131072, 262144):
            history[length - 1] = 123
            tokens, info, edges = tree.fitted(table, history, length)
            self.assertEqual(tokens[0], 123)
            self.assertEqual(len(edges), 15)
            for i in range(16):
                self.assertEqual(info[16 + i].bit_count(), info[i] + 1)
                self.assertEqual(info[16 + i] >> i, 1)
        with self.assertRaises(RuntimeError):
            tree.fitted(table, history, 262145)

    def test_ring_and_handoff(self):
        self.assertEqual(local_capacity(100, 2048), 100)
        self.assertEqual(local_capacity(262144, 16), 4096)
        self.assertEqual(local_capacity(262144, 2048), 4096)
        self.assertEqual(local_capacity(262144, 4096), 6144)
        for cap, window in ((4096, 2048), (10000, 0)):
            for end in (1, 4096, 4097, 6144, 8193):
                start = max(0, end - window) if window else 0
                slots = torch.arange(start, end) % cap
                src = SimpleNamespace(
                    cap=cap, window=window, k=torch.arange(cap), v=-torch.arange(cap)
                )
                dst = SimpleNamespace(
                    k=torch.full((cap,), -9999), v=torch.full((cap,), -9999)
                )
                handoff_kv(src, dst, end)
                for a, b in ((src.k, dst.k), (src.v, dst.v)):
                    self.assertTrue(torch.equal(b[slots], a[slots]))
                    self.assertEqual(int((b != -9999).sum()), end - start)

    def test_generate_head_and_recent(self):
        model = Glimmer.__new__(Glimmer)
        model.ctx, model.chunk, model.pipeline, model.draft = 262144, 2048, False, None
        model.run = Mock(side_effect=[(None, []), (None, []), ([42], []), ([43], [])])
        sampler = Sampler(seed=9)
        out, _ = model.generate([1] * 4097, 2, sampling=sampler)
        self.assertEqual(out, [42, 43])
        calls = model.run.call_args_list
        self.assertEqual(
            [x.kwargs["skip_head"] for x in calls[:3]], [True, True, False]
        )
        self.assertEqual(calls[-1].kwargs["recent"], [42])
        self.assertIs(calls[-1].kwargs["sampling"], sampler)

    def test_sampler_abi(self):
        self.assertEqual(len(lib.sample_logits_fp16.argtypes), 9)
        self.assertEqual(lib.sample_logits_fp16.restype, C.c_int)


class SamplerTests(unittest.TestCase):
    def test_sampler_softcap(self):
        self.assertEqual(
            (OUTPUT_MULTIPLIER, LOGIT_SOFTCAP), (0.19611613513818404, 20.0)
        )
        s = Sampler(temperature=0.75, top_p=0.99, top_k=3, repetition_penalty=2, seed=5)
        scores = np.full(VOCAB, -100, np.float16)
        scores[:4] = [12, 10, 8, 4]
        s.rng = Draw(s.gpu_seed, 0, 0)
        s.select(scores, [0, 0])
        vals = 20 * np.tanh(np.array([10, 8, 12]) * 0.19611613513818404 / 20)
        vals[-1] /= 2
        weights = np.exp((vals - vals[0]) / 0.75)
        np.testing.assert_array_equal(s.rng.ids, [1, 2, 0])
        np.testing.assert_allclose(s.rng.probs, weights / weights.sum())
        self.assertEqual(Draw(0, 0, 0).u, (0xE220A8397B1DCDAF >> 11) / (1 << 53))


@unittest.skipUnless(
    HAS_TORCH and HAS_KERNELS_SO and torch.cuda.is_available(),
    "Requires torch, kernels.so and a CUDA device",
)
class CudaTests(unittest.TestCase):
    def setUp(self):
        self.dev = 1 if torch.cuda.device_count() > 1 else 0
        context = torch.cuda.device(self.dev)
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def test_prefill_and_replayed_gather(self):
        cap = 4096
        k = torch.empty((cap, 2, 128), device=self.dev, dtype=torch.half)
        v = torch.empty_like(k)
        trig = rotary(8200, self.dev)
        pos = torch.tensor([3072], device=self.dev, dtype=torch.int32)
        n = 2048
        raw = torch.ones((n, 8704), dtype=torch.half, device=self.dev)
        q = raw.new_empty(n, 32, 128)
        raw[:, 4352:4608] = torch.arange(n, device=self.dev)[:, None]
        v.fill_(-1)
        invoke(lib.kv, raw, q, k, v, pos, trig, n, 1, cap)
        ko, vo = torch.empty_like(k[:-1]), torch.empty_like(v[:-1])
        invoke(lib.gather_local_kv, k, v, ko, vo, 1025, 4095, cap)
        self.assertTrue((vo[:2047] == -1).all())
        torch.testing.assert_close(vo[2047:], raw[:, 4352:4608].view(n, 2, 128))
        torch.testing.assert_close(ko[2047:], q[:, :2] / 3.87, atol=0.002, rtol=0.001)
        # Replay the same dynamic gather on either side of another wrap.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            invoke(lib.gather_local_kv_graph, k, v, ko, vo, pos, 4095, cap)
        for start in (4090, 4096, 4097, 6144):
            pos.fill_(start)
            graph.replay()
            slots = torch.arange(start - 2047, start + n, device=self.dev) % cap
            torch.testing.assert_close(vo, v[slots])
            torch.testing.assert_close(ko, k[slots], equal_nan=True)

    def test_tree_attention_and_move(self):
        cap = 4096
        k = torch.zeros((cap, 2, 128), device=self.dev, dtype=torch.half)
        v = torch.empty_like(k)
        raw = k.new_zeros((16, 8704))
        q = k.new_empty((16, 32, 128))
        trig = rotary(4200, self.dev)
        raw[:, 4096:4352] = 1
        raw[:, 4352:4608] = torch.arange(16, device=self.dev)[:, None] * 32
        depths = [0] + [1] * 15
        masks = [1 | (1 << i) for i in range(16)]
        info = torch.tensor(depths + masks, device=self.dev, dtype=torch.int32)
        for start in range(4090, 4111):
            pos = torch.tensor([start], device=self.dev, dtype=torch.int32)
            v.fill_(1)
            invoke(lib.treekv, raw, q, k, v, pos, trig, info, 1, cap)
            slots = (start + torch.arange(16, device=self.dev)) % cap
            cs = trig[start + torch.tensor(depths, device=self.dev)]
            torch.testing.assert_close(
                k[slots, 0, :64].float(),
                cs[..., 0] - cs[..., 1],
                atol=0.001,
                rtol=0.001,
            )
            # Zero queries give uniform weights over the prefix and ancestors.
            out = tree.packed(q, k, v, pos, info, 2048, 2048, cap)
            expected = (2047 - torch.tensor(depths) + 32 * torch.arange(16)) / 2048
            torch.testing.assert_close(
                out.cpu().float(),
                expected[:, None, None].expand_as(out),
                atol=0.001,
                rtol=0,
            )
        path = [0, 2, 5, 9, 11, 14, 15]
        caches = [v, k.new_empty((8192, 2, 128))]
        stage = SimpleNamespace(
            dev=self.dev,
            kv_ptrs=torch.tensor([x.data_ptr() for x in caches], device=self.dev),
            kv_caps=torch.tensor(
                [len(x) for x in caches], device=self.dev, dtype=torch.int32
            ),
        )
        for start in (4090, 4095, 4096, 4101):
            for x in caches:
                x[(start + torch.arange(16)) % len(x)] = raw[:, 4352:4608].view(
                    16, 2, 128
                )
            tree.commit([stage], [], path, start)
            for x in caches:
                slots = (start + torch.arange(len(path))) % len(x)
                torch.testing.assert_close(
                    x[slots], raw[path, 4352:4608].view(-1, 2, 128)
                )

    def test_sampler_parity_and_flags(self):
        buf = SampleBuffers(self.dev)
        raw = logits(16)
        raw[1::2] -= 20
        scores = torch.as_tensor(raw, device=self.dev)
        recent = [VOCAB - 1, VOCAB - 1, VOCAB - 3, VOCAB - 5]
        for k, p, rp in ((1, 1, 2), (64, 0.82, 1), (256, 0.99, 1.2)):
            sampler = Sampler(0.6, p, k, rp, seed=23)
            buf.prepare(sampler, recent)
            result, _ = buf(scores)
            ids, flags = result.tolist()
            self.assertEqual(flags, [0] * 16)
            self.assertEqual(
                ids, [reference(sampler, 0, i, raw[i], recent) for i in range(16)]
            )
        scores[0].zero_()
        scores[1, 0] = float("inf")
        scores[2, -1] = float("nan")
        sampled = buf(scores)
        self.assertEqual(sampled[0][1, :3].tolist(), [2, 1, 1])
        with self.assertRaises(NonFiniteLogits):
            buf.finish(sampled, sampler, recent)
        self.assertEqual(len(buf.finish(buf(scores[:1]), sampler, recent)), 1)

    def test_target_graph(self):
        # Isolate the real Stage dispatch/capture logic with a tiny synthetic head.
        class Identity:
            i, pre = 24, 1

            def __call__(self, x, *args):
                return x

        stage = Stage.__new__(Stage)
        stage.dev, stage.stream = self.dev, torch.cuda.Stream(device=self.dev)
        stage.first, stage.last, stage.taps = False, True, False
        stage.layers, stage.graphs, stage.local_cap = [Identity()], {}, 4096
        stage.trig = None
        stage.sample_bufs, stage.vocab, stage.fast_attn = None, None, True
        x = torch.ones((1, 8), device=self.dev)
        raw = logits(1)
        scores = torch.as_tensor(raw, device=self.dev)
        stage.head = lambda x: scores.clone()
        self.assertEqual(stage.run(x, 42, True, False)[0].item(), VOCAB - 1)
        self.assertIsNone(stage.sample_bufs)
        sampler = Sampler(seed=42)
        for step in range(5):
            if step == 2:
                sampler.top_k, sampler.top_p, sampler.temperature = 1, 1, 0.9
                sampler.repetition_penalty = 2
                sampler.gpu_seed = Sampler(seed=92).gpu_seed
            recent = [VOCAB - 1] if step % 2 == 0 else []
            got, _ = stage.run(
                x, 42 + step, True, False, sampling=sampler, recent=recent
            )
            self.assertEqual(got.item(), reference(sampler, step, 0, raw[0], recent))
            self.assertEqual(sampler.gpu_step, step + 1)
        self.assertEqual(len(stage.graphs), 2)
        got, _ = stage.run(x, 49, True, False, return_logits=True)
        torch.testing.assert_close(got, scores)
        scores[0, 0] = float("-inf")
        for graph in (False, True):
            with self.assertRaises(NonFiniteLogits):
                stage.run(x, 50, graph, False, sampling=sampler)


if __name__ == "__main__":
    unittest.main()
