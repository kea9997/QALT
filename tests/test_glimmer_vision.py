"""Tests for Muse Glimmer 1.5 local vision preprocessing, routing, and SM120 kernels."""

from __future__ import annotations

import base64
import unittest
from io import BytesIO

import numpy as np
from PIL import Image

from glimmer.local_api import MODEL, normalize
from glimmer.nvfp4 import DEFAULT, build_cache_prompt, find_image_spans
from glimmer.nvfp4_chat import TextTokenizer, prepare_request
from glimmer.vision import (
    IMAGE_TOKEN_ID,
    VisionEncoder,
    bf16_u16_to_f32,
    extract_image_urls,
    f32_to_bf16_u16,
    get_cu_seqlens,
    interp_indices_and_weights,
    pixel_shuffle_index,
    preprocess_image,
    preprocess_pil_image,
    seqlens_to_bounds,
    smart_resize,
    vision_axial_rope,
    window_index_and_seqlens,
)


def _png_data_url(rgb: tuple[int, int, int], size=(56, 56)) -> str:
    img = Image.new("RGB", size, rgb)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class VisionCpuTests(unittest.TestCase):
    def test_smart_resize_aspect_and_cap(self):
        self.assertEqual(smart_resize(56, 56), (56, 56))
        h, w = smart_resize(4000, 3000)
        self.assertEqual(h % 28, 0)
        self.assertEqual(w % 28, 0)
        self.assertLessEqual((h // 28) * (w // 28), 4096)
        self.assertAlmostEqual(w / h, 3000 / 4000, delta=0.05)
        th, tw = smart_resize(5, 5)
        self.assertEqual((th, tw), (28, 28))

    def test_preprocess_layout_and_norm(self):
        img = Image.new("RGB", (28, 28), (255, 0, 128))
        out = preprocess_pil_image(img, b"\x01" * 32)
        self.assertEqual(out.grid_thw, (1, 2, 2))
        self.assertEqual(out.num_tokens, 1)
        self.assertEqual(out.pixel_values_u16.shape, (4, 1176))
        f32 = bf16_u16_to_f32(out.pixel_values_u16)
        self.assertGreaterEqual(float(f32.min()), -1.01)
        self.assertLessEqual(float(f32.max()), 1.01)
        # Layout is (temporal=2, channel=3, p=14, p=14): R=+1, G=-1, B~0.004
        p0 = f32[0].reshape(2, 3, 14, 14)
        np.testing.assert_allclose(p0[0, 0], 1.0, atol=0.02)
        np.testing.assert_allclose(p0[0, 1], -1.0, atol=0.02)
        np.testing.assert_allclose(p0[0, 2], (128 / 255 - 0.5) / 0.5, atol=0.02)
        np.testing.assert_array_equal(p0[0], p0[1])

    def test_geometry_helpers(self):
        g = np.array([[1, 4, 6]], dtype=np.int64)
        idx, wt = interp_indices_and_weights(g[:, [0, 2, 1]], 32)
        self.assertEqual(idx.shape, (24, 4))
        self.assertEqual(wt.shape, (24, 4))
        self.assertTrue(np.all((idx >= 0) & (idx < 1024)))
        np.testing.assert_allclose(wt.sum(axis=1), 1.0, atol=1e-5)

        win_idx, cu_win = window_index_and_seqlens(g)
        self.assertEqual(sorted(win_idx.tolist()), list(range(24)))
        self.assertEqual(cu_win.tolist(), [0, 24])
        cu_full = get_cu_seqlens(g)
        s, e = seqlens_to_bounds(cu_full)
        self.assertEqual((s.tolist(), e.tolist()), ([0] * 24, [24] * 24))

        cos, sin = vision_axial_rope(g, win_idx)
        self.assertEqual(cos.shape, (24, 96))
        self.assertEqual(sin.shape, (24, 96))
        np.testing.assert_allclose(cos**2 + sin**2, 1.0, atol=1e-5)

        shuf = pixel_shuffle_index(g, 2)
        self.assertEqual(len(shuf), 24)
        self.assertEqual(sorted(shuf.tolist()), list(range(24)))
        # Top-left 2x2 block for width=6 is [0, 1, 6, 7]
        self.assertEqual(shuf[:4].tolist(), [0, 1, 6, 7])

    def test_api_normalize_and_ssrf_rejection(self):
        url = _png_data_url((0, 128, 255))
        req = {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": url}},
                        {"type": "text", "text": "Describe"},
                    ],
                }
            ],
        }
        messages, *_ = normalize(req)
        self.assertEqual(extract_image_urls(messages), [url])

        with self.assertRaises(ValueError):
            normalize(
                {
                    "model": MODEL,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": "http://127.0.0.1/secret.png"},
                                }
                            ],
                        }
                    ],
                }
            )
        with self.assertRaises(ValueError):
            normalize(
                {
                    "model": MODEL,
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "input_audio", "input_audio": {}}],
                        }
                    ],
                }
            )

    def test_template_expansion_and_prefix_isolation(self):
        if not (DEFAULT / "tokenizer.json").is_file():
            self.skipTest("Local model tokenizer not available")
        tok = TextTokenizer(DEFAULT)
        u1 = _png_data_url((255, 0, 0), (56, 56))
        u2 = _png_data_url((0, 0, 255), (56, 56))
        im1 = preprocess_image(u1)
        im2 = preprocess_image(u2)
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": u1}},
                    {"type": "text", "text": "What color?"},
                ],
            }
        ]
        ids1, short1 = prepare_request(
            tok, msgs, "low", 128, concise=True, image_token_counts=[im1.num_tokens]
        )
        self.assertFalse(short1)
        spans1 = find_image_spans(ids1, IMAGE_TOKEN_ID)
        self.assertEqual(len(spans1), 1)
        self.assertEqual(spans1[0][1] - spans1[0][0], im1.num_tokens)

        cp1 = build_cache_prompt(ids1, spans1, [im1])
        cp1_again = build_cache_prompt(ids1, spans1, [im1])
        cp2 = build_cache_prompt(ids1, spans1, [im2])
        self.assertEqual(cp1, cp1_again)
        self.assertNotEqual(cp1, cp2)


class VisionGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from glimmer.lt_fp4 import Lt
        from glimmer.sm120 import GPU

        try:
            cls.gpu = GPU()
            cls.lt = Lt(cls.gpu)
            cls.gpu.lt = cls.lt
        except (OSError, RuntimeError) as exc:
            raise unittest.SkipTest(f"CUDA unavailable: {exc}")

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "gpu"):
            cls.gpu.close()

    def test_bf16_gemm_and_vision_kernels(self):
        rng = np.random.default_rng(7)
        g, lt = self.gpu, self.lt
        m, k, n = 12, 1536, 1536
        x = rng.normal(0, 0.3, (m, k)).astype(np.float32)
        w = rng.normal(0, 0.05, (n, k)).astype(np.float32)
        xd = g.put(f32_to_bf16_u16(x))
        wd = g.put(f32_to_bf16_u16(w))
        od = g.alloc(m * n * 2)
        lt.run_bf16(n, m, k, wd, xd, od)
        got = bf16_u16_to_f32(g.get(od, (m, n), np.uint16))
        ref = (
            bf16_u16_to_f32(f32_to_bf16_u16(x)) @ bf16_u16_to_f32(f32_to_bf16_u16(w)).T
        )
        self.assertLess(float(np.abs(got - ref).max()), 3e-2)

        # LayerNorm parity
        lnw = rng.normal(1, 0.1, (n,)).astype(np.float32)
        lnb = rng.normal(0, 0.1, (n,)).astype(np.float32)
        lnwd = g.put(f32_to_bf16_u16(lnw))
        lnbd = g.put(f32_to_bf16_u16(lnb))
        lnd = g.alloc(m * n * 2)
        g.launch("vision_layernorm", m, 256, xd, lnwd, lnbd, lnd, n)
        ln_got = bf16_u16_to_f32(g.get(lnd, (m, n), np.uint16))
        xf = bf16_u16_to_f32(f32_to_bf16_u16(x))
        mean = xf.mean(axis=-1, keepdims=True)
        var = ((xf - mean) ** 2).mean(axis=-1, keepdims=True)
        ln_ref = (xf - mean) / np.sqrt(var + 1e-5) * bf16_u16_to_f32(
            f32_to_bf16_u16(lnw)
        ) + bf16_u16_to_f32(f32_to_bf16_u16(lnb))
        self.assertLess(float(np.abs(ln_got - ln_ref).max()), 3e-2)

        # Segmented vision_attn parity (2 segments: [0..5) and [5..12))
        q = rng.normal(0, 0.3, (m, 16, 96)).astype(np.float32)
        kv = rng.normal(0, 0.3, (m, 16, 96)).astype(np.float32)
        vv = rng.normal(0, 0.3, (m, 16, 96)).astype(np.float32)
        qd = g.put(f32_to_bf16_u16(q.reshape(m, 1536)))
        kd = g.put(f32_to_bf16_u16(kv.reshape(m, 1536)))
        vd = g.put(f32_to_bf16_u16(vv.reshape(m, 1536)))
        ad = g.alloc(m * 1536 * 2)
        ss, se = seqlens_to_bounds(np.array([0, 5, 12], dtype=np.int32))
        ssd, sed = g.put(ss), g.put(se)
        g.launch("vision_attn", (m, 16, 1), 128, qd, kd, vd, ad, ssd, sed, m)
        a_got = bf16_u16_to_f32(g.get(ad, (m, 16, 96), np.uint16))
        qf = bf16_u16_to_f32(f32_to_bf16_u16(q))
        kf = bf16_u16_to_f32(f32_to_bf16_u16(kv))
        vf = bf16_u16_to_f32(f32_to_bf16_u16(vv))
        a_ref = np.zeros_like(qf)
        for lo, hi in ((0, 5), (5, 12)):
            for h in range(16):
                sc = (qf[lo:hi, h] @ kf[lo:hi, h].T) / np.sqrt(96.0)
                sc -= sc.max(axis=-1, keepdims=True)
                p = np.exp(sc) / np.exp(sc).sum(axis=-1, keepdims=True)
                a_ref[lo:hi, h] = p @ vf[lo:hi, h]
        self.assertLess(float(np.abs(a_got - a_ref).max()), 2e-2)

    def test_vision_encoder_shard5_zero_leak(self):
        if not (DEFAULT / "model-00005-of-00005.safetensors").is_file():
            self.skipTest("Vision shard not present")
        img = preprocess_pil_image(
            Image.new("RGB", (56, 56), (30, 120, 220)), b"\x02" * 32
        )
        enc = VisionEncoder(DEFAULT)
        free_before = self.gpu.free_memory()
        out = enc.encode(self.gpu, self.lt, [img])
        free_after = self.gpu.free_memory()
        self.assertEqual(out.shape, (img.num_tokens, 6656))
        f32 = bf16_u16_to_f32(out)
        self.assertTrue(np.isfinite(f32).all())
        rms = np.sqrt((f32**2).mean(axis=-1))
        np.testing.assert_allclose(rms, 1.0, atol=0.05)
        self.assertEqual(free_before, free_after)


if __name__ == "__main__":
    unittest.main()
