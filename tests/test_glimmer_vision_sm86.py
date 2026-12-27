"""CPU parity, optional local INT4 metadata and CUDA streaming checks."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from glimmer import vision, vision_sm86 as sm86

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None


MODEL = Path.home() / ".local/share/muse-glimmer-15/models/INT4"
TOWER = "model.vision_tower."


class ImportTests(unittest.TestCase):
    def test_import_without_torch(self):
        subprocess.run(
            [
                sys.executable, "-B", "-c",
                "import sys\n"
                "sys.modules['torch'] = None\n"
                "sys.modules['safetensors'] = None\n"
                "from glimmer import vision_sm86 as v\n"
                "assert v.torch is None\n"
                "try: v.encode_images('.', [], 'cpu')\n"
                "except RuntimeError as e: assert 'PyTorch' in str(e)\n"
                "else: raise AssertionError('missing dependency not reported')",
            ],
            check=True,
            cwd=Path(__file__).resolve().parents[1],
        )


@unittest.skipUnless(MODEL.is_dir(), "local INT4 model unavailable")
class MetadataTests(unittest.TestCase):
    def test_vision_quantization_spec(self):
        qat = json.loads((MODEL / "qat_quantization_spec.json").read_text())
        spec = qat["serving_package_vision_encoder"]
        self.assertEqual(spec["activations"], "bfloat16")
        self.assertIn("int4_affine", spec["attn.{q_proj,k_proj,proj} and mlp.fc1"])
        self.assertIn("int8_symmetric", spec["attn.v_proj and mlp.fc2"])
        packed = json.loads((MODEL / "packed_quant_config.json").read_text())
        u4 = packed["vision_encoder"]["int4_affine"]
        i8 = packed["vision_encoder"]["int8_symmetric"]
        self.assertEqual(u4["packing_order"], "low_nibble_even_col")
        for fmt in (u4, i8):
            self.assertEqual((fmt["quant_axis"], fmt["group_size"]), (-1, 32))
        self.assertEqual(
            u4["dequant"],
            "(q.float().view(N, K // 32, 32) * weight_scale.float()[..., None] "
            "+ weight_min.float()[..., None]).view(N, K).to(torch.bfloat16)",
        )
        self.assertEqual(
            i8["dequant"],
            "(weight.float().view(N, K // 32, 32) * weight_scale.float()[..., None])"
            ".view(N, K).to(torch.bfloat16)",
        )

    def test_all_vision_tensors(self):
        cfg = json.loads((MODEL / "config.json").read_text())["vision_config"]
        self.assertEqual(cfg["num_hidden_layers"], 50)
        self.assertEqual(cfg["hidden_size"], vision.V_DIM)
        self.assertEqual(cfg["intermediate_size"], vision.V_MLP)
        self.assertEqual(cfg["num_attention_heads"], vision.V_HEADS)
        self.assertEqual(cfg["rope_parameters"]["rope_theta"], vision.V_ROPE_THETA)
        self.assertEqual(cfg["layer_norm_eps"], vision.V_EPS)
        self.assertEqual(cfg["pos_emb_width"] * cfg["patch_size"], vision.V_WINDOW_SIZE)
        self.assertEqual(cfg["layer_types"], _layer_types())
        expected = {
            TOWER + "patch_embedder.patch_embedding.weight": ("BF16", [1536, 1176]),
            TOWER + "patch_embedder.position_embedding_table.weight": ("BF16", [1024, 1536]),
            "model.vision_adapter.fc1.weight": ("BF16", [4096, 6144]),
            "model.vision_adapter.fc2.weight": ("BF16", [4096, 4096]),
            "model.vision_projection.weight": ("BF16", [6656, 4096]),
        }

        def norm(prefix):
            for suffix in (".weight", ".bias"):
                expected[prefix + suffix] = ("BF16", [1536])

        norm(TOWER + "ln_pre")
        norm(TOWER + "ln_post")
        for i in range(50):
            layer = TOWER + f"layers.{i}."
            norm(layer + "norm1")
            norm(layer + "norm2")
            for name in _LINEARS:
                n = 8960 if name == "mlp.fc1" else 1536
                k = 8960 if name == "mlp.fc2" else 1536
                prefix = layer + name
                expected[prefix + ".bias"] = ("BF16", [n])
                expected[prefix + ".weight_scale"] = ("F16", [n, k // 32])
                if name in _I8:
                    expected[prefix + ".weight"] = ("I8", [n, k])
                else:
                    expected[prefix + ".weight_packed"] = ("U8", [n, k // 2])
                    expected[prefix + ".weight_min"] = ("F16", [n, k // 32])

        index = json.loads((MODEL / "model.safetensors.index.json").read_text())
        mapping = {k: v for k, v in index["weight_map"].items() if "vision" in k}
        self.assertEqual(len(mapping), 1309)
        self.assertEqual(set(mapping), set(expected))
        self.assertEqual(set(mapping.values()), {"model-00004-of-00004.safetensors"})
        with (MODEL / mapping[TOWER + "ln_pre.weight"]).open("rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        actual = {k: (v["dtype"], v["shape"]) for k, v in header.items() if "vision" in k}
        self.assertEqual(actual, expected)


@unittest.skipIf(torch is None, "requires PyTorch")
class DequantTests(unittest.TestCase):
    def test_u4_all_nibble_pairs_and_group_boundaries(self):
        packed = torch.arange(256).to(torch.uint8).reshape(4, 64)
        scale = (torch.arange(1, 17).reshape(4, 4) / 113).half()
        low = (torch.arange(-8, 8).reshape(4, 4) / 13).half()
        q = torch.empty(4, 128)
        q[:, ::2] = packed % 16
        q[:, 1::2] = packed // 16
        expected = q * scale.float().repeat_interleave(32, 1)
        expected += low.float().repeat_interleave(32, 1)
        actual = sm86.dequant_u4_g32(packed, low, scale)
        torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)
        if torch.cuda.is_available():
            gpu = sm86.dequant_u4_g32(packed.cuda(), low.cuda(), scale.cuda())
            torch.testing.assert_close(gpu.cpu(), actual, rtol=0, atol=0)

    def test_i8_signed_scales(self):
        codes = torch.arange(-128, 128, dtype=torch.int8).reshape(2, 128)
        scale = (torch.arange(1, 9).reshape(2, 4) / 75).half()
        expected = codes.float() * scale.float().repeat_interleave(32, 1)
        actual = sm86.dequant_i8_g32(codes, scale)
        torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)
        if torch.cuda.is_available():
            gpu = sm86.dequant_i8_g32(codes.cuda(), scale.cuda())
            torch.testing.assert_close(gpu.cpu(), actual, rtol=0, atol=0)


_I8 = ("attn.v_proj", "mlp.fc2")
_LINEARS = ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc1", "mlp.fc2")
_HEADS = 2
_D = _HEADS * 96


def _layer_types():
    return (["window_attention"] * 3 + ["full_attention"]) * 12 + [
        "window_attention", "full_attention"
    ]


def _synthetic(layers):
    """Build packed tensors and independent BF16 weights from the original codes."""
    gen = torch.Generator().manual_seed(342)
    packed, dense = {}, {}

    def rand(*shape):
        return torch.randn(*shape, generator=gen)

    def put(key, value):
        packed[key] = dense[key] = value.bfloat16()

    def norm(prefix):
        put(prefix + ".weight", 1 + rand(_D) / 10)
        put(prefix + ".bias", rand(_D) / 10)

    norm(TOWER + "ln_pre")
    norm(TOWER + "ln_post")
    put(TOWER + "patch_embedder.patch_embedding.weight", rand(_D, 1176) / 36)
    put(TOWER + "patch_embedder.position_embedding_table.weight", rand(1024, _D))
    for i in range(len(layers)):
        layer = TOWER + f"layers.{i}."
        norm(layer + "norm1")
        norm(layer + "norm2")
        for name in _LINEARS:
            prefix = layer + name
            n = 96 if name == "mlp.fc1" else _D
            k = 96 if name == "mlp.fc2" else _D
            put(prefix + ".bias", rand(n) / 10)
            scale = (1 + rand(n, k // 32).abs() / 5) / (900 if name in _I8 else 60)
            scale = packed[prefix + ".weight_scale"] = scale.half()
            if name in _I8:
                q = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=gen)
                packed[prefix + ".weight"] = q
                w = q.float() * scale.float().repeat_interleave(32, 1)
            else:
                q = torch.randint(16, (n, k), dtype=torch.uint8, generator=gen)
                packed[prefix + ".weight_packed"] = q[:, ::2] | (q[:, 1::2] << 4)
                low = packed[prefix + ".weight_min"] = (-7.5 * scale).half()
                w = q.float() * scale.float().repeat_interleave(32, 1)
                w += low.float().repeat_interleave(32, 1)
            dense[prefix + ".weight"] = w.bfloat16()
    put("model.vision_adapter.fc1.weight", rand(48, 4 * _D) / 16)
    put("model.vision_adapter.fc2.weight", rand(48, 48) / 7)
    put("model.vision_projection.weight", rand(6656, 48) / 7)

    def image(h, w):
        u16 = vision.f32_to_bf16_u16(rand(h * w, 1176).numpy())
        return vision.PreprocessedImage(u16, (1, h, w), h * w // 4, b"")

    return packed, dense, [image(2, 34), image(4, 2)]


def _reference(weights, images, layers):
    """Dense oracle with FP32 bias/rotations, explicit softmax and BF16 boundaries."""
    def linear(x, name):
        return (x.float() @ weights[name + ".weight"].float().T).bfloat16().float()

    def norm(x, name):
        w, b = weights[name + ".weight"], weights[name + ".bias"]
        return F.layer_norm(x, (_D,), w.float(), b.float(), 1e-5).bfloat16().float()

    grid = np.array([im.grid_thw for im in images])
    pix = np.concatenate([im.pixel_values_u16 for im in images])
    pixels = torch.from_numpy(vision.bf16_u16_to_f32(pix))
    x = linear(pixels, TOWER + "patch_embedder.patch_embedding")
    idx, coef = vision.interp_indices_and_weights(grid[:, [0, 2, 1]])
    table = weights[TOWER + "patch_embedder.position_embedding_table.weight"].float().numpy()
    pos = torch.from_numpy((table[idx] * coef[:, :, None]).sum(1)).bfloat16()
    order, windows = vision.window_index_and_seqlens(grid)
    x = norm((x + pos).bfloat16().float(), TOWER + "ln_pre")[order]
    dim = _D // _HEADS
    cos, sin = [torch.from_numpy(t)[:, None] for t in vision.vision_axial_rope(grid, order, dim)]
    for i, kind in enumerate(layers):
        prefix = TOWER + f"layers.{i}."
        z = norm(x, prefix + "norm1")
        heads = []
        for proj in ("q_proj", "k_proj", "v_proj"):
            name = prefix + "attn." + proj
            y = (linear(z, name) + weights[name + ".bias"]).view(len(z), _HEADS, dim)
            if proj != "v_proj":
                a, b = y.chunk(2, -1)
                y = y * cos + torch.cat([-b, a], -1) * sin
            heads.append(y.bfloat16().float().transpose(0, 1))
        q, k, v = heads
        bounds = vision.get_cu_seqlens(grid) if kind == "full_attention" else windows
        segments = []
        for start, end in zip(bounds, bounds[1:]):
            scores = q[:, start:end] @ k[:, start:end].transpose(-2, -1)
            segments.append((scores / dim**0.5).softmax(-1) @ v[:, start:end])
        y = torch.cat(segments, 1).transpose(0, 1).reshape_as(x).bfloat16()
        proj = prefix + "attn.proj"
        x = (x + linear(y, proj) + weights[proj + ".bias"]).bfloat16().float()
        z = norm(x, prefix + "norm2")
        fc1, fc2 = prefix + "mlp.fc1", prefix + "mlp.fc2"
        y = F.gelu(linear(z, fc1) + weights[fc1 + ".bias"]).bfloat16()
        x = (x + linear(y, fc2) + weights[fc2 + ".bias"]).bfloat16().float()

    post = norm(x[np.argsort(order)], TOWER + "ln_post")
    x = post[vision.pixel_shuffle_index(grid)].view(-1, 4, _D).transpose(1, 2).flatten(1)
    for name in ("model.vision_adapter.fc1", "model.vision_adapter.fc2"):
        x = F.gelu(linear(x, name)).bfloat16()
    x = linear(x, "model.vision_projection")
    return (x / (x.square().mean(1, keepdim=True) + 1e-5).sqrt()).bfloat16().float()


@unittest.skipIf(torch is None, "requires PyTorch")
class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_empty_without_model(self):
        out = sm86.encode_images("/unused", [], "cpu")
        self.assertEqual(out.shape, (0, 6656))
        self.assertEqual(out.dtype, torch.float32)

    def check_pipeline(self, layers, limit=16384):
        packed, dense, images = _synthetic(layers)
        expected = _reference(dense, images, layers)
        config = {"vision_config": {"layer_types": layers}}
        index = {"weight_map": dict.fromkeys(packed, "dynamic.safetensors")}
        with (
            patch.object(Path, "read_text", side_effect=[json.dumps(config), json.dumps(index)]),
            patch("safetensors.safe_open") as opened,
            patch.multiple(
                sm86, V_DIM=_D, V_HEADS=_HEADS, _CHUNK=13, _QUERY_CHUNK=17,
                _MAX_PATCHES=limit,
            ),
        ):
            read = opened.return_value.__enter__.return_value.get_tensor
            read.side_effect = packed.__getitem__
            actual = sm86.encode_images("/unused", images, "cpu")
            opened.assert_called_once_with(
                Path("/unused/dynamic.safetensors"), framework="pt", device="cpu"
            )
            self.assertEqual({call.args[0] for call in read.call_args_list}, set(packed))
        self.assertEqual(actual.shape, (sum(im.num_tokens for im in images), 6656))
        self.assertEqual(actual.device.type, "cpu")
        self.assertEqual(actual.dtype, torch.float32)
        self.assertFalse(actual.requires_grad)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertTrue(torch.equal(actual, actual.bfloat16().float()))
        self.assertTrue((actual.square().mean(1) - 1).abs().max() < 0.002)
        # SDPA and explicit softmax can differ by a BF16 rounding step.
        error = (actual - expected).square().mean().sqrt().item()
        self.assertLess(error, 0.012 if len(layers) <= 2 else 0.04)

    def test_one_layer_partial_windows(self):
        self.check_pipeline(["window_attention"])

    def test_full_attention_separate_images(self):
        self.check_pipeline(["full_attention"])

    def test_full_fifty_layer_schedule(self):
        self.check_pipeline(_layer_types())

    def test_multiple_weight_passes_preserve_image_order(self):
        self.check_pipeline(["window_attention", "full_attention"], limit=68)

    def test_cuda_cache_cleanup_on_error(self):
        with (
            patch.object(sm86, "_encode", side_effect=ValueError("bad shard")),
            patch.object(torch.cuda, "empty_cache") as cleanup,
        ):
            with self.assertRaisesRegex(ValueError, "bad shard"):
                sm86.encode_images(".", [], 0)
            cleanup.assert_called_once_with()

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available() and MODEL.is_dir(),
        "requires CUDA and local INT4 model",
    )
    def test_real_cuda_streaming(self):
        from PIL import Image

        device = torch.cuda.current_device()
        image = vision.preprocess_pil_image(Image.new("RGB", (448, 448), (203, 32, 73)), b"")
        # Initialize the PyTorch BLAS workspace before measuring model allocations.
        warm = torch.ones((32, 32), dtype=torch.bfloat16, device=device)
        torch.mm(warm, warm)
        del warm
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        out = sm86.encode_images(MODEL, [image], device)
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        self.assertLess(peak, 300 * 1024**2)
        self.assertEqual(out.device.index, device)
        self.assertEqual(out.shape, (256, 6656))
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess((out.square().mean(1) - 1).abs().max().item(), 0.01)
        del out
        self.assertEqual(torch.cuda.memory_allocated(device), baseline)


if __name__ == "__main__":
    unittest.main()
