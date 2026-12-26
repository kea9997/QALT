"""CPU unit tests for the KO-DFlash2 DF2PATCH converter and assistant shortcuts."""

import hashlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save, save_file

from glimmer import apply_ko_dflash2 as converter
from glimmer.apply_ko_dflash2 import (
    BASALT_TO_HF,
    INT4_ASSISTANT,
    PATCH_MAGIC,
    PATCH_VERSION,
    apply_patch,
    dequantize_nvfp4,
    forward_swizzle,
    inverse_swizzle,
    quantize_int4,
    resolve_int4_assistant,
)
from glimmer.nvfp4 import ASSISTANT, KO_ASSISTANT, resolve_assistant


def _make_mini_safetensors(path: Path, k_scale: float, v_scale: float, weight_val: int):
    n_dim, k_dim = 128, 256
    w = np.full((n_dim, k_dim // 2), weight_val, dtype=np.uint8)
    ws = np.arange(n_dim * (k_dim // 16), dtype=np.uint32).astype(np.uint8)
    ws = ws.reshape(n_dim, k_dim // 16)
    norm = np.full((4,), 1.0, dtype=np.float32)
    tensors = {
        "norm.weight": norm,
        "layers.0.self_attn.k_proj.weight": w,
        "layers.0.self_attn.k_proj.weight_scale": ws,
        "layers.0.self_attn.k_proj.weight_scale_2": np.array(k_scale, dtype=np.float32),
        "layers.0.self_attn.v_proj.weight_scale_2": np.array(v_scale, dtype=np.float32),
    }
    save_file(tensors, str(path))
    return w, ws, norm


def _make_mini_df2patch(
    path: Path, entries: list[tuple[str, str, list[int], bytes, bytes]]
):
    payloads = bytearray()
    manifest_tensors = []
    for name, typ, shape, stock_b, patch_b in entries:
        off = len(payloads)
        payloads.extend(patch_b)
        manifest_tensors.append(
            {
                "name": name,
                "type": typ,
                "shape": shape,
                "bytes": len(patch_b),
                "stock_sha256": hashlib.sha256(stock_b).hexdigest(),
                "patch_sha256": hashlib.sha256(patch_b).hexdigest(),
                "payload_offset": off,
            }
        )
    manifest = json.dumps({"version_tag": "test", "tensors": manifest_tensors}).encode(
        "utf-8"
    )
    head = struct.pack("<8sII", PATCH_MAGIC, PATCH_VERSION, len(manifest))
    path.write_bytes(head + manifest + bytes(payloads))


class KoDFlash2Tests(unittest.TestCase):
    def test_swizzle_roundtrip(self):
        n_dim, k_dim = 128, 2048
        raw = (
            np.random.default_rng(7)
            .integers(0, 256, size=(n_dim, k_dim // 16), dtype=np.uint8)
            .tobytes()
        )
        swiz = forward_swizzle(raw, n_dim, k_dim)
        self.assertNotEqual(swiz, raw)
        self.assertEqual(inverse_swizzle(swiz, n_dim, k_dim), raw)

    def test_resolve_assistant_shortcuts(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(resolve_assistant(None), Path(ASSISTANT))
            self.assertEqual(resolve_assistant("stock"), Path(ASSISTANT))
            self.assertEqual(resolve_assistant("ko"), Path(KO_ASSISTANT))
            self.assertEqual(resolve_assistant("KO"), Path(KO_ASSISTANT))
            self.assertEqual(resolve_assistant("custom-dir"), Path("custom-dir"))
        with patch.dict("os.environ", {"QALT_ASSISTANT": "ko"}, clear=True):
            self.assertEqual(resolve_assistant(None), Path(KO_ASSISTANT))
            self.assertEqual(resolve_assistant("stock"), Path(ASSISTANT))

    def test_apply_patch_roundtrip_and_scale_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_dir = root / "stock"
            out_dir = root / "ko"
            stock_dir.mkdir()
            w, ws, norm = _make_mini_safetensors(
                stock_dir / "model.safetensors",
                k_scale=0.5,
                v_scale=0.5,
                weight_val=1,
            )
            new_w = np.full_like(w, 9)
            new_ws = np.flip(ws, axis=1).copy()
            new_norm = np.full_like(norm, 2.0)
            stock_kv = w.tobytes() + forward_swizzle(ws.tobytes(), 128, 256)
            patch_kv = new_w.tobytes() + forward_swizzle(new_ws.tobytes(), 128, 256)
            new_k_scale = np.array(0.75, dtype=np.float32).tobytes()
            old_k_scale = np.array(0.5, dtype=np.float32).tobytes()

            patch_file = root / "mini.df2patch"
            _make_mini_df2patch(
                patch_file,
                [
                    (
                        "dflash.norm.weight",
                        "F32",
                        [4],
                        norm.tobytes(),
                        new_norm.tobytes(),
                    ),
                    (
                        "dflash.blk.0.attn_k.weight",
                        "NVFP4_PLANES",
                        [256, 128],
                        stock_kv,
                        patch_kv,
                    ),
                    ("dflash.blk.0.attn_k.scale", "F32", [], old_k_scale, new_k_scale),
                ],
            )
            count = apply_patch(patch_file, stock_dir=stock_dir, out_dir=out_dir)
            self.assertEqual(count, 3)

            # Stock directory stays untouched.
            with safe_open(str(stock_dir / "model.safetensors"), framework="np") as f:
                self.assertTrue(np.array_equal(f.get_tensor("norm.weight"), norm))
                self.assertTrue(
                    np.array_equal(f.get_tensor("layers.0.self_attn.k_proj.weight"), w)
                )

            # Patched directory matches exact unswizzled tensors + aligned L0 kv scale.
            with safe_open(str(out_dir / "model.safetensors"), framework="np") as f:
                self.assertTrue(np.array_equal(f.get_tensor("norm.weight"), new_norm))
                self.assertTrue(
                    np.array_equal(
                        f.get_tensor("layers.0.self_attn.k_proj.weight"), new_w
                    )
                )
                self.assertTrue(
                    np.array_equal(
                        f.get_tensor("layers.0.self_attn.k_proj.weight_scale"), new_ws
                    )
                )
                self.assertEqual(
                    float(f.get_tensor("layers.0.self_attn.k_proj.weight_scale_2")),
                    0.5,
                )

    def test_rejects_bad_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock_dir = root / "stock"
            out_dir = root / "ko"
            stock_dir.mkdir()
            _, _, norm = _make_mini_safetensors(
                stock_dir / "model.safetensors", 0.5, 0.5, 1
            )
            # Same output and stock dir rejected.
            dummy = root / "bad.df2patch"
            _make_mini_df2patch(
                dummy, [("target.weight", "F32", [4], norm.tobytes(), norm.tobytes())]
            )
            with self.assertRaises(ValueError):
                apply_patch(dummy, stock_dir=stock_dir, out_dir=stock_dir)
            # Non-dflash tensor rejected.
            with self.assertRaises(ValueError):
                apply_patch(dummy, stock_dir=stock_dir, out_dir=out_dir)
            # Bad stock SHA rejected.
            bad_stock = root / "bad_stock.df2patch"
            _make_mini_df2patch(
                bad_stock,
                [("dflash.norm.weight", "F32", [4], b"wrong", norm.tobytes())],
            )
            with self.assertRaises(ValueError):
                apply_patch(bad_stock, stock_dir=stock_dir, out_dir=out_dir)
            # Corrupted patch payload rejected.
            corrupt = root / "corrupt.df2patch"
            _make_mini_df2patch(
                corrupt,
                [("dflash.norm.weight", "F32", [4], norm.tobytes(), norm.tobytes())],
            )
            raw = bytearray(corrupt.read_bytes())
            raw[-1] ^= 0xFF
            corrupt.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                apply_patch(corrupt, stock_dir=stock_dir, out_dir=out_dir)


def _unpack(packed, offset, scale):
    q = np.stack((packed & 15, packed >> 4), -1).reshape(*scale.shape, 256)
    return ((q + offset.astype("f")[..., None]) * scale.astype("f")[..., None]).reshape(
        len(packed), -1
    )


def _int4_fixture(root):
    stock = root / "INT4-assistant"
    stock.mkdir()
    n, k = 256, 512
    tensors = {
        "candidate_selector.hidden_projection.weight": np.arange(8, dtype="f"),
        "hidden_norm.weight": np.full(4, 3, dtype="f"),
        "norm.weight": np.full(4, 2, dtype="f"),
        "fc.weight_packed": np.full((8, 128), 19, dtype="u1"),
        "fc.weight_offset": np.full((8, 1), -7.5, dtype="f2"),
        "fc.weight_scale": np.full((8, 1), 0.5, dtype="f2"),
    }
    packed = np.full((n, k // 2), 0xF7, dtype="u1")
    blocks = np.full((n, k // 16), 0x38, dtype="u1")
    blocks[128:, :16] = 0x30
    blocks[:, 16:] = 0x40
    payload = packed.tobytes() + forward_swizzle(blocks.tobytes(), n, k)
    entries, expected = [], {}
    for layer in range(5):
        for suffix, (hf, kind) in BASALT_TO_HF.items():
            name = f"dflash.blk.{layer}.{suffix}"
            key = f"layers.{layer}.{hf}"
            if kind == "nvfp4":
                tensors[key + ".weight_packed"] = np.zeros_like(packed)
                tensors[key + ".weight_offset"] = np.zeros((n, 2), "f2")
                tensors[key + ".weight_scale"] = np.ones((n, 2), "f2")
                entries.append((name, "NVFP4_PLANES", [k, n], b"nvfp4", payload))
                mult = (1 + len(expected) % 4) / 16
                entries.append(
                    (name[:-6] + "scale", "F32", [], b"", struct.pack("<f", mult))
                )
                expected[key] = mult
            elif not suffix.endswith(".scale"):
                tensors[key] = np.zeros(4, dtype="f2" if layer else "f4")
                if layer == 0 or (layer == 1 and suffix == "attn_conv.base"):
                    values = np.arange(4, dtype="f").tobytes()
                    entries.append((name, "F32", [4], b"", values))
                elif layer > 0 and suffix == "attn_norm.weight":
                    # NumPy lacks a native BF16 dtype. Store its bits as U16
                    # and label the safetensors header below.
                    tensors[key] = np.zeros(4, dtype="u2")
                    entries.append((name, "BF16", [4], b"", b"\x80\x3f" * 4))
    data = save(tensors)
    size = int.from_bytes(data[:8], "little")
    header = data[8 : 8 + size].replace(b'"U16"', b'"BF16"')
    header += b" " * (-len(header) % 8)
    (stock / "model.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header + data[8 + size:]
    )
    (stock / "config.json").write_text('{"model_type": "qwen3"}')
    path = root / "mini.df2patch"
    _make_mini_df2patch(path, entries)
    return stock, path, tensors, entries, expected


class Int4Tests(unittest.TestCase):
    def test_nvfp4_codes_and_scaling(self):
        codes = np.array([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE], "u1")
        numbers = np.array(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], "f"
        )
        blocks = np.array([[0, 1, 7, 8, 0x38, 0x3C, 0x78, 0x7E, 0xB8]], "u1")
        scales = np.array([0, 1 / 512, 7 / 512, 1 / 64, 1, 1.5, 256, 448, -1], "f")
        w = dequantize_nvfp4(np.tile(codes, (1, blocks.size)), blocks, 0.125)
        self.assertEqual(w.dtype, np.float32)
        expected = numbers * scales[:, None] * 0.125
        np.testing.assert_array_equal(w.reshape(-1, 16), expected)
        np.testing.assert_array_equal(np.signbit(w.reshape(-1, 16)), np.signbit(expected))
        invalid = dequantize_nvfp4(codes[None], np.array([[127]], "u1"), 1)
        self.assertTrue(np.isnan(invalid).all())

    def test_fractional_quantization(self):
        rng = np.random.default_rng(23)
        w = rng.uniform(-4, 2, (4, 512)).astype("f")
        w[0, :256] = 0
        w[0, 256:] = -2.5
        w[1] -= 3
        w[2, :256] = np.tile(np.arange(16) - 7.25, 16)
        w[3] *= 1e-8
        with np.errstate(divide="raise", invalid="raise"):
            packed, offset, scale = quantize_int4(w)
        self.assertEqual((packed.shape, packed.dtype), ((4, 256), np.uint8))
        for a in (offset, scale):
            self.assertEqual((a.shape, a.dtype), ((4, 2), np.float16))
            self.assertTrue(np.isfinite(a).all())
        self.assertTrue((scale > 0).all())
        self.assertTrue((offset[1] < -15).all())
        self.assertEqual(offset[2, 0], -7.25)
        self.assertEqual(packed[2, :3].tolist(), [0x10, 0x32, 0x54])
        restored = _unpack(packed, offset, scale)
        np.testing.assert_array_equal(restored[0], w[0])
        error = np.abs(restored - w).reshape(4, 2, 256).max(-1)
        self.assertTrue((error <= scale.astype("f") * 0.501).all())
        with self.assertRaises(ValueError):
            quantize_int4(w[:, :-1])
        # Closely spaced, one-sided values can overflow a naive FP16 offset.
        narrow = np.full((1, 256), 0.01, dtype="f")
        narrow[0, 0] += 1e-9
        np.testing.assert_allclose(_unpack(*quantize_int4(narrow)), narrow, rtol=0.001)

    def test_install_all_projections(self):
        with tempfile.TemporaryDirectory() as tmp:
            stock, path, tensors, entries, expected = _int4_fixture(Path(tmp))
            before = (stock / "model.safetensors").read_bytes()
            self.assertEqual(len(entries), 83)
            self.assertEqual(apply_patch(path, stock), 83)
            out = resolve_int4_assistant("ko", stock)
            self.assertEqual((stock / "model.safetensors").read_bytes(), before)
            self.assertEqual(
                (out / "config.json").read_bytes(), (stock / "config.json").read_bytes()
            )
            model = out / "model.safetensors"
            with model.open("rb") as fp:
                size = int.from_bytes(fp.read(8), "little")
                header = json.loads(fp.read(size))
                data = fp.read()
            with safe_open(str(model), framework="np") as f:
                self.assertEqual(set(f.keys()), set(tensors))
                for key, old in tensors.items():
                    view = f.get_slice(key)
                    self.assertEqual(view.get_shape(), list(old.shape))
                    if old.dtype == np.uint16:
                        self.assertEqual(view.get_dtype(), "BF16")
                        start, end = header[key]["data_offsets"]
                        self.assertEqual(data[start:end], b"\x80\x3f" * 4)
                        continue
                    actual = f.get_tensor(key)
                    self.assertEqual(actual.dtype, old.dtype)
                    self.assertTrue(np.isfinite(actual).all())
                    if key.rsplit(".", 1)[0] in expected:
                        continue
                    if key.startswith("layers.0.") or key == (
                        "layers.1.attention_conv.base_kernel"
                    ):
                        np.testing.assert_array_equal(actual, np.arange(4))
                    else:
                        np.testing.assert_array_equal(actual, old)
                for key, mult in expected.items():
                    q, z, s = [
                        f.get_tensor(key + ".weight_" + x)
                        for x in ("packed", "offset", "scale")
                    ]
                    w = _unpack(q, z, s)
                    reference = np.tile([6.0, -6.0], (256, 256)) * mult
                    reference[128:, :256] *= 0.5
                    reference[:, 256:] *= 2
                    np.testing.assert_allclose(w, reference, rtol=0.001)

    def test_cli_checksums_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            stock, path, _, _, _ = _int4_fixture(Path(tmp))
            args = ["--format", "int4", "--source", str(stock), "--patch", str(path)]
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                converter.main(args)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.object(converter, "PATCH_SHA256", digest):
                converter.main(args)
            out = resolve_int4_assistant("KO", stock)
            before = (out / "model.safetensors").read_bytes()
            path.write_bytes(path.read_bytes()[:-1] + b"\xff")
            with self.assertRaisesRegex(ValueError, "Patch SHA256 mismatch"):
                apply_patch(path, stock, out, overwrite=True, format="int4")
            self.assertEqual((out / "model.safetensors").read_bytes(), before)
            self.assertFalse(out.with_suffix(".tmp").exists())

    def test_unchanged_nvfp4_scalar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock, path, _, entries, _ = _int4_fixture(root)
            q_proj = next(e for e in entries if e[0] == "dflash.blk.0.attn_q.weight")
            _make_mini_df2patch(path, [q_proj])
            key = "layers.0.self_attn.q_proj.weight_scale_2"
            source = root / "nvfp4"
            source.mkdir()
            values = {key: np.array(0.25, dtype="f")}
            save_file(values, str(source / "model.safetensors"))
            with patch.object(converter, "ASSISTANT", source):
                self.assertEqual(apply_patch(path, stock), 1)
            model = resolve_int4_assistant("ko", stock) / "model.safetensors"
            with safe_open(str(model), framework="np") as f:
                scale = f.get_tensor("layers.0.self_attn.q_proj.weight_scale")
                self.assertAlmostEqual(float(scale[0, 0]), 3 / 15, places=4)
            response = io.BytesIO(save(values))
            response.headers = {"Content-Range": "bytes 0-1048575/123456789"}
            with patch.object(converter, "ASSISTANT", root), patch(
                "urllib.request.urlopen", return_value=response
            ):
                self.assertEqual(converter._stock_nvfp4_scales({key}), {key: 0.25})

    def test_int4_shortcuts(self):
        stock = Path("models/INT4-assistant")
        ko = Path("models/INT4-assistant-KO-DFlash2")
        with patch.dict("os.environ", {"QALT_ASSISTANT": "ko"}):
            self.assertEqual(resolve_int4_assistant(None, stock), ko)
            self.assertEqual(resolve_int4_assistant("stock", stock), stock)
            self.assertEqual(resolve_int4_assistant(Path("KO"), stock), ko)
            self.assertEqual(resolve_int4_assistant("custom", stock), Path("custom"))

    @unittest.skipUnless(
        (INT4_ASSISTANT / "model.safetensors").is_file(), "No local INT4 assistant"
    )
    def test_real_int4_layout(self):
        index = json.loads((INT4_ASSISTANT / "model.safetensors.index.json").read_bytes())
        config = json.loads((INT4_ASSISTANT / "packed_quant_config.json").read_bytes())
        self.assertEqual(config["group_size"], 256)
        self.assertEqual(config["packing_order"], "low_nibble_even_col")
        dims = {
            "attn_q": (4096, 6656),
            "attn_k": (1024, 6656),
            "attn_v": (1024, 6656),
            "attn_output": (6656, 4096),
            "ffn_gate": (19968, 6656),
            "ffn_up": (19968, 6656),
            "ffn_down": (6656, 19968),
        }
        with safe_open(str(INT4_ASSISTANT / "model.safetensors"), framework="np") as f:
            self.assertEqual(set(f.keys()), set(index["weight_map"]))
            self.assertEqual(len(f.keys()), 153)
            for layer in range(5):
                for suffix in BASALT_TO_HF:
                    key, kind = converter._map_tensor_name(f"dflash.blk.{layer}.{suffix}")
                    if kind == "nvfp4":
                        n, k = dims[suffix.split(".")[0]]
                        for name, dtype, cols in (
                            ("packed", "U8", k // 2),
                            ("offset", "F16", k // 256),
                            ("scale", "F16", k // 256),
                        ):
                            view = f.get_slice(key + ".weight_" + name)
                            self.assertEqual(view.get_dtype(), dtype)
                            self.assertEqual(view.get_shape(), [n, cols])
                    elif suffix.endswith(".scale"):
                        self.assertIn(key.removesuffix("_scale_2") + "_packed", f.keys())
                    else:
                        view = f.get_slice(key)
                        self.assertEqual(view.get_dtype(), "BF16")
                        if "_conv" in suffix:
                            shape = (
                                [2, 2, 6656] if suffix.endswith(".base") else [1664, 6656]
                            )
                        else:
                            head = suffix in ("attn_k_norm.weight", "attn_q_norm.weight")
                            shape = [128] if head else [6656]
                        self.assertEqual(view.get_shape(), shape)
            offsets = f.get_tensor("layers.0.self_attn.q_proj.weight_offset")
            self.assertTrue((offsets < 0).all())
            self.assertAlmostEqual(float(np.median(offsets)), -7.5, delta=0.1)


if __name__ == "__main__":
    unittest.main()
