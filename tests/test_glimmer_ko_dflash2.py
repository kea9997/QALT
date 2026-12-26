"""CPU unit tests for the KO-DFlash2 DF2PATCH converter and assistant shortcuts."""

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from glimmer.apply_ko_dflash2 import (
    PATCH_MAGIC,
    PATCH_VERSION,
    apply_patch,
    forward_swizzle,
    inverse_swizzle,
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


if __name__ == "__main__":
    unittest.main()
