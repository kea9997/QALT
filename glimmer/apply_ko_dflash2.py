"""Install the Korean-distilled DFlash-2 drafter in NVFP4 or fractional INT4.

Credits:
    bjh1004/Muse-Glimmer-1.5-KO-DFlash2-Basalt-Patch (Apache-2.0)
    https://huggingface.co/bjh1004/Muse-Glimmer-1.5-KO-DFlash2-Basalt-Patch

Only the 5-block DFlash-2 speculative drafter is modified; the 30B target model
remains 100% untouched (lossless speculative verification).
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np
from safetensors import safe_open

from .download_nvfp4 import REPOS, ROOT
from .nvfp4 import ASSISTANT, KO_ASSISTANT

HF_REPO = "bjh1004/Muse-Glimmer-1.5-KO-DFlash2-Basalt-Patch"
PATCH_NAME = "muse-glimmer-1.5-ko-dflash2-v1.df2patch"
PATCH_URL = f"https://huggingface.co/{HF_REPO}/resolve/main/{PATCH_NAME}"
PATCH_SHA256 = "70b70aa86c22412cf5bb0656add714d3be88c133856f5d0e5a14129b3759b903"

PATCH_MAGIC = b"DF2PATCH"
PATCH_VERSION = 1
CHUNK_BYTES = 16 << 20
INT4_ASSISTANT = Path.home() / ".local/share/muse-glimmer-15/models/INT4-assistant"
if not INT4_ASSISTANT.is_dir():
    INT4_ASSISTANT = ROOT / "INT4-assistant"
INT4_KO_ASSISTANT = INT4_ASSISTANT.with_name("INT4-assistant-KO-DFlash2")


def resolve_int4_assistant(arg=None, default_stock=INT4_ASSISTANT):
    """Resolve an INT4 assistant selector relative to the stock model directory."""
    if arg is None:
        arg = os.environ.get("QALT_ASSISTANT", "")
    text = str(arg).strip()
    if text.lower() in ("", "stock"):
        return Path(default_stock)
    if text.lower() == "ko":
        return Path(default_stock).with_name(INT4_KO_ASSISTANT.name)
    return Path(text)


BASALT_TO_HF = {
    "attn_conv.base": ("attention_conv.base_kernel", "raw"),
    "attn_conv.weight": ("attention_conv.kernel_projection.weight", "raw"),
    "ffn_conv.base": ("mlp_conv.base_kernel", "raw"),
    "ffn_conv.weight": ("mlp_conv.kernel_projection.weight", "raw"),
    "attn_norm.weight": ("input_layernorm.weight", "raw"),
    "post_attention_norm.weight": ("post_attention_layernorm.weight", "raw"),
    "attn_q_norm.weight": ("self_attn.q_norm.weight", "raw"),
    "attn_k_norm.weight": ("self_attn.k_norm.weight", "raw"),
    "attn_q.weight": ("self_attn.q_proj", "nvfp4"),
    "attn_k.weight": ("self_attn.k_proj", "nvfp4"),
    "attn_v.weight": ("self_attn.v_proj", "nvfp4"),
    "attn_output.weight": ("self_attn.o_proj", "nvfp4"),
    "ffn_gate.weight": ("mlp.gate_proj", "nvfp4"),
    "ffn_up.weight": ("mlp.up_proj", "nvfp4"),
    "ffn_down.weight": ("mlp.down_proj", "nvfp4"),
    "attn_q.scale": ("self_attn.q_proj.weight_scale_2", "raw"),
    "attn_k.scale": ("self_attn.k_proj.weight_scale_2", "raw"),
    "attn_v.scale": ("self_attn.v_proj.weight_scale_2", "raw"),
    "attn_output.scale": ("self_attn.o_proj.weight_scale_2", "raw"),
    "ffn_gate.scale": ("mlp.gate_proj.weight_scale_2", "raw"),
    "ffn_up.scale": ("mlp.up_proj.weight_scale_2", "raw"),
    "ffn_down.scale": ("mlp.down_proj.weight_scale_2", "raw"),
}


def forward_swizzle(ws_bytes: bytes, n_dim: int, k_dim: int) -> bytes:
    """Convert HF row-major FP8 scales to Basalt/cuBLASLt NVFP4_PLANES layout."""
    ws = np.frombuffer(ws_bytes, dtype=np.uint8).reshape(n_dim, k_dim // 16)
    swiz = np.ascontiguousarray(
        ws.reshape(n_dim // 128, 4, 32, k_dim // 64, 4).transpose(0, 3, 2, 1, 4)
    )
    return swiz.tobytes()


def inverse_swizzle(swiz_bytes: bytes, n_dim: int, k_dim: int) -> bytes:
    """Convert Basalt/cuBLASLt NVFP4_PLANES scales back to HF row-major layout."""
    swiz = np.frombuffer(swiz_bytes, dtype=np.uint8).reshape(
        n_dim // 128, k_dim // 64, 32, 4, 4
    )
    ws = np.ascontiguousarray(swiz.transpose(0, 3, 2, 1, 4)).reshape(n_dim, k_dim // 16)
    return ws.tobytes()


_E2M1 = np.array(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
    dtype=np.float32,
)


def _e4m3_lut():
    # E4M3FN retains exponent 15 for finite values through 448 (0x7e).
    code = np.arange(128, dtype=np.int32)
    values = np.where(
        code < 8, code / 512, np.ldexp(1 + (code & 7) / 8, (code >> 3) - 7)
    ).astype(np.float32)
    values[127] = np.nan
    return np.concatenate((values, -values))


_E4M3 = _e4m3_lut()


def dequantize_nvfp4(packed, block_scales, weight_scale_2):
    """Decode row-major NVFP4 after inverse_swizzle, with one scale per 16 columns."""
    n, half_k = packed.shape
    if half_k % 8 or block_scales.shape != (n, half_k // 8):
        raise ValueError("Invalid NVFP4 block dimensions")
    w = np.empty((n, half_k * 2), dtype=np.float32)
    w[:, 0::2] = _E2M1[packed & 15]
    w[:, 1::2] = _E2M1[packed >> 4]
    w.reshape(n, -1, 16)[:] *= _E4M3[block_scales][..., None]
    w *= np.float32(weight_scale_2)
    return w


def quantize_int4(weights):
    """Fit each group of 256 to (q + offset) * scale using stored FP16 metadata."""
    w = np.asarray(weights, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] % 256 or not np.isfinite(w).all():
        raise ValueError("Expected finite [N, K] weights with K divisible by 256")
    groups = w.reshape(len(w), -1, 256)
    lo, hi = groups.min(-1), groups.max(-1)
    # A constant group can use code zero and encode the value in the offset.
    # Keep unit code increments representable in FP16 even for narrow ranges.
    scale = np.where(hi == lo, 1.0, (hi - lo) / 15)
    scale = np.maximum(scale, np.abs(lo) / 1024)
    scale = np.maximum(scale, np.float32(2**-24)).astype(np.float16)
    step = scale.astype(np.float32)
    offset = (lo / step).astype(np.float16)
    if not np.isfinite(scale).all() or not np.isfinite(offset).all():
        raise ValueError("INT4 metadata exceeds FP16 range")
    q = groups / step[..., None]
    q -= offset.astype(np.float32)[..., None]
    np.rint(q, out=q)
    np.clip(q, 0, 15, out=q)
    q = q.reshape(w.shape).astype(np.uint8)
    return q[:, ::2] | (q[:, 1::2] << 4), offset, scale


def verify_file_sha256(path: Path, expected_sha256: str) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            h.update(chunk)
    digest = h.hexdigest().lower()
    if digest != expected_sha256.lower():
        raise ValueError(
            f"SHA256 mismatch for {path.name}: {digest} != {expected_sha256}"
        )
    return digest


def download_patch(
    dest_path: Path,
    url: str = PATCH_URL,
    expected_sha256: str = PATCH_SHA256,
) -> Path:
    dest_path = Path(dest_path)
    if dest_path.is_file():
        print(f"Checking cached patch {dest_path.name}...", flush=True)
        try:
            verify_file_sha256(dest_path, expected_sha256)
            return dest_path
        except ValueError:
            print("Cached patch checksum mismatch; re-downloading.", flush=True)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "QALT-KO-DFlash2/1.0"})
    print(f"Downloading {PATCH_NAME} from {HF_REPO} (~1.43 GiB)...", flush=True)
    h = hashlib.sha256()
    done = 0
    last_pct = -1
    try:
        with (
            urllib.request.urlopen(req, timeout=60) as resp,
            part_path.open("wb") as out,
        ):
            total = int(resp.headers.get("Content-Length") or 0)
            while chunk := resp.read(4 << 20):
                out.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if total > 0:
                    pct = int(done * 100 / total)
                    if pct >= last_pct + 10 or pct == 100:
                        print(
                            f"  {pct:3d}% ({done >> 20}/{total >> 20} MiB)", flush=True
                        )
                        last_pct = pct
        digest = h.hexdigest().lower()
        if digest != expected_sha256.lower():
            raise ValueError(
                f"Downloaded patch SHA256 mismatch: {digest} != {expected_sha256}"
            )
        part_path.replace(dest_path)
    except Exception:
        if part_path.exists():
            part_path.unlink()
        raise
    return dest_path


def _map_tensor_name(name: str) -> tuple[str, str]:
    if not name.startswith("dflash."):
        raise ValueError(f"Refusing non-dflash tensor entry: {name!r}")
    if name == "dflash.hidden_norm.weight":
        return "hidden_norm.weight", "raw"
    if name == "dflash.norm.weight":
        return "norm.weight", "raw"
    parts = name.split(".")
    if len(parts) < 4 or parts[1] != "blk":
        raise ValueError(f"Unexpected DF2PATCH tensor name: {name!r}")
    blk = int(parts[2])
    suf = ".".join(parts[3:])
    if suf not in BASALT_TO_HF:
        raise KeyError(f"Unknown DF2PATCH tensor suffix: {suf!r} ({name})")
    hf_suf, kind = BASALT_TO_HF[suf]
    return f"layers.{blk}.{hf_suf}", kind


def _stock_nvfp4_scales(keys):
    """DF2PATCH contains deltas. Unchanged FP32 scalars only exist in NVFP4."""
    path = ASSISTANT / "model.safetensors"
    if path.is_file():
        with safe_open(str(path), framework="np") as f:
            return {key: f.get_tensor(key).item() for key in keys}

    # Safetensors stores F32 before BF16 and U8. Normally the header and
    # all scalars fit in one small range of the pinned stock checkpoint.
    repo = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
    url = f"https://huggingface.co/{repo}/resolve/{REPOS[repo]}/model.safetensors"

    def read_range(start, end):
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end-1}"})
        with urllib.request.urlopen(req, timeout=60) as response:
            if not response.headers.get("Content-Range", "").startswith(
                f"bytes {start}-"
            ):
                raise ValueError(f"NVFP4 scalar range unavailable. Install {path}")
            return response.read(end - start)

    print(f"Reading {len(keys)} unchanged NVFP4 scales from {repo}...", flush=True)
    prefix = read_range(0, 1 << 20)
    base = 8 + int.from_bytes(prefix[:8], "little")
    header = json.loads(prefix[8:base])
    scales = {}
    for key in keys:
        info = header[key]
        start, end = info["data_offsets"]
        if info["dtype"] != "F32" or end - start != 4:
            raise ValueError(f"Expected FP32 scalar for {key}")
        data = prefix[base + start : base + end]
        if len(data) != 4:
            data = read_range(base + start, base + end)
        scales[key] = np.frombuffer(data, "<f4").item()
    return scales


def _raw_tensor(item, payload, target):
    """Basalt stores the HF byte order, with dimensions listed fastest first."""
    if np.prod(item["shape"]) != np.prod(target["shape"]):
        raise ValueError(f"Shape mismatch for {item['name']}")
    src = str(item.get("type", "")).upper().replace("FLOAT", "F")
    dst = target["dtype"]
    formats = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}
    if src not in formats:
        # The NVFP4 assistant stores all convolution and norm tensors as BF16.
        src = "BF16"
    values = np.frombuffer(payload, formats[src])
    if values.size != np.prod(target["shape"]):
        raise ValueError(f"Invalid payload size for {item['name']}")
    if src == "BF16":
        values = (values.astype("<u4") << 16).view("<f4")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite tensor {item['name']}")
    if src == dst:
        return payload
    if dst == "BF16":
        bits = values.astype("<f4").view("<u4")
        # Round to nearest, ties to even.
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()
    converted = values.astype(formats[dst])
    if not np.isfinite(converted).all():
        raise ValueError(f"Tensor exceeds {dst} range: {item['name']}")
    return converted.tobytes()


def _patch_int4(tensors, read_payload, hdr, write_key):
    # A scale may follow its matrix in the manifest. Resolve all scales first.
    matrices, scales, raw = {}, {}, {}
    for item in tensors:
        key, kind = _map_tensor_name(item["name"])
        if key in matrices or key in raw or key in scales:
            raise ValueError(f"Duplicate patch entry for {key}")
        if kind == "nvfp4":
            matrices[key] = item
        elif key.endswith(".weight_scale_2"):
            scales[key] = np.frombuffer(read_payload(item), "<f4").item()
        else:
            raw[key] = item

    required = {key + ".weight_scale_2" for key in matrices}
    if scales.keys() - required:
        raise ValueError("NVFP4 scalar without a corresponding projection")
    missing = required - scales.keys()
    if missing:
        scales.update(_stock_nvfp4_scales(missing))

    for key, item in raw.items():
        write_key(key, _raw_tensor(item, read_payload(item), hdr[key]))

    for key, item in matrices.items():
        k, n = item["shape"]
        if n <= 0 or n % 128 or k <= 0 or k % 256:
            raise ValueError(f"Invalid INT4 projection shape for {key}")
        mult = scales[key + ".weight_scale_2"]
        if not np.isfinite(mult) or mult <= 0:
            raise ValueError(f"Invalid weight_scale_2 for {key}")
        outputs = {
            key + ".weight_packed": ("U8", [n, k // 2]),
            key + ".weight_offset": ("F16", [n, k // 256]),
            key + ".weight_scale": ("F16", [n, k // 256]),
        }
        for name, (dtype, shape) in outputs.items():
            if hdr[name]["dtype"] != dtype or hdr[name]["shape"] != shape:
                raise ValueError(f"Expected {dtype} {shape} for {name}")

        payload = memoryview(read_payload(item))
        size = n * k // 2
        packed = np.frombuffer(payload[:size], np.uint8).reshape(n, k // 2)
        ws = inverse_swizzle(payload[size:], n, k)
        blocks = np.frombuffer(ws, np.uint8).reshape(n, k // 16)
        # Bound FP32 working memory even for the 19968 x 6656 MLP matrices.
        for row in range(0, n, 128):
            rows = slice(row, row + 128)
            w = dequantize_nvfp4(packed[rows], blocks[rows], mult)
            for name, values in zip(outputs, quantize_int4(w)):
                write_key(name, values.tobytes(), row)
    return len(tensors)


def _patch_safetensors(
    patch_path: Path, st_path: Path, align_l0_kv_scale: bool = True, *, format="nvfp4"
) -> int:
    with patch_path.open("rb") as pf, st_path.open("r+b") as sf:
        head = pf.read(16)
        if len(head) < 16:
            raise ValueError(f"{patch_path}: truncated DF2PATCH header")
        magic, ver, mlen = struct.unpack("<8sII", head)
        if magic != PATCH_MAGIC or ver != PATCH_VERSION:
            raise ValueError(f"Invalid DF2PATCH header: magic={magic!r}, ver={ver}")
        manifest_raw = pf.read(mlen)
        if len(manifest_raw) != mlen:
            raise ValueError(f"{patch_path}: truncated DF2PATCH manifest")
        manifest = json.loads(manifest_raw.decode("utf-8"))
        tensors = manifest.get("tensors")
        if not isinstance(tensors, list) or not tensors:
            raise ValueError(f"{patch_path}: empty tensor list")
        data_base = 16 + mlen

        hlen = int.from_bytes(sf.read(8), "little")
        hdr = json.loads(sf.read(hlen).decode("utf-8"))
        st_base = 8 + hlen

        def read_key(key: str) -> bytes:
            start, end = hdr[key]["data_offsets"]
            sf.seek(st_base + start)
            return sf.read(end - start)

        def write_key(key: str, buf: bytes, row=None) -> None:
            start, end = hdr[key]["data_offsets"]
            if row is not None:
                stride = (end - start) // hdr[key]["shape"][0]
                start += row * stride
                end = min(end, start + 128 * stride)
            if len(buf) != end - start:
                raise ValueError(
                    f"Size mismatch writing {key}: {len(buf)} != {end - start}"
                )
            sf.seek(st_base + start)
            sf.write(buf)

        def read_payload(item):
            name = item["name"]
            pf.seek(data_base + int(item["payload_offset"]))
            nbytes = int(item["bytes"])
            payload = pf.read(nbytes)
            if len(payload) != nbytes:
                raise EOFError(f"Short read for {name}")
            got_patch = hashlib.sha256(payload).hexdigest()
            if got_patch != item["patch_sha256"]:
                raise ValueError(
                    f"Patch SHA256 mismatch for {name}: {got_patch} != {item['patch_sha256']}"
                )
            return payload

        if format == "int4":
            return _patch_int4(tensors, read_payload, hdr, write_key)

        # Phase 1: strictly verify every stock_sha256, patch_sha256, and swizzle round-trip
        jobs = []
        for item in tensors:
            name = item["name"]
            hf_key, kind = _map_tensor_name(name)
            if kind == "raw":
                stock_bytes = read_key(hf_key)
            else:
                k_dim, n_dim = item["shape"]
                stock_bytes = read_key(f"{hf_key}.weight") + forward_swizzle(
                    read_key(f"{hf_key}.weight_scale"), n_dim, k_dim
                )
            got_stock = hashlib.sha256(stock_bytes).hexdigest()
            if got_stock != item["stock_sha256"]:
                raise ValueError(
                    f"Stock SHA256 mismatch for {name}: {got_stock} != {item['stock_sha256']}"
                )

            payload = read_payload(item)
            if kind == "nvfp4":
                k_dim, n_dim = item["shape"]
                w_len = n_dim * k_dim // 2
                w_bytes = payload[:w_len]
                swiz_bytes = payload[w_len:]
                ws_bytes = inverse_swizzle(swiz_bytes, n_dim, k_dim)
                rt_hash = hashlib.sha256(
                    w_bytes + forward_swizzle(ws_bytes, n_dim, k_dim)
                ).hexdigest()
                if rt_hash != item["patch_sha256"]:
                    raise ValueError(f"Round-trip swizzle mismatch for {name}")
                jobs.append((hf_key, kind, (w_bytes, ws_bytes)))
            else:
                jobs.append((hf_key, kind, payload))

        # Phase 2: write validated tensors
        for hf_key, kind, data in jobs:
            if kind == "nvfp4":
                w_bytes, ws_bytes = data
                write_key(f"{hf_key}.weight", w_bytes)
                write_key(f"{hf_key}.weight_scale", ws_bytes)
            else:
                write_key(hf_key, data)

        # QALT's fused DraftLayer.kv prefill expects k_proj.weight_scale_2 == v_proj.weight_scale_2.
        # L0 k_proj feeds directly into scale-invariant k_norm (RMSNorm), so aligning this
        # 0.12% scalar delta preserves the drafter behavior and keeps the 30B target untouched.
        k_key = "layers.0.self_attn.k_proj.weight_scale_2"
        v_key = "layers.0.self_attn.v_proj.weight_scale_2"
        if align_l0_kv_scale and k_key in hdr and v_key in hdr:
            v_bytes = read_key(v_key)
            k_bytes = read_key(k_key)
            if k_bytes != v_bytes:
                write_key(k_key, v_bytes)

        sf.flush()
    return len(jobs)


def _install_paths(stock_dir, out_dir, format):
    if format not in ("auto", "int4", "nvfp4"):
        raise ValueError(f"Unsupported assistant format: {format}")
    if stock_dir is None:
        use_int4 = format == "int4" or (
            format == "auto"
            and not (ASSISTANT / "model.safetensors").is_file()
            and (INT4_ASSISTANT / "model.safetensors").is_file()
        )
        stock_dir = INT4_ASSISTANT if use_int4 else ASSISTANT
    stock_dir = Path(stock_dir)
    stock_st = stock_dir / "model.safetensors"
    if not stock_st.is_file():
        raise FileNotFoundError(f"Stock assistant safetensors not found: {stock_st}")
    with safe_open(str(stock_st), framework="np") as f:
        int4 = any(k.endswith((".weight_packed", ".weight_offset")) for k in f.keys())
    detected = "int4" if int4 else "nvfp4"
    if format not in ("auto", detected):
        raise ValueError(f"--format {format} requires a matching stock assistant")
    if out_dir is None:
        out_dir = resolve_int4_assistant("ko", stock_dir) if int4 else KO_ASSISTANT
    return stock_dir, Path(out_dir), detected


def apply_patch(
    patch_path: Path,
    stock_dir: Path | None = None,
    out_dir: Path | None = None,
    *,
    overwrite: bool = False,
    align_l0_kv_scale: bool = True,
    format: str = "auto",
) -> int:
    patch_path = Path(patch_path)
    stock_dir, out_dir, format = _install_paths(stock_dir, out_dir, format)
    if out_dir.resolve() == stock_dir.resolve():
        raise ValueError("--out-dir must differ from --stock-dir")
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"{out_dir} already exists and is non-empty (pass --overwrite to replace)"
        )
    stage_dir = out_dir.with_name(out_dir.name + ".tmp")
    backup_dir = out_dir.with_name(out_dir.name + ".bak")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    try:
        shutil.copytree(stock_dir, stage_dir)
        patched_st = stage_dir / "model.safetensors"
        count = _patch_safetensors(
            patch_path, patched_st, align_l0_kv_scale=align_l0_kv_scale, format=format
        )
        with safe_open(str(patched_st), framework="np") as f:
            if not list(f.keys()):
                raise ValueError("Patched safetensors contains no tensors")
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        if out_dir.exists():
            out_dir.rename(backup_dir)
        stage_dir.rename(out_dir)
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        if not out_dir.exists() and backup_dir.exists():
            backup_dir.rename(out_dir)
        raise
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--patch",
        type=Path,
        default=None,
        help="Path to an already downloaded muse-glimmer-1.5-ko-dflash2-v1.df2patch",
    )
    parser.add_argument("--format", choices=("auto", "nvfp4", "int4"), default="auto")
    parser.add_argument("--stock-dir", "--source", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--keep-patch",
        action="store_true",
        help="Keep the downloaded 1.43 GiB .df2patch cache after conversion",
    )
    args = parser.parse_args(argv)
    args.stock_dir, args.out_dir, args.format = _install_paths(
        args.stock_dir, args.out_dir, args.format
    )

    downloaded = False
    if args.patch is None:
        patch_path = ROOT / ".cache" / PATCH_NAME
        download_patch(patch_path)
        downloaded = True
    else:
        patch_path = args.patch
        if not patch_path.is_file():
            parser.error(f"Patch file not found: {patch_path}")
        if args.format == "int4":
            verify_file_sha256(patch_path, PATCH_SHA256)

    print(f"Applying {patch_path.name} -> {args.out_dir} ...", flush=True)
    count = apply_patch(
        patch_path,
        stock_dir=args.stock_dir,
        out_dir=args.out_dir,
        overwrite=args.overwrite,
        format=args.format,
    )
    if downloaded and not args.keep_patch and patch_path.exists():
        patch_path.unlink()
        try:
            patch_path.parent.rmdir()
        except OSError:
            pass
    print(f"Installed KO-DFlash2 drafter ({count} tensors verified): {args.out_dir}")
    if args.format == "int4":
        print(f'Run with --assistant "{args.out_dir}"')
        return
    print("Next steps:")
    print(r"  Chat:  .\qalt-glimmer.cmd --assistant ko --chat")
    print(
        r"  API:   .\.venv\Scripts\python.exe -X utf8 -m glimmer.local_api "
        r"--port 18090 --idle 0 --assistant ko --dashboard-port 8089"
    )
    print("  Or set QALT_ASSISTANT=ko (unset or pass --assistant stock to revert).")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, EOFError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
