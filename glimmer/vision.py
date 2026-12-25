"""On-demand streaming Muse Glimmer 1.5 vision encoder for SM120.

Keeps 0 MiB permanent VRAM overhead: model-00005-of-00005.safetensors is
memory-mapped lazily and every GPU workspace buffer is allocated transiently
and freed on exit.
"""

from __future__ import annotations

import base64
import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .sm120 import P

IMAGE_START_TOKEN = "<|image_start|>"
IMAGE_TOKEN = "<|patch|>"
IMAGE_END_TOKEN = "<|image_end|>"
IMAGE_TOKEN_ID = 200092

PATCH_SIZE = 14
TEMPORAL_PATCH_SIZE = 2
MERGE_SIZE = 2
MAX_IMAGE_TOKENS = 4096
MAX_IMAGE_BYTES = 20 << 20

V_DIM = 1536
V_MLP = 8960
V_HEADS = 16
V_HEAD_DIM = 96
V_POS_GRID = 32
V_WINDOW_SIZE = V_POS_GRID * PATCH_SIZE  # 448
V_EPS = 1e-5
V_ROPE_THETA = 10000.0
ADAPTER_IN = V_DIM * MERGE_SIZE * MERGE_SIZE  # 6144
ADAPTER_HIDDEN = 4096
TEXT_DIM = 6656
MLP_CHUNK = 2048

_IMAGE_PART_TYPES = frozenset(("image_url", "input_image", "image"))
_DATA_URL_PREFIX = "data:image/"


@dataclass(frozen=True)
class PreprocessedImage:
    pixel_values_u16: np.ndarray  # (num_patches, 1176) uint16 BF16
    grid_thw: tuple[int, int, int]  # (1, grid_h, grid_w)
    num_tokens: int  # (grid_h * grid_w) // (MERGE_SIZE ** 2)
    digest: bytes  # SHA-256 of raw decoded image bytes


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Convert float32 ndarray to BF16 bit pattern (uint16, round-to-nearest-even)."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    u32 = a.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding = np.uint32(0x7FFF) + lsb
    return ((u32 + rounding) >> 16).astype(np.uint16)


def bf16_u16_to_f32(x: np.ndarray) -> np.ndarray:
    """Convert BF16 bit pattern (uint16) to float32 ndarray."""
    return (np.asarray(x, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def smart_resize(
    height: int,
    width: int,
    patch_size: int = PATCH_SIZE * MERGE_SIZE,
    max_tokens: int = MAX_IMAGE_TOKENS,
) -> tuple[int, int]:
    """Exact port of transformers MuseGlimmerImageProcessor smart_resize."""
    if height <= 0 or width <= 0:
        raise ValueError("Invalid image dimensions")
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    candidates = list(
        set(
            itertools.product(
                [math.floor(ideal_h), math.ceil(ideal_h)],
                [math.floor(ideal_w), math.ceil(ideal_w)],
            )
        )
    )
    candidates = [
        (ph, pw)
        for ph, pw in candidates
        if ph >= 1 and pw >= 1 and ph * pw <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    ph, pw = min(candidates, key=lambda g: abs(g[0] / g[1] - height / width))
    return ph * patch_size, pw * patch_size


def extract_image_url(part: dict) -> str:
    """Extract URL string from an OpenAI/Hermes image content part."""
    ptype = part.get("type")
    if ptype == "image_url":
        val = part.get("image_url")
        if isinstance(val, dict):
            url = val.get("url", "")
        elif isinstance(val, str):
            url = val
        else:
            raise ValueError("Invalid image_url part")
    elif ptype == "input_image":
        val = part.get("image_url", part.get("image", ""))
        url = val.get("url", "") if isinstance(val, dict) else val
    elif ptype == "image":
        val = part.get("image", part.get("image_url", ""))
        url = val.get("url", "") if isinstance(val, dict) else val
    else:
        raise ValueError("Unsupported image part type")
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Empty image URL")
    cleaned = url.strip()
    header, sep, _ = cleaned.partition(",")
    if (
        not cleaned.lower().startswith(_DATA_URL_PREFIX)
        or not sep
        or ";base64" not in header.lower()
    ):
        raise ValueError("Only base64 data:image/* URLs are supported")
    return cleaned


def extract_image_urls(messages: list[dict]) -> list[str]:
    """Collect image URLs from messages in exact render order."""
    urls: list[str] = []
    for m in messages:
        body = m.get("content")
        if not isinstance(body, list):
            continue
        for part in body:
            if isinstance(part, dict) and part.get("type") in _IMAGE_PART_TYPES:
                urls.append(extract_image_url(part))
    return urls


def decode_image_url(
    url: str, max_bytes: int = MAX_IMAGE_BYTES
) -> tuple[Image.Image, bytes]:
    """Decode a data:image/...;base64,... URL strictly (rejects non-data schemes)."""
    if not isinstance(url, str):
        raise TypeError("Image URL must be a string")
    s = url.strip()
    if not s.lower().startswith(_DATA_URL_PREFIX):
        raise ValueError("Only base64 data:image/* URLs are supported")
    header, sep, b64 = s.partition(",")
    if not sep or ";base64" not in header.lower():
        raise ValueError("Image data URL must be base64 encoded")
    if len(b64) > (max_bytes * 4) // 3 + 1024:
        raise ValueError("Image payload exceeds size limit")
    try:
        raw = base64.b64decode(b64, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image data") from exc
    if not raw or len(raw) > max_bytes:
        raise ValueError("Image bytes empty or exceed limit")
    digest = hashlib.sha256(raw).digest()
    try:
        with Image.open(BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im)
            rgb = im.convert("RGB")
            rgb.load()
    except Exception as exc:
        raise ValueError("Failed to decode image bytes") from exc
    return rgb, digest


def preprocess_pil_image(
    img: Image.Image,
    digest: bytes,
    *,
    patch_size: int = PATCH_SIZE,
    temporal_patch_size: int = TEMPORAL_PATCH_SIZE,
    merge_size: int = MERGE_SIZE,
    max_tokens: int = MAX_IMAGE_TOKENS,
) -> PreprocessedImage:
    """Resize, normalize (mean=0.5, std=0.5), and patchify (temporal, channel, H, W)."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    width, height = rgb.size
    target_h, target_w = smart_resize(
        height, width, patch_size=patch_size * merge_size, max_tokens=max_tokens
    )
    if (rgb.width, rgb.height) != (target_w, target_h):
        rgb = rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
    arr = np.asarray(rgb, dtype=np.float32) * (1.0 / 255.0)
    arr = (arr - 0.5) / 0.5  # processor_config.json image_mean=0.5, image_std=0.5
    # (H, W, 3) -> (3, H, W)
    chw = arr.transpose(2, 0, 1)
    grid_h = target_h // patch_size
    grid_w = target_w // patch_size
    patches = chw.reshape(3, grid_h, patch_size, grid_w, patch_size).transpose(
        1, 3, 0, 2, 4
    )
    # (grid_h, grid_w, temporal, channel, p, p) -> (grid_h * grid_w, 1176)
    expanded = np.broadcast_to(
        patches[:, :, None, :, :, :],
        (grid_h, grid_w, temporal_patch_size, 3, patch_size, patch_size),
    )
    flat = expanded.reshape(
        grid_h * grid_w, temporal_patch_size * 3 * patch_size * patch_size
    )
    return PreprocessedImage(
        pixel_values_u16=f32_to_bf16_u16(flat),
        grid_thw=(1, grid_h, grid_w),
        num_tokens=(grid_h * grid_w) // (merge_size * merge_size),
        digest=digest,
    )


def preprocess_image(url: str, max_bytes: int = MAX_IMAGE_BYTES) -> PreprocessedImage:
    rgb, digest = decode_image_url(url, max_bytes=max_bytes)
    return preprocess_pil_image(rgb, digest)


def preprocess_images(urls: list[str]) -> list[PreprocessedImage]:
    return [preprocess_image(u) for u in urls]


def _interp_axis_taps_weights(
    index: np.ndarray,
    size: np.ndarray,
    side: int,
    *,
    align_corners: bool = False,
    padding: str = "zeros",
) -> tuple[np.ndarray, np.ndarray]:
    idx = index.astype(np.float32)
    sz = size.astype(np.float32)
    if align_corners:
        src = idx * (side - 1) / np.maximum(sz - 1, 1.0)
    else:
        src = (idx + 0.5) * side / sz - 0.5
    floor = np.floor(src)
    offsets = np.array([0, 1], dtype=np.int64)
    raw_taps = floor.astype(np.int64)[:, None] + offsets[None, :]
    taps = np.clip(raw_taps, 0, side - 1)
    dist = np.abs(src[:, None] - floor[:, None] - offsets[None, :].astype(np.float32))
    weights = np.maximum(1.0 - dist, 0.0).astype(np.float32)
    if padding == "zeros":
        weights = weights * ((raw_taps >= 0) & (raw_taps <= side - 1)).astype(
            np.float32
        )
    return taps, weights


def interp_indices_and_weights(
    grid_thw_swapped: np.ndarray,
    num_grid_per_side: int = V_POS_GRID,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy port of get_vision_interpolation_indices_and_weights.

    Caller passes grid_thw[:, [0, 2, 1]] to match MuseGlimmerVisionPatchEmbedder.
    """
    g = np.asarray(grid_thw_swapped, dtype=np.int64)
    counts = g[:, 0] * g[:, 1] * g[:, 2]
    heights = np.repeat(g[:, 1], counts)
    widths = np.repeat(g[:, 2], counts)
    starts = np.repeat(np.concatenate(([0], np.cumsum(counts)[:-1])), counts)
    within = (np.arange(counts.sum(), dtype=np.int64) - starts) % (heights * widths)
    row = within // widths
    col = within % widths
    h_taps, h_weights = _interp_axis_taps_weights(
        row, heights, num_grid_per_side, align_corners=False, padding="zeros"
    )
    w_taps, w_weights = _interp_axis_taps_weights(
        col, widths, num_grid_per_side, align_corners=False, padding="zeros"
    )
    indices = (h_taps[:, :, None] * num_grid_per_side + w_taps[:, None, :]).reshape(
        -1, 4
    )
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, 4)
    return indices.astype(np.int64), weights.astype(np.float32)


def get_cu_seqlens(grid_thw: np.ndarray) -> np.ndarray:
    g = np.asarray(grid_thw, dtype=np.int64)
    seqlens = np.repeat(g[:, 1] * g[:, 2], g[:, 0])
    return np.concatenate(([0], np.cumsum(seqlens))).astype(np.int32)


def window_index_and_seqlens(
    grid_thw: np.ndarray,
    window_size: int = V_WINDOW_SIZE,
    patch_size: int = PATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy port of get_vision_window_index with spatial_merge_size=1."""
    g = np.asarray(grid_thw, dtype=np.int64)
    win = window_size // patch_size
    win_indices: list[np.ndarray] = []
    cu_window: list[int] = [0]
    offset = 0
    for grid_t, grid_h, grid_w in g.tolist():
        idx = np.arange(grid_t * grid_h * grid_w, dtype=np.int32).reshape(
            grid_t, grid_h, grid_w
        )
        pad_h = win - grid_h % win
        pad_w = win - grid_w % win
        nh = (grid_h + pad_h) // win
        nw = (grid_w + pad_w) // win
        padded = np.pad(
            idx, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant", constant_values=-100
        )
        padded = padded.reshape(grid_t, nh, win, nw, win).transpose(0, 1, 3, 2, 4)
        padded = padded.reshape(grid_t, nh * nw, win, win)
        seqlens = (padded != -100).sum(axis=(2, 3)).reshape(-1)
        flat = padded.reshape(-1)
        valid = flat[flat != -100]
        win_indices.append(valid + offset)
        cu_tmp = np.cumsum(seqlens) + cu_window[-1]
        cu_window.extend(int(v) for v in cu_tmp.tolist())
        offset += grid_t * grid_h * grid_w
    window_index = np.concatenate(win_indices, axis=0).astype(np.int32)
    # unique_consecutive
    cu_arr = np.array(cu_window, dtype=np.int32)
    keep = np.ones(len(cu_arr), dtype=bool)
    keep[1:] = cu_arr[1:] != cu_arr[:-1]
    return window_index, cu_arr[keep]


def seqlens_to_bounds(cu_seqlens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cu = np.asarray(cu_seqlens, dtype=np.int32)
    total = int(cu[-1])
    starts = np.empty(total, dtype=np.int32)
    ends = np.empty(total, dtype=np.int32)
    for i in range(len(cu) - 1):
        s, e = int(cu[i]), int(cu[i + 1])
        starts[s:e] = s
        ends[s:e] = e
    return starts, ends


def vision_axial_rope(
    grid_thw: np.ndarray,
    window_index: np.ndarray,
    head_dim: int = V_HEAD_DIM,
    theta: float = V_ROPE_THETA,
) -> tuple[np.ndarray, np.ndarray]:
    """2D axial RoPE matching MuseGlimmerVisionModel (flip to (w,h) + 1)."""
    g = np.asarray(grid_thw, dtype=np.int64)
    pos_list: list[np.ndarray] = []
    for t, h, w in g.tolist():
        hh, ww = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        hw = np.stack([hh.reshape(-1), ww.reshape(-1)], axis=-1)
        if t > 1:
            hw = np.tile(hw, (t, 1))
        pos_list.append(hw)
    pos_ids = np.concatenate(pos_list, axis=0)
    pos_ids = pos_ids[:, ::-1] + 1
    pos_ids = pos_ids[window_index]
    spatial_dim = head_dim // 2
    inv_freq = (
        1.0 / (theta ** (np.arange(0, spatial_dim, 2, dtype=np.float32) / spatial_dim))
    ).astype(np.float32)
    freqs = pos_ids[:, :, None].astype(np.float32) * inv_freq[None, None, :]
    cos = np.cos(freqs).reshape(len(pos_ids), -1)
    sin = np.sin(freqs).reshape(len(pos_ids), -1)
    cos = np.ascontiguousarray(np.concatenate([cos, cos], axis=-1), dtype=np.float32)
    sin = np.ascontiguousarray(np.concatenate([sin, sin], axis=-1), dtype=np.float32)
    return cos, sin


def pixel_shuffle_index(
    grid_thw: np.ndarray, merge_size: int = MERGE_SIZE
) -> np.ndarray:
    """Exact NumPy port of get_vision_pixel_shuffle_index."""
    g = np.asarray(grid_thw, dtype=np.int64)
    indices: list[np.ndarray] = []
    offset = 0
    for frames, height, width in g.tolist():
        perm = np.arange(height * width, dtype=np.int64).reshape(
            height // merge_size, merge_size, width // merge_size, merge_size
        )
        perm = perm.transpose(0, 2, 1, 3).reshape(-1)
        if frames > 1:
            foff = (np.arange(frames, dtype=np.int64) * (height * width))[:, None]
            perm = (perm[None, :] + foff).reshape(-1)
        indices.append(perm + offset)
        offset += frames * height * width
    return np.concatenate(indices, axis=0)


class _VisionShard:
    """Lazy raw-byte reader for shard 5 (vision tensors only)."""

    def __init__(self, model_path: Path):
        self.path = Path(model_path)
        cfg = json.loads((self.path / "config.json").read_text(encoding="utf8"))
        self.layer_types: list[str] = list(cfg["vision_config"]["layer_types"])
        wm = json.loads((self.path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.shard_name = wm["model.vision_tower.ln_pre.weight"]
        for k, v in wm.items():
            if "vision" in k and v != self.shard_name:
                raise ValueError(f"Vision tensor split across shards: {k} in {v}")
        self._header: dict | None = None
        self._raw: np.memmap | None = None

    def _ensure_open(self):
        if self._header is None:
            shard_path = self.path / self.shard_name
            with shard_path.open("rb") as f:
                hlen = int.from_bytes(f.read(8), "little")
                if hlen > 100_000_000:
                    raise ValueError("Invalid safetensors header")
                self._header = json.loads(f.read(hlen))
            self._raw = np.memmap(shard_path, dtype=np.uint8, mode="r", offset=8 + hlen)

    def raw_bytes(self, key: str) -> np.ndarray:
        self._ensure_open()
        meta = self._header[key]
        start, end = meta["data_offsets"]
        return self._raw[start:end]

    def bf16_u16(self, key: str, shape: tuple[int, ...]) -> np.ndarray:
        self._ensure_open()
        meta = self._header[key]
        if meta["dtype"] != "BF16" or tuple(meta["shape"]) != shape:
            raise ValueError(f"Unexpected {key}: {meta['shape']} {meta['dtype']}")
        s, e = meta["data_offsets"]
        return self._raw[s:e].view("<u2").reshape(shape)

    def f32_scalar(self, key: str) -> float:
        self._ensure_open()
        meta = self._header[key]
        if meta["dtype"] != "F32":
            raise ValueError(f"Unexpected {key} dtype {meta['dtype']}")
        s, e = meta["data_offsets"]
        val = float(self._raw[s:e].view("<f4").item())
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid scale {key}: {val}")
        return val


class VisionEncoder:
    """Lazy, zero-permanent-VRAM streaming Muse Glimmer 1.5 vision encoder."""

    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self._shard: _VisionShard | None = None

    def _get_shard(self) -> _VisionShard:
        if self._shard is None:
            self._shard = _VisionShard(self.model_path)
        return self._shard

    def encode(self, gpu, lt, images: list[PreprocessedImage]) -> np.ndarray:
        """Encode preprocessed images into (total_merged_tokens, 6656) BF16 u16."""
        if not images:
            return np.empty((0, TEXT_DIM), dtype=np.uint16)
        if lt is None:
            raise RuntimeError("cuBLASLt is required for vision encoding")
        shard = self._get_shard()
        pix = np.ascontiguousarray(
            np.concatenate([im.pixel_values_u16 for im in images], axis=0),
            dtype=np.uint16,
        )
        grid_thw = np.array([im.grid_thw for im in images], dtype=np.int64)
        n = int(pix.shape[0])
        m_total = n // (MERGE_SIZE * MERGE_SIZE)

        # Geometry on CPU (tiny, <3 ms even for 4096-token image)
        interp_idx, interp_w = interp_indices_and_weights(
            grid_thw[:, [0, 2, 1]], V_POS_GRID
        )
        pos_table_u16 = shard.bf16_u16(
            "model.vision_tower.patch_embedder.position_embedding_table.weight",
            (V_POS_GRID * V_POS_GRID, V_DIM),
        )
        pos_table_f32 = bf16_u16_to_f32(pos_table_u16)
        pos_emb_f32 = (pos_table_f32[interp_idx] * interp_w[:, :, None]).sum(axis=1)
        pos_emb_u16 = f32_to_bf16_u16(pos_emb_f32)

        win_idx, cu_win = window_index_and_seqlens(grid_thw)
        rev_idx = np.argsort(win_idx).astype(np.int32)
        cu_full = get_cu_seqlens(grid_thw)
        win_s, win_e = seqlens_to_bounds(cu_win)
        full_s, full_e = seqlens_to_bounds(cu_full)
        cos_tbl, sin_tbl = vision_axial_rope(grid_thw, win_idx)
        shuf_idx = pixel_shuffle_index(grid_thw, MERGE_SIZE)

        temps: list[P] = []

        def alloc(nbytes: int) -> P:
            p = gpu.alloc_temp(nbytes)
            temps.append(p)
            return p

        try:
            # Activations
            pix_d = alloc(pix.nbytes)
            x_d = alloc(n * V_DIM * 2)
            h_d = alloc(n * V_DIM * 2)
            norm_d = alloc(n * V_DIM * 2)
            q_d = alloc(n * V_DIM * 2)
            k_d = alloc(n * V_DIM * 2)
            v_d = alloc(n * V_DIM * 2)
            attn_d = alloc(n * V_DIM * 2)
            chunk_rows = min(n, MLP_CHUNK)
            mlp_d = alloc(chunk_rows * V_MLP * 2)

            # Index / RoPE buffers
            win_idx_d = alloc(win_idx.nbytes)
            rev_idx_d = alloc(rev_idx.nbytes)
            win_s_d = alloc(win_s.nbytes)
            win_e_d = alloc(win_e.nbytes)
            full_s_d = alloc(full_s.nbytes)
            full_e_d = alloc(full_e.nbytes)
            cos_d = alloc(cos_tbl.nbytes)
            sin_d = alloc(sin_tbl.nbytes)

            # Reusable weight staging buffers
            w_raw_d = alloc(max(V_MLP * 768, V_DIM * V_MLP))
            w_sc_d = alloc(max(V_MLP * 96, V_DIM * (V_MLP // 32)))
            w_bf16_a = alloc(max(V_MLP * V_DIM * 2, ADAPTER_IN * ADAPTER_HIDDEN * 2))
            w_bf16_b = alloc(max(V_DIM * V_MLP * 2, TEXT_DIM * ADAPTER_HIDDEN * 2))
            fc1_mult_d = alloc(V_MLP * 4)
            ln_w_d = alloc(V_DIM * 2)
            ln_b_d = alloc(V_DIM * 2)
            qb_d = alloc(V_DIM * 2)
            kb_d = alloc(V_DIM * 2)
            vb_d = alloc(V_DIM * 2)
            bias_d = alloc(V_MLP * 2)

            # Upload static geometry
            gpu.put(win_idx, win_idx_d)
            gpu.put(rev_idx, rev_idx_d)
            gpu.put(win_s, win_s_d)
            gpu.put(win_e, win_e_d)
            gpu.put(full_s, full_s_d)
            gpu.put(full_e, full_e_d)
            gpu.put(cos_tbl, cos_d)
            gpu.put(sin_tbl, sin_d)

            # Step A: Patch embedding + position embedding + ln_pre + window reorder
            gpu.put(pix, pix_d)
            pe_u16 = shard.bf16_u16(
                "model.vision_tower.patch_embedder.patch_embedding.weight",
                (V_DIM, 1176),
            )
            gpu.put(pe_u16, w_bf16_a)
            lt.run_bf16(V_DIM, n, 1176, w_bf16_a, pix_d, x_d)
            gpu.put(pos_emb_u16, h_d)
            total_v = n * V_DIM
            gpu.launch(
                "vision_add_bias_residual",
                (total_v + 255) // 256,
                256,
                h_d,
                P(),
                x_d,
                total_v,
                V_DIM,
            )
            gpu.put(
                shard.bf16_u16("model.vision_tower.ln_pre.weight", (V_DIM,)), ln_w_d
            )
            gpu.put(shard.bf16_u16("model.vision_tower.ln_pre.bias", (V_DIM,)), ln_b_d)
            gpu.launch("vision_layernorm", n, 256, x_d, ln_w_d, ln_b_d, h_d, V_DIM)
            gpu.launch("vision_gather", n, 256, h_d, win_idx_d, x_d, n, V_DIM)

            def load_mxfp8(prefix: str, rows: int, cols: int, dst_bf16: P):
                w = shard.raw_bytes(prefix + ".weight")
                sc = shard.raw_bytes(prefix + ".weight_scale_inv")
                gpu.put(w, w_raw_d)
                gpu.put(sc, w_sc_d)
                total = rows * cols
                gpu.launch(
                    "unpack_mxfp8",
                    (total + 255) // 256,
                    256,
                    w_raw_d,
                    w_sc_d,
                    dst_bf16,
                    rows,
                    cols,
                )

            # Step B: 50 encoder layers
            for i, ltype in enumerate(shard.layer_types):
                lp = f"model.vision_tower.layers.{i}."
                # norm1
                gpu.put(shard.bf16_u16(lp + "norm1.weight", (V_DIM,)), ln_w_d)
                gpu.put(shard.bf16_u16(lp + "norm1.bias", (V_DIM,)), ln_b_d)
                gpu.launch(
                    "vision_layernorm", n, 256, x_d, ln_w_d, ln_b_d, norm_d, V_DIM
                )

                # Q, K, V
                load_mxfp8(lp + "attn.q_proj", V_DIM, V_DIM, w_bf16_a)
                lt.run_bf16(V_DIM, n, V_DIM, w_bf16_a, norm_d, q_d)
                load_mxfp8(lp + "attn.k_proj", V_DIM, V_DIM, w_bf16_a)
                lt.run_bf16(V_DIM, n, V_DIM, w_bf16_a, norm_d, k_d)
                load_mxfp8(lp + "attn.v_proj", V_DIM, V_DIM, w_bf16_a)
                lt.run_bf16(V_DIM, n, V_DIM, w_bf16_a, norm_d, v_d)

                gpu.put(shard.bf16_u16(lp + "attn.q_proj.bias", (V_DIM,)), qb_d)
                gpu.put(shard.bf16_u16(lp + "attn.k_proj.bias", (V_DIM,)), kb_d)
                gpu.put(shard.bf16_u16(lp + "attn.v_proj.bias", (V_DIM,)), vb_d)
                gpu.launch(
                    "vision_bias_rope",
                    (n, V_HEADS, 1),
                    48,
                    q_d,
                    k_d,
                    v_d,
                    qb_d,
                    kb_d,
                    vb_d,
                    cos_d,
                    sin_d,
                    n,
                )

                is_full = ltype == "full_attention"
                gpu.launch(
                    "vision_attn",
                    (n, V_HEADS, 1),
                    128,
                    q_d,
                    k_d,
                    v_d,
                    attn_d,
                    full_s_d if is_full else win_s_d,
                    full_e_d if is_full else win_e_d,
                    n,
                )

                # Attention output projection + bias + residual
                load_mxfp8(lp + "attn.proj", V_DIM, V_DIM, w_bf16_a)
                lt.run_bf16(V_DIM, n, V_DIM, w_bf16_a, attn_d, h_d)
                gpu.put(shard.bf16_u16(lp + "attn.proj.bias", (V_DIM,)), bias_d)
                gpu.launch(
                    "vision_add_bias_residual",
                    (total_v + 255) // 256,
                    256,
                    h_d,
                    bias_d,
                    x_d,
                    total_v,
                    V_DIM,
                )

                # norm2
                gpu.put(shard.bf16_u16(lp + "norm2.weight", (V_DIM,)), ln_w_d)
                gpu.put(shard.bf16_u16(lp + "norm2.bias", (V_DIM,)), ln_b_d)
                gpu.launch(
                    "vision_layernorm", n, 256, x_d, ln_w_d, ln_b_d, norm_d, V_DIM
                )

                # Unpack fc1 (NVFP4) and fc2 (MXFP8) once per layer
                fc1_w = shard.raw_bytes(lp + "mlp.fc1.weight")
                fc1_s = shard.raw_bytes(lp + "mlp.fc1.weight_scale")
                fc1_s2 = shard.f32_scalar(lp + "mlp.fc1.weight_scale_2")
                gpu.put(fc1_w, w_raw_d)
                gpu.put(fc1_s, w_sc_d)
                gpu.put(np.full(V_MLP, fc1_s2, dtype=np.float32), fc1_mult_d)
                groups = V_MLP * (V_DIM // 16)
                gpu.launch(
                    "unpack4",
                    (groups + 255) // 256,
                    256,
                    w_raw_d,
                    w_sc_d,
                    fc1_mult_d,
                    w_bf16_a,
                    groups,
                    V_DIM // 16,
                )
                gpu.put(shard.bf16_u16(lp + "mlp.fc1.bias", (V_MLP,)), bias_d)
                load_mxfp8(lp + "mlp.fc2", V_DIM, V_MLP, w_bf16_b)
                gpu.put(shard.bf16_u16(lp + "mlp.fc2.bias", (V_DIM,)), qb_d)

                # Chunked MLP over rows to cap transient activation VRAM
                for row0 in range(0, n, chunk_rows):
                    cur = min(chunk_rows, n - row0)
                    off = row0 * V_DIM * 2
                    norm_ptr = P(norm_d.value + off)
                    h_ptr = P(h_d.value + off)
                    x_ptr = P(x_d.value + off)
                    lt.run_bf16(V_MLP, cur, V_DIM, w_bf16_a, norm_ptr, mlp_d)
                    cur_mlp = cur * V_MLP
                    gpu.launch(
                        "vision_bias_gelu",
                        (cur_mlp + 255) // 256,
                        256,
                        mlp_d,
                        bias_d,
                        cur_mlp,
                        V_MLP,
                    )
                    lt.run_bf16(V_DIM, cur, V_MLP, w_bf16_b, mlp_d, h_ptr)
                    cur_v = cur * V_DIM
                    gpu.launch(
                        "vision_add_bias_residual",
                        (cur_v + 255) // 256,
                        256,
                        h_ptr,
                        qb_d,
                        x_ptr,
                        cur_v,
                        V_DIM,
                    )

            # Step C: Unshuffle window order + ln_post + pixel_shuffle
            gpu.launch("vision_gather", n, 256, x_d, rev_idx_d, h_d, n, V_DIM)
            gpu.put(
                shard.bf16_u16("model.vision_tower.ln_post.weight", (V_DIM,)), ln_w_d
            )
            gpu.put(shard.bf16_u16("model.vision_tower.ln_post.bias", (V_DIM,)), ln_b_d)
            gpu.launch("vision_layernorm", n, 256, h_d, ln_w_d, ln_b_d, x_d, V_DIM)
            post_u16 = gpu.get(x_d, (n, V_DIM), np.uint16)

            # Exact pixel_shuffle: (M, 4, 1536) -> transpose(0, 2, 1) -> (M, 6144)
            shuffled = np.ascontiguousarray(
                post_u16[shuf_idx]
                .reshape(m_total, MERGE_SIZE * MERGE_SIZE, V_DIM)
                .transpose(0, 2, 1)
                .reshape(m_total, ADAPTER_IN),
                dtype=np.uint16,
            )

            # Adapter (fc1 -> GELU -> fc2 -> GELU) + projection + perception_emb_norm
            ad_in_d = alloc(m_total * ADAPTER_IN * 2)
            ad_h1_d = alloc(m_total * ADAPTER_HIDDEN * 2)
            ad_h2_d = alloc(m_total * ADAPTER_HIDDEN * 2)
            proj_d = alloc(m_total * TEXT_DIM * 2)

            gpu.put(shuffled, ad_in_d)
            gpu.put(
                shard.bf16_u16(
                    "model.vision_adapter.fc1.weight", (ADAPTER_HIDDEN, ADAPTER_IN)
                ),
                w_bf16_a,
            )
            lt.run_bf16(ADAPTER_HIDDEN, m_total, ADAPTER_IN, w_bf16_a, ad_in_d, ad_h1_d)
            tot_ad = m_total * ADAPTER_HIDDEN
            gpu.launch(
                "vision_bias_gelu",
                (tot_ad + 255) // 256,
                256,
                ad_h1_d,
                P(),
                tot_ad,
                ADAPTER_HIDDEN,
            )

            gpu.put(
                shard.bf16_u16(
                    "model.vision_adapter.fc2.weight", (ADAPTER_HIDDEN, ADAPTER_HIDDEN)
                ),
                w_bf16_a,
            )
            lt.run_bf16(
                ADAPTER_HIDDEN, m_total, ADAPTER_HIDDEN, w_bf16_a, ad_h1_d, ad_h2_d
            )
            gpu.launch(
                "vision_bias_gelu",
                (tot_ad + 255) // 256,
                256,
                ad_h2_d,
                P(),
                tot_ad,
                ADAPTER_HIDDEN,
            )

            gpu.put(
                shard.bf16_u16(
                    "model.vision_projection.weight", (TEXT_DIM, ADAPTER_HIDDEN)
                ),
                w_bf16_b,
            )
            lt.run_bf16(TEXT_DIM, m_total, ADAPTER_HIDDEN, w_bf16_b, ad_h2_d, proj_d)
            gpu.launch("vision_rmsnorm", m_total, 256, proj_d, TEXT_DIM)
            return gpu.get(proj_d, (m_total, TEXT_DIM), np.uint16)
        finally:
            try:
                gpu.sync()
            finally:
                for p in reversed(temps):
                    gpu.free_temp(p)
