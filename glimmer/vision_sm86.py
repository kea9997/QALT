"""On-demand Muse Glimmer 1.5 INT4 vision tower. No resident model tensors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import vision
from .vision import (
    MERGE_SIZE,
    TEXT_DIM,
    V_DIM,
    V_EPS,
    V_HEAD_DIM,
    V_HEADS,
    PreprocessedImage,
)

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # The preprocessing and API environment need not include PyTorch.
    torch = None


_TOWER = "model.vision_tower."
_CHUNK = 512
_QUERY_CHUNK = 2048
_MAX_PATCHES = vision.MAX_IMAGE_TOKENS * MERGE_SIZE**2


def dequant_u4_g32(packed, w_min, w_scale):
    """Unpack low-even, high-odd affine codes along K, rounding only at BF16."""
    q = torch.stack((packed & 15, packed >> 4), dim=-1)
    w = q.view(*w_scale.shape, 32).float()
    w.mul_(w_scale.float().unsqueeze(-1)).add_(w_min.float().unsqueeze(-1))
    return w.flatten(1).bfloat16()


def dequant_i8_g32(weight, w_scale):
    """Symmetric signed INT8, one FP16 scale per 32 consecutive columns."""
    w = weight.float().view(*w_scale.shape, 32)
    w.mul_(w_scale.float().unsqueeze(-1))
    return w.flatten(1).bfloat16()


class _Weights:
    """Keep only the CPU mapping and device. Each caller owns its tensors."""

    def __init__(self, shard, device):
        self.shard = shard
        self.device = device

    def get(self, name):
        return self.shard.get_tensor(name).to(self.device)

    def u4(self, name):
        return dequant_u4_g32(
            self.get(name + ".weight_packed"),
            self.get(name + ".weight_min"),
            self.get(name + ".weight_scale"),
        )

    def i8(self, name):
        return dequant_i8_g32(self.get(name + ".weight"), self.get(name + ".weight_scale"))

    def norm(self, x, name):
        return F.layer_norm(
            x, (V_DIM,), self.get(name + ".weight"), self.get(name + ".bias"), V_EPS
        )


def _patches(weights, images, grid, order):
    prefix = _TOWER + "patch_embedder."
    pixels = np.concatenate([im.pixel_values_u16 for im in images])
    pixels = torch.from_numpy(pixels.view(np.int16)).view(torch.bfloat16)
    x = F.linear(pixels.to(weights.device), weights.get(prefix + "patch_embedding.weight"))

    # The learned table uses swapped grid axes, unlike the window and merge maps.
    indices, coeff = vision.interp_indices_and_weights(grid[:, [0, 2, 1]])
    table = weights.shard.get_tensor(prefix + "position_embedding_table.weight")
    table = table.float().numpy()
    positions = torch.empty(x.shape, dtype=torch.bfloat16, device="cpu")
    for start in range(0, len(x), _CHUNK):
        rows = slice(start, start + _CHUNK)
        pos = (table[indices[rows]] * coeff[rows, :, None]).sum(axis=1)
        positions[rows].copy_(torch.from_numpy(pos))
    x.add_(positions.to(weights.device))
    x = weights.norm(x, _TOWER + "ln_pre")
    return x.index_select(0, torch.as_tensor(order, device=weights.device))


def _rotary(x, weights, name, cos, sin):
    q = F.linear(x, weights.u4(name))
    bias = weights.get(name + ".bias")
    # Match vision_bias_rope: add bias and rotate in FP32 before rounding.
    for start in range(0, len(q), _CHUNK):
        rows = slice(start, start + _CHUNK)
        y = q[rows].float().add_(bias).view(-1, V_HEADS, V_HEAD_DIM)
        lo, hi = y.chunk(2, dim=-1)
        rotated = torch.cat((-hi, lo), dim=-1)
        q[rows].copy_((y * cos[rows] + rotated * sin[rows]).flatten(1))
    return q


def _attention(x, weights, prefix, rope, bounds):
    norm = weights.norm(x, prefix + "norm1")
    attn = prefix + "attn."
    q = _rotary(norm, weights, attn + "q_proj", *rope)
    k = _rotary(norm, weights, attn + "k_proj", *rope)
    v = F.linear(norm, weights.i8(attn + "v_proj"))
    del norm
    v.add_(weights.get(attn + "v_proj.bias"))

    def heads(t):
        return t.view(1, -1, V_HEADS, V_HEAD_DIM).transpose(1, 2)

    # Each segment is bidirectional. Reuse Q for the result once its rows
    # have been consumed. The full-attention layers still use window order.
    for start, end in zip(bounds, bounds[1:]):
        for row in range(start, end, _QUERY_CHUNK):
            dst = q[row : min(row + _QUERY_CHUNK, end)]
            out = F.scaled_dot_product_attention(
                heads(dst), heads(k[start:end]), heads(v[start:end])
            )
            dst.copy_(out.transpose(1, 2).reshape_as(dst))
            del dst, out
    return q


def _residual(x, y, bias):
    # One BF16 rounding for the three-term sum, as in vision_add_bias_residual.
    x.copy_(x.float().add_(y).add_(bias))


def _layer(x, weights, prefix, rope, bounds):
    attn = _attention(x, weights, prefix, rope, bounds)
    proj = weights.u4(prefix + "attn.proj")
    bias = weights.get(prefix + "attn.proj.bias")
    for start in range(0, len(x), _CHUNK):
        rows = slice(start, start + _CHUNK)
        _residual(x[rows], F.linear(attn[rows], proj), bias)
    del attn, proj, bias

    fc1 = weights.u4(prefix + "mlp.fc1")
    fc2 = weights.i8(prefix + "mlp.fc2")
    b1 = weights.get(prefix + "mlp.fc1.bias")
    b2 = weights.get(prefix + "mlp.fc2.bias")
    norm = weights.norm(x, prefix + "norm2")
    for rows, y in zip(x.split(_CHUNK), norm.split(_CHUNK)):
        hidden = F.gelu(F.linear(y, fc1).float().add_(b1)).bfloat16()
        _residual(rows, F.linear(hidden, fc2), b2)


def _project(x, weights):
    for fc in ("fc1", "fc2"):
        x = F.linear(x, weights.get(f"model.vision_adapter.{fc}.weight"))
        for rows in x.split(_CHUNK):
            rows.copy_(F.gelu(rows.float()))
    x = F.linear(x, weights.get("model.vision_projection.weight"))
    # perception_emb_norm is weightless. scatter_vision_embed widens the
    # normalized BF16 rows to the FP32 residual used by Engine.embed().
    for rows in x.split(_CHUNK):
        y = rows.float()
        rows.copy_(y * torch.rsqrt(y.square().mean(-1, keepdim=True) + V_EPS))
    return x


def _batch(weights, images, layer_types):
    grid = np.array([im.grid_thw for im in images], dtype=np.int64)
    order, windows = vision.window_index_and_seqlens(grid)
    full = vision.get_cu_seqlens(grid).tolist()
    windows = windows.tolist()
    rope = tuple(
        torch.from_numpy(t).to(weights.device)[:, None, :]
        for t in vision.vision_axial_rope(grid, order, V_HEAD_DIM)
    )
    x = _patches(weights, images, grid, order)
    for i, kind in enumerate(layer_types):
        bounds = full if kind == "full_attention" else windows
        _layer(x, weights, f"{_TOWER}layers.{i}.", rope, bounds)

    # Compose the inverse window permutation and pixel shuffle. LayerNorm
    # acts independently per patch, so it commutes with both gathers.
    gather = np.argsort(order)[vision.pixel_shuffle_index(grid)]
    x = x.index_select(0, torch.as_tensor(gather, device=weights.device))
    x = weights.norm(x, _TOWER + "ln_post")
    merged = x.view(-1, MERGE_SIZE**2, V_DIM).transpose(1, 2).flatten(1)
    del x
    return _project(merged, weights)


def _encode(model_path, images, device):
    if not images:
        return torch.empty((0, TEXT_DIM), dtype=torch.float32, device=device)
    from safetensors import safe_open

    path = Path(model_path)
    config = json.loads((path / "config.json").read_text())
    layers = config["vision_config"]["layer_types"]
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    shard = index[_TOWER + "ln_pre.weight"]
    if any(v != shard for k, v in index.items() if k.startswith("model.vision_")):
        raise ValueError("Vision weights must reside in one safetensors shard")

    # Bound activation memory across multiple images without ever splitting
    # a full-attention segment. Small images share a single pass over weights.
    total = sum(len(image.pixel_values_u16) for image in images)
    with safe_open(path / shard, framework="pt", device="cpu") as f:
        weights = _Weights(f, device)
        if total <= _MAX_PATCHES:
            return _batch(weights, images, layers).float()
        result = torch.empty((total // MERGE_SIZE**2, TEXT_DIM), dtype=torch.float32, device=device)
        start = count = offset = 0
        for i, image in enumerate(images, 1):
            count += len(image.pixel_values_u16)
            if i == len(images) or count + len(images[i].pixel_values_u16) > _MAX_PATCHES:
                end = offset + count // MERGE_SIZE**2
                result[offset:end].copy_(_batch(weights, images[start:i], layers))
                start, count, offset = i, 0, end
        return result


def encode_images(model_path, images: list[PreprocessedImage], device) -> torch.Tensor:
    """Return FP32 post-RMS residual rows in image order on CPU or a CUDA device."""
    if torch is None:
        raise RuntimeError("PyTorch is required to encode images")
    device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    try:
        with torch.no_grad(), torch.autocast(device.type, enabled=False):
            return _encode(model_path, images, device)
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
