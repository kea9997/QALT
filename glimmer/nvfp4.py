"""QALT single-GPU Muse Glimmer NVFP4 text backend for SM120."""

import argparse
import ctypes as C
import json
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

import numpy as np
from safetensors import safe_open

from .__main__ import answer, encode  # noqa: F401 - keep the public encode helper
from .block_kv import ComputeSegment, CopySegment
from .download_nvfp4 import REPOS, ROOT
from .draft_policy import DraftPolicy
from .guards import (
    PhraseLoopGuard,
    RepeatTokenGuard,
    check_finite_logits,
    max_repeat_token_limit,
)
from .host_prefix import frontier, prefix_backed, reusable, session_digest
from .number_grammar import NumberGrammar, load_vocabulary
from .reasoning import DEFAULT_EFFORT, DEFAULT_LIMIT, EFFORTS
from .selective_prefill import select_prompt_tokens
from .sm120 import GPU, P
from .vision import IMAGE_TOKEN_ID, TEXT_DIM, VisionEncoder
from .warm_sleep import WarmUploader


def find_image_spans(prompt, token_id=IMAGE_TOKEN_ID):
    """Locate contiguous (start, end) runs of image placeholder tokens."""
    spans = []
    i = 0
    n = len(prompt)
    while i < n:
        if prompt[i] == token_id:
            j = i + 1
            while j < n and prompt[j] == token_id:
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


def build_cache_prompt(prompt, spans, images):
    """Replace image placeholder IDs with per-image content-digest sentinels."""
    if len(spans) != len(images):
        raise ValueError("Image span count mismatch")
    if [e - s for s, e in spans] != [img.num_tokens for img in images]:
        raise ValueError("Image token count mismatch")
    cache_prompt = list(prompt)
    for (s, e), img in zip(spans, images):
        sentinel = -1 - (int.from_bytes(img.digest[:4], "little") & 0x3FFFFFFF)
        cache_prompt[s:e] = [sentinel] * (e - s)
    return cache_prompt


DEFAULT, ASSISTANT = [ROOT / repo.split("/")[1] for repo in REPOS]
KO_ASSISTANT = ROOT / "Muse-Glimmer-1.5-30B-NVFP4-assistant-KO-DFlash2"


def resolve_assistant(assistant=None):
    """Resolve an assistant selector ('ko', 'stock', path, or None via QALT_ASSISTANT)."""
    raw = assistant
    if raw is None:
        raw = os.environ.get("QALT_ASSISTANT", "").strip()
    if isinstance(raw, Path):
        return raw
    text = str(raw or "").strip()
    low = text.lower()
    if not text or low == "stock":
        return Path(ASSISTANT)
    if low == "ko":
        return Path(KO_ASSISTANT)
    return Path(text)


D, FF, VOCAB = 6656, 19968, 202048
OUTPUT_MULTIPLIER = 0.19611613513818404
LOGIT_SOFTCAP = 20.0
TAPS = (1, 13, 25, 37, 49)
STOP = (200001, 200008)
PREFIX = "model.language_model."
# Four warps per CTA. Twenty stripes give 160 CTAs for a 16-node pass.
DECODE_SPLITS = 20


class Sampler:
    """Muse Glimmer softcapped top-k / top-p sampling with optional repetition penalty."""

    def __init__(
        self,
        temperature=0.6,
        top_p=0.95,
        top_k=64,
        repetition_penalty=1.05,
        seed=None,
        *,
        output_multiplier=OUTPUT_MULTIPLIER,
        softcap=LOGIT_SOFTCAP,
    ):
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.repetition_penalty = float(repetition_penalty)
        self.output_multiplier = float(output_multiplier)
        self.softcap = float(softcap)
        self.rng = np.random.default_rng(seed)
        self.gpu_seed = int(
            np.random.default_rng(seed).integers(0, 1 << 63, dtype=np.uint64)
        )
        self.gpu_step = 0

    def next_step(self):
        step = self.gpu_step & 0xFFFFFFFF
        self.gpu_step += 1
        return step

    def select(self, raw_logits, recent=()):
        check_finite_logits(raw_logits, "sampler")
        k = min(VOCAB, max(self.top_k, 1))
        pool = (
            min(VOCAB, max(k, 256)) if self.repetition_penalty > 1.0 and recent else k
        )
        if pool < VOCAB:
            idx = np.argpartition(raw_logits, -pool)[-pool:]
        else:
            idx = np.arange(VOCAB, dtype=np.intp)
        vals = raw_logits[idx].astype(np.float64) * self.output_multiplier
        if self.softcap > 0:
            vals = self.softcap * np.tanh(vals / self.softcap)
        if self.repetition_penalty > 1.0 and recent:
            seen = set(recent)
            rp = self.repetition_penalty
            for i, tok_id in enumerate(idx):
                if int(tok_id) in seen:
                    vals[i] = vals[i] / rp if vals[i] > 0 else vals[i] * rp
        if len(idx) > k:
            order = np.argpartition(vals, -k)[-k:]
            idx = idx[order]
            vals = vals[order]
        order = np.argsort(vals)[::-1]
        idx = idx[order]
        vals = vals[order]
        scaled = (vals - vals[0]) / self.temperature
        probs = np.exp(scaled)
        probs /= probs.sum()
        if self.top_p < 1.0:
            cdf = np.cumsum(probs)
            cutoff = min(len(probs), int(np.searchsorted(cdf, self.top_p)) + 1)
            idx = idx[:cutoff]
            probs = probs[:cutoff]
            probs /= probs.sum()
        return int(self.rng.choice(idx, p=probs))


class DecodeOptions(NamedTuple):
    adaptive: bool = False
    fused_mlp: bool = False
    shared_kv: bool = False
    native_lookup: bool = False
    calibration: int = 100


def verify_width(position, remaining, recent):
    """Keep full 16-node speculative tree width unless budget is nearly exhausted."""
    if position < 32768:
        return 16
    if remaining <= 8:
        return 8
    if remaining <= 12:
        return 12
    return 16


# Pinned Muse framing IDs. Only interrupt the initial private self frame.
_SELF = (328, 19669, 200023)
_FINAL = (200007, 200022, 140680, 328, 76976, 200023)
_BREAKS = frozenset((26, 335, 198, 368, 693, 13, 43, 2881, 1044))


class AnswerBudget:
    """Reserve space for user text without changing the total token limit."""

    def __init__(self, limit, numeric, concise=False):
        # Reserve enough final-answer space for long coding/math replies while
        # preserving small-budget behavior for short requests.
        if limit >= 32768:
            reserve = 4096
        elif limit >= 16384:
            reserve = 2048
        elif limit >= 4096:
            reserve = 1024
        elif limit >= 256:
            reserve = 128
        else:
            reserve = max(16, limit // 4)
        if numeric:
            reserve = 12
        self.hard = 56 if concise and not numeric and limit >= 128 else limit - reserve
        self.soft = self.hard - (0 if numeric else 8)
        self.pending = False
        self.done = False

    def clip(self, out, block):
        # Decide using only the accepted prefix. Never inspect unaccepted branches
        # or depend on the number of tokens the assistant happened to propose.
        if self.done or len(out) + len(block) < self.soft:
            return block
        # The first packet can reach the soft limit on tiny requests.
        header = tuple(out[:3])
        if len(header) < 3:
            header += tuple(block[: 3 - len(header)])
        if header != _SELF or 200007 in out:
            self.done = True
            return block
        for i, token in enumerate(block, 1):
            if token in STOP or token == 200007:
                self.done = True
                break
            n = len(out) + i
            if n >= self.hard or (n >= self.soft and token in _BREAKS):
                self.done = self.pending = True
                return block[:i]
        return block


def at(ptr, offset):
    return P(ptr.value + offset)


def local_capacity(ctx, chunk):
    # Keep a second window for turns that contain a long reasoning span.
    return min(ctx, 2048 + max(2048, chunk))


def _split_bytes(ctx, rows):
    split_rows = rows if ctx > 262144 else min(rows, 512)
    return max(split_rows * 4, 16 * DECODE_SPLITS) * 32 * 132 * 4


def scratch_layout(ctx, chunk):
    """Shared workspace for consecutive attention and feed-forward phases."""
    q = chunk * 8704 * 2
    a = q + chunk * 8192
    attn = a + chunk * 8192
    end = attn + _split_bytes(ctx, chunk)
    return max(end, chunk * FF * 4), q, a, attn


def memory(ctx, chunk, *, sparse=True):
    return (
        39 * local_capacity(ctx, chunk) * 1024
        + 13 * ctx * 288
        + (13 * ((ctx + 63) // 64) * 1024 if sparse else 0)
    )


def prefill_bytes(ctx, chunk, sparse):
    rows = (chunk + 127) // 128 * 128
    # Retain the conservative headroom of the original preflight; subtract
    # only the allocations eliminated by sharing the two scratch lifetimes.
    size, _, _, attn = scratch_layout(ctx, rows)
    old = rows * FF * 4 + attn + _split_bytes(ctx, rows)
    return (
        memory(ctx, chunk, sparse=sparse) + 1.70 * 2**30 + rows * 410000 - (old - size)
    )


def fit_prefill(ctx, chunk, budget, sparse):
    """Preserve long prefill under pressure without changing a manual choice."""
    for rows in (chunk, 4096, 3072, 2048, 1024):
        if 512 < rows <= chunk and prefill_bytes(ctx, rows, sparse) <= budget:
            return rows
    return min(chunk, 512)


class Shards:
    """Read only indexed tensors. No repository code or pickle loading."""

    def __init__(self, path):
        self.path = Path(path)
        self.config = json.loads((self.path / "config.json").read_text(encoding="utf8"))
        self.index = json.loads(
            (self.path / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.stack = ExitStack()
        self.opened = {}

        for name in set(self.index.values()):
            if (
                Path(name).name != name
                or not name.startswith("model")
                or not name.endswith(".safetensors")
            ):
                raise ValueError(name)

    def prefetch(self):
        # Fault the text pages in concurrently, before CUDA starts copying
        # each tensor. The OS may reclaim these read-only mappings at any time.
        names = sorted(
            {name for key, name in self.index.items() if "vision" not in key}
        )
        pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=4))
        for name in names:
            self.offsets(name)
            pool.submit(np.bitwise_or.reduce, self.raw[name][::4096])
        return pool

    def read(self, key, shape, dtype):
        name = self.index[key]
        if name not in self.opened:
            self.opened[name] = self.stack.enter_context(
                safe_open(self.path / name, framework="np")
            )
        f = self.opened[name]
        view = f.get_slice(key)
        if tuple(view.get_shape()) != shape or view.get_dtype() != dtype:
            raise ValueError(f"Unexpected {key}: {view.get_shape()} {view.get_dtype()}")
        # NumPy has no standard BF16 or E4M3 dtype. Read their raw bytes.
        start, end = self.offsets(name)[key]["data_offsets"]
        raw = self.raw[name][start:end]
        if dtype == "BF16":
            return (
                (raw.view("<u2").astype(np.uint32) << 16)
                .view(np.float32)
                .reshape(shape)
            )
        if dtype == "F32":
            return raw.view("<f4").reshape(shape)
        return raw.reshape(shape)

    def offsets(self, name):
        if not hasattr(self, "headers"):
            self.headers, self.raw = {}, {}
        if name not in self.headers:
            with (self.path / name).open("rb") as f:
                length = int.from_bytes(f.read(8), "little")
                if length > 100_000_000:
                    raise ValueError("Invalid safetensors header")
                self.headers[name] = json.loads(f.read(length))
            self.raw[name] = np.memmap(
                self.path / name, dtype=np.uint8, mode="r", offset=8 + length
            )
        return self.headers[name]

    def scalar(self, key):
        self.offsets(self.index[key])
        shape = tuple(self.headers[self.index[key]][key]["shape"])
        if shape not in [(), (1,)]:
            raise ValueError(key)
        value = self.read(key, shape, "F32").item()
        if not np.isfinite(value) or value <= 0:
            raise ValueError(key)
        return value


class Linear:
    def __init__(
        self,
        g,
        f,
        k,
        parts,
        quant=False,
        *,
        prefill=False,
        residual=False,
        order=None,
        warm=None,
        key_prefix=None,
    ):
        if order is not None and (not residual or parts != [("lm_head", VOCAB)]):
            raise ValueError("Only the native assistant vocabulary supports a row map")
        if warm is not None:
            if not key_prefix:
                raise ValueError("key_prefix is required for warm restore")
            self.order = (
                warm.restore_alloc(f"{key_prefix}.order")
                if warm.has(f"{key_prefix}.order")
                else P()
            )
            self.residual = residual
            self.g, self.k, self.n = g, k, sum(n for _, n in parts)
            if k % 64 or self.n % 64:
                raise ValueError("Invalid projection dimensions")
            self.w = g.alloc(self.n * k // 2)
            self.ws = g.alloc(self.n * k // 16)
            embedding = parts[0][0].endswith(".embed_tokens")
            if not embedding and not hasattr(g, "repack"):
                g.repack = (
                    g.alloc(
                        max(2 * FF * D // 2, min(g.chunk, 2048) * D * 10, g.panel_bytes)
                    ),
                    g.alloc(2 * FF * D // 16),
                )
            self.long = prefill and g.lt is not None
            if self.long:
                self.swizzled = g.alloc(self.n * k // 16)
                warm.restore(f"{key_prefix}.swizzled", self.swizzled, self.n * k // 16)
                self.alpha = C.c_float(warm.snapshot.alphas[key_prefix])
            warm.restore(f"{key_prefix}.w", self.w, self.n * k // 2)
            warm.restore(f"{key_prefix}.ws", self.ws, self.n * k // 16)
            self.mult = warm.restore_alloc(f"{key_prefix}.mult")
            self.activation = (
                warm.restore_alloc(f"{key_prefix}.activation") if quant else None
            )
            return
        self.order = g.put(order) if order is not None else P()
        self.residual = residual
        self.g, self.k, self.n = g, k, sum(n for _, n in parts)
        if k % 64 or self.n % 64:
            raise ValueError("Invalid projection dimensions")
        self.w = g.alloc(self.n * k // 2)
        self.ws = g.alloc(self.n * k // 16)
        embedding = parts[0][0].endswith(".embed_tokens")
        if not embedding and not hasattr(g, "repack"):
            g.repack = (
                g.alloc(
                    max(2 * FF * D // 2, min(g.chunk, 2048) * D * 10, g.panel_bytes)
                ),
                g.alloc(2 * FF * D // 16),
            )
        self.long = prefill and g.lt is not None
        if self.long:
            self.swizzled = g.alloc(self.n * k // 16)
        per_row, activation, offset = [], None, 0
        for name, n in parts:
            mult = f.scalar(name + ".weight_scale_2")
            if quant:
                a = f.scalar(name + ".input_scale")
                if activation is not None and activation != a:
                    raise ValueError("Mismatched fused activation scales")
                activation = a
                mult *= a
            per_row.append(np.full(n, mult, np.float32))
            weights = f.read(name + ".weight", (n, k // 2), "U8")
            scales = f.read(name + ".weight_scale", (n, k // 16), "F8_E4M3")
            if self.long:
                view = scales.reshape(n // 128, 4, 32, k // 64, 4).transpose(
                    0, 3, 2, 1, 4
                )
                g.put(view, at(self.swizzled, offset * k // 16))
            if embedding:
                g.put(weights, self.w)
                g.put(scales, self.ws)
            else:
                raw, rs = g.repack
                step = (2 * FF * D // k) // 64 * 64
                for i in range(0, n, step):
                    size = min(n - i, step)
                    rows = slice(i, i + size) if order is None else order[i : i + size]
                    g.put(weights[rows], raw)
                    g.put(scales[rows], rs)
                    g.launch(
                        "reorder4" if quant or residual else "reorder16",
                        size * k // (4096 if quant or residual else 2048),
                        128,
                        raw,
                        rs,
                        at(self.w, (offset + i) * k // 2),
                        at(self.ws, (offset + i) * k // 16),
                        k,
                    )
                    g.sync()
            offset += n
        if self.long:
            if any(v[0] != per_row[0][0] for v in per_row):
                raise ValueError("Incompatible NVFP4 tensor scales")
            self.alpha = C.c_float(per_row[0][0])
        self.mult = g.put(np.concatenate(per_row))
        self.activation = g.put(np.array([activation], np.float32)) if quant else None

    def prefill(self, x, out, rows):
        g, n, k = self.g, self.n, self.k
        raw = g.repack[0]
        q, s, per_row = g.lt_inputs
        padded = (rows + 127) // 128 * 128
        dyn = self.activation is None
        if dyn:
            g.launch("row_scale", rows, 256, x, per_row, k)
        g.launch(
            "encode_lt",
            padded * k // 2048,
            128,
            x,
            q,
            s,
            per_row if dyn else self.activation,
            rows,
            k,
            2 if k == FF else int(dyn),
        )
        layout = "restore16" if dyn and not self.residual else "restore4"
        g.launch(layout, n * k // 4096, 128, self.w, raw, k)
        g.lt.run(
            n, (rows + 15) // 16 * 16, k, raw, self.swizzled, q, s, out, self.alpha
        )
        # The consumer must apply the gain before the next dynamic projection
        # reuses this buffer. Keep the intermediate BF16 rounding in CUDA.
        return per_row if dyn else None

    def __call__(self, x, out, rows, *, scores=False, path=None, score_rows=None):
        g, n, k = self.g, self.n, self.k
        if self.long and rows > (16 if self.residual else 512):
            return self.prefill(x, out, rows)
        if self.residual:
            if not 1 <= rows <= 16 or (scores and (rows != 16 or n != VOCAB)):
                raise ValueError("Residual projection requires one activation tile")
            q, s = g.repack
            split = 4 if n <= D else 1
            # Two independent four-warp groups share a block on narrow outputs.
            threads = 256 if split == 4 else 128
            g.launch("residual_pack", k // 128, 128, x, q, s, k, int(k == FF), rows)
            g.launch(
                "draft_logits" if scores else f"residual4_{split}",
                (score_rows or n) * split * 2 // threads,
                threads,
                self.w,
                self.ws,
                q,
                s,
                self.mult,
                out,
                n,
                k,
                *((self.order,) if scores else ()),
            )
            return
        if self.activation:
            batches = (rows + 15) // 16
            q2, s2 = g.repack
            g.launch(
                "encode_tile",
                (batches * k + 127) // 128,
                128,
                x,
                q2,
                s2,
                self.activation,
                rows,
                k,
                int(k == FF),
            )
            if rows > 64:
                width, height = 128, 128
            elif rows > 32:
                width, height = 128, 64
            elif rows <= 16 and n == D:
                width, height = 16, 16
            else:
                width, height = 64, 16
            g.launch(
                f"tile4_{width}_{height}",
                (n // width, (rows + height - 1) // height, 1),
                128,
                self.w,
                self.ws,
                q2,
                s2,
                self.mult,
                out,
                rows,
                n,
                k,
            )
        else:
            batches = (rows + 15) // 16
            x2 = g.repack[0]
            if path is None:
                g.launch("interleave16", batches * k // 64, 128, x, x2, rows, k)
            else:
                assert k == D * 5 and rows == 16
                g.launch("gather_taps", k // 64, 128, x, x2, path)
            height = 64 if rows > 32 else 16
            width = (8 if n in (8704, D) else 16) if height == 16 else 32
            block = 256 if height == 16 else 128
            name = "score16" if scores else f"tile16_{width}_{height}"
            if height == 16 and n == D and k == 4096:
                name, block = "output16", 128
            g.launch(
                name,
                (n * 128 // (width * block), (rows + height - 1) // height, 1),
                block,
                self.w,
                self.ws,
                self.mult,
                x2,
                out,
                rows,
                n,
                k,
            )


class Layer:
    def __init__(self, engine, f, i, warm=None):
        g = engine.g
        self.local = int(i % 4 != 3)
        self.cap = (
            local_capacity(engine.ctx, engine.chunk) if self.local else engine.ctx
        )
        self.kv = (
            engine.paged_kv.ptrs[i // 4]
            if not self.local and engine.paged_kv is not None
            else g.alloc(self.cap * (1024 if self.local else 288))
        )
        self.bounds = (
            g.alloc(((self.cap + 63) // 64) * 1024)
            if not self.local and engine.sparse_global
            else None
        )
        p = PREFIX + f"layers.{i}."
        a, m = p + "self_attn.", p + "mlp."
        lp = f"layers.{i}"
        # The optional BF16-first mode preserves QKV/gate inputs through one attention
        # cycle (three local layers and the first global layer). The
        # output projections and later layers keep residual NVFP4.
        native_qkv = engine.native_attention and (i >= 4 or engine.v160_attention)
        self.qkv = Linear(
            g,
            f,
            D,
            [
                (a + kind + "_proj", n)
                for kind, n in zip(("q", "k", "v", "gate"), (4096, 256, 256, 4096))
            ],
            prefill=True,
            residual=native_qkv,
            warm=warm,
            key_prefix=f"{lp}.qkv",
        )
        self.o = Linear(
            g,
            f,
            4096,
            [(a + "o_proj", D)],
            prefill=True,
            residual=engine.native_attention,
            warm=warm,
            key_prefix=f"{lp}.o",
        )
        self.gu = Linear(
            g,
            f,
            D,
            [(m + "gate_proj", FF), (m + "up_proj", FF)],
            True,
            prefill=True,
            warm=warm,
            key_prefix=f"{lp}.gu",
        )
        self.down = Linear(
            g,
            f,
            FF,
            [(m + "down_proj", D)],
            True,
            prefill=True,
            warm=warm,
            key_prefix=f"{lp}.down",
        )
        if warm is not None:
            self.pre, self.post, self.middle, self.end = [
                warm.restore_alloc(f"{lp}.{name}")
                for name in ("pre", "post", "middle", "end")
            ]
        else:
            self.pre, self.post, self.middle, self.end = [
                g.put(f.read(p + name + "_layernorm.weight", (D,), "BF16") + 1)
                for name in (
                    "input",
                    "post_attention",
                    "pre_feedforward",
                    "post_feedforward",
                )
            ]


class Engine:
    paged_kv = None
    _session_key = b""
    _session_rings = False
    decode_options = DecodeOptions(
        adaptive=True, fused_mlp=True, shared_kv=True, native_lookup=True, calibration=0
    )
    edit_cache = None
    number_vocab = None
    answer_budget = True

    def __init__(
        self,
        model=DEFAULT,
        ctx=4096,
        chunk=None,
        graphs=True,
        assistant=None,
        *,
        grouped=True,
        prompt_lookup=True,
        residual_draft=True,
        compact_draft=True,
        native_attention=True,
        v160_attention=False,
        number_grammar=True,
        answer_budget=True,
        sparse_global=None,
        sparse_k_mid=128,
        sparse_rad_alpha=0.25,
        warm_snapshot=None,
        paged_kv=None,
    ):
        auto = chunk is None
        if auto:
            chunk = min(ctx, 4608)
        if not 16 <= chunk <= 4608 or not chunk <= ctx <= 1048576:
            raise ValueError("Require 16 <= chunk <= 4608 and chunk <= ctx <= 1048576")
        self.model_path = str(Path(model).resolve())
        self.ctx, self.graphs = ctx, graphs
        self.grouped = grouped
        self.prompt_lookup = prompt_lookup
        self.residual_draft = grouped and residual_draft
        self.answer_budget = answer_budget
        self.number_vocab = load_vocabulary(model) if number_grammar else None
        self.vision = VisionEncoder(model)
        can_warm = warm_snapshot is not None and warm_snapshot.matches(
            model_path=model,
            ctx=ctx,
            has_draft=bool(assistant),
            grouped=grouped,
            residual_draft=self.residual_draft,
            native_attention=bool(grouped and native_attention),
            v160_attention=v160_attention,
            chunk=None if auto else chunk,
        )
        f = None
        if not can_warm:
            f = Shards(model)
            c = f.config["text_config"]
            if (
                c["hidden_size"],
                c["vocab_size"],
                c["layer_types"],
                c["sliding_window"],
                c["num_key_value_heads"],
                c["head_dim"],
                c["qk_scale_factor"],
            ) != (
                D,
                VOCAB,
                (["sliding_attention"] * 3 + ["full_attention"]) * 13,
                2048,
                2,
                128,
                3.87,
            ):
                raise ValueError("Expected Muse Glimmer 1.5 30B NVFP4")
        g = self.g = GPU()
        base = (14.60 + (1.85 if assistant else 0)) * 2**30 + ctx * 512 + 2**29
        free = g.free_memory()
        if sparse_global is None:
            raw_sp = os.environ.get("QALT_SPARSE_GLOBAL", "0").strip().lower()
            sparse_global = raw_sp not in ("0", "false", "off", "no")
        self.sparse_global = bool(sparse_global and grouped)
        g.lt = None
        if auto and chunk > 512:
            candidate = fit_prefill(ctx, chunk, free - base, self.sparse_global)
            if candidate != chunk:
                warnings.warn(
                    f"VRAM preflight reduced prefill from {chunk} to {candidate} tokens",
                    RuntimeWarning,
                )
                chunk = candidate
        if chunk > 512:
            from .lt_fp4 import Lt

            try:
                if base + prefill_bytes(ctx, chunk, self.sparse_global) > free:
                    raise MemoryError("Insufficient dedicated VRAM for long prefill")
                g.lt = Lt(g)
            except (OSError, MemoryError) as exc:
                if not auto:
                    g.close()
                    raise
                chunk = 512
                warnings.warn(f"{exc}. Using the 512-token path.", RuntimeWarning)
        if base + memory(ctx, chunk, sparse=self.sparse_global) > free:
            g.close()
            raise MemoryError(
                "Insufficient dedicated VRAM. Check for another loaded model, reduce --ctx or omit --assistant."
            )
        # Preserve the full-context VRAM preflight above. Only the 13 global
        # layers grow with the sequence. The 39 local rings stay resident.
        self.paged_kv = None
        if paged_kv is True or (
            paged_kv is None
            and ctx >= 32768
            and os.environ.get("QALT_PAGED_KV", "1") != "0"
        ):
            try:
                self.paged_kv = g.reserve_kv(ctx)
            except (
                AttributeError,
                RuntimeError,
                MemoryError,
                OSError,
                ValueError,
            ) as exc:
                if paged_kv is True:
                    g.close()
                    raise
                warnings.warn(
                    f"Paged KV unavailable ({exc}), using flat KV", RuntimeWarning
                )
        self.chunk = chunk
        # The same packed weights serve small residual projections and
        # cuBLASLt prefill. Without Lt, keep the BF16 projection layout.
        self.native_attention = bool(grouped and native_attention and g.lt)
        self.v160_attention = v160_attention
        self.sparse_k_mid = int(sparse_k_mid)
        self.sparse_rad_alpha = float(sparse_rad_alpha)
        self.bounds_end = 0
        # Scale panels require complete groups of 128 rows even on the tail.
        chunk = (chunk + 127) // 128 * 128 if chunk > 512 else chunk
        g.panel_bytes = min((ctx + 15) // 16 * 16, 262144) * 1024 if chunk > 512 else 0
        g.chunk = chunk
        # Upload one contiguous request per pass. Longer prompt batches
        # can use the tree's space because they have no branch layout.
        self.inputs = g.pinned(1 + max(chunk, 16 + 272), np.int32)
        self.predictions = g.pinned(16, np.int32)
        self.host_path = g.pinned(16, np.int32)
        self.start = g.alloc(self.inputs.nbytes)
        self.ids, self.layout = at(self.start, 4), at(self.start, 17 * 4)
        self.next = g.alloc(chunk * 4)
        self.r, self.x, self.y = (
            g.alloc(chunk * D * 4),
            g.alloc(chunk * D * 2),
            g.alloc(chunk * D * 2),
        )
        # All lanes use the same ordered stream. Attention finishes before
        # the gate/up projection, including during captured draft passes.
        size, q, a, attn = scratch_layout(ctx, chunk)
        self.gu = self.z = g.alloc(size)
        self.q, self.a, self.attn = (at(self.z, offset) for offset in (q, a, attn))
        self.h = g.alloc(16 * FF * 2)
        # The draft FC consumes five concatenated features, but only for
        # the trailing window. Its quantization can reuse the MLP scratch.
        elements = chunk * FF
        if g.lt and assistant and grouped:
            elements = max(elements, min(chunk, 2048) * 5 * D)
        if g.lt:
            g.lt_inputs = (
                g.alloc(elements // 2),
                g.alloc(elements // 16),
                g.alloc(chunk * 4),
            )
        self.logits = g.alloc(16 * VOCAB * 4)
        self.sample_cfg_host = g.pinned(8, np.uint32)
        self.sample_recent_host = g.pinned(128, np.int32)
        self.sample_status_host = g.pinned(16, np.int32)
        self.sample_cfg = g.alloc(8 * 4)
        self.sample_recent = g.alloc(128 * 4)
        self.sample_status = g.alloc(16 * 4)
        self.keep = g.alloc(2 * 256 * 4)
        self.screen_tmp = g.alloc(2 * 16 * 16 * 16 * 8)
        self.trig = g.alloc(ctx * 512)
        use_warm = (
            can_warm
            and warm_snapshot.chunk == self.chunk
            and warm_snapshot.has_lt == (g.lt is not None)
            and warm_snapshot.matches(
                model_path=model,
                ctx=ctx,
                has_draft=bool(assistant),
                grouped=grouped,
                residual_draft=self.residual_draft,
                native_attention=self.native_attention,
                v160_attention=v160_attention,
                chunk=self.chunk,
            )
        )
        if use_warm:
            try:
                t_wake = time.perf_counter()
                with WarmUploader(g, warm_snapshot) as warm:
                    warm.restore("trig", self.trig, ctx * 512)
                    self.embedding = Linear(
                        g,
                        None,
                        D,
                        [(PREFIX + "embed_tokens", VOCAB)],
                        warm=warm,
                        key_prefix="embedding",
                    )
                    self.head = Linear(
                        g,
                        None,
                        D,
                        [("lm_head", VOCAB)],
                        warm=warm,
                        key_prefix="head",
                    )
                    self.norm = warm.restore_alloc("norm")
                    self.layers = [Layer(self, None, i, warm=warm) for i in range(52)]
                    self.tree = True
                    self.path = g.alloc(17 * 4)
                    self.kvptrs = g.put(
                        np.array([layer.kv.value for layer in self.layers], np.uint64)
                    )
                    self.draft = None
                    if assistant:
                        from .nvfp4_draft import Draft

                        self.taps = g.alloc(self.chunk * 5 * D * 2)
                        self.draft = Draft(self, assistant, warm=warm)
                        if warm_snapshot.has_draft_head:
                            self.draft.excluded = warm_snapshot.draft_excluded
                            self.draft.head = Linear(
                                g,
                                None,
                                D,
                                [("lm_head", VOCAB)],
                                residual=True,
                                warm=warm,
                                key_prefix="draft.head",
                            )
                    warm.finish()
                g.sync()
                self.clear_prefix()
                print(
                    f"warm wake completed in {(time.perf_counter() - t_wake) * 1000:.0f} ms",
                    flush=True,
                )
                return
            except (KeyError, ValueError, RuntimeError) as exc:
                warnings.warn(
                    f"Warm wake failed ({exc}); falling back to cold load.",
                    RuntimeWarning,
                )
                g.close()
                self.__init__(
                    model,
                    ctx,
                    None if auto else self.chunk,
                    graphs,
                    assistant,
                    grouped=grouped,
                    prompt_lookup=prompt_lookup,
                    residual_draft=residual_draft,
                    compact_draft=compact_draft,
                    native_attention=native_attention,
                    v160_attention=v160_attention,
                    number_grammar=number_grammar,
                    answer_budget=answer_budget,
                    sparse_global=sparse_global,
                    sparse_k_mid=sparse_k_mid,
                    sparse_rad_alpha=sparse_rad_alpha,
                    warm_snapshot=None,
                    paged_kv=paged_kv,
                )
                return
        if f is None:
            f = Shards(model)
        freq = np.power(500000.0, -np.arange(64, dtype=np.float64) / 64.0)
        for begin in range(0, ctx, 8192):
            phase = np.arange(begin, min(ctx, begin + 8192))[:, None] * freq
            g.put(
                np.stack((np.cos(phase), np.sin(phase)), -1).astype(np.float32),
                at(self.trig, begin * 512),
            )
        draft_layout = None
        with f.stack:
            pool = f.prefetch()
            if assistant and self.graphs and self.residual_draft and compact_draft:
                from .nvfp4_draft import draft_order

                # Token classification can overlap loading the 52 target layers.
                draft_layout = pool.submit(draft_order, model)
            self.embedding = Linear(g, f, D, [(PREFIX + "embed_tokens", VOCAB)])
            self.head = Linear(g, f, D, [("lm_head", VOCAB)])
            self.norm = g.put(f.read(PREFIX + "norm.weight", (D,), "BF16") + 1)
            self.layers = [Layer(self, f, i) for i in range(52)]
        self.tree = True
        self.path = g.alloc(17 * 4)
        self.kvptrs = g.put(
            np.array([layer.kv.value for layer in self.layers], np.uint64)
        )
        del f
        self.draft = None
        if assistant:
            from .nvfp4_draft import Draft

            self.taps = g.alloc(chunk * 5 * D * 2)
            self.draft = Draft(self, assistant)
            # The target keeps its BF16 head. A second layout of the same
            # weights accelerates proposals. Reserve an additional 512 MiB
            # of the CUDA budget for graphs and runtime allocations.
            head_bytes = VOCAB * (D * 9 // 16 + 4 + (4 if draft_layout else 0))
            if self.residual_draft and g.free_memory() > head_bytes + (512 << 20):
                order = None
                if draft_layout is not None:
                    order, self.draft.excluded = draft_layout.result()
                head_weights = Shards(model)
                with head_weights.stack:
                    self.draft.head = Linear(
                        g,
                        head_weights,
                        D,
                        [("lm_head", VOCAB)],
                        residual=True,
                        order=order,
                    )
        g.sync()
        self.clear_prefix()

    def matches_session(self, label):
        """Check the current namespace without changing the lane or its LRU."""
        return self._session_key == session_digest(label)

    def select_session(self, session):
        """Bind this idle physical lane before a request, including untagged ones."""
        key = session_digest(session)
        if key == self._session_key:
            if self.previous and not prefix_backed(self):
                self._reset_lane()
            return
        host = getattr(self, "host_prefix", None)
        if host is not None and self.previous:
            host.archive_for_switch(self)
        self._reset_lane()
        self._session_key = key
        # Even after returning to untagged traffic, only copy committed
        # ring rows. The unused tail may still contain another owner's KV.
        self._session_rings = True

    def clear_prefix(self):
        """Drop all session namespaces, including dormant host snapshots."""
        pair = getattr(self, "pair_decoder", None)
        if pair is not None and pair.slots[0] is self:
            for peer in pair.slots[1:]:
                peer.clear_prefix()
        if getattr(self, "host_prefix", None) is not None:
            self.host_prefix.saved = None
        self._reset_lane()
        self._session_key = b""

    def _reset_lane(self):
        if self.edit_cache is not None:
            self.edit_cache.windows.clear()
        if getattr(self, "block_kv", None) is not None:
            self.block_kv.clear()
        self._clear_active()

    def _clear_active(self):
        self.previous = ()
        self.previous_draft = None
        self.written = 0
        self.draft_floor = 0
        self.bounds_end = 0

    def sync_global_bounds(self, pos):
        if not getattr(self, "sparse_global", False):
            return
        blk_hi = pos // 64
        blk_lo = getattr(self, "bounds_end", 0)
        if blk_hi <= blk_lo:
            return
        for l in self.layers:
            if not l.local and getattr(l, "bounds", None) is not None:
                self.g.launch(
                    "update_global_bounds",
                    (2, blk_hi - blk_lo, 1),
                    128,
                    l.kv,
                    l.bounds,
                    l.cap,
                    blk_lo,
                    blk_hi,
                )
        self.bounds_end = blk_hi

    def prefix_length(self, prompt):
        if self.previous_draft is not self.draft:
            return 0
        return reusable(
            self.previous, prompt, self.written, self.layers[0].cap, self.draft_floor
        )

    def attention(self, n, l, draft, gain=None, panel_limit=None):
        gain = gain or P()
        splits = 16 if draft else 4
        if n > 512 and not draft and (l.local or self.ctx <= 262144):
            buf = self.g.repack[0]
            # An unaligned start may straddle an extra physical tile.
            span = l.cap if l.local or panel_limit is None else min(l.cap, panel_limit)
            tiles = (span + 15) // 16 + int(l.local)
            self.g.launch(
                "panel_kv", 2 * tiles, 256, l.kv, buf, self.start, l.cap, n, l.local
            )
            self.g.launch(
                "panels16",
                (8, (n + 15) // 16, 1),
                128,
                self.q,
                buf,
                self.a,
                self.start,
                l.local,
                n,
                self.z,
                gain,
            )
            return
        name = "draft16" if draft else "local16" if l.local else "global16"
        kv = l.cache if draft else l.kv
        self.g.launch(
            name,
            (32, (n + 15) // 16, splits // 4),
            128,
            self.q,
            kv,
            self.attn,
            self.start,
            l.cap,
            n,
            splits,
        )
        self.g.launch(
            "merge16",
            32 * n,
            128,
            self.attn,
            P() if draft else self.z,
            self.a,
            splits,
            gain,
        )

    def forward(
        self,
        n,
        scores,
        tree,
        *,
        share=False,
        peer=None,
        panel_limit=None,
        sample_mode=False,
        vis_rows=None,
        vis_embeds=None,
        vis_count=0,
    ):
        call, emb = self.g.launch, self.embedding
        call(
            "embed",
            n,
            256,
            emb.w,
            emb.ws,
            emb.mult,
            self.ids,
            self.r,
            self.x,
            self.layers[0].pre,
        )
        if vis_count > 0:
            call(
                "scatter_vision_embed",
                vis_count,
                256,
                vis_embeds,
                vis_rows,
                self.r,
                self.x,
                self.layers[0].pre,
            )
        for i, l in enumerate(self.layers):
            gain = l.qkv(self.x, self.z, n) or P()
            if peer is None:
                # A non-final prompt chunk has no logits. Only its K/V and
                # earlier draft taps survive. Keep all writes, skip the tail.
                if not scores and i == len(self.layers) - 1 and i not in TAPS:
                    self.write_kv(l, n, tree, gain)
                    return
                self.write_attention(l, n, tree, gain, share, panel_limit)
            else:
                peer.attention(i)
            gain = l.o(self.a, self.y, n) or P()
            call(
                "sandwich", n, 256, self.y, self.r, l.post, l.middle, self.x, P(), gain
            )
            l.gu(self.x, self.gu, n)
            l.down(self.gu, self.y, n)
            pre = self.layers[i + 1].pre if i < 51 else self.norm
            tap = (
                at(self.taps, TAPS.index(i) * D * 2)
                if self.draft and i in TAPS
                else P()
            )
            call("sandwich", n, 256, self.y, self.r, l.end, pre, self.x, tap, P())
        self.output(n, scores, sample_mode, tree, peer)

    def write_kv(self, l, n, tree, gain):
        self.g.launch(
            "writekv",
            9 * n,
            128,
            self.z,
            self.q,
            l.kv,
            self.start,
            l.local,
            l.cap,
            self.trig,
            tree,
            gain,
        )

    def write_attention(self, l, n, tree, gain, share, panel_limit=None):
        call = self.g.launch
        self.write_kv(l, n, tree, gain)
        if n > 16:
            self.attention(n, l, False, gain, panel_limit)
        elif self.grouped:
            splits = DECODE_SPLITS
            shared = share and not l.local and n % 4 == 0
            use_sparse = (
                shared
                and getattr(self, "sparse_global", False)
                and getattr(l, "bounds", None) is not None
            )
            if use_sparse:
                call(
                    "screen_global_part",
                    (2, 16, 1),
                    512,
                    self.q,
                    l.bounds,
                    self.screen_tmp,
                    self.start,
                    self.sparse_k_mid,
                    round(self.sparse_rad_alpha * 1000),
                )
                call(
                    "screen_global_merge",
                    (2, 1, 1),
                    512,
                    self.screen_tmp,
                    self.keep,
                    self.start,
                    self.sparse_k_mid,
                )
                call(
                    "sparse_global",
                    (2, n // 4, splits),
                    128,
                    self.q,
                    l.kv,
                    self.attn,
                    self.start,
                    l.cap,
                    n,
                    splits,
                    tree,
                    self.keep,
                )
            else:
                call(
                    "shared_global"
                    if shared
                    else "grouped_local"
                    if l.local
                    else "grouped_global",
                    (2, n // 4, splits) if shared else (2, n, splits // 4),
                    128,
                    self.q,
                    l.kv,
                    self.attn,
                    self.start,
                    l.cap,
                    n,
                    splits,
                    tree,
                )
            call("merge16", 32 * n, 128, self.attn, self.z, self.a, splits, P())
        else:
            kv = l.kv
            kernel = "local_keys" if l.local else "global_keys"
            # The live prefix changes on graph replay. Use the device
            # start position and ensure the scratch fits the full cache.
            if n == 16 and not l.local and l.cap * 1024 <= self.g.panel_bytes:
                kv = self.g.repack[0]
                call(
                    "expand_kv",
                    min(1024, (l.cap + 3) // 4),
                    256,
                    l.kv,
                    kv,
                    self.start,
                    l.cap,
                    n,
                )
                kernel = "expanded_keys"
            call(
                kernel,
                (32, n, 1),
                128,
                self.q,
                kv,
                self.z,
                self.a,
                self.start,
                l.cap,
                tree,
            )

    def output(self, n, scores, sample_mode, tree, peer):
        if not scores:
            return
        self.head(at(self.x, (n - scores) * D * 2), self.logits, scores, scores=True)
        if peer is not None and peer.sample_mask:
            # Offset the output and logits together. Each lane's CUDA kernel
            # starts at local row zero and sees its own tree, history and seed.
            for i, offset, width in peer.layout:
                lane = peer.slots[i]
                lane.select_rows(
                    width, peer.sample_mask & (1 << i), lane.layout, offset
                )
        else:
            self.select_rows(scores, sample_mode, tree)

    def select_rows(self, scores, sample_mode, tree, offset=0):
        call = self.g.launch
        logits = at(self.logits, offset * VOCAB * 4)
        dest = at(self.next, offset * 4)
        if sample_mode:
            call(
                "sample_rows",
                scores,
                512,
                logits,
                self.sample_cfg,
                self.sample_recent,
                dest,
                self.sample_status,
                tree or P(),
                self.ids,
            )
        else:
            parts = self.g.repack[0]
            call("greedy_parts", (64, scores, 1), 256, logits, parts)
            call("greedy", scores, 32, parts, dest)

    def prepare_sampling(self, sampling, recent, position):
        use_rep = bool(sampling.repetition_penalty > 1.0 and recent)
        seed = int(sampling.gpu_seed)
        rec_len = min(128, len(recent)) if use_rep else 0
        self.sample_cfg_host[0] = seed & 0xFFFFFFFF
        self.sample_cfg_host[1] = (seed >> 32) & 0xFFFFFFFF
        self.sample_cfg_host[2] = position
        self.sample_cfg_host[3] = int(sampling.top_k)
        self.sample_cfg_host[4] = int(np.float32(sampling.temperature).view(np.uint32))
        self.sample_cfg_host[5] = int(np.float32(sampling.top_p).view(np.uint32))
        self.sample_cfg_host[6] = int(
            np.float32(sampling.repetition_penalty).view(np.uint32)
        )
        self.sample_cfg_host[7] = rec_len
        if rec_len:
            self.sample_recent_host[:rec_len] = recent[-rec_len:]
        return use_rep

    def run(
        self,
        ids,
        offset,
        scores,
        layout=None,
        vis_rows=None,
        vis_embeds=None,
        *,
        sampler=None,
        recent=(),
    ):
        n = len(ids)
        if (
            not 0 < n <= self.chunk
            or not 0 <= offset <= self.ctx - n
            or not 0 <= scores <= min(n, 16)
        ):
            raise ValueError("Invalid context or chunk range")
        if min(ids) < 0 or max(ids) >= VOCAB:
            raise ValueError("Invalid token")
        if self.paged_kv is not None and offset + n > self.paged_kv.capacity:
            self.paged_kv.ensure(offset + n)
        g = self.g
        self.inputs[0] = offset
        self.inputs[1 : 1 + n] = ids
        tree = P()
        if layout is not None:
            if n != 16 or layout.shape != (272,):
                raise ValueError("Expected a 16-node tree")
            self.inputs[17 : 17 + 272] = layout
            tree = self.layout

        if vis_embeds is not None:
            rows_arr = np.ascontiguousarray(vis_rows, dtype=np.int32)
            emb_arr = np.ascontiguousarray(vis_embeds, dtype=np.uint16)
            vis_count = int(rows_arr.shape[0])
            if vis_count <= 0 or emb_arr.shape != (vis_count, TEXT_DIM):
                raise ValueError("Invalid vision scatter payload")
            rows_d = g.alloc_temp(rows_arr.nbytes)
            emb_d = g.alloc_temp(emb_arr.nbytes)
            try:
                g.put(rows_arr, rows_d)
                g.put(emb_arr, emb_d)
                g.upload(self.inputs[: n + 1], self.start)
                self.forward(
                    n,
                    scores,
                    tree,
                    vis_rows=rows_d,
                    vis_embeds=emb_d,
                    vis_count=vis_count,
                )
                if scores:
                    g.download(self.next, self.predictions[:scores])
                g.sync()
                return self.predictions[:scores].tolist()
            finally:
                try:
                    g.sync()
                finally:
                    g.free_temp(emb_d)
                    g.free_temp(rows_d)

        # The graph owns both transfers. Always fence before reusing host
        # arrays, including prompt passes with no logits.
        use_sample = sampler is not None
        use_rep = (
            self.prepare_sampling(sampler, recent, offset) if use_sample else False
        )

        # Round up the live global prefix, including this chunk. The bucket
        # is part of the graph key so later replays never skip a live tile.
        panel_limit = (
            min(
                self.ctx,
                8192
                if offset + n <= 8192
                else 16384
                if offset + n <= 16384
                else ((offset + n + 32767) // 32768) * 32768,
            )
            if n > 512 and self.ctx <= 262144
            else None
        )

        def execute():
            g.mark(0)
            g.upload(self.inputs[: 289 if layout is not None else n + 1], self.start)
            if use_sample:
                g.upload(self.sample_cfg_host, self.sample_cfg)
                if use_rep:
                    g.upload(self.sample_recent_host, self.sample_recent)
            self.forward(
                n, scores, tree, sample_mode=use_sample, panel_limit=panel_limit
            )
            g.mark(3)
            if use_sample:
                g.download(self.sample_status, self.sample_status_host)
            if scores:
                g.download(self.next, self.predictions[:scores])

        key = (
            "target",
            getattr(self, "slot", 0),
            panel_limit,
            n,
            scores,
            self.draft is not None,
            layout is not None,
            use_sample,
            use_rep,
        )
        if self.graphs and (
            n in (1, 16, self.chunk) or key in g.graphs or len(g.graphs) < 32
        ):
            g.replay(key, execute)
        else:
            execute()
        g.sync()
        g.publish_phase("input")
        if use_sample:
            status = self.sample_status_host[0]
            if status == 1:
                from .guards import NonFiniteLogits

                raise NonFiniteLogits("GPU sampler detected non-finite logits")
            if status == 2:
                return [self.sample_row(sampler, 0, recent)]
        return self.predictions[:scores].tolist()

    def numeric_argmax(self, grammar, row):
        logits = self.g.get(at(self.logits, row * VOCAB * 4), VOCAB, np.float32)
        check_finite_logits(logits, "numeric_argmax")
        return grammar.select(logits)

    def sample_row(self, sampler, row, recent=()):
        logits = self.g.get(at(self.logits, row * VOCAB * 4), VOCAB, np.float32)
        return sampler.select(logits, recent)

    def generate(
        self,
        prompt,
        limit,
        *,
        on_tokens=None,
        on_prefix=None,
        stop_when=None,
        sampling=None,
        selective_prefill=None,
        max_repeat_token=None,
        reuse=False,
        tools=False,
        concise=False,
        images=None,
        draft_mode="auto",
        on_chunk=None,
    ):
        if draft_mode not in ("auto", "on", "off"):
            raise ValueError("draft_mode must be auto, on or off")
        selective_applied = False
        has_images = bool(images)
        if (
            not has_images
            and selective_prefill is not None
            and selective_prefill.enabled
        ):
            sel = select_prompt_tokens(prompt, selective_prefill)
            if sel.applied:
                prompt = sel.tokens
                selective_applied = True
        if not prompt or limit <= 0 or len(prompt) + limit > self.ctx:
            raise ValueError("Prompt and generation must fit --ctx")
        pair = getattr(self, "pair_decoder", None)
        reserved = getattr(self, "batch_reserve", 0)
        if pair is not None and not reserved:
            pair.reclaim(min(self.ctx, len(prompt) + limit + 15))
        image_spans = find_image_spans(prompt) if has_images else ()
        cache_prompt = (
            build_cache_prompt(prompt, image_spans, images) if has_images else prompt
        )
        start = time.perf_counter()
        repeat_guard = RepeatTokenGuard(
            max_repeat_token_limit() if max_repeat_token is None else max_repeat_token
        )
        phrase_guard = PhraseLoopGuard()
        phrase_recovered = False
        grammar = NumberGrammar.for_prompt(self.number_vocab, prompt)
        budget = None
        transition = 0
        if (
            self.answer_budget
            and not tools
            and limit >= 32
            and tuple(prompt[-3:]) == (200008, 200022, 140680)
        ):
            budget = AnswerBudget(limit, grammar is not None, concise)
        cached = self.prefix_length(cache_prompt) if reuse else 0
        host_action, host_bytes, host_ms = None, 0, 0
        edits = self.edit_cache
        if reuse and edits is not None and not cached:
            before = time.perf_counter()
            cached, host_bytes = edits.restore(self, cache_prompt)
            if cached:
                host_action = "edit"
                host_ms = round((time.perf_counter() - before) * 1000, 2)
        if reuse and not host_action and getattr(self, "host_prefix", None) is not None:
            before = time.perf_counter()
            cached, host_action, host_bytes = self.host_prefix.swap(
                self, cache_prompt, cached
            )
            if host_action:
                host_ms = round((time.perf_counter() - before) * 1000, 2)
        # A repeated fork can fall outside the ordinary edit windows. Learn
        # its natural chunk boundary without changing projection shapes.
        fork = 0
        if (
            edits is not None
            and reuse
            and not cached
            and not has_images
            and not selective_applied
            and self.previous
            and self.previous_draft is self.draft
            and len(prompt) > 6144
        ):
            fork = frontier(self.previous, cache_prompt, self.chunk)
        if on_prefix is not None:
            on_prefix(cached)
        floor = self.draft_floor if cached else 0
        self._clear_active()
        if self.paged_kv is not None:
            # Map before copying prefix blocks. Leave verification headroom,
            # but don't pin the entire requested output budget.
            need = min(self.ctx, max(len(prompt) + 16, reserved))
            self.paged_kv.ensure(need, shrink=self.paged_kv.capacity > need + 16384)
        checkpoints = ()
        if edits is not None:
            if reuse:
                checkpoints = edits.plan(cached, len(prompt), self.chunk)
                if fork and fork not in checkpoints:
                    checkpoints = (*checkpoints[:2], fork)
            else:
                edits.windows.clear()
        written = len(prompt)
        block_kv = None if has_images else getattr(self, "block_kv", None)
        assembled = False
        vis_pos_map = None
        vis_encoded = None
        if has_images:
            needed = [
                (span, img)
                for span, img in zip(image_spans, images)
                if span[1] > cached
            ]
            if needed:
                if self.g.lt is None:
                    raise RuntimeError("cuBLASLt is required for vision encoding")
                vis_encoded = self.vision.encode(
                    self.g, self.g.lt, [img for _, img in needed]
                )
                vis_pos_map = []
                cursor = 0
                for (s, e), img in needed:
                    vis_pos_map.append((s, e, cursor))
                    cursor += img.num_tokens
        if (
            reuse
            and not cached
            and block_kv is not None
            and block_kv.enabled
            and len(prompt) > 2048 + block_kv.cfg.block_tokens
        ):
            usable_end = len(prompt) - 2048
            plan = block_kv.plan_assembly(prompt[:usable_end])
            if plan.copy_tokens > 0:
                assembled = True
                cached = plan.copy_tokens
                floor = usable_end
                if on_prefix is not None:
                    on_prefix(cached)
                segs = list(plan.segments)
                if (
                    segs
                    and isinstance(segs[-1], ComputeSegment)
                    and segs[-1].end == usable_end
                ):
                    segs[-1] = ComputeSegment(segs[-1].start, len(prompt))
                else:
                    segs.append(ComputeSegment(usable_end, len(prompt)))
                for seg in segs:
                    if isinstance(seg, CopySegment):
                        block_kv.copy_segment_to_engine(self, seg)
                    else:
                        for i in range(seg.start, seg.end, self.chunk):
                            ids = prompt[i : min(i + self.chunk, seg.end)]
                            last = i + len(ids) == len(prompt)
                            pred = self.run(ids, i, int(last))
                            if self.draft:
                                skip = min(len(ids), max(0, len(prompt) - 2048 - i))
                                if skip:
                                    floor = max(floor, i + skip)
                                if skip < len(ids):
                                    self.draft.commit(len(ids) - skip, skip)
        if not assembled:
            # Keep the normal projection shapes, including the tail. A shorter
            # tile can change rounding on long prompts and alter greedy tokens.
            for i in range(cached, len(prompt), self.chunk):
                ids = prompt[i : i + self.chunk]
                last = i + len(ids) == len(prompt)
                c_end = i + len(ids)
                chunk_rows = chunk_embs = None
                if vis_pos_map is not None:
                    rows_parts = []
                    embs_parts = []
                    for s, e, base_idx in vis_pos_map:
                        lo = max(s, i)
                        hi = min(e, c_end)
                        if lo < hi:
                            rows_parts.append(np.arange(lo - i, hi - i, dtype=np.int32))
                            embs_parts.append(
                                vis_encoded[base_idx + (lo - s) : base_idx + (hi - s)]
                            )
                    if rows_parts:
                        chunk_rows = np.concatenate(rows_parts, axis=0)
                        chunk_embs = np.concatenate(embs_parts, axis=0)
                if chunk_embs is not None:
                    pred = self.run(
                        ids, i, int(last), vis_rows=chunk_rows, vis_embeds=chunk_embs
                    )
                else:
                    pred = self.run(ids, i, int(last))
                if i + len(ids) in checkpoints:
                    edits.capture(self, i + len(ids))
                if self.draft:
                    # The assistant only sees the trailing sliding window.
                    skip = min(len(ids), max(0, len(prompt) - 2048 - i))
                    if skip:
                        floor = max(floor, i + skip)
                    if skip < len(ids):
                        self.draft.commit(len(ids) - skip, skip)
                if not last and on_chunk is not None:
                    # The draft projection consumed the target taps. Both queued
                    # operations and the peer use the same ordered CUDA stream.
                    on_chunk()
        if reuse and block_kv is not None and block_kv.enabled:
            block_kv.capture_from_engine(self, prompt)
        if sampling is not None and pred[0] not in STOP:
            pred[0] = self.sample_row(sampling, 0, ())
        if grammar and not grammar.consume(pred[0]):
            pred[0] = self.numeric_argmax(grammar, 0)
        repeat_guard.observe(pred[0])
        phrase_guard.observe(pred[0])
        first = time.perf_counter()
        out, pos, steps, proposed, accepted = [pred[0]], len(prompt), 0, 0, 0
        self.sync_global_bounds(pos)
        if on_tokens:
            on_tokens(out)
        lookup = None
        native_head = self.draft is not None and self.draft.head is not None
        fused = bool(self.draft and self.tree and self.graphs and self.grouped)
        policy = DraftPolicy() if fused and draft_mode == "auto" else None
        device_steps = fused_steps = lookup_steps = tail_steps = compact_steps = 0
        widths = {8: 0, 12: 0, 16: 0}
        recent = []
        # The fused projection and alternate proposal ranks did not improve
        # short, budgeted replies. Keep this choice local to the request.
        options = DecodeOptions() if concise and pos <= 2048 else self.decode_options
        compact = bool(
            fused
            and native_head
            and self.draft.excluded
            and self.draft.excluded.isdisjoint(prompt)
            and out[0] not in self.draft.excluded
        )
        edit = None
        if fused and self.prompt_lookup and sampling is None and draft_mode != "off":
            from .nvfp4_draft import EditSpan

            edit = EditSpan.for_request(prompt, limit)
        copy_tree = (
            fused
            and self.prompt_lookup
            and self.draft.lookup_index is not None
            and pos > 2048
        )
        if (
            fused
            and draft_mode != "off"
            and limit > 2
            and out[-1] not in STOP
            and pos + 16 <= self.ctx
        ):
            self.draft.begin_tree(limit - 1, prompt if copy_tree else None)
        while (
            len(out) < limit
            and out[-1] not in STOP
            and not repeat_guard.tripped
            and not phrase_guard.tripped
        ):
            if self.paged_kv is not None and pos + 16 > self.paged_kv.capacity:
                self.paged_kv.ensure(min(pos + 16, self.ctx))
            self.sync_global_bounds(pos)
            # Stop between committed blocks so prefix reuse and accounting
            # follow the normal completion path.
            if stop_when is not None and stop_when(out):
                break
            if budget and budget.pending:
                # Re-evaluate the last anchor and overwrite any discarded KV
                # suffix. Score the first real user token after all six markers.
                transition = len(out)
                batch = [out[-1], *_FINAL]
                first_user = self.run(batch, pos, 1)[0]
                if sampling is not None and first_user not in STOP:
                    first_user = self.sample_row(sampling, 0, out[-128:])
                if self.draft:
                    self.draft.commit(len(batch))
                if grammar:
                    for marker in _FINAL:
                        grammar.consume(marker)
                    if not grammar.consume(first_user):
                        first_user = self.numeric_argmax(grammar, 0)
                out.extend(_FINAL)
                out.append(first_user)
                steps += 1
                pos += len(batch)
                written = max(written, pos)
                if fused and draft_mode != "off" and pos + 16 <= self.ctx:
                    self.draft.begin_tree(limit - len(out))
                    compact = compact and self.draft.excluded.isdisjoint(
                        batch + [first_user]
                    )
                budget = None
                if on_tokens:
                    on_tokens(out)
                continue
            batch, layout, edges = [out[-1]], None, None
            paused = bool(policy and policy.left)
            single = draft_mode == "off" or paused
            tick = time.perf_counter() if policy else 0
            if not single and fused and len(out) + 1 == limit and pos + 16 <= self.ctx:
                # The target alone emits the last token. The common path below
                # still updates the assistant state if this prefix will be reused.
                tail_steps += 1
            elif not single and self.draft and pos + 16 <= self.ctx:
                if (
                    steps == 0
                    and self.tree
                    and self.grouped
                    and self.prompt_lookup
                    and not copy_tree
                    and len(prompt) > 2048
                ):
                    from .nvfp4_draft import PromptLookup

                    lookup = PromptLookup(prompt)
                if fused:
                    on_device = native_head and not copy_tree and lookup is None
                    tail = None
                    candidate = edit.propose(out) if edit else None
                    if candidate is not None:
                        lookup_steps += 1
                    elif copy_tree:
                        # Pass exactly 16 committed IDs before the anchor.
                        tail = out[-17:-1]
                        if len(tail) < 16:
                            tail = list(prompt[len(tail) - 16 :]) + tail
                        lookup_steps += 1
                    elif not on_device:
                        candidate = self.draft.propose(
                            pos, out[-1], lookup, out[-17:-1]
                        )
                    use_compact = compact and (
                        on_device or (copy_tree and options.native_lookup)
                    )
                    width = (
                        verify_width(pos, limit - len(out), recent)
                        if options.adaptive and candidate is None
                        else 16
                    )
                    widths[width] += 1
                    gpu_sample = bool(
                        sampling is not None
                        and getattr(self, "sample_cfg", None) is not None
                        and sampling.top_k <= 256
                    )
                    step_options = (
                        options._replace(calibration=120)
                        if sampling is not None
                        and options.calibration == 0
                        and 0.35 <= sampling.temperature <= 0.75
                        else options
                    )
                    verify_kwargs = {
                        "compact": use_compact,
                        "width": width,
                        "options": step_options,
                    }
                    if gpu_sample:
                        verify_kwargs["sampling"] = sampling
                        if sampling.repetition_penalty > 1.0:
                            verify_kwargs["recent"] = out[-128:]
                    emitted = self.draft.verify_tree(
                        pos,
                        out[-1],
                        candidate,
                        tail,
                        **verify_kwargs,
                    )
                    if gpu_sample and emitted is None:
                        # Rare degenerate flat-logit fallback: sample row 0 on CPU
                        # and restart the speculative tree from that token.
                        chosen = self.sample_row(sampling, 0, out[-128:])
                        emitted = [chosen]
                        remaining = limit - len(out) - len(emitted)
                        if remaining and chosen not in STOP:
                            self.draft.begin_tree(remaining)
                    elif sampling is not None and not gpu_sample:
                        # Speculative sampling over the verified tree path.
                        # Matching samples keep full tree speed; a divergence
                        # trims the speculative suffix just like grammar masking.
                        tree_rows = self.g.get(self.path, len(emitted), np.int32)
                        recent_window = list(out[-128:])
                        for j, token in enumerate(emitted):
                            chosen = self.sample_row(
                                sampling, int(tree_rows[j]), recent_window[-128:]
                            )
                            if chosen != token:
                                emitted = emitted[:j] + [chosen]
                                remaining = limit - len(out) - len(emitted)
                                if remaining and chosen not in STOP:
                                    self.draft.begin_tree(remaining)
                                break
                            if chosen in STOP:
                                emitted = emitted[: j + 1]
                                break
                            recent_window.append(chosen)
                    recent.append(len(emitted))
                    if (
                        budget
                        and not budget.done
                        and len(out) + len(emitted) >= budget.soft
                    ):
                        emitted = budget.clip(out, emitted)
                    if grammar:
                        # Only a masked winner needs a logit read. Keep the valid
                        # path up to its input and discard all speculative suffixes.
                        for j, token in enumerate(emitted):
                            if not grammar.consume(token):
                                row = int(
                                    self.g.get(at(self.path, j * 4), 1, np.int32)[0]
                                )
                                emitted = emitted[:j] + [
                                    self.numeric_argmax(grammar, row)
                                ]
                                remaining = limit - len(out) - len(emitted)
                                if remaining and emitted[-1] not in STOP:
                                    self.draft.begin_tree(remaining)
                                break
                    if use_compact:
                        compact_steps += 1
                        compact = self.draft.excluded.isdisjoint(emitted)
                    written = max(written, pos + width)
                    steps += 1
                    fused_steps += 1
                    device_steps += int(on_device)
                    proposed += width - 1
                    for j, token in enumerate(emitted):
                        hit = repeat_guard.observe(token) or phrase_guard.observe(token)
                        if hit:
                            emitted = emitted[: j + 1]
                            if (
                                budget is not None
                                and not budget.done
                                and tuple((out + emitted)[:3]) == _SELF
                                and 200007 not in out
                                and 200007 not in emitted
                            ):
                                budget.done = budget.pending = True
                                phrase_guard.reset()
                                repeat_guard.reset()
                                phrase_recovered = True
                            break
                    accepted += len(emitted) - 1
                    out.extend(emitted)
                    pos += len(emitted)
                    if policy:
                        policy.verified(
                            len(emitted) - 1,
                            time.perf_counter() - tick,
                            limit - len(out),
                            200023 in emitted or 200007 in emitted,
                        )
                    if on_tokens:
                        on_tokens(out)
                    continue
                batch, layout, edges = self.draft.propose(
                    pos, out[-1], lookup, out[-17:-1]
                )
            written = max(written, pos + len(batch))
            gpu_single = bool(
                (single or (fused and len(batch) == 1))
                and sampling is not None
                and sampling.top_k <= 256
                and getattr(self, "sample_cfg", None) is not None
            )
            if gpu_single:
                predictions = self.run(
                    batch, pos, 1, sampler=sampling, recent=out[-128:]
                )
            else:
                predictions = self.run(batch, pos, len(batch), layout)
            steps += 1
            proposed += len(batch) - 1
            path = []
            node = 0
            while node is not None:
                path.append(node)
                token = (
                    self.sample_row(sampling, node, out[-128:])
                    if sampling is not None and not gpu_single
                    else predictions[node]
                )
                if grammar and not grammar.consume(token):
                    token = self.numeric_argmax(grammar, node)
                if budget and not budget.done and len(out) + 1 >= budget.soft:
                    budget.clip(out, [token])
                out.append(token)
                hit = repeat_guard.observe(token) or phrase_guard.observe(token)
                if hit and (
                    budget is not None
                    and not budget.done
                    and tuple(out[:3]) == _SELF
                    and 200007 not in out
                ):
                    budget.done = budget.pending = True
                    phrase_guard.reset()
                    repeat_guard.reset()
                    phrase_recovered = True
                    break
                if (
                    hit
                    or token in STOP
                    or len(out) == limit
                    or (budget and budget.pending)
                ):
                    break
                if edges is not None:
                    node = edges.get((node, token))
                else:
                    node = (
                        node + 1
                        if node + 1 < len(batch) and token == batch[node + 1]
                        else None
                    )
            used = len(path)
            accepted += used - 1
            if self.draft and (reuse or (out[-1] not in STOP and len(out) < limit)):
                if path[-1] != used - 1:
                    self.host_path[:used] = path
                    self.g.upload(self.host_path[:used], self.path)
                    self.g.launch(
                        "compact_path",
                        52 + 65,
                        256,
                        self.kvptrs,
                        self.taps,
                        self.start,
                        self.path,
                        used,
                        self.layers[0].cap,
                        self.ctx,
                    )
                self.draft.commit(used)
            pos += used
            if paused:
                compact = compact and out[-1] not in self.draft.excluded
                resume = policy.target(
                    time.perf_counter() - tick, out[-1] in (200007, 200023)
                )
                if (
                    resume
                    and pos + 16 <= self.ctx
                    and len(out) + 1 < limit
                    and out[-1] not in STOP
                ):
                    # The tree's device counter did not advance while paused.
                    # The common single-token path already committed draft KV.
                    self.draft.begin_tree(limit - len(out))
            if on_tokens:
                on_tokens(out)
        self.g.sync()
        if reuse:
            self.previous = tuple(cache_prompt) + tuple(out[:-1])
            self.previous_draft = self.draft
            self.written = written
            self.draft_floor = floor
        end = time.perf_counter()
        return out, {
            "prompt": len(prompt),
            "generated": len(out),
            "steps": steps,
            "proposed": proposed,
            "accepted": accepted,
            "ttft": round(first - start, 4),
            "prefill_s": first - start,
            "decode_s": end - first,
            "cached": cached,
            "host_action": host_action,
            "host_bytes": host_bytes,
            "host_ms": host_ms,
            "pp": round((len(prompt) - cached) / (first - start), 2),
            "tg": round((len(out) - 1) / max(end - first, 1.0e-6), 2),
            "allocated_gib": round(self.g.allocated / 2**30, 3),
            "chunk": self.chunk,
            "native_attention": self.native_attention,
            "native_draft_head": native_head
            and lookup is None
            and not copy_tree
            and proposed > 0,
            "device_steps": device_steps,
            "draft_mode": draft_mode if self.draft else "off",
            "draft_pauses": policy.pauses if policy else 0,
            "draft_paused_steps": policy.paused_steps if policy else 0,
            "fused_steps": fused_steps,
            "lookup_steps": lookup_steps,
            "tail_steps": tail_steps,
            "compact_steps": compact_steps,
            "verify_widths": widths,
            "number_grammar": grammar is not None,
            "constrained_steps": grammar.reselections if grammar else 0,
            "answer_transition": transition,
            "concise": concise,
            "repeat_breaker": repeat_guard.tripped or phrase_guard.tripped,
            "phrase_recovered": phrase_recovered,
            "sparse_global": bool(getattr(self, "sparse_global", False)),
            "block_kv_assembled": assembled,
            "selective_prefill": selective_applied,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument(
        "--assistant",
        nargs="?",
        const="auto",
        default=None,
        help="DFlash-2 assistant directory, 'ko', 'stock', or bare flag to use QALT_ASSISTANT",
    )
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--chunk", type=int, default=None)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--prompt", default="Calculate 39+52. Reply only with the number."
    )
    parser.add_argument("--effort", choices=EFFORTS, default=DEFAULT_EFFORT)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--no-graphs", action="store_true")
    parser.add_argument(
        "--no-prompt-lookup",
        action="store_true",
        help="Use only draft-model candidates for long inputs",
    )
    parser.add_argument(
        "--no-concise",
        action="store_true",
        help="Disable the short-answer system instruction for low-effort single turns",
    )
    parser.add_argument(
        "--no-answer-budget",
        action="store_true",
        help="Let reasoning consume the full output budget",
    )
    attention = parser.add_mutually_exclusive_group()
    parser.add_argument(
        "--no-number-grammar",
        action="store_true",
        help="Disable the final answer constraint for explicit number-only requests",
    )
    attention.add_argument(
        "--bf16-first",
        dest="v160_attention",
        action="store_false",
        help="Keep BF16 QKV activations through the first four target layers",
    )
    attention.add_argument(
        "--v160-attention",
        action="store_true",
        help="Use the uniform NVFP4 attention projection policy from v1.6.0",
    )
    attention.add_argument(
        "--bf16-attention",
        action="store_true",
        help="Restore the earlier target attention projections for up to 512 rows",
    )
    parser.add_argument(
        "--bf16-draft", action="store_true", help="Keep BF16 assistant activations"
    )
    parser.add_argument(
        "--full-draft-vocab",
        action="store_true",
        help="Score every token in the assistant even on short ASCII and Korean requests",
    )
    parser.add_argument(
        "--scalar-decode",
        action="store_true",
        help="Use the original per-head FP32 attention reduction and BF16 draft projections",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Keep the model loaded for a local interactive chat",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Print the final answer as it is generated",
    )
    parser.add_argument(
        "--stats", action="store_true", help="Show timing for streamed answers"
    )
    parser.add_argument(
        "--linear", action="store_true", help="Use the original linear DFlash proposals"
    )
    args = parser.parse_args()
    if args.limit is None:
        args.limit = min(DEFAULT_LIMIT, args.ctx // 2)
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    assistant_path = None
    if args.assistant is not None:
        selector = None if args.assistant == "auto" else args.assistant
        assistant_path = resolve_assistant(selector)
        if not assistant_path.is_dir():
            hint = ""
            if assistant_path == Path(KO_ASSISTANT):
                hint = " Run: python -m glimmer.apply_ko_dflash2"
            parser.error(f"Assistant directory not found: {assistant_path}.{hint}")
    from .nvfp4_chat import TextTokenizer, interact, prepare_request, ui

    if args.chat:
        print(
            ui(
                "QALT · 모델을 GPU에 불러오는 중입니다.",
                "QALT · Loading model on GPU...",
            ),
            flush=True,
        )
    tok = TextTokenizer(args.model)
    args.concise = not (args.no_concise or args.no_answer_budget)
    engine = Engine(
        args.model,
        args.ctx,
        args.chunk,
        not args.no_graphs,
        assistant_path,
        grouped=not args.scalar_decode,
        prompt_lookup=not args.no_prompt_lookup,
        residual_draft=not args.bf16_draft,
        compact_draft=not args.full_draft_vocab,
        native_attention=not args.bf16_attention,
        v160_attention=args.v160_attention,
        number_grammar=not args.no_number_grammar,
        answer_budget=not args.no_answer_budget,
    )
    try:
        engine.tree = not args.linear
        if args.chat or args.stream:
            return interact(engine, tok, args)
        ids, short = prepare_request(
            tok,
            [{"role": "user", "content": args.prompt}],
            args.effort,
            args.limit,
            concise=args.concise,
            ctx=engine.ctx,
        )
        for _ in range(args.repeat):
            tokens, stats = engine.generate(ids, args.limit, concise=short)
            result = answer(tok, tokens)
            print(
                json.dumps(
                    {"answer": result, "complete": tokens[-1] in STOP, **stats},
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if not result:
                raise RuntimeError("No final answer. Check model or increase --limit.")
    finally:
        engine.g.close()


if __name__ == "__main__":
    main()
