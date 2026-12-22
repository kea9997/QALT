"""QALT single-GPU Muse Glimmer NVFP4 text backend for SM120."""

import argparse
import ctypes as C
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from safetensors import safe_open

from .__main__ import answer, encode
from .download_nvfp4 import REPOS, ROOT
from .sm120 import GPU, P

DEFAULT, ASSISTANT = [ROOT / repo.split("/")[1] for repo in REPOS]
D, FF, VOCAB = 6656, 19968, 202048
TAPS = (1, 13, 25, 37, 49)
STOP = (200001, 200008)
PREFIX = "model.language_model."
# Four warps per CTA. Twenty stripes give 160 CTAs for a 16-node pass.
DECODE_SPLITS = 20


def at(ptr, offset):
    return P(ptr.value + offset)


def local_capacity(ctx, chunk):
    # Keep a second window for turns that contain a long reasoning span.
    return min(ctx, 2048 + max(2048, chunk))


def memory(ctx, chunk):
    return 39 * local_capacity(ctx, chunk) * 1024 + 13 * ctx * 288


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
        self, g, f, k, parts, quant=False, *, prefill=False, residual=False, order=None
    ):
        if order is not None and (not residual or parts != [("lm_head", VOCAB)]):
            raise ValueError("Only the native assistant vocabulary supports a row map")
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
            g.launch("residual_pack", k // 128, 128, x, q, s, k, int(k == FF), rows)
            g.launch(
                "draft_logits" if scores else f"residual4_{split}",
                (score_rows or n) * split // 64,
                128,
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
    def __init__(self, engine, f, i):
        g = engine.g
        self.local = int(i % 4 != 3)
        self.cap = (
            local_capacity(engine.ctx, engine.chunk) if self.local else engine.ctx
        )
        self.kv = g.alloc(self.cap * (1024 if self.local else 288))
        p = PREFIX + f"layers.{i}."
        a, m = p + "self_attn.", p + "mlp."
        self.qkv = Linear(
            g,
            f,
            D,
            [
                (a + kind + "_proj", n)
                for kind, n in zip(("q", "k", "v", "gate"), (4096, 256, 256, 4096))
            ],
            prefill=True,
            residual=engine.native_attention,
        )
        self.o = Linear(
            g,
            f,
            4096,
            [(a + "o_proj", D)],
            prefill=True,
            residual=engine.native_attention,
        )
        self.gu = Linear(
            g, f, D, [(m + "gate_proj", FF), (m + "up_proj", FF)], True, prefill=True
        )
        self.down = Linear(g, f, FF, [(m + "down_proj", D)], True, prefill=True)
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
    ):
        auto = chunk is None
        if auto:
            chunk = min(ctx, 4608)
        if not 16 <= chunk <= 4608 or not chunk <= ctx <= 1048576:
            raise ValueError("Require 16 <= chunk <= 4608 and chunk <= ctx <= 1048576")
        self.ctx, self.graphs = ctx, graphs
        self.grouped = grouped
        self.prompt_lookup = prompt_lookup
        self.residual_draft = grouped and residual_draft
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
        g.lt = None
        if chunk > 512:
            from .lt_fp4 import Lt

            extra = 1.70 * 2**30 + chunk * 410000
            try:
                if base + memory(ctx, chunk) + extra > free:
                    raise MemoryError("Insufficient dedicated VRAM for long prefill")
                g.lt = Lt(g)
            except (OSError, MemoryError) as exc:
                if not auto:
                    g.close()
                    raise
                chunk = 512
                warnings.warn(f"{exc}. Using the 512-token path.", RuntimeWarning)
        if base + memory(ctx, chunk) > free:
            g.close()
            raise MemoryError(
                "Insufficient dedicated VRAM. Check for another loaded model, reduce --ctx or omit --assistant."
            )
        self.chunk = chunk
        # The same packed weights serve small residual projections and
        # cuBLASLt prefill. Without Lt, keep the BF16 projection layout.
        self.native_attention = bool(grouped and native_attention and g.lt)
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
        self.z, self.q, self.a = (
            g.alloc(chunk * 8704 * 2),
            g.alloc(chunk * 8192),
            g.alloc(chunk * 8192),
        )
        self.gu, self.h = g.alloc(chunk * FF * 4), g.alloc(16 * FF * 2)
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
        split_rows = chunk if ctx > 262144 else min(chunk, 512)
        self.attn = g.alloc(max(split_rows * 4, 16 * DECODE_SPLITS) * 32 * 132 * 4)
        self.trig = g.alloc(ctx * 512)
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

    def clear_prefix(self):
        self.previous = ()
        self.previous_draft = None
        self.written = 0
        self.draft_floor = 0

    def prefix_length(self, prompt):
        if self.previous_draft is not self.draft:
            return 0
        count = 0
        for a, b in zip(self.previous, prompt):
            if a != b:
                break
            count += 1
        count = min(count, len(prompt) - 1)
        # Speculation can overwrite up to 15 rejected rows beyond the
        # accepted prefix. Only reuse when every required local KV survives.
        if max(self.written - self.layers[0].cap, self.draft_floor) > max(
            0, count - 2047
        ):
            return 0
        return count

    def attention(self, n, l, draft, gain=None):
        gain = gain or P()
        splits = 16 if draft else 4
        if n > 512 and not draft and (l.local or self.ctx <= 262144):
            buf = self.g.repack[0]
            # An unaligned start may straddle an extra physical tile.
            tiles = (l.cap + 15) // 16 + int(l.local)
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

    def forward(self, n, scores, tree):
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
        for i, l in enumerate(self.layers):
            gain = l.qkv(self.x, self.z, n) or P()
            call(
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
            if n > 16:
                self.attention(n, l, False, gain)
            elif self.grouped:
                splits = DECODE_SPLITS
                call(
                    "grouped_local" if l.local else "grouped_global",
                    (2, n, splits // 4),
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
        if scores:
            self.head(
                at(self.x, (n - scores) * D * 2), self.logits, scores, scores=True
            )
            parts = self.g.repack[0]
            call("greedy_parts", (64, scores, 1), 256, self.logits, parts)
            call("greedy", scores, 32, parts, self.next)

    def run(self, ids, offset, scores, layout=None):
        n = len(ids)
        if (
            not 0 < n <= self.chunk
            or not 0 <= offset <= self.ctx - n
            or not 0 <= scores <= min(n, 16)
        ):
            raise ValueError("Invalid context or chunk range")
        if min(ids) < 0 or max(ids) >= VOCAB:
            raise ValueError("Invalid token")
        g = self.g
        self.inputs[0] = offset
        self.inputs[1 : 1 + n] = ids
        tree = P()
        if layout is not None:
            if n != 16 or layout.shape != (272,):
                raise ValueError("Expected a 16-node tree")
            self.inputs[17 : 17 + 272] = layout
            tree = self.layout

        # The graph owns both transfers. Always fence before reusing host
        # arrays, including prompt passes with no logits.
        def execute():
            g.upload(self.inputs[: 289 if layout is not None else n + 1], self.start)
            self.forward(n, scores, tree)
            if scores:
                g.download(self.next, self.predictions[:scores])

        key = ("target", n, scores, self.draft is not None, layout is not None)
        if self.graphs and (
            n in (1, 16, self.chunk) or key in g.graphs or len(g.graphs) < 32
        ):
            g.replay(key, execute)
        else:
            execute()
        g.sync()
        return self.predictions[:scores].tolist()

    def generate(self, prompt, limit, *, on_tokens=None, reuse=False):
        if not prompt or limit <= 0 or len(prompt) + limit > self.ctx:
            raise ValueError("Prompt and generation must fit --ctx")
        start = time.perf_counter()
        cached = self.prefix_length(prompt) if reuse else 0
        floor = self.draft_floor if cached else 0
        self.clear_prefix()
        written = len(prompt)
        for i in range(cached, len(prompt), self.chunk):
            ids = prompt[i : i + self.chunk]
            last = i + len(ids) == len(prompt)
            pred = self.run(ids, i, int(last))
            if self.draft:
                # The assistant only sees the trailing sliding window.
                skip = min(len(ids), max(0, len(prompt) - 2048 - i))
                if skip:
                    floor = max(floor, i + skip)
                if skip < len(ids):
                    self.draft.commit(len(ids) - skip, skip)
        first = time.perf_counter()
        out, pos, steps, proposed, accepted = [pred[0]], len(prompt), 0, 0, 0
        if on_tokens:
            on_tokens(out)
        lookup = None
        native_head = self.draft is not None and self.draft.head is not None
        fused = bool(self.draft and self.tree and self.graphs and self.grouped)
        device_steps = fused_steps = lookup_steps = tail_steps = compact_steps = 0
        compact = bool(
            fused
            and native_head
            and pos <= 2048
            and self.draft.excluded
            and self.draft.excluded.isdisjoint(prompt)
            and out[0] not in self.draft.excluded
        )
        copy_tree = (
            fused
            and self.prompt_lookup
            and self.draft.lookup_index is not None
            and pos > 2048
        )
        if fused and limit > 2 and out[-1] not in STOP and pos + 16 <= self.ctx:
            self.draft.begin_tree(limit - 1, prompt if copy_tree else None)
        while len(out) < limit and out[-1] not in STOP:
            batch, layout, edges = [out[-1]], None, None
            if fused and len(out) + 1 == limit and pos + 16 <= self.ctx:
                # The target alone emits the last token. The common path below
                # still updates the assistant state if this prefix will be reused.
                tail_steps += 1
            elif self.draft and pos + 16 <= self.ctx:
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
                    on_device = native_head and pos <= 2048
                    candidate = tail = None
                    if copy_tree:
                        # Pass exactly 16 committed IDs before the anchor.
                        tail = out[-17:-1]
                        if len(tail) < 16:
                            tail = list(prompt[len(tail) - 16 :]) + tail
                        lookup_steps += 1
                    elif not on_device:
                        candidate = self.draft.propose(
                            pos, out[-1], lookup, out[-17:-1]
                        )
                    use_compact = compact and on_device
                    emitted = self.draft.verify_tree(
                        pos, out[-1], candidate, tail, compact=use_compact
                    )
                    if use_compact:
                        compact_steps += 1
                        compact = self.draft.excluded.isdisjoint(emitted)
                    written = max(written, pos + 16)
                    steps += 1
                    fused_steps += 1
                    device_steps += int(on_device)
                    proposed += 15
                    accepted += len(emitted) - 1
                    out.extend(emitted)
                    pos += len(emitted)
                    if on_tokens:
                        on_tokens(out)
                    continue
                batch, layout, edges = self.draft.propose(
                    pos, out[-1], lookup, out[-17:-1]
                )
            written = max(written, pos + len(batch))
            predictions = self.run(batch, pos, len(batch), layout)
            steps += 1
            proposed += len(batch) - 1
            path = []
            node = 0
            while node is not None:
                path.append(node)
                token = predictions[node]
                out.append(token)
                if token in STOP or len(out) == limit:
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
            if on_tokens:
                on_tokens(out)
        self.g.sync()
        if reuse:
            self.previous = tuple(prompt) + tuple(out[:-1])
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
            "cached": cached,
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
            "fused_steps": fused_steps,
            "lookup_steps": lookup_steps,
            "tail_steps": tail_steps,
            "compact_steps": compact_steps,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--assistant", type=Path, nargs="?", const=ASSISTANT)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--chunk", type=int, default=None)
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument(
        "--prompt", default="Calculate 39+52. Reply only with the number."
    )
    parser.add_argument(
        "--effort", choices=["low", "medium", "high", "xhigh"], default="low"
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--no-graphs", action="store_true")
    parser.add_argument(
        "--no-prompt-lookup",
        action="store_true",
        help="Use only draft-model candidates for long inputs",
    )
    parser.add_argument(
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
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    from .nvfp4_chat import TextTokenizer, interact, ui

    if args.chat:
        print(
            ui(
                "QALT · 모델을 GPU에 불러오는 중입니다.",
                "QALT · Loading model on GPU...",
            ),
            flush=True,
        )
    tok = TextTokenizer(args.model)
    ids = encode(tok, args.prompt, args.effort)
    engine = Engine(
        args.model,
        args.ctx,
        args.chunk,
        not args.no_graphs,
        args.assistant,
        grouped=not args.scalar_decode,
        prompt_lookup=not args.no_prompt_lookup,
        residual_draft=not args.bf16_draft,
        compact_draft=not args.full_draft_vocab,
        native_attention=not args.bf16_attention,
    )
    try:
        engine.tree = not args.linear
        if args.chat or args.stream:
            return interact(engine, tok, args)
        for _ in range(args.repeat):
            tokens, stats = engine.generate(ids, args.limit)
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
