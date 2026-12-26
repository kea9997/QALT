"""QALT batched DFlash-2 proposer for the matching INT4 assistant."""

import json
from pathlib import Path

import torch

from .engine import TAPS, Shards
from .ops import I, P, flash, invoke, lib, rms

lib.draft_pack.argtypes = [P] * 7 + [I, I, P]
lib.draft_pair_residual.argtypes = [P] * 4 + [I, P]


def rotate(h, weight, table):
    cs = table[:, None, :, :]
    a, b = rms(h, weight).chunk(2, -1)
    return torch.cat(
        [a * cs[..., 0] - b * cs[..., 1], b * cs[..., 0] + a * cs[..., 1]], -1
    ).half()


def pack(raw, slots, table, weights, cache):
    n = len(raw)
    commit = cache.ndim == 5
    if (
        not raw.is_cuda
        or raw.dtype != torch.half
        or cache.dtype != torch.half
        or table.dtype != torch.float32
        or weights.dtype != torch.float32
        or slots.dtype != torch.long
        or any(
            not t.is_contiguous() or t.device != raw.device
            for t in (raw, slots, table, weights, cache)
        )
        or cache.ndim not in (4, 5)
        or cache.shape[-2:] != (8, 128)
        or cache.shape[:-3] != ((5, 2) if commit else (2,))
        or raw.shape != ((n, 5, 2, 8, 128) if commit else (n, 48, 128))
        or table.shape != (n, 64, 2)
        or weights.shape != (40, 128)
        or slots.shape != (n,)
    ):
        raise ValueError("Invalid draft projection or cache")
    x = raw[:, :, 0].reshape(n, 40, 128) if commit else raw[:, :40]
    normed = rms(x).contiguous()
    q = None if commit else raw.new_empty((n, 32, 128))
    invoke(
        lib.draft_pack, normed, raw, table, weights, slots, cache, q, cache.size(-3), n
    )
    return q


class Conv:
    def __init__(self, f, p, d):
        self.base = f.read(p + ".base_kernel", d).float().contiguous().view(4, 6656)
        self.kernel = f.read(p + ".kernel_projection.weight", d).half()

    def mix(self, x, proj, side):
        if (
            not x.is_cuda
            or x.device != proj.device
            or x.device != self.base.device
            or side not in (0, 1)
            or x.shape != (16, 6656)
            or x.dtype != torch.half
            or proj.shape != (16, 1664)
            or proj.dtype != torch.half
        ):
            raise ValueError("Unexpected DFlash convolution dimensions")
        out = x.new_empty(x.shape, dtype=torch.float32 if side else torch.half)
        invoke(
            lib.draft_pair_residual,
            x.contiguous(),
            proj.contiguous(),
            self.base,
            out,
            side,
        )
        return out

    def __call__(self, x, fn):
        proj = x @ self.kernel.T
        return self.mix(fn(self.mix(x, proj, 0)), proj, 1)


# Preserve more than the full 2,048-token attention window on every slide.
HALF_CACHE = 4096


class DraftLayer:
    def __init__(self, f, i, d, cache):
        p = f"layers.{i}."
        self.ca = Conv(f, p + "attention_conv", d)
        self.cm = Conv(f, p + "mlp_conv", d)
        self.pre, self.post, self.qn, self.kn = [
            f.read(p + name + ".weight", d).float()
            for name in (
                "input_layernorm",
                "post_attention_layernorm",
                "self_attn.q_norm",
                "self_attn.k_norm",
            )
        ]

        def group(prefix, *keys):
            return f.linear(d, *(p + prefix + "." + key + "_proj" for key in keys))

        self.qkv = group("self_attn", "q", "k", "v")
        self.o = group("self_attn", "o")
        self.gu = group("mlp", "gate", "up")
        self.down = group("mlp", "down")
        if (self.gu.n, self.gu.k, self.down.n, self.down.k) != (
            39936,
            6656,
            6656,
            19968,
        ):
            raise ValueError("Invalid draft MLP dimensions")
        self.cache = cache
        self.k, self.v = cache.unbind(0)
        self.qkn = torch.cat((self.qn.expand(32, 128), self.kn.expand(8, 128)))

    def __call__(self, r, idx, rot, cq, ck):
        def attention(x):
            raw = self.qkv(x).view(16, 48, 128)
            q = pack(raw, idx, rot, self.qkn, self.cache)
            a = flash(q, self.k, self.v, cq, ck, 2048, causal=False)
            return self.o(a.view(16, -1))

        r = r + self.ca(rms(r, self.pre).half(), attention)
        return r + self.cm(
            rms(r, self.post).half(), lambda z: self.down(self.gu.swiglu(z))
        )


class Proposer:
    def __init__(self, path, stage, bits=16):
        config = json.loads((Path(path) / "config.json").read_text())["dflash_config"]
        if (
            tuple(config["target_layer_ids"]) != TAPS
            or config["block_size"] != 16
            or config["selector_top_k"] != 16
        ):
            raise ValueError("Expected matching Glimmer 1.5 DFlash2 assistant")
        self.d = d = stage.dev
        self.stage = stage
        f = Shards(path, bits)
        with torch.cuda.device(d):
            self.fc = f.linear(d, "fc")
            self.hidden = f.read("hidden_norm.weight", d).float()
            self.norm = f.read("norm.weight", d).float()
            self.cache = torch.empty(
                (5, 2, min(stage.ctx + 32, 2 * HALF_CACHE), 8, 128),
                device=d,
                dtype=torch.half,
            )
            self.layers = [DraftLayer(f, i, d, self.cache[i]) for i in range(5)]
            self.kn = torch.cat([l.kn.expand(8, 128) for l in self.layers])
            self.kv = f.linear(
                d,
                *(
                    f"layers.{i}.self_attn.{t}_proj"
                    for i in range(5)
                    for t in ("k", "v")
                ),
            )
            self.head = None  # Glimmer resolves device and precision sharing.
            self.vocab = None
            self.rank = f.read("candidate_selector.hidden_projection.weight", d).half()
            self.pred = f.read("candidate_selector.predecessor_codebook", d).float()
            self.succ = f.read("candidate_selector.successor_codebook", d).float()
            self.ids = torch.full(
                (16,), config["mask_token_id"], device=d, dtype=torch.long
            )
            self.cq = torch.tensor([0, 16], device=d, dtype=torch.int32)
            self.arange = torch.arange(16, device=d)
            self.graph = None
            self.origin = 0
            self.bias = torch.zeros(1, device=d, dtype=torch.long)

    def reset_window(self, begin):
        self.origin = begin // HALF_CACHE * HALF_CACHE
        self.bias.fill_(self.origin)

    def slide(self, pos):
        if pos + 16 <= self.origin + 2 * HALF_CACHE:
            return
        self.cache[:, :, :HALF_CACHE].copy_(self.cache[:, :, HALF_CACHE:])
        self.origin += HALF_CACHE
        self.bias.fill_(self.origin)

    def commit(self, features, positions):
        x = rms(self.fc(features), self.hidden).half()
        kv = self.kv(x).view(len(x), 5, 2, 8, 128)
        trig = self.stage.trig.index_select(0, positions)
        slots = positions - self.bias
        pack(kv, slots, trig, self.kn, self.cache)

    def flush(self, taps, begin, pos):
        """Commit only accepted rows when no proposal will consume these taps."""
        with torch.cuda.device(self.d):
            self.slide(pos)
            features = torch.cat([t[: pos - begin].to(self.d) for t in taps], -1)
            self.commit(features, torch.arange(begin, pos, device=self.d))

    def forward(self, pos, base, features):
        self.commit(features, self.arange + base)
        idx = self.arange + pos
        ck = torch.cat([self.cq[:1], (pos - self.bias).int() + 16])
        r = self.stage.embed.raw(self.ids)
        trig = self.stage.trig.index_select(0, idx)
        slots = idx - self.bias
        for layer in self.layers:
            r = layer(r, slots, trig, self.cq, ck)
        h = rms(r[1:], self.norm).half()
        if self.vocab is not None:
            scores, choices = self.vocab(h)
        else:
            scores, choices = self.head(h).topk(16, dim=-1)
        hproj = (h @ self.rank.T).float()
        # Construct conditional scores for all predecessor/candidate pairs.
        prev = torch.cat((self.ids[:1].expand(1, 16), choices[:-1]))
        edges = torch.bmm(
            self.pred[prev] * hproj[:, None, :], self.succ[choices].transpose(1, 2)
        )
        return torch.cat(
            [choices.float(), (scores.float()[:, None, :] + edges).flatten(1)], 1
        )

    def propose(self, taps, begin, pos, anchor):
        with torch.cuda.device(self.d):
            self.slide(pos)
            features = torch.cat([t.to(self.d) for t in taps], -1)
            # Before verification any rejected positions are overwritten by
            # the subsequent draft block. No stale KV can enter its prefix.
            if len(features) != 16:
                idx = torch.arange(begin, pos, device=self.d)
                self.commit(features, idx)
                features = features[-1:].expand(16, -1).contiguous()
                begin = pos - 1
            self.ids[0].fill_(anchor)
            if self.graph is None:
                self.pos = torch.tensor([pos], device=self.d)
                self.start = torch.tensor([begin], device=self.d)
                self.features = features.clone()
                self.graph = torch.cuda.CUDAGraph()
                self.stream = stream = torch.cuda.Stream(device=self.d)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    self.forward(self.pos, self.start, self.features)
                torch.cuda.current_stream().wait_stream(stream)
                with torch.cuda.graph(self.graph, stream=stream):
                    self.out = self.forward(self.pos, self.start, self.features)
            self.pos.fill_(pos)
            self.start.fill_(begin)
            self.features.copy_(features)
            self.graph.replay()
            return self.out.cpu()
