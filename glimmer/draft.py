"""QALT batched DFlash-2 proposer for the matching INT4 assistant."""

import json
from pathlib import Path

import torch

from .engine import TAPS, Shards
from .ops import flash, gate, rms


def rotate(h, weight, table):
    cs = table[:, None, :, :]
    a, b = rms(h, weight).chunk(2, -1)
    return torch.cat(
        [a * cs[..., 0] - b * cs[..., 1], b * cs[..., 0] + a * cs[..., 1]], -1
    ).half()


class Conv:
    def __init__(self, f, p, d):
        self.base = f.read(p + ".base_kernel", d).float()
        self.kernel = f.read(p + ".kernel_projection.weight", d).half()

    @staticmethod
    def mix(x, c):
        a = x.float() * c[:, 0]
        a[1:] += x[:-1].float() * c[1:, 1]
        return a.half()

    def __call__(self, x, fn):
        # Token-dependent depthwise, two causal taps on either side.
        c = (x @ self.kernel.T).float().view(16, 2, 2, 416, 1)
        c = (c + self.base.view(1, 2, 2, 416, 16)).flatten(3)
        return self.mix(fn(self.mix(x, c[:, 0])), c[:, 1])


class DraftLayer:
    def __init__(self, f, i, d, ctx):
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
        self.k = torch.empty((ctx + 32, 8, 128), device=d, dtype=torch.half)
        self.v = torch.empty_like(self.k)

    def __call__(self, r, idx, rot, cq, ck):
        def attention(x):
            q, k, v = self.qkv(x).view(16, 48, 128).split([32, 8, 8], 1)
            self.k.index_copy_(0, idx, rotate(k, self.kn, rot))
            self.v.index_copy_(0, idx, v)
            q = rotate(q, self.qn, rot)
            a = flash(q, self.k, self.v, cq, ck, 2048, causal=False)
            return self.o(a.view(16, -1))

        r = r + self.ca(rms(r, self.pre).half(), attention)
        return r + self.cm(
            rms(r, self.post).half(), lambda z: self.down(gate(self.gu(z)))
        )


class Proposer:
    def __init__(self, path, stage):
        config = json.loads((Path(path) / "config.json").read_text())["dflash_config"]
        if (
            tuple(config["target_layer_ids"]) != TAPS
            or config["block_size"] != 16
            or config["selector_top_k"] != 16
        ):
            raise ValueError("Expected matching Glimmer 1.5 DFlash2 assistant")
        self.d = d = stage.dev
        self.stage = stage
        f = Shards(path)
        with torch.cuda.device(d):
            self.fc = f.linear(d, "fc")
            self.hidden = f.read("hidden_norm.weight", d).float()
            self.norm = f.read("norm.weight", d).float()
            self.layers = [DraftLayer(f, i, d, stage.ctx) for i in range(5)]
            self.kv = f.linear(
                d,
                *(
                    f"layers.{i}.self_attn.{t}_proj"
                    for i in range(5)
                    for t in ("k", "v")
                ),
            )
            self.head = stage.head if stage.last else None
            self.rank = f.read("candidate_selector.hidden_projection.weight", d).half()
            self.pred = f.read("candidate_selector.predecessor_codebook", d).float()
            self.succ = f.read("candidate_selector.successor_codebook", d).float()
            self.ids = torch.full(
                (16,), config["mask_token_id"], device=d, dtype=torch.long
            )
            self.cq = torch.tensor([0, 16], device=d, dtype=torch.int32)
            self.arange = torch.arange(16, device=d)
            self.graph = None

    def commit(self, features, positions):
        x = rms(self.fc(features), self.hidden).half()
        kv = self.kv(x).view(len(x), 5, 2, 8, 128)
        trig = self.stage.trig.index_select(0, positions)
        for i, layer in enumerate(self.layers):
            layer.k.index_copy_(0, positions, rotate(kv[:, i, 0], layer.kn, trig))
            layer.v.index_copy_(0, positions, kv[:, i, 1])

    def forward(self, pos, base, features):
        self.commit(features, self.arange + base)
        idx = self.arange + pos
        ck = torch.cat([self.cq[:1], pos.int() + 16])
        r = self.stage.embed.raw(self.ids)
        trig = self.stage.trig.index_select(0, idx)
        for layer in self.layers:
            r = layer(r, idx, trig, self.cq, ck)
        h = rms(r[1:], self.norm).half()
        logits = self.head(h)
        scores, choices = logits.topk(16, dim=-1)
        hproj = (h @ self.rank.T).float()
        # Greedy conditional chain over the draft's top-16 candidates.
        prev = torch.cat((self.ids[:1].expand(1, 16), choices[:-1]))
        edges = torch.bmm(
            self.pred[prev] * hproj[:, None, :], self.succ[choices].transpose(1, 2)
        )
        best = (scores.float()[:, None, :] + edges).argmax(-1)
        chosen = []
        i = self.arange[:1] * 0
        for row in range(15):
            i = best[row].index_select(0, i)
            chosen.append(choices[row].index_select(0, i))
        return torch.cat(chosen)

    def propose(self, taps, begin, pos, anchor):
        with torch.cuda.device(self.d):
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
                stream = self.stage.stream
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
            return self.out.tolist()
