"""QALT Glimmer 1.5 · single-sequence inference directly from Meta INT4 shards."""

import copy
import json
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open

from . import tree
from .ops import (
    Q4,
    SampleBuffers,
    dequant_i32,
    flash,
    gate,
    int8_mm,
    invoke,
    lib,
    norm,
    quant_i8,
    resume,
    rms,
    swiglu_i32_to_i8,
)
from .vision import IMAGE_TOKEN_ID

PREFIX = "model.language_model."
STOP = {200001, 200008}
TAPS = (1, 13, 25, 37, 49)


class Shards:
    def __init__(self, path, bits=16):
        self.bits = bits
        self.path = Path(path)
        self.files = {}
        for p in sorted(self.path.glob("*.safetensors")):
            f = safe_open(p, framework="pt", device="cpu")
            for key in f.keys():  # noqa: SIM118 - safe_open exposes keys(), not iteration.
                if key in self.files:
                    raise ValueError(f"Duplicate tensor {key}")
                self.files[key] = f

    def read(self, key, dev):
        return self.files[key].get_tensor(key).to(dev)

    def linear(self, dev, *names):
        def get(kind):
            a = [self.read(n + ".weight_" + kind, dev) for n in names]
            return torch.cat(a) if len(a) > 1 else a[0]

        return Q4(get("packed"), get("offset"), get("scale"), self.bits)


class Embedding:
    def __init__(self, f, dev):
        self.q, self.z, self.s = [
            f.read(PREFIX + "embed_tokens.weight_" + t, dev)
            for t in ("packed", "offset", "scale")
        ]

        if (
            self.q.shape != (202048, 3328)
            or self.q.dtype != torch.uint8
            or self.z.shape != (202048, 26)
            or self.s.shape != self.z.shape
        ):
            raise ValueError("Unexpected token embedding format")

    def raw(self, ids):
        q = self.q.index_select(0, ids)
        z = self.z.index_select(0, ids).float()
        s = self.s.index_select(0, ids).float()
        x = torch.stack([q & 15, q >> 4], -1).view(len(ids), 26, 256)
        return ((x + z[:, :, None]) * s[:, :, None]).view(len(ids), 6656)

    def __call__(self, ids):
        return rms(self.raw(ids))


def rotary(ctx, dev):
    freq = 500000.0 ** (-torch.arange(64, device=dev, dtype=torch.float32) / 64.0)
    theta = torch.outer(torch.arange(ctx, device=dev, dtype=torch.float32), freq)
    return torch.stack([theta.cos(), theta.sin()], -1)


def local_capacity(ctx, chunk):
    return min(ctx, 2048 + max(2048, chunk))


def int8_prefill_mode():
    mode = os.getenv("QALT_SM86_INT8_PREFILL", "all").strip().lower()
    if mode in ("all", "1", "on", "true"):
        return "all"
    if mode in ("0", "off", "false"):
        return "off"
    if mode == "mlp":
        return mode
    raise ValueError("Expected QALT_SM86_INT8_PREFILL=all, mlp or off")


class _Int8Prefill:
    """One stage's projections run in stream order and share the GU-sized buffer."""

    def __init__(self, mode):
        self.mode = mode
        self.scratch = None

    def _mm(self, proj, a, xs):
        if self.scratch is None:
            self.scratch = a.new_empty(39936 * 6656)
        w, ws = proj.to_i8(self.scratch)
        return int8_mm(a, w), xs, ws

    def linear(self, proj, x):
        if proj.cached is not None:
            return proj(x)
        return dequant_i32(*self._mm(proj, *quant_i8(x)))

    def mlp(self, gu, down, x):
        if gu.cached is not None or down.cached is not None:
            # The cache budget can cover just one of the two projections.
            return self.linear(down, gate(self.linear(gu, x)))
        a, xs = swiglu_i32_to_i8(*self._mm(gu, *quant_i8(x)))
        return dequant_i32(*self._mm(down, a, xs))


class Layer:
    def __init__(self, f, dev, i, ctx, chunk, elastic=False):
        self.parallel = None
        self.tp = None
        self.i = i
        self.window = 2048 if i % 4 != 3 else 0
        self.cap = (
            local_capacity(ctx, chunk) if self.window else (0 if elastic else ctx)
        )
        self.k = torch.empty(self.cap, 2, 128, device=dev, dtype=torch.half)
        self.v = torch.empty_like(self.k)
        p = f"{PREFIX}layers.{i}."

        def group(prefix, *names):
            return f.linear(dev, *(p + prefix + "." + n + "_proj" for n in names))

        self.qkvg = group("self_attn", "q", "k", "v", "gate")
        self.out = group("self_attn", "o")
        self.gu = group("mlp", "gate", "up")
        self.down = group("mlp", "down")
        for proj, dims in zip(
            (self.qkvg, self.out, self.gu, self.down),
            ((8704, 6656), (6656, 4096), (39936, 6656), (6656, 19968)),
        ):
            if (proj.n, proj.k) != dims:
                raise ValueError(f"Invalid projection in layer {i}")

        def weight(k):
            return f.read(PREFIX + k + ".weight", dev).float()

        self.pre, self.post, self.middle, self.end = [
            weight(f"layers.{i}.{n}_layernorm") + 1
            for n in ("input", "post_attention", "pre_feedforward", "post_feedforward")
        ]
        self.next = (
            weight(f"layers.{i + 1}.input_layernorm") + 1 if i < 51 else weight("norm")
        )

        if any(
            x.shape != (6656,)
            for x in (self.pre, self.post, self.middle, self.end, self.next)
        ):
            raise ValueError("Unexpected norm size")

    def __call__(
        self, x, r, pos, cq, ck, trig, info, capacity, local, end, prefill=None
    ):
        tp = self.tp if info is not None else None
        int8_attn = prefill is not None and prefill.mode == "all" and self.i >= 4
        if int8_attn:
            z = prefill.linear(self.qkvg, x)
        else:
            z = tp.project(x) if tp else self.qkvg(x)
        q = z.new_empty((len(x), 32, 128))
        scratch = getattr(self, "kv_scratch", None)
        k, v = (self.k, self.v) if scratch is None else scratch.unbind()
        if info is not None:
            invoke(
                lib.treekv,
                z,
                q,
                k,
                v,
                pos,
                trig,
                info,
                int(bool(self.window)),
                self.cap,
            )
            if scratch is not None:
                self.kv_transfer(self, pos, len(x), end)
            if self.window or capacity:
                a = tree.packed(
                    q,
                    k,
                    v,
                    pos,
                    info,
                    self.window,
                    2048 if self.window else capacity,
                    self.cap,
                )
            else:
                a = tree.attend(q, k, v, cq, ck, pos, info, self.window)
        else:
            invoke(
                lib.kv,
                z,
                q,
                k,
                v,
                pos,
                trig,
                len(x),
                int(bool(self.window)),
                self.cap,
            )
            if scratch is not None:
                self.kv_transfer(self, pos, len(x), end)
            if self.window:
                if local is not None:
                    k, v, ck, start = local
                    gather = (
                        lib.gather_local_kv_graph
                        if start is None
                        else lib.gather_local_kv
                    )
                    invoke(
                        gather,
                        self.k,
                        self.v,
                        k,
                        v,
                        pos if start is None else start,
                        len(k),
                        self.cap,
                    )
                elif end is not None:
                    k, v = k[:end], v[:end]
            a = flash(q, k, v, cq, ck, self.window)
        if int8_attn:
            y = prefill.linear(self.out, gate(z, a))
        else:
            y = tp.finish(self, z, a) if tp else self.out.attention(z, a)
        x = norm(y, r, self.post, self.middle)
        if info is not None and self.parallel is not None:
            y = self.parallel(self, x)
        elif prefill is not None:
            y = prefill.mlp(self.gu, self.down, x)
        else:
            y = self.down(self.gu.swiglu(x))
        return norm(y, r, self.end, self.next)


class Stage:
    # Warm snapshots restore immutable weights without calling __init__.
    _prefill = None

    def release_prefill_scratch(self):
        self._prefill = None

    def __init__(self, f, dev, start, stop, ctx, taps, chunk, kv_mode="static"):
        self.kv_mode = kv_mode
        self.dev = dev
        self.vocab = None
        self.first = start == 0
        self.last = stop == 52
        self.taps = taps
        self.transfers = {}
        self.fast_attn = True
        self.graphs = {}
        self.sample_bufs = None
        self.local_cap = local_capacity(ctx, chunk)
        self.stream = torch.cuda.Stream(device=dev)
        self.ctx = ctx
        with torch.cuda.device(dev):
            self.trig = rotary(ctx, dev)
            if self.first:
                self.embed = Embedding(f, dev)
            self.layers = [
                Layer(f, dev, i, ctx, chunk, kv_mode != "static")
                for i in range(start, stop)
            ]
            if self.last:
                self.head = f.linear(dev, "lm_head")
                if (self.head.n, self.head.k) != (202048, 6656):
                    raise ValueError("Invalid language head")
            self.kv_ptrs = torch.tensor(
                [x.data_ptr() for l in self.layers for x in (l.k, l.v)],
                device=dev,
                dtype=torch.long,
            )
            self.kv_caps = torch.tensor(
                [l.cap for l in self.layers for _ in (l.k, l.v)],
                device=dev,
                dtype=torch.int32,
            )
            if kv_mode != "static":
                from .sm86_kv import install

                install(self)
            torch.cuda.synchronize(dev)

    def prepare_sampling(self, sampling, recent):
        if self.sample_bufs is None:
            self.sample_bufs = SampleBuffers(self.dev)
        self.sample_bufs.prepare(sampling, recent)

    def forward(
        self,
        data,
        pos,
        all_logits,
        skip_head=False,
        info=None,
        capacity=None,
        sampling=None,
        recent=(),
        return_logits=False,
        *,
        offset=None,
        capture=False,
        image_embeds=None,
        need_taps=None,
    ):
        if offset is None:
            offset = int(pos.item())
        if info is not None and capacity is None and self.fast_attn:
            capacity = next((n for n in (512, 2048, 8192) if offset <= n), None)
        n = len(data)
        cq = pos.new_zeros(2)
        cq[1].fill_(n)
        ck = pos.new_zeros(2)
        ck[1:] = pos + n if info is None else pos
        # Reuse one contiguous local KV scratch pair across the whole stage.
        # After wrap n <= cap - 2047, so every needed prefix token survives.
        local = None
        end = offset + n
        if info is None and end > self.local_cap:
            count = min(offset, 2047) + n
            if count > self.local_cap:
                raise ValueError("Input exceeds local KV chunk capacity")
            k = torch.empty((count, 2, 128), device=self.dev, dtype=torch.half)
            lengths = pos.new_zeros(2)
            lengths[1].fill_(count)
            local = (k, torch.empty_like(k), lengths, None if capture else end - count)
        r = self.embed(data) if self.first else data.clone()
        if self.first and image_embeds is not None:
            mask = data == IMAGE_TOKEN_ID
            if int(mask.sum().item()) != len(image_embeds):
                raise ValueError("Image token count does not match embedding rows")
            r[mask] = image_embeds.to(r.device, dtype=r.dtype)
        # Keep the original layer-24 RMS reduction independent of placement.
        start = self.layers[0]
        x = (
            (rms(r) * start.pre).half()
            if self.first or start.i == 24
            else resume(r, start.pre)
        )
        taps = []
        pending = []
        if need_taps is None:
            need_taps = self.taps
        prefill = None
        if (
            n >= 64
            and info is None
            and not capture
            and getattr(start.qkvg, "bits", 0) == 16
        ):
            mode = int8_prefill_mode()
            if mode != "off":
                if self._prefill is None or self._prefill.mode != mode:
                    self._prefill = _Int8Prefill(mode)
                prefill = self._prefill
        for block in self.layers:
            if block.i == 24 and block is not start:
                x = (rms(r) * block.pre).half()
            x = block(
                x,
                r,
                pos,
                cq,
                ck,
                self.trig,
                info,
                capacity,
                local,
                None if capture else end,
                prefill,
            )
            # DFlash target_layer_ids refer to outputs of zero-based layers.
            if need_taps and block.i in TAPS:
                transfer = self.transfers.get(block.i)
                if transfer is not None and info is not None:
                    taps.append(transfer.start(r))
                    pending.append(transfer)
                else:
                    taps.append(r.half())
        for transfer in pending:
            torch.cuda.current_stream().wait_event(transfer.done)
        if self.last and not skip_head:
            # Positive output multiplier and tanh preserve the greedy argmax.
            if (
                info is not None
                and all_logits
                and sampling is None
                and not return_logits
                and self.vocab is not None
                and self.head is self.vocab.owner
            ):
                return self.vocab(x), taps
            scores = self.head(x if all_logits else x[-1:])
            if return_logits:
                return scores, taps
            if sampling is None:
                result = scores.argmax(1)
            else:
                if not capture:
                    self.prepare_sampling(sampling, recent)
                result = self.sample_bufs(scores)
                if not capture:
                    result = self.sample_bufs.finish(result, sampling, recent)
        else:
            result = r
        return result, taps

    def run(
        self,
        data,
        offset,
        graph,
        all_logits,
        info=None,
        *,
        skip_head=False,
        sampling=None,
        recent=(),
        return_logits=False,
        image_embeds=None,
        need_taps=None,
    ):
        if not self.last or skip_head or return_logits:
            sampling = None
        with torch.cuda.device(self.dev):
            if not graph:
                pos = torch.tensor([offset], device=self.dev, dtype=torch.int32)
                return self.forward(
                    data,
                    pos,
                    all_logits,
                    skip_head,
                    info,
                    sampling=sampling,
                    recent=recent,
                    return_logits=return_logits,
                    offset=offset,
                    image_embeds=image_embeds,
                    need_taps=need_taps,
                )
            capacity = None
            if self.fast_attn and info is not None:
                capacity = next((n for n in (512, 2048, 8192) if offset <= n), None)
            wrapped = info is None and offset + len(data) > self.local_cap
            key = (
                len(data),
                all_logits,
                info is not None,
                capacity,
                wrapped,
                sampling is not None,
                return_logits,
                skip_head,
            )
            if sampling is not None:
                # Advance once per replay, including the first warmup + capture.
                self.prepare_sampling(sampling, recent)
            if key not in self.graphs:
                buf = data.clone()
                nodes = info.clone() if info is not None else None
                pos = torch.tensor([offset], device=self.dev, dtype=torch.int32)
                graph = torch.cuda.CUDAGraph()

                def execute():
                    return self.forward(
                        buf,
                        pos,
                        all_logits,
                        skip_head,
                        nodes,
                        capacity,
                        sampling=sampling,
                        return_logits=return_logits,
                        offset=offset,
                        capture=True,
                    )

                self.stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.stream):
                    execute()
                torch.cuda.current_stream().wait_stream(self.stream)
                with torch.cuda.graph(graph, stream=self.stream):
                    result = execute()
                self.graphs[key] = (graph, buf, pos, result, nodes)
            graph, buf, pos, result, nodes = self.graphs[key]
            if info is not None:
                nodes.copy_(info)
            buf.copy_(data)
            pos.fill_(offset)
            graph.replay()
            if sampling is not None:
                sampled, taps = result
                return self.sample_bufs.finish(sampled, sampling, recent), taps
            return result


def sync(devices):
    for i in devices:
        torch.cuda.synchronize(i)


def handoff_kv(src, dst, end):
    """Copy the live suffix in at most two physical slices of matching rings."""
    count = min(end, src.window) if src.window else end
    start = (end - count) % src.cap
    first = min(count, src.cap - start)
    for a, b in ((src.k, dst.k), (src.v, dst.v)):
        b[start : start + first].copy_(a[start : start + first])
        if count > first:
            b[: count - first].copy_(a[: count - first])


class Glimmer:
    def __init__(
        self,
        path,
        ctx=131072,
        devices=(1, 0),
        split=36,
        chunk=2048,
        graphs=True,
        assistant=None,
        pipeline=True,
        bits=16,
        draft_bits=16,
        prefill_cache=True,
        parallel=True,
        helper_layers=0,
        prefill_split=None,
        gate_groups=2,
        tp52=None,
        tp_groups=8,
        kv_mode="static",
    ):
        if kv_mode not in ("static", "auto", "int8") or (
            kv_mode != "static" and len(devices) != 1
        ):
            raise ValueError("Elastic KV requires a single device")
        path = Path(path)
        config = json.loads((path / "config.json").read_text())["text_config"]
        if (
            config["model_type"] != "muse_glimmer_text"
            or config["num_hidden_layers"] != 52
            or any(
                config.get(k) != v
                for k, v in {
                    "intermediate_size": 19968,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 2,
                    "head_dim": 128,
                    "sliding_window": 2048,
                    "qk_scale_factor": 3.87,
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                }.items()
            )
            or config["hidden_size"] != 6656
            or config["vocab_size"] != 202048
            or config["layer_types"]
            != (["sliding_attention"] * 3 + ["full_attention"]) * 13
            or config["layer_rope_theta"] != [500000.0, 500000.0, 500000.0, 0] * 13
        ):
            raise ValueError("Requires Muse Glimmer 1.5 30B INT4")
        if not 1 <= ctx <= 262144 or not 1 <= chunk <= 4096 or not 0 < split < 52:
            raise ValueError("Invalid context, chunk or split")
        if len(set(devices)) != len(devices) or len(devices) not in (1, 2):
            raise ValueError("Expected one or two distinct CUDA GPUs")
        if type(helper_layers) is not int or not 0 <= helper_layers <= split:
            raise ValueError("Invalid number of assisted first-stage layers")
        if type(gate_groups) is not int or not 0 <= gate_groups <= 16:
            raise ValueError("Expected 0 to 16 extra gate groups")
        if prefill_split is None:
            prefill_split = (
                min(32, split) if parallel and assistant is not None else split
            )
        if type(prefill_split) is not int or not 1 <= prefill_split <= split:
            raise ValueError("Expected 1 <= prefill_split <= split")
        if tp52 is not None and (
            tp52 not in ("full", "overlap", "ffn")
            or len(devices) != 2
            or not parallel
            or bits != 16
            or draft_bits != 16
            or assistant is None
            or helper_layers != 0
        ):
            raise ValueError(
                "TP52 needs two GPUs, a DFlash-2 assistant, 16-bit planes and no helper override"
            )
        if type(tp_groups) is not int or not 1 <= tp_groups <= 20:
            raise ValueError("TP52 requires 1 to 20 peer groups")
        self.elastic_kv = kv_mode != "static"
        self.ctx, self.devices, self.chunk, self.graphs = ctx, devices, chunk, graphs
        if bits not in (0, 12, 16) or draft_bits not in (0, 12, 16):
            raise ValueError("Invalid activation precision")
        f = Shards(path, bits)
        bounds = [0, 52] if len(devices) == 1 else [0, split, 52]
        self.stages = [
            Stage(
                f,
                d,
                bounds[i],
                bounds[i + 1],
                ctx,
                assistant is not None,
                chunk,
                kv_mode,
            )
            for i, d in enumerate(devices)
        ]
        self.pipeline = pipeline
        self.buffers = None
        self.copy_streams = [torch.cuda.Stream(device=d) for d in self.devices]
        self.draft = None
        if assistant is not None:
            from .draft import Proposer

            self.draft = Proposer(assistant, self.stages[0], draft_bits)
            if len(devices) == 1 and self.draft.head is None and bits == draft_bits:
                self.draft.head = self.stages[0].head
            if self.draft.head is None:
                with torch.cuda.device(devices[0]):
                    f.bits = draft_bits
                    self.draft.head = f.linear(devices[0], "lm_head")
        if len(devices) == 2 and parallel and bits == 16 and assistant is not None:
            from .share import Bridge, TapTransfer, Work

            if tp52 is not None:
                from .tp import configure

                configure(self.stages, tp52, tp_groups, gate_groups)
            else:
                for i, stage in enumerate(self.stages):
                    # Keep the first part of verification entirely on the lead GPU.
                    # The lead always assists the second stage.
                    count = helper_layers if i == 0 else len(stage.layers)
                    if count:
                        b = Bridge(
                            stage.dev, devices[1 - i], gate_groups if i == 1 else 0
                        )
                        for layer in stage.layers[-count:]:
                            layer.parallel = Work(layer, b)
            if draft_bits == 16:
                from .vocabulary import Vocab

                target = self.stages[1]
                target.transfers = {
                    i: TapTransfer(target.dev, self.draft.d) for i in TAPS if i >= split
                }
                target.vocab = Vocab(target.head, self.draft.head, 1, 16)
                self.draft.vocab = Vocab(self.draft.head, target.head, 16, 15)
            sync(devices)
        # The input pipeline favors near-equal stages. Reconstruct only
        # the boundary layers on the second GPU for multi-chunk prefill.
        self.prefill_stages = self.stages
        self.handoff = []
        if self.pipeline and len(devices) == 2 and prefill_split < split:
            a, b = (copy.copy(st) for st in self.stages)
            f.bits = bits
            with torch.cuda.device(b.dev):
                replicas = [
                    Layer(f, b.dev, i, ctx, chunk) for i in range(prefill_split, split)
                ]
            self.handoff = list(zip(replicas, a.layers[prefill_split:]))
            a.layers = a.layers[:prefill_split]
            b.layers = replicas + b.layers
            self.prefill_stages = [a, b]
        torch.cuda.empty_cache()
        self.prefill_bytes = []
        for stage in self.prefill_stages:
            used = 0
            if prefill_cache:
                with torch.cuda.device(stage.dev):
                    # Keep workspace for graph capture, attention and cuBLAS.
                    free, _ = torch.cuda.mem_get_info(stage.dev)
                    budget = min(6 << 30, max(0, free - (5 << 30)))
                    for attr in ("gu", "down", "qkvg", "out"):
                        for layer in stage.layers:
                            proj = getattr(layer, attr)
                            size = 2 * proj.n * proj.k
                            if used + size <= budget:
                                try:
                                    proj.cached = proj.dense()
                                except torch.cuda.OutOfMemoryError:
                                    budget = 0
                                    break
                                used += size
                    torch.cuda.synchronize(stage.dev)
            self.prefill_bytes.append(used)

    def release_prefill_scratch(self):
        stages = getattr(self, "stages", ())
        for stage in set(stages).union(getattr(self, "prefill_stages", ())):
            stage.release_prefill_scratch()

    def run(
        self,
        ids,
        offset,
        decode=False,
        all_logits=False,
        tree_info=None,
        *,
        skip_head=False,
        sampling=None,
        recent=(),
        return_logits=False,
        image_embeds=None,
        need_taps=None,
    ):
        """Return target IDs or, with return_logits, raw device FP16 scores."""
        if decode and image_embeds is not None:
            raise ValueError("Image embeddings are only valid during prefill")
        if not 0 <= offset or offset + len(ids) > self.ctx or not len(ids):
            raise ValueError("Context exceeded")
        if tree_info is not None and (
            len(ids) != 16
            or offset < 16
            or len(tree_info) != 32
            or not all(
                0 <= d <= i and m > 0 and (m >> i) == 1 and m.bit_count() == d + 1
                for i, (d, m) in enumerate(zip(tree_info[:16], tree_info[16:]))
            )
        ):
            raise ValueError("Invalid tree or position")
        if getattr(self.stages[0], "global_cap", self.ctx) < offset + len(ids):
            raise ValueError("KV capacity was not reserved")
        x = torch.tensor(ids, device=self.devices[0], dtype=torch.long)
        taps = []
        for stage in self.stages:
            x, feats = stage.run(
                x.to(stage.dev),
                offset,
                self.graphs and decode,
                all_logits,
                torch.tensor(tree_info, dtype=torch.int32, device=stage.dev)
                if tree_info is not None
                else None,
                skip_head=skip_head,
                sampling=sampling,
                recent=recent,
                return_logits=return_logits,
                image_embeds=image_embeds if stage.first else None,
                need_taps=need_taps,
            )
            taps.extend(feats)
        return (x if return_logits or skip_head else x.tolist()), taps

    def piped(self, ids, spec, sampling=None):
        # Two pinned slots work even across a PCIe host bridge with P2P off.
        a, b = self.prefill_stages
        if self.buffers is None:
            self.buffers = torch.empty(
                (2, self.chunk, 6656), dtype=torch.float32, pin_memory=True
            )
        tokens = torch.tensor(ids, device=a.dev, dtype=torch.long)
        streams = [torch.cuda.current_stream(d) for d in self.devices]
        consumed = [None, None]
        saved = []
        for j, offset in enumerate(range(0, len(ids), self.chunk)):
            slot = j % 2
            part = tokens[offset : offset + self.chunk]
            buf = self.buffers[slot, : len(part)]
            last = offset + len(part) == len(ids)
            need_taps = spec and offset + len(part) > len(ids) - 2048
            with torch.cuda.device(a.dev):
                pos = torch.full((1,), offset, dtype=torch.int32, device=a.dev)
                state, left = a.forward(
                    part, pos, False, offset=offset, need_taps=need_taps
                )
                tx, rx = self.copy_streams
                tx.wait_stream(streams[0])
                if consumed[slot] is not None:
                    tx.wait_event(consumed[slot])
                with torch.cuda.stream(tx):
                    buf.copy_(state, non_blocking=True)
                    state.record_stream(tx)
                    ready = tx.record_event()
            with torch.cuda.device(b.dev):
                with torch.cuda.stream(rx):
                    rx.wait_event(ready)
                    state = buf.to(b.dev, non_blocking=True)
                    consumed[slot] = rx.record_event()
                streams[1].wait_event(consumed[slot])
                state.record_stream(streams[1])
                pos = torch.full((1,), offset, dtype=torch.int32, device=b.dev)
                out, right = b.forward(
                    state,
                    pos,
                    False,
                    skip_head=not last,
                    sampling=sampling,
                    offset=offset,
                    need_taps=need_taps,
                )
            if need_taps:
                saved.append(left + right)
        # Only layers with different owners need a copy. For local
        # attention earlier entries can no longer enter the 2K window.
        for src, dst in self.handoff:
            handoff_kv(src, dst, len(ids))
        return out.tolist(), saved

    @torch.inference_mode()
    def generate(
        self,
        ids,
        limit,
        force=False,
        width=16,
        branching=True,
        temperature=1.0,
        fitted=True,
        sampling=None,
    ):
        """Use a glimmer.nvfp4.Sampler for the target. temperature tunes the selector."""
        if not 0.01 <= temperature <= 10:
            raise ValueError("Invalid selector temperature")
        if not 1 <= width <= 16:
            raise ValueError("Expected width 1..16")
        if (
            not ids
            or min(ids) < 0
            or max(ids) >= 202048
            or limit < 1
            or len(ids) + limit > self.ctx
        ):
            raise ValueError("Invalid tokens or context exceeded")
        spec = self.draft is not None and width > 1
        start = time.perf_counter()
        saved = []
        try:
            if self.pipeline and len(self.stages) == 2 and len(ids) > self.chunk:
                output, saved = self.piped(ids, spec, sampling)
            else:
                for begin in range(0, len(ids), self.chunk):
                    part = ids[begin : begin + self.chunk]
                    end = begin + len(part)
                    need_taps = spec and end > len(ids) - 2048
                    output, taps = self.run(
                        part,
                        begin,
                        skip_head=end != len(ids),
                        sampling=sampling,
                        need_taps=need_taps,
                    )
                    if need_taps:
                        saved.append(taps)
        finally:
            self.release_prefill_scratch()
        first = time.perf_counter()
        pos = len(ids)
        if spec:
            taps = [torch.cat(items)[-2048:] for items in zip(*saved)]
            begin = pos - len(taps[0])
            self.draft.reset_window(begin)
        if spec and branching and fitted:
            history = torch.empty(len(ids) + limit, dtype=torch.int32, device="cpu")
            history[:pos] = torch.tensor(ids, dtype=torch.int32)
            filled = pos
        cycles = accepted = tries = 0
        while len(output) < limit and (force or output[-1] not in STOP):
            if spec and pos + 16 <= self.ctx:
                lattice = self.draft.propose(taps, begin, pos, output[-1])
                if branching and width == 16 and pos >= 16:
                    if fitted:
                        for t in output[filled - len(ids) :]:
                            history[filled] = t
                            filled += 1
                        tokens, info, edges = tree.fitted(
                            lattice, history, filled, temp=temperature
                        )
                    else:
                        tokens, info, edges = tree.branch(
                            *tree.unpack(lattice), output[-1], temp=temperature
                        )
                    verified, taps = self.run(
                        tokens,
                        pos,
                        True,
                        True,
                        info,
                        sampling=sampling,
                        recent=output[-128:] if sampling is not None else (),
                    )
                    path = tree.walk(verified, edges)
                    n = len(path)
                    verified = [verified[i] for i in path]
                    taps = tree.commit(self.stages, taps, path, pos)
                else:
                    guess = tree.chain(*tree.unpack(lattice))[: width - 1]
                    verified, taps = self.run(
                        [output[-1]] + guess,
                        pos,
                        True,
                        True,
                        sampling=sampling,
                        recent=output[-128:] if sampling is not None else (),
                    )
                    n = 1
                    for a, b in zip(guess, verified):
                        if a != b:
                            break
                        n += 1
                tries += width - 1
                # Count only tokens actually emitted before a stop or the limit.
                # A full proposal consumes 16 feature slots. Its rejected
                # suffix is overwritten by the next draft block before attention.
                if width != 16:
                    taps = [t[:n] for t in taps]
                begin = pos
                pos += n
                for j, tok in enumerate(verified[:n]):
                    accepted += int(j < n - 1)
                    output.append(tok)
                    if len(output) == limit or (not force and tok in STOP):
                        break
            else:
                more, _ = self.run(
                    output[-1:],
                    pos,
                    True,
                    sampling=sampling,
                    recent=output[-128:] if sampling is not None else (),
                )
                output.extend(more)
                pos += 1
            cycles += 1
        end = time.perf_counter()
        return output, {
            "prompt": len(ids),
            "generated": len(output),
            "pp": len(ids) / (first - start),
            "tg": (len(output) - 1) / max(end - first, 1.0e-9),
            "total": end - start,
            "cycles": cycles,
            "accepted": accepted,
            "proposed": tries,
        }
