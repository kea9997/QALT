"""DFlash-2 tree and linear proposals. Only the target commits tokens."""

import heapq
import math

import numpy as np

from .nvfp4 import FF, STOP, TAPS, VOCAB, D, Linear, Shards, at, local_capacity
from .sm120 import P

_DRAFT_ORDER_CACHE = {}


def draft_order(model):
    """Group ASCII, Hangul, punctuation and byte pieces in a contiguous prefix."""
    import re
    from pathlib import Path

    from tokenizers import Tokenizer

    path = Path(model) / "tokenizer.json"
    if not path.is_file():
        return None, None
    st = path.stat()
    cache_key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    cached = _DRAFT_ORDER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    tok = Tokenizer.from_file(str(path))
    # Partial UTF-8 tokens can decode to a replacement character by themselves.
    active = re.compile(
        r"[\x00-\x7f\u1100-\u11ff\u2000-\u22ff\u3130-\u318f\uac00-\ud7af\ufffd]*"
    )
    keep = np.fromiter(
        (
            i < 2048
            or i >= 200000
            or bool(active.fullmatch(tok.decode([i], skip_special_tokens=False)))
            for i in range(VOCAB)
        ),
        dtype=bool,
        count=VOCAB,
    )
    # A native head CTA produces 64 scores. Pad using real vocabulary rows.
    other = np.flatnonzero(~keep)
    keep[other[: len(other) % 64]] = True
    order = np.concatenate((np.flatnonzero(keep), np.flatnonzero(~keep)))
    result = (order.astype(np.int32), frozenset(map(int, np.flatnonzero(~keep))))
    _DRAFT_ORDER_CACHE[cache_key] = result
    return result


def prompt_index(ids):
    """Offsets, original IDs, then continuation positions in stable bucket order."""
    tokens = np.asarray(ids, dtype=np.int32)
    if not 4 <= len(tokens) <= 1 << 20:
        raise ValueError("Invalid prompt index length")
    keys = ((tokens[:-3] * 257 + tokens[1:-2]) * 257 + tokens[2:-1]) & 65535
    index = np.empty(65537 + len(tokens) + len(keys), np.int32)
    index[0] = 0
    np.cumsum(np.bincount(keys, minlength=65536), out=index[1:65537])
    index[65537 : 65537 + len(tokens)] = tokens
    index[65537 + len(tokens) :] = np.argsort(keys, kind="stable") + 3
    return index


# A linear tree has the same depth/ancestor ABI as the ranked proposal tree.
_LINEAR = np.zeros((17, 16), np.int32)
_LINEAR[0] = np.arange(16)
_LINEAR[1:] = np.tril(np.broadcast_to(_LINEAR[0], (16, 16)))
_LINEAR = _LINEAR.ravel()
_LINEAR.setflags(write=False)


class EditSpan:
    """Offer unchanged fenced source to the target, never append directly."""

    @classmethod
    def for_request(cls, ids, limit):
        # Muse tokenizer: opening fence, bare fence with newline. Keep this
        # bounded for very long agent histories and never inspect other slots.
        if limit < 32 or len(ids) < 64:
            return None
        window = ids[-32768:]
        if 1488 in window or 2223 in window:
            return cls(window)
        return None

    def __init__(self, ids):
        self.source = "".join(map(chr, ids))
        self.resume = 0
        self.expected = 0

    def propose(self, out):
        n = len(out)
        if n < max(8, self.resume):
            return None
        tail = "".join(map(chr, out[-32:]))
        # After a full hit, try the same occurrence before a suffix search.
        src = self.source
        end = self.expected
        if end < 8 or not src.startswith(tail[-8:], end - 8):
            for size in (32, 16, 8):
                if len(tail) < size:
                    continue
                pos = src.rfind(tail[-size:], 0, -15)
                if pos >= 0:
                    end = pos + size
                    break
            else:
                return None
        if end + 15 > len(src):
            return None
        self.expected = end + 16
        self.resume = n + 5
        return [out[-1], *map(ord, src[end : end + 15])], _LINEAR, None


class PromptLookup:
    """Request-local token matching for prompts beyond the assistant window."""

    def __init__(self, ids):
        # One code point per ID (including special tokens). This is a lossless
        # integer representation, never decoded text or a serialized string.
        self.source = "".join(map(chr, ids))

    def continuation(self, tail):
        return self.match(tail)[0]

    def match(self, tail):
        # Longest 3..16 token suffix. Prefer the most recent occurrence on
        # ties and require a following token in the original prompt.
        result = None, 0
        n = 3
        limit = min(len(tail), 16)
        while n <= limit:
            pos = self.source.rfind(tail[-n:], 0, -1)
            if pos < 0:
                break
            candidate = ord(self.source[pos + n])
            while n < limit and pos and self.source[pos - 1] == tail[-n - 1]:
                pos -= 1
                n += 1
            result = candidate, n
            n += 1
        return result


def branches(
    lattice,
    anchor,
    temperature=1.0,
    lookup=None,
    history=(),
    *,
    calibrated=False,
    residual=False,
    native=False,
    control=None,
):
    """Rank 15 candidate nodes using conditional probabilities and optional copies."""
    queue = []
    tokens = [anchor]
    paths = [[0]]
    edges = {}
    rank = 0
    mass = advance = 1.0
    if lookup:
        recent = "".join(map(chr, history[-16:]))
        prefix = (lookup.source[-16:] + recent)[-16:]
    for j in range(1, 16):
        parent = j - 1
        depth = len(paths[parent]) - 1
        row = lattice[depth][16 + 16 * rank : 32 + 16 * rank]
        best = max(row)
        options = lattice[depth]
        temp = temperature
        if native:
            # CPU reference for proposal_tree. Broaden after an alternate
            # predecessor and deepen the leading continuations.
            temp = 2.2 if rank else (1.4 if depth else 1.6)
        probs = [math.exp((v - best) / temp) for v in row]
        if calibrated and not native:
            if residual and rank != 0:
                probs[0] *= 0.55
            elif not residual and rank == 0:
                probs[0] *= 1.2
        total = sum(probs)
        if native and control is not None:
            remaining, average = control
            if depth == 0 and average <= 640 and 1 / total < 0.55:
                advance = 0.95
            if depth + 1 >= remaining:
                mass = 0.0
        copied = None
        if lookup:
            suffix = prefix + "".join(chr(tokens[i]) for i in paths[parent])
            copied, length = lookup.match(suffix)
            if copied is not None:
                # Three-token overlaps often come from repeated field labels.
                # Only a longer match should take half the probability mass.
                copy_mass = total if length >= 6 else 0.1 * total
                try:
                    idx = options.index(copied, 0, 16)
                except ValueError:
                    probs.append(copy_mass)
                else:
                    probs[idx] += copy_mass
                total += copy_mass
        norm = mass / total
        for idx, p in enumerate(probs):
            candidate = options[idx] if idx < 16 else copied
            # STOP is emitted directly by the target. Its children cannot
            # be committed, so spend these slots on alternative paths.
            if candidate in STOP:
                continue
            heapq.heappush(queue, (-norm * p, parent, idx, candidate))
        neg, src, rank, candidate = heapq.heappop(queue)
        mass = -neg * advance
        token = int(candidate)
        # Out-of-shortlist copies have no predecessor row. Approximate their
        # children with the first row. The verifier still sees the true token.
        if rank == 16:
            rank = 0
        edges[src, token] = j
        paths.append(paths[src] + [j])
        tokens.append(token)
    layout = np.zeros(272, np.int32)
    for i, path in enumerate(paths):
        layout[i] = len(path) - 1
        layout[16 + i * 16 : 16 + i * 16 + len(path)] = path
    return tokens, layout, edges


def bf(x):
    return (x.view(np.uint32) >> 16).astype(np.uint16)


def dense_weights(w):
    # Each warp processes eight channels, reading pairs of BF16x2 per lane.
    return np.ascontiguousarray(
        w.reshape(-1, 8, D // 16, 2, 4, 2).transpose(0, 2, 1, 4, 3, 5)
    )


class DraftLayer:
    def __init__(self, e, f, i, warm=None):
        g = e.g
        p = f"layers.{i}."
        a, m = p + "self_attn.", p + "mlp."
        self.cap = local_capacity(e.ctx, e.chunk)
        self.cache = g.alloc(self.cap * 4096)
        if warm is not None:
            dp = f"draft.layers.{i}"
            self.qn = warm.restore_alloc(f"{dp}.qn")
            self.kn = warm.restore_alloc(f"{dp}.kn")
            self.pre = warm.restore_alloc(f"{dp}.pre")
            self.post = warm.restore_alloc(f"{dp}.post")
            self.conv = [
                (
                    warm.restore_alloc(f"{dp}.conv.{ci}.0"),
                    warm.restore_alloc(f"{dp}.conv.{ci}.1"),
                )
                for ci in (0, 1)
            ]
            self.kv = Linear(
                g,
                None,
                D,
                [(a + "k_proj", 1024), (a + "v_proj", 1024)],
                prefill=e.grouped,
                warm=warm,
                key_prefix=f"{dp}.kv",
            )
            self.qkv = Linear(
                g,
                None,
                D,
                [(a + "q_proj", 4096), (a + "k_proj", 1024), (a + "v_proj", 1024)],
                residual=e.residual_draft,
                warm=warm,
                key_prefix=f"{dp}.qkv",
            )
            self.o = Linear(
                g,
                None,
                4096,
                [(a + "o_proj", D)],
                residual=e.residual_draft,
                warm=warm,
                key_prefix=f"{dp}.o",
            )
            self.gu = Linear(
                g,
                None,
                D,
                [(m + "gate_proj", FF), (m + "up_proj", FF)],
                residual=e.residual_draft,
                warm=warm,
                key_prefix=f"{dp}.gu",
            )
            self.down = Linear(
                g,
                None,
                FF,
                [(m + "down_proj", D)],
                residual=e.residual_draft,
                warm=warm,
                key_prefix=f"{dp}.down",
            )
            return
        self.qn, self.kn = [
            g.put(f.read(a + k + "_norm.weight", (128,), "BF16")) for k in ("q", "k")
        ]
        self.pre, self.post = [
            g.put(f.read(p + k + "_layernorm.weight", (D,), "BF16"))
            for k in ("input", "post_attention")
        ]
        self.conv = [
            (
                g.put(f.read(p + k + "_conv.base_kernel", (2, 2, D), "BF16")),
                g.put(
                    dense_weights(
                        bf(
                            f.read(
                                p + k + "_conv.kernel_projection.weight",
                                (1664, D),
                                "BF16",
                            )
                        )
                    )
                ),
            )
            for k in ("attention", "mlp")
        ]
        self.kv = Linear(
            g, f, D, [(a + "k_proj", 1024), (a + "v_proj", 1024)], prefill=e.grouped
        )
        self.qkv = Linear(
            g,
            f,
            D,
            [(a + "q_proj", 4096), (a + "k_proj", 1024), (a + "v_proj", 1024)],
            residual=e.residual_draft,
        )
        self.o = Linear(g, f, 4096, [(a + "o_proj", D)], residual=e.residual_draft)
        self.gu = Linear(
            g,
            f,
            D,
            [(m + "gate_proj", FF), (m + "up_proj", FF)],
            residual=e.residual_draft,
        )
        self.down = Linear(g, f, FF, [(m + "down_proj", D)], residual=e.residual_draft)


class Draft:
    def __init__(self, e, path, warm=None):
        self.e = e
        self.head = None
        self.excluded = None
        g = e.g
        if warm is None:
            f = Shards(path)
            cfg = f.config["dflash_config"]
            if (
                tuple(cfg["target_layer_ids"]) != TAPS
                or cfg["block_size"] != 16
                or cfg["mask_token_id"] != 201818
            ):
                raise ValueError("Expected the matching Meta NVFP4 assistant")
        self.ids = g.pinned(17, np.int32)
        self.ids.fill(201818)
        self.lookup_index = None
        if e.prompt_lookup and e.grouped and e.graphs and e.ctx > 2048:
            self.lookup_index = g.alloc((65537 + 2 * e.ctx) * 4)
            self.prompt_ids = g.pinned(33, np.int32)
            self.prompt_ids.fill(201818)
        self.packet, self.host_packet = g.packet(0)
        self.control = g.alloc(2 * 4)
        self.initial = g.pinned(2, np.int32)
        self.scores = g.pinned((15, 272), np.float32)
        self.conv = g.alloc(16 * 1664 * 2)
        self.top = g.alloc(15 * 16 * 4)
        self.edges = g.alloc(15 * 272 * 4)
        self.temperature = 1.4 if e.grouped else 1.8
        self.partials = g.alloc(15 * 1024 * 8)
        if warm is not None:
            self.rank = warm.restore_alloc("draft.rank")
            self.pred = warm.restore_alloc("draft.pred")
            self.succ = warm.restore_alloc("draft.succ")
            self.fc = Linear(
                g,
                None,
                D * 5,
                [("fc", D)],
                prefill=e.grouped,
                warm=warm,
                key_prefix="draft.fc",
            )
            self.hidden = warm.restore_alloc("draft.hidden")
            self.norm = warm.restore_alloc("draft.norm")
            self.layers = [DraftLayer(e, None, i, warm=warm) for i in range(5)]
            return
        with f.stack:
            f.prefetch()
            prefix = "candidate_selector."
            self.rank = g.put(
                dense_weights(
                    bf(f.read(prefix + "hidden_projection.weight", (256, D), "BF16"))
                )
            )
            self.pred, self.succ = [
                g.put(bf(f.read(prefix + k + "_codebook", (202048, 256), "BF16")))
                for k in ("predecessor", "successor")
            ]
            self.fc = Linear(g, f, D * 5, [("fc", D)], prefill=e.grouped)
            self.hidden = g.put(f.read("hidden_norm.weight", (D,), "BF16"))
            self.norm = g.put(f.read("norm.weight", (D,), "BF16"))
            self.layers = [DraftLayer(e, f, i) for i in range(5)]

    def commit(self, n, skip=0, *, path=None, offset=0):
        e = self.e
        g = e.g

        # start is still the target batch's first position. No tentative
        # projection can enter the next prompt's committed prefix.
        def project(op, src, dst):
            gain = op(src, dst, n)
            if gain:
                g.launch("draft_gain", n * op.n // 512, 64, dst, gain, op.n)

        def build():
            if path is None:
                project(self.fc, at(e.taps, skip * D * 10), e.y)
            else:
                self.fc(at(e.taps, offset * D * 10), e.y, 16, path=path)
            g.launch("rmsdraft", n, 256, e.y, self.hidden, e.x, 0)
            for l in self.layers:
                project(l.kv, e.x, e.z)
                if path is not None:
                    g.launch(
                        "commit_kv",
                        (8, 16, 1),
                        64,
                        e.z,
                        l.cache,
                        l.kn,
                        e.trig,
                        e.start,
                        l.cap,
                        at(path, 16 * 4),
                    )
                    continue
                g.launch(
                    "draftkv",
                    (8, n, 1),
                    64,
                    e.z,
                    P(),
                    l.cache,
                    P(),
                    l.kn,
                    e.trig,
                    e.start,
                    l.cap,
                    1 + skip,
                )

        if path is not None:
            # Already capturing the enclosing verification graph.
            assert n == 16 and not skip
            build()
        elif e.graphs and (
            n <= 16 or n == e.chunk or (n == 2048 and len(g.graphs) < 40)
        ):
            g.replay(("commit", getattr(e, "slot", 0), n, skip), build)
        else:
            build()

    def hidden_rows(self, *, fused_mlp=False, batch=None):
        e = self.e
        launch, emb = e.g.launch, e.embedding
        launch("embed", 16, 256, emb.w, emb.ws, emb.mult, e.ids, e.r, P(), P())
        for layer_idx, l in enumerate(self.layers):
            for j, (base, proj) in enumerate(l.conv):
                launch("rmsdraft", 16, 256, e.r, l.post if j else l.pre, e.x, 1)
                launch("interleave16", D // 64, 128, e.x, e.g.repack[0], 16, D)
                launch("dense16", 208, 128, proj, e.g.repack[0], self.conv, 1664)
                launch("mix", 416, 256, e.x, self.conv, base, e.h, P(), 0)
                if j == 0:
                    l.qkv(e.h, e.z, 16)
                    if batch is None:
                        launch(
                            "draftkv",
                            (40, 16, 1),
                            64,
                            e.z,
                            e.q,
                            l.cache,
                            l.qn,
                            l.kn,
                            e.trig,
                            e.start,
                            l.cap,
                            0,
                        )
                        e.attention(16, l, True)
                    else:
                        batch.draft_attention(layer_idx)
                    l.o(e.a, e.y, 16)
                elif fused_mlp and l.gu.residual and l.down.residual:
                    q, s = e.g.repack
                    packed, scales = e.gu, at(e.gu, FF * 16)
                    launch("residual_pack", D // 128, 128, e.h, q, s, D, 0, 16)
                    launch(
                        "draft_swiglu_pack",
                        FF // 64,
                        128,
                        l.gu.w,
                        l.gu.ws,
                        q,
                        s,
                        l.gu.mult,
                        packed,
                        scales,
                        FF,
                        D,
                    )
                    launch(
                        "residual4_4",
                        D // 32,
                        256,
                        l.down.w,
                        l.down.ws,
                        packed,
                        scales,
                        l.down.mult,
                        e.y,
                        D,
                        FF,
                    )
                else:
                    l.gu(e.h, e.gu, 16)
                    if l.down.residual:
                        l.down(e.gu, e.y, 16)
                    else:
                        launch("swiglu", 16 * FF // 256, 256, e.gu, e.h)
                        l.down(e.h, e.y, 16)
                launch("mix", 416, 256, e.y, self.conv, base, P(), e.r, 1)
        launch("rmsdraft", 16, 256, e.r, self.norm, e.x, 1)

    def forward(self, native_head, compact=False, *, fused_mlp=False):
        self.hidden_rows(fused_mlp=fused_mlp)
        self.project_head(self.e.x, native_head, compact)
        self.select_tree(0, 16, compact)

    def project_head(self, x, native_head, compact):
        e = self.e
        launch = e.g.launch
        # Only the BF16 head leaves interleaved inputs for the selector.
        active = VOCAB - len(self.excluded) if compact else VOCAB
        if not native_head:
            e.head(x, e.logits, 16, scores=True)
        else:
            self.head(x, e.logits, 16, scores=True, score_rows=active)
            launch("interleave16", D // 64, 128, x, e.g.repack[0], 16, D)
        launch("dense16", 32, 128, self.rank, e.g.repack[0], self.conv, 256)

    def select_tree(self, offset, width, compact):
        e = self.e
        launch = e.g.launch
        active = VOCAB - len(self.excluded) if compact else VOCAB
        order = self.head.order if compact else P()
        logits = at(e.logits, offset * VOCAB * 4)
        launch(
            "shortlist",
            (64, width - 1, 1),
            256,
            logits,
            self.partials,
            self.top,
            0,
            order,
            active,
        )
        launch(
            "shortlist",
            (1, width - 1, 1),
            256,
            logits,
            self.partials,
            self.top,
            1,
            order,
            active,
        )
        if e.tree:
            launch(
                "edges16",
                (16, width - 1, 1),
                512,
                logits,
                self.top,
                e.ids,
                at(self.conv, offset * 256 * 2),
                self.pred,
                self.succ,
                self.edges,
            )
            return
        launch(
            "choose",
            1,
            512,
            e.logits,
            self.top,
            e.ids,
            self.conv,
            self.pred,
            self.succ,
            e.next,
        )

    def begin_tree(self, remaining, source=None):
        if source is not None:
            self.e.g.put(prompt_index(source), self.lookup_index)
        # Reset for each request, including follow-ups that reuse a prefix.
        self.initial[:] = (remaining, 4 * 256)
        self.e.g.upload(self.initial, self.control)

    def verify_tree(
        self,
        pos,
        anchor,
        candidate=None,
        tail=None,
        *,
        compact=False,
        width=16,
        options,
        sampling=None,
        recent=(),
    ):
        """Select, compact and commit the greedy or GPU-sampled path before one host sync."""
        e = self.e
        g = e.g
        if width not in (8, 12, 16):
            raise ValueError("Invalid verification width")
        use_sample = sampling is not None
        use_rep = e.prepare_sampling(sampling, recent, pos) if use_sample else False
        share = options.shared_kv and pos >= 4096
        native = options.native_lookup and self.head is not None
        calibration = options.calibration
        if tail is not None:
            self.prompt_ids[0], self.prompt_ids[1] = pos, anchor
            self.prompt_ids[17:] = tail
        elif candidate is None:
            self.ids[0], self.ids[1] = pos, anchor
        else:
            batch, layout, _ = candidate
            e.inputs[0] = pos
            e.inputs[1:17] = batch
            e.inputs[17:289] = layout

        def execute():
            g.mark(0)
            if tail is not None:
                g.upload(self.prompt_ids, e.start)
                self.forward(native, compact, fused_mlp=options.fused_mlp)
                g.launch(
                    "prompt_tree", 1, 32, self.edges, e.ids, e.layout, self.lookup_index
                )
            elif candidate is None:
                g.upload(self.ids, e.start)
                self.forward(True, compact, fused_mlp=options.fused_mlp)
                g.launch(
                    "proposal_tree" if calibration == 100 else "calibrated_tree",
                    1,
                    16,
                    self.edges,
                    e.ids,
                    e.layout,
                    self.control,
                    *((calibration,) if calibration != 100 else ()),
                )
            else:
                g.upload(e.inputs[:289], e.start)
            if use_sample:
                g.upload(e.sample_cfg_host, e.sample_cfg)
                if use_rep:
                    g.upload(e.sample_recent_host, e.sample_recent)
            g.mark(1)
            e.forward(width, width, e.layout, share=share, sample_mode=use_sample)
            g.mark(2)
            g.launch(
                "accept_tree" if width == 16 else "accept_narrow",
                1,
                16,
                e.ids,
                e.layout,
                e.next,
                e.path,
                self.packet,
                self.control,
                *((width,) if width != 16 else ()),
            )
            # Strictly increasing path indices permit in-place compaction.
            # The FC layer gathers the five taps separately in its input pack.
            g.launch(
                "compact_path",
                52,
                256,
                e.kvptrs,
                P(),
                e.start,
                e.path,
                0,
                e.layers[0].cap,
                e.ctx,
            )
            self.commit(16, path=e.path)
            g.mark(3)
            if use_sample:
                g.download(e.sample_status, e.sample_status_host)

        g.replay(
            (
                "verify_tree",
                getattr(e, "slot", 0),
                candidate is None,
                tail is not None,
                compact,
                width,
                share,
                native,
                options.fused_mlp,
                calibration,
                use_sample,
                use_rep,
            ),
            execute,
        )
        g.sync()
        g.publish_phase("source" if candidate is not None else "tree")
        if use_sample:
            st = e.sample_status_host[:width]
            if int(np.any(st == 1)):
                from .guards import NonFiniteLogits

                raise NonFiniteLogits("GPU sampler detected non-finite logits")
            if int(np.any(st == 2)):
                return None
        count = int(self.host_packet[0])
        if not 1 <= count <= width:
            raise RuntimeError("Invalid verified token count")
        return self.host_packet[1 : 1 + count].tolist()

    def propose(self, pos, anchor, lookup=None, history=()):
        e = self.e
        self.ids[0], self.ids[1] = pos, anchor
        # With prompt copies, small logit changes can displace a long
        # matching branch. Retain the target head for those requests.
        native_head = self.head is not None and lookup is None

        def execute():
            e.g.upload(self.ids, e.start)
            self.forward(native_head, fused_mlp=e.decode_options.fused_mlp)
            if e.tree:
                e.g.download(self.edges, self.scores)
            else:
                e.g.download(e.next, e.predictions)

        if e.graphs:
            e.g.replay(
                ("draft", 16, e.tree, native_head, e.decode_options.fused_mlp), execute
            )
        else:
            execute()
        e.g.sync()
        if e.tree:
            short = e.grouped and pos <= 2048
            return branches(
                self.scores.tolist(),
                anchor,
                1.6 if short and e.residual_draft else self.temperature,
                lookup,
                history,
                calibrated=short,
                residual=e.residual_draft,
                native=short and native_head,
            )
        return e.predictions.tolist(), None, None
