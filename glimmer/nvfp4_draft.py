"""DFlash-2 tree and linear proposals. Only the target commits tokens."""

import heapq
import math

import numpy as np

from .nvfp4 import FF, STOP, TAPS, D, Linear, Shards, at, local_capacity
from .sm120 import P


class PromptLookup:
    """Request-local token matching for prompts beyond the assistant window."""

    def __init__(self, ids):
        # One code point per ID (including special tokens). This is a lossless
        # integer representation, never decoded text or a serialized string.
        self.source = "".join(map(chr, ids))

    def continuation(self, tail):
        # Longest 3..16 token suffix. Prefer the most recent occurrence on
        # ties and require a following token in the original prompt.
        result = None
        n = 3
        limit = min(len(tail), 16)
        while n <= limit:
            pos = self.source.rfind(tail[-n:], 0, -1)
            if pos < 0:
                break
            result = ord(self.source[pos + n])
            while n < limit and pos and self.source[pos - 1] == tail[-n - 1]:
                pos -= 1
                n += 1
            n += 1
        return result

    def recent_copy(self, tail):
        # Only already committed output (including the current anchor).
        return any(
            self.source.rfind(tail[i : i + 3], 0, -1) >= 0
            for i in range(max(0, len(tail) - 11), len(tail) - 2)
        )


def branches(
    lattice,
    anchor,
    temperature=1.0,
    lookup=None,
    history=(),
    *,
    calibrated=False,
    residual=False,
    seen=None,
):
    """Rank 15 candidate nodes using conditional probabilities and optional copies."""
    queue = []
    tokens = [anchor]
    paths = [[0]]
    edges = {}
    rank = 0
    mass = 1.0
    depth_factor = 1.0
    recent_ids = set(history[-15:]) | {anchor} if seen is not None else None
    if lookup:
        recent = "".join(map(chr, history[-16:]))
        prefix = (lookup.source[-16:] + recent)[-16:]
        # Once committed tokens reflect a copy, favor a longer continuation
        # over spending the same verification slots on shallow alternatives.
        if lookup.recent_copy(recent + chr(anchor)):
            depth_factor = 1.25
    for j in range(1, 16):
        parent = j - 1
        depth = len(paths[parent]) - 1
        row = lattice[depth][16 + 16 * rank : 32 + 16 * rank]
        best = max(row)
        options = lattice[depth]
        temp = temperature
        if seen is not None:
            # Cover more siblings at the root and after a detour. Extend
            # the leading path more aggressively for its first two hops.
            if depth == 0:
                temp = 2.15
            elif rank:
                temp = 2.0
            elif depth < 3:
                temp = 1.1
        probs = [math.exp((v - best) / temp) for v in row]
        if seen is not None:
            if rank:
                probs[0] *= 1.2
            for idx in range(16):
                if options[idx] in seen and options[idx] not in recent_ids:
                    probs[idx] *= 0.8
        elif calibrated:
            if residual and rank != 0:
                probs[0] *= 0.55
            elif not residual and rank == 0:
                probs[0] *= 1.2
        total = sum(probs)
        copied = None
        if lookup:
            suffix = prefix + "".join(chr(tokens[i]) for i in paths[parent])
            copied = lookup.continuation(suffix)
            if copied is not None:
                # Give an exact suffix match almost as much weight as the
                # entire assistant distribution, including off-list copies.
                copy_mass = 0.9 * total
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
        mass = -neg * depth_factor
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
    def __init__(self, e, f, i):
        g = e.g
        p = f"layers.{i}."
        a, m = p + "self_attn.", p + "mlp."
        self.cap = local_capacity(e.ctx, e.chunk)
        self.cache = g.alloc(self.cap * 4096)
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
    def __init__(self, e, path):
        self.e = e
        self.head = None
        g = e.g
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
        self.scores = g.pinned((15, 272), np.float32)
        self.conv = g.alloc(16 * 1664 * 2)
        self.top = g.alloc(15 * 16 * 4)
        self.edges = g.alloc(15 * 272 * 4)
        self.temperature = 1.4 if e.grouped else 1.8
        self.partials = g.alloc(15 * 1024 * 8)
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

    def commit(self, n, skip=0):
        e = self.e
        g = e.g

        # start is still the target batch's first position. No tentative
        # projection can enter the next prompt's committed prefix.
        def project(op, src, dst):
            gain = op(src, dst, n)
            if gain:
                g.launch("draft_gain", n * op.n // 512, 64, dst, gain, op.n)

        def build():
            project(self.fc, at(e.taps, skip * D * 10), e.y)
            g.launch("rmsdraft", n, 256, e.y, self.hidden, e.x, 0)
            for l in self.layers:
                project(l.kv, e.x, e.z)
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

        if e.graphs and (n <= 16 or n == e.chunk or (n == 2048 and len(g.graphs) < 40)):
            g.replay(("commit", n, skip), build)
        else:
            build()

    def forward(self, native_head):
        e = self.e
        launch, emb = e.g.launch, e.embedding
        launch("embed", 16, 256, emb.w, emb.ws, emb.mult, e.ids, e.r, P(), P())
        for l in self.layers:
            for j, (base, proj) in enumerate(l.conv):
                launch("rmsdraft", 16, 256, e.r, l.post if j else l.pre, e.x, 1)
                launch("interleave16", D // 64, 128, e.x, e.g.repack[0], 16, D)
                launch("dense16", 208, 128, proj, e.g.repack[0], self.conv, 1664)
                launch("mix", 416, 256, e.x, self.conv, base, e.h, P(), 0)
                if j == 0:
                    l.qkv(e.h, e.z, 16)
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
                    l.o(e.a, e.y, 16)
                else:
                    l.gu(e.h, e.gu, 16)
                    if l.down.residual:
                        l.down(e.gu, e.y, 16)
                    else:
                        launch("swiglu", 16 * FF // 256, 256, e.gu, e.h)
                        l.down(e.h, e.y, 16)
                launch("mix", 416, 256, e.y, self.conv, base, P(), e.r, 1)
        launch("rmsdraft", 16, 256, e.r, self.norm, e.x, 1)
        # Only the BF16 head leaves interleaved inputs for the selector.
        if not native_head:
            e.head(e.x, e.logits, 16, scores=True)
        else:
            self.head(e.x, e.logits, 16, scores=True)
            launch("interleave16", D // 64, 128, e.x, e.g.repack[0], 16, D)
        launch("dense16", 32, 128, self.rank, e.g.repack[0], self.conv, 256)
        launch("shortlist", (64, 15, 1), 256, e.logits, self.partials, self.top, 0)
        launch("shortlist", (1, 15, 1), 256, e.logits, self.partials, self.top, 1)
        if e.tree:
            launch(
                "edges16",
                (16, 15, 1),
                512,
                e.logits,
                self.top,
                e.ids,
                self.conv,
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

    def propose(self, pos, anchor, lookup=None, history=(), seen=None):
        e = self.e
        self.ids[0], self.ids[1] = pos, anchor
        # With prompt copies, small logit changes can displace a long
        # matching branch. Retain the target head for those requests.
        native_head = self.head is not None and lookup is None

        def execute():
            e.g.upload(self.ids, e.start)
            self.forward(native_head)
            if e.tree:
                e.g.download(self.edges, self.scores)
            else:
                e.g.download(e.next, e.predictions)

        if e.graphs:
            e.g.replay(("draft", 16, e.tree, native_head), execute)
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
                seen=seen if short else None,
            )
        return e.predictions.tolist(), None, None
