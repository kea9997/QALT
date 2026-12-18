"""Per-turn suffix lookup and speculative sampling for Qwen."""
from collections import deque
import ctypes as c
import re
import numpy as np


class Lookup:
    """Index only observed continuations. Bound memory on long chats."""
    def __init__(self, prompt, window=8192):
        self.history = []
        self.index = {}
        self.queue = deque()
        self.window = window
        self.acceptance = .8
        self.cooldown = 0
        for token in prompt[-window:]:
            self.append(token)

    def append(self, token):
        h = self.history
        end = len(h)
        for n in range(3, min(6, end) + 1):
            key = tuple(h[-n:])
            self.index[key] = end
            self.queue.append((end, key))
        h.append(token)
        while self.queue and self.queue[0][0] <= end - self.window:
            pos, key = self.queue.popleft()
            if self.index[key] == pos:
                del self.index[key]

    def propose(self, cap):
        if self.cooldown:
            self.cooldown -= 1
            return []
        minimum = 5 if self.acceptance < .55 else 3
        for n in range(min(6, len(self.history)), minimum - 1, -1):
            pos = self.index.get(tuple(self.history[-n:]))
            if pos is not None:
                size = min(cap, 3) if self.acceptance < .65 else cap
                return self.history[pos:pos + size]
        return []

    def observe(self, accepted, proposed):
        self.acceptance = .75 * self.acceptance + .25 * accepted / proposed
        if self.acceptance < .35:
            self.cooldown = 8
            self.acceptance = .5


def softmax(logits, temperature):
    probs = logits.astype(np.float64)
    probs -= probs.max()
    probs /= temperature
    np.exp(probs, out=probs)
    probs /= probs.sum()
    return probs


def distribution(logits, temperature, top_p):
    probs = softmax(logits, temperature)
    if top_p < 1:
        # Usually only a small fraction of the vocabulary carries the nucleus.
        truncate_nucleus(probs, top_p)
        probs /= probs.sum()
    return probs


def draw(probs):
    return int(np.random.choice(len(probs), p=probs))


def draw_logits(logits, temperature, top_p):
    """Sample the nucleus without rebuilding a vocabulary-sized CDF."""
    probs = softmax(logits, temperature)
    if top_p < 1:
        ids = nucleus_ids(probs, top_p)
        # Match the dense sampler's token order. The rejection sampler for
        # probabilistic drafts still needs a full probability vector.
        ids.sort()
        values = probs[ids]
        return int(ids[draw(values / values.sum())])
    return draw(probs)


def reject_sample(p, q, token):
    # Lookup uses a point mass on its next proposed token.
    mass = 1. if q is None else q[token]
    if np.random.random() * mass < p[token]:
        return True, token
    residual = p.copy()
    if q is None:
        residual[token] = 0
    else:
        np.maximum(residual - q, 0, out=residual)
    return False, draw(residual / residual.sum())


class Speculator:
    def __init__(self, engine, ids, cfg, temp=0, top_p=1):
        self.lib, self.ptr, self.check = engine.lib, engine.ptr, engine.check
        self.cap = cfg.get("spec_max", 7)
        self.limit = cfg.get("mtp_max", 4)
        self.threshold = cfg.get("spec_min_p", .45)
        self.lookup = make_lookup(ids, cfg)
        self.series = SeriesDraft(engine.chat.bpe) if cfg.get("series_draft") else None
        self.temp, self.top_p = temp, top_p
        self.hits = c.c_uint64()
        self.routes = c.c_uint64()
        self.mtp = self.status() > 0 and self.limit > 0
        self.start = self.hits.value, self.routes.value
        if self.mtp and temp:
            self.vocab = engine.draft_vocab
            self.scores = np.empty(len(self.vocab), np.float32)
        self.logits = np.empty((8, len(engine.logits)), np.float32) if temp else None
        self.drafts = self.accepted = self.steps = self.emitted = 0
        self.lookup_n = self.mtp_calls = 0
        self.adaptive_verify = cfg.get("adaptive_verify", False)
        self.empty_probes = self.skip_probes = 0

    def status(self):
        state = self.lib.qalt_draft_status(self.ptr, c.byref(self.hits), c.byref(self.routes))
        self.check(state >= 0)
        return state

    def batch(self, token, remaining):
        cap = min(self.cap, remaining - 1)
        if self.lookup:
            self.lookup.append(token)
        draft = self.series.propose(token, cap) if self.series else []
        self.from_series = bool(draft)
        if not draft and self.lookup:
            draft = self.lookup.propose(cap)
        self.from_lookup = bool(draft)
        qs = [None] * len(draft)
        if self.skip_probes:
            self.skip_probes -= 1
        elif self.mtp and not draft and cap and self.status() == 2:
            confidence = c.c_float()
            for depth in range(min(cap, self.limit)):
                t = self.lib.qalt_draft(self.ptr, draft[-1] if draft else token, depth,
                                        self.scores.ctypes.data if self.temp else None, c.byref(confidence))
                self.check(t >= 0)
                self.mtp_calls += 1
                if confidence.value < self.threshold:
                    break
                if self.temp:
                    q = np.zeros(self.logits.shape[1], np.float64)
                    q[self.vocab] = distribution(self.scores, self.temp, self.top_p)
                    qs.append(q)
                    t = draw(q)
                draft.append(t)
            # EAGLE still receives every committed target row. When it
            # rarely clears the confidence floor, sample its readiness
            # once per four windows until it has a useful proposal again.
            if self.adaptive_verify:
                self.empty_probes = 0 if draft else self.empty_probes + 1
                if self.empty_probes >= 8:
                    self.skip_probes = 3
        n = 1 + len(draft)
        choices = (c.c_int * n)()
        inputs = (c.c_int * n)(token, *draft)
        self.check(self.lib.qalt_verify(self.ptr, inputs, n,
                   self.logits.ctypes.data if self.temp else None, choices) == 0)
        self.steps += 1
        self.drafts += len(draft)
        if self.from_lookup:
            self.lookup_n += len(draft)
        self.proposed = len(draft)
        for i, t in enumerate(draft):
            if self.temp and qs[i] is None:
                # A point proposal accepts iff a target draw matches. On a
                # miss the same draw is already from the residual distribution.
                result = draw_logits(self.logits[i], self.temp, self.top_p)
                ok = result == t
            elif self.temp:
                p = distribution(self.logits[i], self.temp, self.top_p)
                ok, result = reject_sample(p, qs[i], t)
            else:
                ok, result = choices[i] == t, choices[i]
            if not ok:
                self.matched = i
                return draft[:i] + [result]
        self.matched = len(draft)
        bonus = draw_logits(self.logits[n-1], self.temp, self.top_p) if self.temp else choices[n-1]
        return draft + [bonus]

    def observe_scalar(self, token):
        """Record the anchor evaluated outside a speculative window."""
        if self.lookup:
            self.lookup.append(token)
        if self.series:
            self.series.append(token)

    def commit(self, emitted):
        # The previous output was the first input. Leave the last new
        # output for the next call, including on EOS or a partial tool call.
        self.check(self.lib.qalt_accept(self.ptr, len(emitted)) == 0)
        accepted = min(self.matched, len(emitted))
        self.accepted += accepted
        self.emitted += len(emitted)
        for t in emitted[:-1]:
            self.observe_scalar(t)
        if self.from_lookup and not self.from_series:
            self.lookup.observe(accepted, self.proposed)

    def metrics(self):
        self.status()
        hits, routes = self.hits.value - self.start[0], self.routes.value - self.start[1]
        return dict(draft_n=self.drafts, draft_accepted=self.accepted, spec_steps=self.steps,
                    acceptance_pct=100*self.accepted/self.drafts if self.drafts else None,
                    spec_tok_per_step=self.emitted / max(1, self.steps), mtp_calls=self.mtp_calls,
                    lookup_n=self.lookup_n, vram_hit_rate=hits/routes if routes else None)


def make_lookup(ids, cfg):
    if cfg.get("prompt_lookup", False):
        if cfg.get("adaptive_verify"):
            return ExactLookup(ids)
        return AdaptiveLookup(ids) if cfg.get("adaptive_lookup") else Lookup(ids)
    return None


class SeriesDraft:
    """Predict repeated numeric fields from completed output rows only.

    All suggestions go through qalt_verify. No prompt parsing, KV reuse or
    special-case answers. A changed delimiter or a broken trend stops the run.
    """
    def __init__(self, bpe):
        self.bpe = bpe
        self.tail = b""

    def append(self, token):
        self.tail = (self.tail + self.bpe.raw(token))[-384:]

    def propose(self, token, cap):
        self.append(token)
        if not cap or not self.tail or not self.tail[-1:].isascii():
            return []
        # The final field may be split across multiple numeric BPE tokens.
        parts = re.split(rb"(\d+)", self.tail)
        values, gaps = parts[1::2], parts[2::2]
        if not values:
            return []
        partial = b""
        if not gaps[-1]:
            partial = values.pop()
            gaps.pop()
        for width in range(1, min(4, len(values)//5) + 1):
            n = 5*width
            sep = gaps[-width:]
            if (gaps[-n:] != sep*5 or any(len(g)>16 or not g.isascii() for g in sep)
                    or any(len(v)>12 or v[:1]==b"0" and len(v)>1 for v in values[-n:])):
                continue
            trends = []
            for j in range(width):
                col = list(map(int, values[-n+j::width]))
                delta = [b-a for a, b in zip(col, col[1:])]
                diff = [b-a for a, b in zip(delta, delta[1:])]
                if len(set(diff)) != 1:
                    break
                trends.append([col[-1], delta[-1], diff[-1]])
            if len(trends) != width or not any(d or dd for _, d, dd in trends):
                continue
            result = b""
            for i in range(cap):
                j = i % width
                v, d, dd = trends[j]
                v += d + dd
                if v < 0:
                    break
                trends[j] = [v, d + dd, dd]
                result += str(v).encode() + sep[j]
            if result.startswith(partial):
                return self.bpe.encode(result[len(partial):].decode("ascii"))[:cap]
        return []


class AdaptiveLookup(Lookup):
    """Limit wasted verification on short suffixes; learn per request only."""
    def __init__(self, prompt, window=8192):
        super().__init__(prompt, window)
        self.width = 3
        self.failed = {}

    def propose(self, cap):
        if not cap:
            return []
        if self.cooldown:
            self.cooldown -= 1
            return []
        for n in range(min(6, len(self.history)), 2, -1):
            key = tuple(self.history[-n:])
            pos = self.index.get(key)
            if pos is None:
                continue
            # Trying a shorter key after a known miss repeats the same guess.
            if self.failed.get(key) == self.history[pos]:
                return []
            self.key, self.first = key, self.history[pos]
            width = self.width if n >= 5 else min(2, self.width)
            return self.history[pos:pos + min(cap, width)]
        return []

    def observe(self, accepted, proposed):
        if not accepted:
            if len(self.failed) >= 256:
                self.failed.clear()
            self.failed[self.key] = self.first
        self.width = min(7, self.width + 2) if accepted == proposed else max(1, accepted + 1)
        super().observe(accepted, proposed)


class ExactLookup(AdaptiveLookup):
    """Pay for extra six-expert rows only after a suffix has earned them."""
    def __init__(self, prompt, window=8192):
        super().__init__(prompt, window)
        self.width = 2
        self.short_hits = 0

    def propose(self, cap):
        draft = super().propose(cap)
        if draft and len(self.key) < 5 and self.short_hits < 2:
            return draft[:1]
        return draft

    def observe(self, accepted, proposed):
        if len(self.key) < 5:
            self.short_hits = min(2, self.short_hits + 1) if accepted else 0
        super().observe(accepted, proposed)
        if accepted == proposed:
            self.width = min(self.width, proposed + 1)


def nucleus_ids(probs, top_p):
    """Return the nucleus. Preserve the original ordering at ambiguous ties."""
    candidates = np.flatnonzero(probs >= 1.e-6)
    if candidates.size and probs[candidates].sum() > top_p + 1.e-10:
        order = candidates[np.argsort(-probs[candidates])]
        ranked = probs[order]
        discard = np.cumsum(ranked) - ranked >= top_p
        keep = len(order) - np.count_nonzero(discard)
        if keep == len(order) or ranked[keep - 1] > ranked[keep]:
            return order[:keep]
    order = np.argsort(-probs)
    ranked = probs[order]
    return order[np.cumsum(ranked) - ranked < top_p]


def truncate_nucleus(probs, top_p):
    ids = nucleus_ids(probs, top_p)
    values = probs[ids]
    probs.fill(0)
    probs[ids] = values
