"""Inference circuit breakers and streaming stop-sequence filtering for QALT."""

import math
import os

try:
    import numpy as np
except ImportError:
    np = None

DEFAULT_MAX_REPEAT_TOKEN = 64


class NonFiniteLogits(RuntimeError):
    """Raised when target logits contain NaN or Inf values."""


def parse_max_repeat_token(raw):
    """Parse a positive identical-token repeat threshold, falling back to 64."""
    if raw is None:
        return DEFAULT_MAX_REPEAT_TOKEN
    try:
        value = int(str(raw).strip())
    except ValueError:
        return DEFAULT_MAX_REPEAT_TOKEN
    return value if value > 0 else DEFAULT_MAX_REPEAT_TOKEN


def max_repeat_token_limit():
    return parse_max_repeat_token(os.environ.get("QALT_MAX_REPEAT_TOKEN"))


def check_finite_logits(logits, stage="logits"):
    """Reject NaN or Inf logits immediately before sampling or argmax."""
    if np is not None:
        if not np.all(np.isfinite(logits)):
            bad = np.flatnonzero(~np.isfinite(logits))
            idx = int(bad[0])
            raise NonFiniteLogits(
                f"Non-finite logit detected at {stage} index={idx} count={len(bad)}"
            )
        return
    bad = [i for i, v in enumerate(logits) if not math.isfinite(v)]
    if bad:
        raise NonFiniteLogits(
            f"Non-finite logit detected at {stage} index={bad[0]} count={len(bad)}"
        )


class RepeatTokenGuard:
    """Trip when the same emitted token ID repeats consecutively `limit` times."""

    def __init__(self, limit=DEFAULT_MAX_REPEAT_TOKEN):
        self.limit = max(1, int(limit))
        self.last_token = None
        self.streak = 0
        self.tripped = False

    def observe(self, token_id):
        if self.tripped:
            return True
        if self.last_token == token_id:
            self.streak += 1
        else:
            self.last_token = token_id
            self.streak = 1
        if self.streak >= self.limit:
            self.tripped = True
            return True
        return False

    def reset(self):
        self.last_token = None
        self.streak = 0
        self.tripped = False


class PhraseLoopGuard:
    """Trip when a multi-token span (period 2..48) repeats consecutively."""

    def __init__(
        self,
        min_period=2,
        max_period=48,
        min_repeats=6,
        min_total_tokens=24,
        window=384,
    ):
        self.min_period = max(2, int(min_period))
        self.max_period = max(self.min_period, int(max_period))
        self.min_repeats = max(2, int(min_repeats))
        self.min_total_tokens = max(1, int(min_total_tokens))
        self.window = max(self.max_period * self.min_repeats, int(window))
        self.buf = []
        self.tripped = False
        self.period = 0

    def observe(self, token_id):
        if self.tripped:
            return True
        buf = self.buf
        buf.append(int(token_id))
        if len(buf) > self.window:
            del buf[: len(buf) - self.window]
        n = len(buf)
        max_p = min(self.max_period, n // self.min_repeats)
        for p in range(self.min_period, max_p + 1):
            reps = max(self.min_repeats, (self.min_total_tokens + p - 1) // p)
            span = p * reps
            if span > n:
                continue
            start = n - span
            tail_start = n - p
            # Single-token runs are handled by RepeatTokenGuard (default 64).
            first_tok = buf[tail_start]
            if all(buf[tail_start + j] == first_tok for j in range(1, p)):
                continue
            matched = True
            for k in range(1, reps):
                off = start + (k - 1) * p
                for j in range(p):
                    if buf[off + j] != buf[tail_start + j]:
                        matched = False
                        break
                if not matched:
                    break
            if matched:
                self.tripped = True
                self.period = p
                return True
        return False

    def reset(self):
        self.buf.clear()
        self.tripped = False
        self.period = 0


class StopSequenceFilter:
    """Streaming stop-sequence filter holding only the longest matching prefix tail."""

    def __init__(self, sequences=()):
        self.sequences = [s for s in sequences if s]
        self.pending = ""
        self.stopped = False
        self.matched = None

    def push(self, piece):
        if self.stopped or not piece:
            return ""
        if not self.sequences:
            return piece
        self.pending += piece
        earliest = None
        for seq in self.sequences:
            pos = self.pending.find(seq)
            if pos >= 0:
                candidate = (pos, -len(seq), seq)
                if earliest is None or candidate < earliest:
                    earliest = candidate
        if earliest is not None:
            pos, _, seq = earliest
            emitted = self.pending[:pos]
            self.matched = seq
            self.pending = ""
            self.stopped = True
            return emitted
        hold = 0
        plen = len(self.pending)
        for seq in self.sequences:
            max_len = min(len(seq) - 1, plen)
            for n in range(max_len, hold, -1):
                if self.pending.endswith(seq[:n]):
                    hold = n
                    break
        split = plen - hold
        emitted = self.pending[:split]
        self.pending = self.pending[split:]
        return emitted

    def finish(self):
        if self.stopped:
            self.pending = ""
            return ""
        rest = self.pending
        self.pending = ""
        return rest
