"""Opt-in question-first selective prefill (BM25 + IDF^2 + Bigram block index)."""

import math
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class SelectivePrefillConfig:
    enabled: bool = False
    min_tokens: int = 32768
    budget_tokens: int = 16384
    block_tokens: int = 512
    sink_tokens: int = 1024
    tail_tokens: int = 2048
    query_tokens: int = 256

    @classmethod
    def from_env(cls, *, enabled=None):
        default = cls()
        if enabled is None:
            raw = os.environ.get("QALT_SELECTIVE_PREFILL", "").strip().lower()
            enabled = raw in ("1", "on", "true")

        def parse(key, fallback):
            val = os.environ.get(key)
            if val is None:
                return fallback
            try:
                parsed = int(val.strip())
            except ValueError:
                return fallback
            return parsed if parsed > 0 else fallback

        return cls(
            enabled=bool(enabled),
            min_tokens=parse("QALT_SELECTIVE_MIN_TOKENS", default.min_tokens),
            budget_tokens=parse("QALT_SELECTIVE_BUDGET_TOKENS", default.budget_tokens),
            block_tokens=max(
                128, parse("QALT_SELECTIVE_BLOCK_TOKENS", default.block_tokens)
            ),
            sink_tokens=parse("QALT_SELECTIVE_SINK_TOKENS", default.sink_tokens),
            tail_tokens=parse("QALT_SELECTIVE_TAIL_TOKENS", default.tail_tokens),
            query_tokens=parse("QALT_SELECTIVE_QUERY_TOKENS", default.query_tokens),
        )


@dataclass(frozen=True)
class SelectivePrefillResult:
    tokens: list
    original_tokens: int
    selected_tokens: int
    applied: bool


def select_prompt_tokens(tokens, cfg):
    """Select sink + highest-scoring query-relevant blocks (+/-1 neighbor) + tail."""
    original = len(tokens)
    if not cfg.enabled or original <= cfg.min_tokens or original <= cfg.budget_tokens:
        return SelectivePrefillResult(list(tokens), original, original, False)

    sink_end = min(cfg.sink_tokens, original)
    tail_start = max(sink_end, original - cfg.tail_tokens)
    mid_len = tail_start - sink_end
    block = max(128, cfg.block_tokens)
    n_blocks = (mid_len + block - 1) // block
    if n_blocks == 0:
        return SelectivePrefillResult(list(tokens), original, original, False)

    query = tokens[max(0, original - cfg.query_tokens) :]
    q_map = {}
    q_toks = []
    for t in query:
        if t not in q_map:
            q_map[t] = len(q_toks)
            q_toks.append(t)
    q_bigrams = {(query[i], query[i + 1]) for i in range(len(query) - 1)}

    q_len = len(q_toks)
    tf = [[0] * q_len for _ in range(n_blocks)]
    df = [0] * q_len
    bi_pairs = [[] for _ in range(n_blocks)]

    for b in range(n_blocks):
        start = sink_end + b * block
        end = min(start + block, tail_start)
        seen = set()
        prev_q = None
        row_tf = tf[b]
        row_bi = bi_pairs[b]
        for t in tokens[start:end]:
            cur_q = q_map.get(t)
            if cur_q is not None:
                row_tf[cur_q] += 1
                if cur_q not in seen:
                    seen.add(cur_q)
                    df[cur_q] += 1
            if (
                prev_q is not None
                and cur_q is not None
                and (q_toks[prev_q], q_toks[cur_q]) in q_bigrams
            ):
                row_bi.append((prev_q, cur_q))
            prev_q = cur_q

    idf = [max(0.0, math.log((n_blocks + 1.0) / (d + 0.5))) for d in df]
    scores = [0.0] * n_blocks
    for b in range(n_blocks):
        score = 0.0
        for qi, freq in enumerate(tf[b]):
            if freq:
                score += (freq / (freq + 1.2)) * (idf[qi] * idf[qi])
        if bi_pairs[b]:
            score += 3.0 * sum(idf[q0] + idf[q1] for q0, q1 in bi_pairs[b])
        scores[b] = score

    preserved = sink_end + (original - tail_start)
    mid_budget = max(0, cfg.budget_tokens - preserved)
    max_blocks = min(n_blocks, max(1, mid_budget // block))
    order = sorted(range(n_blocks), key=lambda b: (-scores[b], b))

    picked_set = set()
    picked = []
    for b in order:
        if len(picked) >= max_blocks or scores[b] <= 0.0:
            break
        for nb in (b, max(0, b - 1), min(n_blocks - 1, b + 1)):
            if len(picked) >= max_blocks:
                break
            if nb not in picked_set:
                picked_set.add(nb)
                picked.append(nb)
    picked.sort()

    out = list(tokens[:sink_end])
    for b in picked:
        start = sink_end + b * block
        end = min(start + block, tail_start)
        out.extend(tokens[start:end])
    out.extend(tokens[tail_start:])
    return SelectivePrefillResult(out, original, len(out), True)
