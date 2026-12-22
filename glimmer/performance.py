"""Bounded per-turn telemetry and all-time, time-weighted engine rates."""

import json
import os
import sys
from collections import deque
from pathlib import Path

LIMIT = 100
FIELDS = frozenset(
    [
        "ts",
        "source",
        "reasoning_effort",
        "effort_source",
        "finish_reason",
        "tool_calls",
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "host_action",
        "host_bytes",
        "host_ms",
        "new_tokens",
        "prefill_tok_s",
        "decode_tok_s",
        "ttft_s",
        "draft_n",
        "draft_accepted",
        "spec_steps",
        "spec_tok_per_step",
        "acceptance_pct",
        "lookup_steps",
        "fused_steps",
        "verify_widths",
    ]
)


class Performance:
    def __init__(self, model, path=None):
        self.model = model
        self.path = Path(path) if path else None
        self.dirty = False
        self.turns = deque(maxlen=LIMIT)
        self.totals = {
            "count": 0,
            "since": 0,
            "prompt": 0,
            "output": 0,
            "cached": 0,
            "prefill_tokens": 0,
            "prefill_s": 0.0,
            "decode_tokens": 0,
            "decode_s": 0.0,
            "ttft_s": 0.0,
        }
        if self.path and self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                totals = data["totals"]
                turns = data["recent"]
                if (
                    data["model"] != model
                    or data["version"] != 1
                    or set(totals) != self.totals.keys()
                    or not all(
                        type(v) in (float, int) and 0 <= v < float("inf")
                        for v in totals.values()
                    )
                    or not isinstance(turns, list)
                    or len(turns) > LIMIT
                    or not all(isinstance(t, dict) and set(t) <= FIELDS for t in turns)
                ):
                    raise ValueError
                # The previous process's model and its measurements have expired.
                self.reset()
            except (OSError, TypeError, KeyError, ValueError):
                # Leave an unreadable or unrelated file untouched.
                print(
                    "QALT performance history unavailable. Using memory only.",
                    file=sys.stderr,
                )
                self.path = None

    def reset(self):
        self.turns.clear()
        self.totals = dict.fromkeys(self.totals, 0)
        self.dirty = bool(self.path)
        self.flush()

    def add(self, turn, prefill_s=None, decode_s=None):
        # Retain counters only, never raw API payloads or generated text.
        row = {key: turn[key] for key in FIELDS if key in turn}
        t = self.totals
        t["count"] += 1
        if not t["since"]:
            t["since"] = row["ts"]
        t["prompt"] += row["prompt_tokens"]
        t["cached"] += row["cached_tokens"]
        t["output"] += row["completion_tokens"]
        t["ttft_s"] += prefill_s if prefill_s is not None else row["ttft_s"]
        # The first output token belongs to prefill. Legacy records only have rates.
        for stage, count, elapsed in (
            ("prefill", row["new_tokens"], prefill_s),
            ("decode", row["completion_tokens"] - 1, decode_s),
        ):
            rate = row[stage + "_tok_s"]
            if elapsed is None and rate and rate > 0:
                elapsed = count / rate
            if count > 0 and elapsed and elapsed > 0:
                t[stage + "_tokens"] += count
                t[stage + "_s"] += elapsed
        self.turns.append(row)
        self.dirty = bool(self.path)

    def summary(self):
        t = self.totals
        result = dict(t)
        for stage in ("prefill", "decode"):
            seconds = t[stage + "_s"]
            result[stage + "_tok_s"] = (
                t[stage + "_tokens"] / seconds if seconds else None
            )
        result["avg_ttft_s"] = t["ttft_s"] / t["count"] if t["count"] else None
        result["scope"] = "model_load"
        return result

    def flush(self):
        # Called on the engine owner thread after the response has been sent.
        if not self.dirty:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_name(self.path.name + f".{os.getpid()}.tmp")
            data = {
                "version": 1,
                "model": self.model,
                "totals": self.totals,
                "recent": list(self.turns),
            }
            temp.write_text(
                json.dumps(data, allow_nan=False, separators=(",", ":")),
                encoding="utf-8",
            )
            temp.replace(self.path)
        except (OSError, ValueError):
            print(
                "Unable to save QALT performance history. Using memory only.",
                file=sys.stderr,
            )
            self.path = None
        self.dirty = False
