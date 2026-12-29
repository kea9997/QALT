"""Bounded per-turn telemetry and all-time, time-weighted engine rates."""

import json
import os
import sys
import time
from collections import deque
from datetime import date, timedelta
from pathlib import Path


def live_lanes(engine):
    """Take one CPU-only snapshot and use each lane's own first-token clock."""
    pair = getattr(engine, "pair_decoder", None)
    rows = getattr(pair, "live_lanes", None)
    if not isinstance(rows, (tuple, list)):
        return []
    rows = tuple(rows)
    now = time.perf_counter()
    return [
        {
            "slot": i + 1,
            "input": row[0],
            "output": row[1],
            "lookup": row[2],
            "cached": row[3],
            "proposed": row[5] if len(row) > 6 else None,
            "accepted": row[6] if len(row) > 6 else None,
            "decode": (row[1] - 1) / (now - row[4])
            if row[1] > 1 and row[4] and now > row[4]
            else None,
        }
        for i, row in enumerate(rows)
        if row is not None
    ]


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
        "batch_size",
        "lookup_steps",
        "fused_steps",
        "verify_widths",
    ]
)


CLIENTS = ("codex", "gemini", "antigravity", "hermes", "dsh", "web", "api", "soak")


def client_name(value):
    label = str(value).strip().lower()
    return label if label in CLIENTS else "api"


class TokenUsage:
    """Keep daily counters independent of the model-load speed history."""

    fields = ("count", "prompt", "cached", "output")

    def __init__(self, model, history):
        self.model = model
        self.path = history.with_name(history.name + ".usage.json") if history else None
        self.days = {}
        self.clients = {}
        self.dirty = False
        if not self.path:
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            days = data["days"]
            if (
                data["version"] != 1
                or data["model"] != model
                or not isinstance(days, dict)
            ):
                raise ValueError
            for key, row in days.items():
                if (
                    date.fromisoformat(key).isoformat() != key
                    or not isinstance(row, dict)
                    or set(row) != set(self.fields)
                    or not all(type(n) is int and n >= 0 for n in row.values())
                    or row["cached"] > row["prompt"]
                ):
                    raise ValueError
            clients = data.get("clients", {})
            if not isinstance(clients, dict):
                raise TypeError
            for day, rows in clients.items():
                if day not in days or not isinstance(rows, dict):
                    raise ValueError
                for client, counts in rows.items():
                    if (
                        client not in CLIENTS
                        or not isinstance(counts, dict)
                        or set(counts) != set(self.fields)
                        or any(type(v) is not int or v < 0 for v in counts.values())
                        or counts["cached"] > counts["prompt"]
                    ):
                        raise ValueError
                if any(
                    sum(c[k] for c in rows.values()) > days[day][k] for k in self.fields
                ):
                    raise ValueError
            self.days = days
            self.clients = clients
        except FileNotFoundError:
            pass
        except (KeyError, TypeError, ValueError, OSError, RecursionError):
            self.path = None
            print("Token history unavailable. Using memory only.", file=sys.stderr)

    def add(self, row):
        day = date.fromtimestamp(row["ts"]).isoformat()
        source = client_name(row.get("source", "api"))
        for mapping, group in (
            (self.days, day),
            (self.clients.setdefault(day, {}), source),
        ):
            bucket = mapping.setdefault(group, dict.fromkeys(self.fields, 0))
            bucket["count"] += 1
            bucket["prompt"] += row["prompt_tokens"]
            bucket["cached"] += row["cached_tokens"]
            bucket["output"] += row["completion_tokens"]
        self.dirty = bool(self.path)

    def snapshot(self):
        today = date.today()
        week = {}
        for offset in range(6, -1, -1):
            key = (today - timedelta(days=offset)).isoformat()
            week[key] = dict(self.days.get(key, dict.fromkeys(self.fields, 0)))
        month = today.isoformat()[:7]
        monthly = {
            k: sum(v[k] for d, v in self.days.items() if d.startswith(month))
            for k in self.fields
        }
        groups = {period: {} for period in ("today", "week", "month", "total")}
        for day, clients in self.clients.items():
            for period, include in (
                ("today", day == today.isoformat()),
                ("week", day in week),
                ("month", day.startswith(month)),
                ("total", True),
            ):
                if include:
                    for name, row in clients.items():
                        dest = groups[period].setdefault(
                            name, dict.fromkeys(self.fields, 0)
                        )
                        for field in self.fields:
                            dest[field] += row[field]
        return {
            "clients": groups,
            "month": monthly,
            "persistent": bool(self.path),
            "since": min(self.days, default=None),
            "days": week,
            "total": {k: sum(r[k] for r in self.days.values()) for k in self.fields},
        }

    def flush(self):
        if not self.path or not self.dirty:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_name(self.path.name + f".{os.getpid()}.tmp")
            temp.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "model": self.model,
                        "days": self.days,
                        "clients": self.clients,
                    }
                ),
                encoding="utf-8",
            )
            temp.replace(self.path)
            self.dirty = False
        except OSError:
            self.path = None
            print("Unable to save token history. Using memory only.", file=sys.stderr)


class Performance:
    def __init__(self, model, path=None):
        self.model = model
        self.path = Path(path) if path else None
        self.dirty = False
        self.usage = TokenUsage(model, self.path)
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
        if turn.get("source") == "soak":
            # Periodic probes have their own log; exclude them from usage and speed.
            return
        # Retain counters only, never raw API payloads or generated text.
        row = {key: turn[key] for key in FIELDS if key in turn}
        t = self.totals
        t["count"] += 1
        if not t["since"]:
            t["since"] = row["ts"]
        t["prompt"] += row["prompt_tokens"]
        t["cached"] += row["cached_tokens"]
        t["output"] += row["completion_tokens"]
        t["ttft_s"] += row["ttft_s"]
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
        self.usage.add(row)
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
        self.usage.flush()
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
