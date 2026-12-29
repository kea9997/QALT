"""The retained window is bounded, the cumulative denominator is not."""

import tempfile
import unittest
from pathlib import Path

from glimmer.performance import FIELDS, Performance


def row(ts, count, seconds):
    base = dict.fromkeys(FIELDS, 0)
    return {
        **base,
        "ts": ts,
        "source": "web",
        "finish_reason": "stop",
        "prompt_tokens": 1000 + count,
        "cached_tokens": 1000,
        "new_tokens": count,
        "completion_tokens": count + 1,
        "prefill_tok_s": count / seconds,
        "decode_tok_s": count / seconds,
        "ttft_s": seconds,
        "content": "should never be saved",
    }


class PerformanceTests(unittest.TestCase):
    def test_interleaved_ttft_includes_time_servicing_peers(self):
        perf = Performance("test")
        perf.add(row(1, 100, 3), prefill_s=2, decode_s=1)
        self.assertEqual(perf.summary()["avg_ttft_s"], 3)
        self.assertEqual(perf.summary()["prefill_tok_s"], 50)

    def test_usage_survives_speed_reset(self):
        from datetime import date, datetime, time, timedelta

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.json"
            perf = Performance("test", path)
            for offset in (8, 6, 1, 0, 0):
                ts = datetime.combine(date.today() - timedelta(days=offset), time(12))
                perf.add(row(ts.timestamp(), 20, 1))
            perf.reset()
            fresh = Performance("test", path)
            summary = fresh.usage.snapshot()
            self.assertTrue(summary["persistent"])
            self.assertEqual(fresh.summary()["count"], 0)
            self.assertEqual(
                summary["total"],
                {"count": 5, "prompt": 5100, "cached": 5000, "output": 105},
            )
            self.assertEqual(len(summary["days"]), 7)
            self.assertEqual(sum(r["count"] for r in summary["days"].values()), 4)
            self.assertEqual(summary["days"][date.today().isoformat()]["count"], 2)
            self.assertNotIn("should never", fresh.usage.path.read_text())
            self.assertNotIn("source", fresh.usage.path.read_text())
            fresh.flush()
            self.assertEqual(Performance("test", path).usage.snapshot(), summary)

    def test_usage_preserves_unrecognized_files(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.json"
            usage = path.with_name("test.json.usage.json")
            for raw in (
                "invalid",
                '{"version":1,"model":"other","days":{}}',
                '{"version":1,"model":"test","days":{"2026-12-12":{"content":"x"}}}',
            ):
                usage.write_text(raw)
                perf = Performance("test", path)
                perf.add(row(1, 10, 1))
                perf.flush()
                self.assertFalse(perf.usage.snapshot()["persistent"])
                self.assertEqual(usage.read_text(), raw)

    def test_weighting(self):
        s = Performance("test")
        self.assertIsNone(s.summary()["decode_tok_s"])
        s.add(row(1, 200, 1), 1, 1)
        s.add(row(2, 300, 3), 3, 3)
        v = s.summary()
        self.assertEqual(v["prefill_tok_s"], 125)
        self.assertEqual(v["decode_tok_s"], 125)
        self.assertEqual(v["avg_ttft_s"], 2)
        self.assertEqual(v["output"], 502)
        self.assertEqual(v["cached"], 2000)
        s.add(row(3, 0, 1))
        self.assertEqual(s.summary()["decode_tok_s"], 125)

    def test_restart_and_eviction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            first = Performance("test", path)
            for i in range(1, 202):
                first.add(row(i, 100, 1))
            first.flush()
            self.assertNotIn("should never", path.read_text())
            self.assertEqual(len(first.turns), 100)
            self.assertEqual(first.turns[0]["ts"], 102)
            self.assertEqual(first.totals["count"], 201)
            self.assertEqual(first.summary()["decode_tok_s"], 100)
            first.add(row(202, 200, 1))
            self.assertAlmostEqual(first.summary()["prefill_tok_s"], 20300 / 202)
            self.assertEqual(first.totals["since"], 1)
            second = Performance("test", path)
            self.assertFalse(second.turns)
            self.assertEqual(second.totals["count"], 0)
            self.assertIn('"recent":[]', path.read_text())
