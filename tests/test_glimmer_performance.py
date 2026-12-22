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
