"""CPU coverage for FIFO replay and same-work comparison."""

import io
import unittest
from types import SimpleNamespace

from glimmer.bench_continuous import basalt_batch, compare


def proc(lines):
    return SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(lines))


def rows(engine):
    return [
        {
            "case": "long-first",
            "engine": engine,
            "date": "2026-12-28",
            "ctx": 262144,
            "trial": trial,
            "hashes": ["short", "long"],
            "prompt": [170, 16206],
            "cap": [32, 64],
            "n": [32, 64],
            "outputs": ["one", "two"],
            "ttft": [0.2, 0.4],
            "end": [0.8, last],
        }
        for trial, last in enumerate((99.0, 1.0, 2.0, 3.0))
    ]


class ContinuousBenchTests(unittest.TestCase):
    def test_fifo_refill_and_interleaving(self):
        engine = proc("""T 11
DONE 1 1 0 0 length
BADM 0 1
BADM 1 2
BT 1 12 13
BDONE 1 2 length 1.0
BT 0 14
BDONE 0 2 length 1.0
T 15
DONE 1 1 0 0 length
BADM 1 1
T 16
DONE 1 1 0 0 length
BADM 0 0
BT 1 17
BDONE 1 2 length 1.0
""")
        out, first, end = basalt_batch(engine, [[40], [41], [42], [43]], [2, 2, 2, 1])
        self.assertEqual(
            engine.stdin.getvalue().splitlines(),
            ["BGEN 0 2 more=1 40", "BGEN 1 2 41", "BGEN 1 2 42", "BGEN 0 1 43"],
        )
        self.assertEqual(out, [[11, 14], [12, 13], [15, 17], [16]])
        self.assertLessEqual(end[1], first[2])
        self.assertLessEqual(end[0], first[3])
        self.assertLessEqual(end[3], end[2])

    def test_four_slots_and_out_of_order_completions(self):
        engine = proc("""BADM 0 2
BADM 1 2
T 12
BADM 2 1
BADM 3 2
BT 1 21 22
BDONE 1 2 length 1.0
BT 3 31 32
BDONE 3 2 length 1.0
BT 0 41 42
BDONE 0 2 length 1.0
BT 2 13
BDONE 2 2 length 1.0
""")
        stats = {}
        out, _, _ = basalt_batch(engine, [[40], [41], [42], [43]], [2] * 4, 4, stats)
        self.assertEqual(
            engine.stdin.getvalue().splitlines(),
            [
                "BGEN 0 2 more=1 40",
                "BGEN 1 2 more=1 41",
                "BGEN 2 2 more=1 42",
                "BGEN 3 2 43",
            ],
        )
        self.assertEqual(out, [[41, 42], [21, 22], [12, 13], [31, 32]])
        self.assertEqual(stats["peak_slots"], 4)

    def test_short_queue_never_waits_for_a_nonexistent_slot(self):
        engine = proc("""BADM 0 1
BADM 1 2
BT 0 44
BDONE 0 1 length 0.5
BT 1 55
BDONE 1 1 length 0.5
""")
        stats = {}
        out, _, _ = basalt_batch(engine, [[1], [2]], [1, 1], 4, stats)
        self.assertEqual(out, [[44], [55]])
        self.assertEqual(stats["peak_slots"], 2)
        self.assertEqual(
            engine.stdin.getvalue().splitlines(), ["BGEN 0 1 more=1 1", "BGEN 1 1 2"]
        )

    def test_incomplete_and_invalid_runs_fail(self):
        for line in (
            "BWAIT 0",
            "ERR fatal",
            "REUSED 2",
            "BADM 1 1",
            "DONE 1 1 0 0 cancel",
            "BADM 0 2\nBT 0 8\nBDONE 0 1 room 1.0",
            "BADM 0 2\nBT 0 8\nBDONE 0 2 length 1.0",
            "",
        ):
            with self.subTest(line=line), self.assertRaises(RuntimeError):
                basalt_batch(proc(line), [[3], [4]], [1, 1])

    def test_median_and_speedup_exclude_warmup(self):
        base, candidate = rows("basalt"), rows("qalt")
        for row in candidate:
            row["end"] = [0.3, row["end"][1] / 2]
        (report,) = compare(base, candidate)
        self.assertEqual(report["trials"], 3)
        self.assertEqual(report["qalt_end"], [0.3, 1.0])
        self.assertEqual(report["basalt"], 48)
        self.assertEqual(report["qalt"], 96)
        self.assertEqual(report["improvement_pct"], 100)

    def test_medians_and_trial_pairs_ignore_warmup_and_exclude_ties(self):
        base, candidate = rows("basalt"), rows("qalt")
        candidate[0].update(ttft=[0.1, 0.1], end=[0.3, 0.9])
        for row in candidate[1:]:
            row.update(ttft=[0.1, 0.4], end=[0.8, 1.5])
        _, total = compare(base, candidate, aggregate=True)
        self.assertEqual(total["requests_per_trial"], 2)
        self.assertEqual(total["timed_requests"], 6)
        self.assertEqual(total["faster_median_ttft"], 1)
        self.assertEqual(total["faster_median_end"], 1)
        self.assertEqual(total["faster_timed_ttft"], 3)
        self.assertEqual(total["faster_timed_end"], 2)

    def test_optional_serial_control_checks_every_trial(self):
        base, candidate = rows("basalt"), rows("qalt")
        control = rows("serial")[:1]
        candidate[2]["outputs"][1] = "other"
        (report,) = compare(base, candidate, control)
        self.assertEqual(report["serial_matches"], [True, False])
        control[0]["hashes"][0] = "different"
        with self.assertRaises(ValueError):
            list(compare(base, candidate, control))

    def test_mixed_or_impossible_slot_limits_rejected(self):
        for change in (
            {"slots": 4},
            {"slots": 3},
            {"slots": 2, "peak_slots": 3},
            {"peak_slots": 0},
            {"n": [0, 64], "cap": [0, 64]},
        ):
            candidate = rows("qalt")
            candidate[1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                list(compare(rows("basalt"), candidate))
        candidate = rows("qalt")
        for r in candidate:
            r.update(slots=2, peak_slots=1)
        (report,) = compare(rows("basalt"), candidate)
        self.assertEqual(report["qalt_peak_slots"], [1, 1, 1])

    def test_aggregate_uses_matched_trials_and_skips_warmup(self):
        def data(engine):
            a, b = rows(engine), rows(engine)
            for r, delay in zip(b, [999.0, 6.0, 3.0, 1.0]):
                r.update(case="second", end=[0.8, delay])
            for r in a + b:
                r["slots"] = 1 if engine == "serial" else 4
            return a + b

        base = data("basalt")
        candidate = data("qalt")
        control = [r for r in data("serial") if r["trial"] == 0]
        for r in candidate:
            r.update(end=[0.5, 1.0], mapped_bytes=[1, 2])
        candidate[0]["outputs"][0] = "warmup"
        candidate[1]["outputs"][1] = "different"
        first, second, total = compare(base, candidate, control, aggregate=True)
        self.assertEqual(first["qalt_mapped_bytes_after_batch"], [3, 3, 3])
        self.assertEqual(second["slots"], 4)
        self.assertEqual(total["tokens_per_trial"], 192)
        self.assertEqual(total["basalt_seconds"], [7.0, 5.0, 4.0])
        self.assertEqual(total["basalt"], 192 / 5)
        self.assertEqual(total["qalt"], 96.0)
        self.assertEqual(total["matched_timed_outputs"], 11)
        self.assertEqual(total["timed_outputs"], 12)

    def test_compare_requires_same_work_and_complete_timing(self):
        base = rows("basalt")
        for change in (
            {"trial": 0},
            {"ctx": 4096},
            {"n": [32, 63]},
            {"cap": [32, 63], "n": [32, 63]},
            {"hashes": ["new", "long"]},
            {"ttft": [0.2, None]},
            {"end": [0.01, 3]},
            {"end": [0.8, float("inf")]},
            {"n": [32]},
            {"date": "2026-12-29"},
        ):
            candidate = rows("qalt")
            candidate[1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                list(compare(base, candidate))
        for candidate in (rows("qalt")[1:], rows("qalt")[:-1], []):
            with self.assertRaises(ValueError):
                list(compare(base, candidate))
