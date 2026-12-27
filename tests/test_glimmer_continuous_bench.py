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

    def test_optional_serial_control_checks_every_trial(self):
        base, candidate = rows("basalt"), rows("qalt")
        control = rows("serial")[:1]
        candidate[2]["outputs"][1] = "other"
        (report,) = compare(base, candidate, control)
        self.assertEqual(report["serial_matches"], [True, False])
        control[0]["hashes"][0] = "different"
        with self.assertRaises(ValueError):
            list(compare(base, candidate, control))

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
