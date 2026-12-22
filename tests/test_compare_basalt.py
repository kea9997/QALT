"""CPU-only checks for paired NVFP4 measurements."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from glimmer.compare_basalt import LONG_SUITE, report, short_suite, suite_subset


class ComparisonTests(unittest.TestCase):
    def test_mixed_subset(self):
        names = ["timeout768", "retrieve", "timeout"]
        cases = suite_subset(names)
        self.assertEqual([c[0] for c in cases], names)
        self.assertEqual([c[-1] for c in cases], [768, 384, 256])
        self.assertEqual(cases[1][:-1], LONG_SUITE[0])
        with self.assertRaisesRegex(ValueError, "only once"):
            suite_subset(names * 2)

    def test_request_matrix(self):
        requests = list(short_suite())
        self.assertEqual(len({case[0] for case in requests}), 10)
        self.assertEqual(
            sorted(case[-1] for case in requests), [256] * 6 + [384] * 2 + [768] * 2
        )
        self.assertEqual(requests[2][1], requests[-2][1])
        self.assertEqual(requests[3][1], requests[-1][1])
        self.assertEqual(len({case[0] for case in LONG_SUITE}), 6)

    def test_same_prompts_different_limits(self):
        row = {
            "engine": "qalt",
            "case": "example",
            "input_hash": "same",
            "prompt": 20,
            "trial": 1,
            "n": 101,
            "limit": 256,
            "ttft": 1,
            "total": 3,
            "tg": 50,
            "check": None,
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            redirect_stdout(io.StringIO()) as output,
        ):
            a, b = [Path(directory) / name for name in ("a", "b")]
            a.write_text(json.dumps(row), encoding="utf8")
            b.write_text(json.dumps(dict(row, limit=768)), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Mismatched output limits"):
                report([a, b])
            b.write_text(
                json.dumps(dict(row, trial=0, total=99)) + "\n" + json.dumps(row),
                encoding="utf8",
            )
            report([a, b])
            self.assertIn("Suite median 50.00 tok/s, 3.0000 s", output.getvalue())
