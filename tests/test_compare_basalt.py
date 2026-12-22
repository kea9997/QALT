"""CPU-only checks for paired NVFP4 measurements."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from glimmer.compare_basalt import LONG_SUITE, report, short_suite, suite_subset


class ComparisonTests(unittest.TestCase):
    def test_fresh_report_checks_and_caps(self):
        from glimmer.fresh_report import compare, summary

        cases = {"task01": ("task01", "prompt", "42", 50)}
        row = {
            "engine": "basalt",
            "case": "task01",
            "prompt": 200,
            "input_hash": "a",
            "n": 50,
            "trial": 1,
            "limit": 50,
            "ttft": 0.1,
            "total": 1.1,
            "stop": False,
            "check": False,
            "output_hash": "b",
        }
        with tempfile.TemporaryDirectory() as directory:
            base, old, new = [Path(directory) / p for p in ("base", "old", "new")]
            base.write_text(json.dumps(row), encoding="utf8")
            candidate = dict(row, engine="qalt", output_hash="c")
            old.write_text(json.dumps(candidate), encoding="utf8")
            new.write_text(json.dumps(dict(candidate, steps=2)), encoding="utf8")
            runs = compare([base, old, new], cases)
            self.assertEqual(summary(list(runs[0].values())), (49.0, 1.1, 0.1))
            for fields, reason in [
                ({"input_hash": "x"}, "Prompt mismatch"),
                ({"output_hash": "x"}, "output mismatch"),
                ({"limit": 51}, "cap"),
            ]:
                new.write_text(json.dumps(dict(candidate, **fields)), encoding="utf8")
                with self.assertRaisesRegex(ValueError, reason):
                    compare([base, old, new], cases)

    def test_fresh100_matrix(self):
        from glimmer.compare_basalt import TASKS
        from glimmer.fresh100 import requests

        cases = list(requests())
        self.assertEqual(cases, list(requests()))
        self.assertEqual(len(cases), 100)
        self.assertEqual(len({r[0] for r in cases}), 100)
        texts = {r[1] for r in cases}
        self.assertEqual(len(texts), 100)
        self.assertTrue(
            texts.isdisjoint(r[1] for r in (*TASKS, *short_suite(), *LONG_SUITE))
        )
        for name in ("chat", "code", "write", "task", "long"):
            group = [r for r in cases if r[0].startswith(name)]
            self.assertEqual(len(group), 20)
            self.assertEqual(sum(int(r[0][-2:]) % 5 == 0 for r in group), 4)
        self.assertEqual(sum(r[2] is not None for r in cases), 19)
        for key, prompt, check, _ in cases:
            if key.startswith("long") and check is not None:
                lines = prompt.splitlines()
                self.assertEqual(
                    sum(
                        check == line.split(" | ")[2].split()[1] for line in lines[:-1]
                    ),
                    1,
                )

    def test_extended_cases(self):
        from glimmer.fresh100 import extended, requests

        original = {k: (p, c) for k, p, c, _ in requests()}
        cases = list(extended())
        self.assertEqual(len({k for k, _, _, _ in cases}), 10)
        for k, p, c, n in cases:
            self.assertEqual(n, 768)
            self.assertEqual((p, c), original[k])
            self.assertNotEqual(int(k[-2:]) % 5, 0)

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
