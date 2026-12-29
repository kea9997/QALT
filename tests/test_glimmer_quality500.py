"""CPU-only tests for suite construction, grading, execution and comparison."""

import argparse
import json
import tempfile
import unittest
from collections import Counter
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from unittest.mock import patch

from glimmer import quality500 as runner
from glimmer import quality_report as report
from glimmer.nvfp4 import STOP
from glimmer.quality_cases import GROUPS, Case, cases
from glimmer.quality_score import grade, same


def score(group, expected, text="", calls=None, **kwargs):
    return grade(
        Case(group + "-001", [], expected, 32),
        {"stop": True, "answer": text, "calls": calls or [], **kwargs},
    )


class SyntheticTests(unittest.TestCase):
    def test_sizes_weights_and_reproducibility(self):
        full = list(cases())
        self.assertEqual(len(full), 500)
        self.assertEqual(len({c.key for c in full}), 500)
        self.assertEqual(
            Counter(c.group for c in full),
            dict(zip(GROUPS, [100, 100, 100, 100, 50, 50], strict=True)),
        )
        self.assertEqual(
            {c.target // 1024 for c in full if c.target}, {4, 8, 16, 32, 64, 128}
        )
        self.assertEqual(list(cases("quick")), full[:50])
        self.assertEqual(list(cases("standard")), full[:100])
        self.assertEqual(list(cases("competitive")), full)
        self.assertNotEqual(next(cases(seed=3)), full[0])
        for case in full:
            if case.group == "code":
                self.assertEqual(len(case.expected), 20)
            if case.group == "tool":
                funcs = {t["function"]["name"]: t["function"] for t in case.tools}
                name, args = case.expected
                self.assertEqual(len(funcs), 4)
                self.assertEqual(set(funcs[name]["parameters"]["required"]), set(args))

    def test_json_and_numeric(self):
        self.assertEqual(score("math", 42, " +0042 "), "pass")
        for s in ["42%", "the answer is 42", "42.0", "4_2", ""]:
            self.assertNotEqual(score("math", 42, s), "pass")
        expected = {"a": [1, True], "b": None}
        self.assertEqual(score("json", expected, '{"b": null, "a":[1,true]}'), "pass")
        for s in [
            '{"b":null,"a":[1,true],"b":null}',
            '{"a":[1,1],"b":null}',
            '{"b":null,"a":[1,true],"extra":0}',
            '{"a":[1,true]}',
            '{"a":[1.0,true],"b":null}',
        ]:
            self.assertNotEqual(score("json", expected, s), "pass")
        self.assertFalse(same([1], [True]))
        self.assertEqual(score("long", "12345", "12345", stop=False), "no_stop")
        self.assertEqual(score("dialog", "12345", "1234"), "wrong_value")

    def test_tool_schema(self):
        expected = ["lookup", {"k": "X", "n": 2}]
        self.assertEqual(score("tool", expected, calls=[expected]), "pass")
        for bad in [
            [],
            [expected] * 2,
            [["wrong", expected[1]]],
            [["lookup", {"n": "2", "k": "X"}]],
            [["lookup", {"n": 2, "k": "X", "x": 0}]],
        ]:
            self.assertNotEqual(score("tool", expected, calls=bad), "pass")
        self.assertEqual(
            score("tool", expected, calls=[expected], malformed=True), "malformed"
        )
        self.assertNotEqual(score("tool", expected, "ok", calls=[expected]), "pass")

    def test_code_subset(self):
        tests = [[2, -4, 6], [-4, 2, 6], [0, 0, 0]]
        for src in (
            "def f(x, y): return abs(x-y)",
            "```python\ndef f(x: int, y: int) -> int:\n    return max(x,y)-min(x,y)\n```",
            "def f(x,y):return x-y if x>=y else y-x",
        ):
            self.assertEqual(score("code", tests, src), "pass")
        self.assertEqual(score("code", tests, "def f(x,y):return x-y"), "wrong_result")
        self.assertEqual(
            score("code", [[0, 0, 0]], "def f(x,y):return x>y"), "wrong_result"
        )
        self.assertEqual(
            score("code", [[2, 5, 8]], "def f(x,y):return x**2+y%2+int(0<x<y)+y//2"),
            "pass",
        )

    def test_rejects_side_effects_unreachable_code_and_huge_values(self):
        for expr in (
            "abs(x-y) if True else print(1)",
            "x.real",
            "10 ** 100000",
            "x // 0",
            "(1000000 ** 8) ** 8",
            "abs(x-y); return x",
            "[x][0]",
            "x" * 2200,
        ):
            with self.subTest(expr=expr[:25]):
                self.assertNotEqual(
                    score("code", [[4, 0, 4]], "def f(x,y): return " + expr), "pass"
                )
        for src in [
            "@print\ndef f(x,y):return x",
            "def f(x,y=0):return x",
            "import os\ndef f(x,y):return x",
        ]:
            self.assertNotEqual(score("code", [[4, 0, 4]], src), "pass")

    def test_private_frames_and_unfinished_answers(self):
        class Tok:
            def decode(self, _ids):
                return " to=self<|message|>hidden<|eom|><|start|>assistant to=user<|message|>42<|eot|>"

        c = Case("math-001", [], 42, 8)
        for suffix, expected in [(STOP[0], "pass"), (42, "no_stop")]:
            row = runner.extract(Tok(), [1, suffix], c)
            self.assertNotIn("hidden", str(row))
            self.assertEqual(grade(c, row), expected)


class ReportTests(unittest.TestCase):
    def test_rejects_misaligned_pairs(self):
        base = {
            "key": "a",
            "config": {},
            "input_hash": "x",
            "case_hash": "b",
            "prompt": 2,
            "cap": 3,
            "output_hash": "o",
            "first_s": 0.1,
            "end_s": 1,
            "verdict": "pass",
        }
        peer = {**base, "end_s": 0.75, "verdict": "no_stop"}
        result = report.compare([base], [peer])
        self.assertEqual(result["qalt_time_saved_pct"], 25)
        self.assertEqual(result["basalt_only"], 1)
        for change in (
            {"config": {"ctx": 1}},
            {"input_hash": "y"},
            {"prompt": 1},
            {"key": "b"},
            {"cap": 4},
            {"case_hash": "c"},
        ):
            with self.assertRaises(ValueError):
                report.compare([base], [{**peer, **change}])
        with self.assertRaises(ValueError):
            report.compare([base], [])

    def test_offline_roundtrip(self):
        class Tok:
            def apply_chat_template(self, *args, **kw):
                return [1]

            def decode(self, ids):
                return " to=user<|message|>42<|eot|>"

        work = []
        for i in range(50):
            key = f"{GROUPS[i % 6]}-{i + 1:03d}"
            work.append(
                (
                    Case(key, [], [[0, 0, 0]] if key.startswith("code-") else 42, 10),
                    [i],
                    {
                        "key": key,
                        "prompt": 1,
                        "cap": 10,
                        "target": 0,
                        "case_hash": "fixture",
                        "input_hash": str(i),
                    },
                )
            )

        def generate(_ids, _limit):
            return [12, STOP[0]], 0.1, 0.25

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(runner, "prepare", return_value=(Tok(), work)),
            patch.object(report, "prepare", return_value=(Tok(), work)),
            patch.object(runner, "backend", return_value=nullcontext(generate)),
        ):
            path = Path(folder)
            a = argparse.Namespace(
                date=date(2026, 12, 29),
                ctx=runner.CONTEXT,
                engine="qalt",
                model=Path("model"),
                assistant=Path("assistant"),
                mode="quick",
                directory=path,
                seed=1,
            )
            runner.run(a)
            with self.assertRaises(FileExistsError):
                runner.run(a)
            items = [
                json.loads(s)
                for s in (path / "qalt.jsonl").read_text("utf8").splitlines()
            ]
            summary = report.summarize([dict(r, verdict="pass") for r in items])
            self.assertEqual(
                (summary["n"], summary["passed"], summary["elapsed_s"]), (50, 50, 12.5)
            )
            result = report.report(path, a.model)
            self.assertEqual(result["scores"]["qalt"]["overall"]["n"], 50)
            self.assertTrue((path / "report.md").is_file())
            self.assertTrue((path / "report.html").is_file())
            items[0]["answer"] = "</script><p>test</p>"
            items[0]["verdict"] = "wrong_value"
            for item in items:
                item.setdefault("verdict", "pass")
            markup = report.offline_html({}, work, {"qalt": items})
            self.assertNotIn("</script><p>test</p>", markup)
            cfg = items[0]["config"]
            report.validate(items, "qalt", work, cfg)
            with self.assertRaises(ValueError):
                report.validate(items[:-1], "qalt", work, cfg)
            with self.assertRaises(ValueError):
                report.validate(items[::-1], "qalt", work, cfg)
            items[0]["first_s"] = 2
            with self.assertRaises(ValueError):
                report.validate(items, "qalt", work, cfg)
