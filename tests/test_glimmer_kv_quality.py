"""CPU-only checks for the paged KV quality benchmark."""

import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from glimmer.bench_kv_quality import (
    LEDGERS,
    REPLAY,
    check_output,
    compare,
    fresh_cases,
    run,
)
from glimmer.fresh100 import requests
from glimmer.nvfp4 import STOP


def rows(mode):
    keys = [("fresh", case[0]) for case in fresh_cases()]
    keys.extend(("retrieval", f"ledger{n}") for n in LEDGERS)
    keys.extend(("replay", f"ledger{n}") for n in REPLAY)
    return [
        {
            "mode": mode,
            "model": "model",
            "assistant": "assistant",
            "date": "2026-12-28",
            "ctx": 262144,
            "input_hash": case,
            "output_hash": case,
            "group": group,
            "case": case,
            "prompt": 9000,
            "n": 50,
            "cap": 96,
            "concise": False,
            "peak_slots": 4 if group != "fresh" and mode == "paged" else 1,
            "exact": True,
            "visible": True,
            "loop": False,
            "stop": True,
        }
        for group, case in keys
    ]


class KVQualityTests(unittest.TestCase):
    def test_uses_all_and_only_stock_exact_cases(self):
        stock = [case for case in requests() if case[2] is not None]
        self.assertEqual(fresh_cases(), stock)
        self.assertEqual(len(stock), 19)

    def test_reports_every_group_and_replay(self):
        flat, paged = rows("flat"), rows("paged")
        results = list(compare(flat, paged))
        self.assertEqual([r["count"] for r in results], [19, 4, 2])
        self.assertEqual(results[1]["paged"]["peak_slots"], 4)
        self.assertTrue(all(not r["failed"] and not r["mismatches"] for r in results))
        paged[-1].update(output_hash="wrong", loop=True, stop=False, exact=False)
        result = list(compare(flat, paged))[-1]
        for field in ("mismatches", "failed", "replay_changes"):
            self.assertEqual(result[field], [paged[-1]["case"]])
        self.assertEqual(result["paged"]["loop"], 1)

    def test_rejects_unmatched_work(self):
        flat, paged = rows("flat"), rows("paged")
        for change in (
            {"mode": "flat"},
            {"input_hash": "another"},
            {"cap": 128},
            {"assistant": "alt"},
            {"date": "2026-12-29"},
            {"n": 0},
            {"n": 150},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                list(compare(flat, [{**paged[0], **change}, *paged[1:]]))
        for broken in (paged[1:], [*paged, paged[0]]):
            with self.assertRaises(ValueError):
                list(compare(flat, broken))

    def test_guards_do_not_accept_a_loop_or_incomplete_match(self):
        tok = Mock()
        tok.decode.return_value = " to=user<|message|>14<|eot|>"
        r = check_output(tok, [11, STOP[0]], "14", 192)
        self.assertTrue(r["exact"] and r["stop"] and not r["loop"])
        r = check_output(tok, [11, 12] * 15, "1", 192)
        self.assertTrue(r["loop"])
        self.assertFalse(r["exact"] or r["stop"])
        with self.assertRaises(ValueError):
            check_output(tok, [], "14", 192)

    def test_backend_selection_and_no_prefix_reuse(self):
        args = SimpleNamespace(
            model=Path("model"),
            assistant=Path("assistant"),
            ctx=262144,
            date=date(2026, 12, 28),
            mode="paged",
            stress_remap=False,
        )
        fresh = [("task01", [1], "14", 192, True)]
        lookup = {n: (f"ledger{n}", [n], "14", 96, False) for n in LEDGERS}
        engine = Mock()
        tok = Mock()
        tok.decode.return_value = " to=user<|message|>14<|eot|>"
        tokens = [11, STOP[0]]
        tok.template.globals = {}
        engine.generate.return_value = tokens, {}
        with (
            TemporaryDirectory() as folder,
            patch("glimmer.bench_kv_quality.TextTokenizer", return_value=tok),
            patch("glimmer.bench_kv_quality.inputs", return_value=(fresh, lookup)),
            patch("glimmer.bench_kv_quality.Engine", return_value=engine),
            patch("glimmer.pair_decode.PairDecoder") as decoder,
        ):
            args.output = Path(folder) / "out.jsonl"
            engine.paged_kv = None
            with self.assertRaises(RuntimeError):
                run(args)
            engine.paged_kv = Mock()
            decoder.return_value.batch.side_effect = lambda ids, limits: (
                [tokens] * len(ids),
                None,
                None,
            )
            decoder.return_value.peak_slots = 4
            run(args)
            engine.generate.assert_called_once_with([1], 192, concise=True, reuse=False)
            self.assertEqual(decoder.return_value.batch.call_count, 2)
            self.assertEqual(
                [json.loads(r)["group"] for r in args.output.read_text().splitlines()],
                ["fresh"] + ["retrieval"] * 4 + ["replay"] * 2,
            )
            engine.paged_kv = None
            args.mode = "flat"
            engine.generate.reset_mock()
            run(args)
            self.assertEqual(engine.generate.call_count, 7)
            self.assertTrue(
                all(not call.kwargs["reuse"] for call in engine.generate.call_args_list)
            )
            self.assertEqual(engine.g.close.call_count, 3)
