"""The public export is an allowlist, not a redacted Quality 500 result."""

import json
import unittest

from glimmer.tokspeed import DRAFT, MODEL, export, gpu_label, sm86


def example():
    cfg = {
        "version": 1,
        "mode": "quick",
        "seed": 1512,
        "ctx": 262144,
        "date": "2026-12-29",
        "model": MODEL,
        "assistant": DRAFT,
        "warmup": "ddf19aab33fd5dfebbcf9b6ee43e9662a98bf38195f92329526786bce0234a12",
        "slots": 1,
        "greedy": True,
        "reuse": False,
        "path": "private",
    }
    summary = {
        "n": 50,
        "passed": 49,
        "native_stop": 50,
        "elapsed_s": 30,
        "decode_tok_s": 250,
        "prompt_tok_s": 4500,
        "ttft_median_ms": 82,
        "errors": {"private": 1},
    }
    return {
        "config": cfg,
        "versions": {"qalt": "2.9.0.dev0"},
        "scores": {"qalt": {"overall": summary}},
        "items": ["private"],
        "run": {"id": "private"},
        "samples": [{"name": "NVIDIA GeForce RTX 5090 Laptop GPU", "uuid": "private"}],
    }


class TokSpeedTests(unittest.TestCase):
    def test_only_aggregates(self):
        result = export(example())
        self.assertNotIn("private", json.dumps(result))
        self.assertEqual(result["gpu"], "RTX 5090 Laptop")
        self.assertEqual(result["engines"][0]["passed"], 49)

    def test_no_inferred_gpu(self):
        d = example()
        d["samples"].append({"name": "NVIDIA GeForce RTX 3090"})
        self.assertEqual(export(d)["detection"], "unknown")
        self.assertEqual(gpu_label("RTX 3090 on private"), "")
        self.assertEqual(gpu_label("NVIDIA GeForce RTX 3090"), "RTX 3090")

    def test_refuse_incompatible_configs(self):
        for k, v in (
            ("version", 2),
            ("slots", 2),
            ("model", "private"),
            ("reuse", True),
            ("assistant", "private"),
            ("mode", "standard"),
            ("warmup", "changed"),
        ):
            with self.subTest(field=k), self.assertRaises(ValueError):
                d = example()
                d["config"][k] = v
                export(d)

    def test_refuse_invalid_stats_and_versions(self):
        for k, v in (
            ("passed", 51),
            ("decode_tok_s", float("nan")),
            ("native_stop", -1),
            ("n", 49),
        ):
            with self.subTest(field=k), self.assertRaises(ValueError):
                d = example()
                d["scores"]["qalt"]["overall"][k] = v
                export(d)
        with self.assertRaises(ValueError):
            d = example()
            d["versions"]["qalt"] = "private"
            export(d)

    def test_sm86_reject_int8(self):
        with self.assertRaises(ValueError):
            sm86(
                [
                    json.dumps(
                        {
                            "model": "INT4-uncensored",
                            "assistant": "INT4-assistant-KO-DFlash2",
                            "kv": "int8",
                        }
                    )
                ]
            )
