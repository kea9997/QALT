"""Deterministic coverage of the optional verifier and committed-prefix transitions."""

import unittest
from unittest.mock import Mock

from glimmer.draft_policy import DraftPolicy
from glimmer.local_api import build_timings, normalize
from glimmer.nvfp4 import STOP, Engine


def fake_engine():
    e = Engine.__new__(Engine)
    e.g = Mock(allocated=0)
    e.run = Mock()
    e.ctx = e.chunk = 4096
    e.native_attention = e.grouped = e.graphs = e.tree = e.prompt_lookup = True
    e.draft = Mock(excluded=frozenset())
    e.clear_prefix()
    return e


class DraftTests(unittest.TestCase):
    def test_probe_and_resume(self):
        p = DraftPolicy()
        for _ in range(15):
            p.verified(0, 0.029, 100)
        self.assertEqual(p.left, 0)
        p.verified(0, 0.029, 100)
        self.assertEqual(p.left, 8)
        for _ in range(8):
            p.target(0.024)
        self.assertEqual(p.left, 0)
        for _ in range(8):
            p.verified(0, 0.029, 100)
        self.assertEqual(p.left, 16)
        self.assertTrue(p.target(0.024, boundary=True))
        self.assertEqual(p.left, 0)
        for _ in range(16):
            p.verified(0, 0.020, 100)
        self.assertEqual(p.left, 0)

    def test_profitable_tree_and_tail(self):
        p = DraftPolicy()
        for _ in range(96):
            p.verified(1, 0.028, 100)
        for _ in range(16):
            p.verified(0, 0.029, 11)
        self.assertEqual(p.pauses, 0)

    def test_committed_prefix_and_tree_reset(self):
        e = fake_engine()
        e.run.side_effect = [[1]] + [[i] for i in range(18, 26)]
        e.draft.verify_tree.side_effect = [[i] for i in range(2, 18)] + [[26, STOP[0]]]
        out, s = e.generate([101], 32, reuse=True)
        self.assertEqual(out, [*range(1, 27), STOP[0]])
        self.assertEqual((s["draft_pauses"], s["draft_paused_steps"]), (1, 8))
        self.assertEqual((s["accepted"], s["proposed"]), (1, 255))
        self.assertEqual(e.draft.begin_tree.call_args.args, (7,))
        self.assertEqual(e.draft.commit.call_count, 9)
        self.assertEqual(e.previous, (101, *out[:-1]))
        self.assertIs(e.previous_draft, e.draft)
        self.assertEqual(e.draft.verify_tree.call_args.args[:2], (25, 25))

    def test_frame_boundary_resumes_early(self):
        e = fake_engine()
        e.run.side_effect = [[1], [200007]]
        e.draft.verify_tree.side_effect = [[i] for i in range(2, 18)] + [[STOP[0]]]
        out, stats = e.generate([101], 48, reuse=True)
        self.assertEqual(out[-2:], [200007, STOP[0]])
        self.assertEqual(stats["draft_paused_steps"], 1)
        self.assertEqual(e.draft.begin_tree.call_args.args, (30,))
        self.assertEqual(e.previous[-1], 200007)

    def test_explicit_on_never_pauses(self):
        e = fake_engine()
        e.run.return_value = [1]
        e.draft.verify_tree.side_effect = [[i] for i in range(2, 23)] + [[STOP[0]]]
        _, stats = e.generate([101], 64, draft_mode="on")
        self.assertEqual(stats["draft_pauses"], 0)
        e.run.assert_called_once()

    def test_off_keeps_taps_and_never_proposes(self):
        e = fake_engine()
        e.run.side_effect = [[5], [6], [STOP[0]]]
        out, s = e.generate([2], 10, draft_mode="off", reuse=True)
        self.assertEqual(out, [5, 6, STOP[0]])
        self.assertEqual(s["proposed"], 0)
        e.draft.verify_tree.assert_not_called()
        e.draft.begin_tree.assert_not_called()
        self.assertEqual(e.draft.commit.call_count, 3)
        self.assertEqual(e.previous, (2, 5, 6))

    def test_api(self):
        with self.assertRaises(ValueError):
            normalize(
                {
                    "messages": [{"role": "user", "content": "hello"}],
                    "draft_mode": "maybe",
                }
            )
        self.assertEqual(
            build_timings({"draft_pauses": 2, "draft_paused_steps": 24}),
            {"draft_pauses": 2, "draft_paused_steps": 24},
        )
