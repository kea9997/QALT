"""Exercise the MTP budget transition without loading model weights."""

from types import SimpleNamespace
import unittest

from nano.engine import Engine


class DraftBoundary(unittest.TestCase):
    def run_case(self, start, budget, proposals, verified, limit):
        calls, emitted = [], []
        drafts = iter(proposals)
        steps = iter(verified)

        def draft(tokens, logits):
            calls.append(("advance", list(tokens), logits))
            return next(drafts) if logits else 0

        def step(tokens, count):
            if count == 1:
                return [start]
            calls.append(("verify", list(tokens)))
            return next(steps)

        def undo():
            calls.append(("undo",))

        fake = SimpleNamespace(
            mtp=True,
            context_length=262144,
            step=step,
            draft=draft,
            lib=SimpleNamespace(
                reset_nano=lambda: None, reserve_nano=lambda _: None, undo_nano=undo,
            ),
        )
        out, stats = Engine.generate(
            fake, [1], limit, mtp=True, budget=budget, emit=emitted.append
        )
        self.assertEqual(emitted, out)
        return out, stats, calls

    def test_accepted_pair_at_boundary(self):
        out, stats, calls = self.run_case(34, 2, [8], [[8, 9], [50, 2]], 5)
        self.assertEqual(out, [34, 8, 9, 35, 2])
        self.assertEqual(calls[-2:], [("advance", [8, 9], False), ("verify", [9, 35])])
        self.assertEqual(stats["accepted"], 2)

    def test_rejected_pair_at_boundary(self):
        out, _, calls = self.run_case(34, 1, [8], [[7, 9], [50, 2]], 4)
        self.assertEqual(out, [34, 7, 35, 2])
        self.assertEqual(calls[-3:], [("undo",), ("advance", [7], False), ("verify", [7, 35])])

    def test_absent_or_completed_reasoning(self):
        for start, budget, token in [(34, None, 8), (7, 2, 8), (34, 2, 35)]:
            out, _, calls = self.run_case(start, budget, [token, 6], [[token, 9], [6, 2]], 5)
            self.assertEqual(out, [start, token, 9, 6, 2])
            self.assertEqual(calls[-2], ("advance", [token, 9], True))

    def test_boundary_on_second_row_or_after_eos(self):
        out, _, calls = self.run_case(34, 1, [7], [[7, 9]], 3)
        self.assertEqual(out, [34, 7, 35])
        self.assertEqual(len(calls), 2)
        out, _, calls = self.run_case(34, 2, [7], [[7, 2]], 5)
        self.assertEqual(out, [34, 7, 2])
        self.assertEqual(len(calls), 2)
