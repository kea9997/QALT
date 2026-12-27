"""CPU coverage for paired scheduling, per-request state and fallback."""

import queue
import unittest
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from glimmer.bench_concurrent import compare
from glimmer.local_api import LocalServer
from glimmer.nvfp4 import STOP
from glimmer.pair_api import eligible
from glimmer.pair_decode import PairDecoder, slot_capacity


def request(**opts):
    return {"messages": [{"role": "user", "content": "Describe a sunrise"}], **opts}


def fake_pair():
    # The fake graph proposes two different token IDs on every replay.
    gpu = Mock()
    pair = PairDecoder.__new__(PairDecoder)

    def lane(token):
        draft = NS(
            excluded=None,
            ids=np.zeros(17, np.int32),
            begin_tree=Mock(),
            host_packet=np.array([1, token]),
            verify_tree=Mock(return_value=[token]),
        )
        return NS(
            draft=draft,
            g=gpu,
            answer_budget=False,
            decode_options=None,
            ctx=8192,
            generate=Mock(return_value=([token], {"prefill_s": 0.1})),
        )

    pair.slots = (lane(11), lane(22))
    return pair


class PairTests(unittest.TestCase):
    def test_report_matches_work_and_skips_warm_up(self):
        common = {
            "case": "pair",
            "hashes": ["a", "b"],
            "prompt": [170, 170],
            "ctx": 65536,
            "cap": 16,
            "n": [16, 16],
            "date": "2026-12-28",
        }
        b = [{**common, "engine": "basalt", "trial": n, "end": [1, 2]} for n in (0, 1)]
        q = [
            {**row, "engine": "qalt", "end": [1, 1] if row["trial"] else [2, 99]}
            for row in b
        ]
        self.assertEqual(next(iter(compare(b, q)))["improvement_pct"], 100)
        for bad in (
            {"hashes": ["b", "a"]},
            {"n": [15, 16]},
            {"ctx": 16384},
            {"date": "2026-12-27"},
        ):
            with self.assertRaises(ValueError):
                list(compare(b, [q[0], {**q[1], **bad}]))

    def test_slot_never_exceeds_main_context(self):
        layer = NS(cap=6656)
        engine = NS(layers=[layer], draft=NS(layers=[layer]), ctx=16384)
        self.assertEqual(slot_capacity(engine, 4096 << 20), 16384)
        engine.ctx = 4096
        self.assertEqual(slot_capacity(engine, 4096 << 20), 0)

    def test_eligibility(self):
        self.assertTrue(eligible(request(stream=True, temperature=0)))
        self.assertTrue(eligible(request()))
        for options in (
            {"stop": "END"},
            {"tools": [{}]},
            {"temperature": 0.1},
            {"draft_mode": "off"},
            {"selective_prefill": True},
            {"messages": [{"role": "user", "content": [{}]}]},
        ):
            self.assertFalse(eligible(request(**options)))
        self.assertFalse(eligible(None))

    def test_memory_bound(self):
        layer = NS(cap=6656)
        engine = NS(layers=[layer], draft=NS(layers=[layer]), ctx=262144)
        self.assertEqual(slot_capacity(engine, 400 << 20), 0)
        self.assertEqual(slot_capacity(engine, 713 << 20), 16384)
        self.assertEqual(slot_capacity(engine, 2048 << 20), 65536)
        self.assertEqual(engine.ctx, 262144)

    def test_independent_limits_and_tail_graph(self):
        pair = fake_pair()
        seen = [[], []]
        outputs, first, end = pair.generate(
            [[4], [5, 6]], [2, 5], lambda i, ids: seen[i].append(tuple(ids))
        )
        self.assertEqual(outputs, [[11, 11], [22] * 5])
        self.assertEqual(seen[0], [(11,), (11, 11)])
        self.assertEqual(seen[1][-1], (22,) * 5)
        self.assertLessEqual(first[1], end[0])
        self.assertEqual(pair.slots[1].draft.verify_tree.call_count, 3)
        self.assertEqual(pair.slots[0].g.replay.call_count, 1)

    def test_eos_does_not_stop_peer(self):
        pair = fake_pair()
        pair.slots[1].draft.host_packet[1] = next(iter(STOP))
        out, _, _ = pair.generate([[1], [4]], [6, 6])
        self.assertEqual(out[0], [11] * 6)
        self.assertEqual(len(out[1]), 2)
        self.assertIn(out[1][-1], STOP)

    def test_reject_before_prefill(self):
        pair = fake_pair()
        with self.assertRaises(ValueError):
            pair.generate([[1], [2]], [1, 8180])
        pair.slots[0].generate.assert_not_called()

    def test_fallback_keeps_fifo_and_errors_separate(self):
        srv = NS(pair_decode=True, runtime=NS(backend="nvfp4"), pending=queue.Queue())
        order = []

        def fail(_):
            order.append(1)
            raise ValueError("bad request")

        a = (NS(chat=fail), request(), Future())
        b = (NS(chat=lambda _: order.append(2)), request(stop="stop"), Future())
        srv.pending.put(b)
        LocalServer.dispatch(srv, a)
        self.assertEqual(order, [1, 2])
        self.assertIsInstance(a[2].exception(), ValueError)
        self.assertIsNone(b[2].result())

    def test_shared_failure_releases_both_readers(self):
        srv = NS(pair_decode=True, runtime=NS(backend="nvfp4"), pending=queue.Queue())
        a, b = [(Mock(), request(), Future()) for _ in range(2)]
        srv.pending.put(b)
        with patch("glimmer.pair_api.try_pair", side_effect=RuntimeError("graph")):
            LocalServer.dispatch(srv, a)
        for handler, _, future in (a, b):
            self.assertIsInstance(future.exception(), RuntimeError)
            handler.chat.assert_not_called()
