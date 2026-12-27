"""CPU coverage for paired scheduling, per-request state and fallback."""

import queue
import unittest
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from glimmer.bench_concurrent import compare
from glimmer.guards import NonFiniteLogits
from glimmer.local_api import LocalServer
from glimmer.nvfp4 import STOP
from glimmer.pair_api import DeferredMonitor, eligible, try_pair
from glimmer.pair_decode import LaneRequest, PairDecoder, slot_capacity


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
            prepare_sampling=Mock(),
            sample_status_host=np.zeros(16, np.int32),
            sample_row=Mock(return_value=31),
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
            {"functions": [{}]},
            {"top_k": 257},
            {"draft_mode": "off"},
            {"selective_prefill": True},
            {"messages": [{"role": "user", "content": [{}]}]},
        ):
            self.assertFalse(eligible(request(**options)))
        self.assertFalse(eligible(None))

    def test_sampling_and_tool_followups(self):
        self.assertTrue(eligible(request(temperature=0.8, top_k=256, seed=0)))
        self.assertTrue(
            eligible(
                request(
                    tools=[{"type": "function", "function": {"name": "weather"}}],
                    messages=[
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": "Weather?"}],
                        },
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": "1"}],
                        },
                        {"role": "tool", "tool_call_id": "1", "content": "sunny"},
                    ],
                )
            )
        )
        self.assertFalse(
            eligible(
                request(messages=[{"role": "user", "content": [{"type": "image_url"}]}])
            )
        )

    def test_sampling_isolation_and_guarded_tail(self):
        pair = fake_pair()
        a, b = pair.slots
        s, t = NS(top_k=20), NS(top_k=60)
        finished = []
        out, _, _ = pair.generate(
            [[1], [4, 5]],
            [8, 4],
            sampling=(s, t),
            tools=(True, False),
            stop_when=(lambda ids: len(ids) >= 2, None),
            on_finish=lambda i, *args: finished.append(i),
        )
        self.assertEqual(out, [[11] * 2, [22] * 4])
        self.assertEqual(finished, [1])  # guarded recovery must wait
        a.generate.assert_called_once_with([1], 1, reuse=False, sampling=s, tools=True)
        a.prepare_sampling.assert_called_once_with(s, [11], 1)
        b.prepare_sampling.assert_called_once_with(t, [22], 2)
        self.assertIs(b.draft.verify_tree.call_args.kwargs["sampling"], t)
        self.assertEqual(a.g.replay.call_args.args[0], ("pair", False, 3, 0))
        self.assertEqual(pair.widths[1][16], 2)

    def test_first_completion_before_peer_tail(self):
        pair = fake_pair()
        events = []
        pair.generate(
            [[1], [2]],
            [4, 2],
            emit=lambda i, ids: events.append((i, len(ids))),
            on_finish=lambda i, *args: events.append((i, "done")),
        )
        self.assertLess(events.index((1, "done")), events.index((0, 3)))
        self.assertEqual(events.count((1, "done")), 1)

    def test_sampler_fault_only_rejects_its_own_lane(self):
        pair = fake_pair()
        pair.slots[1].sample_status_host[0] = 1
        out, _, _ = pair.generate([[1], [2]], [4, 4], sampling=(None, NS(top_k=100)))
        self.assertEqual(out[0], [11] * 4)
        self.assertIsNone(pair.errors[0])
        self.assertIsInstance(pair.errors[1], NonFiniteLogits)
        self.assertEqual(
            pair.slots[0].g.replay.call_args.args[0], ("pair", False, 2, 0)
        )

    def test_second_sampler_fallback_reads_high_rows(self):
        pair = fake_pair()
        s = NS(top_k=100)
        pair.slots[1].sample_status_host[0] = 2
        out, _, _ = pair.generate([[1], [2]], [2, 2], sampling=(None, s))
        self.assertEqual(out, [[11, 11], [22, 31]])
        pair.slots[1].sample_row.assert_called_once_with(s, 8, [22])

    def test_invalid_or_shared_sampling_never_runs(self):
        pair = fake_pair()
        s = NS(top_k=100)
        for sampling in ((s, s), (NS(top_k=257), None), (None,)):
            with self.assertRaises(ValueError):
                pair.generate([[1], [2]], [2, 2], sampling=sampling)
        pair.slots[0].generate.assert_not_called()

    def test_second_monitor_does_not_replace_live_primary(self):
        board = Mock()
        second = DeferredMonitor(board)
        second.begin("api", 10)
        second.finish({"generated": 2}, "tool_calls", 1)
        board.begin.assert_not_called()
        second.flush()
        board.begin.assert_called_once_with("api", 10)
        board.finish.assert_called_once_with({"generated": 2}, "tool_calls", 1)

    def test_memory_bound(self):
        layer = NS(cap=6656)
        engine = NS(layers=[layer], draft=NS(layers=[layer]), ctx=262144)
        self.assertEqual(slot_capacity(engine, 400 << 20), 0)
        self.assertEqual(slot_capacity(engine, 713 << 20), 32768)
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

    def test_batch_compacts_finished_slots_in_input_order(self):
        pair = fake_pair()
        out, first, end = pair.batch([[1], [2], [3], [4]], [9, 2, 3, 1])
        self.assertEqual(out, [[11] * 9, [22] * 2, [22] * 3, [22]])
        self.assertLess(first[2], end[0])
        self.assertLess(end[3], end[0])
        self.assertEqual(pair.admissions, 4)

    def test_one_token_wave_does_not_drop_waiters(self):
        pair = fake_pair()
        out, _, _ = pair.batch([[i] for i in range(7)], [1] * 7)
        self.assertEqual(list(map(len, out)), [1] * 7)

    def test_chunk_interleave_during_primary_prefill(self):
        pair = fake_pair()
        a, _b = pair.slots
        a.chunk = 1024
        events = []

        def prefill(ids, cap, on_chunk, **kwargs):
            events.append("chunk")
            on_chunk()
            events.append("last")
            return [11], {"prefill_s": 1.0}

        a.generate.side_effect = prefill
        early = []
        out, first, end = pair.generate(
            [[7] * 2048, [2]],
            [6, 2],
            emit=lambda i, ids: events.append((i, len(ids))),
            on_finish=lambda i, *args: early.append(i),
        )
        self.assertEqual(events[:5], [(1, 1), "chunk", (1, 2), "last", (0, 1)])
        self.assertEqual(early, [1, 0])
        self.assertLess(end[1], first[0])
        self.assertEqual(pair.chunk_yields, [1, 0])
        self.assertEqual(out, [[11] * 6, [22] * 2])

    def test_late_arrival_during_solo_prefill(self):
        pair = fake_pair()
        a, b = pair.slots
        a.chunk = 1024
        a.draft_floor = 0

        def prefill(ids, cap, on_chunk, **opts):
            on_chunk()
            self.assertTrue(b.generate.called)
            self.assertEqual(b.draft.verify_tree.call_count, 1)
            return [11], {"prefill_s": 0.5}

        a.generate.side_effect = prefill
        pending = [LaneRequest([2], 4)]
        out, first, _end = pair.generate(
            [[1] * 2048, None],
            [5, 0],
            refill=lambda i: pending.pop() if i == 1 and pending else None,
            reuse_primary=True,
        )
        self.assertLess(first[1], first[0])
        self.assertEqual(out, [[11] * 5, [22] * 4])
        self.assertEqual(a.previous, tuple([1] * 2048 + [11] * 4))
        self.assertIs(a.previous_draft, a.draft)

    def test_refill_resets_sampler_and_accounting(self):
        pair = fake_pair()
        masks = []
        pair.slots[0].g.replay.side_effect = lambda key, fn: masks.append(key[2])
        pending = [LaneRequest([5], 3)]
        results = []

        def finish(i, ids, first, end):
            results.append((i, len(ids), pair.steps[i]))

        pair.generate(
            [[1], [2]],
            [6, 2],
            sampling=(None, NS(top_k=100)),
            on_finish=finish,
            refill=lambda i: pending.pop() if pending else None,
        )
        self.assertEqual(masks, [2, 0, 0])
        self.assertEqual(results, [(1, 2, 1), (1, 3, 2), (0, 6, 5)])

    def test_fifo_refill_never_skips_incompatible_head(self):
        pair = fake_pair()
        engine = NS(draft=NS(head=True), prefix_length=lambda _: 0, pair_decoder=pair)
        srv = NS(
            runtime=NS(
                engine=engine, legacy_decode=False, begin=Mock(), active_since=1
            ),
            dashboard=None,
            pending=queue.Queue(),
        )
        api = NS(TemplateError=ValueError)
        served = []

        def flow(rt, ids, functions, limit, *args):
            tokens, stats = yield engine, {"on_tokens": Mock()}
            served.append((ids[0], len(tokens), stats["batch_index"]))

        jobs = [(NS(completion_flow=flow), request(i=i), Future()) for i in range(5)]
        jobs[3][1]["stop"] = "stop"
        for job in jobs[2:]:
            srv.pending.put(job)

        def prep(api, rt, r, slot):
            return (
                ([r["i"]], 6 if r["i"] == 0 else 2, False, [], {})
                if eligible(r)
                else None
            )

        with patch("glimmer.pair_api.prepare", side_effect=prep):
            self.assertTrue(try_pair(srv, jobs[:2], api))
        self.assertEqual(served, [(1, 2, 2), (2, 2, 3), (0, 6, 1)])
        self.assertEqual([j[2].done() for j in jobs], [True, True, True, False, False])
        self.assertIs(srv.pending.get_nowait(), jobs[3])
        self.assertIs(srv.pending.get_nowait(), jobs[4])

    def test_tool_recovery_drains_before_refilling_either_slot(self):
        pair = fake_pair()
        engine = NS(draft=NS(head=True), prefix_length=lambda _: 0, pair_decoder=pair)
        srv = NS(
            runtime=NS(
                engine=engine, legacy_decode=False, begin=Mock(), active_since=1
            ),
            dashboard=None,
            pending=queue.Queue(),
        )
        api = NS(
            TemplateError=ValueError, recent_turn_tool_signatures=lambda _: ["previous"]
        )
        served = []

        def flow(rt, ids, *args):
            yield engine, {"on_tokens": Mock()}
            served.append(ids[0])

        jobs = [(NS(completion_flow=flow), request(), Future()) for _ in range(3)]
        srv.pending.put(jobs[2])
        rows = [([0], 2, False, [], {"lookup": {}}), ([1], 4, False, [], {})]
        with patch("glimmer.pair_api.prepare", side_effect=rows):
            self.assertTrue(try_pair(srv, jobs[:2], api))
        self.assertEqual(served, [1, 0])
        self.assertIs(srv.pending.get_nowait(), jobs[2])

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

    def test_api_disconnect_and_invalid_tool_are_isolated(self):
        for mode in ("headers", "stream", "tool"):
            pair = fake_pair()
            engine = NS(
                draft=NS(head=True), prefix_length=lambda _: 0, pair_decoder=pair
            )
            rt = NS(engine=engine, legacy_decode=False, begin=Mock(), active_since=1)
            srv = NS(runtime=rt, dashboard=None)
            api = NS(
                recent_turn_tool_signatures=lambda _: [],
                generation_error=lambda _: {"error": "invalid_tool_call"},
            )
            done1, done2 = Future(), Future()
            served = []

            def broken(*args, mode=mode, engine=engine):
                if mode == "headers":
                    raise BrokenPipeError()
                notify = (
                    Mock(side_effect=BrokenPipeError()) if mode == "stream" else Mock()
                )
                yield engine, {"on_tokens": notify}
                raise ValueError("invalid_tool_call")

            def good(*args, engine=engine, served=served):
                tokens, stats = yield engine, {"on_tokens": Mock()}
                served.append((tokens, stats["generated"]))

            bad = NS(completion_flow=broken, reply=Mock())
            peer = NS(completion_flow=good)
            jobs = [(bad, request(), done1), (peer, request(), done2)]
            rows = [([1], 2, False, [], {"weather": {}}), ([2], 5, False, [], {})]
            with patch("glimmer.pair_api.prepare", side_effect=rows):
                self.assertTrue(try_pair(srv, jobs, api))
            self.assertTrue(done1.done() and done2.done())
            self.assertEqual(served, [([22] * 5, 5)])
            self.assertEqual(bad.reply.call_count, int(mode == "tool"))

    def test_shared_failure_releases_both_readers(self):
        srv = NS(pair_decode=True, runtime=NS(backend="nvfp4"), pending=queue.Queue())
        a, b = [(Mock(), request(), Future()) for _ in range(2)]
        srv.pending.put(b)
        with patch("glimmer.pair_api.try_pair", side_effect=RuntimeError("graph")):
            LocalServer.dispatch(srv, a)
        for handler, _, future in (a, b):
            self.assertIsInstance(future.exception(), RuntimeError)
            handler.chat.assert_not_called()
